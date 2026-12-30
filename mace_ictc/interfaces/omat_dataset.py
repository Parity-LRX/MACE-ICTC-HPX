# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""CPU dataset snapshots for OMat's default preprocessed half-bond training."""
from __future__ import annotations

import copy
from collections.abc import Mapping
from math import isfinite

import torch
from torch.utils.data import Dataset


_DIRECTED_FIELDS = ("edge_index", "unit_shifts", "shifts")


def _clone_cpu(value):
    if torch.is_tensor(value):
        if value.device.type != "cpu":
            raise ValueError("Prepare the OMat dataset from CPU records before device transfer")
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: _clone_cpu(part) for key, part in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_clone_cpu(part) for part in value)
    return copy.deepcopy(value)


class OMatTrainingDataset(Dataset):
    """Materialize fixed CPU AtomicData records and validate their neighbors once.

    The default ``preprocessed`` schedule keeps half bonds and omits directed
    edges from minibatches. ``directed`` retains the previous input route. Both
    schedules snapshot data and labels: rebuild the dataset and loader after
    changing structures, neighbors, species, atom order, cutoff or targets.
    Use torch.utils.data.DataLoader with this dataset's ``collate_fn``.
    """

    def __init__(self, records, atomic_numbers, *, topology_schedule="preprocessed",
                 reciprocal_shift_atol_A=1e-6):
        from .omat_training import OMatTrainingTopology

        if topology_schedule not in ("preprocessed", "directed"):
            raise ValueError("topology_schedule must be preprocessed or directed")
        if not isfinite(reciprocal_shift_atol_A) or reciprocal_shift_atol_A < 0:
            raise ValueError("reciprocal_shift_atol_A must be finite and nonnegative")
        numbers = torch.as_tensor(atomic_numbers).detach().cpu().clone().reshape(-1)
        if (numbers.dtype not in (torch.int32, torch.int64) or not numbers.numel()
                or bool((numbers <= 0).any()) or numbers.unique().numel() != numbers.numel()):
            raise ValueError("Supply the complete checkpoint's distinct atomic numbers in column order")
        self.topology_schedule = topology_schedule
        snapshots = []
        for record in records:
            values = record.to_dict() if hasattr(record, "to_dict") else record
            if not isinstance(values, Mapping):
                raise TypeError("OMat records must be CPU AtomicData objects or mappings")
            if "omat_topology" in values:
                raise ValueError("Prepare each dataset from original single-structure records")
            data = _clone_cpu(dict(values))
            positions, attrs, cell = (data[key] for key in ("positions", "node_attrs", "cell"))
            if (not all(torch.is_tensor(part) for part in (positions, attrs, cell))
                    or positions.ndim != 2 or positions.size(1) != 3 or not positions.size(0)
                    or not positions.is_floating_point() or not bool(torch.isfinite(positions).all())):
                raise ValueError("Each record requires finite CPU positions [N,3], attributes and a cell")
            n = positions.size(0)
            if attrs.shape != (n, numbers.numel()):
                raise ValueError("Keep one attribute column per checkpoint element and one row per atom")
            if cell.shape not in ((3, 3), (1, 3, 3)) or not bool(torch.isfinite(cell).all()):
                raise ValueError("Each record requires one finite cell [3,3] or [1,3,3]")
            data["cell"] = cell.reshape(1, 3, 3)
            batch = data.pop("batch", None)
            ptr = data.pop("ptr", None)
            if batch is not None and (batch.shape != (n,) or batch.dtype not in (torch.int32, torch.int64)
                                      or bool(batch.any())):
                raise ValueError("Prepare single-structure records, not an already batched dataset")
            if ptr is not None and (ptr.dtype not in (torch.int32, torch.int64)
                                    or not torch.equal(ptr, torch.tensor([0, n], dtype=ptr.dtype))):
                raise ValueError("A single-structure ptr must be [0,N]")
            head = data.get("head")
            if head is not None and (not torch.is_tensor(head) or head.numel() != 1
                                      or head.dtype not in (torch.int32, torch.int64) or bool(head.any())):
                raise ValueError("The supported OMat architecture requires integer head 0")
            data["head"] = torch.zeros(1, dtype=torch.long)
            edge, units = data["edge_index"], data["unit_shifts"]
            if (not torch.is_tensor(edge) or edge.ndim != 2 or edge.size(0) != 2
                    or edge.dtype not in (torch.int32, torch.int64)
                    or not torch.is_tensor(units) or units.shape != (edge.size(1), 3)):
                raise ValueError("Expected integer edge_index [2,E] and unit_shifts [E,3]")
            topology = OMatTrainingTopology.from_mace(data, numbers)
            if data.get("shifts") is not None:
                shifts = data["shifts"]
                expected = units.to(dtype=positions.dtype) @ cell.reshape(3, 3).to(dtype=positions.dtype)
                if (not torch.is_tensor(shifts) or shifts.shape != expected.shape
                        or not torch.allclose(shifts.to(expected), expected, rtol=0.,
                                              atol=reciprocal_shift_atol_A)):
                    raise ValueError("Cartesian shifts disagree with unit_shifts and cell")
            for key in ("stress", "virials"):
                value = data.get(key)
                if value is not None:
                    if not torch.is_tensor(value) or value.shape not in ((3, 3), (1, 3, 3)):
                        raise ValueError(f"{key} must have shape [3,3] or [1,3,3]")
                    data[key] = value.reshape(1, 3, 3)
            if data.get("energy") is not None and (
                    not torch.is_tensor(data["energy"]) or data["energy"].numel() != 1):
                raise ValueError("energy must contain one total energy per structure")
            for key in ("energy", "weight", "energy_weight", "forces_weight", "stress_weight", "virials_weight"):
                value = data.get(key)
                if value is not None:
                    if not torch.is_tensor(value) or value.numel() != 1:
                        raise ValueError(f"{key} must contain one scalar per structure")
                    data[key] = value.reshape(1)
            if data.get("forces") is not None and (
                    not torch.is_tensor(data["forces"]) or data["forces"].shape != (n, 3)):
                raise ValueError("forces must have shape [N,3]")
            if topology_schedule == "preprocessed":
                for key in _DIRECTED_FIELDS:
                    data.pop(key, None)
            data["num_nodes"] = n
            snapshots.append((data, topology if topology_schedule == "preprocessed" else None))
        if not snapshots:
            raise ValueError("Supply at least one OMat structure")
        self._records = tuple(snapshots)

    def __len__(self):
        return len(self._records)

    def __getitem__(self, index):
        data, topology = self._records[index]
        result = _clone_cpu(data)
        if topology is not None:
            result["omat_topology"] = topology
        return result

    @staticmethod
    def collate_fn(records):
        return collate_omat_training(records)


def collate_omat_training(records):
    """Collate CPU snapshots without expanding or uploading their half bonds.

    Labels and weights follow MACE's standard Batch conventions. Mixed missing
    fields are rejected instead of silently dropping targets from a minibatch.
    """
    from mace.tools import torch_geometric
    from .omat_training import OMatTrainingTopology

    records = tuple(records)
    if not records:
        raise ValueError("Cannot collate an empty OMat batch")
    topologies = [record.get("omat_topology") for record in records]
    if any(item is not None for item in topologies) and not all(
            isinstance(item, OMatTrainingTopology) for item in topologies):
        raise ValueError("Do not mix preprocessed and directed OMat records")
    keys = [{key for key, value in record.items() if value is not None and key != "omat_topology"}
            for record in records]
    if any(current != keys[0] for current in keys[1:]):
        raise ValueError("OMat records in a batch must provide the same fields, labels and weights")
    data = [torch_geometric.Data(**{key: record[key] for key in keys[0]}) for record in records]
    result = torch_geometric.Batch.from_data_list(data).to_dict()
    if topologies[0] is not None:
        result["omat_topology"] = OMatTrainingTopology.batch(topologies)
    return result


__all__ = ["OMatTrainingDataset", "collate_omat_training"]
