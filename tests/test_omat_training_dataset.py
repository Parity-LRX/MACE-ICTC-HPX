# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Fixed dataset neighbors survive shuffling, workers and live training calls."""
import os
import pickle

import pytest
import torch
from torch.utils.data import DataLoader

from mace_ictc.hp import OMatTrainingConfig, OMatTrainingDataset, OMatTrainingTopology

pytest.importorskip("mace.tools.torch_geometric")

def _record(n=3, *, empty=False, self_image=False):
    row = torch.arange(n)
    src = row[:0] if empty else row[:-1]
    dst = row[:0] if empty else row[1:]
    shifts = torch.zeros(len(src), 3, dtype=torch.int32)
    if self_image:
        src = torch.cat((src, row[:1]))
        dst = torch.cat((dst, row[:1]))
        shifts = torch.cat((shifts, torch.tensor([[1, 0, 0]], dtype=torch.int32)))
    unit = torch.cat((shifts, -shifts))
    cell = torch.diag(torch.tensor([9., 10., 11.]))
    return dict(positions=torch.arange(3*n, dtype=torch.float32).reshape(n, 3)/8,
                node_attrs=torch.nn.functional.one_hot(row % 2, 2).float(),
                cell=cell, edge_index=torch.stack((torch.cat((src, dst)), torch.cat((dst, src)))),
                unit_shifts=unit, shifts=unit.float() @ cell,
                energy=torch.tensor(float(n), dtype=torch.float64),
                forces=torch.zeros(n, 3), stress=torch.eye(3, dtype=torch.float64),
                weight=torch.tensor(2.), energy_weight=torch.tensor(3.), forces_weight=torch.tensor(4.))


def test_shuffled_repeated_frames_keep_labels_and_do_not_pair_again(monkeypatch):
    records = [_record(3, self_image=True), _record(5), _record(2, empty=True)]
    records[1]["cell"][0, 1] = 0.125
    records[1]["shifts"] = records[1]["unit_shifts"].float() @ records[1]["cell"]
    dataset = OMatTrainingDataset(records, [8, 12])
    monkeypatch.setattr(OMatTrainingTopology, "from_directed",
                        classmethod(lambda cls, *a, **k: pytest.fail("Neighbors paired during collation")))
    batch = dataset.collate_fn([dataset[i] for i in (1, 0, 1, 2)])
    assert not any(key in batch for key in ("edge_index", "unit_shifts", "shifts"))
    assert torch.equal(batch["ptr"], torch.tensor([0, 5, 8, 13, 15]))
    assert torch.equal(batch["energy"], torch.tensor([5., 3., 5., 2.], dtype=torch.float64))
    assert torch.equal(batch["forces_weight"], torch.full((4,), 4.))
    assert batch["stress"].shape == (4, 3, 3)
    assert batch["cell"].shape == (4, 3, 3)
    assert batch["forces"].shape == (15, 3)
    assert batch["head"].shape == (4,) and not bool(batch["head"].any())
    topology = batch["omat_topology"]
    numbers, groups, src, dst, shifts = topology._fields
    assert torch.equal(groups[src], groups[dst])
    assert torch.equal(groups, batch["batch"])
    assert torch.equal(numbers, torch.tensor([8, 12])[batch["node_attrs"].argmax(-1)])
    assert len(src) == 11 and shifts.shape == (11, 3)


def test_fixed_snapshots_are_independent_of_source_and_returned_tensors():
    source = _record()
    dataset = OMatTrainingDataset([source], [8, 12])
    expected = dataset[0]["positions"].clone()
    source["positions"].add_(10.)
    source["forces"].add_(3.)
    source["edge_index"].zero_()
    exposed = dataset[0]
    exposed["positions"].zero_()
    assert torch.equal(dataset[0]["positions"], expected)
    assert not bool(dataset[0]["forces"].any())


def test_equal_species_and_sizes_do_not_reuse_another_frames_neighbors():
    first, second = _record(), _record(empty=True)
    second["cell"][0, 0] += 1.
    dataset = OMatTrainingDataset([first, second], [8, 12])
    left = dataset.collate_fn([dataset[0]])
    right = dataset.collate_fn([dataset[1]])
    assert torch.equal(left["node_attrs"], right["node_attrs"])
    assert left["omat_topology"]._fields[2].numel() == 2
    assert right["omat_topology"]._fields[2].numel() == 0
    assert not torch.equal(left["cell"], right["cell"])


def test_cpu_snapshot_pickle_and_spawn_loader():
    dataset = pickle.loads(pickle.dumps(OMatTrainingDataset([_record(3), _record(5)], [8, 12])))
    loader = DataLoader(dataset, batch_size=2, num_workers=1, multiprocessing_context="spawn", timeout=60,
                        collate_fn=dataset.collate_fn)
    batch = next(iter(loader))
    assert batch["positions"].device.type == "cpu"
    assert torch.equal(batch["ptr"], torch.tensor([0, 3, 8]))
    assert isinstance(batch["omat_topology"], OMatTrainingTopology)


def test_directed_control_and_mixed_labels():
    dataset = OMatTrainingDataset([_record(3), _record(5)], [8, 12], topology_schedule="directed")
    batch = dataset.collate_fn([dataset[1], dataset[0]])
    assert "omat_topology" not in batch
    assert batch["edge_index"].shape == (2, 12)
    left, right = dataset[0], dataset[1]
    right.pop("forces")
    with pytest.raises(ValueError, match="same fields"):
        dataset.collate_fn([left, right])


def test_scalar_energy_and_weights_cannot_broadcast_across_graphs():
    records = [_record() for _ in range(3)]
    records[1]["energy"] = records[1]["energy"].reshape(1)
    records[2]["energy"] = records[2]["energy"].reshape(1, 1)
    records[2]["energy_weight"] = torch.tensor([[3.]])
    dataset = OMatTrainingDataset(records, [8, 12])
    batch = dataset.collate_fn([dataset[i] for i in range(3)])
    assert batch["energy"].shape == batch["energy_weight"].shape == (3,)
    assert (batch["energy"] - torch.zeros(3)).shape == (3,)


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(head=torch.tensor([1])), "head 0"),
    (lambda r: r.update(head=torch.tensor([0.])), "head 0"),
    (lambda r: r["shifts"].add_(1.), "Cartesian shifts"),
    (lambda r: r.update(batch=torch.tensor([0, 0, 1])), "single-structure"),
    (lambda r: r.update(ptr=torch.tensor([0, 2])), "ptr"),
    (lambda r: r.update(forces=torch.zeros(2, 3)), "forces"),
    (lambda r: r["node_attrs"].fill_(0.5), "element bank"),
    (lambda r: r["edge_index"].__setitem__((1, -1), 0), "reverse edge"),
])
def test_invalid_records_fail_before_training(change, message):
    record = _record()
    change(record)
    with pytest.raises(ValueError, match=message):
        OMatTrainingDataset([record], [8, 12])


def test_default_config_and_invalid_schedule():
    assert OMatTrainingConfig().topology_schedule == "preprocessed"
    with pytest.raises(ValueError, match="topology_schedule"):
        OMatTrainingConfig(topology_schedule="unknown")


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("HPX_TEST_OMAT_CHECKPOINT"),
                    reason="Optional official-checkpoint CUDA integration")
def test_default_dataset_routes_through_forward_with_graph_and_canonical_backward():
    from ase.build import bulk
    from mace.data import AtomicData, config_from_atoms
    from mace.tools import AtomicNumberTable
    from mace_ictc.hp import OMatTrainHP
    from mace_ictc.interfaces.foundation_hp import load_foundation_checkpoint
    from mace_ictc.models.fp32_policy import strict_fp32

    strict_fp32()
    native = load_foundation_checkpoint(os.environ["HPX_TEST_OMAT_CHECKPOINT"])
    table = AtomicNumberTable(native.atomic_numbers.tolist())
    heads = list(native.heads)
    atoms = bulk("MgO", "rocksalt", a=4.22, cubic=True)
    record = AtomicData.from_config(config_from_atoms(atoms, head_name=heads[0]),
                                   z_table=table, cutoff=float(native.r_max), heads=heads)
    model = OMatTrainHP(native).cuda().float().train()
    dataset = model.prepare_dataset([record])
    batch = dataset.collate_fn([dataset[0]])
    plan = model.prepare_training_graph(batch)
    assert plan.diagnostics()["topology_route"] == "preprocessed"
    parameters = [p for p in model.native.parameters() if p.requires_grad and p.numel()]
    for evaluate in (lambda: plan(training=True), lambda: plan.with_graph(batch)(training=True),
                     lambda: model(batch, training=True)):
        model.zero_grad(set_to_none=True)
        output = evaluate()
        assert output["energy"].dtype == torch.float64
        loss = output["energy"].square().mean()/len(atoms)**2 + output["forces"].square().mean()
        loss.backward(inputs=parameters)
        assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in parameters)
    directed = model.prepare_dataset([record], topology_schedule="directed")
    control = model.prepare_training_graph(directed.collate_fn([directed[0]]))
    assert control.diagnostics()["topology_route"] == "directed"
    with torch.no_grad():
        torch.testing.assert_close(control(training=False)["forces"],
                                   plan(training=False)["forces"], rtol=2e-5, atol=1e-5)
    with pytest.raises(ValueError, match="conflicts"):
        model.prepare_training_graph(batch, topology=OMatTrainingTopology.batch([batch["omat_topology"]]))
    model.configure_training(topology_schedule="directed")
    with pytest.raises(ValueError, match="Rebuild the dataset"):
        model.prepare_training_graph(batch)
