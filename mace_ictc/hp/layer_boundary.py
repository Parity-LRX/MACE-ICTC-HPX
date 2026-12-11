# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Negotiated compact native transport for host layer checkpoints.

The controller owns a complete FP32 field, including local owner seeds. The
default carrier sends only native halo rows on CPU. A separately negotiated
device carrier passes the complete CUDA field through the native callback.
Pages never call this adapter. Packet order and FP64 reverse accumulation
remain with the callback in either mode.
"""

import torch


class LayerBoundaryExchange:
    def __init__(self, nodes, owned, boundary_nodes, *, device_carrier=False):
        if (type(nodes) is not int or type(owned) is not int or not 0 <= owned <= nodes
                or not isinstance(boundary_nodes, torch.Tensor)
                or boundary_nodes.device.type != "cpu" or boundary_nodes.dtype != torch.int64
                or boundary_nodes.ndim != 1 or not boundary_nodes.is_contiguous()
                or boundary_nodes.numel() and (int(boundary_nodes[0]) < 0
                    or int(boundary_nodes[-1]) >= nodes
                    or bool((boundary_nodes[1:] <= boundary_nodes[:-1]).any()))):
            raise ValueError("Layer boundary exchange requires sorted unique CPU int64 native halo rows")
        self.nodes, self.owned, self.boundary_nodes = nodes, owned, boundary_nodes
        self.device_carrier = device_carrier
        self.owner_rows = int(torch.searchsorted(boundary_nodes,
            torch.tensor(owned, dtype=torch.int64)))

    @property
    def device_carrier(self):
        return self._device_carrier

    @device_carrier.setter
    def device_carrier(self, value):
        if type(value) is not bool:
            raise ValueError("device_carrier must be a boolean")
        self._device_carrier = value

    def __call__(self, values, adjoint, callback):
        if self.device_carrier:
            if (not isinstance(values, torch.Tensor) or values.device.type != "cuda"
                    or values.layout != torch.strided or values.dtype != torch.float32
                    or values.ndim != 2 or values.size(0) != self.nodes or values.size(1) < 1
                    or not values.is_contiguous()):
                raise ValueError("Device layer boundary carrier requires a complete contiguous CUDA FP32 field")
            returned = callback(values, adjoint)
            if (not isinstance(returned, torch.Tensor) or returned.device != values.device
                    or returned.layout != torch.strided or returned.dtype != torch.float32
                    or returned.ndim != 2 or tuple(returned.shape) != tuple(values.shape)
                    or not returned.is_contiguous()):
                raise ValueError("Native layer boundary exchange returned an invalid complete CUDA FP32 field")
            # The native full-field route already performs owner/ghost updates.
            # Do not clone, gather, scatter, clear or accumulate a second time.
            return returned
        if (values.ndim != 2 or values.size(0) != self.nodes or values.size(1) < 1
                or values.dtype != torch.float32 or values.layout != torch.strided
                or values.device.type not in ("cpu", "cuda")):
            raise ValueError("Layer boundary exchange requires a complete FP32 owner/ghost field")
        ids = self.boundary_nodes.to(values.device)
        compact = values.index_select(0, ids).detach().cpu().contiguous()
        del ids
        returned = callback(compact, adjoint)
        if (not isinstance(returned, torch.Tensor) or returned.device.type != "cpu"
                or returned.dtype != torch.float32 or returned.ndim != 2
                or tuple(returned.shape) != (self.boundary_nodes.numel(), values.size(1))
                or not returned.is_contiguous()):
            raise ValueError("Native layer boundary exchange returned an invalid compact FP32 field")
        # CPU checkpoints own their storage. Direct/exact GPU evaluations keep
        # the original out-of-place transport contract for autograd inputs.
        result = values if values.device.type == "cpu" else values.clone()
        if adjoint:
            rows = self.boundary_nodes[:self.owner_rows]
            # Native reverse already included each owner's original seed in
            # its ordered FP64 partial. Replace that seed, never add it twice.
            result.index_copy_(0, rows.to(result.device), returned[:self.owner_rows].to(result.device))
            result[self.owned:].zero_()
        else:
            rows = self.boundary_nodes[self.owner_rows:]
            result.index_copy_(0, rows.to(result.device), returned[self.owner_rows:].to(result.device))
        return result
