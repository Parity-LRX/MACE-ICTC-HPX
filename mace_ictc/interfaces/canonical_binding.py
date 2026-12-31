"""Apply a fixed canonical parameter map using local source tensors.

The caller owns the original parameters and provides a validated affine map.
Only indices and coefficients are retained; learned values are gathered afresh.
"""
import torch


def _fixed_identity(tensor, scalar, shape):
    # Only inspect the converter's static host map, never live CUDA values.
    return (tensor.device.type == "cpu" and not tensor.requires_grad
            and torch.broadcast_shapes(tensor.shape, shape) == shape
            and bool((tensor == scalar).all()))


class LocalBinding:
    def __init__(self, parameters, mapping):
        self.parameters = tuple(value for _, value in parameters)
        device = self.parameters[0].device
        ends = torch.tensor([p.numel() for p in self.parameters], dtype=torch.long).cumsum(0)
        starts = torch.cat((ends.new_zeros(1), ends[:-1]))
        self.specs = {}
        for name, spec in mapping["target"].items():
            index = spec["indices"].flatten()
            active = torch.broadcast_to(spec["gain"], tuple(spec["shape"])).flatten() != 0
            owners = torch.bucketize(index[active], ends, right=True).unique().tolist()
            if not owners:
                source, local_index = -1, index
            elif len(owners) == 1:
                source = owners[0]
                local_index = (index - starts[source]).masked_fill(~active, 0)
                assert bool(((local_index >= 0) & (local_index < self.parameters[source].numel())).all())
            else:
                source, local_index = -2, index
            shape = tuple(spec["shape"])
            gain, offset = spec["gain"].float(), spec["offset"].float()
            span = None
            if source >= 0 and self.parameters[source].dtype == torch.float32:
                if local_index.device.type == "cpu" and local_index.dtype in (torch.int32, torch.int64):
                    start = int(local_index[0])
                    stop = start + local_index.numel()
                    if torch.equal(local_index, torch.arange(start, stop, device="cpu")):
                        span = (start, local_index.numel())
                if _fixed_identity(gain, 1, shape):
                    gain = None
                if _fixed_identity(offset, 0, shape):
                    offset = None
            self.specs[name] = dict(source=source, shape=shape, span=span,
                indices=local_index.to(device) if span is None else None,
                gain=gain.to(device) if gain is not None else None,
                offset=offset.to(device) if offset is not None else None)
        self.counts = dict(local=sum(spec["source"] >= 0 for spec in self.specs.values()),
            constant=sum(spec["source"] == -1 for spec in self.specs.values()),
            fallback=sum(spec["source"] == -2 for spec in self.specs.values()))

    def __call__(self):
        vector = None
        result = {}
        for name, spec in self.specs.items():
            source = spec["source"]
            if source == -1:
                value = self.parameters[0].flatten()[0] * 0 + spec["offset"].expand(tuple(spec["shape"]))
            else:
                if source == -2:
                    if vector is None:
                        vector = torch.cat([p.flatten() for p in self.parameters])
                    parameter = vector
                else:
                    parameter = self.parameters[source].flatten()
                span, gain, offset = spec["span"], spec["gain"], spec["offset"]
                if span is None:
                    value = parameter.index_select(0, spec["indices"])
                else:
                    value = parameter if span == (0, parameter.numel()) else parameter.narrow(0, *span)
                    if gain is None and offset is None:
                        # functional_call may mutate a supplied tensor. Preserve
                        # the independent storage formerly provided by gather.
                        value = value.clone(memory_format=torch.contiguous_format)
                value = value.reshape(spec["shape"])
                if gain is not None:
                    value = value * gain
                if offset is not None:
                    value = value + offset
            result["model." + name] = value
        return result
