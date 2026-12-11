"""Apply a fixed canonical parameter map using local source tensors.

The caller owns the original parameters and provides a validated affine map.
Only indices and coefficients are retained; learned values are gathered afresh.
"""
import torch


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
            self.specs[name] = dict(source=source, indices=local_index.to(device),
                gain=spec["gain"].float().to(device), offset=spec["offset"].float().to(device), shape=spec["shape"])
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
                value = parameter.index_select(0, spec["indices"]).reshape(spec["shape"]) * spec["gain"] + spec["offset"]
            result["model." + name] = value
        return result
