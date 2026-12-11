"""Live radial gate weights and force-loss derivatives on paired bonds."""
import torch
from torch.nn import functional as F

from mace_ictc.models.adjoint_requirements import required_gradients
from mace_ictc.models.generated_message_second import _extension
from mace_ictc.models.rematerialized_message import _tiles


def _degree_layout(values, p, to_degree):
    n, channels = values.shape[0], p["c"]
    blocks = []
    for degree, paths in p["counts"].items():
        magnetic, start = 2 * degree + 1, p["ooffset"][degree]
        width = paths * magnetic * channels
        if to_degree:
            block = values[:, start:start + width].reshape(n, paths, magnetic, channels)
            blocks.append(block.transpose(1, 2).reshape(-1))
        else:
            block = values.flatten()[n * start:n * (start + width)].view(n, magnetic, paths, channels)
            blocks.append(block.transpose(1, 2).reshape(n, width))
    return torch.cat(blocks, dim=-1).reshape_as(values)


def _gate(hidden, weight, p):
    return F.linear(hidden, weight).reshape(hidden.shape[0], p["p"], p["c"])


def _gate_transpose(dg, a, out, spec, *, add=False):
    return out.addmm_(dg, a) if add else torch.mm(dg, a, out=out)


def _gate_weight_adjoint(dg, hidden, out, spec):
    return out.addmm_(dg.T, hidden)


def _training_gate(hidden, weight, p, spec):
    return _gate(hidden, weight, p)


def _first(x, y, h, a, src, dst, v, spec, needed, gate_cache=None):
    p, ext = spec["plan"], spec["fused_adjoint"]
    nx, ny, nh, na = needed
    empty = x.new_empty(0)
    dx = torch.zeros_like(x) if nx else None
    dy = torch.empty_like(y) if ny else None
    dh = torch.empty_like(h) if nh else None
    da = torch.zeros_like(a) if na else None
    for start, stop in _tiles(src.numel(), p):
        hidden = h[start:stop]
        cached = gate_cache is not None and gate_cache.numel() > 0
        g = gate_cache[start:stop].view(stop-start, p["p"], p["c"]) if cached else _training_gate(hidden, a, p, spec)
        # Each gate has one owner in the paired kernel, which writes the
        # cotangent after consuming the value for both bond orientations.
        dg = (torch.empty_like(g) if cached else g) if nh or na else empty
        ext.paired_adjoint(x, y[start:stop], g, src[start:stop], dst[start:stop], v,
                          dx if nx else empty, dy[start:stop] if ny else empty, dg)
        if nh or na:
            flat = dg.flatten(1)
            if nh:
                _gate_transpose(flat, a, dh[start:stop], spec)
            if na:
                _gate_weight_adjoint(flat, hidden, da, spec)
            del flat
        del g, dg
    return dx, dy, dh, da


def _mixed(x, y, h, a, unit, src, dst, parity, v, spec, needed, incoming, gate_cache=None):
    nx, ny, nh, na, nv = needed
    tx, ty, th, ta = incoming
    if all(t is None for t in incoming):
        return (None,) * 5
    p, projection = spec["plan"], spec["projection"]
    if spec.get("joint_mixed", False) and (nx, ny, nh, na, nv) == (True, False, True, True, True):
        spec["joint_mixed_calls"] = spec.get("joint_mixed_calls", 0) + 1
        return _mixed_joint(x, y, h, a, src, dst, v, spec, incoming, gate_cache=gate_cache)
    empty = x.new_empty(0)
    dx = torch.zeros_like(x) if nx else None
    dy = torch.empty_like(y) if ny else None
    dh = torch.empty_like(h) if nh else None
    da = torch.zeros_like(a) if na else None
    dv = torch.zeros_like(v) if nv else None
    normal_v = _degree_layout(v, p, to_degree=False)
    normal_tx = x if tx is None else tx.contiguous()
    mixed = _extension(p, projection, harmonic=ny)
    for start, stop in _tiles(src.numel(), p):
        hidden, sh, s, d = h[start:stop], y[start:stop], src[start:stop], dst[start:stop]
        cached = gate_cache is not None and gate_cache.numel() > 0
        g = gate_cache[start:stop].view(stop-start, p["p"], p["c"]) if cached else _gate(hidden, a, p)
        tg = _gate(th[start:stop], a, p) if th is not None else None
        if ta is not None:
            extra = _gate(hidden, ta, p)
            tg = extra if tg is None else tg.add_(extra)
            del extra
        tg_ref = g if tg is None else tg
        ds = sh if ty is None else ty[start:stop].contiguous()
        n_ds = ds if ty is None else ds * parity
        n_sh = sh * parity
        need_g = nh or na
        dg = torch.empty_like(g) if need_g else g
        rev_g = torch.empty_like(g) if need_g else g
        out_x = x if dx is None else dx
        out_v = normal_v if dv is None else dv
        flags = (tx is not None, ty is not None, tg is not None, nx, need_g, nv)
        angular = reverse = None
        if ny:
            angular = (dy[start:stop],)
            angular[0].zero_()
            reverse = (torch.zeros_like(sh),)
        mixed.generated_second(x, sh, unit, g, s, d, empty, normal_v, normal_tx, ds, tg_ref,
                               out_x, dg, out_v, *(angular or ()), *flags)
        mixed.generated_second(x, n_sh, unit, g, d, s, empty, normal_v, normal_tx, n_ds, tg_ref,
                               out_x, rev_g, out_v, *(reverse or ()), *flags)
        if ny:
            angular[0].addcmul_(reverse[0], parity)
        if need_g:
            flat = dg.add_(rev_g).flatten(1)
            if nh:
                torch.mm(flat, a, out=dh[start:stop])
            if na:
                da.addmm_(flat.T, hidden)
            del flat
        del tg, tg_ref, rev_g, dg
        if (nh and ta is not None) or (na and th is not None):
            base = torch.empty_like(g)
            spec["fused_adjoint"].paired_adjoint(x, sh, g, s, d, v, empty, empty, base)
            flat = base.flatten(1)
            if nh and ta is not None:
                dh[start:stop].addmm_(flat, ta)
            if na and th is not None:
                da.addmm_(flat.T, th[start:stop])
            del flat, base
        del g
    return dx, dy, dh, da, _degree_layout(dv, p, to_degree=True) if nv else None


def _mixed_joint(x, y, h, a, src, dst, v, spec, incoming, gate_cache=None):
    from .mixed import extension

    tx, ty, th, ta = incoming
    p = spec["plan"]
    ext = extension(p, spec["projection"])
    tx = torch.zeros_like(x) if tx is None else tx.contiguous()
    ty = torch.zeros_like(y) if ty is None else ty.contiguous()
    v = _degree_layout(v, p, to_degree=False)
    dx, dv = torch.zeros_like(x), torch.zeros_like(v)
    dh, da = torch.empty_like(h), torch.zeros_like(a)
    for start, stop in _tiles(src.numel(), p):
        page = slice(start, stop)
        hidden = h[page]
        cached = gate_cache is not None and gate_cache.numel() > 0
        # Read the forward cache directly and write cotangents to a separate
        # workspace. Uncached gates have one owner and may alias that output.
        g = (gate_cache[page].view(stop-start, p["p"], p["c"]) if cached
             else _training_gate(hidden, a, p, spec))
        gate_gradient = torch.empty_like(g) if cached else g
        if th is None:
            tg = torch.zeros_like(g) if ta is None else _training_gate(hidden, ta, p, spec)
        else:
            tg = _training_gate(th[page], a, p, spec)
            if ta is not None:
                tg.flatten(1).addmm_(hidden, ta.T)
        ext.paired_mixed(x, y[page], tx, ty[page], v, src[page], dst[page], g, gate_gradient, tg, dx, dv)
        dg, base = gate_gradient.flatten(1), tg.flatten(1)
        _gate_transpose(dg, a, dh[page], spec)
        _gate_weight_adjoint(dg, hidden, da, spec)
        if ta is not None:
            _gate_transpose(base, ta, dh[page], spec, add=True)
        if th is not None:
            _gate_weight_adjoint(base, th[page], da, spec)
        del g, gate_gradient, tg, dg, base
    return dx, None, dh, da, _degree_layout(dv, p, to_degree=True)


class _Adjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, h, a, unit, src, dst, parity, v, gate_cache, spec, needed):
        ctx.set_materialize_grads(False)
        v = v.contiguous()
        ctx.save_for_backward(x, y, h, a, unit, src, dst, parity, v, gate_cache)
        ctx.spec = spec
        return _first(x, y, h, a, src, dst, v, spec, needed, gate_cache=gate_cache)

    @staticmethod
    def backward(ctx, tx, ty, th, ta):
        if torch.is_grad_enabled():
            raise RuntimeError("The paired training pilot supports through second derivatives")
        x, y, h, a, unit, src, dst, parity, v, gate_cache = ctx.saved_tensors
        operands = (x, y, h, a, v)
        declared = tuple(ctx.needs_input_grad[i] for i in (0, 1, 2, 3, 8))
        needed = required_gradients(operands, declared)
        dx, dy, dh, da, dv = _mixed(x, y, h, a, unit, src, dst, parity, v, ctx.spec, needed, (tx, ty, th, ta), gate_cache=gate_cache)
        return dx, dy, dh, da, None, None, None, None, dv, None, None, None


class Message(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, h, a, unit, src, dst, ptr, arcs, parity, spec):
        p = spec["plan"]
        out = x.new_zeros(x.shape[0], p["odim"])
        empty, hint = x.new_empty(0), src.new_empty(0)
        cache_gates = spec.get("cache_gates", False)
        gate_cache = h.new_empty((h.size(0), a.size(0))) if cache_gates else h.new_empty(0)
        for start, stop in _tiles(src.numel(), p):
            if cache_gates:
                torch.mm(h[start:stop], a.T, out=gate_cache[start:stop])
                g = gate_cache[start:stop].view(stop-start, p["p"], p["c"])
            else:
                g = _training_gate(h[start:stop], a, p, spec)
            spec["extension"].csr_forward(x, y[start:stop], unit, g, src[start:stop], dst[start:stop],
                                          empty, ptr, arcs, hint, out, start, True)
            del g
        ctx.save_for_backward(x, y, h, a, unit, src, dst, parity, gate_cache)
        ctx.spec = spec
        return out

    @staticmethod
    def backward(ctx, v):
        x, y, h, a, unit, src, dst, parity, gate_cache = ctx.saved_tensors
        needed = required_gradients((x, y, h, a), ctx.needs_input_grad[:4])
        if torch.is_grad_enabled():
            grads = _Adjoint.apply(x, y, h, a, unit, src, dst, parity, v, gate_cache, ctx.spec, needed)
        else:
            grads = _first(x, y, h, a, src, dst, v.contiguous(), ctx.spec, needed, gate_cache=gate_cache)
        return *grads, *(None,) * 7
