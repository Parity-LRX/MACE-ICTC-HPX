# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Degree-major message projection and gate for the frozen MH-1 node VJP.

A projection page contains four contiguous matrices. The scalar matrix also
holds the gates. Each higher-degree matrix has [nodes * components, channels]
shape, directly consumable by native FP32 cuBLAS in both directions.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import weakref

import torch
from ..frozen_policy import getenv
import triton
import triton.language as tl

from ...models.factorized_circuit import _generate
from .frozen_node_vjp import FrozenNodeVJP
from .node_projection import NodeProjection, ProjectedNodeUpdate
from .packed_node import PackedGate, PackedLinear


_DEGREE_CIRCUITS = {}


def _degree_circuit(plan):
    """Specialize the existing CG circuit's input addresses for frozen pages.

    Keep the polynomial, coefficients and reduction order of _generate.
    Its X and dX are now groups of [N * (2l+1), C] matrices. The smaller
    product output and its cotangent keep their original [N, M, C] layout.
    """
    pair, final = plan["pair"], plan["final"]
    compact = bool(plan.get("compact_adjoints", False))
    signature = (None if pair is None else (tuple(pair["sizes"]), pair["entries"]),
                 tuple(final["sizes"]), final["entries"], compact)
    if signature in _DEGREE_CIRCUITS:
        return _DEGREE_CIRCUITS[signature]
    source = _generate(pair, final, 16, compact, species_banked=True)
    for ell in range(4):
        mag = 2 * ell + 1
        for j in range(mag):
            i = ell * ell + j
            old = f"(n*16+{i})*C+c"
            new = f"({ell*ell}*N+n*{mag}+{j})*C+c"
            # Restrict substitution to the named loads and input adjoint.
            # Fail explicitly if the generator's addressing convention changes.
            for field in (f"x{i}=tl.load(X+{old},", f"h{i}=tl.load(H+{old},",
                          f"tl.store(Y+{old},d{i},valid)"):
                if source.count(field) != 1:
                    raise RuntimeError("Unexpected CG circuit input address")
                source = source.replace(field, field.replace(old, new))
    root = Path(os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton/cache"))
    folder = root / "independent_circuits"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, prefix="mh1_degree_",
                                     suffix=".py", delete=False) as file:
        file.write(source)
        path = Path(file.name)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _DEGREE_CIRCUITS[signature] = module.circuit
    return module.circuit


@triton.jit
def _degree_gate(X, R, Q, D, Y, DD, N, C: tl.constexpr,
                 BETA: tl.constexpr, ALPHA: tl.constexpr,
                 SCALAR: tl.constexpr, GATE: tl.constexpr,
                 VECTOR: tl.constexpr, REVERSE: tl.constexpr, TYPES=None,
                 RECOMPUTE: tl.constexpr = False):
    # Each program owns all features of one node. Keep the raw X if reverse
    # will recompute the quotient. Otherwise overwrite X with x/d as before.
    n = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, C)
    d = tl.load(D + n) * BETA + ALPHA
    q0 = tl.load(Q)
    base = n * (4 * C) + c
    residual = base
    if TYPES is not None:
        residual = tl.load(TYPES + n) * (4 * C) + c
    s = tl.load(X + base)
    if not REVERSE or RECOMPUTE:
        s = s * q0 / d
        if not RECOMPUTE:
            tl.store(X + base, s)
    z = s + tl.load(R + residual)
    prob = tl.sigmoid(z)
    if REVERSE:
        dz = tl.load(Y + n * C + c) * (prob + z * prob * (1. - prob)) * SCALAR
        if TYPES is None:
            tl.store(R + base, dz)
        ds = dz / d
        tl.store(X + base, ds * q0)
        dd = -ds * s * BETA
    else:
        tl.store(Y + n * C + c, z * prob * SCALAR)

    for ell in tl.static_range(1, 4):
        # Q concatenates 1x1, 3x3, 5x5 and 7x7 change-of-basis matrices.
        q = Q + ell * (4 * ell * ell - 1) // 3
        mag = 2 * ell + 1
        x = X + ((ell * ell + 3) * N + n * mag) * C + c
        y = Y + (ell * ell * N + n * mag) * C + c
        r = R + (4 * N + n * 3) * C + c
        gi = base + ell * C
        g = tl.load(X + gi)
        if not REVERSE or RECOMPUTE:
            g = g * q0 / d
            if not RECOMPUTE:
                tl.store(X + gi, g)
        sig = tl.sigmoid(g + tl.load(R + residual + ell * C))
        gate = sig * GATE
        if not REVERSE or RECOMPUTE:
            block = ()
            for k in tl.static_range(2 * ell + 1):
                block += (tl.load(x + k * C),)
        if REVERSE:
            dg = tl.full((C,), 0., tl.float32)
            dx = ()
            for j in tl.static_range(2 * ell + 1):
                if RECOMPUTE:
                    v = tl.full((C,), 0., tl.float32)
                    for k in tl.static_range(2 * ell + 1):
                        v += block[k] * tl.load(q + k * mag + j)
                    u = v / d
                else:
                    u = tl.load(x + j * C)
                a = u
                if VECTOR and ell == 1:
                    a += tl.load(r + j * C)
                dy = tl.load(y + j * C)
                dg += dy * a
                da = dy * gate
                if VECTOR and ell == 1:
                    tl.store(r + j * C, da)
                du = da / d
                dd -= du * u * BETA
                dx += (du,)
            dg *= sig * (1. - sig) * GATE
            if TYPES is None:
                tl.store(R + gi, dg)
            dg = dg / d
            dd -= dg * g * BETA
            tl.store(X + gi, dg * q0)
            for j in tl.static_range(2 * ell + 1):
                v = tl.full((C,), 0., tl.float32)
                for k in tl.static_range(2 * ell + 1):
                    v += dx[k] * tl.load(q + j * mag + k)
                tl.store(x + j * C, v)
        else:
            for j in tl.static_range(2 * ell + 1):
                v = tl.full((C,), 0., tl.float32)
                for k in tl.static_range(2 * ell + 1):
                    v += block[k] * tl.load(q + k * mag + j)
                a = v / d
                if not RECOMPUTE:
                    tl.store(x + j * C, a)
                if VECTOR and ell == 1:
                    a += tl.load(r + j * C)
                tl.store(y + j * C, a * gate)
    if REVERSE:
        tl.store(DD + n, tl.sum(dd, 0))


def _block(page, start, length, width):
    n = len(page)
    return page.view(-1).narrow(0, start * n, length * n).view(-1, width)


def _weight_layout():
    mode = getenv("HPX_MH1_MM_LAYOUT", "native")
    if mode not in ("native", "nn"):
        raise ValueError("Expected native or nn MH-1 GEMM layout")
    return mode


def _weight_pair(w, mode):
    """Keep a contiguous transpose only when both GEMMs request it."""
    return (w.contiguous(), w.T.contiguous()) if mode == "nn" else (w, w.T)


class _DegreeProjection:
    """Pair the alternate projection layout only with its own executor."""

    def __init__(self, stage):
        self.stage = weakref.proxy(stage)
        self.original = stage.path_projection
        self.rows, self.width = self.original.rows, self.original.width
        self.layout = _weight_layout()
        self.weights = tuple(_weight_pair(row[3].T, self.layout) for row in self.rows)

    def forward(self, raw, sl):
        if not isinstance(getattr(self.stage, 'frozen_vjp', None), _DegreeVJP):
            return self.original.forward(raw, sl)
        # The extra axis distinguishes these private pages from ordinary 2-D
        # input supplied by the exact radial fallback and direct node calls.
        n = sl.stop - sl.start
        page = raw.new_empty((n, 19, self.width // 19))
        for (mag, path_offset, offset, matrix, _), (weight, _) in zip(self.rows, self.weights, strict=True):
            width, paths = matrix.shape
            start = path_offset * len(raw) + sl.start * mag * paths
            x = raw.view(-1).narrow(0, start, n * mag * paths).view(-1, paths)
            torch.mm(x, weight, out=_block(page, offset, mag * width, width))
        return page

    def adjoint(self, destination, gradient, sl):
        if gradient.ndim == 2:
            return self.original.adjoint(destination, gradient, sl)
        n = len(gradient)
        for (mag, path_offset, offset, matrix, _), (_, weight) in zip(self.rows, self.weights, strict=True):
            width, paths = matrix.shape
            start = path_offset * len(destination) + sl.start * mag * paths
            out = destination.view(-1).narrow(0, start, n * mag * paths).view(-1, paths)
            torch.mm(_block(gradient, offset, mag * width, width), weight, out=out)


class _DegreeVJP(FrozenNodeVJP):
    def __init__(self, stage):
        # Share the frozen readout and existing selected linear operators.
        self.__dict__.update(vars(stage.frozen_vjp))
        part = stage.interaction
        self.q = torch.cat([row[-1].flatten() for row in stage.path_projection.rows])
        self.recompute_gate = getenv("HPX_MH1_RECOMPUTE_GATE", "0") == "1"
        constants = part.equivariant_nonlin.constants
        self.residual = part.linear_res
        self.gate_params = (self.channels, self.beta, self.alpha, constants[5],
                            constants[7], len(self.residual.rows) == 2)
        self.linear_layout = _weight_layout()
        self.matrices = tuple(_weight_pair(row[-1], self.linear_layout) for row in part.linear_2.rows)
        self.circuit = _degree_circuit(stage.contraction.plan)
        self.species_residual = None

    def _gate(self, message, residual, density, output, density_gradient, reverse):
        types = None
        if isinstance(residual, tuple):
            if self.gate_params[-1]:
                raise RuntimeError("Species residuals require a scalar first-stage input")
            residual, types = residual
        _degree_gate[(len(message),)](message, residual, self.q, density, output,
            density_gradient, len(message), *self.gate_params, reverse, types, self.recompute_gate,
            num_warps=8, enable_fp_fusion=False)

    def _res(self, x, transpose=False):
        n, c = len(x), self.channels
        width = 7 * c if len(self.residual.rows) == 2 else 4 * c
        out = x.new_empty((n, self.residual.input_width if transpose else width))
        for start, offset, cin, cout, mag, w in self.residual.rows:
            flat = (out if transpose else x).narrow(1, start, cin * mag)
            block = _block(x if transpose else out, offset, mag * cout, cout)
            if mag == 1:
                if transpose:
                    torch.mm(block, w.T, out=flat)
                else:
                    torch.mm(flat, w, out=block)
            elif transpose:
                flat.view(n, cin, mag).copy_((block @ w.T).view(n, mag, cin).transpose(1, 2))
            else:
                packed = flat.view(n, cin, mag).transpose(1, 2).reshape(n * mag, cin)
                torch.mm(packed, w, out=block)
        return out

    def _linear(self, x, transpose=False):
        n, c = len(x), self.channels
        out = x.new_empty((n, 16, c))
        for (offset, _, mag), w in zip(self.groups, self.matrices, strict=True):
            src = _block(x, offset, mag * c, c)
            dst = _block(out, offset, mag * c, c)
            torch.mm(src, w[int(transpose)], out=dst)
        return out

    def _pre(self, message, density, projected, *, residual=None):
        if message.ndim == 2:
            return super()._pre(message, density, projected)
        if isinstance(projected, tuple):
            # Private first-layer pages may already have their polynomial
            # input and residual. Do not project or normalize them twice.
            return projected
        res = self._res(projected) if residual is None else residual
        gated = message.new_empty((len(message), 16, self.channels))
        self._gate(message, res, density, gated, density, False)
        return self._linear(gated), res

    def _contract(self, native, sl, grad=None):
        if native.shape[1] != 16:
            return super()._contract(native, sl, grad)
        contraction = self.stage.contraction
        plan = contraction.plan
        n, _, c = native.shape
        sizes = plan["sizes"]
        m = sum(sizes)
        if grad is not None:
            parts = [part.view(n, c, size).transpose(1, 2)
                     for part, size in zip(grad.split([c * k for k in sizes], dim=1), sizes, strict=True)]
            g = torch.cat(parts, 1) if len(parts) > 1 else parts[0].contiguous()
        else:
            g = native
        out = native.new_empty((n, 16 if grad is not None else m, c))
        bank = contraction.bank
        self.circuit[(triton.cdiv(n * c, 128),)](
            native, bank, g, native, bank, self.stage.species[sl], out, n, c,
            int(grad is not None), False, False, 128, num_warps=4, enable_fp_fusion=True)
        if grad is not None:
            return out
        if m == 1:
            return out[:, 0]
        return torch.cat([v.transpose(1, 2).reshape(n, -1) for v in out.split(sizes, 1)], 1)

    def _pullback(self, message, density, normalized, gnative, needed, dprevious=None):
        if message.ndim == 2:
            return super()._pullback(message, density, normalized, gnative, needed, dprevious)
        ggate = self._linear(gnative, transpose=True)
        return self._gate_vjp(message, density, normalized, ggate, needed, dprevious)

    def _gate_vjp(self, message, density, normalized, ggate, needed, dprevious):
        ddensity = torch.empty_like(density)
        self._gate(message, normalized, density, ggate, ddensity, True)
        dprojected = self._res(normalized, transpose=True) if needed[3] else None
        values = (message, ddensity, dprevious, dprojected)
        return tuple(x if flag else None for x, flag in zip(values, needed, strict=True))


def _supported(stage):
    projection = getattr(stage, "path_projection", None)
    if not isinstance(projection, NodeProjection) or type(getattr(stage, "frozen_vjp", None)) is not FrozenNodeVJP:
        return False
    part = stage.interaction
    gate, linear, residual = part.equivariant_nonlin, part.linear_2, part.linear_res
    if (not isinstance(gate, PackedGate) or not isinstance(linear, PackedLinear)
            or not isinstance(residual, PackedLinear) or linear.biased or residual.biased
            or residual.missing_input or not stage.contraction.bank.is_contiguous()):
        return False
    c, angular, groups = part.reshape.description
    if c != 512 or angular != 16 or stage.contraction.plan["input_size"] != 16:
        return False
    expected = tuple((l*l*c, l*l, 2*l+1) for l in range(4))
    if groups != expected or tuple(r[:5] for r in linear.rows) != tuple(
            (off, off, c, c, mag) for off, _, mag in expected):
        return False
    if len(residual.rows) not in (1, 2) or residual.output_width != 19*c:
        return False
    for i, (start, offset, cin, cout, mag, w) in enumerate(residual.rows):
        if (offset, cout, mag) != ((0, 4*c, 1), (4*c, c, 3))[i]:
            return False
    if tuple((m, off, mat.size(0)) for m, _, off, mat, _ in projection.rows) != (
            (1, 0, 4*c), (3, 4*c, c), (5, 7*c, c), (7, 12*c, c)):
        return False
    tensors = [stage.contraction.bank, *(row[-1] for row in linear.rows),
               *(row[-1] for row in residual.rows),
               *(t for row in projection.rows for t in row[-2:])]
    if any(t.dtype != torch.float32 or not t.is_cuda or t.requires_grad for t in tensors):
        return False
    if any(q.shape != (mag, mag) for mag, _, _, _, q in projection.rows):
        return False
    in_size, out_size, _, start, count, _, s_active, _, g_active, _, _ = gate.constants
    return ((in_size, out_size, start, count) == (19*c, 16*c, 0, c)
            and s_active and g_active and gate.groups.tolist() == [
                [(l*l+3)*c, l*c, l*l*c, c, 2*l+1] for l in (1, 2, 3)])


@torch.no_grad()
def install_degree(plan):
    """Install both halves together, leaving unsupported and paged plans alone."""
    stages = getattr(plan, "node_stages", plan)
    if len(stages) != 2 or not all(_supported(stage) for stage in stages):
        return False
    replacements = [(_DegreeProjection(stage), _DegreeVJP(stage)) for stage in stages]
    for stage, (projection, executor) in zip(stages, replacements, strict=True):
        stage.path_projection = projection
        stage.frozen_vjp = executor
    return True


class _RetainedUpdate(torch.autograd.Function):
    """Keep a bounded prefix of first-layer pages for this evaluation only."""

    @staticmethod
    def forward(ctx, paths, density, previous, projected, stage, keep):
        ctx.set_materialize_grads(False)
        ctx.stage, ctx.keep, ctx.path_shape = stage, keep, paths.shape
        ctx.consume_cache = getenv("HPX_MH1_CONSUME_CACHE", "0") == "1"
        ctx.consumed = False
        op = stage.frozen_vjp
        table, types = (op.species_residual.lookup(stage) if op.species_residual is not None
                        else (None, None))
        features = paths.new_empty((len(paths), op.product_linear.output_width))
        energies = paths.new_empty(len(paths), dtype=torch.float64)
        saved = []
        for sl in stage.slices():
            page = stage.path_projection.forward(paths, sl)
            if table is not None:
                # Residuals are frozen for every species, including pages
                # whose activations will be recomputed in the transpose.
                inputs = op._pre(page, density[sl], None, residual=(table, types[sl]))
                if sl.stop <= keep:
                    saved.extend((page, inputs[0]))
            else:
                inputs = projected[sl]
                if sl.stop <= keep:
                    inputs = op._pre(page, density[sl], inputs)
                    saved.extend((page, *inputs))
            feature, energy = op.evaluate(page, density[sl], previous[sl], inputs, sl)
            features[sl].copy_(feature)
            energies[sl].copy_(energy)
            del page, inputs, feature, energy
        # A fully retained frame no longer needs the original path field or
        # the first projection for the VJP. The embedding is always constant.
        partial = keep < len(paths)
        ctx.save_for_backward(density, paths if partial else None,
                              projected if partial and table is None else None, table, types, *saved)
        return features, energies

    @staticmethod
    def backward(ctx, dfeatures, denergy):
        if torch.is_grad_enabled():
            raise RuntimeError("Frozen node fusion supports inference first derivatives")
        if ctx.consume_cache:
            if ctx.consumed:
                raise RuntimeError("The private frozen MH-1 activation cache was already consumed")
            ctx.consumed = True
        stage = ctx.stage
        density, paths, projected, table, types, *saved = ctx.saved_tensors
        pages = iter(saved)
        needed = ctx.needs_input_grad[:4]
        dpaths = density.new_empty(ctx.path_shape) if needed[0] else None
        ddensity = torch.empty_like(density) if needed[1] else None
        for sl in stage.slices():
            if sl.stop <= ctx.keep:
                quotient, native = next(pages), next(pages)
                # Only private projection buffers can be writable. The SC
                # input and species table are read-only even on a single VJP.
                page = quotient if ctx.consume_cache else quotient.clone()
                if table is None:
                    residual = next(pages)
                    inputs = (native, residual if ctx.consume_cache else residual.clone())
                else:
                    inputs = (native, (table, types[sl]))
            else:
                page = stage.path_projection.forward(paths, sl)
                inputs = (projected[sl] if table is None else
                          stage.frozen_vjp._pre(page, density[sl], None, residual=(table, types[sl])))
            _, result = stage.frozen_vjp.vjp(
                page, density[sl], None, inputs, sl, needed,
                None if dfeatures is None else dfeatures[sl],
                None if denergy is None else denergy[sl])
            if dpaths is not None:
                stage.path_projection.adjoint(dpaths, result[0], sl)
            if ddensity is not None:
                ddensity[sl].copy_(result[1])
            del result, inputs, page
        return dpaths, ddensity, None, None, None, None


def retained_update(paths, density, previous, projected, stage):
    """Optional first-stage dispatch for a direct, non-exchanged full graph.

    The caller excludes capacity and MPI schedules. Count only complete pages
    under the explicit saved-activation byte limit, including the tail page.
    """
    budget = int(getenv("HPX_MH1_NODE_CACHE_BYTES", "0"))
    op = getattr(stage, "frozen_vjp", None)
    if (budget > 0 and isinstance(op, _DegreeVJP) and op.readout.linear
            and isinstance(stage.path_projection, _DegreeProjection)
            and not previous.requires_grad and not projected.requires_grad
            and len(op.residual.rows) == 1 and stage.page > 0
            and len(paths) == stage.energy_nodes == stage.owned_nodes == len(stage.species)
            and paths.dtype == projected.dtype == density.dtype == torch.float32):
        # The bridge may read R from a frozen table shared by all rows.
        fields = 19 + 16 + (4 if op.species_residual is None else 0)
        rows = budget // (fields * op.channels * paths.element_size())
        keep = len(paths) if rows >= len(paths) else (rows // stage.page) * stage.page
        if keep:
            return _RetainedUpdate.apply(paths, density, previous, projected, stage, keep)
    return ProjectedNodeUpdate.apply(paths, density, previous, projected, stage)
