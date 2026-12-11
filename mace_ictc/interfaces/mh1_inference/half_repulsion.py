"""Checkpoint ZBL energy and radial derivative on undirected half-bonds."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _repulsion(R, P, K, E, DR, length, p: tl.constexpr, c0: tl.constexpr, c1: tl.constexpr,
               c2: tl.constexpr, c3: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    r = tl.load(R + index, index < length, other=1.0)
    pair = tl.load(P + index, index < length, other=0)
    inner = tl.load(K + pair * 3, index < length, other=1.0)
    prefactor = tl.load(K + pair * 3 + 1, index < length, other=0.0)
    cutoff = tl.load(K + pair * 3 + 2, index < length, other=1.0)
    u = r / cutoff
    valid = (index < length) & (u < 1.0)
    # Evaluate all terms in FP64, including the screening exponents.
    x = r * inner
    v0 = c0 * libdevice.exp(-3.2 * x)
    v1 = c1 * libdevice.exp(-0.9423 * x)
    v2 = c2 * libdevice.exp(-0.4028 * x)
    v3 = c3 * libdevice.exp(-0.2016 * x)
    screen = v0 + v1 + v2 + v3
    ds = inner * (-3.2 * v0 - 0.9423 * v1 - 0.4028 * v2 - 0.2016 * v3)
    low = tl.full((block,), 1.0, tl.float64)
    for _ in tl.static_range(p - 1):
        low *= u
    up = low * u
    envelope = 1.0 + up * (-0.5 * (p + 1) * (p + 2) + u * (p * (p + 2) - 0.5 * p * (p + 1) * u))
    slope = -0.5 * p * (p + 1) * (p + 2) * low * (1.0 - u) * (1.0 - u) / cutoff
    inv = 1.0 / r
    base = prefactor * inv
    energy = base * screen * envelope
    radius_adjoint = base * ((ds - screen * inv) * envelope + screen * slope)
    tl.store(E + index, tl.where(valid, energy, 0.0), index < length)
    tl.store(DR + index, tl.where(valid, radius_adjoint, 0.0), index < length)


class _Repulsion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, radii, pairs, bank, constants):
        energy, derivative = torch.empty_like(radii), torch.empty_like(radii)
        if radii.numel():
            _repulsion[(triton.cdiv(radii.numel(), 128),)](radii, pairs, bank, energy, derivative,
                                                         radii.numel(), *constants, 128)
        ctx.save_for_backward(derivative)
        return energy

    @staticmethod
    def backward(ctx, grad):
        derivative, = ctx.saved_tensors
        return derivative * grad, None, None, None


class HalfRepulsion:
    def __init__(self, model, graph):
        native = model.native
        repulsion = native.pair_repulsion_fn
        if type(repulsion).__name__ != "ZBLBasis":
            raise ValueError("The frozen half-bond repulsion expects the checkpoint's ZBLBasis")
        numbers = native.atomic_numbers
        z = numbers.double()
        screening = z.pow(repulsion.a_exp.double())
        inverse_length = (screening[:, None] + screening) / (repulsion.a_prefactor.double() * 0.529)
        prefactor = 14.3996 * z[:, None] * z
        radii = repulsion.covalent_radii[numbers].double()
        self.bank = torch.stack((inverse_length, prefactor, radii[:, None] + radii), dim=-1).contiguous()
        self.constants = (int(repulsion.p), *repulsion.c.double().tolist())
        if self.constants[0] < 1:
            raise ValueError("The ZBL envelope requires a positive polynomial order")
        left, right = graph.half.edges
        self.pairs = (graph.species[left] * len(numbers) + graph.species[right]).int()
        self.endpoints = left, right
        self.nodes = graph.species.numel()

    def __call__(self, radii):
        return _Repulsion.apply(radii, self.pairs, self.bank, self.constants).sum(dtype=torch.float64)

    def atomic_energy(self, radii):
        values = .5 * _Repulsion.apply(radii, self.pairs, self.bank, self.constants)
        atomic = values.new_zeros(self.nodes)
        atomic.index_add_(0, self.endpoints[0], values)
        return atomic.index_add_(0, self.endpoints[1], values)
