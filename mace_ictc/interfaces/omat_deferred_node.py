# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""One-evaluation first-node checkpoints for a joined OMat owner-page VJP.

For first-node outputs (h(x), e(x)) and projection U h, a last sweep supplies
local seeds (s_h, s_e), and rank reverse supplies lambda for U h. Replaying the
last sweep with independent h/e leaves only its direct geometry derivative.
The first sweep then receives (U.T lambda + s_h, s_e). Thus the original node
VJP evaluates J_h.T (U.T lambda + s_h) + J_e.T s_e exactly once. In real
arithmetic this equals the two separate node VJPs. FP32 addition order changes
and must pass the existing model force criterion; no precision is reduced.

This primitive owns no graph, model, page key, geometry or transport. Its
caller owns admission, one controller per page per evaluation, and cleanup on
failure. Uncached pages retain their original path. Only first derivatives
and one joint last backward followed by one first-VJP backward are supported.
"""

import torch


def _outputs(features, energy0):
    if (not torch.is_tensor(features) or features.ndim != 2
            or features.dtype not in (torch.float32, torch.float64)
            or not torch.is_tensor(energy0) or energy0.shape != (features.size(0),)
            or energy0.dtype != torch.float64 or energy0.device != features.device):
        raise ValueError("Expected FP32/FP64 node features [N,S] and matching FP64 energy0 [N]")


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, token, owner):
        ctx.set_materialize_grads(False)
        ctx.owner = owner
        # The checkpoint is overwritten by seeds in backward. Neither output
        # may alias it or the original projection's node outputs.
        features = owner._features.clone()
        energy0 = owner._energy0.clone()
        owner._phase = "replayed"
        return features, energy0

    @staticmethod
    def backward(ctx, dfeatures, denergy0):
        if torch.is_grad_enabled():
            raise RuntimeError("Deferred OMat node checkpoints support first derivatives")
        ctx.owner._store_seeds(dfeatures, denergy0)
        # The token makes the two outputs differentiable, but this sweep
        # deliberately contributes no first-node geometry derivative.
        return None, None


class _Inject(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, energy0, owner):
        ctx.set_materialize_grads(False)
        ctx.owner = owner
        owner._phase = "injected"
        # Identity views preserve the recomputed original node operator.
        return features, energy0

    @staticmethod
    def backward(ctx, dfeatures, denergy0):
        if torch.is_grad_enabled():
            raise RuntimeError("Deferred OMat node checkpoints support first derivatives")
        merged_features, merged_energy0 = ctx.owner._merge_seeds(dfeatures, denergy0)
        return merged_features, merged_energy0, None


class _FirstNodeVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, message, density, previous, placeholder, stage, state_width):
        ctx.set_materialize_grads(False)
        ctx.stage = stage
        # Keep exactly the original NodeUpdate input order and saved tensors.
        # Only the unused primal outputs are replaced; backward replays the
        # actual nonlinear stage at these real message/density values.
        ctx.save_for_backward(message, density, previous, placeholder)
        return (message.new_zeros((message.size(0), state_width)),
                message.new_zeros((message.size(0),), dtype=torch.float64))

    @staticmethod
    def backward(ctx, dfeatures, denergy0):
        if torch.is_grad_enabled():
            raise RuntimeError("Deferred OMat node checkpoints support first derivatives")
        from .mh1_inference.paged import _NodeUpdate

        # NodeUpdate reads only the first four needs_input_grad entries. Its
        # fifth return is the stage's None; append one for state_width.
        return (*_NodeUpdate.backward(ctx, dfeatures, denergy0), None)


def first_node_vjp(message, density, previous, placeholder, stage, state_width):
    """Make VJP-only first-node outputs without evaluating the forward stage.

    Call ONLY for a seeded PageFirstNodeState in the first_vjp sweep. Pass the
    returned pair through state.inject, then through the original LINEAR owner
    projection that immediately raises FeatureVJP. These are dummy primals and
    must never reach physical readouts, transport or a nonlinear consumer.

    The projection's Jacobian is value-independent. Backward delegates to the
    unmodified NodeUpdate.backward with identical real inputs and their first
    four gradient flags, so its nonlinear node replay still executes once.
    Production features are FP32; FP64 inputs remain FP64 for reference tests.
    Energy output/seed is always FP64. No additional checkpoint is retained.
    """
    if type(state_width) is not int or state_width < 1:
        raise ValueError("VJP-only node state_width must be a positive integer")
    inputs = message, density, previous, placeholder
    if (not torch.is_tensor(message) or message.ndim != 2
            or message.dtype not in (torch.float32, torch.float64)
            or any(not torch.is_tensor(value) or value.ndim != 2
                   or value.size(0) != message.size(0) or value.device != message.device
                   or value.dtype != message.dtype or value.is_inference() for value in inputs)):
        raise ValueError("Expected matching FP32/FP64 real first-node inputs [N,D]")
    if (torch.is_inference_mode_enabled() or not torch.is_grad_enabled()
            or not any(value.requires_grad for value in inputs)):
        raise ValueError("VJP-only first-node outputs require a differentiable geometry tape")
    return _FirstNodeVJP.apply(*inputs, stage, state_width)


class PageFirstNodeState:
    """Capture -> last replay/backward -> first injection/backward, once.

    ``capture`` detaches and clones both outputs. ``replay(token)`` requires a
    differentiable token from the current geometry, such as harmonics; the
    token's gradient is None. It returns independent outputs. Its single
    backward replaces the private primal storage with local feature/energy
    seeds. ``inject`` wraps freshly recomputed original node outputs and joins
    those seeds with the rank-return projection VJP in its single backward.

    The private bank is consumed in place, so merging needs no additional
    feature-sized allocation. Persistent payload is N*S*feature.element_size()
    + 8*N bytes: production FP32 is 4*N*S + 8*N. Last replay's clones belong
    in the active page working set. A consumed controller cannot be reused in
    a later step; create a new controller even if topology is unchanged.
    """

    def __init__(self):
        self._phase = "empty"
        self._features = self._energy0 = None
        self._shape = self._feature_dtype = self._device = None

    @property
    def phase(self):
        return self._phase

    @property
    def nbytes(self):
        return sum(value.numel()*value.element_size()
                   for value in (self._features, self._energy0) if value is not None)

    @property
    def state_width(self):
        if self._shape is None:
            raise RuntimeError("Deferred node features have not been captured")
        return self._shape[1]

    def _expect(self, phase):
        if self._phase != phase:
            raise RuntimeError(f"Expected deferred node phase {phase}, got {self._phase}")

    def _recording(self):
        if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
            raise ValueError("Deferred node replay/injection requires autograd enabled")

    def capture(self, features, energy0):
        self._expect("empty")
        _outputs(features, energy0)
        if torch.is_inference_mode_enabled() or features.is_inference() or energy0.is_inference():
            raise ValueError("Deferred node checkpoints require ordinary tensors")
        # Commit only after both allocations succeed. No projection tape or
        # caller-owned tensor storage survives in this controller.
        first = features.detach().clone(memory_format=torch.contiguous_format)
        energy = energy0.detach().clone(memory_format=torch.contiguous_format)
        self._features, self._energy0 = first, energy
        self._shape, self._feature_dtype, self._device = features.shape, features.dtype, features.device
        self._phase = "captured"
        return self

    def replay(self, token):
        self._expect("captured")
        self._recording()
        if (not torch.is_tensor(token) or not token.requires_grad or not token.is_floating_point()
                or token.device != self._device or token.is_inference()):
            raise ValueError("Expected a differentiable token from the current page geometry")
        return _Replay.apply(token, self)

    def inject(self, features, energy0):
        self._expect("seeded")
        self._recording()
        _outputs(features, energy0)
        if (features.shape != self._shape or features.dtype != self._feature_dtype
                or features.device != self._device or not features.requires_grad or not energy0.requires_grad
                or features.is_inference() or energy0.is_inference()):
            raise ValueError("Expected matching, differentiable recomputed first-node outputs")
        return _Inject.apply(features, energy0, self)

    def _check_seed(self, value, storage, name):
        if value is not None and (value.shape != storage.shape or value.dtype != storage.dtype
                                  or value.device != storage.device):
            raise ValueError(f"Incompatible deferred node {name} seed")

    def _store_seeds(self, dfeatures, denergy0):
        self._expect("replayed")
        self._check_seed(dfeatures, self._features, "feature")
        self._check_seed(denergy0, self._energy0, "energy0")
        if dfeatures is None:
            self._features.zero_()
        else:
            self._features.copy_(dfeatures)
        if denergy0 is None:
            self._energy0.zero_()
        else:
            self._energy0.copy_(denergy0)
        self._phase = "seeded"

    def _merge_seeds(self, dfeatures, denergy0):
        self._expect("injected")
        self._check_seed(dfeatures, self._features, "feature")
        self._check_seed(denergy0, self._energy0, "energy0")
        if dfeatures is not None:
            self._features.add_(dfeatures)
        if denergy0 is not None:
            self._energy0.add_(denergy0)
        features, energy0 = self._features, self._energy0
        self._features = self._energy0 = None
        self._phase = "consumed"
        return features, energy0

    def close(self):
        """Release an unused/failed evaluation's checkpoint; never reuse it."""
        self._features = self._energy0 = None
        self._phase = "closed"
