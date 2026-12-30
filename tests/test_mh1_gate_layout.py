"""MH-1 gate recognition for checkpoints using either sigmoid spelling."""
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

pytest.importorskip("triton")
from mace_ictc.interfaces.mh1_inference.packed_node import _gate_layout


def gate(activation):
    return SimpleNamespace(_act_scalar=F.silu, _act_gate=activation, _layout_is_ir_mul=False,
                           _scalar_cst=1.2, _gate_cst=1.8, _s_start=0, _s_len=4, _g_start=4,
                           _gated_info=[(8, 4, 3, 4, 0)], irreps_out=SimpleNamespace(dim=16))


def test_mace_functional_sigmoid_keeps_the_same_layout_and_scale():
    expected = ((0, 4, 1.2, True), ((8, 4, 4, 4, 3, 1.8, True),))
    assert _gate_layout(gate(F.sigmoid)) == _gate_layout(gate(torch.sigmoid)) == expected
    with pytest.raises(ValueError, match="Unsupported checkpoint gate activation"):
        _gate_layout(gate(torch.tanh))
