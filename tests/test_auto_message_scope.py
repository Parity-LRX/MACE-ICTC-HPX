# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Same-thread, same-graph nesting of ordinary auto inference scopes."""

from contextlib import nullcontext
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mace_ictc.hp import auto_messages


class _Graph:
    # Scopes keep weak references to the actual graph object.
    num_bonds = 17


@pytest.fixture
def frame(monkeypatch):
    native = SimpleNamespace(_host_lock=RLock(), _auto_messages_enabled=True,
                             _c64_capacity_guard=True, _auto_message_scope=None)
    backend = SimpleNamespace(native=native)
    kind, budget = Mock(return_value=True), Mock(return_value=4096)
    monkeypatch.setattr(auto_messages, "_kind", kind)
    monkeypatch.setattr(auto_messages, "_first_budget", budget)
    return backend, _Graph(), object(), kind, budget


@pytest.mark.parametrize("case", ["unsupported", "stress", "disabled", "unguarded", "empty"])
@pytest.mark.parametrize("fail", [False, True])
def test_ineligible_inner_scope_hides_then_restores_outer(frame, monkeypatch, case, fail):
    backend, graph, exchange, kind, budget = frame
    native = backend.native
    with auto_messages.message_scope(backend, graph, exchange, stress=False):
        outer = native._auto_message_scope
        assert outer.matches(graph, exchange, False) and outer.first_budget == 4096
        with monkeypatch.context() as nested:
            if case == "unsupported":
                nested.setattr(kind, "return_value", None)
            elif case == "disabled":
                nested.setattr(native, "_auto_messages_enabled", False)
            elif case == "unguarded":
                nested.setattr(native, "_c64_capacity_guard", False)
            elif case == "empty":
                nested.setattr(graph, "num_bonds", 0)
            check = pytest.raises(RuntimeError, match="nested frame") if fail else nullcontext()
            with check:
                with auto_messages.message_scope(backend, graph, exchange, stress=case == "stress"):
                    assert native._auto_message_scope is None
                    if fail:
                        raise RuntimeError("nested frame")
        assert native._auto_message_scope is outer
        assert kind.call_count == (2 if case == "unsupported" else 1)
        budget.assert_called_once_with(backend, graph, exchange)
    assert native._auto_message_scope is None


def test_nested_prefix_uses_its_own_exchange_and_restores_after_outer_error(frame):
    backend, graph, exchange, kind, budget = frame
    native = backend.native
    prefix = object()
    with pytest.raises(RuntimeError, match="outer frame"):
        with auto_messages.message_scope(backend, graph, exchange, stress=False):
            outer = native._auto_message_scope
            kind.return_value = False
            with auto_messages.message_scope(backend, graph, prefix, stress=False):
                inner = native._auto_message_scope
                assert inner is not outer and not inner.complete and inner.first_budget == 0
                assert inner.matches(graph, prefix, False)
                assert not inner.matches(graph, exchange, False)
                assert not inner.matches(graph, prefix, True)
                assert not inner.matches(graph, prefix, False, recorder=object())
            assert native._auto_message_scope is outer
            raise RuntimeError("outer frame")
    assert native._auto_message_scope is None
    budget.assert_called_once_with(backend, graph, exchange)


@pytest.mark.parametrize("stage", ["kind", "budget"])
def test_failed_scope_entry_restores_outer(frame, stage):
    backend, graph, exchange, kind, budget = frame
    native = backend.native

    def failure(*args):
        assert native._auto_message_scope is None
        raise RuntimeError("scope setup")

    with auto_messages.message_scope(backend, graph, exchange, stress=False):
        outer = native._auto_message_scope
        target = kind if stage == "kind" else budget
        target.side_effect = failure
        with pytest.raises(RuntimeError, match="scope setup"):
            with auto_messages.message_scope(backend, graph, exchange, stress=False):
                pytest.fail("Failed admission must not execute the nested frame")
        assert native._auto_message_scope is outer
    assert native._auto_message_scope is None
