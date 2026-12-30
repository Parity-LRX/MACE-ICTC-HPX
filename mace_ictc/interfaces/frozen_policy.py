# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Graph-local defaults for frozen OMat/MH-1 execution.

The environment remains untouched. A prepared plan snapshots explicit switches
and its eligible defaults, then restores those settings only while constructing
or executing that plan. Training and owner/halo pages do not inherit defaults.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import os
from types import MappingProxyType


_PREFIXES = ("HPX_OMAT_", "HPX_MH1_", "HPX_FROZEN_NODE_")
_CURRENT = ContextVar("hpx_frozen_inference_settings", default=None)


@dataclass(frozen=True)
class Settings:
    values: object
    automatic: bool
    explicit: frozenset

    def snapshot(self):
        return Settings(MappingProxyType(dict(self.values)), self.automatic, self.explicit)

    def explicit_only(self):
        """Keep this plan's original overrides when retiring local-only defaults."""
        return Settings({key: self.values[key] for key in self.explicit}, False, self.explicit)


def _defaults(kind):
    result = dict(HPX_FROZEN_NODE_FUSION="1", HPX_FROZEN_NODE_GEMM="1")
    if kind == "mh1":
        for key in ("VECTOR_STORES", "SHIFT_WORKSPACE", "SINGLE_SWEEP", "DEGREE_NODES", "BRIDGE",
                    "VECTOR_SPLINE", "DESTINATION_REVERSE", "CONSUME_CACHE", "SPLINE_SPECIES",
                    "SPECIES_RESIDUAL", "RECOMPUTE_GATE", "PACK_CARTESIAN", "PRECONTRACT",
                    "RECEIVER_DX", "RECEIVER_STAGE", "VECTOR_GEOMETRY", "SPLINE_ARCS",
                    "OCCUPIED_CELLS"):
            result["HPX_MH1_" + key] = "1"
        result.update(HPX_MH1_TERMINAL_WARPS="4", HPX_MH1_JOINT_LAST="seed",
                      HPX_MH1_STAGE_EXTRA="both", HPX_MH1_NODE_PAGE="10752",
                      HPX_MH1_MM_LAYOUT="nn", HPX_MH1_NODE_CACHE_BYTES=str(1792 << 20),
                      HPX_MH1_SPLINE_PACK_BYTES=str(768 << 20))
    elif kind == "omat":
        result["HPX_FROZEN_NODE_READOUT_FUSION"] = "1"
        options = dict(VECTOR_HARMONICS=1, BRIDGE_PLANES=1, FUSED_MESSAGE=1,
            VECTOR_GATES=1, FIRST_FUSION=1, PACKED_MOMENTS=1, FROZEN_ENDPOINTS=1,
            RECEIVER_CHANNELS=32, RECEIVER_REVERSE=4, STREAM_GEOMETRY=0, L2_GATES=0,
            ADAPTIVE_DEGREE=4, REVERSE_STASH=48, REVERSE_STF=0, GEOMETRY=1,
            BATCH_ADJOINT=0, PROJECT_PAIR=0, FIRST_VECTOR_REVERSE=0,
            MERGE_HORNER=0, LOCAL_ORDER=0, ORIENT_INCIDENCE=0, ANGULAR_MOMENTS=0,
            COMPACT_PREVIOUS=1, TERMINAL_SEED=1, FIRST_VECTOR=1, REVERSE_TILE=64,
            GATE_SCHEDULE="prefetch", RECEIVER_CONTRACT=1, FIRST_GROUPED=1,
            FIRST_DIRECT_REVERSE=0, FIRST_GROUPED_REVERSE=1, EDGE_STAGE=6,
            HALF_CUBIC=6, THIRDS=0, NORMALIZED_CIRCUIT=1, DEGREE_NODES=1,
            NODE_PAGE=32768, FIRST_SENDER_SPAN=8, WINDOW_FOLD=1, RECEIVER_ORDER=1,
            BRIDGE=1, TERMINAL_DEGREE=1, FORWARD_RESIDENCY=1,
            FP32_HIDDEN_READOUT=1, DIRECT_FIRST_OUTPUT=1)
        result.update({"HPX_OMAT_" + key: str(value) for key, value in options.items()})
    else:
        raise ValueError("Expected omat or mh1 frozen settings")
    return result


def resolve(kind, *, eligible):
    """Explicit choices win, including the original node-fusion opt-out."""
    mode = os.environ.get("HPX_PRETRAINED_FUSION", "1")
    if mode not in ("0", "1"):
        raise ValueError("HPX_PRETRAINED_FUSION must be 0 or 1")
    explicit = {key: value for key, value in os.environ.items() if key.startswith(_PREFIXES)}
    automatic = eligible and mode == "1" and explicit.get("HPX_FROZEN_NODE_FUSION") != "0"
    values = _defaults(kind) if automatic else {}
    values.update(explicit)
    return Settings(values, automatic, frozenset(explicit))


@contextmanager
def scope(settings):
    token = _CURRENT.set(settings)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def getenv(name, default=None):
    """Read a captured frozen switch; other environment reads stay ordinary."""
    current = _CURRENT.get()
    if current is not None and name.startswith(_PREFIXES):
        return current.values.get(name, default)
    return os.environ.get(name, default)


def fingerprint():
    """Include option provenance since automatic dependents may fall back."""
    current = _CURRENT.get()
    values = current.values if current is not None else os.environ
    pinned = current.explicit if current is not None else values
    return tuple(sorted((key, value, key in pinned) for key, value in values.items()
                        if key.startswith(("HPX_OMAT_", "HPX_FROZEN_NODE_"))))


def automatic():
    current = _CURRENT.get()
    return bool(current is not None and current.automatic)


def explicit(name):
    current = _CURRENT.get()
    return name in (current.explicit if current is not None else os.environ)


def compatible(name, fallback, enabled):
    """Drop an automatic dependent option when its prerequisite is absent."""
    if automatic() and not enabled and not explicit(name):
        return fallback
    return getenv(name, fallback)


def limit_default(name, limit):
    """Reduce an automatic cache without overriding an explicit byte limit."""
    current = _CURRENT.get()
    if (current is not None and current.automatic and name not in current.explicit
            and isinstance(current.values, dict) and name in current.values):
        current.values[name] = str(min(int(current.values[name]), max(0, int(limit))))


def install_nodes(stages, operation):
    """Install all node executors together, retaining unsupported defaults."""
    try:
        replacements = [operation(stage) for stage in stages]
    except ValueError:
        if not automatic() or explicit("HPX_FROZEN_NODE_FUSION"):
            raise
        return False
    for stage, executor in zip(stages, replacements, strict=True):
        stage.frozen_vjp = executor
    return True


def _eligible(kind, model, graph):
    """Match validated backbones and complete ownership, never element counts."""
    import torch

    if model is None or graph is None or not hasattr(model, "parameters"):
        return False
    sample = next(model.parameters(), None)
    if (sample is None or not sample.is_cuda or sample.dtype != torch.float32
            or model.training or any(p.requires_grad for p in model.parameters())
            or torch.is_autocast_enabled("cuda")):
        return False
    if kind == "mh1":
        n = graph["positions"].size(0)
        local = (graph.get("_frozen_local", True) and graph.get("_capacity_layer_atoms") is None
                 and graph.get("owned_nodes", n) == n)
        return bool(local and len(model.convolutions) == 2 and model.edge_lmax == 3
                    and model.embedding_table.size(1) == 512)
    n = graph.num_atoms
    core = model.core
    return bool(getattr(graph, "_frozen_local", True)
                and getattr(graph, "_capacity_layer_atoms", None) is None
                and getattr(graph, "_owned_nodes", n) == n
                and core.channels == 128 and len(core.interactions) == 2
                and core.ictd_fix_edge_lmax == 3
                and all(layer.target_lmax == 3 for layer in core.interactions)
                and core.products[0].target_lmax == 1
                and core.products[1].target_lmax == 0)


def factory(kind):
    def decorate(function):
        @wraps(function)
        def prepare(model, graph, *args, **kwargs):
            settings = resolve(kind, eligible=_eligible(kind, model, graph))
            with scope(settings):
                plan = function(model, graph, *args, **kwargs)
            plan._frozen_settings = settings.snapshot()
            return plan
        return prepare
    return decorate


def constructor(kind):
    def decorate(function):
        @wraps(function)
        def prepare(self, model, graph, *args, _demote_settings=None, **kwargs):
            settings = (_demote_settings.explicit_only() if _demote_settings is not None else
                        resolve(kind, eligible=_eligible(kind, model, graph)))
            with scope(settings):
                function(self, model, graph, *args, **kwargs)
            self._frozen_settings = settings.snapshot()
        return prepare
    return decorate


def plan_call(function):
    @wraps(function)
    def evaluate(self, *args, **kwargs):
        settings = getattr(self, "_frozen_settings", None)
        if settings is None:
            return function(self, *args, **kwargs)
        with scope(settings):
            return function(self, *args, **kwargs)
    return evaluate


def _node_cache_limit(plan, stages, values):
    """Only the direct MH-1 degree projection can retain node activations."""
    if not stages or not getattr(plan, "_frozen_local", False):
        return 0
    stage = stages[0]
    projection = getattr(stage, "path_projection", None)
    op = getattr(stage, "frozen_vjp", None)
    if projection is None or op is None:
        return 0
    from .mh1_inference.frozen_degree import _DegreeProjection, _DegreeVJP

    if (isinstance(op, _DegreeVJP) and isinstance(projection, _DegreeProjection)
            and op.readout.linear and len(op.residual.rows) == 1 and stage.page > 0
            and stage.energy_nodes == stage.owned_nodes == len(stage.species)):
        return max(0, int(values.get("HPX_MH1_NODE_CACHE_BYTES", "0")))
    return 0


def omat_window_diagnostics(plan):
    """Follow the installed first and terminal operators, including bridge copies."""
    table = getattr(plan, "table_plan", None)
    nodes = table if table is not None else getattr(plan, "live_plan", None)
    bridge = getattr(table, "bridge", None)
    folded = getattr(bridge, "folded", getattr(table, "folded_first", None))
    first = getattr(folded, "windows", None)
    if first is None:
        first = (getattr(nodes, "first_windows", None) if nodes is not None
                 else getattr(plan, "unpaged_first_windows", None))
    stages = getattr(table, "stages", ())
    last = getattr(bridge, "last", stages[-1] if stages else None)
    return first, dict(
        window_fold=getattr(first, "folded_weights", None) is not None,
        receiver_order=(getattr(last, "window_schedule", None) is not None
                        and getattr(last, "ordered_joint", None) is not None))


def diagnostics(plan):
    """Report installed operators, rather than inferring fusion from tile count."""
    if plan is None:
        return {}
    settings = getattr(plan, "_frozen_settings", None)
    table = getattr(plan, "table_plan", None)
    nodes = table if table is not None else getattr(plan, "live_plan", None)
    stages = getattr(plan, "node_stages", ()) if nodes is None else getattr(nodes, "stages", ())
    values = {} if settings is None else settings.values
    storage = getattr(plan, "radial_storage", {})
    windows = omat_window_diagnostics(plan)[1] if hasattr(plan, "table_plan") else {}
    return dict(default_enabled=bool(settings is not None and settings.automatic),
        node_vjp=[type(getattr(stage, "frozen_vjp", None)).__name__ for stage in stages],
        bridge=bool(getattr(plan, "bridge_stages", None) if nodes is None else
                    getattr(nodes, "bridge", None)),
        vector_spline=bool(getattr(plan, "vector_spline", False)),
        node_page=(getattr(stages[0], "page", None) if nodes is None and stages else
                   getattr(plan, "options", {}).get("node_page")),
        node_cache_limit_bytes=(_node_cache_limit(plan, getattr(plan, "bridge_stages", None) or stages,
                                                values) if nodes is None else 0),
        vector_pack_bytes=storage.get("vector_pack_bytes", 0),
        radial_route=storage.get("route"), **windows)
