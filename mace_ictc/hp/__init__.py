# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Supported high-performance API; see docs/HP_API.md for full usage.

Importing this namespace never builds CUDA extensions or selects a model plan.
"""
from .operators import (
    EdgeTensorProduct, GraphMessage, PackedGraphMessage, channel_linear,
    configure_symmetric_contraction, create_symmetric_contraction, direction_harmonics, normalized_silu,
)
from .runtime import check_model, configure_model, create_model, energy_and_forces, prepare_for_export
from .periodic import PeriodicGraph, prepare_periodic
from .capacity import CapacityInference, prepare_capacity_inference
from .inference import PreparedInference, prepare_inference
from ..interfaces.omat_training import OMatTrainHP, OMatTrainingConfig, OMatTrainingTopology, prepare_omat_training
from ..interfaces.omat_dataset import OMatTrainingDataset, collate_omat_training


def load_omat(*args, **kwargs):
    """Load an official OMat density checkpoint without experiment dependencies."""
    from ..interfaces.omat_inference import load_omat as load
    return load(*args, **kwargs)


def prepare_omat_inference(*args, **kwargs):
    """Prepare bounded-cache, dynamic OMat energy/force inference (auto by default)."""
    from ..interfaces.omat_inference import prepare_omat_inference as prepare
    return prepare(*args, **kwargs)

__all__ = [
    "EdgeTensorProduct", "GraphMessage", "PackedGraphMessage", "direction_harmonics",
    "create_symmetric_contraction", "configure_symmetric_contraction", "channel_linear", "normalized_silu",
    "create_model", "check_model", "configure_model", "energy_and_forces", "prepare_for_export",
    "PeriodicGraph", "prepare_periodic", "load_omat", "prepare_omat_inference",
    "CapacityInference", "prepare_capacity_inference",
    "PreparedInference", "prepare_inference",
    "OMatTrainHP", "OMatTrainingConfig", "OMatTrainingTopology", "prepare_omat_training",
    "OMatTrainingDataset", "collate_omat_training",
]
