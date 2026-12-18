"""SPHINQS: Swapping Propensity and Hinge Identification from Query Sequence."""

from .hinge_predictor import (
    HINGE_PROPENSITY,
    HingeBiLSTM,
    HingeCNN,
    compute_propensity_tensor,
    load_hinge_models,
    mask_to_bounds,
    predict_hinge_consensus,
)
from .pipeline import run_sphinqs_pipeline
from .swap_classifier import (
    SwapCNN,
    calibrate_platt,
    load_platt_coef,
    load_swap_model,
    masked_fraction,
    predict_swap,
)

__all__ = [
    "HINGE_PROPENSITY",
    "HingeBiLSTM",
    "HingeCNN",
    "SwapCNN",
    "calibrate_platt",
    "compute_propensity_tensor",
    "load_hinge_models",
    "load_platt_coef",
    "load_swap_model",
    "mask_to_bounds",
    "masked_fraction",
    "predict_hinge_consensus",
    "predict_swap",
    "run_sphinqs_pipeline",
]
