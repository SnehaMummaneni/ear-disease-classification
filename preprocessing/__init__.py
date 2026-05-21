# preprocessing/__init__.py
# Makes preprocessing a Python package
# Exposes the most commonly used functions
# so you can write:
#   from preprocessing import full_preprocess
# instead of:
#   from preprocessing.pipeline import full_preprocess

from .pipeline import (
    full_preprocess,
    apply_clahe,
    apply_gamma_correction,
    enhance_green_channel,
    apply_unsharp_mask,
    augmentation_pipeline,
    resize_only,
    build_processed_dataset,
)

__all__ = [
    "full_preprocess",
    "apply_clahe",
    "apply_gamma_correction",
    "enhance_green_channel",
    "apply_unsharp_mask",
    "augmentation_pipeline",
    "resize_only",
    "build_processed_dataset",
]

__version__ = "1.0.0"
__author__  = "Sneha Mummaneni and Bhumi Singh"