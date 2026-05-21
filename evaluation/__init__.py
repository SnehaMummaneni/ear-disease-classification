# evaluation/__init__.py
# Makes evaluation a Python package
# Exposes all evaluation functions directly

from .evaluate       import run_evaluation
from .predict_single import predict
from .roc_curves     import plot_roc_curves, plot_pr_curves
from .cross_validation import run_cross_validation

__all__ = [
    "run_evaluation",
    "predict",
    "plot_roc_curves",
    "plot_pr_curves",
    "run_cross_validation",
]

__version__ = "1.0.0"