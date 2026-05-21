# training/__init__.py
# Makes training a Python package
# Exposes the train function directly

from .train import train_model

__all__ = ["train_model"]

__version__ = "1.0.0"