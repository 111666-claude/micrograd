"""Compatibility alias module: the optimizer implementation lives in
:mod:`micrograd.optim` (the PyTorch-style location)."""

from micrograd.optim import (  # noqa: F401
    STATE_FORMAT,
    Optimizer,
    SGD,
    unique_parameters,
)

__all__ = ["Optimizer", "SGD", "unique_parameters", "STATE_FORMAT"]
