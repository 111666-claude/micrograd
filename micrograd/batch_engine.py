"""Compatibility alias module for the array-backed batch engine.

The canonical implementation lives in :mod:`micrograd.batch`; this module
re-exports its public API under the conventional ``batch_engine`` name and
adds the unified :func:`micrograd.engine.batch_backward` dispatcher.
"""

from micrograd.batch import (
    BatchValue,
    BValue,
    BatchTensor,
    Batch,
    BatchEngine,
    batch_backward,
    zero_grads,
    collect_grads,
)
from micrograd.engine import batch_backward as unified_batch_backward

__all__ = [
    "BatchValue",
    "BValue",
    "BatchTensor",
    "Batch",
    "BatchEngine",
    "batch_backward",
    "unified_batch_backward",
    "zero_grads",
    "collect_grads",
]
