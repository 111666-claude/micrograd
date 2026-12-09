"""micrograd — a tiny scalar-valued autograd engine, plus a batch entry point.

The scalar API (:class:`~micrograd.engine.Value`) is unchanged.  The batch
entry points added alongside it are:

* :func:`micrograd.engine.batch_backward` — fused multi-root backward over
  ordinary :class:`Value` graphs (shared leaves accumulate, duplicate roots
  count with multiplicity, chunks compose); it also dispatches
  :class:`~micrograd.batch.BatchValue` roots to the array-backed engine;
* :class:`~micrograd.batch.BatchValue` — array-backed engine that evaluates
  thousands of independent scalar rows through one expression template with
  compact memory and high throughput.
"""

from micrograd.engine import (
    Value,
    batch_backward,
    batch_grad,
    zero_grads,
    collect_grads,
)
from micrograd.batch import (
    BatchValue,
    BValue,
    BatchTensor,
    Batch,
    BatchEngine,
    batch_backward as array_batch_backward,
    zero_grads as batch_zero_grads,
    collect_grads as collect_batch_grads,
)

__all__ = [
    # scalar API
    "Value",
    # batch entry over Value graphs (also dispatches BatchValue)
    "batch_backward",
    "batch_grad",
    "zero_grads",
    "collect_grads",
    # array-backed batch engine
    "BatchValue",
    "BValue",
    "BatchTensor",
    "Batch",
    "BatchEngine",
    "array_batch_backward",
    "batch_zero_grads",
    "collect_batch_grads",
]
