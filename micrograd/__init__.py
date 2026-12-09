"""micrograd: a tiny scalar autograd engine with a PyTorch-like NN library.

Public entry points::

    from micrograd import Value, nn
    from micrograd import clip_grad_norm_, clip_grad_norm, global_grad_norm
"""

from micrograd.engine import (
    ClipGradResult,
    Value,
    clip_grad_norm,
    clip_grad_norm_,
    clip_gradient_norm,
    clip_gradient_norm_,
    global_grad_norm,
)
from micrograd import nn

__all__ = [
    "Value",
    "nn",
    "ClipGradResult",
    "clip_grad_norm_",
    "clip_grad_norm",
    "clip_gradient_norm_",
    "clip_gradient_norm",
    "global_grad_norm",
]
