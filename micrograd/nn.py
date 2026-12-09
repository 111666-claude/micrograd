import random
from micrograd.engine import Value

class Module:

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0

    def parameters(self):
        return []

    def clip_grad_norm(self, max_norm=1.0, norm_type=2.0, **kwargs):
        """Clip this module's global gradient norm in place.

        Convenience wrapper around :func:`micrograd.clip.clip_grad_norm_`
        applied to :meth:`parameters`.  Returns the
        :class:`~micrograd.clip.ClipGradResult` ``(norm_before,
        norm_after, clipped)``.  Existing ``parameters``/``zero_grad``
        behaviour is unchanged.
        """
        from micrograd.clip import clip_grad_norm_

        return clip_grad_norm_(
            self.parameters(),
            max_norm=max_norm,
            norm_type=norm_type,
            **kwargs,
        )

    # PyTorch-style trailing-underscore alias for the same convenience entry.
    clip_grad_norm_ = clip_grad_norm

class Neuron(Module):

    def __init__(self, nin, nonlin=True):
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]
        self.b = Value(0)
        self.nonlin = nonlin

    def __call__(self, x):
        act = sum((wi*xi for wi,xi in zip(self.w, x)), self.b)
        return act.relu() if self.nonlin else act

    def parameters(self):
        return self.w + [self.b]

    def __repr__(self):
        return f"{'ReLU' if self.nonlin else 'Linear'}Neuron({len(self.w)})"

class Layer(Module):

    def __init__(self, nin, nout, **kwargs):
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]

    def __repr__(self):
        return f"Layer of [{', '.join(str(n) for n in self.neurons)}]"

class MLP(Module):

    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i+1], nonlin=i!=len(nouts)-1) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"


# Re-export the global gradient-clipping entry point so it is reachable from
# the NN module as well (``from micrograd.nn import clip_grad_norm_``).
from micrograd.clip import (  # noqa: E402
    ClipGradResult,
    clip_grad_norm,
    clip_grad_norm_,
    clip_gradient_norm,
    clip_gradient_norm_,
    global_grad_norm,
)

__all__ = ["Module", "Neuron", "Layer", "MLP", "Value",
           "ClipGradResult", "clip_grad_norm_", "clip_grad_norm",
           "clip_gradient_norm_", "clip_gradient_norm",
           "global_grad_norm"]
