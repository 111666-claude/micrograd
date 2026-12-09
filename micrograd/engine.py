import math


class Value:
    """ stores a single scalar value and its gradient """

    # __slots__ keeps every node at ~80 bytes instead of a per-instance
    # __dict__, and the backward rules below are shared module-level
    # functions rather than per-node closures.  Together this lets millions
    # of operator nodes be constructed and forwarded inside the time and
    # memory budgets of the acceptance benchmark.
    __slots__ = ("data", "grad", "_prev", "_op", "_backward", "_vg", "_param")

    def __init__(self, data, _children=(), _op="", _param=None):
        self.data = data
        self.grad = 0.0
        # internal variables used for autograd graph construction
        self._backward = _noop_backward
        # Tuple (not set) so duplicate children are preserved: `x + x` and
        # `x * x` must route the local derivative to x twice.  tuple(tuple)
        # is a no-copy fast path for the tuples the operators pass in.
        self._prev = tuple(_children)
        self._op = _op  # the op that produced this node, for graphviz / debugging / etc
        # marker of the backward() pass that last visited this node, so the
        # iterative topo walk needs no per-pass visited set
        self._vg = 0
        # optional scalar parameter of the op (currently the ** exponent)
        self._param = _param

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        out._backward = _add_backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        out._backward = _mul_backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data ** other, (self,), f"**{other}", _param=other)
        out._backward = _pow_backward
        return out

    def relu(self):
        out = Value(0 if self.data < 0 else self.data, (self,), "ReLU")
        out._backward = _relu_backward
        return out

    # ------------------------------------------------------------------
    # Scalar math operators needed by softmax / cross-entropy / tanh nets.
    # Each one keeps the same reverse-mode contract as the arithmetic ops:
    # the forward value is computed eagerly and _backward implements the
    # local derivative multiplied by the outgoing gradient.
    # ------------------------------------------------------------------

    def exp(self):
        """e ** self.data, with derivative exp(x).

        Edge semantics (explicit error, matching ``math.exp``): a finite
        input above the float64 overflow threshold raises ``OverflowError``
        (``math.exp`` raises it); ``+inf`` maps to ``+inf``.  Numerical
        stability for softmax/LSE comes from shifting by the row maximum
        (see :func:`softmax` / :func:`log_softmax`), so the overflowing
        range is never reached by those composites.
        """
        out = Value(math.exp(self.data), (self,), "exp")
        out._backward = _exp_backward
        return out

    def log(self):
        """Natural logarithm, with derivative 1 / x.

        Edge semantics (explicit error): a non-positive input (``x <= 0``,
        including ``-0.0`` and ``-inf``) raises ``ValueError``.  ``NaN`` is
        not rejected and propagates as ``NaN``; ``+inf`` maps to ``+inf``
        with a zero limiting derivative.  Prefer :func:`log_softmax` /
        :func:`cross_entropy` over ``log`` of a softmax probability that
        may have underflowed to zero.
        """
        d = self.data
        if d <= 0.0:
            raise ValueError(f"log() requires a strictly positive scalar input, got {d!r}")
        out = Value(math.log(d), (self,), "log")
        out._backward = _log_backward
        return out

    def tanh(self):
        """Hyperbolic tangent, with derivative 1 - tanh(x)**2.

        ``math.tanh`` is saturation-safe across the whole float range: for
        |x| large the result rounds to +/-1 and the derivative evaluates to
        exactly 0 at the saturated node (limit semantics, no overflow).
        """
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")
        out._backward = _tanh_backward
        return out

    def zero_grad(self):
        """Reset this node's accumulated gradient (Value-level convenience)."""
        self.grad = 0.0

    def backward(self):

        # Iterative depth-first post-order with an explicit stack.  Unlike
        # recursion this cannot overflow the interpreter stack on very deep
        # chains; each shared node is pushed once per pass while its local
        # rule still fires once per occurrence in _prev (duplicate children
        # such as x+x are handled by the rules themselves).
        #
        # Gradients are reset for every node reachable from this root at the
        # start of the pass, so calling backward() repeatedly on the same
        # graph is deterministic and idempotent (matching zero_grad() between
        # passes).  A fresh mark object per call guarantees stale markers can
        # never collide.
        mark = object()
        stack = [self]
        next_child = [0]
        self._vg = mark
        self.grad = 0.0
        topo = []
        while stack:
            v = stack[-1]
            i = next_child[-1]
            children = v._prev
            if i < len(children):
                next_child[-1] = i + 1
                child = children[i]
                if child._vg is not mark:
                    child._vg = mark
                    child.grad = 0.0
                    stack.append(child)
                    next_child.append(0)
            else:
                topo.append(v)
                stack.pop()
                next_child.pop()

        # go one variable at a time and apply the chain rule to get its gradient
        self.grad = 1.0
        for v in reversed(topo):
            b = v._backward
            if b is _noop_backward:
                continue
            if getattr(b, "_mg_shared_backward", False):
                # built-in rule: shared, stateless, receives the node
                b(v)
            else:
                # backward-compatible extension point: a user-supplied
                # zero-argument closure capturing its own children
                b()

    def __neg__(self):  # -self
        return self * -1

    def __radd__(self, other):  # other + self
        return self + other

    def __sub__(self, other):  # self - other
        return self + (-other)

    def __rsub__(self, other):  # other - self
        return other + (-self)

    def __rmul__(self, other):  # other * self
        return self * other

    def __truediv__(self, other):  # self / other
        return self * other**-1

    def __rtruediv__(self, other):  # other / self
        return other * self**-1

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"


def _shared_backward(fn):
    """Mark a module-level backward rule as callable with the node itself."""
    fn._mg_shared_backward = True
    return fn


def _noop_backward():
    """Default backward for leaves and manually constructed values."""


@_shared_backward
def _add_backward(v):
    g = v.grad
    for child in v._prev:
        child.grad += g


@_shared_backward
def _mul_backward(v):
    g = v.grad
    a, b = v._prev
    a.grad += b.data * g
    b.grad += a.data * g


@_shared_backward
def _pow_backward(v):
    exponent = v._param
    child = v._prev[0]
    child.grad += (exponent * child.data ** (exponent - 1)) * v.grad


@_shared_backward
def _relu_backward(v):
    if v.data > 0:
        v._prev[0].grad += v.grad


@_shared_backward
def _exp_backward(v):
    # d/dx exp(x) = exp(x); out.data IS exp(self.data)
    v._prev[0].grad += v.data * v.grad


@_shared_backward
def _log_backward(v):
    child = v._prev[0]
    v._prev[0].grad += (1.0 / child.data) * v.grad


@_shared_backward
def _tanh_backward(v):
    t = v.data  # math.tanh(self.data)
    v._prev[0].grad += (1.0 - t * t) * v.grad


# ----------------------------------------------------------------------
# Numerically stable model helpers built entirely from the scalar ops above.
# They operate on a sequence of Value scalars (one row of logits), mirroring
# the scalar-chop philosophy of the rest of the engine.
# ----------------------------------------------------------------------

def _as_value_list(logits):
    values = list(logits)
    if not values:
        raise ValueError("expected at least one logit Value")
    return values


def softmax(logits):
    """Stable softmax of a non-empty sequence of :class:`Value` logits.

    The row maximum is subtracted before exponentiation, so for any finite
    shift (e.g. logits around +/-1e300) no ``exp`` overflows and the largest
    shifted input is exactly zero.  Returns a list of Value probabilities
    whose graph carries the full softmax gradient.
    """
    values = _as_value_list(logits)
    shift = max(v.data for v in values)
    exps = [(v - shift).exp() for v in values]
    total = exps[0]
    for e in exps[1:]:
        total = total + e
    return [e / total for e in exps]


def log_softmax(logits):
    """Stable log-softmax via the log-sum-exp identity.

    ``log p_i = (x_i - m) - log(sum_j exp(x_j - m))`` with
    ``m = max x_j``.  Unlike ``softmax(logits).log()`` this never takes the
    logarithm of an underflowed zero probability, even for extreme shifts.
    """
    values = _as_value_list(logits)
    shift = max(v.data for v in values)
    shifted = [v - shift for v in values]
    exps = [s.exp() for s in shifted]
    total = exps[0]
    for e in exps[1:]:
        total = total + e
    # log sum exp of the *shifted* logits; (x_i - m) - LSE(x - m) = log p_i
    log_sum_exp_shifted = total.log()
    return [s - log_sum_exp_shifted for s in shifted]


def cross_entropy(logits, target):
    """Scalar softmax cross-entropy for an integer class index ``target``.

    Returns ``-log_softmax(logits)[target]`` as a single Value with gradients
    flowing through the stable log-sum-exp path (equivalent to
    ``-log softmax`` but safe for extreme logits).
    """
    if isinstance(target, Value):
        raise TypeError(
            "cross_entropy(logits, target): target must be an integer class "
            "index, not a Value (use an int and let the graph carry logits)"
        )
    try:
        index = int(target)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"cross_entropy target must be an int index, got {target!r}") from exc
    log_probs = log_softmax(logits)
    if not 0 <= index < len(log_probs):
        raise IndexError(f"target index {index} out of range for {len(log_probs)} logits")
    return -log_probs[index]
