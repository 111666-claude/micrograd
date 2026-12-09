
from collections import Counter

# Array-backed batch engine (same operator vocabulary, row-parallel).  Imported
# at module top because micrograd.batch has no dependency on this module, so
# there is no import cycle.  These names are also re-exported from the
# ``micrograd`` package for convenience.
from micrograd.batch import (  # noqa: E402
    BatchValue,
    BValue,
    BatchTensor,
    Batch,
    BatchEngine,
)


class Value:
    """ stores a single scalar value and its gradient """

    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self.grad = 0
        # internal variables used for autograd graph construction
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op # the op that produced this node, for graphviz / debugging / etc

    def zero_grad(self):
        """Reset this value's gradient to zero (scalar-API convenience)."""
        self.grad = 0

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward

        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward

        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data**other, (self,), f'**{other}')

        def _backward():
            self.grad += (other * self.data**(other-1)) * out.grad
        out._backward = _backward

        return out

    def relu(self):
        out = Value(0 if self.data < 0 else self.data, (self,), 'ReLU')

        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward

        return out

    def backward(self):

        # topological order all of the children in the graph
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        # go one variable at a time and apply the chain rule to get its gradient
        self.grad = 1
        for v in reversed(topo):
            v._backward()

    def __neg__(self): # -self
        return self * -1

    def __radd__(self, other): # other + self
        return self + other

    def __sub__(self, other): # self - other
        return self + (-other)

    def __rsub__(self, other): # other - self
        return other + (-self)

    def __rmul__(self, other): # other * self
        return self * other

    def __truediv__(self, other): # self / other
        return self * other**-1

    def __rtruediv__(self, other): # other / self
        return other * self**-1

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"


# ---------------------------------------------------------------------------
# Batch entry point
#
# ``batch_backward`` differentiates many roots in a single fused reverse pass
# over the union of their graphs.  It is the batch companion of
# ``Value.backward``: expressions are still built with the ordinary scalar
# Value operators, so the scalar API and every existing operation are
# unchanged.  Nodes shared by several roots (e.g. a handful of shared leaves)
# are visited once and receive the correctly accumulated gradient.
# ---------------------------------------------------------------------------

def _union_topo(roots):
    """Children-before-parents topological order over the union of root graphs."""
    topo = []
    visited = set()

    def build_topo(v):
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                build_topo(child)
            topo.append(v)

    for root in roots:
        build_topo(root)
    return topo


def zero_grads(roots):
    """Reset ``grad`` to 0 on every Value reachable from ``roots``.

    Accepts a single Value or an iterable of Values (the union graph is
    traversed once).
    """
    if isinstance(roots, Value):
        roots = (roots,)
    else:
        roots = tuple(roots)
    for v in _union_topo(roots):
        v.grad = 0


def collect_grads(roots):
    """Return a ``{Value: grad}`` mapping for every node reachable from ``roots``.

    Convenience for batch callers that prefer fetching gradients through the
    returned mapping instead of reading ``.grad`` on each leaf.  Runs no
    backward pass itself; call :func:`batch_backward` (or ``Value.backward``)
    first.
    """
    if isinstance(roots, Value):
        roots = (roots,)
    else:
        roots = tuple(roots)
    return {v: v.grad for v in _union_topo(roots)}


def _value_batch_pass(roots, seed=1.0):
    """One fused reverse pass over the union of Value graphs.

    Returns ``(topo, grads)`` with ``grads`` holding the gradient produced by
    *this* pass for every node (roots seeded with ``seed`` times their
    occurrence multiplicity).  Gradients are kept in pass-local state instead
    of replaying the per-node ``_backward`` closures: the closures accumulate
    into the live ``Value.grad`` attributes and read the outgoing node's grad
    while propagating, so re-running a graph that already has gradients (for
    example the same root object appearing in two chunks) would re-propagate
    stale intermediate gradients and over-count.  Pass-local state makes every
    call a clean contribution that callers add into ``.grad``, so chunked
    feeding and repeated/duplicate roots compose exactly like one fused call.

    Returns ``None`` if the graph contains an op kind this fused kernel does
    not know; the caller then falls back to replaying the original closures.
    """
    topo = _union_topo(roots)
    grads = {v: 0.0 for v in topo}

    # Seed each distinct root with seed * occurrence count (the batch objective
    # is the sum of the listed roots; repeated entries count repeatedly while
    # every node is propagated once per pass).
    for root, multiplicity in Counter(roots).items():
        grads[root] = seed * multiplicity

    for v in reversed(topo):
        gv = grads[v]
        op = v._op
        prev = v._prev

        if op == "":
            # Leaf: its _backward is the default no-op.
            continue
        if op == "+":
            for child in prev:
                grads[child] += gv
        elif op == "*":
            children = tuple(prev)
            if len(children) != 2:  # pragma: no cover - only engine ops build '*'
                return None
            c1, c2 = children
            # Multiplication is commutative: each child receives the other
            # child's data times the outgoing gradient.
            grads[c1] += c2.data * gv
            grads[c2] += c1.data * gv
        elif op == "ReLU":
            child = next(iter(prev))
            # Same sub-gradient convention as Value.relu: strict-positive
            # forward output selects the derivative.
            if v.data > 0:
                grads[child] += gv
        elif op.startswith("**"):
            try:
                exponent = float(op[2:])
            except ValueError:  # pragma: no cover
                return None
            child = next(iter(prev))
            grads[child] += (exponent * child.data ** (exponent - 1)) * gv
        else:
            return None

    return topo, grads


def batch_backward(roots, *, seed=1.0, reset=False):
    """Differentiate a batch of scalar ``Value`` roots in one fused pass.

    Parameters
    ----------
    roots:
        A single :class:`Value` or an iterable of ``Value`` roots.  Roots may
        share leaves or intermediate nodes; shared nodes are propagated once
        per call and their gradients accumulate across all roots.  The objective
        is the sum of the listed roots, so a repeated root object contributes
        with its occurrence multiplicity while the graph is still computed only
        once per call.
    seed:
        Upstream gradient applied to every distinct root (default ``1.0``,
        matching ``Value.backward``).
    reset:
        When true, overwrite every node's ``.grad`` with this pass's result.
        The default (``False``) *adds* this pass's gradients to the existing
        ``.grad``, so several chunks (even chunks that repeat a root object)
        compose into exactly the same gradients as one call over the full list,
        and repeated calls stay deterministic (each call adds one correct
        pass).  Use ``reset=True`` or :func:`zero_grads` for idempotent
        same-graph re-computation.

    Returns the materialized tuple of roots (an empty input yields ``()`` and
    is a no-op).  Gradients are available on every reachable ``Value.grad``.

    ``BatchValue`` roots from :mod:`micrograd.batch` are dispatched to the
    array-backed batch engine.
    """
    if isinstance(roots, Value):
        roots = (roots,)
    else:
        roots = tuple(roots)

    if roots:
        # Lazy import: the array engine has no dependency on engine, so there is
        # no import cycle.
        from micrograd.batch import BatchValue
        if any(isinstance(r, BatchValue) for r in roots):
            from micrograd.batch import batch_backward as _array_batch_backward
            return _array_batch_backward(roots, seed=seed)

    passed = _value_batch_pass(roots, seed=seed)

    if passed is not None:
        topo, grads = passed
        if reset:
            for v in topo:
                v.grad = grads[v]
        else:
            for v in topo:
                v.grad += grads[v]
    else:
        # Fallback for graphs carrying custom _backward closures: replay the
        # original scalar engine exactly as Value.backward would, fused over
        # the union with multiplicity seeding.
        topo = _union_topo(roots)
        if reset:
            for v in topo:
                v.grad = 0
        for root, multiplicity in Counter(roots).items():
            root.grad = seed * multiplicity
        for v in reversed(topo):
            v._backward()

    return roots


# Descriptive alias for callers that prefer the "batch gradients" name.
batch_grad = batch_backward

# Also expose the batch entry as a Value namespace entry, e.g.
# ``Value.batch_backward(roots)``, for callers that discover it on the class.
Value.batch_backward = staticmethod(batch_backward)
Value.batch_grad = staticmethod(batch_grad)
