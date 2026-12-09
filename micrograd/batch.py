"""Array-backed batch autograd engine.

``BatchValue`` is the batch counterpart of :class:`micrograd.engine.Value`.
Where ``Value`` tracks one scalar expression per object, a ``BatchValue``
tracks ``n`` independent scalar rows at once:

* a batched leaf holds a ``list`` (or any numeric sequence) of ``n`` values;
* a plain Python ``int``/``float`` is a *scalar* node that broadcasts over
  every row -- this is how a small number of leaves shared by all roots are
  expressed, and their gradient is accumulated across all rows;
* every operator is the element-wise / broadcast version of the matching
  ``Value`` operator and uses the identical derivative formula, so results
  agree with an independent scalar ``Value`` oracle row by row.

The expression template is built once (a handful of template nodes) while the
row dimension lives in compact per-node arrays, which keeps both time and
peak RSS far below building ``n`` separate ``Value`` graphs.

Unlike :class:`Value`, operator nodes do not carry per-op closures: the reverse
pass is one centralized, vectorized topological dispatch.  The graph is a pure
DAG (children are stored as an ordered tuple), so a finished batch is released
by reference counting immediately -- important when a benchmark runs several
iterations in one process.

The scalar API in :mod:`micrograd.engine` is untouched; the fused multi-root
entry ``micrograd.engine.batch_backward`` works on ordinary ``Value`` graphs
and dispatches to this module for ``BatchValue`` roots.
"""

from collections import Counter

__all__ = [
    "BatchValue",
    "BValue",
    "BatchTensor",
    "Batch",
    "BatchEngine",
    "batch_backward",
    "zero_grads",
    "collect_grads",
]

_NOOP_BACKWARD = lambda: None  # noqa: E731 - shared placeholder for API parity


def _as_data(data):
    """Normalize constructor input to a scalar number or a list[float]."""
    if isinstance(data, BatchValue):
        return data.data
    if isinstance(data, bool):
        return int(data)
    if isinstance(data, (int, float)):
        return data
    # Any numeric sequence (list, tuple, array.array, numpy ndarray, ...) is
    # materialized as a plain Python list so the hot loops stay dependency
    # free and use ordinary float semantics.
    try:
        return [float(v) for v in data]
    except TypeError as exc:  # pragma: no cover - defensive
        raise TypeError("BatchValue data must be a number or a sequence of numbers") from exc


class BatchValue:
    """A batch of ``n`` scalar values (or one broadcast scalar) and its grads.

    The operator API mirrors ``micrograd.engine.Value`` exactly
    (``+``, ``*``, ``**``, ``relu``, ``-``, ``/`` and the reflected forms).
    """

    def __init__(self, data, _children=(), _op=""):
        self.data = _as_data(data)
        # Ordered children tuple: operator construction passes (self, other)
        # in operand order, which the reverse kernels rely on for roles.
        self._prev = tuple(_children)
        self._op = _op  # the op that produced this node, for debugging / dispatch
        # Gradient storage mirrors the shape of ``data``: a list per row for
        # batched nodes, a single float for broadcast scalars.  Like Value,
        # gradients accumulate and start at zero; call :meth:`zero_grad`
        # (or :func:`zero_grads`) between independent passes.
        if self.is_batch:
            self.grad = [0.0] * self.n
        else:
            self.grad = 0.0
        # Retained for structural parity with Value; the reverse pass here is
        # dispatched centrally by ``_backward_roots``.
        self._backward = _NOOP_BACKWARD

    # -- shape helpers -----------------------------------------------------
    @property
    def is_batch(self):
        return isinstance(self.data, list)

    @property
    def n(self):
        return len(self.data) if isinstance(self.data, list) else None

    def zero_grad(self):
        if self.is_batch:
            self.grad = [0.0] * self.n
        else:
            self.grad = 0.0

    # -- forward operators (formulas identical to engine.Value) ------------
    def __add__(self, other):
        other = other if isinstance(other, BatchValue) else BatchValue(other)
        if self.is_batch and other.is_batch:
            if self.n != other.n:
                raise ValueError(f"batch length mismatch: {self.n} vs {other.n}")
            sd, od, n = self.data, other.data, self.n
            out_data = [sd[i] + od[i] for i in range(n)]
        elif self.is_batch:
            sd, ov, n = self.data, other.data, self.n
            out_data = [d + ov for d in sd]
        elif other.is_batch:
            sv, od, n = self.data, other.data, other.n
            out_data = [sv + d for d in od]
        else:
            out_data = self.data + other.data
        return BatchValue(out_data, (self, other), "+")

    def __mul__(self, other):
        other = other if isinstance(other, BatchValue) else BatchValue(other)
        if self.is_batch and other.is_batch:
            if self.n != other.n:
                raise ValueError(f"batch length mismatch: {self.n} vs {other.n}")
            sd, od, n = self.data, other.data, self.n
            out_data = [sd[i] * od[i] for i in range(n)]
        elif self.is_batch:
            sd, ov, n = self.data, other.data, self.n
            out_data = [d * ov for d in sd]
        elif other.is_batch:
            sv, od, n = self.data, other.data, other.n
            out_data = [sv * d for d in od]
        else:
            out_data = self.data * other.data
        return BatchValue(out_data, (self, other), "*")

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        if self.is_batch:
            sd, n = self.data, self.n
            out_data = [d ** other for d in sd]
        else:
            out_data = self.data ** other
        return BatchValue(out_data, (self,), f"**{other}")

    def relu(self):
        if self.is_batch:
            sd, n = self.data, self.n
            out_data = [d if d > 0 else 0.0 for d in sd]
        else:
            out_data = self.data if self.data > 0 else 0.0
        return BatchValue(out_data, (self,), "ReLU")

    # -- reverse mode ------------------------------------------------------
    def backward(self, seed=1.0):
        """Run reverse-mode autodiff for this root.

        Gradients accumulate on every reachable :class:`BatchValue` (mirroring
        ``Value.backward``); call :meth:`zero_grad` / :func:`zero_grads` to
        reset.  ``seed`` is the upstream gradient of the root (default 1.0 for
        every row).
        """
        _backward_roots((self,), seed=seed)

    # -- scalar API compatibility wrappers ---------------------------------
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
        if self.is_batch:
            head = self.data[:3]
            more = ", ..." if self.n > 3 else ""
            return f"BatchValue(n={self.n}, data=[{', '.join(repr(v) for v in head)}{more}])"
        return f"BatchValue(data={self.data}, grad={self.grad})"


# Short aliases for callers that prefer a tensor-style name.
BValue = BatchValue
BatchTensor = BatchValue


def _union_topo(roots):
    """Children-before-parents topological order of the union of root graphs."""
    topo = []
    visited = set()

    def build(v):
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                build(child)
            topo.append(v)

    for root in roots:
        build(root)
    return topo


def _propagate_add(v):
    """Reverse kernel for v = c1 + c2 (broadcast-aware), accumulating into .grad."""
    c1, c2 = v._prev
    gv = v.grad
    if v.is_batch:
        if c1.is_batch:
            g1 = c1.grad
            if c2.is_batch:
                g2 = c2.grad
                for i in range(v.n):
                    g = gv[i]
                    g1[i] += g
                    g2[i] += g
            else:
                acc = c2.grad
                for i in range(v.n):
                    g = gv[i]
                    g1[i] += g
                    acc += g
                c2.grad = acc
        else:
            acc1 = c1.grad
            g2 = c2.grad
            for i in range(v.n):
                g = gv[i]
                g2[i] += g
                acc1 += g
            c1.grad = acc1
    else:
        c1.grad += gv
        c2.grad += gv


def _propagate_mul(v):
    """Reverse kernel for v = c1 * c2 with the engine.Value derivative formulas."""
    c1, c2 = v._prev
    gv = v.grad
    if v.is_batch:
        if c1.is_batch and c2.is_batch:
            g1, g2 = c1.grad, c2.grad
            d1, d2, n = c1.data, c2.data, v.n
            for i in range(n):
                g = gv[i]
                g1[i] += d2[i] * g
                g2[i] += d1[i] * g
        elif c1.is_batch:
            # c1 is the row batch, c2 is a broadcast scalar
            g1 = c1.grad
            d1, d2, n = c1.data, c2.data, v.n
            acc2 = c2.grad
            for i in range(n):
                g = gv[i]
                g1[i] += d2 * g
                acc2 += d1[i] * g
            c2.grad = acc2
        else:
            # c1 is a broadcast scalar, c2 is the row batch
            acc1 = c1.grad
            g2 = c2.grad
            d1, d2, n = c1.data, c2.data, v.n
            for i in range(n):
                g = gv[i]
                g2[i] += d1 * g
                acc1 += d2[i] * g
            c1.grad = acc1
    else:
        c1.grad += c2.data * gv
        c2.grad += c1.data * gv


def _propagate_relu(v):
    """Reverse kernel for ReLU using the same mask convention as Value.relu."""
    child = v._prev[0]
    gv = v.grad
    if v.is_batch:
        gc = child.grad
        od = v.data
        for i in range(v.n):
            if od[i] > 0:  # strict-positive forward output selects the gradient
                gc[i] += gv[i]
    elif v.data > 0:
        child.grad += gv


def _propagate_pow(v, exponent):
    """Reverse kernel for v = child ** exponent."""
    child = v._prev[0]
    gv = v.grad
    if v.is_batch:
        gc = child.grad
        cd = child.data
        for i in range(v.n):
            gc[i] += (exponent * cd[i] ** (exponent - 1)) * gv[i]
    else:
        child.grad += (exponent * child.data ** (exponent - 1)) * gv


def _backward_roots(roots, seed=1.0):
    roots = tuple(roots)
    if not roots:
        return
    topo = _union_topo(roots)

    # Seed each distinct root once per occurrence in the input list: a repeated
    # root entry contributes its derivative with the corresponding multiplicity
    # (the batch objective is the sum of the listed roots), while every graph
    # node is still propagated exactly once per call.  Root seeds are assigned
    # (mirroring Value.backward's ``self.grad = 1``); all other grads accumulate.
    for root, multiplicity in Counter(roots).items():
        root_seed = float(seed) * multiplicity
        if root.is_batch:
            root.grad = [root_seed] * root.n
        else:
            root.grad = root_seed

    for v in reversed(topo):
        op = v._op
        if op == "":
            continue  # leaf
        if op == "+":
            _propagate_add(v)
        elif op == "*":
            _propagate_mul(v)
        elif op == "ReLU":
            _propagate_relu(v)
        elif op.startswith("**"):
            _propagate_pow(v, float(op[2:]))
        else:  # pragma: no cover - every operator this engine builds is known
            raise RuntimeError(f"BatchValue backward does not support op {op!r}")


def batch_backward(roots, seed=1.0):
    """Fused reverse-mode differentiation over one or more ``BatchValue`` roots.

    Accepts a single :class:`BatchValue` or an iterable of them.  All roots are
    traversed in one union topological pass; nodes shared by several roots
    (including broadcast scalar leaves) receive the summed gradient.  Repeated
    root objects count with their occurrence multiplicity.  Gradients are
    accumulated into the nodes' ``.grad`` attributes (micrograd semantics).

    Returns the materialized tuple of roots.  An empty iterable is a no-op and
    returns an empty tuple.
    """
    if isinstance(roots, BatchValue):
        roots = (roots,)
    else:
        roots = tuple(roots)
    _backward_roots(roots, seed=seed)
    return roots


def zero_grads(roots):
    """Reset ``.grad`` to zero on every node reachable from ``roots``."""
    if isinstance(roots, BatchValue):
        roots = (roots,)
    else:
        roots = tuple(roots)
    for v in _union_topo(roots):
        v.zero_grad()


def collect_grads(root):
    """Return a ``{BatchValue: grad}`` mapping for every node in ``root``'s graph."""
    roots = (root,) if isinstance(root, BatchValue) else tuple(root)
    return {v: v.grad for v in _union_topo(roots)}


class Batch:
    """Small factory/runner namespace for batched scalar expressions.

    This is optional sugar -- :class:`BatchValue` operators can be used
    directly.  It gives the batch entry a single discoverable home::

        batch = Batch()
        x = batch.leaf([...50k floats...])   # batched leaf (50k rows)
        w = batch.scalar(0.5)                # shared leaf broadcast to all rows
        y = ((x * w + b).relu() + x) * w
        batch.backward(y)
        grad_x = x.grad                      # list of 50k per-row gradients
        grad_w = w.grad                      # scalar sum over all rows
    """

    def __init__(self, n=None):
        self.n = n

    def leaf(self, data):
        """Create a batched :class:`BatchValue` from a numeric sequence."""
        return BatchValue(data)

    def scalar(self, value):
        """Create a broadcast scalar :class:`BatchValue`."""
        return BatchValue(value)

    def backward(self, root, seed=1.0):
        """Run fused batch backward for one root or an iterable of roots."""
        return batch_backward(root, seed=seed)

    def zero_grad(self, root):
        """Zero all gradients in the graph(s) rooted at ``root``."""
        zero_grads(root)

    @staticmethod
    def grad(leaf):
        """Fetch a leaf's gradient (per-row list for batch leaves, float for scalars)."""
        return leaf.grad


BatchEngine = Batch
