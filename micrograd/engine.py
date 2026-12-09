
class Value:
    """ stores a single scalar value and its gradient """

    # __slots__ is what keeps large graphs small: the original per-node
    # _backward closures cost ~100+ bytes each on top of the node, which put
    # a 200k-node graph far above the memory budget. The _vg slot is a
    # per-call marker used by backward() to visit each node exactly once
    # without allocating a separate visited set.
    __slots__ = ('data', 'grad', '_prev', '_op', '_backward', '_vg')

    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self.grad = 0
        # internal variables used for autograd graph construction
        self._backward = _noop
        # tuple (not set) so duplicate children are preserved (e.g. x + x
        # must send its gradient to x twice) and so traversal order is
        # deterministic across runs.
        self._prev = _children if type(_children) is tuple else tuple(_children)
        self._op = _op # the op that produced this node, for graphviz / debugging / etc
        self._vg = 0 # marker of the last backward() pass that visited this node

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        out._backward = _add_backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        out._backward = _mul_backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data**other, (self,), f'**{other}')
        out._backward = _pow_backward
        return out

    def relu(self):
        out = Value(0 if self.data < 0 else self.data, (self,), 'ReLU')
        out._backward = _relu_backward
        return out

    def backward(self):

        # Iterative depth-first post-order. The explicit stack (instead of
        # recursion) means arbitrarily deep graphs cannot overflow the
        # interpreter stack. Each shared node is pushed only once, so it is
        # stored in `topo` only once and its local derivative is applied
        # exactly once per backward() call.
        mark = object() # unique per call, so stale marks can never collide
        stack = [self]
        child_idx = [0]
        self._vg = mark
        self.grad = 0
        topo = []
        while stack:
            v = stack[-1]
            i = child_idx[-1]
            if i < len(v._prev):
                child_idx[-1] = i + 1
                child = v._prev[i]
                if child._vg is not mark:
                    child._vg = mark
                    # clear any gradient left over from an earlier backward();
                    # this keeps repeated calls and multi-root graphs from
                    # accumulating stale state
                    child.grad = 0
                    stack.append(child)
                    child_idx.append(0)
            else:
                topo.append(v)
                stack.pop()
                child_idx.pop()

        # go one variable at a time and apply the chain rule to get its gradient
        self.grad = 1
        for v in reversed(topo):
            b = v._backward
            if b is _noop:
                continue
            elif b is _add_backward or b is _mul_backward or b is _pow_backward or b is _relu_backward:
                b(v)
            else:
                # user-supplied zero-argument closure (original extension API)
                b()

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


def _noop():
    """ default backward for leaves and manually constructed values """


# Shared, stateless backward implementations. Storing one of these instead of
# a per-node closure keeps each graph node small; the node itself is passed in
# so the local derivative can be recomputed from data/_prev/_op on demand.
def _add_backward(v):
    g = v.grad
    for child in v._prev:
        child.grad += g

def _mul_backward(v):
    g = v.grad
    a, b = v._prev
    a.grad += b.data * g
    b.grad += a.data * g

def _pow_backward(v):
    e = _pow_exponent(v._op)
    child = v._prev[0]
    child.grad += (e * child.data**(e - 1)) * v.grad

def _relu_backward(v):
    if v.data > 0:
        v._prev[0].grad += v.grad

def _pow_exponent(op):
    """ recover the exponent stored as '**{other}' in __pow__ """
    e = op[2:]
    # bools pass the isinstance check in __pow__, but float() cannot parse them
    if e == 'True':
        return 1.0
    if e == 'False':
        return 0.0
    return float(e)
