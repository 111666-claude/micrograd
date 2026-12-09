
# micrograd

![awww](puppy.jpg)

A tiny Autograd engine (with a bite! :)). Implements backpropagation (reverse-mode autodiff) over a dynamically built DAG and a small neural networks library on top of it with a PyTorch-like API. Both are tiny, with about 100 and 50 lines of code respectively. The DAG only operates over scalar values, so e.g. we chop up each neuron into all of its individual tiny adds and multiplies. However, this is enough to build up entire deep neural nets doing binary classification, as the demo notebook shows. Potentially useful for educational purposes.

### Installation

```bash
pip install micrograd
```

### Example usage

Below is a slightly contrived example showing a number of possible supported operations:

```python
from micrograd.engine import Value

a = Value(-4.0)
b = Value(2.0)
c = a + b
d = a * b + b**3
c += c + 1
c += 1 + c + (-a)
d += d * 2 + (b + a).relu()
d += 3 * d + (b - a).relu()
e = c - d
f = e**2
g = f / 2.0
g += 10.0 / f
print(f'{g.data:.4f}') # prints 24.7041, the outcome of this forward pass
g.backward()
print(f'{a.grad:.4f}') # prints 138.8338, i.e. the numerical value of dg/da
print(f'{b.grad:.4f}') # prints 645.5773, i.e. the numerical value of dg/db
```

### Batch differentiation

The scalar `Value` API is unchanged.  Two batch entry points are provided for
differentiating thousands of independent scalar expressions at once.

**1. Fused multi-root backward over ordinary `Value` graphs** — build every
root with the usual scalar operators (including a few shared leaves), then run
one fused reverse pass over the union of the graphs instead of calling
`backward()` per root:

```python
from micrograd.engine import Value, batch_backward

shared_w = Value(0.5)                 # a leaf shared by many roots
roots = []
for i in range(50_000):
    x = Value(...)
    y = (x * shared_w + Value(...)).relu()   # ordinary scalar construction
    roots.append(y)

batch_backward(roots)                  # one fused pass; gradients land in .grad
print(shared_w.grad)                   # sum of the contributions of all roots
```

Shared leaves/intermediate nodes are visited once and accumulate correctly; a
repeated root object counts with its occurrence multiplicity; feeding chunks
with repeated calls composes into the same gradients as one call over the full
list (gradients accumulate, exactly like repeated `Value.backward`; use
`zero_grads(roots)` or `batch_backward(roots, reset=True)` for idempotent
re-computation).  `batch_backward([])` is a safe no-op.

**2. Array-backed `BatchValue` engine for the throughput/memory target** —
write the expression template once over `n` rows; each operator is the
element-wise/broadcast version of the `Value` operator with the identical
derivative:

```python
from micrograd.batch import BatchValue

x = BatchValue([...50_000 floats...])  # n independent rows
w = BatchValue(0.5)                    # scalar leaf broadcast to every row (shared)
b = BatchValue([...50_000 floats...])
y = ((x * w + b).relu() + x) * w       # same +, *, relu, **, -, / vocabulary
y.backward()
print(x.grad)                          # list of n per-row gradients
print(w.grad)                          # scalar gradient accumulated over all rows
```

Chunking rows is just processing slices and reusing the shared scalar leaves;
`test/test_batch.py` checks both engines against an independent per-root scalar
oracle (mixed add/mul/ReLU, zero outputs, shared leaves, duplicate roots,
chunked feeding, empty/repeated calls).  `python bench_batch.py` measures the
50,000-root end-to-end target; on the reference machine it sustains well above
250,000 roots/s with peak RSS below 96 MiB (the scalar per-root path is kept
as the compatibility baseline).

### Training a neural net

The notebook `demo.ipynb` provides a full demo of training an 2-layer neural network (MLP) binary classifier. This is achieved by initializing a neural net from `micrograd.nn` module, implementing a simple svm "max-margin" binary classification loss and using SGD for optimization. As shown in the notebook, using a 2-layer neural net with two 16-node hidden layers we achieve the following decision boundary on the moon dataset:

![2d neuron](moon_mlp.png)

### Tracing / visualization

For added convenience, the notebook `trace_graph.ipynb` produces graphviz visualizations. E.g. this one below is of a simple 2D neuron, arrived at by calling `draw_dot` on the code below, and it shows both the data (left number in each node) and the gradient (right number in each node).

```python
from micrograd import nn
n = nn.Neuron(2)
x = [Value(1.0), Value(-2.0)]
y = n(x)
dot = draw_dot(y)
```

![2d neuron](gout.svg)

### Running tests

To run the unit tests you will have to install [PyTorch](https://pytorch.org/), which the tests use as a reference for verifying the correctness of the calculated gradients. Then simply:

```bash
python -m pytest
```

### License

MIT
