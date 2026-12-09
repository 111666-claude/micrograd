
# micrograd

![awww](puppy.jpg)

A tiny Autograd engine (with a bite! :)). Implements backpropagation (reverse-mode autodiff) over a dynamically built DAG and a small neural networks library on top of it with a PyTorch-like API. Both are tiny, with about 100 and 50 lines of code respectively. The DAG only operates over scalar values, so e.g. we chop up each neuron into all of its individual tiny adds and multiplies. However, this is enough to build up entire deep neural nets doing binary classification, as the demo notebook shows. Potentially useful for educational purposes.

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

### Training a neural net

The notebook `demo.ipynb` provides a full demo of training an 2-layer neural network (MLP) binary classifier. This is achieved by initializing a neural net from `micrograd.nn` module, implementing a simple svm "max-margin" binary classification loss and using SGD for optimization. As shown in the notebook, using a 2-layer neural net with two 16-node hidden layers we achieve the following decision boundary on the moon dataset:

![2d neuron](moon_mlp.png)

### Optimizer and state snapshots

`micrograd.optim.SGD` is a PyTorch-like optimizer that accepts either a `Module` (it calls `parameters()`) or any iterable of `Value` parameters:

```python
from micrograd.nn import MLP
from micrograd.optim import SGD

model = MLP(2, [16, 16, 1])
opt = SGD(model, lr=1.0)

for k in range(100):
    opt.zero_grad()                 # clear gradients accumulated so far
    total_loss, acc = loss()
    total_loss.backward()           # gradients accumulate with +=
    opt.lr = 1.0 - 0.9 * k / 100    # learning-rate schedule
    opt.step()                      # p.data -= lr * p.grad
```

Parameters are de-duplicated by object identity in first-seen order, so a shared `Value` reached through several module paths (or listed multiple times by a custom `parameters()`) is updated exactly once per `step()`. `opt.zero_grad()` resets the accumulated gradients; gradients otherwise accumulate across backward passes.

`state_dict()` returns a plain-data, JSON/pickle-safe snapshot (learning rate, step count, per-parameter data/gradients and optimizer buffers), and `load_state_dict()` restores it — useful for checkpointing, aborting a run and resuming with a changed learning rate:

```python
snapshot = opt.state_dict()
# ... later / in a restarted process ...
opt = SGD(model, lr=1.0)
opt.load_state_dict(snapshot)
opt.lr = 0.01
```

(`SGD` is also re-exported from `micrograd.nn` and `micrograd.optimizer`; `snapshot()`/`restore()` are aliases for `state_dict()`/`load_state_dict()`.)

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
