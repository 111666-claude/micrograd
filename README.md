
# micrograd

![awww](puppy.jpg)

A tiny Autograd engine (with a bite! :)). Implements backpropagation (reverse-mode autodiff) over a dynamically built DAG and a small neural networks library on top of it with a PyTorch-like API. Both are tiny, with about 100 and 50 lines of code respectively. The DAG only allows operates over scalar values, so e.g. we chop up each neuron into all of its individual tiny adds and multiplies. However, this is enough to build up entire deep neural nets doing binary classification, as the demo notebook shows. Potentially useful for educational purposes.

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

### Math operators, stable softmax and cross-entropy

Beyond the arithmetic ops, `Value` supports the scalar transcendental ops
needed by softmax / cross-entropy / tanh models, each with a backward rule:

```python
x = Value(0.5)
x.exp()      # e**x,        gradient exp(x)
x.log()      # natural log,  gradient 1/x  (raises ValueError for x <= 0)
x.tanh()     # tanh(x),      gradient 1 - tanh(x)**2 (saturates to +/-1)
```

`micrograd.engine` also provides numerically stable helpers built from these
ops. They shift logits by their row maximum before exponentiating, so extreme
shifts (e.g. `1e300`) neither overflow `exp` nor produce `log(0)`:

```python
from micrograd.engine import Value, softmax, log_softmax, cross_entropy

logits = [Value(1e4), Value(9999.0), Value(9998.0)]
probs = softmax(logits)                 # stable probabilities, full gradient
log_probs = log_softmax(logits)         # log-sum-exp path
loss = cross_entropy(logits, target=0)  # -log_softmax(logits)[target]
loss.backward()
```

`exp` follows the explicit `math.exp` overflow convention (`OverflowError`
for finite inputs above the float64 range), `log` raises `ValueError` on
non-positive input, and `tanh` saturates to `+/-1` with zero limiting
gradient; `NaN` propagates through every op. The engine stores nodes in
`__slots__` with shared backward rules and an iterative topological
`backward()`, so millions of scalar nodes can be built and forwarded in well
under a second and deep/shared graphs do not overflow the recursion stack.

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
