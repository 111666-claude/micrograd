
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

### Gradient clipping

Training can destabilise when the accumulated gradient norm explodes.
`clip_grad_norm_` measures the global L2 norm of all parameters' gradients in
a streaming pass and, only when the finite norm exceeds `max_norm`, scales
every gradient by `max_norm / norm` in place — the scalar equivalent of
PyTorch's `torch.nn.utils.clip_grad_norm_`:

```python
from micrograd import nn
from micrograd.engine import clip_grad_norm_

model = nn.MLP(2, [16, 16, 1])

for k in range(100):
    model.zero_grad()
    loss = loss_fn(model)          # your SVM / MSE loss
    loss.backward()                # gradients may also accumulate over batches

    norm_before, norm_after, clipped = clip_grad_norm_(model.parameters(), max_norm=1.0)
    if clipped:
        print(f"step {k}: norm {norm_before:.2f} -> {norm_after:.4f}")

    for p in model.parameters():  # ordinary SGD afterwards
        p.data -= learning_rate * p.grad
```

The call returns a `ClipGradResult`, which unpacks as
`(norm_before, norm_after, clipped)` and also supports attribute access
(`.norm_before`, `.norm_after`, `.clipped`, plus `.total_norm` / `.did_clip`
aliases) and string keys (`result["clipped"]`). Semantics:

- zero norm and norms at or below `max_norm` leave every gradient untouched
  (`clipped is False`, `norm_after == norm_before`);
- `NaN`/`Inf` gradients make the total norm non-finite, so by default nothing
  is scaled and the non-finite norm is reported (pass
  `error_if_nonfinite=True` to raise instead);
- a shared `Value` repeated in the parameter list (or reached through
  several module paths) is de-duplicated by object identity and counted and
  scaled exactly once; pass `deduplicate=False` for literal per-occurrence
  semantics;
- an empty parameter set returns `(0.0, 0.0, False)`;
- the implementation is streaming (scalar accumulators only, plus one
  identity set for de-duplication), so one million scalar parameters clip in
  under a second with well under 64 MiB of extra memory.

The norm-only entry point is `global_grad_norm(parameters)`; the
`clip_grad_norm` / `clip_gradient_norm_` names are aliases, and `Module`
exposes the convenience method `model.clip_grad_norm(max_norm=1.0)`.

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
