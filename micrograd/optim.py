"""Optimizers and training-state snapshots for the scalar micrograd engine.

The API is intentionally PyTorch-like, matching ``micrograd.nn``::

    from micrograd.nn import MLP
    from micrograd.optim import SGD

    model = MLP(2, [16, 16, 1])
    opt = SGD(model, lr=0.1)          # a Module, or an iterable of Value

    for k in range(100):
        opt.zero_grad()               # clear gradients accumulated so far
        loss = ...
        loss.backward()               # gradients accumulate through ``+=``
        opt.step()                    # every distinct parameter updates once
        opt.lr = 1.0 - 0.9 * k / 100 # learning-rate schedule

    snap = opt.state_dict()           # plain-data snapshot (JSON/pickle safe)
    opt.load_state_dict(snap)         # restore lr, step count and parameters

A shared ``Value`` can be reachable through several module paths (or listed
more than once by a custom ``parameters()``).  Parameters are de-duplicated by
object identity on construction, keeping the first-seen order, so the update
order is deterministic and every shared parameter is updated exactly once per
``step()`` even when the raw parameter list contains it many times.
"""

from micrograd.engine import Value

__all__ = ["Optimizer", "SGD", "unique_parameters"]

# Snapshot format version, bumped when the on-disk/plain-data layout changes.
STATE_FORMAT = "micrograd-optimizer-state/1"


def unique_parameters(params):
    """Return the distinct :class:`Value` parameters of ``params`` in order.

    ``params`` may be a :class:`~micrograd.nn.Module` (its ``parameters()`` is
    used), a single :class:`Value`, or any iterable of ``Value`` objects,
    including nested iterables.  Repeated references to the same object are
    dropped; the first occurrence determines the position.
    """
    if isinstance(params, Value):
        candidates = [params]
    elif hasattr(params, "parameters") and callable(params.parameters):
        candidates = list(params.parameters())
    else:
        candidates = list(params)

    unique = []
    seen = set()
    for candidate in candidates:
        # A bare Value is one parameter; anything else is treated as a nested
        # iterable of parameters (e.g. a list returned by parameters()).
        items = (candidate,) if isinstance(candidate, Value) else candidate
        for p in items:
            if not isinstance(p, Value):
                raise TypeError(
                    f"optimizer parameters must be micrograd Value objects, "
                    f"got {type(p).__name__!r}"
                )
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                unique.append(p)

    if not unique:
        raise ValueError("optimizer got an empty parameter list")
    return unique


class Optimizer:
    """Base class for micrograd optimizers.

    Holds the de-duplicated parameter list, one parameter group (with the
    optimizer hyper-parameters) and per-parameter optimizer state keyed by the
    stable index into :attr:`params`.
    """

    def __init__(self, params, defaults=None):
        self.params = unique_parameters(params)
        self.defaults = dict(defaults or {})
        # Single group; ``params`` is the de-duplicated, fixed-order list.
        self.param_groups = [{"params": self.params, **self.defaults}]
        # index (into self.params) -> plain-float optimizer buffers
        self.state = {}
        self.step_count = 0

    def zero_grad(self):
        """Set every managed parameter's gradient back to ``0``.

        Gradients are accumulated by ``Value.backward`` (the engine adds with
        ``+=``), so call this before each backward pass when each step should
        see only that step's gradients.  Skipping it deliberately accumulates
        gradients across calls.
        """
        for p in self.params:
            p.grad = 0

    def step(self):
        """Apply one update to every distinct parameter (implemented by subclasses)."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # State snapshots
    # ------------------------------------------------------------------
    def state_dict(self):
        """Return a plain-data snapshot sufficient to resume this optimizer.

        The mapping contains only ``dict``/``list``/``float``/``int``/``str``
        values, so it can be JSON- or pickle-serialized.  Besides the
        hyper-parameters and step count it records each parameter's current
        ``data`` and accumulated ``grad`` (in the fixed de-duplicated order)
        and any optimizer buffers.
        """
        return {
            "format": STATE_FORMAT,
            "optimizer": type(self).__name__,
            "step": self.step_count,
            "param_groups": [
                {k: v for k, v in group.items() if k != "params"}
                for group in self.param_groups
            ],
            "params": [
                {"data": p.data, "grad": p.grad}
                for p in self.params
            ],
            "state": {str(i): dict(buf) for i, buf in self.state.items()},
        }

    def load_state_dict(self, state):
        """Restore optimizer state from a mapping produced by :meth:`state_dict`.

        Hyper-parameters, the step count, parameter data/gradients and
        optimizer buffers are restored.  The managed parameter objects must be
        the same ordered set (or an equivalent list of :class:`Value`).
        """
        if not isinstance(state, dict):
            raise TypeError(
                f"state_dict must be a mapping, got {type(state).__name__!r}"
            )

        self.step_count = int(state.get("step", 0))

        saved_groups = state.get("param_groups")
        if saved_groups:
            for group, saved in zip(self.param_groups, saved_groups):
                for key, value in saved.items():
                    if key == "params":
                        continue
                    group[key] = value

        saved_params = state.get("params")
        if saved_params is not None:
            if len(saved_params) != len(self.params):
                raise ValueError(
                    f"state snapshot has {len(saved_params)} parameters but "
                    f"optimizer manages {len(self.params)} distinct parameters"
                )
            for p, entry in zip(self.params, saved_params):
                if isinstance(entry, dict):
                    if "data" in entry:
                        p.data = float(entry["data"])
                    if entry.get("grad") is not None:
                        p.grad = float(entry["grad"])
                else:
                    # Tolerate bare scalar entries (a plain list of data).
                    p.data = float(entry)

        saved_state = state.get("state")
        if saved_state:
            self.state = {
                int(index): dict(buffer) for index, buffer in saved_state.items()
            }
        else:
            self.state = {}

        return self

    # Short aliases for the snapshot/restore vocabulary used in the task.
    def snapshot(self):
        """Alias for :meth:`state_dict`."""
        return self.state_dict()

    def restore(self, state):
        """Alias for :meth:`load_state_dict`."""
        return self.load_state_dict(state)

    def get_state(self):
        """Alias for :meth:`state_dict`."""
        return self.state_dict()

    def set_state(self, state):
        """Alias for :meth:`load_state_dict`."""
        return self.load_state_dict(state)

    def save_snapshot(self):
        """Alias for :meth:`state_dict` (returns the snapshot mapping)."""
        return self.state_dict()

    def load_snapshot(self, state):
        """Alias for :meth:`load_state_dict`."""
        return self.load_state_dict(state)

    def __repr__(self):
        return (
            f"{type(self).__name__}(num_params={len(self.params)}, "
            f"step={self.step_count})"
        )


class SGD(Optimizer):
    """Plain stochastic gradient descent over scalar :class:`Value` parameters.

    With the default ``momentum=0`` and ``weight_decay=0`` each step is the
    textbook update, applied exactly once per distinct parameter::

        p.data -= lr * p.grad

    ``lr`` is a ordinary mutable attribute (also mirrored in
    ``param_groups[0]["lr"]``), so a learning-rate schedule is simply
    ``opt.lr = new_lr`` between steps.  Optional momentum follows the
    PyTorch convention (``buf = momentum*buf + grad``;
    ``p -= lr * buf``); weight decay is added to the gradient before the
    momentum buffer, as in ``torch.optim.SGD``.
    """

    def __init__(self, params=None, lr=0.01, momentum=0.0, weight_decay=0.0,
                 parameters=None):
        if params is None:
            params = parameters
        if params is None:
            raise TypeError(
                "SGD() missing required argument: 'params' "
                "(a Module or an iterable of Value parameters)"
            )
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        super().__init__(
            params,
            defaults={"lr": float(lr), "momentum": float(momentum),
                     "weight_decay": float(weight_decay)},
        )

    @property
    def lr(self):
        """Current learning rate; assigning updates the single parameter group."""
        return self.param_groups[0]["lr"]

    @lr.setter
    def lr(self, value):
        value = float(value)
        if value < 0:
            raise ValueError(f"Invalid learning rate: {value}")
        self.param_groups[0]["lr"] = value

    def step(self):
        """Perform one SGD update for every distinct parameter, once each."""
        group = self.param_groups[0]
        lr = group["lr"]
        momentum = group["momentum"]
        weight_decay = group["weight_decay"]
        params = self.params

        # Fast path for the textbook case: a tight loop with no buffer work.
        if momentum == 0.0 and weight_decay == 0.0:
            for p in params:
                p.data -= lr * p.grad
        else:
            state = self.state
            for index, p in enumerate(params):
                grad = p.grad
                if weight_decay != 0.0:
                    grad = grad + weight_decay * p.data
                if momentum != 0.0:
                    buffer = state.get(index)
                    if buffer is None:
                        buffer = {"momentum_buffer": grad}
                        state[index] = buffer
                    else:
                        buffer["momentum_buffer"] = (
                            momentum * buffer["momentum_buffer"] + grad
                        )
                    grad = buffer["momentum_buffer"]
                p.data -= lr * grad

        self.step_count += 1
