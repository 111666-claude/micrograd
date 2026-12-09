"""Acceptance tests for the Module-compatible SGD optimizer and snapshots.

Covers the three acceptance criteria:
1. fixed-order trajectory matches an independent scalar oracle; shared
   parameters are updated exactly once per step; accumulation/zero_grad are
   explicit;
2. 100k scalar updates run in under 1.5 s with under 64 MiB extra memory;
3. one combined scenario exercises duplicate parameters, an aborted update
   run, learning-rate changes and state restoration, plus an end-to-end MLP
   smoke test proving the original Module/Value behavior is unchanged.
"""

import json
import pickle
import random
import time
import tracemalloc

import pytest

from micrograd.engine import Value
from micrograd.nn import MLP, Module, SGD as SGDFromNN
from micrograd.optim import SGD
from micrograd.optimizer import SGD as SGDFromOptimizerShim


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def make_shared_weights(n=5, seed=20261209, lo=-0.5, hi=0.5):
    rng = random.Random(seed)
    return [Value(rng.uniform(lo, hi)) for _ in range(n)]


class DuplicatePathsModule(Module):
    """Five shared Value objects exposed through two module paths (10 refs)."""

    def __init__(self, weights):
        self.weights = weights
        # Two paths to the same parameter objects, mirroring a module tree
        # where a shared sub-module is reached via two branches.
        self.path_a = weights
        self.path_b = weights

    def parameters(self):
        return list(self.path_a) + list(self.path_b)


class CountingValue(Value):
    """Value whose ``data`` writes are counted (one write == one update)."""

    write_count = 0

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, value):
        type(self).write_count += 1
        self._data = value


# ---------------------------------------------------------------------------
# Criterion 1: oracle trajectory + once-only + accumulation semantics
# ---------------------------------------------------------------------------

def test_sgd_trajectory_matches_independent_scalar_oracle_fixed_order():
    weights = make_shared_weights()
    raw_refs = weights + weights  # 10 references, 5 distinct objects
    opt = SGD(raw_refs, lr=0.1)

    assert len(raw_refs) == 10
    assert len(opt.params) == 5  # de-duplicated, first-seen order preserved
    assert opt.params == weights

    # Independent scalar oracle: plain floats, same fixed order and formulas.
    oracle = [p.data for p in weights]

    def grad_at(step, i):
        return 0.25 + 0.05 * i - 0.01 * step

    def lr_at(step):
        # Learning rate schedule with an explicit change at step 3.
        return 0.1 if step < 3 else 0.01

    for step in range(8):
        lr = lr_at(step)
        grads = [grad_at(step, i) for i in range(5)]
        for p, g in zip(opt.params, grads):
            p.grad = g

        opt.lr = lr
        opt.step()
        assert opt.step_count == step + 1

        for i, g in enumerate(grads):
            oracle[i] -= lr * g

        # Bit-for-bit agreement: identical scalar operations in the same order.
        for i, p in enumerate(opt.params):
            assert p.data == oracle[i], (
                f"step {step} param {i}: optimizer={p.data!r} "
                f"oracle={oracle[i]!r}"
            )


def test_shared_parameter_updated_exactly_once_per_step():
    weights = [CountingValue(0.0) for _ in range(5)]
    for p in weights:
        p.grad = 0.2
    opt = SGD(weights + weights, lr=0.1)
    assert len(opt.params) == 5

    CountingValue.write_count = 0  # discard writes from construction
    before = [p.data for p in weights]
    opt.step()

    # Exactly five data writes for ten parameter references.
    assert CountingValue.write_count == 5
    for p, d0 in zip(weights, before):
        # A duplicated (non-deduped) update would subtract twice.
        assert p.data == d0 - 0.1 * 0.2


def test_step_does_not_double_apply_through_two_paths_in_graph():
    """Real autograd: shared weights accumulate both paths' gradients."""
    weights = make_shared_weights(n=3, seed=7)
    xa = [1.0, -2.0, 0.5]
    xb = [-0.5, 2.0, -1.0]
    model = DuplicatePathsModule(weights)

    def forward():
        va = [Value(x) for x in xa]
        vb = [Value(x) for x in xb]
        path_a = sum((w * x for w, x in zip(weights, va)), Value(0.0))
        path_b = sum((w * x for w, x in zip(weights, vb)), Value(0.0))
        return path_a + path_b  # both paths share the same weight objects

    opt = SGD(model, lr=0.05)
    opt.zero_grad()
    loss = forward()
    loss.backward()

    # Gradient of w_i is xa_i + xb_i: both paths accumulated into one grad.
    expected_grad = [a + b for a, b in zip(xa, xb)]
    for w, g in zip(weights, expected_grad):
        assert abs(w.grad - g) < 1e-12

    before = [w.data for w in weights]
    opt.step()
    for w, d0, g in zip(weights, before, expected_grad):
        assert abs(w.data - (d0 - 0.05 * g)) < 1e-12
        # step() leaves gradients untouched; zero_grad is the explicit reset.
        assert w.grad == g

    opt.zero_grad()
    assert all(w.grad == 0 for w in weights)

    # The legacy Module.zero_grad keeps working with duplicated references.
    for w in weights:
        w.grad = 3.0
    model.zero_grad()
    assert all(w.grad == 0 for w in weights)


def test_gradient_accumulation_across_backwards_and_explicit_zero_grad():
    x = Value(1.0)

    y1 = 3.0 * x
    y1.backward()
    assert x.grad == 3.0

    # A second backward over a fresh graph sharing x accumulates (+=).
    y2 = 2.0 * x
    y2.backward()
    assert x.grad == 5.0

    opt = SGD([x], lr=0.1)
    opt.step()
    assert abs(x.data - 0.5) < 1e-12  # 1 - 0.1*5

    opt.zero_grad()
    assert x.grad == 0

    y3 = 4.0 * x
    y3.backward()
    assert x.grad == 4.0  # only the latest graph now contributes
    opt.step()
    assert abs(x.data - 0.1) < 1e-12  # 0.5 - 0.1*4


# ---------------------------------------------------------------------------
# Criterion 3: combined duplicate + abort + lr change + restore scenario
# ---------------------------------------------------------------------------

def _combined_scenario(steps_phase_a=5, steps_total=12):
    """Run the full combined scenario; return the optimizer/model/oracle log."""
    weights = make_shared_weights()
    rng = random.Random(99)
    xa_base = [rng.uniform(-1.0, 1.0) for _ in range(5)]
    xb_base = [rng.uniform(-1.0, 1.0) for _ in range(5)]

    def inputs_at(step):
        xa = [xa_base[i] + 0.01 * step for i in range(5)]
        xb = [xb_base[i] - 0.007 * step for i in range(5)]
        return xa, xb

    def oracle_grads(step):
        xa, xb = inputs_at(step)
        return [xa[i] + xb[i] for i in range(5)]

    def lr_phase_a(step):
        return 0.2 * (1.0 - 0.1 * step)  # 0.20, 0.18, ...

    def lr_phase_b(step):
        return 0.05 if step < 8 else 0.02  # another explicit lr change

    model = DuplicatePathsModule(weights)
    opt = SGD(model, lr=0.2)
    oracle = [w.data for w in weights]
    max_err = 0.0

    def assert_matches_oracle(label):
        nonlocal max_err
        for i, w in enumerate(weights):
            err = abs(w.data - oracle[i])
            max_err = max(max_err, err)
            assert err < 1e-12, f"{label}: param {i} err {err}"

    # ---- Phase A: fixed-order training with a decaying lr ------------------
    for step in range(steps_phase_a):
        lr = lr_phase_a(step)
        grads = oracle_grads(step)

        opt.zero_grad()
        xa, xb = inputs_at(step)
        va = [Value(x) for x in xa]
        vb = [Value(x) for x in xb]
        loss = (
            sum((w * x for w, x in zip(weights, va)), Value(0.0))
            + sum((w * x for w, x in zip(weights, vb)), Value(0.0))
        )
        loss.backward()
        for w, g in zip(weights, grads):
            assert abs(w.grad - g) < 1e-12  # two paths accumulated correctly

        opt.lr = lr
        opt.step()
        for i, g in enumerate(grads):
            oracle[i] -= lr * g
        assert_matches_oracle(f"phase A step {step}")

    # ---- Abort the run and take a plain-data state snapshot ---------------
    snapshot = opt.state_dict()
    assert snapshot["optimizer"] == "SGD"
    assert snapshot["step"] == steps_phase_a
    assert snapshot["param_groups"][0]["lr"] == opt.lr
    # The snapshot is fully serializable without any live object references.
    restored_json = json.loads(json.dumps(snapshot))
    restored_pickle = pickle.loads(pickle.dumps(snapshot))
    assert restored_json == snapshot
    assert restored_pickle == snapshot

    # Simulate restart: a brand-new optimizer over the same module objects.
    opt_restarted = SGD(model, lr=0.2)
    assert len(opt_restarted.params) == 5
    # Corrupt the live parameters; restoration must bring back snapshot state.
    for w in weights:
        w.data += 100.0
    opt_restarted.load_state_dict(snapshot)
    assert opt_restarted.step_count == steps_phase_a
    assert opt_restarted.lr == opt.lr  # last phase-A lr was stored in groups
    for w, expected in zip(weights, oracle):
        assert w.data == expected

    # ---- Phase B: resumed training with changed learning rates ------------
    for step in range(steps_phase_a, steps_total):
        lr = lr_phase_b(step)
        grads = oracle_grads(step)

        opt_restarted.zero_grad()
        xa, xb = inputs_at(step)
        va = [Value(x) for x in xa]
        vb = [Value(x) for x in xb]
        loss = (
            sum((w * x for w, x in zip(weights, va)), Value(0.0))
            + sum((w * x for w, x in zip(weights, vb)), Value(0.0))
        )
        loss.backward()
        for w, g in zip(weights, grads):
            assert abs(w.grad - g) < 1e-12

        opt_restarted.lr = lr
        opt_restarted.step()
        for i, g in enumerate(grads):
            oracle[i] -= lr * g
        assert_matches_oracle(f"phase B step {step}")

    return model, opt, opt_restarted, snapshot, oracle, max_err


def test_combined_duplicates_abort_lr_change_restore():
    _, _, opt_restarted, snapshot, oracle, max_err = _combined_scenario()
    assert max_err == 0.0  # exact trajectory agreement across the abort

    # The restarted optimizer can itself snapshot and restore via aliases.
    snap2 = opt_restarted.snapshot()
    assert snap2["step"] == 12
    opt_alias = SGD([Value(0.0) for _ in range(5)])
    opt_alias.restore(snap2)  # same 5-parameter ordered set
    assert opt_alias.step_count == 12
    for p, entry in zip(opt_alias.params, snap2["params"]):
        assert p.data == entry["data"]

    # A snapshot with a different parameter count is rejected.
    with pytest.raises(ValueError):
        SGD([Value(0.0), Value(1.0)]).restore(snapshot)


def test_snapshot_aliases_and_mismatched_length():
    p = Value(0.5)
    opt = SGD([p], lr=0.1)
    p.grad = 1.0
    opt.step()
    assert p.data == 0.4

    state = opt.get_state()
    assert state["step"] == 1
    assert state["params"][0]["data"] == 0.4

    p.data = 9.0
    opt.set_state(state)
    assert p.data == 0.4
    assert opt.step_count == 1

    with pytest.raises(ValueError):
        SGD([Value(1.0), Value(2.0)]).load_state_dict(state)
    with pytest.raises(TypeError):
        opt.load_state_dict(["not", "a", "mapping"])


def test_momentum_state_snapshot_roundtrip():
    p = Value(1.0)
    opt = SGD([p], lr=0.1, momentum=0.9)
    p.grad = 1.0
    opt.step()  # buf = 1.0, data = 0.9
    p.grad = 1.0
    opt.step()  # buf = 1.9, data = 0.71
    assert abs(p.data - 0.71) < 1e-12

    snap = opt.state_dict()
    assert snap["state"]["0"]["momentum_buffer"] == pytest.approx(1.9)

    p2 = Value(999.0)
    opt2 = SGD([p2], lr=0.1, momentum=0.9)
    opt2.load_state_dict(snap)
    assert opt2.state[0]["momentum_buffer"] == pytest.approx(1.9)
    assert opt2.lr == 0.1
    assert opt2.step_count == 2
    assert p2.data == pytest.approx(0.71)

    # Restored buffer drives the next update exactly like the original.
    p2.grad = 1.0
    opt2.step()
    assert abs(p2.data - (0.71 - 0.1 * (0.9 * 1.9 + 1.0))) < 1e-12


def test_learning_rate_validation_and_group_sync():
    opt = SGD([Value(1.0)], lr=0.1)
    opt.lr = 0.01
    assert opt.lr == 0.01
    assert opt.param_groups[0]["lr"] == 0.01

    opt.param_groups[0]["lr"] = 0.02
    assert opt.lr == 0.02

    with pytest.raises(ValueError):
        opt.lr = -0.1
    with pytest.raises(ValueError):
        SGD([Value(1.0)], lr=-1.0)
    with pytest.raises(ValueError):
        SGD([Value(1.0)], momentum=-0.1)


# ---------------------------------------------------------------------------
# API surface / Module compatibility
# ---------------------------------------------------------------------------

def test_sgd_accepts_module_iterables_and_aliases():
    model = MLP(2, [4, 1])
    opt_module = SGD(model, lr=0.01)
    assert len(opt_module.params) == len(model.parameters())

    w = [Value(1.0), Value(2.0)]
    assert len(SGD(w).params) == 2
    assert len(SGD(iter(w)).params) == 2          # generator
    assert len(SGD(Value(3.0)).params) == 1      # single Value
    assert len(SGD([w]).params) == 2             # nested iterable
    assert len(SGD(parameters=w).params) == 2    # keyword alias
    assert SGDFromNN is SGD
    assert SGDFromOptimizerShim is SGD

    with pytest.raises(ValueError):
        SGD([])
    with pytest.raises(TypeError):
        SGD([object()])
    with pytest.raises(TypeError):
        SGD()


def test_mlp_end_to_end_training_with_sgd():
    """A tiny linearly-separable task trains with the new optimizer."""
    random.seed(1234)  # micrograd.nn.Neuron draws init weights from global random
    rng = random.Random(42)
    # Two clusters along x0 with a clear margin.
    data = []
    for _ in range(24):
        data.append(([rng.uniform(-2.2, -0.6), rng.uniform(-1, 1)], -1.0))
    for _ in range(24):
        data.append(([rng.uniform(0.6, 2.2), rng.uniform(-1, 1)], 1.0))

    model = MLP(2, [8, 1])
    opt = SGD(model, lr=0.05)

    def accuracy():
        correct = 0
        for x, y in data:
            score = model([Value(v) for v in x])
            if (score.data > 0) == (y > 0):
                correct += 1
        return correct / len(data)

    acc0 = accuracy()
    losses = []
    for step in range(40):
        opt.zero_grad()
        losses_batch = []
        for x, y in data:
            score = model([Value(v) for v in x])
            losses_batch.append((1.0 + -y * score).relu())
        loss = sum(losses_batch, Value(0.0)) / len(data)
        loss.backward()
        opt.step()
        losses.append(loss.data)

    acc1 = accuracy()
    print(f"\n[mlp] acc {acc0:.2f} -> {acc1:.2f}, loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    assert losses[-1] < losses[0]          # loss decreased
    assert acc1 >= acc0                    # decision never got worse
    assert acc1 >= 0.9                     # and the optimizer fits the task


def test_original_value_and_readme_trajectory_unchanged():
    # The canonical README example must keep producing the same numbers.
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
    assert f"{g.data:.4f}" == "24.7041"
    g.backward()
    assert f"{a.grad:.4f}" == "138.8338"
    assert f"{b.grad:.4f}" == "645.5773"


# ---------------------------------------------------------------------------
# Criterion 2: performance and memory budget
# ---------------------------------------------------------------------------

def test_100k_scalar_updates_time_and_memory_budget():
    # The exact pathological shape from the task: 5 distinct objects reached
    # through 10 references; each step performs 5 scalar updates, so 20k
    # steps == 100k scalar updates.
    params = [Value(0.0) for _ in range(5)]
    for p in params:
        p.grad = 0.01
    opt = SGD(params * 2, lr=0.01)
    assert len(opt.params) == 5

    scalar_updates = 100_000
    steps = scalar_updates // len(opt.params)

    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.step()
    elapsed = time.perf_counter() - t0
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_mib = peak / (1024 * 1024)
    print(f"\n[perf] {scalar_updates} scalar updates in {elapsed:.4f}s "
          f"({scalar_updates / elapsed:,.0f} updates/s), "
          f"tracemalloc peak {peak_mib:.2f} MiB")

    assert elapsed < 1.5, f"100k scalar updates took {elapsed:.3f}s (limit 1.5s)"
    assert peak < 64 * 1024 * 1024, (
        f"extra traced memory peak {peak_mib:.1f} MiB exceeds 64 MiB"
    )


def test_100k_single_param_steps_also_fast():
    # Alternative reading of the budget: 100k optimizer steps over one scalar.
    p = Value(0.0)
    p.grad = 0.01
    opt = SGD([p], lr=0.01)
    t0 = time.perf_counter()
    for _ in range(100_000):
        opt.step()
    elapsed = time.perf_counter() - t0
    print(f"\n[perf] 100k single-param steps in {elapsed:.4f}s")
    assert elapsed < 1.5
    assert p.data != 0.0  # loop really ran
