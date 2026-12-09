"""Acceptance tests for the global gradient-clipping operation.

Covers the three acceptance criteria from the task:

1. a finite total norm above ``max_norm`` is scaled proportionally; zero norm
   and sub-threshold norms stay unchanged; the call reports the pre/post
   norms and whether clipping happened;
2. 1,000,000 scalar parameters are clipped within 2 s with under 64 MiB of
   traced extra memory (streaming implementation, no per-gradient buffers);
3. one combined scenario exercises NaN/Inf gradients, repeated shared
   parameters, an empty parameter set and gradient accumulation across
   backward calls, while the original ``backward`` and ``Module`` APIs keep
   working (including the canonical README trajectory).
"""

import math
import random
import time
import tracemalloc

import pytest

from micrograd.engine import Value
from micrograd.nn import MLP, Module
from micrograd.clip import (
    ClipGradResult,
    clip_grad_norm,
    clip_grad_norm_,
    global_grad_norm,
)

# The task's budgets (criterion 2).
PARAM_COUNT = 1_000_000
TIME_LIMIT_S = 2.0
MEMORY_LIMIT_BYTES = 64 * 1024 * 1024


# ---------------------------------------------------------------------------
# Criterion 1: scaling contract and return value
# ---------------------------------------------------------------------------

def test_clip_scales_proportionally_above_threshold():
    a, b = Value(0.0), Value(0.0)
    a.grad, b.grad = 3.0, 4.0  # L2 norm exactly 5

    result = clip_grad_norm_([a, b], max_norm=1.0)

    # Return contract: (norm_before, norm_after, clipped).
    assert isinstance(result, ClipGradResult)
    assert isinstance(result, tuple)
    before, after, clipped = result
    assert (before, after, clipped) == (5.0, pytest.approx(1.0), True)

    # The reported before-norm is the raw global norm ...
    assert result.norm_before == pytest.approx(5.0)
    assert result.total_norm == result.norm_before
    # ... the realised after-norm is the threshold ...
    assert result.norm_after == pytest.approx(1.0, abs=1e-12)
    assert result.post_norm == result.norm_after
    # ... and the flag is exposed under the expected names.
    assert result.clipped is True
    assert result.did_clip is True
    assert result.is_clipped is True
    assert result["clipped"] is True
    assert result["did_clip"] is True
    assert result["norm_before"] == 5.0
    assert result["total_norm"] == 5.0
    assert result["norm_after"] == pytest.approx(1.0)
    assert result.to_dict() == {
        "norm_before": pytest.approx(5.0),
        "norm_after": pytest.approx(1.0),
        "clipped": True,
    }
    assert repr(result).startswith("ClipGradResult(")

    # Every gradient is scaled by the same factor 1/5, in place, and the
    # parameter objects themselves are unchanged.
    assert a.data == 0.0 and b.data == 0.0
    assert a.grad == pytest.approx(0.6, abs=1e-15)
    assert b.grad == pytest.approx(0.8, abs=1e-15)
    assert math.hypot(a.grad, b.grad) == pytest.approx(1.0, abs=1e-12)


def test_zero_norm_is_untouched_and_reported():
    params = [Value(1.0), Value(2.0)]
    params[0].grad = 0
    params[1].grad = 0.0
    grad_objects = [p.grad for p in params]

    result = clip_grad_norm_(params, max_norm=1.0)

    assert result == (0.0, 0.0, False)
    assert result.clipped is False
    # No assignment happened: the exact gradient objects survive.
    assert [p.grad for p in params] == grad_objects
    assert global_grad_norm(params) == 0.0


def test_subthreshold_norm_is_untouched():
    a, b = Value(0.0), Value(0.0)
    a.grad, b.grad = 0.3, 0.4  # norm 0.5 < 1.0
    grad_a, grad_b = a.grad, b.grad

    result = clip_grad_norm_([a, b], max_norm=1.0)

    assert result.norm_before == pytest.approx(0.5)
    assert result.norm_after == result.norm_before
    assert result.clipped is False
    assert a.grad is grad_a and b.grad is grad_b


def test_norm_exactly_at_threshold_is_not_clipped():
    a, b = Value(0.0), Value(0.0)
    a.grad, b.grad = 3.0, 4.0  # norm 5 == max_norm 5 -> strict comparison
    result = clip_grad_norm_([a, b], max_norm=5.0)
    assert result.clipped is False
    assert result.norm_before == pytest.approx(5.0)
    assert result.norm_after == pytest.approx(5.0)
    assert a.grad == 3.0 and b.grad == 4.0


def test_clipping_is_idempotent_at_threshold():
    params = [Value(0.0) for _ in range(8)]
    for i, p in enumerate(params):
        p.grad = 0.1 * (i + 1)
    first = clip_grad_norm_(params, max_norm=1.0)
    assert first.clipped is True
    second = clip_grad_norm_(params, max_norm=1.0)
    # The realised norm is at (or one rounding below) the threshold, so the
    # second pass must not shrink the gradients any further.
    assert second.clipped is False
    assert second.norm_before == pytest.approx(1.0, rel=1e-12, abs=1e-12)
    for p in params:
        assert math.isfinite(p.grad)


@pytest.mark.parametrize("norm_type,expected_norm", [
    (2.0, math.sqrt(3.0 ** 2 + 4.0 ** 2)),
    (1, 7.0),
    (float("inf"), 4.0),
])
def test_norm_types_l2_l1_linf(norm_type, expected_norm):
    a, b = Value(0.0), Value(0.0)
    a.grad, b.grad = 3.0, 4.0
    result = clip_grad_norm_([a, b], max_norm=1.0, norm_type=norm_type)
    assert result.norm_before == pytest.approx(expected_norm)
    assert result.clipped is True
    assert result.norm_after == pytest.approx(1.0, abs=1e-12)
    # The scaled gradients realise the requested norm type.
    if norm_type == 1:
        assert abs(a.grad) + abs(b.grad) == pytest.approx(1.0, abs=1e-12)
    elif norm_type == float("inf"):
        assert max(abs(a.grad), abs(b.grad)) == pytest.approx(1.0, abs=1e-12)
    else:
        assert math.hypot(a.grad, b.grad) == pytest.approx(1.0, abs=1e-12)


def test_invalid_arguments_are_rejected():
    p = Value(1.0)
    p.grad = 1.0
    with pytest.raises(ValueError):
        clip_grad_norm_([p], max_norm=-0.1)
    with pytest.raises(ValueError):
        clip_grad_norm_([p], max_norm=float("nan"))
    with pytest.raises(TypeError):
        clip_grad_norm_([p], max_norm="1.0")
    with pytest.raises(ValueError):
        clip_grad_norm_([p], norm_type=3)
    with pytest.raises(TypeError):
        clip_grad_norm_([object()])
    with pytest.raises(TypeError):
        clip_grad_norm_(42)
    with pytest.raises(TypeError):
        clip_grad_norm_([Value(1.0), 123])


# ---------------------------------------------------------------------------
# Criterion 3: the combined edge-case scenario
# ---------------------------------------------------------------------------

class DuplicatePathsModule(Module):
    """Five shared Value objects exposed through two paths (10 references)."""

    def __init__(self, weights):
        self.weights = weights
        self.path_a = weights
        self.path_b = weights

    def parameters(self):
        return list(self.path_a) + list(self.path_b)


class EmptyModule(Module):
    def parameters(self):
        return []


def test_combined_nan_inf_duplicates_empty_accumulation():
    # ---- NaN / Inf gradients: finite-only clipping policy ---------------
    nan_g = float("nan")
    inf_g = float("inf")
    neg_inf_g = float("-inf")
    p_nan = Value(1.0)
    p_nan.grad = nan_g
    p_inf = Value(1.0)
    p_inf.grad = inf_g
    p_neginf = Value(1.0)
    p_neginf.grad = neg_inf_g
    p_ok = Value(1.0)
    p_ok.grad = 1.0

    for bad, bad_obj in ((nan_g, p_nan), (inf_g, p_inf), (neg_inf_g, p_neginf)):
        good = Value(1.0)
        good.grad = 1.0
        bad_param = Value(1.0)
        bad_param.grad = bad
        result = clip_grad_norm_([bad_param, good], max_norm=1.0)
        assert result.clipped is False
        assert not math.isfinite(result.norm_before)
        assert result.norm_after is result.norm_before
        # Gradients are left exactly untouched (same float object).
        assert bad_param.grad is bad
        assert good.grad == 1.0

    # error_if_nonfinite gives PyTorch-style hard failure.
    with pytest.raises(RuntimeError):
        clip_grad_norm_([p_nan, p_ok], max_norm=1.0, error_if_nonfinite=True)

    # A huge-but-finite gradient whose square would overflow stays clip-able
    # through the overflow-safe norm path.
    huge = Value(1.0)
    huge.grad = 1e200
    result = clip_grad_norm_([huge], max_norm=1.0)
    assert result.clipped is True
    assert abs(huge.grad - 1.0) < 1e-6 * max(1.0, abs(huge.grad))

    # ---- Shared parameters repeated in the iterable: counted once --------
    shared = Value(0.0)
    shared.grad = 3.0
    other = Value(0.0)
    other.grad = 4.0
    # [shared, other, shared] -> three refs, two distinct objects.
    result = clip_grad_norm_([shared, other, shared], max_norm=1.0)
    assert result.norm_before == pytest.approx(5.0)  # not sqrt(34)
    assert result.clipped is True
    assert shared.grad == pytest.approx(0.6, abs=1e-15)  # scaled exactly once
    assert other.grad == pytest.approx(0.8, abs=1e-15)

    # The same guarantee through a Module whose parameters() duplicates refs.
    weights = [Value(0.0) for _ in range(5)]
    for i, w in enumerate(weights):
        w.grad = float(i + 1)
    dup_model = DuplicatePathsModule(weights)
    raw = dup_model.parameters()
    assert len(raw) == 10 and len(set(map(id, raw))) == 5
    expected_norm = math.sqrt(sum((i + 1) ** 2 for i in range(5)))
    result = dup_model.clip_grad_norm_(max_norm=1.0)
    assert result.norm_before == pytest.approx(expected_norm)
    assert result.clipped is True
    factor = 1.0 / expected_norm
    for i, w in enumerate(weights):
        assert w.grad == pytest.approx((i + 1) * factor, rel=1e-12)

    # Literal occurrence semantics remain available as an explicit opt-out.
    s = Value(0.0)
    s.grad = 3.0
    r_occ = clip_grad_norm_([s, s], max_norm=1.0, deduplicate=False)
    # Two occurrences of grad 3 -> norm sqrt(18); the shared object is scaled
    # once per occurrence, matching a literal PyTorch-style loop.
    assert r_occ.norm_before == pytest.approx(math.sqrt(18.0))
    assert r_occ.clipped is True

    # ---- Empty parameter set --------------------------------------------
    for empty in ([], ()):
        result = clip_grad_norm_(empty, max_norm=1.0)
        assert result == (0.0, 0.0, False)
    assert clip_grad_norm_(EmptyModule(), max_norm=1.0) == (0.0, 0.0, False)
    assert EmptyModule().clip_grad_norm() == (0.0, 0.0, False)
    assert global_grad_norm([]) == 0.0

    # ---- Batch accumulation across backward() calls ----------------------
    # Two "micro-batches" sharing one leaf; gradients accumulate via += in
    # the engine exactly as in a training loop without zero_grad().
    x = Value(2.0)
    w = Value(0.5)
    loss_batch_1 = w * x            # dw = x = 2
    loss_batch_1.backward()
    loss_batch_2 = w * (x + 1.0)   # dw += x + 1 = 3  -> w.grad == 5
    loss_batch_2.backward()
    assert w.grad == 5.0
    result = clip_grad_norm_([w], max_norm=1.0)
    assert result.norm_before == 5.0
    assert result.clipped is True
    # Single parameter: L2 norm is |grad|, so scaling by 1/5 leaves grad 1.
    assert result.norm_after == pytest.approx(1.0, abs=1e-15)
    assert w.grad == pytest.approx(1.0, abs=1e-15)


def test_shared_leaf_inside_graph_accumulates_then_clips():
    # The same Value used twice in one forward graph receives the summed
    # gradient from both branches through the unchanged backward() machinery.
    w = Value(0.5)
    x = Value(2.0)
    y = (w * x) + (w * x)
    y.backward()
    assert w.grad == 4.0
    result = clip_grad_norm_([w], max_norm=1.0)
    assert result.norm_before == 4.0
    assert result.norm_after == pytest.approx(1.0, abs=1e-15)
    assert w.grad == pytest.approx(1.0, abs=1e-15)


# ---------------------------------------------------------------------------
# Compatibility: original engine / Module behaviour and import surface
# ---------------------------------------------------------------------------

def test_readme_trajectory_unchanged():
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


def test_accepts_value_generator_nested_and_single_value():
    p1, p2, p3 = Value(0.0), Value(0.0), Value(0.0)
    p1.grad, p2.grad, p3.grad = 1.0, 2.0, 2.0  # L2 norm 3

    # Single bare Value.
    r = clip_grad_norm_(p1, max_norm=0.5)
    assert r.norm_before == 1.0 and r.clipped is True
    assert p1.grad == pytest.approx(0.5)

    # One-shot generator.
    for p in (p1, p2, p3):
        p.grad = {p1: 1.0, p2: 2.0, p3: 2.0}[p]
    r = clip_grad_norm_(iter([p1, p2, p3]), max_norm=1.0)
    assert r.norm_before == pytest.approx(3.0)
    assert r.clipped is True

    # Nested iterables (e.g. a list of per-layer parameter lists).
    for p in (p1, p2, p3):
        p.grad = {p1: 1.0, p2: 2.0, p3: 2.0}[p]
    r = clip_grad_norm_([[p1], [p2, p3]], max_norm=1.0)
    assert r.norm_before == pytest.approx(3.0)
    assert p2.grad == pytest.approx(2.0 / 3.0)
    assert p3.grad == pytest.approx(2.0 / 3.0)

    # A Module whose parameters() returns a generator.
    class GenModule(Module):
        def parameters(self):
            yield p1
            yield p2
            yield p3

    for p in (p1, p2, p3):
        p.grad = {p1: 1.0, p2: 2.0, p3: 2.0}[p]
    r = GenModule().clip_grad_norm(max_norm=1.0)
    assert r.norm_before == pytest.approx(3.0)
    assert r.clipped is True


def test_api_surface_and_import_paths():
    import micrograd
    import micrograd.engine as engine_mod
    import micrograd.nn as nn_mod
    import micrograd.clip as clip_mod

    assert micrograd.clip_grad_norm_ is clip_grad_norm_
    assert engine_mod.clip_grad_norm_ is clip_grad_norm_
    assert clip_mod.clip_grad_norm_ is clip_grad_norm_
    assert nn_mod.clip_grad_norm_ is clip_grad_norm_
    assert micrograd.clip_grad_norm is clip_grad_norm
    assert clip_grad_norm is clip_grad_norm_  # old-name alias is the same op
    assert micrograd.ClipGradResult is ClipGradResult
    assert micrograd.global_grad_norm is global_grad_norm

    # Module convenience entry points.
    model = MLP(2, [4, 1])
    assert callable(model.clip_grad_norm)
    assert callable(model.clip_grad_norm_)
    result = model.clip_grad_norm(max_norm=100.0)
    assert isinstance(result, ClipGradResult)
    assert result.clipped is False


def test_end_to_end_training_with_accumulation_and_clipping():
    """A tiny separable task trains with accumulated batches + clipping."""
    random.seed(1234)  # Neuron initialisation uses the global random module
    rng = random.Random(42)
    data = []
    for _ in range(24):
        data.append(([rng.uniform(-2.2, -0.6), rng.uniform(-1, 1)], -1.0))
    for _ in range(24):
        data.append(([rng.uniform(0.6, 2.2), rng.uniform(-1, 1)], 1.0))

    model = MLP(2, [8, 1])
    lr = 0.02

    def accuracy():
        correct = 0
        for x, y in data:
            score = model([Value(v) for v in x])
            if (score.data > 0) == (y > 0):
                correct += 1
        return correct / len(data)

    acc0 = accuracy()
    losses = []
    half = len(data) // 2
    for _ in range(40):
        model.zero_grad()
        # Two micro-batches; each backward accumulates into the same grads.
        for chunk in (data[:half], data[half:]):
            scores = [model([Value(v) for v in x]) for x, _ in chunk]
            chunk_losses = [(1.0 + -y * s).relu()
                            for s, (_, y) in zip(scores, chunk)]
            loss = sum(chunk_losses, Value(0.0)) / len(chunk)
            loss.backward()
        # One global clip over the accumulated gradients before the update.
        result = clip_grad_norm_(model.parameters(), max_norm=1.0)
        assert math.isfinite(result.norm_before)
        for p in model.parameters():
            p.data -= lr * p.grad
        # Track the full-batch margin loss for a monotone-ish signal.
        scores = [model([Value(v) for v in x]) for x, _ in data]
        full_losses = [(1.0 + -y * s).relu() for s, (_, y) in zip(scores, data)]
        full_loss = sum(full_losses, Value(0.0)) / len(data)
        losses.append(full_loss.data)

    acc1 = accuracy()
    print(f"\n[train] acc {acc0:.2f} -> {acc1:.2f}, "
          f"loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    assert losses[-1] < losses[0]
    assert acc1 >= 0.9


# ---------------------------------------------------------------------------
# Criterion 2: 1M parameters, 2 seconds and 64 MiB extra memory
# ---------------------------------------------------------------------------

def test_1m_parameters_time_and_memory_budget():
    params = [Value(0.0) for _ in range(PARAM_COUNT)]
    for i, p in enumerate(params):
        p.grad = 0.1 + (i % 97) * 0.003  # distinct per-object float values

    tracemalloc.start(1)
    t0 = time.perf_counter()
    result = clip_grad_norm_(params, max_norm=1.0)
    elapsed = time.perf_counter() - t0
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_mib = peak / (1024 * 1024)
    print(
        f"\n[perf] {PARAM_COUNT:,} params clipped in {elapsed:.3f}s "
        f"({PARAM_COUNT / elapsed:,.0f} params/s), tracemalloc peak "
        f"{peak_mib:.2f} MiB; before={result.norm_before:.1f} "
        f"after={result.norm_after:.6f} clipped={result.clipped}",
    )

    assert result.clipped is True
    assert result.norm_after == pytest.approx(1.0, abs=1e-9)
    # Every one of the million gradients was actually scaled.
    assert params[0].grad == pytest.approx(
        (0.1 + 0) / result.norm_before, rel=1e-12)
    assert params[-1].grad == pytest.approx(
        (0.1 + (PARAM_COUNT - 1) % 97 * 0.003) / result.norm_before,
        rel=1e-12)

    assert elapsed < TIME_LIMIT_S, (
        f"clipping {PARAM_COUNT} parameters took {elapsed:.3f}s "
        f"(limit {TIME_LIMIT_S}s)"
    )
    assert peak < MEMORY_LIMIT_BYTES, (
        f"extra traced memory peak {peak_mib:.1f} MiB exceeds 64 MiB"
    )
