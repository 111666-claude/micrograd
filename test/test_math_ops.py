"""Tests for the numerically stable scalar math operators (exp/log/tanh)
and the stable softmax / log-sum-exp / cross-entropy helpers.

Covers acceptance criteria 1 and 3 of the UID-278 task:
* forward values agree with a high-precision (Decimal) reference and with
  PyTorch float64 when available;
* gradients flow through chained expressions (finite differences + torch);
* log(<=", 0), exp overflow and tanh saturation have explicit/limit
  semantics;
* extreme-shift softmax / log-sum-exp, shared nodes, NaN propagation and
  repeated backward all behave;
* the original Value arithmetic and the README example do not regress;
* the 2,000,000-op construction/forward budget and the 128 MiB peak memory
  budget hold for streaming workloads.
"""

import math
import os
import random
import sys
import time
import tracemalloc
from decimal import Decimal, getcontext

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from micrograd.engine import Value, cross_entropy, log_softmax, softmax  # noqa: E402

getcontext().prec = 60


# ----------------------------------------------------------------------
# high-precision scalar references (Decimal)
# ----------------------------------------------------------------------

def _dec_exp(x):
    return float(Decimal(repr(x)).exp())


def _dec_log(x):
    return float(Decimal(repr(x)).ln())


def _dec_tanh(x):
    d = Decimal(repr(x))
    e2 = (Decimal(2) * d).exp()
    return float((e2 - 1) / (e2 + 1))


def test_forward_matches_high_precision_reference():
    for x in (-3.0, -0.5, 0.0, 0.5, 2.0, 5.0):
        assert abs(Value(x).exp().data - _dec_exp(x)) <= 1e-12 * max(1.0, abs(_dec_exp(x)))
        assert abs(Value(x).tanh().data - _dec_tanh(x)) <= 1e-12 * max(1.0, abs(_dec_tanh(x)))
    for x in (0.1, 1.0, 2.5, 100.0):
        assert abs(Value(x).log().data - _dec_log(x)) <= 1e-12 * max(1.0, abs(_dec_log(x)))


def test_forward_matches_math_library():
    for x in (-10.0, -1.0, 0.0, 1.0, 10.0):
        assert Value(x).exp().data == math.exp(x)
        assert Value(x).tanh().data == math.tanh(x)
    for x in (1e-300, 0.5, 1.0, 1e300):
        assert Value(x).log().data == math.log(x)


# ----------------------------------------------------------------------
# gradients: independent central finite differences
# ----------------------------------------------------------------------

def _fd_gradient(build, xs, idx, h=1e-6):
    """Central finite difference of the scalar Value returned by build()."""
    xp = list(xs)
    xm = list(xs)
    xp[idx] = xs[idx] + h
    xm[idx] = xs[idx] - h
    fp = build([Value(v) for v in xp]).data
    fm = build([Value(v) for v in xm]).data
    return (fp - fm) / (2 * h)


def test_gradients_through_chained_math_expressions_finite_diff():
    def chain1(vs):
        return vs[0].exp().log().tanh()

    x = [0.7]
    v = [Value(x[0])]
    y = chain1(v)
    y.backward()
    fd = _fd_gradient(chain1, x, 0)
    assert abs(v[0].grad - fd) < 1e-5 * max(1.0, abs(fd))

    def chain2(vs):
        return (vs[0].tanh() * vs[1].exp() + vs[2].log()) ** 2

    xs = [-0.8, 0.6, 3.0]
    vs = [Value(x) for x in xs]
    y = chain2(vs)
    y.backward()
    for i, x in enumerate(xs):
        fd = _fd_gradient(chain2, xs, i)
        assert abs(vs[i].grad - fd) < 2e-5 * max(1.0, abs(fd)), (i, vs[i].grad, fd)


def test_math_gradients_match_torch_float64():
    torch = pytest.importorskip("torch")

    def run(mg_build, pt_build, xs):
        mvs = [Value(x) for x in xs]
        mout = mg_build(mvs)
        mout.backward()
        tvs = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in xs]
        tout = pt_build(tvs)
        tout.backward()
        assert abs(mout.data - tout.item()) < 1e-11
        for mv, tv in zip(mvs, tvs):
            assert abs(mv.grad - tv.grad.item()) < 1e-10

    run(lambda v: v[0].exp(), lambda t: torch.exp(t[0]), [0.7])
    run(lambda v: v[0].log(), lambda t: torch.log(t[0]), [2.5])
    run(lambda v: v[0].tanh(), lambda t: torch.tanh(t[0]), [1.3])
    run(lambda v: v[0].exp().log().tanh(),
        lambda t: torch.tanh(torch.log(torch.exp(t[0]))), [1.7])
    run(lambda v: (v[0].tanh() * v[1].exp() + v[2].log()) ** 2,
        lambda t: (torch.tanh(t[0]) * torch.exp(t[1]) + torch.log(t[2])) ** 2,
        [-0.8, 0.6, 3.0])


# ----------------------------------------------------------------------
# edge semantics: explicit errors / limit behavior
# ----------------------------------------------------------------------

def test_log_non_positive_raises_value_error():
    for bad in (0.0, -0.0, -1.0, -1e-300, float("-inf")):
        with pytest.raises(ValueError):
            Value(bad).log()


def test_log_nan_propagates_instead_of_raising():
    y = Value(float("nan")).log()
    assert math.isnan(y.data)
    x = Value(float("nan"))
    x.log().backward()
    assert math.isnan(x.grad)


def test_exp_overflow_raises_overflow_error():
    with pytest.raises(OverflowError):
        Value(1000.0).exp()
    with pytest.raises(OverflowError):
        Value(710.0).exp()
    # just below the float64 max-log threshold stays finite
    assert math.isfinite(Value(709.782712893384).exp().data)
    # large negative input saturates to zero without error
    assert Value(-1000.0).exp().data == 0.0
    # +inf follows the limit
    assert math.isinf(Value(float("inf")).exp().data)


def test_tanh_saturation_has_limit_semantics_and_zero_gradient():
    for big, expected in ((1000.0, 1.0), (-1000.0, -1.0), (40.0, 1.0), (-40.0, -1.0)):
        x = Value(big)
        y = x.tanh()
        assert y.data == expected
        y.backward()
        assert x.grad == 0.0
    # moderate tanh gradient matches 1 - t^2
    x = Value(1.0)
    y = x.tanh()
    y.backward()
    t = math.tanh(1.0)
    assert abs(x.grad - (1 - t * t)) < 1e-15


# ----------------------------------------------------------------------
# stable softmax / log-sum-exp / cross-entropy, extreme shifts
# ----------------------------------------------------------------------

def ref_softmax(xs):
    m = max(xs)
    es = [math.exp(x - m) for x in xs]
    total = sum(es)
    return [e / total for e in es]


def ref_log_softmax(xs):
    # Same stable shifted formulation the engine uses: the unshifted
    # ``x - (m + logsumexp(x-m))`` form loses the small log-sum-exp term to
    # floating-point rounding when m is around 1e20 or larger.
    m = max(xs)
    shifted = [x - m for x in xs]
    lse = math.log(sum(math.exp(s) for s in shifted))
    return [s - lse for s in shifted]


EXTREME_SHIFTS = [1e300, -1e300, 1e20, -1e20, 10000.0, -10000.0, 700.0, -700.0]


@pytest.mark.parametrize("shift", EXTREME_SHIFTS)
def test_softmax_extreme_shift_matches_reference(shift):
    xs = [shift + d for d in (0.0, -1.0, -500.0, 12.5)]
    got = [v.data for v in softmax([Value(x) for x in xs])]
    want = ref_softmax(xs)
    assert sum(got) == pytest.approx(1.0, abs=1e-12)
    for g, w in zip(got, want):
        assert g == pytest.approx(w, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("shift", EXTREME_SHIFTS)
def test_log_softmax_extreme_shift_is_stable(shift):
    xs = [shift + d for d in (0.0, -1.0, -500.0, 12.5)]
    got = [v.data for v in log_softmax([Value(x) for x in xs])]
    want = ref_log_softmax(xs)
    for g, w in zip(got, want):
        assert math.isfinite(g)
        assert g == pytest.approx(w, rel=1e-10, abs=1e-10)


def test_log_sum_exp_identity_and_gradient():
    # explicit log-sum-exp built from the primitives must match the helper
    xs = [10000.0, 9999.0, 9998.0, -10000.0]
    vs = [Value(x) for x in xs]
    m = max(xs)
    exps = [(v - m).exp() for v in vs]
    lse = sum(exps, Value(0.0)).log() + m
    assert lse.data == pytest.approx(m + math.log(sum(math.exp(x - m) for x in xs)), rel=1e-12)
    lse.backward()
    # d LSE / d x_i = softmax_i
    want = ref_softmax(xs)
    for v, w in zip(vs, want):
        assert v.grad == pytest.approx(w, rel=1e-10)


def test_cross_entropy_matches_torch_and_finite_differences():
    torch = pytest.importorskip("torch")
    rng = random.Random(7)
    for _ in range(100):
        n = rng.randint(2, 7)
        scale = 10 ** rng.uniform(-6, 6)
        xs = [rng.uniform(-3, 3) * scale for _ in range(n)]
        target = rng.randrange(n)

        mvs = [Value(x) for x in xs]
        mce = cross_entropy(mvs, target)
        mce.backward()

        tvs = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in xs]
        tce = torch.nn.functional.cross_entropy(
            torch.stack(tvs).unsqueeze(0), torch.tensor([target])
        )
        tce.backward()
        assert mce.data == pytest.approx(tce.item(), rel=1e-10, abs=1e-10)
        for mv, tv in zip(mvs, tvs):
            assert mv.grad == pytest.approx(tv.grad.item(), rel=1e-9, abs=1e-12)

        # independent finite-difference check of one gradient
        fd = _fd_gradient(lambda vs: cross_entropy(vs, target), xs, target)
        assert mvs[target].grad == pytest.approx(fd, rel=2e-5, abs=1e-7)


def test_cross_entropy_extreme_shift_target_is_small_class():
    # large positive shift where the correct target is the near-zero logit
    xs = [1e4, 0.0, -1e4]
    for target in range(3):
        vs = [Value(x) for x in xs]
        ce = cross_entropy(vs, target)
        ce.backward()
        ref = -ref_log_softmax(xs)[target]
        assert ce.data == pytest.approx(ref, rel=1e-10, abs=1e-8)
        assert all(math.isfinite(v.grad) for v in vs)


def test_softmax_helpers_reject_empty():
    with pytest.raises(ValueError):
        softmax([])
    with pytest.raises(ValueError):
        log_softmax(())
    with pytest.raises(IndexError):
        cross_entropy([Value(1.0), Value(2.0)], 5)


# ----------------------------------------------------------------------
# shared nodes, duplicate children, NaN propagation, repeated backward
# ----------------------------------------------------------------------

def test_duplicate_children_receive_gradient_twice():
    a = Value(1.5)
    d = (a + a) * a + a  # 4a + 1
    d.backward()
    assert a.grad == pytest.approx(4 * 1.5 + 1)

    x = Value(3.0)
    y = x * x
    y.backward()
    assert x.grad == pytest.approx(6.0)

    z = Value(2.0)
    w = z + z + z
    w.backward()
    assert z.grad == pytest.approx(3.0)


def test_shared_math_node_between_branches():
    x = Value(0.5)
    e = x.exp()
    u = e.log()       # log(exp(x)) == x
    w = e.tanh()      # tanh(exp(x))
    root = u + w
    root.backward()
    # du/dx = 1 ; dw/dx = sech^2(e^x) * e^x
    ex = math.exp(0.5)
    want = 1.0 + (1.0 - math.tanh(ex) ** 2) * ex
    assert x.grad == pytest.approx(want, rel=1e-12)


def test_shared_node_switching_roots_resets_gradients():
    x = Value(2.0)
    y = x * 3.0
    u = y + 1.0
    w = y * y
    u.backward()
    assert x.grad == pytest.approx(3.0)
    w.backward()
    assert x.grad == pytest.approx(36.0)  # w = 9 x^2 -> 18 x = 36
    u.backward()
    assert x.grad == pytest.approx(3.0)   # deterministic again


def test_repeated_backward_is_idempotent():
    a = Value(0.7)
    b = Value(-1.3)
    y = (a.exp() * b.tanh() + a.log() ** 2)
    y.backward()
    ga1, gb1, gy1 = a.grad, b.grad, y.grad
    y.backward()
    ga2, gb2, gy2 = a.grad, b.grad, y.grad
    y.backward()
    assert (ga1, gb1, gy1) == (ga2, gb2, gy2) == (a.grad, b.grad, 1.0)
    assert gy1 == 1.0


def test_nan_propagates_through_math_graph():
    x = Value(1.0)
    nan = Value(float("nan"))
    y = (x * 2.0 + nan.exp()).tanh()
    y.backward()
    assert math.isnan(y.data)
    assert math.isnan(x.grad)
    assert math.isnan(nan.grad)

    xs = [Value(1.0), Value(float("nan")), Value(2.0)]
    probs = softmax(xs)
    root = sum(probs, Value(0.0))
    root.backward()
    assert all(math.isnan(p.data) for p in probs)
    assert all(math.isnan(v.grad) for v in xs)


def test_combined_extreme_softmax_shared_repeated_scenario():
    # One combined acceptance-style scenario: extreme shift, shared logit
    # node reused by two CE roots, NaN-free finite reference, two backwards.
    base = [Value(1e4), Value(9999.0), Value(9998.0)]
    shared = base[0]
    logits_a = [shared, base[1], base[2]]
    logits_b = [base[1], shared, base[2]]
    ce_a = cross_entropy(logits_a, 0)
    ce_b = cross_entropy(logits_b, 1)
    total = ce_a + ce_b
    total.backward()
    g_shared_first = shared.grad
    g_b1 = base[1].grad
    total.backward()
    # idempotent pass over the same combined graph
    assert shared.grad == g_shared_first
    assert base[1].grad == g_b1
    # gradient sanity vs the analytic softmax Jacobian at the shifted values
    xs = [1e4, 9999.0, 9998.0]
    p = ref_softmax(xs)  # p = softmax([x0, x1, x2])
    # ce_a = CE([x0, x1, x2], target 0):           grads = [p0-1, p1,   p2]
    # ce_b = CE([x1, x0, x2], target 1): target
    #        index 1 is the *permuted* slot holding x0, so its permuted
    #        Jacobian [p1, p0-1, p2] maps back to x1=x1, x0=x0, x2=x2.
    # Therefore the shared nodes accumulate:
    assert shared.grad == pytest.approx(2.0 * (p[0] - 1.0), rel=1e-9)
    assert base[1].grad == pytest.approx(2.0 * p[1], rel=1e-9)
    assert base[2].grad == pytest.approx(2.0 * p[2], rel=1e-9)
    # and the combined objective itself is the sum of the two CE values
    assert total.data == pytest.approx(2.0 * (-math.log(p[0])), rel=1e-12)


def test_extreme_shift_with_representable_deltas_matches_torch():
    torch = pytest.importorskip("torch")
    cases = [
        [1e300, 1e300 - 1e285, 1e300 - 1e284, 1e300 + 1e285],
        [-1e300, -1e300 + 1e285, -1e300 + 1e284],
        [1e20, 1e20 - 1e4, 1e20 + 1e4],
        [1e15, 1e15 - 1.0, 1e15 - 500.0, 1e15 + 12.5],
    ]
    for xs in cases:
        for builder, pt_builder in (
            (softmax, lambda t: torch.softmax(torch.stack(t), 0)),
            (log_softmax, lambda t: torch.log_softmax(torch.stack(t), 0)),
        ):
            mvs = [Value(x) for x in xs]
            mout = builder(mvs)
            sum(mout, Value(0.0)).backward()
            tvs = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in xs]
            tout = pt_builder(tvs)
            tout.sum().backward()
            for m, t in zip(mout, tout.tolist()):
                assert math.isfinite(m.data)
                assert m.data == pytest.approx(t, rel=1e-10, abs=1e-12)
            for mv, tv in zip(mvs, tvs):
                assert mv.grad == pytest.approx(tv.grad.item(), rel=1e-8, abs=1e-10)


# ----------------------------------------------------------------------
# robustness: deep graphs, graphviz-style traversal, original API
# ----------------------------------------------------------------------

def test_deep_math_chain_is_iterative_and_recursion_safe():
    x = Value(0.5)
    for _ in range(50000):
        x = x.tanh()
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(200)
    try:
        x.backward()
    finally:
        sys.setrecursionlimit(old_limit)
    assert x.grad == 1.0  # root of the backward call


def test_value_nodes_are_hashable_for_graph_traversal():
    out = softmax([Value(1.0), Value(2.0), Value(3.0)])[0].exp().tanh()
    nodes, edges = set(), set()

    def build(v):
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                build(child)

    build(out)
    assert any(n._op == "exp" for n in nodes)
    assert any(n._op == "tanh" for n in nodes)
    assert all(isinstance(e, tuple) and len(e) == 2 for e in edges)


def test_readme_example_forward_and_gradients_unchanged():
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
    g.backward()
    assert f"{g.data:.4f}" == "24.7041"
    assert abs(a.grad - 138.83381924198252) < 1e-9
    assert abs(b.grad - 645.5772594752186) < 1e-9


def test_original_arithmetic_still_matches_torch():
    torch = pytest.importorskip("torch")
    x = Value(-4.0)
    z = 2 * x + 2 + x
    q = z.relu() + z * x
    h = (z * z).relu()
    y = h + q + q * x
    y.backward()

    xt = torch.tensor([-4.0]).double()
    xt.requires_grad = True
    zt = 2 * xt + 2 + xt
    qt = zt.relu() + zt * xt
    ht = (zt * zt).relu()
    yt = ht + qt + qt * xt
    yt.backward()
    assert y.data == yt.data.item()
    assert x.grad == xt.grad.item()


# ----------------------------------------------------------------------
# acceptance criterion 2: throughput and memory at 2,000,000 scale
# ----------------------------------------------------------------------

def test_two_million_exp_constructions_and_forward_under_two_seconds():
    n = 2_000_000
    t0 = time.perf_counter()
    acc = 0.0
    for i in range(n):
        x = Value(-2.0 + (i % 40) * 0.1)  # bounded: exp stays in range
        acc += x.exp().data
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"2M exp constructions took {elapsed:.3f}s"
    assert math.isfinite(acc)


def test_streaming_two_million_ops_peak_memory_under_128_mib():
    tracemalloc.start()
    try:
        for i in range(2_000_000):
            y = Value(-1.0 + (i % 20) * 0.1).exp().log().tanh()
            assert math.isfinite(y.data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 128 * 2**20, f"peak tracemalloc {peak / 2**20:.1f} MiB"


def test_retained_deep_chain_memory_under_128_mib():
    n = 100_000
    tracemalloc.start()
    try:
        x = Value(1.0)
        c = Value(1.0)
        for _ in range(n):
            x = x * c + 0.5
        x.backward()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 128 * 2**20, f"peak tracemalloc {peak / 2**20:.1f} MiB"
    # gradient still propagates through the whole chain
    leaf = x
    while leaf._prev:
        leaf = leaf._prev[0]
    assert leaf.grad == pytest.approx(1.0)
