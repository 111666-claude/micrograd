"""Acceptance tests for the batch autograd entry points.

Covers the three acceptance criteria from the task:

1. mixed add/mul/ReLU, zero outputs and shared leaves match an independent
   scalar ``Value`` oracle per root; empty batches and repeated calls are
   deterministic.
2. (performance is exercised by ``bench_batch.py``, not pytest)
3. shared leaves + duplicate roots + chunked feeding compose without
   duplicate computation or cross-talk; the scalar API stays compatible.

The tests use only the stdlib plus ``micrograd`` (no torch) so they are fast
and can run in a memory-tight process.
"""

import random

import pytest

import micrograd
from micrograd.engine import Value, batch_backward, zero_grads
from micrograd.batch import (
    BatchValue,
    Batch,
    batch_backward as array_batch_backward,
    zero_grads as array_zero_grads,
)


TOL = 1e-10


# ---------------------------------------------------------------------------
# Oracle: every row / root is differentiated by the original scalar Value API
# ---------------------------------------------------------------------------

def scalar_mixed(a, b, s, w):
    """Same expression shape as ``batch_mixed`` below, built from scalar Values."""
    ab = a * b
    x = ab + s
    t = (x + a).relu()
    u = t * b
    v = (s + ab).relu()
    return u + v + (a * w) * 0.5


def batch_mixed(a, b, s, w):
    """BatchValue twin of ``scalar_mixed`` (identical operator structure)."""
    ab = a * b
    x = ab + s
    t = (x + a).relu()
    u = t * b
    v = (s + ab).relu()
    return u + v + (a * w) * 0.5


def scalar_all_ops(a, b, c):
    return ((a + b) * c - a) / (b + 1.0) ** 2 + (-c).relu() * (a / (c + 2.0))


def batch_all_ops(a, b, c):
    return ((a + b) * c - a) / (b + 1.0) ** 2 + (-c).relu() * (a / (c + 2.0))


# ---------------------------------------------------------------------------
# Criterion 1a: array-backed engine vs per-row scalar oracle
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed,n", [(0, 64), (1, 257), (2, 1000)])
def test_batch_value_mixed_matches_scalar_oracle(seed, n):
    rng = random.Random(seed)
    A = [rng.uniform(-2.0, 2.0) for _ in range(n)]
    B = [rng.uniform(-2.0, 2.0) for _ in range(n)]
    S = rng.uniform(-1.0, 1.0)
    W = rng.uniform(-2.0, 2.0)

    a = BatchValue(A)
    b = BatchValue(B)
    s = BatchValue(S)      # shared scalar leaf broadcast to every row
    w = BatchValue(W)      # second shared scalar leaf
    y = batch_mixed(a, b, s, w)
    y.backward()

    exp_s_grad = 0.0
    exp_w_grad = 0.0
    for i in range(n):
        oa, ob, os_, ow = Value(A[i]), Value(B[i]), Value(S), Value(W)
        oy = scalar_mixed(oa, ob, os_, ow)
        oy.backward()

        assert abs(y.data[i] - oy.data) <= 1e-12
        assert abs(a.grad[i] - oa.grad) <= TOL, (i, a.grad[i], oa.grad)
        assert abs(b.grad[i] - ob.grad) <= TOL, (i, b.grad[i], ob.grad)
        exp_s_grad += os_.grad
        exp_w_grad += ow.grad

    # Shared broadcast leaves accumulate the sum over all rows exactly as a
    # single shared Value leaf would across independent scalar roots.
    assert abs(s.grad - exp_s_grad) <= TOL * max(1.0, abs(exp_s_grad))
    assert abs(w.grad - exp_w_grad) <= TOL * max(1.0, abs(exp_w_grad))


def test_batch_value_zero_outputs_and_exact_zero():
    # Force ReLU inputs to be strictly negative, exactly zero, and positive.
    A = [-3.0, 0.0, 2.0, -0.5, 0.0]
    B = [1.0, 1.0, 1.0, 1.0, -1.0]
    s = BatchValue(0.0)
    a = BatchValue(A)
    b = BatchValue(B)
    y = (a * b + s).relu()
    y.backward()

    for i in range(len(A)):
        oa, ob, os_ = Value(A[i]), Value(B[i]), Value(0.0)
        oy = (oa * ob + os_).relu()
        oy.backward()
        assert y.data[i] == oy.data
        assert a.grad[i] == oa.grad
        assert b.grad[i] == ob.grad


def test_batch_value_all_operators_and_reflected():
    rng = random.Random(7)
    n = 128
    A = [rng.uniform(-1.5, 1.5) for _ in range(n)]
    B = [rng.uniform(0.2, 2.0) for _ in range(n)]   # keep denominators/powers sane
    C = [rng.uniform(-1.0, 1.0) for _ in range(n)]

    a, b, c = BatchValue(A), BatchValue(B), BatchValue(C)
    y = batch_all_ops(a, b, c)
    y.backward()

    for i in range(n):
        oa, ob, oc = Value(A[i]), Value(B[i]), Value(C[i])
        oy = scalar_all_ops(oa, ob, oc)
        oy.backward()
        assert abs(y.data[i] - oy.data) <= 1e-10
        assert abs(a.grad[i] - oa.grad) <= 1e-9
        assert abs(b.grad[i] - ob.grad) <= 1e-9
        assert abs(c.grad[i] - oc.grad) <= 1e-9

    # Reflected / scalar forms behave like the scalar API on fresh grad state.
    a.zero_grad(); b.zero_grad(); c.zero_grad()
    z = 2.0 + a * 0.5 - b / 3.0 + (-c)
    z.backward()
    for i in range(n):
        oa, ob, oc = Value(A[i]), Value(B[i]), Value(C[i])
        oz = 2.0 + oa * 0.5 - ob / 3.0 + (-oc)
        oz.backward()
        assert abs(z.data[i] - oz.data) <= 1e-12
        assert abs(a.grad[i] - oa.grad) <= 1e-12
        assert abs(b.grad[i] - ob.grad) <= 1e-12
        assert abs(c.grad[i] - oc.grad) <= 1e-12


# ---------------------------------------------------------------------------
# Criterion 1 + 3: fused Value batch_backward vs independent scalar oracle,
# with shared leaves, duplicate roots and chunked feeding
# ---------------------------------------------------------------------------

def build_value_batch2(seed, n_roots, k_shared):
    """Batch where every root uses the shared S leaves and one shared W leaf."""
    rng = random.Random(seed)
    shared_s = [Value(rng.uniform(-2.0, 2.0)) for _ in range(k_shared)]
    shared_w = Value(rng.uniform(-1.0, 1.0))
    priv = []
    roots = []
    for i in range(n_roots):
        p = Value(rng.uniform(-2.0, 2.0))
        q = Value(rng.uniform(-2.0, 2.0))
        priv.append((p, q))
        roots.append(scalar_mixed(p, q, shared_s[i % k_shared], shared_w))
    return roots, shared_s, shared_w, priv


def oracle_shared_grads(seed, n_roots, k_shared, dup_entries):
    """Compute expected shared-leaf gradients with per-root scalar oracles.

    ``dup_entries`` is a list of root indices appended as extra occurrences.
    Returns (expected_s_grads list, expected_w_grad, per-root private grads).
    """
    rng = random.Random(seed)
    s_vals = [rng.uniform(-2.0, 2.0) for _ in range(k_shared)]
    w_val = rng.uniform(-1.0, 1.0)
    rows = []
    for i in range(n_roots):
        p_val, q_val = rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)
        rows.append((p_val, q_val))

    expected_s = [0.0] * k_shared
    expected_w = 0.0
    expected_priv = []

    def one(p_val, q_val, s_idx):
        nonlocal expected_w
        p, q, s, w = Value(p_val), Value(q_val), Value(s_vals[s_idx]), Value(w_val)
        y = scalar_mixed(p, q, s, w)
        y.backward()
        expected_s[s_idx] += s.grad
        expected_w += w.grad
        return p.grad, q.grad

    for i, (pv, qv) in enumerate(rows):
        expected_priv.append(one(pv, qv, i % k_shared))
    for idx in dup_entries:
        pv, qv = rows[idx]
        one(pv, qv, idx % k_shared)
    return expected_s, expected_w, expected_priv


def test_value_fusion_matches_oracle_with_shared_and_duplicates():
    seed, n, k = 123, 40, 4
    dup = [0, 7, 0]  # root 0 twice more -> multiplicity 3 total for root 0
    roots, shared_s, shared_w, priv = build_value_batch2(seed, n, k)
    for idx in dup:
        roots.append(roots[idx])

    batch_backward(roots)

    exp_s, exp_w, exp_priv = oracle_shared_grads(seed, n, k, dup)

    for k_i in range(k):
        assert abs(shared_s[k_i].grad - exp_s[k_i]) <= 1e-9 * max(1.0, abs(exp_s[k_i]))
    assert abs(shared_w.grad - exp_w) <= 1e-9 * max(1.0, abs(exp_w))

    # Private leaves of normally-occurring roots match their single oracle.
    for i, (p, q) in enumerate(priv):
        ep, eq = exp_priv[i]
        mult = 1 + dup.count(i)
        assert abs(p.grad - mult * ep) <= 1e-9 * max(1.0, abs(ep)), (i, p.grad, mult * ep)
        assert abs(q.grad - mult * eq) <= 1e-9 * max(1.0, abs(eq)), (i, q.grad, mult * eq)


def test_chunked_value_feeding_equals_one_shot():
    seed, n, k = 99, 53, 5
    dup = [2, 40]

    # Graph A: one-shot fused pass over the full list (with duplicates).
    roots_a, ss_a, w_a, priv_a = build_value_batch2(seed, n, k)
    full_a = list(roots_a) + [roots_a[i] for i in dup]
    batch_backward(full_a)

    # Graph B: identical construction, fed in chunks (duplicates placed in
    # separate chunks on purpose to exercise cross-chunk multiplicity).
    roots_b, ss_b, w_b, priv_b = build_value_batch2(seed, n, k)
    full_b = list(roots_b) + [roots_b[i] for i in dup]
    chunk_size = 13
    for c in range(0, len(full_b), chunk_size):
        batch_backward(full_b[c:c + chunk_size])  # accumulate across chunks

    # Expected values from the independent scalar oracle (with duplicate
    # entries carrying their multiplicity).
    exp_s, exp_w, exp_priv = oracle_shared_grads(seed, n, k, dup)
    dup_counts = {i: dup.count(i) for i in set(dup)}

    # Every named leaf gradient must agree between one-shot and chunked
    # execution and with the scalar oracle.  (Topo order itself is set-driven
    # and may differ across the two separately allocated graphs, so compare by
    # leaf role rather than positional topo index.)
    for ki in range(k):
        assert abs(ss_b[ki].grad - ss_a[ki].grad) <= 1e-9 * max(1.0, abs(ss_a[ki].grad))
        assert abs(ss_b[ki].grad - exp_s[ki]) <= 1e-8 * max(1.0, abs(exp_s[ki]))
    assert abs(w_b.grad - w_a.grad) <= 1e-9 * max(1.0, abs(w_a.grad))
    assert abs(w_b.grad - exp_w) <= 1e-8 * max(1.0, abs(exp_w))
    for i in range(n):
        pa, qa = priv_a[i]
        pb, qb = priv_b[i]
        ep, eq = exp_priv[i]
        mult = 1 + dup_counts.get(i, 0)
        assert abs(pb.grad - pa.grad) <= 1e-9 * max(1.0, abs(pa.grad)), i
        assert abs(qb.grad - qa.grad) <= 1e-9 * max(1.0, abs(qa.grad)), i
        assert abs(pb.grad - mult * ep) <= 1e-8 * max(1.0, abs(mult * ep)), i
        assert abs(qb.grad - mult * eq) <= 1e-8 * max(1.0, abs(mult * eq)), i


def test_empty_batch_and_single_root():
    assert batch_backward([]) == ()
    assert array_batch_backward([]) == ()
    assert micrograd.batch_backward([]) == ()
    zero_grads([])
    array_zero_grads([])

    x = Value(2.0)
    out = batch_backward(x)
    assert out == (x,)
    assert x.grad == 1.0

    bv = BatchValue([1.0, 2.0, 3.0])
    assert array_batch_backward(bv)[0] is bv
    assert bv.grad == [1.0, 1.0, 1.0]


def test_repeated_calls_deterministic_with_reset():
    seed, n, k = 5, 20, 3
    roots, shared_s, shared_w, priv = build_value_batch2(seed, n, k)
    batch_backward(roots, reset=True)
    root_snap = [r.grad for r in roots]
    leaf_snap = [s.grad for s in shared_s] + [shared_w.grad]
    priv_snap = [(p.grad, q.grad) for p, q in priv]

    # Second call with reset must reproduce the identical result.
    batch_backward(roots, reset=True)
    assert [s.grad for s in shared_s] + [shared_w.grad] == pytest.approx(leaf_snap, rel=1e-12)
    assert [(p.grad, q.grad) for p, q in priv] == pytest.approx(priv_snap, rel=1e-12)
    assert [r.grad for r in roots] == root_snap

    # Explicit zero + default accumulation is equivalent to reset=True.
    zero_grads(roots)
    batch_backward(roots)
    assert [s.grad for s in shared_s] + [shared_w.grad] == pytest.approx(leaf_snap, rel=1e-12)
    assert [(p.grad, q.grad) for p, q in priv] == pytest.approx(priv_snap, rel=1e-12)


def test_unified_dispatcher_accepts_batchvalue():
    x = BatchValue([1.0, 2.0, 3.0])
    y = (x * 2.0).relu()
    # engine.batch_backward must dispatch BatchValue roots to the array engine.
    ret = batch_backward([y])
    assert ret == (y,)
    assert y.data == [2.0, 4.0, 6.0]
    assert x.grad == [2.0, 2.0, 2.0]


def test_batch_helper_sugar():
    batch = Batch()
    x = batch.leaf([1.0, 2.0, 3.0])
    w = batch.scalar(2.0)
    y = (x * w + 1.0).relu()
    batch.backward(y)
    assert x.grad == [2.0, 2.0, 2.0]
    # dw/dy-seed = sum_i x_i = 1 + 2 + 3 = 6 (w is the shared scalar leaf).
    assert w.grad == 6.0
    batch.zero_grad(y)
    assert x.grad == [0.0, 0.0, 0.0]
    assert w.grad == 0.0


# ---------------------------------------------------------------------------
# Criterion 3 at the array layer: chunk rows with a shared scalar leaf
# ---------------------------------------------------------------------------

def test_array_chunked_rows_accumulate_shared_scalar():
    rng = random.Random(31)
    n = 500
    A = [rng.uniform(-2, 2) for _ in range(n)]
    B = [rng.uniform(-2, 2) for _ in range(n)]
    S = 0.42
    W = -0.8

    # One-shot reference.
    a_full, b_full, s_full, w_full = BatchValue(A), BatchValue(B), BatchValue(S), BatchValue(W)
    y_full = batch_mixed(a_full, b_full, s_full, w_full)
    y_full.backward()

    # Chunked feeding: each chunk builds its own row leaves but reuses the
    # same shared scalar nodes, whose gradients accumulate across chunks.
    s_chunk, w_chunk = BatchValue(S), BatchValue(W)
    ga_chunks, gb_chunks = [], []
    chunk = 128
    for c0 in range(0, n, chunk):
        sl = slice(c0, c0 + chunk)
        ac = BatchValue(A[sl])
        bc = BatchValue(B[sl])
        yc = batch_mixed(ac, bc, s_chunk, w_chunk)
        yc.backward()
        ga_chunks.extend(ac.grad)
        gb_chunks.extend(bc.grad)

    for i in range(n):
        assert abs(ga_chunks[i] - a_full.grad[i]) <= 1e-12
        assert abs(gb_chunks[i] - b_full.grad[i]) <= 1e-12
    assert abs(s_chunk.grad - s_full.grad) <= 1e-9 * max(1.0, abs(s_full.grad))
    assert abs(w_chunk.grad - w_full.grad) <= 1e-9 * max(1.0, abs(w_full.grad))


def test_scalar_api_unchanged_semantics():
    # The original example from the README must still produce identical numbers.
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
    assert abs(g.data - 24.7041) < 1e-4
    assert abs(a.grad - 138.8338) < 1e-3
    assert abs(b.grad - 645.5773) < 1e-3
