import math
import sys
import time
import tracemalloc

from micrograd.engine import Value


def _nodes(root):
    """ collect every node reachable from root """
    out = []
    seen = set()
    stack = [root]
    while stack:
        v = stack.pop()
        if id(v) in seen:
            continue
        seen.add(id(v))
        out.append(v)
        stack.extend(v._prev)
    return out


def _leaf(root):
    """ follow the first input of every node down to a leaf """
    while root._prev:
        root = root._prev[0]
    return root


def test_deep_chain_does_not_recurse():
    # a chain far deeper than the interpreter stack limit must still work
    x = Value(1.0)
    for _ in range(50000):
        x = x * 1.0 + 1.0
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(200)
    try:
        x.backward()
    finally:
        sys.setrecursionlimit(old_limit)
    assert _leaf(x).grad == 1.0
    assert x.grad == 1.0


def test_diamond_dag():
    # e = 2 * (a * b) * (a + b)
    # de/da = 2 * (b * (a+b) + a*b), de/db = 2 * (a * (a+b) + a*b)
    a, b = Value(2.0), Value(3.0)
    c = a * b
    d = a + b
    e = c * d + c * d
    e.backward()
    assert a.grad == 2 * (3.0 * 5.0 + 2.0 * 3.0)
    assert b.grad == 2 * (2.0 * 5.0 + 2.0 * 3.0)
    assert e.grad == 1.0


def test_repeated_leaf():
    # b = a + a; c = b * a; d = c + a  =>  d = 2 a^2 + a, dd/da = 4a + 1
    a = Value(1.5)
    b = a + a
    c = b * a
    d = c + a
    d.backward()
    assert a.grad == 4 * 1.5 + 1

    # x * x uses x twice as a child of the same node
    x = Value(3.0)
    y = x * x
    y.backward()
    assert x.grad == 6.0


def test_shared_between_outputs():
    x = Value(2.0)
    y = x * 3.0
    u = y + 1.0
    w = y * y
    u.backward()
    assert (x.grad, y.grad) == (3, 1)
    w.backward()
    # gradients reflect only the current root, not the earlier backward()
    assert (x.grad, y.grad) == (36, 12)
    u.backward()
    assert (x.grad, y.grad) == (3, 1)


def test_repeated_backward_is_deterministic():
    a = Value(3.0)
    y = a * a + a
    y.backward()
    first = a.grad
    y.backward()
    assert a.grad == first == 7.0


def test_empty_graph():
    a = Value(5.0)
    a.backward()
    assert a.grad == 1.0


def test_chunked_construction_matches_oneshot():
    def build(chunk):
        x = Value(1.0)
        steps = 4000
        for start in range(0, steps, chunk):
            for _ in range(min(chunk, steps - start)):
                x = x * 1.0 + 0.5
        return x

    one = build(4000)
    many = build(1)
    one.backward()
    many.backward()
    assert _leaf(one).grad == _leaf(many).grad == 1.0
    # root values and full gradient coverage agree
    assert one.data == many.data


def test_original_small_graph_matches_reference():
    # analytic copy of the README example; PyTorch check lives in test_engine.py
    a, b = Value(-4.0), Value(2.0)
    c = a + b
    d = a * b + b**3
    c = c + c + 1
    c = c + 1 + c + (-a)
    d = d + d * 2 + (b + a).relu()
    d = d + 3 * d + (b - a).relu()
    e = c - d
    f = e**2
    g = f / 2.0
    g = g + 10.0 / f
    g.backward()
    assert abs(a.grad - 138.83381924198252) < 1e-9
    assert abs(b.grad - 645.5772594752186) < 1e-9


def test_large_deep_chain_time_and_memory():
    n = 200000
    tracemalloc.start()
    start = time.perf_counter()
    x = Value(1.0)
    c = Value(1.0)
    for _ in range(n):
        x = x * c + 0.5
    x.backward()
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert elapsed < 3.0, elapsed
    assert peak < 128 * 2**20, peak
    assert _leaf(x).grad == 1.0


def test_large_shared_graph_time_and_memory():
    n = 50000
    tracemalloc.start()
    start = time.perf_counter()
    shared = Value(0.5)
    acc = Value(1.0)
    for _ in range(n):
        a = acc * shared
        b = a + acc
        acc = b * b + a
    acc.backward()
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert elapsed < 3.0, elapsed
    assert peak < 128 * 2**20, peak
    assert shared.grad != 0
