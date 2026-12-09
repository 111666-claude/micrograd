"""Throughput / RSS benchmark for the micrograd batch entry points.

Measures the acceptance criterion from the task:

    50,000 roots, from construction to retrieving every gradient:
      throughput >= 250,000 roots/s and peak RSS <= 96 MiB
(on the same machine the verifier uses).

The primary mode ``batch`` exercises the array-backed ``BatchValue`` engine:
one mixed add/mul/ReLU template over ``n`` independent rows with a few shared
broadcast scalar leaves (the same workload shape used by test/test_batch.py).
``chunk`` feeds the rows in chunks.  ``fusion`` and ``scalar`` are reference
modes showing the unchanged Value-fusion and per-root scalar baselines.

Run:
    python3 bench_batch.py                 # batch mode, n=50000
    python3 bench_batch.py --mode all      # every mode in fresh subprocesses
    python3 bench_batch.py --n 50000 --mode batch --strict
"""

import argparse
import gc
import os
import random
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from micrograd.engine import Value, batch_backward
from micrograd.batch import BatchValue


TARGET_ROOTS_PER_SEC = 250_000
TARGET_RSS_MIB = 96.0


def rss_max_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def make_row_data(n, seed=20261209):
    rng = random.Random(seed)
    a = [rng.uniform(-2.0, 2.0) for _ in range(n)]
    b = [rng.uniform(-2.0, 2.0) for _ in range(n)]
    return a, b, rng.uniform(-1.0, 1.0), rng.uniform(-2.0, 2.0)


def batch_template(a, b, s, w):
    """Mixed +/×/ReLU template with zero-output ReLU cases and shared scalars."""
    ab = a * b
    x = ab + s
    t = (x + a).relu()
    u = t * b
    v = (s + ab).relu()
    return u + v + (a * w) * 0.5


def retrieve_checksum(values):
    """Touch every returned gradient so retrieval can't be optimized away."""
    total = 0.0
    for g in values:
        total += g
    return total


def run_batch(n, chunksize=None):
    gc.collect()
    gc.disable()  # keep the measurement free of GC scheduling noise
    t0 = time.perf_counter()

    A, B, S, W = make_row_data(n)
    a = BatchValue(A)
    b = BatchValue(B)
    s = BatchValue(S)   # shared leaf across all roots (broadcast scalar)
    w = BatchValue(W)   # second shared leaf

    if chunksize is None:
        y = batch_template(a, b, s, w)
        y.backward()
        # Retrieve all per-row gradients plus the shared scalar gradients.
        checksum = retrieve_checksum(a.grad) + retrieve_checksum(b.grad) + s.grad + w.grad
        n_roots = n
    else:
        ga = [0.0] * n
        gb = [0.0] * n
        for c0 in range(0, n, chunksize):
            sl = slice(c0, min(c0 + chunksize, n))
            ac = BatchValue(A[sl])
            bc = BatchValue(B[sl])
            yc = batch_template(ac, bc, s, w)  # shared scalar nodes reused
            yc.backward()
            ga[c0:sl.stop] = ac.grad
            gb[c0:sl.stop] = bc.grad
        checksum = retrieve_checksum(ga) + retrieve_checksum(gb) + s.grad + w.grad
        a_grad, b_grad = ga, gb
        n_roots = n

    elapsed = time.perf_counter() - t0
    gc.enable()
    rss = rss_max_mib()
    return {
        "mode": "batch" if chunksize is None else f"batch-chunk{chunksize}",
        "n": n_roots,
        "seconds": elapsed,
        "throughput": n_roots / elapsed,
        "rss_mib": rss,
        "checksum": checksum,
        "shared_s_grad": s.grad,
        "shared_w_grad": w.grad,
        "a_grad_sample": (a.grad[0] if chunksize is None else a_grad[0]),
    }


def run_fusion(n):
    """Fused batch_backward over n separately constructed Value roots."""
    gc.collect()
    gc.disable()
    t0 = time.perf_counter()

    A, B, S, W = make_row_data(n)
    shared_s = [Value(S + 0.01 * i) for i in range(4)]
    shared_w = Value(W)
    roots = []
    for i in range(n):
        p = Value(A[i])
        q = Value(B[i])
        roots.append(batch_template(p, q, shared_s[i % 4], shared_w))

    batch_backward(roots)
    checksum = retrieve_checksum([r.grad for r in roots])
    checksum += retrieve_checksum([v.grad for v in shared_s]) + shared_w.grad

    elapsed = time.perf_counter() - t0
    gc.enable()
    return {
        "mode": "value-fusion",
        "n": n,
        "seconds": elapsed,
        "throughput": n / elapsed,
        "rss_mib": rss_max_mib(),
        "checksum": checksum,
    }


def run_scalar(n):
    """The original per-root construct + backward baseline."""
    gc.collect()
    gc.disable()
    t0 = time.perf_counter()

    A, B, S, W = make_row_data(n)
    shared_s = [Value(S + 0.01 * i) for i in range(4)]
    shared_w = Value(W)
    roots = []
    for i in range(n):
        p = Value(A[i])
        q = Value(B[i])
        roots.append(batch_template(p, q, shared_s[i % 4], shared_w))
    for y in roots:
        y.backward()
    checksum = retrieve_checksum([r.grad for r in roots])
    checksum += retrieve_checksum([v.grad for v in shared_s]) + shared_w.grad

    elapsed = time.perf_counter() - t0
    gc.enable()
    return {
        "mode": "scalar",
        "n": n,
        "seconds": elapsed,
        "throughput": n / elapsed,
        "rss_mib": rss_max_mib(),
        "checksum": checksum,
    }


def print_result(r):
    print(
        f"[{r['mode']:>14}] n={r['n']:>6}  time={r['seconds']*1000:8.1f} ms  "
        f"throughput={r['throughput']:10.0f} roots/s  peakRSS={r['rss_mib']:7.1f} MiB"
    )


def run_in_subprocess(mode, n, chunksize=None):
    cmd = [sys.executable, "-I", os.path.abspath(__file__), "--mode", mode, "--n", str(n)]
    if chunksize:
        cmd += ["--chunksize", str(chunksize)]
    import subprocess
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    for line in out.stdout.splitlines():
        if line.startswith("RESULT "):
            import json
            return json.loads(line[len("RESULT "):])
    raise RuntimeError(f"no result from subprocess:\n{out.stdout}\n{out.stderr}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--mode", choices=["batch", "chunk", "fusion", "scalar", "all"], default="batch")
    ap.add_argument("--chunksize", type=int, default=8192)
    ap.add_argument("--strict", action="store_true",
                    help="exit nonzero if the batch mode misses the acceptance thresholds")
    args = ap.parse_args()

    if args.mode == "all":
        for mode in ("batch", "chunk", "fusion", "scalar"):
            r = run_in_subprocess(mode, args.n, args.chunksize if mode == "chunk" else None)
            print_result(r)
        return

    if args.mode == "batch":
        r = run_batch(args.n)
    elif args.mode == "chunk":
        r = run_batch(args.n, chunksize=args.chunksize)
    elif args.mode == "fusion":
        r = run_fusion(args.n)
    else:
        r = run_scalar(args.n)

    print_result(r)
    if args.mode in ("batch", "chunk"):
        ok_t = r["throughput"] >= TARGET_ROOTS_PER_SEC
        ok_m = r["rss_mib"] <= TARGET_RSS_MIB
        print(f"  threshold: throughput >= {TARGET_ROOTS_PER_SEC:,} roots/s -> "
              f"{'PASS' if ok_t else 'FAIL'} ({r['throughput']:,.0f})")
        print(f"  threshold: peak RSS <= {TARGET_RSS_MIB:.0f} MiB -> "
              f"{'PASS' if ok_m else 'FAIL'} ({r['rss_mib']:.1f})")
        if args.strict and not (ok_t and ok_m):
            sys.exit(1)

    # Machine-readable line for the subprocess driver / CI.
    import json
    print("RESULT " + json.dumps(r))


if __name__ == "__main__":
    main()
