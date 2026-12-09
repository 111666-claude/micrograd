"""Acceptance benchmark for the scalar math operators (UID-278 criterion 2).

Measures:

    2,000,000 operator constructions + forwards within 2 s,
    peak extra memory below 128 MiB.

Timing is measured on the raw loop (``time.perf_counter``); ``tracemalloc``
is run in a *separate* pass so its allocation hooks do not perturb the
throughput number, and ``ru_maxrss`` gives the process high-water RSS.
All workloads are streaming: each iteration's graph is unreachable when the
iteration ends and is freed immediately (no reference cycles -- the backward
rules are shared stateless functions), so peak live memory stays at the size
of one tiny graph.

Shapes (each performs ~2,000,000 math-operator constructions):

* ``exp``      -- 2_000_000 bounded ``Value.exp()`` calls, fresh leaf each.
* ``unary``    -- ~2_000_000 calls split into exp -> log -> tanh chains.
* ``mixed``    -- ~2_000_000 exp/log/tanh calls inside one arithmetic
                  template per iteration.

Run:  python3 bench_math_ops.py [--shape all|exp|unary|mixed] [--strict]
"""

import argparse
import gc
import os
import resource
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from micrograd.engine import Value  # noqa: E402

TARGET_SECONDS = 2.0
TARGET_MEM_MIB = 128.0
N = 2_000_000


def rss_max_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _time_loop(label, iterations, body):
    """Run body(iteration)->float; return (seconds, checksum)."""
    gc.collect()
    gc.disable()
    body(0)  # warm up / bind any constants
    t0 = time.perf_counter()
    acc = 0.0
    for i in range(iterations):
        acc += body(i)
    elapsed = time.perf_counter() - t0
    gc.enable()
    return elapsed, acc


def _memory_peak_mib(iterations, body):
    gc.collect()
    gc.disable()
    tracemalloc.start()
    acc = 0.0
    for i in range(iterations):
        acc += body(i)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    gc.enable()
    return peak / 2**20, acc


def bench_exp():
    iters = N

    def body(i):
        x = Value(-2.0 + (i % 40) * 0.1)  # bounded in [-2, 1.9]
        return x.exp().data

    seconds, checksum = _time_loop("exp", iters, body)
    peak, _ = _memory_peak_mib(iters, body)
    return {"shape": "exp", "ops": iters, "seconds": seconds,
            "peak_mib": peak, "rss_mib": rss_max_mib(), "checksum": checksum}


def bench_unary():
    chains = N // 3  # each chain: exp, log, tanh -> 3 operator constructions

    def body(i):
        x = Value(-1.0 + (i % 20) * 0.1)  # bounded; exp(x) stays in range
        return x.exp().log().tanh().data

    seconds, checksum = _time_loop("unary", chains, body)
    peak, _ = _memory_peak_mib(chains, body)
    return {"shape": "unary_chain", "ops": chains * 3, "seconds": seconds,
            "peak_mib": peak, "rss_mib": rss_max_mib(), "checksum": checksum}


def bench_mixed():
    iters = N // 3  # per iteration: one exp, one log, one tanh

    def body(i):
        x = Value(0.1 + (i % 30) * 0.07)  # strictly positive, bounded
        e = x.exp()
        l = x.log()
        t = x.tanh()
        return (e * t + l).data

    seconds, checksum = _time_loop("mixed", iters, body)
    peak, _ = _memory_peak_mib(iters, body)
    return {"shape": "mixed", "ops": iters * 3, "seconds": seconds,
            "peak_mib": peak, "rss_mib": rss_max_mib(), "checksum": checksum}


BENCHES = {"exp": bench_exp, "unary": bench_unary, "mixed": bench_mixed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", choices=sorted(BENCHES) + ["all"], default="all")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    names = list(BENCHES) if args.shape == "all" else [args.shape]
    ok = True
    for name in names:
        r = BENCHES[name]()
        time_ok = r["seconds"] < TARGET_SECONDS
        mem_ok = r["peak_mib"] < TARGET_MEM_MIB and r["rss_mib"] < TARGET_MEM_MIB
        ok &= time_ok and mem_ok
        print(
            f"[{r['shape']:>10}] ops={r['ops']:>9,}  time={r['seconds']:6.3f}s "
            f"({r['ops'] / r['seconds']:>10,.0f} ops/s)  "
            f"trace_peak={r['peak_mib']:7.3f} MiB  rss_max={r['rss_mib']:7.2f} MiB  "
            f"checksum={r['checksum']:.6f}  time_ok={time_ok} mem_ok={mem_ok}"
        )
    print(f"thresholds: time < {TARGET_SECONDS}s, peak memory < {TARGET_MEM_MIB} MiB "
          f"-> {'PASS' if ok else 'FAIL'}")
    if args.strict and not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
