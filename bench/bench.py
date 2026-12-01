"""Speed and memory: Python reference vs fastprep.

    python bench/bench.py [--n 512] [--source PATH]

Speed is the best of 5 runs. Memory is the peak RSS growth during one call,
measured in a fresh subprocess (Linux: VmHWM after resetting it via clear_refs).
The child runs with MALLOC_MMAP_THRESHOLD_=65536 so every buffer >64 KB is its
own mmap: freed memory leaves RSS at once and is not silently reused, which
makes the peak reflect what the code actually holds at the same time.
"""

import argparse
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import fastprep
import reference
from common import save, timeit, upscale_set
from data import DEFAULT_PARQUET, load_images

CORES = os.cpu_count() or 1
HERE = os.path.dirname(os.path.abspath(__file__))


def latency_us(fn, images, rounds=3):
    """Median / p99 per-image latency, microseconds."""
    ts = []
    for _ in range(rounds):
        for b in images:
            t0 = time.perf_counter()
            fn(b)
            ts.append(time.perf_counter() - t0)
    ts.sort()
    return statistics.median(ts) * 1e6, ts[int(len(ts) * 0.99)] * 1e6


def throughput(images, batch=64):
    """Images/s for each way of preprocessing a stream of batches."""
    chunks = [images[i : i + batch] for i in range(0, len(images), batch)]
    pool = ThreadPoolExecutor(CORES)

    def py_threads(c):
        return np.stack(list(pool.map(reference.from_bytes, c)))

    variants = {
        "python, 1 thread": lambda: [reference.from_bytes_batch(c) for c in chunks],
        f"python, {CORES}-thread pool": lambda: [py_threads(c) for c in chunks],
    }
    for t in sorted({1, 2, 4, 8, CORES}):
        variants[f"rust, {t} thread{'s' if t > 1 else ''}"] = (
            lambda t=t: [fastprep.from_bytes_batch(c, threads=t) for c in chunks]
        )
    out = {}
    for name, fn in variants.items():
        fn()  # warm-up
        out[name] = len(images) / timeit(fn)
    pool.shutdown()
    return out


# ---- memory: runs in a child process --------------------------------------

def _status(field):
    for line in open("/proc/self/status"):
        if line.startswith(field):
            return int(line.split()[1]) * 1024
    raise KeyError(field)


def _child(impl, mode, source, n, large, threads):
    images = load_images(n, source)
    if large:
        images = upscale_set(images)
    single = reference.from_bytes if impl == "python" else fastprep.from_bytes
    if impl == "python":
        batch = reference.from_bytes_batch
    else:
        def batch(imgs):
            return fastprep.from_bytes_batch(imgs, threads=threads)
    for b in images[:8]:  # warm up allocators, LUTs, thread pools
        single(b)
    batch(images[:8])
    import gc

    gc.collect()
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")  # reset VmHWM to current RSS
    base = _status("VmRSS:")
    if mode == "single":
        r = single(images[0])
    else:
        r = batch(images)
    peak = _status("VmHWM:") - base
    print(peak, r.nbytes)


def peak_mem(impl, mode, source, n, large, threads=1):
    cmd = [sys.executable, os.path.abspath(__file__), "--child", impl, mode,
           "--source", source, "--n", str(n), "--threads", str(threads)]
    cmd += ["--large"] if large else []
    env = dict(os.environ, MALLOC_MMAP_THRESHOLD_="65536")
    peak, out_bytes = map(int, subprocess.check_output(cmd, cwd=HERE, env=env).split())
    return peak, out_bytes


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--source", default=DEFAULT_PARQUET)
    ap.add_argument("--child", nargs=2)
    ap.add_argument("--large", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    if a.child:
        return _child(*a.child, a.source, a.n, a.large, a.threads)

    small = load_images(a.n, a.source)
    sets = {"200x200": (small, False), "1024x1024": (upscale_set(small[:128]), True)}
    data, lines = {"cores": CORES}, [f"cores: {CORES}"]
    MB = 1 / 2**20
    for label, (imgs, large) in sets.items():
        py_lat = latency_us(reference.from_bytes, imgs)
        rs_lat = latency_us(fastprep.from_bytes, imgs)
        tp = throughput(imgs)
        mem = {
            "python, single image": peak_mem("python", "single", a.source, 1, large),
            "rust, single image": peak_mem("rust", "single", a.source, 1, large),
            "python, batch of 64": peak_mem("python", "batch", a.source, 64, large),
            "rust, batch of 64, 1 thread": peak_mem("rust", "batch", a.source, 64, large, 1),
            f"rust, batch of 64, {CORES} threads":
                peak_mem("rust", "batch", a.source, 64, large, CORES),
        }
        data[label] = {"latency_us": {"python": py_lat, "rust": rs_lat},
                       "throughput_img_s": tp,
                       "peak_mem_bytes": {k: v[0] for k, v in mem.items()}}

        base = tp["python, 1 thread"]
        lines += ["", f"== {label} JPEGs, {len(imgs)} images ==",
                  "single-image latency (median / p99, us)",
                  f"  python   {py_lat[0]:8.0f} / {py_lat[1]:8.0f}",
                  f"  rust     {rs_lat[0]:8.0f} / {rs_lat[1]:8.0f}"
                  f"   -> {py_lat[0] / rs_lat[0]:.1f}x faster",
                  "throughput, batches of 64 (img/s, speedup vs python 1 thread)"]
        lines += [f"  {k:<26}{v:>9.0f}{v / base:>8.1f}x" for k, v in tp.items()]
        lines.append("peak extra memory during one call (MB, output array included)")
        for k, (peak, out_bytes) in mem.items():
            ref = mem["python, " + ("single image" if "single" in k else "batch of 64")][0]
            vs = "" if k.startswith("python") else f"   {(peak - ref) / ref:+.0%} vs python"
            lines.append(f"  {k:<30}{peak * MB:8.2f}   (output {out_bytes * MB:.2f}){vs}")
    save("bench", data, "\n".join(lines))


if __name__ == "__main__":
    main()
