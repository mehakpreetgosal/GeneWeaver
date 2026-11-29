"""
benchmark_gpu.py - time the GPU search against the CPU baselines (Week 2 / mid-project audit).

What it reports:
  * correctness first: GPU hits must equal CPU hits on a verification slice
  * GPU time split into host->device copy, kernel, device->host copy
  * end-to-end bases/second (all three parts), and speedup vs pure Python (naive) and NumPy
  * the exact GPU model, because speedups only mean something with the hardware named

Timing rules followed here: warm-up first (JIT compile excluded), cuda.synchronize() before reading
the clock, non-N bases counted, best of N repeats for the GPU.

Usage:
  python benchmark_gpu.py --fasta data/chr21.fa --guide GACGCATAAAGATGAGACGC
  python benchmark_gpu.py --fasta data/chr21.fa --guide ... --cpu-size 5000000 --max-mm 3
"""
import argparse
import json
import time

import numpy as np
from Bio import SeqIO
from numba import cuda

import cpu_baseline
import gpu_search
import numpy_search
from benchmark import find_clean_start, human_time, GENOME_SIZE
from parser import N_CODE, chunk_array, encode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--guide", required=True)
    ap.add_argument("--max-mm", type=int, default=3)
    ap.add_argument("--cpu-size", type=int, default=2_000_000,
                    help="slice size (bases) used to time and verify the CPU code")
    ap.add_argument("--chunk-size", type=int, default=None,
                    help="bases per chunk; default is chosen from free VRAM")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="benchmark_gpu_results.json")
    a = ap.parse_args()
    guide = a.guide.upper()

    if not gpu_search.gpu_available():
        print("No CUDA GPU found (simulator would be far too slow to benchmark). "
              "Run this on Colab/Kaggle or a machine with an NVIDIA GPU.")
        return

    dev = cuda.get_current_device()
    name = dev.name.decode() if isinstance(dev.name, bytes) else dev.name
    info = gpu_search.memory_info()
    print(f"GPU: {name}" + (f" | VRAM free {info[0] / 1e9:.1f} / {info[1] / 1e9:.1f} GB" if info else ""))

    rec = next(SeqIO.parse(a.fasta, "fasta"))
    arr = encode(str(rec.seq))
    real = int((arr != N_CODE).sum())
    chunk_size = a.chunk_size or gpu_search.suggest_chunk_size()
    print(f"{rec.id}: {len(arr):,} bases ({real:,} non-N); chunk size {chunk_size:,}\n")

    searcher = gpu_search.GPUSearcher(guide, a.max_mm, max_chunk_bases=chunk_size)
    searcher.warm_up()

    # ---------- 1. correctness on a clean slice (GPU vs CPU)
    start = find_clean_start(arr, a.cpu_size)
    sl = arr[start:start + a.cpu_size]
    cs_small = min(chunk_size, 1_000_000)
    small = gpu_search.GPUSearcher(guide, a.max_mm, max_chunk_bases=cs_small)
    small.warm_up()
    cpu_hits = cpu_baseline.search_chunks(chunk_array("v", sl, cs_small), guide, a.max_mm)
    gpu_hits = small.search_chunks(chunk_array("v", sl, cs_small))
    same = cpu_hits == gpu_hits
    print(f"Correctness on {len(sl):,}-base slice: GPU == CPU -> {same} ({len(gpu_hits)} hits)")
    assert same, "GPU and CPU disagree: fix the kernel before trusting any timing"

    # ---------- 2. CPU timings on the same slice
    def time_cpu(fn, **kw):
        t0 = time.perf_counter()
        fn(chunk_array("c", sl, cs_small), guide, a.max_mm, **kw)
        return len(sl) / (time.perf_counter() - t0)

    bps_naive = time_cpu(cpu_baseline.search_chunks, naive=True)
    bps_numpy = time_cpu(numpy_search.search_chunks)

    # ---------- 3. GPU on the full chromosome, best of N
    best = None
    for _ in range(a.repeats):
        searcher.t_h2d = searcher.t_kernel = searcher.t_d2h = 0.0
        cuda.synchronize()
        t0 = time.perf_counter()
        hits = searcher.search_chunks(chunk_array("bench", arr, chunk_size))
        cuda.synchronize()
        total = time.perf_counter() - t0
        if best is None or total < best["total"]:
            best = {"total": total, "h2d": searcher.t_h2d, "kernel": searcher.t_kernel,
                    "d2h": searcher.t_d2h, "hits": len(hits)}
    bps_gpu = real / best["total"]
    bps_kernel = real / best["kernel"] if best["kernel"] > 0 else float("inf")

    # ---------- report
    print(f"\nGPU full {rec.id}: {best['total']:.3f}s total | H2D {best['h2d']:.3f}s | "
          f"kernel {best['kernel']:.3f}s | D2H {best['d2h']:.3f}s | {best['hits']} hits")
    rows = [("Pure Python (naive)", bps_naive), ("NumPy", bps_numpy),
            ("GPU end-to-end", bps_gpu), ("GPU kernel only", bps_kernel)]
    print(f"\n{'Method':24} {'Bases/s':>16} {'Est. 3.2B bases':>18} {'Speedup vs naive':>18}")
    print("-" * 80)
    for label, bps in rows:
        print(f"{label:24} {bps:>16,.0f} {human_time(GENOME_SIZE / bps):>18} {bps / bps_naive:>17,.0f}x")
    print(f"\nGPU vs NumPy (end-to-end): {bps_gpu / bps_numpy:,.1f}x")
    print("Mid-project target: >= 100x vs pure Python ->",
          "PASS" if bps_gpu / bps_naive >= 100 else "NOT YET")

    with open(a.out, "w") as f:
        json.dump({"gpu_name": name, "guide": guide, "max_mm": a.max_mm, "chunk_size": chunk_size,
                   "bases": real, "correct": same, "gpu_timing": best,
                   "bases_per_sec": {"naive_python": bps_naive, "numpy": bps_numpy,
                                     "gpu_end_to_end": bps_gpu, "gpu_kernel_only": bps_kernel}},
                  f, indent=2)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
