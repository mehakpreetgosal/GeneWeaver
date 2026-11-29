"""
memory_check.py - prove the pipeline never runs out of GPU memory, however big the input is.

Idea: allocate the GPU buffers ONCE (like the real pipeline), then stream far more data through
them than the GPU can hold (default: 2x total VRAM). If memory use stays flat, an arbitrarily large
genome is safe. Chunks are random DNA made on the fly, so no big file is needed.

Prints free VRAM before / during / after, the peak, and a PASS/FAIL line for your report.

Usage:
  python memory_check.py                 # stream 2x total VRAM
  python memory_check.py --factor 4 --chunk-size 64000000
"""
import argparse
import time

import numpy as np
from numba import cuda

import gpu_search
from parser import Chunk, OVERLAP

GUIDE = "GACGCATAAAGATGAGACGC"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--factor", type=float, default=2.0, help="stream this many times total VRAM")
    ap.add_argument("--chunk-size", type=int, default=None)
    ap.add_argument("--max-mm", type=int, default=3)
    a = ap.parse_args()

    if not gpu_search.gpu_available():
        print("No CUDA GPU found: run this on Colab/Kaggle or an NVIDIA machine.")
        return
    info = gpu_search.memory_info()
    free0, total = info
    chunk = a.chunk_size or gpu_search.suggest_chunk_size()
    target = int(total * a.factor)
    n_chunks = max(1, target // chunk)
    print(f"VRAM total {total / 1e9:.2f} GB, free {free0 / 1e9:.2f} GB")
    print(f"Streaming {n_chunks} chunks x {chunk:,} bases = {n_chunks * chunk / 1e9:.2f} GB "
          f"({n_chunks * chunk / total:.1f}x total VRAM)\n")

    searcher = gpu_search.GPUSearcher(GUIDE, a.max_mm, max_chunk_bases=chunk)
    searcher.warm_up()
    free_after_alloc = gpu_search.memory_info()[0]

    rng = np.random.default_rng(0)
    base = rng.integers(0, 4, chunk + OVERLAP, dtype=np.uint8)   # reused host buffer (random DNA)
    min_free = free_after_alloc
    t0 = time.perf_counter()
    try:
        for i in range(n_chunks):
            base[:64] = rng.integers(0, 4, 64, dtype=np.uint8)   # vary the data a little
            searcher.search_chunk(Chunk("mem", i * chunk, base, chunk))
            min_free = min(min_free, gpu_search.memory_info()[0])
            if i % max(1, n_chunks // 10) == 0:
                print(f"  chunk {i + 1}/{n_chunks}: free VRAM {gpu_search.memory_info()[0] / 1e9:.2f} GB")
    except Exception as e:                           # includes CUDA out-of-memory errors
        print(f"\nFAIL: {type(e).__name__}: {e}")
        return
    dt = time.perf_counter() - t0

    drift = free_after_alloc - min_free
    print(f"\nProcessed {n_chunks * chunk / 1e9:.2f} GB in {dt:.1f}s with no out-of-memory error.")
    print(f"Free VRAM after allocation: {free_after_alloc / 1e9:.3f} GB | lowest during run: "
          f"{min_free / 1e9:.3f} GB | drift: {drift / 1e6:.1f} MB")
    print("PASS: memory use is flat." if drift < 0.05 * total else "WARNING: memory use grew; investigate.")


if __name__ == "__main__":
    main()
