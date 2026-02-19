"""Benchmark MicroFlash vs naive attention."""

import torch
import time
import argparse
from microflash import flash_attention, naive_attention


def benchmark_fn(fn, *args, warmup=5, iters=20, **kwargs):
    for _ in range(warmup):
        fn(*args, **kwargs)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn(*args, **kwargs)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000  # ms


def measure_memory(fn, *args, **kwargs):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    out = fn(*args, **kwargs)
    if hasattr(out, 'sum'):
        out.sum().backward()
    torch.cuda.synchronize()
    mem = torch.cuda.max_memory_allocated()
    del out
    torch.cuda.empty_cache()
    return mem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqlens", nargs="+", type=int, default=[256, 512, 1024, 2048])
    parser.add_argument("--B", type=int, default=2)
    parser.add_argument("--H", type=int, default=8)
    parser.add_argument("--D", type=int, default=64)
    parser.add_argument("--causal", action="store_true")
    args = parser.parse_args()

    device = "cuda"
    dtype = torch.float16

    print(f"{'SeqLen':>8} {'Flash(ms)':>10} {'Naive(ms)':>10} {'Speedup':>8} {'Flash(MB)':>10} {'Naive(MB)':>10} {'MemSave':>8}")
    print("-" * 74)

    for N in args.seqlens:
        def make():
            q = torch.randn(args.B, args.H, N, args.D, dtype=dtype, device=device, requires_grad=True)
            k = torch.randn(args.B, args.H, N, args.D, dtype=dtype, device=device, requires_grad=True)
            v = torch.randn(args.B, args.H, N, args.D, dtype=dtype, device=device, requires_grad=True)
            return q, k, v

        q, k, v = make()
        flash_ms = benchmark_fn(flash_attention, q, k, v, causal=args.causal)

        try:
            q2, k2, v2 = make()
            naive_ms = benchmark_fn(naive_attention, q2, k2, v2, causal=args.causal)
        except torch.cuda.OutOfMemoryError:
            naive_ms = float('inf')

        q, k, v = make()
        flash_mem = measure_memory(flash_attention, q, k, v, causal=args.causal)

        try:
            q2, k2, v2 = make()
            naive_mem = measure_memory(naive_attention, q2, k2, v2, causal=args.causal)
        except torch.cuda.OutOfMemoryError:
            naive_mem = float('inf')

        speedup = naive_ms / flash_ms if flash_ms > 0 else 0
        memsave = naive_mem / flash_mem if flash_mem > 0 else 0

        print(f"{N:>8} {flash_ms:>10.2f} {naive_ms:>10.2f} {speedup:>7.2f}x {flash_mem/1e6:>9.1f} {naive_mem/1e6:>9.1f} {memsave:>7.2f}x")


if __name__ == "__main__":
    main()
