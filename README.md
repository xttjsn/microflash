# ⚡ MicroFlash

**Minimal FlashAttention in pure Triton — under 1000 lines of Python.**

MicroFlash implements the [FlashAttention](https://arxiv.org/abs/2205.14135) algorithm (Dao et al., 2022) from scratch using [Triton](https://github.com/openai/triton), with full forward + backward kernels and `torch.autograd` integration.

## How It Works

### The Problem with Standard Attention
Standard attention computes `softmax(QK^T / √d) @ V`, which materializes the full N×N attention matrix. This requires O(N²) memory and is bottlenecked by HBM (GPU main memory) bandwidth.

### FlashAttention's Solution: Tiling + Online Softmax

**Tiling:** Instead of computing the full attention matrix, we tile Q, K, V into blocks that fit in GPU SRAM (shared memory). Each block computes a partial attention result.

**Online Softmax:** The key insight is that softmax can be computed incrementally. As we iterate over K/V blocks:
1. Compute `QK^T` for the current block
2. Update running max `m` and sum `l` (the softmax denominator)
3. Rescale previous accumulator and add new contribution
4. After all blocks: divide by final `l`

This avoids ever materializing the N×N matrix, reducing memory from O(N²) to O(N).

**Backward Pass:** We recompute the attention weights from saved `m` and `l` (logsumexp components) rather than storing the full attention matrix. The backward kernel computes dQ, dK, dV in a single fused pass.

### Block Structure
```
Forward:  grid = (ceil(N/BLOCK_M), B*H)
          Each program handles BLOCK_M query rows, iterating over all K/V blocks

Backward: grid = (ceil(N/BLOCK_N), B*H)  
          Each program handles BLOCK_N key rows, iterating over all Q blocks
          dQ uses atomic adds (multiple K blocks contribute to same Q rows)
```

## Files

| File | Description |
|------|-------------|
| `microflash.py` | Core implementation: Triton kernels + autograd wrapper |
| `benchmark.py` | Speed and memory comparison vs naive attention |
| `demo_train.py` | Train a tiny transformer on a copy task |
| `tests/test_microflash.py` | Correctness tests (pytest) |

## Quick Start

```bash
# Install dependencies
pip install torch triton pytest

# Run tests
pytest tests/ -v

# Run benchmark
python benchmark.py

# Run training demo
python demo_train.py
```

## Usage

```python
from microflash import flash_attention

# q, k, v: [batch, heads, seq_len, head_dim] in float16 on CUDA
out = flash_attention(q, k, v, causal=True)

# Gradients flow through automatically (torch.autograd integration)
loss = out.sum()
loss.backward()
```

## Requirements

- Python 3.8+
- PyTorch 2.0+ with CUDA
- Triton 2.0+
- NVIDIA GPU (tested on RTX 3080 Ti)

## License

MIT
