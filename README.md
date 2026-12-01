# fa_nax: fused causal attention backward for MLX on M5 GPUs

A FlashAttention-2 style attention backward for [MLX](https://github.com/ml-explore/mlx), built on MLX's own NAX tiles (the
tensor ops of the M5 family's neural accelerators). Scores stay in fp32 registers and are recomputed on chip, never written
to memory. One file, `fa_nax.py`, using `mx.fast.metal_kernel`; no build step.

It was written to train Qwen3-0.6B on a Mac Studio (M5 Ultra), where MLX 0.32.5's own bf16 attention backward took about 29%
of each training step.

## Results (M5 Ultra, MLX 0.32.5)

One attention layer at Qwen3-0.6B training shapes: batch 2, 16 query heads, 8 KV heads, 2,048 tokens, head dim 128, bf16.

| | MLX `scaled_dot_product_attention` | fa_nax |
|---|---|---|
| forward + backward | 8.0 to 13.9 ms | 3.9 to 4.3 ms |
| gradient error vs fp32 (dq / dk / dv) | 0.0032 / 0.0035 / 0.0028 | 0.0018 / 0.0018 / 0.0017 |
| forward output | | bit-identical to MLX |

- Timings are medians over 15 calls from four runs (2026-11-30 and 2026-12-01) on a GPU shared with a training job, so the
  absolute numbers are noisy; the ratio held in every run. The forward takes the same time as MLX's.
- In the real training run, a training worker went from 0.46 to 0.33 s per 2 x 2,048-token row and the whole run from 19.1k to
  21.0k tokens/s.
- Gradient error is the relative L2 error against a true fp32 reference (`MLX_ENABLE_TF32=0`). It does not change when the
  incoming gradient is scaled down to 1e-12 (`prec_test.py`), so tiny training gradients are not flushed.

## Requirements and scope

- An M5-family GPU (`mx.metal.is_nax_available()` is True) and **MLX 0.32.5**. The kernels compile MLX's internal
  `steel/attn/nax.h` header at runtime, so another MLX version may change it: run `test_fa.py` before trusting a new version.
  `install()` refuses any other version.
- Causal self-attention only: bf16, head dim 128, query length equal to key length and a multiple of 64, last axis
  contiguous. Grouped-query attention (more query heads than KV heads) is supported.
- Anything out of scope goes to `mx.fast.scaled_dot_product_attention` unchanged. A layout the kernels cannot read
  returns NaN rather than wrong numbers, so it fails loudly.
- No KV cache, no custom masks, no dropout: this is for training, not generation.

## Use

```python
import mlx.core as mx
import fa_nax

# q: [B, H, L, 128], k and v: [B, HK, L, 128], bf16
o = fa_nax.attention(q, k, v, scale=128 ** -0.5)   # causal; differentiable with mx.grad / mx.vjp
```

With mlx-lm's Qwen3 model, `fa_nax.install()` routes its training attention (no cache, causal mask) through the kernels and
leaves everything else alone. `fa_nax.check(model, loss_fn, x)` compares one real batch three ways (fp32, MLX bf16, fa_nax
bf16) and switches the kernels off if they are not at least as close to fp32 as MLX; call it once before training.

## Tests

```bash
python test_fa.py                       # values, gradients, layout guards, fallbacks, then speed
MLX_ENABLE_TF32=0 python prec_test.py   # gradients with tiny incoming gradients
```

`test_fa.py` checks every shape against MLX and an fp32 reference and exits with an error if any check fails.

## License

MIT. The forward kernel is adapted from MLX's NAX attention kernel and the code compiles MLX's headers; MLX's MIT notice is
included in `LICENSE`.
