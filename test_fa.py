"""test_fa.py - fa_nax against MLX's kernel and an fp32 reference (values + gradients), then speed. Run on the M5 (NAX)."""
import os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx
import fa_nax

def ref32(q, k, v, scale):   # plain fp32 causal attention with grouped heads
    G = q.shape[1] // k.shape[1]
    k, v = mx.repeat(k, G, axis=1), mx.repeat(v, G, axis=1)
    L = q.shape[2]
    s = (q @ k.swapaxes(-1, -2)) * scale
    s = mx.where(mx.tril(mx.ones((L, L), dtype=mx.bool_)), s, -mx.inf)
    return mx.softmax(s, axis=-1) @ v

def rel(a, b): a, b = a.astype(mx.float32), b.astype(mx.float32); return float(mx.linalg.norm(a - b) / mx.linalg.norm(b))
def cos(a, b): a, b = a.astype(mx.float32).flatten(), b.astype(mx.float32).flatten(); return float((a * b).sum() / mx.linalg.norm(a) / mx.linalg.norm(b))

def check(B, H, HK, L, D=128, seed=0, transposed=False):
    mx.random.seed(seed); sc = D ** -0.5
    if transposed:   # as in the model: [B, L, H, D] buffers seen as [B, H, L, D]
        q, k, v, c = (mx.random.normal((B, L, h, D)).astype(mx.bfloat16).transpose(0, 2, 1, 3) for h in (H, HK, HK, H))
    else:
        q, k, v, c = (mx.random.normal(s).astype(mx.bfloat16) for s in [(B, H, L, D), (B, HK, L, D), (B, HK, L, D), (B, H, L, D)])
    mlx_att = lambda q, k, v: mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask="causal")
    our_att = lambda q, k, v: fa_nax.attention(q, k, v, sc)
    o_m, g_m = mx.vjp(mlx_att, [q, k, v], [c]); o_o, g_o = mx.vjp(our_att, [q, k, v], [c])
    f32 = [x.astype(mx.float32) for x in (q, k, v, c)]
    o_r, g_r = mx.vjp(lambda q, k, v: ref32(q, k, v, sc), f32[:3], [f32[3]])
    _, lse = fa_nax.fwd(q, k, v, sc)
    G = H // HK; s = (f32[0] @ mx.repeat(f32[1], G, axis=1).swapaxes(-1, -2)) * sc
    s = mx.where(mx.tril(mx.ones((L, L), dtype=mx.bool_)), s, -mx.inf); lse_r = mx.logsumexp(s, axis=-1)
    o_m, o_o, o_r = o_m[0], o_o[0], o_r[0]; mx.eval(o_m, g_m, o_o, g_o, o_r, g_r, lse, lse_r)
    print(f"B{B} H{H}/{HK} L{L}{' transposed' if transposed else ''}: O vs MLX max|d| {float(mx.abs(o_o.astype(mx.float32) - o_m.astype(mx.float32)).max()):.2e} "
          f"| lse max|d| {float(mx.abs(lse - lse_r).max()):.2e}")
    for n, a, b, r in zip(("dq", "dk", "dv"), g_o, g_m, g_r[0:3] if isinstance(g_r, list) else g_r):
        print(f"   {n}: ours vs fp32 rel {rel(a, r):.4f} cos {cos(a, r):.6f} | MLX vs fp32 rel {rel(b, r):.4f} cos {cos(b, r):.6f}")
        assert rel(a, r) < 0.004 and cos(a, r) > 0.99999, (n, rel(a, r), cos(a, r))
    assert float(mx.abs(o_o.astype(mx.float32) - o_m.astype(mx.float32)).max()) < 1e-2 and float(mx.abs(lse - lse_r).max()) < 1e-4

VER = int(os.environ.get("FA_VER", "4")); fa_nax.VER[0] = VER; fa_nax.PAIR[0] = os.environ.get("FA_PAIR", "1") == "1"

print("version", VER, "pair", fa_nax.PAIR[0])
for args in [(1, 2, 1, 64), (1, 4, 2, 256), (2, 16, 8, 512), (2, 16, 8, 2048)] + ([(1, 2, 2, 128), (1, 6, 2, 384)] if VER == 4 else []):
    check(*args)
check(2, 16, 8, 2048, transposed=True)
# a last axis that is not contiguous must fail loudly (NaN), not silently
qq = mx.random.normal((1, 2, 256, 256)).astype(mx.bfloat16)[..., ::2]; kk = mx.random.normal((1, 1, 256, 128)).astype(mx.bfloat16)
oo = fa_nax.attention(qq, kk, kk, 0.1); mx.eval(oo); print("strided last axis -> NaN:", bool(mx.isnan(oo.astype(mx.float32)).all()))
allnan = lambda xs: all(bool(mx.isnan(x.astype(mx.float32)).all()) for x in xs)
finite = lambda xs: all(bool(mx.isfinite(x.astype(mx.float32)).all()) for x in xs)
assert allnan([oo]), "forward layout guard"
LG = 256   # long enough for the v4 kernels (L % 128), so their guards are tested too
q_, k_, v_, c_ = (mx.random.normal(s).astype(mx.bfloat16) for s in [(1, 2, LG, 128), (1, 1, LG, 128), (1, 1, LG, 128), (1, 2, LG, 128)])
o_, lse_ = fa_nax.fwd(q_, k_, v_, 0.1); wide = lambda h: mx.random.normal((1, h, LG, 256)).astype(mx.bfloat16)[..., ::2]
g_ok = fa_nax.bwd(q_, k_, v_, o_, lse_, c_, 0.1); g_c = fa_nax.bwd(q_, k_, v_, o_, lse_, wide(2), 0.1)
g_q = fa_nax.bwd(wide(2), k_, v_, o_, lse_, c_, 0.1); g_k = fa_nax.bwd(q_, wide(1), v_, o_, lse_, c_, 0.1); mx.eval(g_ok, g_c, g_q, g_k)
print("backward layout guards: normal finite", finite(g_ok), "| strided cotangent NaN", allnan(g_c), "| strided q NaN", allnan(g_q), "| strided k NaN", allnan(g_k))
assert finite(g_ok) and allnan(g_c) and allnan(g_q) and allnan(g_k), "backward layout guard"
# out of scope -> MLX's kernel (fp32, odd length, other head dim): same values as calling MLX directly
for shp, dt in (((1, 2, 64, 128), mx.float32), ((1, 2, 100, 128), mx.bfloat16), ((1, 2, 64, 64), mx.bfloat16)):
    x = mx.random.normal(shp).astype(dt); a1 = fa_nax.attention(x, x, x, 0.1); a2 = mx.fast.scaled_dot_product_attention(x, x, x, scale=0.1, mask="causal")
    assert not fa_nax.supported(x, x, x) and bool(mx.array_equal(a1, a2)), shp
print("out-of-scope shapes fall back to MLX's kernel: ok")

# speed at the model's shapes: one layer, one row = 2 windows of 2,048
B, H, HK, L, D = 2, 16, 8, 2048, 128; sc = D ** -0.5
q, k, v, c = (mx.random.normal(s).astype(mx.bfloat16) for s in [(B, H, L, D), (B, HK, L, D), (B, HK, L, D), (B, H, L, D)])
mlx_att = lambda q, k, v: mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask="causal")
our_att = lambda q, k, v: fa_nax.attention(q, k, v, sc)
fns = {"MLX fwd": mx.compile(mlx_att), "ours fwd": mx.compile(our_att),
       "MLX fwd+bwd": mx.compile(lambda q, k, v, c: mx.vjp(mlx_att, [q, k, v], [c])[1]),
       "ours fwd+bwd": mx.compile(lambda q, k, v, c: mx.vjp(our_att, [q, k, v], [c])[1])}
args = {n: ((q, k, v, c) if "bwd" in n else (q, k, v)) for n in fns}
for n, f in fns.items():
    for _ in range(3): mx.eval(f(*args[n]))
t = {n: [] for n in fns}
for _ in range(15):
    for n, f in fns.items():
        mx.synchronize(); s = time.perf_counter(); mx.eval(f(*args[n])); mx.synchronize(); t[n].append(time.perf_counter() - s)
ms = {n: 1e3 * statistics.median(x) for n, x in t.items()}
print(" | ".join(f"{n} {m:.2f} ms" for n, m in ms.items()))
print("ALL CHECKS PASSED")
print(f"backward alone: MLX {ms['MLX fwd+bwd'] - ms['MLX fwd']:.2f} ms, ours {ms['ours fwd+bwd'] - ms['ours fwd']:.2f} ms "
      f"(GPU shared with the live run: compare the two, not absolute)")
