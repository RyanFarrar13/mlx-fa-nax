"""prec_test.py (M5 GPU): does the fused backward lose small gradients? Real training cotangents are tiny (mean loss over
4,096 tokens: dO ~ 1e-7..1e-9). Gradients with cotangent c*s, scaled back by 1/s, must match the s=1 gradients: bf16 and
fp32/tf32 rounding are scale-free (fp32 exponent range); an fp16-range step inside the accelerator would flush them.
Run with MLX_ENABLE_TF32=0 so the fp32 reference is true fp32."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx
import fa_nax

print("MLX_ENABLE_TF32 =", os.environ.get("MLX_ENABLE_TF32", "(default 1)"), "| fa_nax", "v4 paired" if os.environ.get("FA_VER", "4") == "4" else "v3")
fa_nax.VER[0] = int(os.environ.get("FA_VER", "4")); fa_nax.PAIR[0] = True
B, H, HK, L, D = 2, 16, 8, 2048, 128; sc = D ** -0.5; G = H // HK
mx.random.seed(1)
q, k, v, c = (mx.random.normal((B, L, h, D)).astype(mx.bfloat16).transpose(0, 2, 1, 3) for h in (H, HK, HK, H))
f32 = [x.astype(mx.float32) for x in (q, k, v, c)]
def ref(q, k, v):
    kk, vv = mx.repeat(k, G, axis=1), mx.repeat(v, G, axis=1); s = (q @ kk.swapaxes(-1, -2)) * sc
    s = mx.where(mx.tril(mx.ones((L, L), dtype=mx.bool_)), s, -mx.inf); return mx.softmax(s, axis=-1) @ vv
rel = lambda a, b: float(mx.linalg.norm(a.astype(mx.float32) - b.astype(mx.float32)) / mx.linalg.norm(b.astype(mx.float32)))
ATT = {"ours": lambda q, k, v: fa_nax.attention(q, k, v, sc),
       "MLX": lambda q, k, v: mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask="causal")}
_, gr = mx.vjp(ref, f32[:3], [f32[3]]); mx.eval(gr)
ok = True
for name, att in ATT.items():
    _, g1 = mx.vjp(att, [q, k, v], [c]); mx.eval(g1)
    print(f"{name:4s} vs true fp32: dq {rel(g1[0], gr[0]):.4f} dk {rel(g1[1], gr[1]):.4f} dv {rel(g1[2], gr[2]):.4f}", flush=True)
    for s in (1e-6, 1e-9, 1e-12):
        cs = (c.astype(mx.float32) * s).astype(mx.bfloat16)
        _, gs = mx.vjp(att, [q, k, v], [cs]); mx.eval(gs)
        # reference for this exact (bf16-rounded) scaled cotangent, in fp32, scaled back
        _, gsr = mx.vjp(ref, f32[:3], [cs.astype(mx.float32)]); mx.eval(gsr)
        r = [rel(a.astype(mx.float32) / s, b / s) for a, b in zip(gs, gsr)]
        tiny = [float((a == 0).astype(mx.float32).mean()) for a in gs]
        print(f"     cotangent x{s:.0e}: rel err vs fp32 dq {r[0]:.4f} dk {r[1]:.4f} dv {r[2]:.4f} | exact zeros dq {tiny[0]:.4f} dk {tiny[1]:.4f} dv {tiny[2]:.4f}", flush=True)
        if name == "ours" and max(r) > 0.01: ok = False
print("PRECISION OK" if ok else "PRECISION PROBLEM", flush=True)
