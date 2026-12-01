"""fa_nax.py - fused causal attention backward (FlashAttention-2 style) on the M5's neural accelerators, for MLX.

MLX 0.32.5's own bf16 backward recomputes the scores in fp32 over 1,024-token blocks, writes scores/probabilities to memory
and runs ~10 GPU operations per block; on the M5 Ultra it is about 29% of a training row (the forward 2.6%).
Here four kernels on MLX's own NAX tiles (mlx/backend/metal/kernels/steel/attn/nax.h), scores kept in fp32 registers:
  fwd    O and the log-sum-exp per query row (MLX's attention_nax forward trimmed to this case, save_lse on)
  delta  rowsum(dO * O) per query row
  dq     dQ = scale * dS K,  dS = P * (dO V^T - delta),  P = exp(S - lse)          one threadgroup per 64 queries
  dkdv   dV = P^T dO, dK = scale * dS^T Q, built as K Q^T etc. (keys as rows)    one threadgroup per 64 keys, looping
         over the query heads that share the key head (GQA): no atomics, no reduction pass
Inputs are read through their strides (the model hands over transposed views), so nothing is copied first.
Scope: bf16, causal, head dim 128, query length == key length, a multiple of 64, last axis contiguous (the kernels
write NaN if a last axis is not, so a layout out of scope fails loudly at the loss check instead of training on garbage).
Anything else goes to MLX's kernel. Measured 2026-11-30 (M5 Ultra, Qwen3-0.6B shapes): values and gradients closer to
fp32 than MLX's own backward (rel. error 0.0018 vs 0.0032), forward output bit-identical to MLX's.
Tuning sweep (script not included): bf16 P/dS, K/V or Q/dO held in registers, 64-key steps, 2-simdgroup dK/dV threadgroups
were all slower; kept fp32 P, 32-wide steps, 4 simdgroups."""
import os, re
import mlx.core as mx

_INC = os.path.join(os.path.dirname(mx.__file__), "include")


def _inline(rel, seen):
    """the header and its mlx/... includes, flattened (the runtime compiler cannot read files)"""
    if rel in seen: return ""
    seen.add(rel)
    out = []
    for line in open(os.path.join(_INC, rel)):
        m = re.match(r'\s*#include\s+"(mlx/[^"]+)"', line)
        if m: out.append(_inline(m.group(1), seen))
        elif not line.strip().startswith("#pragma once"): out.append(line)
    return "".join(out)


HEADER = _inline("mlx/backend/metal/kernels/steel/attn/nax.h", set()) + r"""
using namespace mlx::steel;
constant constexpr float kLog2e = 1.44269504089f;
constant constexpr float kNegBig = -3.4028234663852886e38f;

struct FaMaxOp { template <typename X> METAL_FUNC static constexpr X apply(X x, X y) { return metal::max(x, y); } };
struct FaSumOp { template <typename X> METAL_FUNC static constexpr X apply(X x, X y) { return x + y; } };
struct FaMulOp { template <typename X> METAL_FUNC static constexpr X apply(X x, X y) { return x * y; } };
struct FaSubOp { template <typename X> METAL_FUNC static constexpr X apply(X x, X y) { return x - y; } };
struct FaExpSubOp { template <typename X> METAL_FUNC static constexpr X apply(X x, X y) { return fast::exp2(x - y); } };

// Whole-tile element ops through the typed fragments. NOT through NAXTile::elems(): that is a pointer cast over an array
// of vectors, and with two tiles updated in one loop the compiler wrote only the first fragment (1/8 of dK scaled, 11-30).
template <typename Tile>
METAL_FUNC void fa_scale(thread Tile& t, float s) {
  STEEL_PRAGMA_UNROLL
  for (short n = 0; n < Tile::kNumFrags; n++) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < Tile::kElemsPerFrag; j++) t.val_frags[n][j] *= s;
  }
}
template <typename Tile>
METAL_FUNC void fa_mul(thread Tile& t, const thread Tile& u) {
  STEEL_PRAGMA_UNROLL
  for (short n = 0; n < Tile::kNumFrags; n++) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < Tile::kElemsPerFrag; j++) t.val_frags[n][j] *= u.val_frags[n][j];
  }
}
template <typename Tile>
METAL_FUNC void fa_fill(thread Tile& t, float s) {
  STEEL_PRAGMA_UNROLL
  for (short n = 0; n < Tile::kNumFrags; n++) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < Tile::kElemsPerFrag; j++) t.val_frags[n][j] = s;
  }
}

// S[16 x BK] += A[16 rows, D] . B[BK rows, D]^T   (row pointers at the tile's first row; lda/ldb = row strides)
template <typename T, int D, int BK>
METAL_FUNC void fa_abT(thread NAXTile<float, 1, BK / 16>& S, const device T* a, int lda, const device T* b, int ldb) {
  STEEL_PRAGMA_UNROLL
  for (short ik = 0; ik < BK / 16; ik += 2) {
#pragma clang loop unroll_count(4)
    for (short id = 0; id < D / 16; id++) {
      NAXTile<T, 1, 1> At; NAXTile<T, 2, 1> Bt;
      At.load(a + id * 16, lda);
      Bt.load(b + ik * 16 * ldb + id * 16, ldb);
      NAXTile<float, 1, BK / 16>::NAXFrag_t::mma(S.frag_at(0, ik), S.frag_at(0, ik + 1), At.frag_at(0, 0),
          metal::false_type{}, Bt.frag_at(0, 0), Bt.frag_at(1, 0), metal::true_type{});
    }
  }
}

// Acc[16 x D] += P[16 x BK] . B[BK rows, D]
template <typename T, int D, int BK>
METAL_FUNC void fa_pB(thread NAXTile<float, 1, D / 16>& Acc, thread NAXTile<float, 1, BK / 16>& P, const device T* b, int ldb) {
  STEEL_PRAGMA_UNROLL
  for (short id = 0; id < D / 16; id += 2) {
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < BK / 16; ik++) {
      NAXTile<T, 1, 2> Bt;
      Bt.load(b + ik * 16 * ldb + id * 16, ldb);
      NAXTile<float, 1, D / 16>::NAXFrag_t::mma(Acc.frag_at(0, id), Acc.frag_at(0, id + 1), P.frag_at(0, ik),
          metal::false_type{}, Bt.frag_at(0, 0), Bt.frag_at(0, 1), metal::false_type{});
    }
  }
}

template <int BK>
METAL_FUNC void fa_causal(thread NAXTile<float, 1, BK / 16>& S, int row0, int col0, short sm, short sn) {
  using tile_t = NAXTile<float, 1, BK / 16>;
  STEEL_PRAGMA_UNROLL
  for (short ik = 0; ik < BK / 16; ik++) {
    thread auto& fg = S.frag_at(0, ik);
    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < tile_t::kFragThrRows; ii++) {
      STEEL_PRAGMA_UNROLL
      for (short jj = 0; jj < tile_t::kFragThrCols; jj++) {
        const int r = row0 + ii * tile_t::kFragRowsJump + sm, c = col0 + ik * 16 + jj + sn;
        const short loc = ii * tile_t::kFragThrCols + jj;
        fg[loc] = (r < c) ? kNegBig : fg[loc];
      }
    }
  }
}

// element (b, h, l, 0) of a [B, H, L, D] view with strides st
#define FA_AT(p, st, b, h, l) ((p) + (long(b) * (st)[0] + long(h) * (st)[1] + long(l) * (st)[2]))

// ---- forward with log-sum-exp: threadgroup = 64 queries (4 simdgroups x 16 rows) of one (batch, head); O contiguous
template <typename T, int H, int HK, int L, int D, bool OUTL = false>
METAL_FUNC void fa_fwd(const device T* Q, const constant int64_t* qs, const device T* K, const constant int64_t* ks,
                       const device T* V, const constant int64_t* vs, device T* O, device float* lse,
                       float scale, uint sg, uint3 tid, int blk) {
  constexpr int BQ = 64, BK = 32;
  using stile_t = NAXTile<float, 1, BK / 16>; using otile_t = NAXTile<float, 1, D / 16>;
  const int b = tid.z, h = tid.y, q0 = blk * BQ + 16 * sg, hk = h / (H / HK);
  Q = FA_AT(Q, qs, b, h, q0); K = FA_AT(K, ks, b, hk, 0); V = FA_AT(V, vs, b, hk, 0);
  O += OUTL ? (long(b) * L * H + long(q0) * H + h) * D : (long(b * H + h) * L + q0) * D;
  const int lq = qs[2], lk = ks[2], lv = vs[2];
  const bool ok = qs[3] == 1 && ks[3] == 1 && vs[3] == 1;
  const float scale2 = scale * kLog2e;
  const short2 sc = otile_t::NAXFrag_t::get_coord(); const short sm = sc.y, sn = sc.x;
  constexpr short kR = otile_t::kRowsPerThread;
  metal::vec<float, kR> mx_, sum_{0};
  for (short i = 0; i < kR; ++i) mx_[i] = kNegBig;
  otile_t Ot; Ot.clear();
  const int kb_lim = ((blk + 1) * BQ) / BK, kb_diag = (blk * BQ) / BK;
  for (int kb = 0; kb < kb_lim; kb++) {
    stile_t S; S.clear();
    fa_abT<T, D, BK>(S, Q, lq, K + kb * BK * lk, lk);
    fa_scale(S, scale2);
    if (kb >= kb_diag) fa_causal<BK>(S, q0, kb * BK, sm, sn);
    metal::vec<float, kR> nm, f;
    for (short i = 0; i < kR; ++i) nm[i] = mx_[i];
    S.template row_reduce<FaMaxOp>(nm);
    S.template row_bin_op<FaExpSubOp>(nm);
    for (short i = 0; i < kR; ++i) { f[i] = fast::exp2(mx_[i] - nm[i]); mx_[i] = nm[i]; sum_[i] *= f[i]; }
    S.template row_reduce<FaSumOp>(sum_);
    Ot.template row_bin_op<FaMulOp>(f);
    simdgroup_barrier(mem_flags::mem_none);
    fa_pB<T, D, BK>(Ot, S, V + kb * BK * lv, lv);
  }
  metal::vec<float, kR> rcp;
  for (short i = 0; i < kR; ++i) rcp[i] = 1.f / sum_[i];
  Ot.template row_bin_op<FaMulOp>(rcp);
  if (sn == 0) {
    for (short i = 0; i < kR; ++i) {
      const int r = q0 + i * otile_t::kFragRowsJump + sm;
      lse[long(b * H + h) * L + r] = ok ? (mx_[i] * M_LN2_F + metal::log(sum_[i])) : NAN;
    }
  }
  if (!ok) fa_fill(Ot, NAN);   // layout out of scope: fail loudly
  Ot.store(O, OUTL ? H * D : D);
}

// ---- delta = rowsum(dO * O): 8 threads per row, 16 elements each
template <typename T, int H, int L, int D>
METAL_FUNC void fa_delta(const device T* dO, const constant int64_t* ds, const device T* O, device float* delta, uint gid) {
  const uint row = gid / 8, part = gid % 8;
  const int b = row / (H * L), h = (row / L) % H, l = row % L;
  const device T* a = FA_AT(dO, ds, b, h, l) + part * (D / 8);
  const device T* o = O + long(row) * D + part * (D / 8);
  float s = 0.f;
  for (short i = 0; i < D / 8; i++) s += float(a[i]) * float(o[i]);
  s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2); s += simd_shuffle_xor(s, 4);
  if (part == 0) delta[row] = (ds[3] == 1) ? s : NAN;
}

// ---- dQ: threadgroup = 64 queries of one (batch, head); dQ contiguous [B, H, L, D]
template <typename T, int H, int HK, int L, int D>
METAL_FUNC void fa_dq(const device T* Q, const constant int64_t* qs, const device T* K, const constant int64_t* ks,
                      const device T* V, const constant int64_t* vs, const device T* dO, const constant int64_t* ds,
                      const device float* lse, const device float* delta, device T* dQ, float scale, uint sg, uint3 tid,
                      int blk) {
  constexpr int BQ = 64, BK = 32;
  using stile_t = NAXTile<float, 1, BK / 16>; using otile_t = NAXTile<float, 1, D / 16>;
  const int b = tid.z, h = tid.y, q0 = blk * BQ + 16 * sg, hk = h / (H / HK);
  Q = FA_AT(Q, qs, b, h, q0); dO = FA_AT(dO, ds, b, h, q0); K = FA_AT(K, ks, b, hk, 0); V = FA_AT(V, vs, b, hk, 0);
  dQ += (long(b * H + h) * L + q0) * D;
  const int lq = qs[2], ld = ds[2], lk = ks[2], lv = vs[2];
  const float scale2 = scale * kLog2e;
  const short2 sc = otile_t::NAXFrag_t::get_coord(); const short sm = sc.y, sn = sc.x;
  constexpr short kR = otile_t::kRowsPerThread;
  metal::vec<float, kR> l2, dl;
  for (short i = 0; i < kR; ++i) {
    const long r = long(b * H + h) * L + q0 + i * otile_t::kFragRowsJump + sm;
    l2[i] = lse[r] * kLog2e; dl[i] = delta[r];
  }
  otile_t dQt; dQt.clear();
  const int kb_lim = ((blk + 1) * BQ) / BK, kb_diag = (blk * BQ) / BK;
  for (int kb = 0; kb < kb_lim; kb++) {
    stile_t S, dP; S.clear(); dP.clear();
    fa_abT<T, D, BK>(S, Q, lq, K + kb * BK * lk, lk);
    fa_abT<T, D, BK>(dP, dO, ld, V + kb * BK * lv, lv);
    fa_scale(S, scale2);
    if (kb >= kb_diag) fa_causal<BK>(S, q0, kb * BK, sm, sn);
    S.template row_bin_op<FaExpSubOp>(l2);          // P
    dP.template row_bin_op<FaSubOp>(dl);            // dP - delta
    fa_mul(S, dP);                                  // dS
    fa_pB<T, D, BK>(dQt, S, K + kb * BK * lk, lk);
  }
  fa_scale(dQt, scale);
  if (!(qs[3] == 1 && ks[3] == 1 && vs[3] == 1 && ds[3] == 1)) fa_fill(dQt, NAN);
  dQt.store(dQ, D);
}

// ---- dK, dV: threadgroup = 64 keys of one (batch, kv head); loops over its query heads and the query blocks that see them
template <typename T, int H, int HK, int L, int D>
METAL_FUNC void fa_dkdv(const device T* Q, const constant int64_t* qs, const device T* K, const constant int64_t* ks,
                        const device T* V, const constant int64_t* vs, const device T* dO, const constant int64_t* ds,
                        const device float* lse, const device float* delta, device T* dK, device T* dV,
                        float scale, uint sg, uint3 tid, int blk) {
  constexpr int BKV = 64, BQI = 32, G = H / HK;
  using stile_t = NAXTile<float, 1, BQI / 16>; using otile_t = NAXTile<float, 1, D / 16>;
  const int b = tid.z, hk = tid.y, k0 = blk * BKV + 16 * sg;
  K = FA_AT(K, ks, b, hk, k0); V = FA_AT(V, vs, b, hk, k0);
  const long oo = (long(b * HK + hk) * L + k0) * D; dK += oo; dV += oo;
  const int lq = qs[2], ld = ds[2], lk = ks[2], lv = vs[2];
  const float scale2 = scale * kLog2e;
  const short2 sc = otile_t::NAXFrag_t::get_coord(); const short sm = sc.y, sn = sc.x;
  otile_t dKt, dVt; dKt.clear(); dVt.clear();
  const int qb_start = (blk * BKV) / BQI, qb_diag_end = ((blk + 1) * BKV) / BQI;
  for (int g = 0; g < G; g++) {
    const int h = hk * G + g;
    const device T* Qh = FA_AT(Q, qs, b, h, 0); const device T* dOh = FA_AT(dO, ds, b, h, 0);
    const device float* lh = lse + long(b * H + h) * L; const device float* dh = delta + long(b * H + h) * L;
    for (int qb = qb_start; qb < L / BQI; qb++) {
      stile_t St, dPt; St.clear(); dPt.clear();
      fa_abT<T, D, BQI>(St, K, lk, Qh + qb * BQI * lq, lq);     // S^T: keys x queries
      fa_abT<T, D, BQI>(dPt, V, lv, dOh + qb * BQI * ld, ld);   // dP^T
      fa_scale(St, scale2);
      const bool diag = qb < qb_diag_end;
      STEEL_PRAGMA_UNROLL
      for (short iq = 0; iq < BQI / 16; iq++) {
        thread auto& fs = St.frag_at(0, iq); thread auto& fp = dPt.frag_at(0, iq);
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
          const int c = qb * BQI + iq * 16 + jj + sn;                 // query index of this column
          const float l2 = lh[c] * kLog2e, dl = dh[c];
          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            const int r = k0 + ii * stile_t::kFragRowsJump + sm;       // key index of this row
            const short loc = ii * stile_t::kFragThrCols + jj;
            const float p = (diag && c < r) ? 0.f : fast::exp2(fs[loc] - l2);
            fs[loc] = p;                         // P^T
            fp[loc] = p * (fp[loc] - dl);        // dS^T
          }
        }
      }
      fa_pB<T, D, BQI>(dVt, St, dOh + qb * BQI * ld, ld);
      fa_pB<T, D, BQI>(dKt, dPt, Qh + qb * BQI * lq, lq);
    }
  }
  fa_scale(dKt, scale);
  if (!(qs[3] == 1 && ks[3] == 1 && vs[3] == 1 && ds[3] == 1)) { fa_fill(dKt, NAN); fa_fill(dVt, NAN); }
  dKt.store(dK, D); dVt.store(dV, D);
}

// ============================================================================================================================
// v4: written for a GPU with far more compute than memory bandwidth (M5 Ultra: ~60 TFLOP/s bf16 vs 1.2 TB/s, ~50 FLOP/byte).
//  - 16*NSG rows per threadgroup (NSG = 8 -> 128): every K/V (or Q/dO) tile fetched from memory serves twice the rows of v3
//  - that tile is fetched ONCE per threadgroup into padded threadgroup memory and shared by all simdgroups (v3: each of the
//    4 simdgroups fetched its own copy); lse/delta of the dK/dV kernel's query block staged the same way
//  - a simdgroup skips the matmuls of a block that is fully masked for its own rows (it still joins the barriers)
//  - P and dS are recomputed on-chip, never written to memory (recompute is cheap here, bandwidth is not)
//  - outputs written straight into the [B, L, H, D] memory order the model needs after its transpose (no copy)
// ============================================================================================================================
constant constexpr int kPad = 8;   // threadgroup row padding (elements): rows 272 B apart instead of 256 B, no bank conflicts

// rows x D tile of a [., L, D]-strided tensor -> threadgroup memory (row stride D + kPad), all NT threads, 8-byte vectors
template <typename T, int D, int ROWS, int NT>
METAL_FUNC void fa_stage(threadgroup T* dst, const device T* src, int ld, uint lid) {
  constexpr int CH = D / 4;
  STEEL_PRAGMA_UNROLL
  for (int i = lid; i < ROWS * CH; i += NT) {
    const int r = i / CH, c = (i % CH) * 4;
    *(threadgroup vec<T, 4>*)(dst + r * (D + kPad) + c) = *(const device vec<T, 4>*)(src + long(r) * ld + c);
  }
}

// S[16 x BK] += A[16 rows (device), D] . Bs[BK rows (threadgroup), D]^T
template <typename T, int D, int BK>
METAL_FUNC void fa_abT_s(thread NAXTile<float, 1, BK / 16>& S, const device T* a, int lda, const threadgroup T* bs) {
  STEEL_PRAGMA_UNROLL
  for (short ik = 0; ik < BK / 16; ik += 2) {
#pragma clang loop unroll_count(4)
    for (short id = 0; id < D / 16; id++) {
      NAXTile<T, 1, 1> At; NAXTile<T, 2, 1> Bt;
      At.load(a + id * 16, lda);
      Bt.template load<T, D + kPad, 1>(bs + ik * 16 * (D + kPad) + id * 16);
      NAXTile<float, 1, BK / 16>::NAXFrag_t::mma(S.frag_at(0, ik), S.frag_at(0, ik + 1), At.frag_at(0, 0),
          metal::false_type{}, Bt.frag_at(0, 0), Bt.frag_at(1, 0), metal::true_type{});
    }
  }
}

// Acc[16 x D] += P[16 x BK] . Bs[BK rows (threadgroup), D]
template <typename T, int D, int BK>
METAL_FUNC void fa_pB_s(thread NAXTile<float, 1, D / 16>& Acc, thread NAXTile<float, 1, BK / 16>& P, const threadgroup T* bs) {
  STEEL_PRAGMA_UNROLL
  for (short id = 0; id < D / 16; id += 2) {
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < BK / 16; ik++) {
      NAXTile<T, 1, 2> Bt;
      Bt.template load<T, D + kPad, 1>(bs + ik * 16 * (D + kPad) + id * 16);
      NAXTile<float, 1, D / 16>::NAXFrag_t::mma(Acc.frag_at(0, id), Acc.frag_at(0, id + 1), P.frag_at(0, ik),
          metal::false_type{}, Bt.frag_at(0, 0), Bt.frag_at(0, 1), metal::false_type{});
    }
  }
}

// ---- delta = rowsum(dO * O), O read through its strides (v4 O is a transposed view)
template <typename T, int H, int L, int D>
METAL_FUNC void fa_delta4(const device T* dO, const constant int64_t* ds, const device T* O, const constant int64_t* os,
                          device float* delta, uint gid) {
  const uint row = gid / 8, part = gid % 8;
  const int b = row / (H * L), h = (row / L) % H, l = row % L;
  const device T* a = FA_AT(dO, ds, b, h, l) + part * (D / 8);
  const device T* o = FA_AT(O, os, b, h, l) + part * (D / 8);
  float s = 0.f;
  for (short i = 0; i < D / 8; i++) s += float(a[i]) * float(o[i]);
  s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2); s += simd_shuffle_xor(s, 4);
  if (part == 0) delta[row] = (ds[3] == 1 && os[3] == 1) ? s : NAN;
}

// ---- dQ: threadgroup = 16*NSG queries of one (batch, head); K, V blocks staged; dQ -> [B, L, H, D]
template <typename T, int H, int HK, int L, int D, int NSG>
METAL_FUNC void fa_dq4(const device T* Q, const constant int64_t* qs, const device T* K, const constant int64_t* ks,
                       const device T* V, const constant int64_t* vs, const device T* dO, const constant int64_t* ds,
                       const device float* lse, const device float* delta, device T* dQ, float scale,
                       uint sg, uint3 tid, uint lid, int blk, threadgroup T* Ks, threadgroup T* Vs) {
  constexpr int BQ = 16 * NSG, BK = 32;
  using stile_t = NAXTile<float, 1, BK / 16>; using otile_t = NAXTile<float, 1, D / 16>;
  const int b = tid.z, h = tid.y, q0 = blk * BQ + 16 * sg, hk = h / (H / HK);
  Q = FA_AT(Q, qs, b, h, q0); dO = FA_AT(dO, ds, b, h, q0); K = FA_AT(K, ks, b, hk, 0); V = FA_AT(V, vs, b, hk, 0);
  dQ += (long(b) * L * H + long(q0) * H + h) * D;
  const int lq = qs[2], ld = ds[2], lk = ks[2], lv = vs[2];
  const float scale2 = scale * kLog2e;
  const short2 sc = otile_t::NAXFrag_t::get_coord(); const short sm = sc.y, sn = sc.x;
  constexpr short kR = otile_t::kRowsPerThread;
  metal::vec<float, kR> l2, dl;
  for (short i = 0; i < kR; ++i) {
    const long r = long(b * H + h) * L + q0 + i * otile_t::kFragRowsJump + sm;
    l2[i] = lse[r] * kLog2e; dl[i] = delta[r];
  }
  otile_t dQt; dQt.clear();
  const int kb_lim = ((blk + 1) * BQ) / BK;
  for (int kb = 0; kb < kb_lim; kb++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fa_stage<T, D, BK, 32 * NSG>(Ks, K + long(kb) * BK * lk, lk, lid);
    fa_stage<T, D, BK, 32 * NSG>(Vs, V + long(kb) * BK * lv, lv, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kb * BK > q0 + 15) continue;                 // fully masked for this simdgroup's rows
    stile_t S, dP; S.clear(); dP.clear();
    fa_abT_s<T, D, BK>(S, Q, lq, Ks);
    fa_abT_s<T, D, BK>(dP, dO, ld, Vs);
    fa_scale(S, scale2);
    if (kb * BK + BK - 1 > q0) fa_causal<BK>(S, q0, kb * BK, sm, sn);
    S.template row_bin_op<FaExpSubOp>(l2);
    dP.template row_bin_op<FaSubOp>(dl);
    fa_mul(S, dP);
    fa_pB_s<T, D, BK>(dQt, S, Ks);
  }
  fa_scale(dQt, scale);
  if (!(qs[3] == 1 && ks[3] == 1 && vs[3] == 1 && ds[3] == 1)) fa_fill(dQt, NAN);
  dQt.store(dQ, H * D);
}

// ---- dK, dV: threadgroup = 16*NSG keys of one (batch, kv head); per query block, Q / dO / lse / delta staged once and
//      shared; loops over the G query heads of this kv head; dK, dV -> [B, L, HK, D]
template <typename T, int H, int HK, int L, int D, int NSG>
METAL_FUNC void fa_dkdv4(const device T* Q, const constant int64_t* qs, const device T* K, const constant int64_t* ks,
                         const device T* V, const constant int64_t* vs, const device T* dO, const constant int64_t* ds,
                         const device float* lse, const device float* delta, device T* dK, device T* dV, float scale,
                         uint sg, uint3 tid, uint lid, int blk, threadgroup T* Qs, threadgroup T* dOs,
                         threadgroup float* ls, threadgroup float* dls) {
  constexpr int BKV = 16 * NSG, BQI = 32, G = H / HK;
  using stile_t = NAXTile<float, 1, BQI / 16>; using otile_t = NAXTile<float, 1, D / 16>;
  const int b = tid.z, hk = tid.y, k0 = blk * BKV + 16 * sg;
  K = FA_AT(K, ks, b, hk, k0); V = FA_AT(V, vs, b, hk, k0);
  const long oo = (long(b) * L * HK + long(k0) * HK + hk) * D; dK += oo; dV += oo;
  const int lq = qs[2], ld = ds[2], lk = ks[2], lv = vs[2];
  const float scale2 = scale * kLog2e;
  const short2 sc = otile_t::NAXFrag_t::get_coord(); const short sm = sc.y, sn = sc.x;
  otile_t dKt, dVt; dKt.clear(); dVt.clear();
  const int qb_start = (blk * BKV) / BQI;
  for (int g = 0; g < G; g++) {
    const int h = hk * G + g;
    const device T* Qh = FA_AT(Q, qs, b, h, 0); const device T* dOh = FA_AT(dO, ds, b, h, 0);
    const device float* lh = lse + long(b * H + h) * L; const device float* dh = delta + long(b * H + h) * L;
    for (int qb = qb_start; qb < L / BQI; qb++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      fa_stage<T, D, BQI, 32 * NSG>(Qs, Qh + long(qb) * BQI * lq, lq, lid);
      fa_stage<T, D, BQI, 32 * NSG>(dOs, dOh + long(qb) * BQI * ld, ld, lid);
      if (lid < BQI) { ls[lid] = lh[qb * BQI + lid] * kLog2e; dls[lid] = dh[qb * BQI + lid]; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (qb * BQI + BQI - 1 < k0) continue;         // every query of this block is before this simdgroup's keys
      stile_t St, dPt; St.clear(); dPt.clear();
      fa_abT_s<T, D, BQI>(St, K, lk, Qs);            // S^T: keys x queries
      fa_abT_s<T, D, BQI>(dPt, V, lv, dOs);          // dP^T
      fa_scale(St, scale2);
      const bool diag = qb * BQI < k0 + 16;
      STEEL_PRAGMA_UNROLL
      for (short iq = 0; iq < BQI / 16; iq++) {
        thread auto& fs = St.frag_at(0, iq); thread auto& fp = dPt.frag_at(0, iq);
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
          const int cl = iq * 16 + jj + sn, c = qb * BQI + cl;
          const float l2 = ls[cl], dl = dls[cl];
          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            const int r = k0 + ii * stile_t::kFragRowsJump + sm;
            const short loc = ii * stile_t::kFragThrCols + jj;
            const float p = (diag && c < r) ? 0.f : fast::exp2(fs[loc] - l2);
            fs[loc] = p; fp[loc] = p * (fp[loc] - dl);
          }
        }
      }
      fa_pB_s<T, D, BQI>(dVt, St, dOs);
      fa_pB_s<T, D, BQI>(dKt, dPt, Qs);
    }
  }
  fa_scale(dKt, scale);
  if (!(qs[3] == 1 && ks[3] == 1 && vs[3] == 1 && ds[3] == 1)) { fa_fill(dKt, NAN); fa_fill(dVt, NAN); }
  dKt.store(dK, HK * D); dVt.store(dV, HK * D);
}
"""

_SG = "simdgroup_index_in_threadgroup, threadgroup_position_in_grid"
# PAIR: one threadgroup runs blocks i and N-1-i (equal causal work per threadgroup, half the threadgroups)
_BLK = "for (int p_ = 0; p_ < (PAIR ? 2 : 1); p_++) {{ const int blk_ = p_ == 0 ? int(threadgroup_position_in_grid.x) : int(L / 64 - 1 - threadgroup_position_in_grid.x); {call} }}"
_kw = dict(header=HEADER, ensure_row_contiguous=False)
_fwd = mx.fast.metal_kernel(name="fa_nax_fwd", input_names=["q", "k", "v", "scale"], output_names=["o", "lse"], **_kw,
    source=_BLK.format(call=f"fa_fwd<bfloat16_t, H, HK, L, D>(q, q_strides, k, k_strides, v, v_strides, o, lse, scale, {_SG}, blk_);"))
_delta = mx.fast.metal_kernel(name="fa_nax_delta", input_names=["do_", "o"], output_names=["delta"], **_kw,
    source="fa_delta<bfloat16_t, H, L, D>(do_, do__strides, o, delta, thread_position_in_grid.x);")
_dq = mx.fast.metal_kernel(name="fa_nax_dq", input_names=["q", "k", "v", "do_", "lse", "delta", "scale"], output_names=["dq"], **_kw,
    source=_BLK.format(call=f"fa_dq<bfloat16_t, H, HK, L, D>(q, q_strides, k, k_strides, v, v_strides, do_, do__strides, lse, delta, dq, scale, {_SG}, blk_);"))
_TG4 = "simdgroup_index_in_threadgroup, threadgroup_position_in_grid, thread_position_in_threadgroup.x"
_BLK4 = "for (int p_ = 0; p_ < (PAIR ? 2 : 1); p_++) {{ const int blk_ = p_ == 0 ? int(threadgroup_position_in_grid.x) : int(L / (16 * NSG) - 1 - threadgroup_position_in_grid.x); {call} }}"
_KV4 = "threadgroup bfloat16_t Ks_[32 * (D + 8)]; threadgroup bfloat16_t Vs_[32 * (D + 8)]; "
_delta4 = mx.fast.metal_kernel(name="fa_nax_delta4", input_names=["do_", "o"], output_names=["delta"], **_kw,
    source="fa_delta4<bfloat16_t, H, L, D>(do_, do__strides, o, o_strides, delta, thread_position_in_grid.x);")
_dq4 = mx.fast.metal_kernel(name="fa_nax_dq4", input_names=["q", "k", "v", "do_", "lse", "delta", "scale"], output_names=["dq"], **_kw,
    source=_KV4 + _BLK4.format(call=f"fa_dq4<bfloat16_t, H, HK, L, D, NSG>(q, q_strides, k, k_strides, v, v_strides, do_, do__strides, lse, delta, dq, scale, {_TG4}, blk_, Ks_, Vs_);"))
_DKDV4_SRC = ("threadgroup bfloat16_t Qs_[32 * (D + 8)]; threadgroup bfloat16_t dOs_[32 * (D + 8)]; threadgroup float ls_[32]; threadgroup float dls_[32]; "
              + _BLK4.format(call=f"fa_dkdv4<bfloat16_t, H, HK, L, D, NSG>(q, q_strides, k, k_strides, v, v_strides, do_, do__strides, lse, delta, dk, dv, scale, {_TG4}, blk_, Qs_, dOs_, ls_, dls_);"))
_dkdv4 = mx.fast.metal_kernel(name="fa_nax_dkdv4", input_names=["q", "k", "v", "do_", "lse", "delta", "scale"], output_names=["dk", "dv"], **_kw,
    source=_DKDV4_SRC)
_fwd3o = mx.fast.metal_kernel(name="fa_nax_fwd3o", input_names=["q", "k", "v", "scale"], output_names=["o", "lse"], **_kw,
    source=_BLK.format(call=f"fa_fwd<bfloat16_t, H, HK, L, D, true>(q, q_strides, k, k_strides, v, v_strides, o, lse, scale, {_SG}, blk_);"))
_dkdv = mx.fast.metal_kernel(name="fa_nax_dkdv", input_names=["q", "k", "v", "do_", "lse", "delta", "scale"], output_names=["dk", "dv"], **_kw,
    source=_BLK.format(call=f"fa_dkdv<bfloat16_t, H, HK, L, D>(q, q_strides, k, k_strides, v, v_strides, do_, do__strides, lse, delta, dk, dv, scale, {_SG}, blk_);"))


# M5-class GPUs only: the kernels are built on the neural-accelerator tensor ops (MLX's own test; False on the M4 etc.,
# where every call goes to MLX's kernel)
NAX = bool(mx.metal.is_available() and getattr(mx.metal, "is_nax_available", lambda: False)())   # absent before MLX 0.32.5


PAIR = [True]    # causal load balancing (blocks i and N-1-i per threadgroup); needs L % 128 == 0 (v4: L % (32 * NSG))
VER = [4]        # 4 (default, fastest): bandwidth-lean, see the v4 header comment; 3: 64-row threadgroups, per-simdgroup loads
NSG = [8]        # v4: simdgroups (16 rows each) per threadgroup of the dQ and dK/dV kernels


def _tmpl(q, k):
    B, H, L, D = q.shape
    pair = PAIR[0] and L % 128 == 0
    return B, H, L, D, k.shape[1], [("H", H), ("HK", k.shape[1]), ("L", L), ("D", D), ("PAIR", pair)], (2 if pair else 1)


def supported(q, k, v):
    return (q.dtype == k.dtype == v.dtype == mx.bfloat16 and q.ndim == k.ndim == v.ndim == 4 and q.shape[-1] == 128 == v.shape[-1]
            and k.shape == v.shape and q.shape[0] == k.shape[0] and q.shape[2] == k.shape[2] and q.shape[2] % 64 == 0
            and q.shape[1] % k.shape[1] == 0 and NAX)


def _t4(q, k):
    B, H, L, D = q.shape; n = NSG[0]; rows = 16 * n
    pair = PAIR[0] and L % (2 * rows) == 0
    return [("H", H), ("HK", k.shape[1]), ("L", L), ("D", D), ("NSG", n), ("PAIR", pair)], L // rows // (2 if pair else 1), 32 * n


def fwd(q, k, v, scale):
    if VER[0] == 4 and q.shape[2] % (16 * NSG[0]) == 0:   # 64-row forward (MLX's design, paired), O in [B, L, H, D]
        B, H, L, D, HK, t, pf = _tmpl(q, k)
        o, lse = _fwd3o(inputs=[q, k, v, mx.array(scale, mx.float32)], output_shapes=[(B, L, H, D), (B, H, L)],
                        output_dtypes=[q.dtype, mx.float32], grid=(L // 64 // pf * 128, H, B), threadgroup=(128, 1, 1), template=t)
        return o.transpose(0, 2, 1, 3), lse
    B, H, L, D, HK, t, pf = _tmpl(q, k)
    return _fwd(inputs=[q, k, v, mx.array(scale, mx.float32)], output_shapes=[q.shape, (B, H, L)],
                output_dtypes=[q.dtype, mx.float32], grid=(L // 64 // pf * 128, H, B), threadgroup=(128, 1, 1), template=t)


def bwd(q, k, v, o, lse, do, scale):
    if VER[0] == 4 and q.shape[2] % (16 * NSG[0]) == 0:
        B, H, L, D = q.shape; HK = k.shape[1]; t, nb, nt = _t4(q, k); s = mx.array(scale, mx.float32)
        delta = _delta4(inputs=[do, o], output_shapes=[(B, H, L)], output_dtypes=[mx.float32], grid=(B * H * L * 8, 1, 1),
                        threadgroup=(256, 1, 1), template=[("H", H), ("L", L), ("D", D)])[0]
        dq = _dq4(inputs=[q, k, v, do, lse, delta, s], output_shapes=[(B, L, H, D)], output_dtypes=[q.dtype],
                  grid=(nb * nt, H, B), threadgroup=(nt, 1, 1), template=t)[0]
        dk, dv = _dkdv4(inputs=[q, k, v, do, lse, delta, s], output_shapes=[(B, L, HK, D), (B, L, HK, D)],
                        output_dtypes=[k.dtype, v.dtype], grid=(nb * nt, HK, B), threadgroup=(nt, 1, 1), template=t)
        return dq.transpose(0, 2, 1, 3), dk.transpose(0, 2, 1, 3), dv.transpose(0, 2, 1, 3)
    B, H, L, D, HK, t, pf = _tmpl(q, k)
    delta = _delta(inputs=[do, o], output_shapes=[(B, H, L)], output_dtypes=[mx.float32], grid=(B * H * L * 8, 1, 1),
                   threadgroup=(256, 1, 1), template=[("H", H), ("L", L), ("D", D)])[0]
    s = mx.array(scale, mx.float32)
    dq = _dq(inputs=[q, k, v, do, lse, delta, s], output_shapes=[q.shape], output_dtypes=[q.dtype],
             grid=(L // 64 // pf * 128, H, B), threadgroup=(128, 1, 1), template=t)[0]
    dk, dv = _dkdv(inputs=[q, k, v, do, lse, delta, s], output_shapes=[k.shape, v.shape], output_dtypes=[k.dtype, v.dtype],
                   grid=(L // 64 // pf * 128, HK, B), threadgroup=(128, 1, 1), template=t)
    return dq, dk, dv


def make_attention(scale):
    @mx.custom_function
    def att(q, k, v):
        return tuple(fwd(q, k, v, scale))

    @att.vjp
    def att_vjp(primals, cotangents, outputs):
        q, k, v = primals
        return bwd(q, k, v, outputs[0], outputs[1], cotangents[0], scale)

    return att


_cache = {}
ON = [True]   # read when a graph is traced (mx.compile keeps whatever was on at its first call)
CALLS = [0]   # attention calls sent to the fused kernels (counted when a graph is traced)
TESTED_MLX = "0.32.5"   # nax.h is an internal MLX header: another MLX needs test_fa.py again before this file may run


def attention(q, k, v, scale):
    """causal self-attention; the fused NAX kernels where supported, MLX's kernel otherwise"""
    if not supported(q, k, v):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
    if scale not in _cache: _cache[scale] = make_attention(scale)
    return _cache[scale](q, k, v)[0]


def install():
    """route mlx_lm's Qwen3 attention through `attention` (plain causal self-attention only; a KV cache, an explicit mask
    or anything out of scope goes to whatever was installed before: normally MLX's kernel).
    Installs nothing and returns False without the neural accelerators or on an MLX other than TESTED_MLX."""
    if not (NAX and mx.__version__.startswith(TESTED_MLX)):
        return False
    import mlx_lm.models.qwen3 as _q3
    orig = _q3.scaled_dot_product_attention

    def sdpa(queries, keys, values, cache, scale, mask):
        if ON[0] and cache is None and isinstance(mask, str) and mask == "causal" and supported(queries, keys, values):
            CALLS[0] += 1
            return attention(queries, keys, values, scale)
        return orig(queries, keys, values, cache, scale, mask)

    _q3.scaled_dot_product_attention = sdpa
    return True


def check(model, loss_fn, x, tol_loss=1e-3, tol_cos=1e-4):
    """Startup guard, after install() and before the training graph is traced. One window x [1, L] of real tokens, three
    ways: fp32 without fa_nax and TF32 off (the truth), bf16 without fa_nax, bf16 with fa_nax (both compiled, as in
    training). Passes if fa_nax ran on every layer, its loss is within tol_loss of the bf16 baseline and its gradient is
    finite and no further from the truth than the baseline's (cosine, tol_cos). Sets ON[0] to the verdict, leaves the
    model in bf16, resets the peak-memory counter; returns (ok, one log line). Any exception (e.g. a kernel that does
    not build) is a failed check."""
    import math, time
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    if tree_flatten(model.parameters())[0][1].dtype != mx.bfloat16:
        ON[0] = False
        return False, "fa_nax check skipped: the model is not bf16 (fa_nax is bf16 only): attention left on the previous implementation"
    lg, t0, n = nn.value_and_grad(model, loss_fn), time.time(), len(model.layers)

    def run(dt, on):
        model.set_dtype(dt); ON[0] = on; CALLS[0] = 0
        f = mx.compile(lambda x: lg(model, x), inputs=model.state, outputs=model.state) if dt == mx.bfloat16 else (lambda x: lg(model, x))
        l, g = f(x); g = [q.astype(mx.float32) for _, q in tree_flatten(g)]; mx.eval(l, g)
        return l.item(), g, CALLS[0]

    def cos(a, b):
        return (sum((p * q).sum() for p, q in zip(a, b)) / mx.sqrt(sum((p * p).sum() for p in a) * sum((q * q).sum() for q in b))).item()

    try:
        with mx.config.scoped_update(MLX_ENABLE_TF32=0):   # MLX's default runs fp32 matmuls as TF32 on these GPUs
            l32, g32, _ = run(mx.float32, False)
        lb, gb, _ = run(mx.bfloat16, False); cb = cos(gb, g32); del gb
        ln, gn, hits = run(mx.bfloat16, True); cn = cos(gn, g32); del gn, g32
    except Exception as e:
        ON[0] = False; model.set_dtype(mx.bfloat16); mx.clear_cache(); mx.reset_peak_memory()
        return False, f"fa_nax check FAILED ({e!r}): attention left on the previous implementation"
    ok = hits == n and math.isfinite(cn) and abs(ln - lb) <= tol_loss and cn >= cb - tol_cos
    peak = mx.get_peak_memory() / 2**30; ON[0] = ok; mx.clear_cache(); mx.reset_peak_memory()
    return ok, (f"fa_nax check {'PASSED' if ok else 'FAILED: attention left on the previous implementation'} in {time.time() - t0:.0f} s "
                f"(incl. kernel builds), peak {peak:.1f} GB: fused on {hits}/{n} layers; loss fp32 {l32:.6f} baseline {lb:.6f} "
                f"fused {ln:.6f}; gradient cosine to fp32: baseline {cb:.6f} fused {cn:.6f}")
