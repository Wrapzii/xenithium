// XRV CPU emulation of the fused W4A8 prefill expert kernel (moe_rows_fused8, moe_rows_t8.cpp) at Qwen4's TP2 shape:
// hidden 2048, 256 experts of 512 columns (256 per card), top 8, 128-k groups. It mirrors the kernel's indexing: the
// tile list, the SLM layouts and slots, each thread's B operand addresses in the real packed blobs, the rb-folded
// DPAS chains, the h quantiser's segments, and the down tiles. It checks three things:
//   1. bits: y, hq and hs of each kernel form vs a plain loop over the unpacked GPTQ ints with the same operation order
//      (blk8's: per 128-k group an int32 sum, acc += float(sum) x (column scale x row scale); bf16 g, u, h; per (row,
//      segment) int8 h; per segment an int32 sum, then acc = / += float(sum) x (scale x row scale); bf16 y). Equal bits
//      mean no index is wrong. In-expert list order is shuffled: a row's bits must not depend on its place.
//   2. float64: the card's expert sum against a float64 W4A8 reference (from the same int8 x and h) and against a
//      float64 W4A16 reference (bf16 x, h): the first bounds the fp32 sums, the second is W4A8's own error (reported).
//   3. the schedule at a 4,096-row chunk (Zipf and uniform routing): tiles, padded rows, the longest-first order, and
//      a makespan model (estimates) for 32- / 64-row tiles, expert TP and EP2.
//
// The packers are pack.cpp's (xenithium_pack); moe_tp_layout / moe_split_tp are copied from moe.cpp (SYCL TU).
// xenithium-xrv-moe-fused-emu [--rows N (256)] [--zipf S A (1 20)] [--seed N] [--schedule-only]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "xenithium/kernels/pack.hpp"
#include "xrv_host.hpp"

namespace k = xenithium::kernels;
using namespace xrvh;

namespace {

constexpr int kH = 2048, kI = 512, kE = 256, kK = 8, kCards = 2, kIL = kI / kCards, kG = kH / 128, kTI = kIL / 16, kTiles = kH / 16;
constexpr int kNP = kIL / 32, kP1 = 4, kNS = 2, kPB = 256, kSUB = 2;  // 32-k pieces, first segment's pieces, h segments
constexpr int kTStride = kSUB * kPB, kPStride = kTiles * kTStride;      // down: bytes per tile per 64-k blob piece, per piece

// ---- fp16 / bf16 ----
uint16_t f2h(float f) {  // exact for the normal values used here (scales k / 2^14)
  const uint32_t u = u_of(f);
  const int e = static_cast<int>((u >> 23) & 255) - 127 + 15;
  return static_cast<uint16_t>(((u >> 16) & 0x8000u) | (static_cast<uint32_t>(e) << 10) | ((u >> 13) & 0x3ffu));
}
float h2f(uint16_t h) {
  const uint32_t e = (h >> 10) & 31, m = h & 0x3ffu, s = (h & 0x8000u) << 16;
  if (e == 0) return (s ? -1.f : 1.f) * std::ldexp(static_cast<float>(m), -24);
  return f_of(s | ((e - 15 + 127) << 23) | (m << 13));
}
float bfv(float x) { return bf16_val(bf16_bits(x)); }

// ---- blob layouts: test_moe's full blob, then moe.cpp's TP cut (copied) ----
struct Layout {
  size_t gu_codes = 0, dn_codes = 0, gu_scales = 0, dn_scales = 0;
};
Layout full_layout(size_t *stride) {
  Layout l;
  l.dn_codes = static_cast<size_t>(kH) * 2 * kI / 2;
  l.gu_scales = l.dn_codes + static_cast<size_t>(kI) * kH / 2;
  l.dn_scales = l.gu_scales + static_cast<size_t>(kG) * 2 * kI * 2;
  *stride = (l.dn_scales + static_cast<size_t>(kI / 128) * kH * 2 + 4095) / 4096 * 4096;
  return l;
}
int tp_scale_rows() {  // moe_tp_scale_rows(512, 2)
  const int ic = kIL, pk = 64, np = ic / pk, pg = 128 / pk;
  int rows = 0;
  for (int c = 0; c < kCards; ++c) rows = std::max(rows, (c * np + np - 1) / pg - c * np / pg + 1);
  return rows;
}
Layout tp_layout(size_t *stride) {  // moe_tp_layout(2048, 512, 2)
  Layout l;
  const size_t H = kH, Ic = kIL;
  l.dn_codes = H * 2 * Ic / 2;
  l.gu_scales = l.dn_codes + Ic * H / 2;
  l.dn_scales = l.gu_scales + (H / 128) * 2 * Ic * 2;
  *stride = (l.dn_scales + static_cast<size_t>(tp_scale_rows()) * H * 2 + 1023) / 1024 * 1024;
  return l;
}
void split_tp(const Layout &fl, int card, const uint8_t *full, const Layout &tl, uint8_t *out) {  // moe_split_tp
  const int H = kH, I = kI, Ic = kIL, G = H / 128, ti = I / 16, tic = Ic / 16, tiles = H / 16;
  const int PK = 64, NP = Ic / PK, PG = 128 / PK;
  const size_t PB = static_cast<size_t>(PK) * k::kW4BlockBytes / 128;
  for (int g = 0; g < G; ++g)
    for (int proj = 0; proj < 2; ++proj)
      std::memcpy(out + tl.gu_codes + (static_cast<size_t>(g) * 2 * tic + proj * tic) * k::kW4BlockBytes,
                  full + fl.gu_codes + (static_cast<size_t>(g) * 2 * ti + proj * ti + card * tic) * k::kW4BlockBytes, static_cast<size_t>(tic) * k::kW4BlockBytes);
  for (int g = 0; g < G; ++g)
    for (int proj = 0; proj < 2; ++proj)
      std::memcpy(out + tl.gu_scales + (static_cast<size_t>(g) * 2 * Ic + proj * Ic) * 2, full + fl.gu_scales + (static_cast<size_t>(g) * 2 * I + proj * I + card * Ic) * 2,
                  static_cast<size_t>(Ic) * 2);
  const int g0 = card * NP / PG;
  for (int h = 0; h < NP; ++h) {
    const int gp = card * NP + h, g = gp / PG;
    const size_t off = static_cast<size_t>(gp % PG) * PB;
    for (int t = 0; t < tiles; ++t)
      std::memcpy(out + tl.dn_codes + (static_cast<size_t>(h) * tiles + t) * PB, full + fl.dn_codes + (static_cast<size_t>(g) * tiles + t) * k::kW4BlockBytes + off, PB);
  }
  const int groups = I / 128;
  for (int r = 0; r < tp_scale_rows(); ++r) {
    uint8_t *dst = out + tl.dn_scales + static_cast<size_t>(r) * H * 2;
    if (g0 + r < groups) std::memcpy(dst, full + fl.dn_scales + static_cast<size_t>(g0 + r) * H * 2, static_cast<size_t>(H) * 2);
    else std::memset(dst, 0, static_cast<size_t>(H) * 2);
  }
}

// ---- one expert's GPTQ tensors, the semantic weights and the card's TP blob ----
struct Expert {
  std::vector<uint32_t> qg, qu, qd;  // [k/8][n]
  std::vector<uint16_t> sg, su, sd;  // fp16 [k/128][n]
  std::vector<uint8_t> blob[kCards];
};
void gptq(Rng &g, int n, int kk, std::vector<uint32_t> &qw, std::vector<uint16_t> &sc) {
  qw.resize(static_cast<size_t>(kk / 8) * n);
  sc.resize(static_cast<size_t>(kk / 128) * n);
  for (auto &v : qw) v = static_cast<uint32_t>(g.next());
  for (auto &v : sc) v = f2h(static_cast<float>(164 + g.next() % 165) / 16384.f);
}
int qval(const std::vector<uint32_t> &qw, int n, int r, int c) { return static_cast<int>((qw[static_cast<size_t>(r / 8) * n + c] >> (4 * (r % 8))) & 15u) - 8; }
float sval(const std::vector<uint16_t> &sc, int n, int r, int c) { return h2f(sc[static_cast<size_t>(r / 128) * n + c]); }

// ---- the device operations ----
// s8 x s4 DPAS, M = 8: C[r][n] += sum_k A[r][k] B[k][n]; A [8][32] bytes, B the s4 operand (dword (k/8)*16 + n,
// nibble k % 8 LSB first).
void dpas(int32_t *C, const uint8_t *B, const uint8_t *A) {
  int8_t b[32][16];
  for (int kk = 0; kk < 32; ++kk)
    for (int n = 0; n < 16; ++n) {
      uint32_t d;
      std::memcpy(&d, B + ((kk / 8) * 16 + n) * 4, 4);
      const int v = static_cast<int>((d >> (4 * (kk % 8))) & 15u);
      b[kk][n] = static_cast<int8_t>(v >= 8 ? v - 16 : v);
    }
  for (int r = 0; r < 8; ++r)
    for (int n = 0; n < 16; ++n) {
      int32_t s = 0;
      for (int kk = 0; kk < 32; ++kk) s += static_cast<int8_t>(A[r * 32 + kk]) * b[kk][n];
      C[r * 16 + n] += s;
    }
}
// w4a8::to_s4 for one 256-byte call
void to_s4(const uint8_t *raw, uint8_t *nb) {
  for (int kb = 0; kb < 4; ++kb)
    for (int qq = 0; qq < 4; ++qq)
      for (int l = 0; l < 16; ++l) nb[kb * 64 + qq + 4 * l] = raw[(4 * kb + qq) * 16 + l];
  for (int i = 0; i < 256; ++i) nb[i] ^= 0x88;
}
float sigm(float x) { return 1.f / (1.f + std::exp(-x)); }
float rnde(float x) { return std::nearbyint(x); }

// ---- the call's data: routing, x quantised, the list ----
struct Call {
  int m = 0;
  std::vector<int> ids;      // [m][8]
  std::vector<float> topw;   // [m][8]
  std::vector<uint16_t> x;   // bf16 [m][H]
  std::vector<int8_t> xq;    // [m][H]
  std::vector<float> xs;     // [m][G]
  std::vector<int> row, slot, cnt, off;  // list: row[p], slot[a] = p; per expert count, first position
};
void quant_rows(Call &c) {  // row_quant_item<128>
  c.xq.assign(static_cast<size_t>(c.m) * kH, 0);
  c.xs.assign(static_cast<size_t>(c.m) * kG, 0.f);
  for (int r = 0; r < c.m; ++r)
    for (int g = 0; g < kG; ++g) {
      float amax = 0;
      for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(bf16_val(c.x[static_cast<size_t>(r) * kH + g * 128 + i])));
      if (amax > 0) {
        const float inv = 127.f / amax;
        for (int i = 0; i < 128; ++i) {
          const float t = rnde(bf16_val(c.x[static_cast<size_t>(r) * kH + g * 128 + i]) * inv);
          c.xq[static_cast<size_t>(r) * kH + g * 128 + i] = static_cast<int8_t>(std::max(std::min(t, 127.f), -127.f));
        }
        c.xs[static_cast<size_t>(r) * kG + g] = amax / 127.f;
      }
    }
}
// Zipf-style top 8 per row: weights (rank + 1 + A)^-S over a random permutation of the ids, drawn without replacement
std::vector<int> zipf_ids(int m, double S, double A, bool uniform, Rng &g) {
  std::vector<int> perm(kE);
  std::iota(perm.begin(), perm.end(), 0);
  for (int i = kE - 1; i > 0; --i) std::swap(perm[i], perm[g.next() % (i + 1)]);
  std::vector<double> lw(kE);
  for (int r = 0; r < kE; ++r) lw[perm[r]] = uniform ? 0.0 : -S * std::log(r + 1 + A);
  std::vector<int> ids(static_cast<size_t>(m) * kK);
  std::vector<std::pair<double, int>> key(kE);
  for (int r = 0; r < m; ++r) {
    for (int e = 0; e < kE; ++e) key[e] = {lw[e] - std::log(-std::log(std::max(g.uni(), 1e-300))), e};
    std::partial_sort(key.begin(), key.begin() + kK, key.end(), std::greater<>());
    for (int j = 0; j < kK; ++j) ids[static_cast<size_t>(r) * kK + j] = key[j].second;
  }
  return ids;
}
// group(): counts, offsets, the list (in-expert order shuffled: the device's atomics give any order)
void group(Call &c, Rng &g) {
  c.cnt.assign(kE, 0);
  for (int id : c.ids) ++c.cnt[id];
  c.off.assign(kE, 0);
  for (int e = 1; e < kE; ++e) c.off[e] = c.off[e - 1] + c.cnt[e - 1];
  std::vector<int> cur(kE, 0);
  c.row.assign(c.ids.size(), 0);
  c.slot.assign(c.ids.size(), 0);
  std::vector<int> order(c.ids.size());
  std::iota(order.begin(), order.end(), 0);
  for (size_t i = order.size() - 1; i > 0; --i) std::swap(order[i], order[g.next() % (i + 1)]);
  for (int a : order) {
    const int e = c.ids[a], p = c.off[e] + cur[e]++;
    c.row[p] = a / kK;
    c.slot[a] = p;
  }
}
struct Tile {
  int e, p0, n;
};
// The tile list: RT-row tiles per expert. lpt: every full tile first (by expert), then the partial tiles by rows,
// descending (ties by expert): the device's group() rank rem_i = #{j : rem_j > rem_i or (rem_j == rem_i and j < i)}.
std::vector<Tile> tiles_of(const std::vector<int> &cnt, const std::vector<int> &off, int RT, bool lpt) {
  std::vector<Tile> t;
  if (!lpt) {
    for (int e = 0; e < kE; ++e)
      for (int j = 0; j * RT < cnt[e]; ++j) t.push_back({e, off[e] + j * RT, std::min(RT, cnt[e] - j * RT)});
    return t;
  }
  int F = 0;
  for (int e = 0; e < kE; ++e) F += cnt[e] / RT;
  int P = 0;
  for (int e = 0; e < kE; ++e) P += cnt[e] % RT != 0;
  t.assign(F + P, Tile{-1, 0, 0});
  int fo = 0;
  for (int e = 0; e < kE; ++e) {  // exclusive scan of the full tiles
    for (int j = 0; j < cnt[e] / RT; ++j) t[fo + j] = {e, off[e] + j * RT, RT};
    fo += cnt[e] / RT;
  }
  for (int e = 0; e < kE; ++e) {
    const int rem = cnt[e] % RT;
    if (!rem) continue;
    int rank = 0;
    for (int j = 0; j < kE; ++j) {
      const int rj = cnt[j] % RT;
      rank += rj > 0 && (rj > rem || (rj == rem && j < e));
    }
    t[F + rank] = {e, off[e] + cnt[e] / RT * RT, rem};
  }
  return t;
}

// ---- outputs of one form on one card ----
struct Out {
  std::vector<uint16_t> y;  // bf16 [A][H] by list position
  std::vector<int8_t> hq;   // [A][IL]
  std::vector<float> hs;    // [A][NS]
  std::vector<uint16_t> h;  // bf16 [A][IL]
};
void out_init(Out &o, size_t A) {
  o.y.assign(A * kH, 0xffff);
  o.hq.assign(A * kIL, 0);
  o.hs.assign(A * kNS, -1.f);
  o.h.assign(A * kIL, 0xffff);
}

// ---- the plain loop: blk8's operation order on the unpacked GPTQ ints; float64 references beside it ----
// One expert's card-local weights unpacked: gate / up [k][IL], down [IL][H] as q - 8, scales as float.
struct Unpacked {
  std::vector<int8_t> wg, wu, wd;
  std::vector<float> sg, su, sd;  // [G][IL], [G][IL], [NS][H] (the card's down groups)
};
Unpacked unpack(const Expert &X, int card) {
  const int k0 = card * kIL;
  Unpacked u;
  u.wg.resize(static_cast<size_t>(kH) * kIL), u.wu.resize(u.wg.size()), u.wd.resize(static_cast<size_t>(kIL) * kH);
  u.sg.resize(static_cast<size_t>(kG) * kIL), u.su.resize(u.sg.size()), u.sd.resize(static_cast<size_t>(kNS) * kH);
  for (int kk = 0; kk < kH; ++kk)
    for (int i = 0; i < kIL; ++i) {
      u.wg[static_cast<size_t>(kk) * kIL + i] = static_cast<int8_t>(qval(X.qg, kI, kk, k0 + i));
      u.wu[static_cast<size_t>(kk) * kIL + i] = static_cast<int8_t>(qval(X.qu, kI, kk, k0 + i));
    }
  for (int g = 0; g < kG; ++g)
    for (int i = 0; i < kIL; ++i) u.sg[static_cast<size_t>(g) * kIL + i] = sval(X.sg, kI, g * 128, k0 + i), u.su[static_cast<size_t>(g) * kIL + i] = sval(X.su, kI, g * 128, k0 + i);
  for (int i = 0; i < kIL; ++i)
    for (int n = 0; n < kH; ++n) u.wd[static_cast<size_t>(i) * kH + n] = static_cast<int8_t>(qval(X.qd, kH, k0 + i, n));
  for (int sgi = 0; sgi < kNS; ++sgi)
    for (int n = 0; n < kH; ++n) u.sd[static_cast<size_t>(sgi) * kH + n] = sval(X.sd, kH, k0 + sgi * 128, n);
  return u;
}
// plain: y / h / hq / hs per list position; r8 / r16: float64 card sums (W4A8 from the same int8 x and h; W4A16 from bf16 x)
void plain(const Call &c, const std::vector<Expert> &ex, int card, Out &o, std::vector<double> &r8, std::vector<double> &r16) {
  const int A = static_cast<int>(c.ids.size());
  out_init(o, A);
  r8.assign(static_cast<size_t>(c.m) * kH, 0.0);
  r16.assign(r8.size(), 0.0);
  std::vector<int> wpos(A);  // list position -> the assignment
  for (int a = 0; a < A; ++a) wpos[c.slot[a]] = a;
  for (int e = 0; e < kE; ++e) {
    if (!c.cnt[e]) continue;
    const Unpacked U = unpack(ex[e], card);
    for (int p = c.off[e]; p < c.off[e] + c.cnt[e]; ++p) {
      const int tok = c.row[p], a = wpos[p];
      const double w = c.topw[a];
      const int8_t *xq = &c.xq[static_cast<size_t>(tok) * kH];
      std::vector<float> h(kIL);
      std::vector<double> h16(kIL);
      for (int i = 0; i < kIL; ++i) {
        float ag = 0, au = 0;
        double g64 = 0, u64 = 0;
        for (int g = 0; g < kG; ++g) {
          int32_t pg = 0, pu = 0;
          for (int kk = g * 128; kk < g * 128 + 128; ++kk) {
            pg += xq[kk] * U.wg[static_cast<size_t>(kk) * kIL + i];
            pu += xq[kk] * U.wu[static_cast<size_t>(kk) * kIL + i];
            const double xv = bf16_val(c.x[static_cast<size_t>(tok) * kH + kk]);
            g64 += xv * U.wg[static_cast<size_t>(kk) * kIL + i] * U.sg[static_cast<size_t>(g) * kIL + i];
            u64 += xv * U.wu[static_cast<size_t>(kk) * kIL + i] * U.su[static_cast<size_t>(g) * kIL + i];
          }
          const float sa = c.xs[static_cast<size_t>(tok) * kG + g];
          ag += static_cast<float>(pg) * (U.sg[static_cast<size_t>(g) * kIL + i] * sa);
          au += static_cast<float>(pu) * (U.su[static_cast<size_t>(g) * kIL + i] * sa);
        }
        const float gb = bfv(ag), ub = bfv(au);
        h[i] = bfv(gb * sigm(gb) * ub);
        o.h[static_cast<size_t>(p) * kIL + i] = bf16_bits(h[i]);
        const double gb16 = bfr(g64), ub16 = bfr(u64);
        h16[i] = bfr(gb16 / (1 + std::exp(-gb16)) * ub16);
      }
      for (int sg = 0; sg < kNS; ++sg) {  // card-local segments of 128 (P1 = 4 pieces of 32)
        float sm = 0;
        for (int i = sg * 128; i < sg * 128 + 128; ++i) sm = std::max(sm, std::fabs(h[i]));
        const float inv = sm > 0 ? 127.f / sm : 0.f, sv = sm > 0 ? sm / 127.f : 0.f;
        for (int i = sg * 128; i < sg * 128 + 128; ++i)
          o.hq[static_cast<size_t>(p) * kIL + i] = static_cast<int8_t>(std::max(std::min(rnde(h[i] * inv), 127.f), -127.f));
        o.hs[static_cast<size_t>(p) * kNS + sg] = sv;
      }
      for (int n = 0; n < kH; ++n) {
        float acc = 0;
        double y8 = 0, y16 = 0;
        for (int sg = 0; sg < kNS; ++sg) {
          int32_t s = 0;
          for (int i = sg * 128; i < sg * 128 + 128; ++i) {
            const int wq = U.wd[static_cast<size_t>(i) * kH + n];
            s += o.hq[static_cast<size_t>(p) * kIL + i] * wq;
            y16 += h16[i] * wq * U.sd[static_cast<size_t>(sg) * kH + n];
          }
          const float f = static_cast<float>(s), t = U.sd[static_cast<size_t>(sg) * kH + n] * o.hs[static_cast<size_t>(p) * kNS + sg];
          acc = sg == 0 ? f * t : acc + f * t;
          y8 += static_cast<double>(s) * U.sd[static_cast<size_t>(sg) * kH + n] * o.hs[static_cast<size_t>(p) * kNS + sg];
        }
        o.y[static_cast<size_t>(p) * kH + n] = bf16_bits(acc);
        r8[static_cast<size_t>(tok) * kH + n] += w * y8;
        r16[static_cast<size_t>(tok) * kH + n] += w * bfr(y16);
      }
    }
  }
}

// ---- the fused kernel's indexing (moe_rows_t8.cpp), one work-group per tile, kTI threads ----
struct Form {
  int RT, NCT, KG;
  const char *name;
};
void fused(const Call &c, const std::vector<Expert> &ex, int card, const Form &f, const std::vector<Tile> &tl, const Layout &lay, Out &o) {
  const int RT = f.RT, KG = f.KG, k0 = card * kIL;
  const int kSlotT = RT * 128 + RT * 4, kHOff = 2 * KG * kSlotT, kSOff = kHOff + RT * kNP * 32, kSlm = kSOff + kNS * RT * 4;
  out_init(o, c.ids.size());
  std::vector<uint8_t> slm(kSlm);
  for (const Tile &T : tl) {
    const int e = T.e, p0 = T.p0, n = T.n, NRB = (n + 7) / 8, R = NRB * 8, kMine = (R + kTI - 1) / kTI;
    std::fill(slm.begin(), slm.end(), 0xcd);  // stale bytes: a read of a byte nobody wrote shows
    const uint8_t *blob = ex[e].blob[card].data();
    const uint8_t *codes = blob + lay.gu_codes;
    const uint16_t *scales = reinterpret_cast<const uint16_t *>(blob + lay.gu_scales);
    auto stage = [&](int g, int slot) {
      for (int j = 0; j < kTI; ++j)
        for (int i = 0; i < kMine; ++i) {
          const int r = j + i * kTI;
          if (r >= R) break;
          const int rr = c.row[p0 + (r < n ? r : n - 1)], rb = r / 8, rl = r % 8;
          for (int jc = 0; jc < 4; ++jc)
            std::memcpy(&slm[slot * kSlotT + ((rb * 4 + jc) * 8 + rl) * 32], &c.xq[static_cast<size_t>(rr) * kH + g * 128 + jc * 32], 32);
          std::memcpy(&slm[slot * kSlotT + RT * 128 + r * 4], &c.xs[static_cast<size_t>(rr) * kG + g], 4);
        }
    };
    std::vector<std::vector<float>> ag(kTI, std::vector<float>(R * 16, 0.f)), au = ag;
    for (int gi = 0; gi < KG; ++gi) stage(gi, gi);
    for (int g = 0; g < kG; ++g) {
      if (g % KG == 0 && g + KG < kG)
        for (int gi = 0; gi < KG; ++gi) stage(g + KG + gi, ((g / KG + 1) & 1) * KG + gi);
      const int base = (((g / KG) & 1) * KG + g % KG) * kSlotT;
      for (int j = 0; j < kTI; ++j) {
        const uint8_t *bg = codes + (static_cast<size_t>(g) * 2 * kTI + j) * k::kW4BlockBytes, *bu = codes + (static_cast<size_t>(g) * 2 * kTI + kTI + j) * k::kW4BlockBytes;
        float sg[16], su[16], sa[64];
        for (int q = 0; q < 16; ++q) sg[q] = h2f(scales[static_cast<size_t>(g) * 2 * kIL + j * 16 + q]), su[q] = h2f(scales[static_cast<size_t>(g) * 2 * kIL + (kTI + j) * 16 + q]);
        std::memcpy(sa, &slm[base + RT * 128], R * 4);
        for (int rb = 0; rb < NRB; ++rb) {
          const uint8_t *at = &slm[base + rb * 1024];
          int32_t pg[128] = {}, pu[128] = {};
          for (int jc = 0; jc < 4; ++jc) {
            dpas(pg, bg + jc * kPB, at + jc * 256);
            dpas(pu, bu + jc * kPB, at + jc * 256);
          }
          for (int rl = 0; rl < 8; ++rl) {
            const int r = rb * 8 + rl;
            for (int q = 0; q < 16; ++q) {
              ag[j][r * 16 + q] += static_cast<float>(pg[rl * 16 + q]) * (sg[q] * sa[r]);
              au[j][r * 16 + q] += static_cast<float>(pu[rl * 16 + q]) * (su[q] * sa[r]);
            }
          }
        }
      }
    }
    // epilogue: bf16 h, the rows' 16-column amax per thread to SLM (over the staging region: the loop ended on a barrier)
    for (int j = 0; j < kTI; ++j)
      for (int r = 0; r < R; ++r) {
        float am = 0;
        for (int q = 0; q < 16; ++q) {
          const float gb = bfv(ag[j][r * 16 + q]), ub = bfv(au[j][r * 16 + q]);
          ag[j][r * 16 + q] = bfv(gb * sigm(gb) * ub);
          am = std::max(am, std::fabs(ag[j][r * 16 + q]));
        }
        std::memcpy(&slm[(j * R + r) * 4], &am, 4);
      }
    for (int j = 0; j < kTI; ++j) {
      const int seg = (k0 + j * 16) / 128 - k0 / 128;
      const bool first = j == 0 || (k0 + (j - 1) * 16) / 128 - k0 / 128 != seg;
      for (int r = 0; r < R; ++r) {
        float sm = 0;
        for (int t = 0; t < kTI; ++t)
          if ((k0 + t * 16) / 128 - k0 / 128 == seg) {
            float v;
            std::memcpy(&v, &slm[(t * R + r) * 4], 4);
            sm = std::max(sm, v);
          }
        const float inv = sm > 0 ? 127.f / sm : 0.f, sv = sm > 0 ? sm / 127.f : 0.f;
        for (int q = 0; q < 16; ++q) {
          const int8_t qv = static_cast<int8_t>(std::max(std::min(rnde(ag[j][r * 16 + q] * inv), 127.f), -127.f));
          slm[kHOff + (((r / 8) * kNP + j / 2) * 8 + r % 8) * 32 + (j % 2) * 16 + q] = static_cast<uint8_t>(qv);
          if (r < n) o.hq[static_cast<size_t>(p0 + r) * kIL + j * 16 + q] = qv, o.h[static_cast<size_t>(p0 + r) * kIL + j * 16 + q] = bf16_bits(ag[j][r * 16 + q]);
        }
        if (first) {
          std::memcpy(&slm[kSOff + (seg * RT + r) * 4], &sv, 4);
          if (r < n) o.hs[static_cast<size_t>(p0 + r) * kNS + seg] = sv;
        }
      }
    }
    // the amax reads finish before the h writes: the kernel's barrier; the SLM regions do not overlap (checked below)
    // down: thread j over output tile groups of NCT tiles
    const uint8_t *dcodes = blob + lay.dn_codes;
    const uint16_t *dscales = reinterpret_cast<const uint16_t *>(blob + lay.dn_scales);
    for (int j = 0; j < kTI; ++j)
      for (int pt = j; pt < kTiles / f.NCT; pt += kTI) {
        const int t0 = pt * f.NCT;
        float sa[kNS * 64];
        for (int sg = 0; sg < kNS; ++sg) std::memcpy(&sa[sg * R], &slm[kSOff + sg * RT * 4], R * 4);
        std::vector<float> acc(static_cast<size_t>(f.NCT) * R * 16, 0.f);
        for (int sg = 0; sg < kNS; ++sg) {
          const int g0 = sg == 0 ? 0 : kP1 + (sg - 1) * 4, g1 = sg == 0 ? kP1 : std::min(kNP, kP1 + sg * 4);
          for (int cc = 0; cc < f.NCT; ++cc) {
            uint8_t b[kNP][256];
            for (int g = g0; g < g1; ++g) to_s4(dcodes + static_cast<size_t>(g / kSUB) * kPStride + static_cast<size_t>(t0 + cc) * kTStride + static_cast<size_t>(g % kSUB) * kPB, b[g]);
            float sc[16];
            for (int q = 0; q < 16; ++q) sc[q] = h2f(dscales[static_cast<size_t>(sg) * kH + (t0 + cc) * 16 + q]);
            for (int rb = 0; rb < NRB; ++rb) {
              const uint8_t *at = &slm[kHOff + (rb * kNP + g0) * 256];
              int32_t s[128] = {};
              for (int g = g0; g < g1; ++g) dpas(s, b[g], at + (g - g0) * 256);
              for (int rl = 0; rl < 8; ++rl) {
                const int r = rb * 8 + rl;
                const float ra = sa[sg * R + r];
                for (int q = 0; q < 16; ++q) {
                  float &a = acc[(static_cast<size_t>(cc) * R + r) * 16 + q];
                  const float fv = static_cast<float>(s[rl * 16 + q]);
                  a = sg == 0 ? fv * (sc[q] * ra) : a + fv * (sc[q] * ra);
                }
              }
            }
          }
        }
        for (int cc = 0; cc < f.NCT; ++cc)
          for (int r = 0; r < n; ++r)
            for (int q = 0; q < 16; ++q) o.y[static_cast<size_t>(p0 + r) * kH + (t0 + cc) * 16 + q] = bf16_bits(acc[(static_cast<size_t>(cc) * R + r) * 16 + q]);
      }
    (void)kSlm;
  }
}

// ---- the card's expert sum (combine's order: ascending expert, acc = y w + acc) ----
std::vector<float> card_sum(const Call &c, const Out &o) {
  std::vector<float> part(static_cast<size_t>(c.m) * kH, 0.f);
  for (int r = 0; r < c.m; ++r) {
    std::vector<std::pair<int, int>> js;
    for (int j = 0; j < kK; ++j) js.push_back({c.ids[static_cast<size_t>(r) * kK + j], j});
    std::sort(js.begin(), js.end());
    for (int n = 0; n < kH; ++n) {
      float acc = 0;
      for (auto [e, j] : js) acc = std::fma(bf16_val(o.y[static_cast<size_t>(c.slot[static_cast<size_t>(r) * kK + j]) * kH + n]), c.topw[static_cast<size_t>(r) * kK + j], acc);
      part[static_cast<size_t>(r) * kH + n] = acc;
    }
  }
  return part;
}

// ---- the schedule at a 4,096-row chunk (estimates from a model, labelled) ----
void schedule(uint64_t seed) {
  // Per-tile cost model (an estimate): one work-group = 16 threads at 256 GRF = half an Xe core (4 EUs). An 8-row
  // block costs (16 x 16 x 4 x 2 gate|up + 128 x 8 down) DPAS = 3,072, 16 clocks each on 4 EUs: 12,288 clocks = 5.1 us
  // at 2.4 GHz; a tile streams the expert's 768 KB (card's half) from L2 at ~32 B per clock per half core: 10.2 us.
  // A tile costs max(10.2, 5.1 x blocks) us if loads overlap the DPAS. 40 work-groups in flight (20 Xe cores x 2).
  constexpr double kRb = 5.12, kW = 10.24;
  constexpr int kSlots = 40;
  std::printf("schedule at 4096 rows (model estimates: tile = max(%.1f, %.1f x 8-row blocks) us, %d work-groups in flight):\n", kW, kRb, kSlots);
  for (int mode = 0; mode < 2; ++mode) {
    Rng g(seed + 5);
    const std::vector<int> ids = zipf_ids(4096, 1.0, 20, mode == 1, g);
    std::vector<int> cnt(kE, 0), off(kE, 0);
    for (int id : ids) ++cnt[id];
    for (int e = 1; e < kE; ++e) off[e] = off[e - 1] + cnt[e - 1];
    std::vector<int> sc = cnt;
    std::sort(sc.rbegin(), sc.rend());
    std::printf("  %s: rows per expert max %d, median %d, min %d; %d experts >= 300, %d in 10..60\n", mode ? "uniform" : "zipf S 1 A 20", sc[0], sc[kE / 2], sc[kE - 1],
                static_cast<int>(std::count_if(cnt.begin(), cnt.end(), [](int v) { return v >= 300; })),
                static_cast<int>(std::count_if(cnt.begin(), cnt.end(), [](int v) { return v >= 10 && v <= 60; })));
    auto makespan = [&](const std::vector<Tile> &t, double w) {
      std::vector<double> slot(kSlots, 0.0);
      for (const Tile &x : t) {  // in list order to the least loaded slot (the dispatcher's in-order greedy)
        auto it = std::min_element(slot.begin(), slot.end());
        *it += std::max(w, kRb * ((x.n + 7) / 8));
      }
      return *std::max_element(slot.begin(), slot.end());
    };
    for (int RT : {32, 64})
      for (int lpt = 0; lpt < 2; ++lpt) {
        const std::vector<Tile> t = tiles_of(cnt, off, RT, lpt);
        long rows = 0, pad = 0;
        double work = 0;
        for (const Tile &x : t) rows += x.n, pad += (x.n + 7) / 8 * 8 - x.n, work += std::max(kW, kRb * ((x.n + 7) / 8));
        std::printf("    %d-row tiles %s: %4zu tiles, %5.2f %% padded rows, work %.2f ms over %d slots = %.3f ms, makespan %.3f ms\n", RT, lpt ? "longest first" : "by expert    ",
                    t.size(), 100.0 * pad / rows, work / 1000, kSlots, work / 1000 / kSlots, makespan(t, kW) / 1000);
      }
    // EP2: whole experts per card (512 columns: twice the DPAS per 8-row block, 1.5 MB per tile), card loads by placement
    std::vector<int> byc(kE);
    std::iota(byc.begin(), byc.end(), 0);
    double worst_rand = 0;
    Rng pr(seed + 9);
    for (int trial = 0; trial < 200; ++trial) {
      std::vector<int> p = byc;
      for (int i = kE - 1; i > 0; --i) std::swap(p[i], p[pr.next() % (i + 1)]);
      long a = 0;
      for (int i = 0; i < kE / 2; ++i) a += cnt[p[i]];
      worst_rand = std::max(worst_rand, std::max<double>(a, 32768 - a) / 16384.0);
    }
    std::vector<int> ord = byc;
    std::sort(ord.begin(), ord.end(), [&](int x, int y) { return cnt[x] > cnt[y]; });
    long ca = 0, cb = 0;
    int na = 0, nb = 0;
    for (int e : ord)
      if ((ca <= cb && na < kE / 2) || nb >= kE / 2) ca += cnt[e], ++na;
      else cb += cnt[e], ++nb;
    std::printf("    EP2 (estimate): per-card assignments max / mean = %.3f by counts (greedy, 128 experts each), up to %.3f for a random split (200 draws);\n"
                "      per card 1/2 the assignments x 2x the columns = the same DPAS as TP, the same 192 MB of weights, half the y bytes\n",
                std::max(ca, cb) / 16384.0, worst_rand);
  }
}

}  // namespace

int main(int argc, char **argv) {
  int rows = 256;
  double zs = 1.0, za = 20;
  uint64_t seed = 3;
  bool sched_only = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--rows" && i + 1 < argc) rows = std::atoi(argv[++i]);
    else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--zipf" && i + 2 < argc) zs = std::atof(argv[i + 1]), za = std::atof(argv[i + 2]), i += 2;
    else if (a == "--schedule-only") sched_only = true;
    else {
      std::fprintf(stderr, "usage: xenithium-xrv-moe-fused-emu [--rows N] [--zipf S A] [--seed N] [--schedule-only]\n");
      return 2;
    }
  }
  schedule(seed);
  if (sched_only) return 0;
  // SLM layouts of the forms (the kernel's constants): the regions must not overlap and must fit 64 KB
  const Form forms[] = {{32, 2, 2, "32 rows x (16 gate + 16 up) / 2 down tiles, KG 2"},
                        {64, 1, 1, "64 rows x (16 + 16) / 1 down tile, KG 1"},
                        {64, 2, 1, "64 rows x (16 + 16) / 2 down tiles, KG 1"}};
  int fails = 0;
  for (const Form &f : forms) {
    const int kSlotT = f.RT * 128 + f.RT * 4, hoff = 2 * f.KG * kSlotT, soff = hoff + f.RT * kNP * 32, end = soff + kNS * f.RT * 4, amax = kTI * f.RT * 4;
    const bool ok = amax <= hoff && end <= 65536;
    std::printf("form %s: SLM staging [0, %d), amax [0, %d) after the loop, h [%d, %d), h scales [%d, %d): %s\n", f.name, hoff, amax, hoff, soff, soff, end,
                ok ? "ok" : "OVERLAP / TOO BIG");
    fails += !ok;
  }

  // experts: all 256, their full blobs (pack.cpp) and both cards' TP cuts
  size_t fstride = 0, tstride = 0;
  const Layout fl = full_layout(&fstride), tl = tp_layout(&tstride);
  std::vector<Expert> ex(kE);
  for (int e = 0; e < kE; ++e) {
    Rng g(seed * 7919 + e);
    Expert &X = ex[e];
    gptq(g, kI, kH, X.qg, X.sg);
    gptq(g, kI, kH, X.qu, X.su);
    gptq(g, kH, kI, X.qd, X.sd);
    std::vector<uint8_t> full(fstride, 0);
    k::pack_w4_gptq_cat_s4(X.qg.data(), X.qu.data(), kI, 2 * kI, kH, full.data() + fl.gu_codes);
    k::pack_w4_gptq(X.qd.data(), kH, kI, full.data() + fl.dn_codes);
    for (int gi = 0; gi < kG; ++gi)
      for (int cc = 0; cc < kI; ++cc) {
        std::memcpy(full.data() + fl.gu_scales + (static_cast<size_t>(gi) * 2 * kI + cc) * 2, &X.sg[static_cast<size_t>(gi) * kI + cc], 2);
        std::memcpy(full.data() + fl.gu_scales + (static_cast<size_t>(gi) * 2 * kI + kI + cc) * 2, &X.su[static_cast<size_t>(gi) * kI + cc], 2);
      }
    std::memcpy(full.data() + fl.dn_scales, X.sd.data(), X.sd.size() * 2);
    for (int card = 0; card < kCards; ++card) {
      X.blob[card].assign(tstride, 0);
      split_tp(fl, card, full.data(), tl, X.blob[card].data());
    }
  }
  // the call: Zipf routing over `rows` rows, x N(0, 1) with a few outliers, weights softmax-like
  Call c;
  c.m = rows;
  Rng g(seed + 1);
  c.ids = zipf_ids(rows, zs, za, false, g);
  c.topw.resize(c.ids.size());
  for (int r = 0; r < rows; ++r) {
    double z = 0;
    for (int j = 0; j < kK; ++j) z += c.topw[static_cast<size_t>(r) * kK + j] = static_cast<float>(std::exp(g.gauss()));
    for (int j = 0; j < kK; ++j) c.topw[static_cast<size_t>(r) * kK + j] = static_cast<float>(c.topw[static_cast<size_t>(r) * kK + j] / z);
  }
  c.x.resize(static_cast<size_t>(rows) * kH);
  for (auto &v : c.x) v = bf16_bits(static_cast<float>(g.gauss() * (g.uni() < 0.002 ? 20.0 : 1.0)));
  quant_rows(c);
  group(c, g);
  {
    std::vector<int> sc = c.cnt;
    std::sort(sc.rbegin(), sc.rend());
    std::printf("call: %d rows, rows per expert max %d, median %d, min %d (Zipf S %g A %g), in-expert list order shuffled\n", rows, sc[0], sc[kE / 2], sc[kE - 1], zs, za);
  }
  for (int card = 0; card < kCards; ++card) {
    Out ref;
    std::vector<double> r8, r16;
    plain(c, ex, card, ref, r8, r16);
    auto rel = [&](const std::vector<float> &a, const std::vector<double> &b) {
      double se = 0, sr = 0;
      for (size_t i = 0; i < a.size(); ++i) se += (a[i] - b[i]) * (a[i] - b[i]), sr += b[i] * b[i];
      return std::sqrt(se / std::max(sr, 1e-300));
    };
    const std::vector<float> pref = card_sum(c, ref);
    std::printf("card %d plain loop (blk8's order): expert sum vs float64 W4A8 rel rms %.3e, vs float64 W4A16 rel rms %.3e (W4A8's own error)\n", card,
                rel(pref, r8), rel(pref, r16));
    fails += rel(pref, r8) > 1e-2;  // y is bf16 per expert in both forms: the W4A8 float64 sum has no bf16 y, so ~3e-3
    for (const Form &f : forms) {
      const std::vector<Tile> tl_f = tiles_of(c.cnt, c.off, f.RT, true);
      Out o;
      fused(c, ex, card, f, tl_f, tl, o);
      size_t dy = 0, dq = 0, ds = 0, dh = 0;
      for (size_t i = 0; i < o.y.size(); ++i) dy += o.y[i] != ref.y[i];
      for (size_t i = 0; i < o.hq.size(); ++i) dq += o.hq[i] != ref.hq[i];
      for (size_t i = 0; i < o.hs.size(); ++i) ds += u_of(o.hs[i]) != u_of(ref.hs[i]);
      for (size_t i = 0; i < o.h.size(); ++i) dh += o.h[i] != ref.h[i];
      const bool ok = dy == 0 && dq == 0 && ds == 0 && dh == 0;
      std::printf("  card %d fused %s, %zu tiles longest first: y %zu / %zu, h %zu, hq %zu, hs %zu bits differ from the plain loop: %s\n", card, f.name, tl_f.size(), dy, o.y.size(),
                  dh, dq, ds, ok ? "ok" : "FAIL");
      fails += !ok;
    }
  }
  std::printf("%s\n", fails ? "FAIL" : "ok");
  return fails ? 1 : 0;
}
