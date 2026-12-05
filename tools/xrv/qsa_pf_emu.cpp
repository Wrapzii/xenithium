// XRV: CPU emulation of the QSA prefill attention at group 8 (Qwen4: 16 q / 2 kv heads, one kv head per card at TP2)
// over int8-v4 / int8-v4h KV, against an independent float64 reference.
//
// Three candidates run on the same synthetic cache (prep's quantizers: K int8 + an fp32 scale per token, V rotated per
// 32-dim block for int8-v4h, int4 codes + a bf16 scale per 32 dims):
//  - simd1 / simd8: qsa.cpp attn<i8v4, 8, TPW> (the decode tiling and the 8-tile prefill), its operand layouts and
//    fp32 sums transcribed (bf16 q x exact K codes on DPAS, P as bf16 hi + lo on DPAS);
//  - xmx: qsa_pf.cpp attn_pf<false>, every select / gather / DPAS operand transcribed index for index (q in int8 per
//    (head, 32-dim group), s8 x s8 DPAS for q.k, P V on bf16 DPAS over the widened int4 codes). --q picks q's codes:
//    int8 (the committed kernel), hilo (q as a 16-bit code split into two int8 DPAS operands), exact (fp32 q, an
//    isolation mode with no device equivalent).
// Then merge_kv (LSE over the partials, o / l rotated back, bf16, the gate) and the comparisons: o_proj input (as
// test_qsa's BoundCmp) against the decode path and against the reference, plus localisation of the error by q head,
// 32-dim group (V scale), tile group and the scores alone.
//
// Build: any C++17 compiler (g++ -O2 -std=c++17, cl /O2 /std:c++17 /EHsc). No device, no model.
#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kD = 256, kG = 8, kGrp = 32, kNGrp = kD / kGrp, kPage = 64, kCompress = 4, kTopBlocks = 512, kTile = 64;
constexpr int kMaxSel = kTopBlocks * kCompress + kCompress - 1;
constexpr int kTiles = (kMaxSel + kTile - 1) / kTile;  // 33
constexpr int kPfTiles = 8;
constexpr int kPartStride = kD + 16;
constexpr float kVRotNorm = 0.17677669529663687f;

// ---- bf16 / rounding as the device does it ----
float f_of(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
uint32_t u_of(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
uint16_t bf16_bits(float x) {
  const uint32_t u = u_of(x);
  if ((u & 0x7f800000u) == 0x7f800000u) return static_cast<uint16_t>((u >> 16) | ((u & 0xffff) ? 0x40 : 0));
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf16_val(uint16_t b) { return f_of(static_cast<uint32_t>(b) << 16); }
float bfr(float x) { return bf16_val(bf16_bits(x)); }
float rint_f(float x) { return std::nearbyint(x); }  // default rounding mode: to nearest even

void vrot_ref(float *x, int n) {  // vrot.hpp's order
  for (int b = 0; b < n; b += 32) {
    float *v = x + b;
    for (int hb = 1; hb < 32; hb <<= 1)
      for (int i = 0; i < 32; ++i)
        if (!(i & hb)) {
          const float a = v[i], c = v[i + hb];
          v[i] = a + c;
          v[i + hb] = a - c;
        }
    for (int i = 0; i < 32; ++i) v[i] *= kVRotNorm;
  }
}
void vrot_ref_d(double *x, int n) {  // the same transform in float64 (the reference's)
  const double nrm = 1.0 / std::sqrt(32.0);
  for (int b = 0; b < n; b += 32) {
    double *v = x + b;
    for (int hb = 1; hb < 32; hb <<= 1)
      for (int i = 0; i < 32; ++i)
        if (!(i & hb)) {
          const double a = v[i], c = v[i + hb];
          v[i] = a + c;
          v[i + hb] = a - c;
        }
    for (int i = 0; i < 32; ++i) v[i] *= nrm;
  }
}

// ---- deterministic data (no std:: distributions: their values differ between standard libraries) ----
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
  uint64_t next() {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return s * 0x2545F4914F6CDD1Dull;
  }
  double uni() { return (static_cast<double>(next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
  double gauss() { return std::sqrt(-2.0 * std::log(uni())) * std::cos(6.283185307179586 * uni()); }
};

enum class Kv { i8v4, i8v4h };
enum class Dist { gauss, peaky, massive };

struct Case {
  Kv kv = Kv::i8v4h;
  Dist dist = Dist::gauss;
  int p0 = 2000, M = 300;
  uint64_t seed = 1;
  uint64_t tree = 0;  // a draft tree's word (rows.hpp kSegTree: bit 0 | row j's parent in bits 4 j): rows = its rows
};

// rows.hpp's tree words, restated: the parent and depth of row j, its path word (the row at each depth, 4 bits a depth)
int tree_parent(uint64_t tw, int j) { return j == 0 ? -1 : (tw & 1) ? static_cast<int>((tw >> (4 * j)) & 15u) : j - 1; }
int tree_depth(uint64_t tw, int j) {
  int dd = 0;
  while (j > 0) j = tree_parent(tw, j), ++dd;
  return dd;
}
uint64_t tree_anc(uint64_t tw, int j) {
  uint64_t w = 0;
  for (int i = tree_depth(tw, j), x = j; i >= 0; --i, x = tree_parent(tw, x)) w |= static_cast<uint64_t>(x) << (4 * i);
  return w;
}

// One kv head on the card (hkv 1), one slot, its pages permuted in the pool.
struct Data {
  int M = 0, P = 0;
  std::vector<int> pos, pages;                    // rows' positions; logical page -> physical
  std::vector<uint16_t> q, gate;                  // [M][8][256] bf16 (q as prep writes it: not rotated for int8-v4(h))
  std::vector<int8_t> k;                          // [pages][64][256]
  std::vector<float> ks;                          // [pages][64]
  std::vector<uint8_t> v;                         // [pages][64][128]: dim 2j low nibble, 2j + 1 high
  std::vector<uint16_t> vs;                       // [pages][64][8] bf16
  std::vector<int32_t> sel, sel_n;                // [M][512], [M]
  bool vrot = false;
  uint64_t tw = 0;  // a tree step (one segment, rows = its rows at row slots pos[0] + j): attention at pos[0] + depth
};
// the position row r's attention sees: a tree row's virtual position, else its own
int vpos(const Data &d, int r) { return d.tw ? d.pos[0] + tree_depth(d.tw, r) : d.pos[r]; }

Data make_data(const Case &c) {
  Data d;
  d.M = c.M;
  d.vrot = c.kv == Kv::i8v4h;
  d.tw = c.tree;
  const int last = c.p0 + c.M - 1;
  d.P = last / kPage + 1;
  Rng rng(c.seed);
  d.pages.resize(d.P);
  for (int i = 0; i < d.P; ++i) d.pages[i] = i;
  for (int i = d.P - 1; i > 0; --i) std::swap(d.pages[i], d.pages[rng.next() % (i + 1)]);
  const int T = d.P * kPage;
  // the dense K / V rows (as norm_rope / the v projection leave them, bf16-rounded), then prep's quantizers
  std::vector<float> kf(static_cast<size_t>(T) * kD), vf(static_cast<size_t>(T) * kD);
  std::vector<float> dir(kD);
  for (auto &x : dir) x = static_cast<float>(rng.gauss());
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < kD; ++j) {
      double kk = rng.gauss(), vv = rng.gauss();
      if (c.dist == Dist::peaky) {
        // attention sinks and outlier dims: a few dims carry large K / V values, some tokens align with q's direction
        if (j < 4) kk = 6.0 + kk;                       // a bias every K shares (q's outlier dims meet it)
        if ((t % 97) == 3) kk += 1.5 * dir[j];          // tokens q attends to strongly
        if (j % 64 == 17) vv *= 12.0;                   // V outlier dims (one per 64)
      }
      if (c.dist == Dist::massive && j % 32 == 5) kk *= 0.05;  // K small where q is massive (bounded scores)
      kf[static_cast<size_t>(t) * kD + j] = bfr(static_cast<float>(kk));
      vf[static_cast<size_t>(t) * kD + j] = bfr(static_cast<float>(vv));
    }
  d.k.resize(static_cast<size_t>(T) * kD);
  d.ks.resize(T);
  d.v.resize(static_cast<size_t>(T) * kD / 2);
  d.vs.resize(static_cast<size_t>(T) * kNGrp);
  for (int lt = 0; lt < T; ++lt) {
    const int slot = d.pages[lt / kPage] * kPage + lt % kPage;  // (hkv 1)
    const float *kr = &kf[static_cast<size_t>(lt) * kD];
    float ka = 0.f;
    for (int j = 0; j < kD; ++j) ka = std::max(ka, std::fabs(kr[j]));
    const float inv = ka > 0.f ? 127.f / ka : 0.f;
    for (int j = 0; j < kD; ++j) {
      const float t = rint_f(kr[j] * inv);
      d.k[static_cast<size_t>(slot) * kD + j] = ka > 0.f ? static_cast<int8_t>(std::max(-127.f, std::min(127.f, t))) : 0;
    }
    d.ks[slot] = ka > 0.f ? ka / 127.f : 0.f;
    float vr[kD];
    std::memcpy(vr, &vf[static_cast<size_t>(lt) * kD], sizeof vr);
    if (d.vrot) vrot_ref(vr, kD);
    for (int g = 0; g < kNGrp; ++g) {
      float am = 0.f;
      for (int j = 0; j < kGrp; ++j) am = std::max(am, std::fabs(vr[g * kGrp + j]));
      const uint16_t sb = am > 0.f ? bf16_bits(am / 7.f) : 0;
      const float sf = bf16_val(sb), qi = sf > 0.f ? 1.f / sf : 0.f;
      d.vs[static_cast<size_t>(slot) * kNGrp + g] = sb;
      for (int j = 0; j < kGrp; j += 2) {
        auto enc = [&](float x) { const float t = rint_f(x * qi); return static_cast<int>(std::max(-7.f, std::min(7.f, t))); };
        const int c0 = enc(vr[g * kGrp + j]), c1 = enc(vr[g * kGrp + j + 1]);
        d.v[static_cast<size_t>(slot) * (kD / 2) + (g * kGrp + j) / 2] = static_cast<uint8_t>((c0 & 0xF) | ((c1 & 0xF) << 4));
      }
    }
  }
  d.pos.resize(c.M);
  d.q.resize(static_cast<size_t>(c.M) * kG * kD);
  d.gate.resize(d.q.size());
  d.sel.assign(static_cast<size_t>(c.M) * kTopBlocks, -1);
  d.sel_n.assign(c.M, 0);
  for (int r = 0; r < c.M; ++r) {
    const int p = c.p0 + r;
    d.pos[r] = p;
    for (int h = 0; h < kG; ++h)
      for (int j = 0; j < kD; ++j) {
        double qq = rng.gauss();
        if (c.dist == Dist::peaky) {
          if (j < 4) qq = 0.8 + 0.3 * qq;  // q's outlier dims against K's shared bias: large scores
          qq += 0.25 * dir[j];
        }
        if (c.dist == Dist::massive && j % 32 == 5) qq *= 64.0;  // a massive q dim per 32-dim group (per-head scales' worst case)
        d.q[(static_cast<size_t>(r) * kG + h) * kD + j] = bf16_bits(static_cast<float>(qq));
        d.gate[(static_cast<size_t>(r) * kG + h) * kD + j] = bf16_bits(static_cast<float>(rng.gauss()));
      }
    const int nblk = (vpos(d, r) + 1) / kCompress;
    if (nblk > kTopBlocks) {  // the selector's 512 blocks: a random ascending subset
      std::vector<int> b(nblk);
      for (int i = 0; i < nblk; ++i) b[i] = i;
      for (int i = 0; i < kTopBlocks; ++i) std::swap(b[i], b[i + rng.next() % (nblk - i)]);
      // a tree step: its last complete block (straddling the step's first position: the path's row slots) always selected
      if (c.tree && std::find(b.begin(), b.begin() + kTopBlocks, nblk - 1) == b.begin() + kTopBlocks) b[0] = nblk - 1;
      std::sort(b.begin(), b.begin() + kTopBlocks);
      for (int i = 0; i < kTopBlocks; ++i) d.sel[static_cast<size_t>(r) * kTopBlocks + i] = b[i];
      d.sel_n[r] = kTopBlocks;
    } else {
      d.sel_n[r] = nblk;
    }
  }
  return d;
}

// The row's token count and its lt-th token (the SIMD kernel's mapping, !SPLIT; a tree row's tokens from its virtual
// position, the path's tokens >= the step's first position at its ancestors' row slots)
struct RowToks { int nblk, nsel, ntok; bool every; };
RowToks row_toks(const Data &d, int r) {
  const int p = vpos(d, r), nblk = (p + 1) / kCompress;
  const bool every = nblk <= kTopBlocks;
  const int nsel = every ? nblk : d.sel_n[r];
  return {nblk, nsel, nsel * kCompress + (p + 1 - nblk * kCompress), every};
}
int tok_of(const Data &d, int r, const RowToks &rt, int lt) {
  const int tok = rt.every ? lt
                  : lt < rt.nsel * kCompress ? d.sel[static_cast<size_t>(r) * kTopBlocks + lt / kCompress] * kCompress + (lt % kCompress)
                                             : rt.nblk * kCompress + (lt - rt.nsel * kCompress);
  const int p0 = d.pos[0];
  return d.tw && tok >= p0 ? p0 + static_cast<int>((tree_anc(d.tw, r) >> (4 * (tok - p0))) & 15u) : tok;
}
int slot_of(const Data &d, int tok) { return d.pages[tok / kPage] * kPage + tok % kPage; }
int v_code(const Data &d, int slot, int j) {
  const uint8_t b = d.v[static_cast<size_t>(slot) * (kD / 2) + j / 2];
  const int n = (j & 1) ? (b >> 4) : (b & 15);
  return n >= 8 ? n - 16 : n;
}
float v_scale(const Data &d, int slot, int g) { return bf16_val(d.vs[static_cast<size_t>(slot) * kNGrp + g]); }

// ---- float64 reference: o / l per (row, q head) in the stored (rotated for int8-v4h) basis, then rotated back ----
struct Ref {
  std::vector<double> o;      // [M][8][256] attended (original basis)
  std::vector<double> score;  // [M][8][ntok max]: q.k / 16 (localisation)
};
Ref reference(const Data &d) {
  Ref R;
  R.o.assign(static_cast<size_t>(d.M) * kG * kD, 0.0);
  std::vector<double> sc, ov(kD);
  for (int r = 0; r < d.M; ++r) {
    const RowToks rt = row_toks(d, r);
    for (int h = 0; h < kG; ++h) {
      const uint16_t *qr = &d.q[(static_cast<size_t>(r) * kG + h) * kD];
      sc.assign(rt.ntok, 0.0);
      double mx = -INFINITY;
      for (int lt = 0; lt < rt.ntok; ++lt) {
        const int sl = slot_of(d, tok_of(d, r, rt, lt));
        double s = 0;
        for (int j = 0; j < kD; ++j) s += static_cast<double>(bf16_val(qr[j])) * d.k[static_cast<size_t>(sl) * kD + j];
        sc[lt] = s * d.ks[sl] / 16.0;
        mx = std::max(mx, sc[lt]);
      }
      double l = 0;
      std::fill(ov.begin(), ov.end(), 0.0);
      for (int lt = 0; lt < rt.ntok; ++lt) {
        const int sl = slot_of(d, tok_of(d, r, rt, lt));
        const double p = std::exp(sc[lt] - mx);
        l += p;
        for (int j = 0; j < kD; ++j) ov[j] += p * v_code(d, sl, j) * static_cast<double>(v_scale(d, sl, j / kGrp));
      }
      for (int j = 0; j < kD; ++j) ov[j] /= l;
      if (d.vrot) vrot_ref_d(ov.data(), kD);
      std::copy(ov.begin(), ov.end(), R.o.begin() + (static_cast<size_t>(r) * kG + h) * kD);
    }
  }
  return R;
}

// DPAS as an M x N tile: C[m][n] += sum_k A[m][k] B[k][n]; products exact, the K sum without intermediate rounding (the
// hardware's adder tree keeps more than fp32 between its stages; the fp32 result is one rounding of an exact or
// near-exact sum, so a double sum rounded once stands for it).
// bf16 operands: A [8][16] row-major, B VNNI (k / 2) * 32 + n * 2 + k % 2, C [8][16].
void dpas_bf16(float *C, const float *B, const float *A) {
  for (int m = 0; m < 8; ++m)
    for (int n = 0; n < 16; ++n) {
      double s = C[m * 16 + n];
      for (int k = 0; k < 16; ++k) s += static_cast<double>(A[m * 16 + k]) * B[(k / 2) * 32 + n * 2 + (k % 2)];
      C[m * 16 + n] = static_cast<float>(s);
    }
}
// s8 x s8: A [8][32] bytes row-major, B bytes VNNI dword (k / 4) * 16 + n, byte k % 4; C int32 exact
void dpas_s8(int32_t *C, const int8_t *B, const int8_t *A) {
  for (int m = 0; m < 8; ++m)
    for (int n = 0; n < 16; ++n) {
      int32_t s = C[m * 16 + n];
      for (int k = 0; k < 32; ++k) s += static_cast<int32_t>(A[m * 32 + k]) * B[((k / 4) * 16 + n) * 4 + (k % 4)];
      C[m * 16 + n] = s;
    }
}

// u8 x s4: A [8][32] bytes row-major (unsigned), B dwords (k / 8) * 16 + n holding 8 signed nibbles (k % 8 at bits 4 (k % 8)):
// the s4 operand's layout as qsa_pf.cpp's k4v4 scores use it (B dword = 8 consecutive K elements of a column)
void dpas_u8s4(int32_t *C, const uint32_t *B, const uint8_t *A) {
  for (int m = 0; m < 8; ++m)
    for (int n = 0; n < 16; ++n) {
      int32_t s = C[m * 16 + n];
      for (int k = 0; k < 32; ++k) {
        const uint32_t w = B[(k / 8) * 16 + n];
        const int32_t nib = static_cast<int32_t>(w << (28 - 4 * (k % 8))) >> 28;
        s += static_cast<int32_t>(A[m * 32 + k]) * nib;
      }
      C[m * 16 + n] = s;
    }
}
// the 8 x 8 nibble transpose of qsa_pf2.cpp's integer P V (three delta swaps): r[i] nibble j -> r[j] nibble i
void nib_transpose8(uint32_t *r) {
  for (int i = 0; i < 4; ++i) {
    const uint32_t t = ((r[i] >> 16) ^ r[i + 4]) & 0x0000FFFFu;
    r[i + 4] ^= t;
    r[i] ^= t << 16;
  }
  for (int i : {0, 1, 4, 5}) {
    const uint32_t t = ((r[i] >> 8) ^ r[i + 2]) & 0x00FF00FFu;
    r[i + 2] ^= t;
    r[i] ^= t << 8;
  }
  for (int i : {0, 2, 4, 6}) {
    const uint32_t t = ((r[i] >> 4) ^ r[i + 1]) & 0x0F0F0F0Fu;
    r[i + 1] ^= t;
    r[i] ^= t << 4;
  }
}
bool nib_transpose8_selftest() {
  Rng g(7);
  for (int it = 0; it < 1000; ++it) {
    uint32_t r[8], o[8] = {};
    for (auto &x : r) x = static_cast<uint32_t>(g.next());
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 8; ++j) o[j] |= ((r[i] >> (4 * j)) & 15u) << (4 * i);
    nib_transpose8(r);
    for (int j = 0; j < 8; ++j)
      if (r[j] != o[j]) return false;
  }
  return true;
}

// The partials: [M][tile groups][8][272] (o unnormalised in the stored basis | max, sum), as sc.part
struct Parts {
  int tpw;
  std::vector<float> p;
  float *at(int r, int tg, int h) { return &p[((static_cast<size_t>(r) * kTiles + tg) * kG + h) * kPartStride]; }
};

// ---- qsa.cpp attn<i8v4, 8, TPW> (kLines, !kChain): per tile the 16 items' 16-dim partial dots, their sum in dim-group
// order times 1 / 16 times the token's K scale; the tile's softmax; P x the V scale, bf16 hi / lo, DPAS ----
Parts emu_simd(const Data &d, int tpw) {
  Parts P{tpw, std::vector<float>(static_cast<size_t>(d.M) * kTiles * kG * kPartStride, 0.f)};
  for (int r = 0; r < d.M; ++r) {
    const RowToks rt = row_toks(d, r);
    const int ntg = ((rt.ntok + kTile - 1) / kTile + tpw - 1) / tpw;
    for (int tg = 0; tg < ntg; ++tg) {
      std::vector<float> o(kG * kD, 0.f);  // [head][dim] (16 items x 16 dims)
      float Mrun[kG], Lrun[kG];
      std::fill(Mrun, Mrun + kG, -INFINITY);
      std::fill(Lrun, Lrun + kG, 0.f);
      for (int tt = 0; tt < tpw; ++tt) {
        const int t0 = (tg * tpw + tt) * kTile;
        if (t0 >= rt.ntok) break;
        const int nt = std::min(kTile, rt.ntok - t0);
        int sl[kTile];
        for (int t = 0; t < kTile; ++t) sl[t] = slot_of(d, tok_of(d, r, rt, t0 + std::min(t, nt - 1)));
        // scores: per (sub, dim group dg) a DPAS of q's 16 dims (bf16) x the 16 tokens' int8 codes widened exactly
        float sv[kG][kTile];
        for (int sub = 0; sub < kTile / 16; ++sub) {
          float part[16][kG * 16];  // [dg][head][token]
          for (int dg = 0; dg < 16; ++dg) {
            float A[128], B[256], C[128] = {};
            for (int h = 0; h < kG; ++h)
              for (int j = 0; j < 16; ++j) A[h * 16 + j] = bf16_val(d.q[(static_cast<size_t>(r) * kG + h) * kD + dg * 16 + j]);
            for (int k = 0; k < 16; ++k)
              for (int n = 0; n < 16; ++n) B[(k / 2) * 32 + n * 2 + (k % 2)] = d.k[static_cast<size_t>(sl[sub * 16 + n]) * kD + dg * 16 + k];
            dpas_bf16(C, B, A);
            std::memcpy(part[dg], C, sizeof C);
          }
          for (int h = 0; h < kG; ++h)
            for (int tl = 0; tl < 16; ++tl) {
              float acc = 0.f;
              for (int dg = 0; dg < 16; ++dg) acc += part[dg][h * 16 + tl];
              sv[h][sub * 16 + tl] = acc * (1.f / 16.f) * d.ks[sl[sub * 16 + tl]];
            }
        }
        float pe[kG][kTile], al[kG];
        for (int h = 0; h < kG; ++h) {
          float mx = -INFINITY;
          for (int t = 0; t < nt; ++t) mx = std::max(mx, sv[h][t]);
          float l = 0.f;
          for (int t = 0; t < kTile; ++t) {
            pe[h][t] = t < nt ? std::exp(sv[h][t] - mx) : 0.f;
            l += pe[h][t];
          }
          if (tpw > 1) {
            const float Mn = Mrun[h] > mx ? Mrun[h] : mx;
            const float a = std::exp(Mrun[h] - Mn), be = std::exp(mx - Mn);
            for (int t = 0; t < kTile; ++t) pe[h][t] *= be;
            Lrun[h] = Lrun[h] * a + l * be;
            Mrun[h] = Mn;
            al[h] = a;
          } else {
            Mrun[h] = mx;
            Lrun[h] = l;
            al[h] = 1.f;
          }
        }
        if (tpw > 1)
          for (int h = 0; h < kG; ++h)
            for (int j = 0; j < kD; ++j) o[h * kD + j] *= al[h];
        for (int sub = 0; sub < kTile / 16; ++sub) {
          if (sub * 16 >= nt) break;
          for (int i = 0; i < 16; ++i) {  // item i: dims 16 i ..
            float B[256], Ah[128], Al[128], C[128];
            for (int t = 0; t < 16; ++t)
              for (int n = 0; n < 16; ++n) B[(t / 2) * 32 + n * 2 + (t % 2)] = static_cast<float>(v_code(d, sl[sub * 16 + t], i * 16 + n));
            for (int h = 0; h < kG; ++h)
              for (int t = 0; t < 16; ++t) {
                const float pw = pe[h][sub * 16 + t] * v_scale(d, sl[sub * 16 + t], i / 2);
                Ah[h * 16 + t] = bfr(pw);
                Al[h * 16 + t] = bfr(pw - Ah[h * 16 + t]);
              }
            for (int h = 0; h < kG; ++h)
              for (int n = 0; n < 16; ++n) C[h * 16 + n] = o[h * kD + i * 16 + n];
            dpas_bf16(C, B, Ah);
            dpas_bf16(C, B, Al);
            for (int h = 0; h < kG; ++h)
              for (int n = 0; n < 16; ++n) o[h * kD + i * 16 + n] = C[h * 16 + n];
          }
        }
      }
      for (int h = 0; h < kG; ++h) {
        float *pp = P.at(r, tg, h);
        std::copy(&o[h * kD], &o[h * kD] + kD, pp);
        pp[kD] = Mrun[h];
        pp[kD + 1] = Lrun[h];
      }
    }
  }
  return P;
}

// ---- qsa_pf.cpp attn_pf<false> transcribed: the arrays are the kernel's registers, the index arithmetic its selects ----
enum class QMode { int8, hilo, hilo2, hilo2h, q24, exact };
const char *qmode_name(QMode m) { return m == QMode::int8 ? "int8" : m == QMode::hilo ? "hilo" : m == QMode::hilo2 ? "hilo2" : m == QMode::hilo2h ? "hilo2h" : m == QMode::q24 ? "q24" : "exact"; }
bool q16(QMode m) { return m == QMode::hilo || m == QMode::hilo2 || m == QMode::hilo2h; }
struct XmxProbe {
  double score_max_abs = 0, score_max_rel = 0;  // the kernel's scores vs the reference's (pre-softmax, x 1 / 16 included)
};

Parts emu_xmx(const Data &d, QMode qm, XmxProbe *probe) {
  constexpr int kTPW = kPfTiles, kDQ = 4, kDims = kD / kDQ, kNT = kDims / 16, kKDw = kD / 4, kGDw = 8, kScDw = kNGrp / 2, kVDw = kDims / 8;
  constexpr int kTG = (kTiles + kTPW - 1) / kTPW;
  Parts P{kTPW, std::vector<float>(static_cast<size_t>(d.M) * kTiles * kG * kPartStride, 0.f)};
  // the cache as the kernel sees it: dwords
  const uint32_t *k32 = reinterpret_cast<const uint32_t *>(d.k.data());
  const uint32_t *v32 = reinterpret_cast<const uint32_t *>(d.v.data());
  const uint32_t *vs32 = reinterpret_cast<const uint32_t *>(d.vs.data());
  auto scale_of = [](uint32_t dw, int g) { return f_of((g & 1) ? (dw & 0xFFFF0000u) : (dw << 16)); };
  for (int r = 0; r < d.M; ++r) {
    const int p = d.pos[r], nblk = (p + 1) / kCompress;
    const bool every = nblk <= kTopBlocks;
    const int nsel = every ? nblk : d.sel_n[r];
    const int tail = p + 1 - nblk * kCompress;
    const int ntok = nsel * kCompress + tail;
    for (int tg = 0; tg < kTG; ++tg) {
      const int t_lo = tg * kTPW * kTile;
      if (t_lo >= ntok) continue;
      const int t_hi = ntok < t_lo + kTPW * kTile ? ntok : t_lo + kTPW * kTile;
      // q's A operands per mode: [group][head][32] codes (hilo: hi and lo), scales [head][group] (x 1 / 16)
      int8_t qa[kNGrp * kG * kGrp], qmd[kNGrp * kG * kGrp], ql[kNGrp * kG * kGrp];
      float qs[kG * kNGrp];
      for (int h = 0; h < kG; ++h) {
        float qf[kD];
        for (int j = 0; j < kD; ++j) qf[j] = bf16_val(d.q[(static_cast<size_t>(r) * kG + h) * kD + j]);
        float amh = 0.f;  // hilo2h: one scale per head (all 8 groups' sums chain in int32)
        for (int j = 0; j < kD; ++j) amh = std::max(amh, std::fabs(qf[j]));
        for (int g = 0; g < kNGrp; ++g) {
          float am = 0.f;
          for (int j = 0; j < kGrp; ++j) am = std::max(am, std::fabs(qf[g * kGrp + j]));
          if (qm == QMode::hilo2h) am = amh;
          float s = am > 1e-30f ? am / 127.f : 1.f;
          // hilo2: the smallest power of two >= am / 127 (its bits rounded up to the next exponent): 256 / s and the
          // codes' products exact, so q's elements down to about am / 128 are represented exactly
          if (qm == QMode::hilo2 || qm == QMode::hilo2h || qm == QMode::q24) s = f_of((u_of(s) + 0x007FFFFFu) & 0x7F800000u);
          for (int j = 0; j < kGrp; ++j) {
            int8_t hi = 0, lo = 0, md = 0;
            if (qm == QMode::q24) {  // qsa_pf.cpp as fixed: a 24-bit code, balanced base-256 digits
              const int32_t Q = static_cast<int32_t>(rint_f(qf[g * kGrp + j] * (65536.f / s)));
              const int32_t l = ((Q + 128) & 255) - 128, q1 = (Q - l) >> 8, m = ((q1 + 128) & 255) - 128;
              hi = static_cast<int8_t>((q1 - m) >> 8);
              md = static_cast<int8_t>(m);
              lo = static_cast<int8_t>(l);
            } else if (qm == QMode::int8) {
              hi = static_cast<int8_t>(static_cast<int32_t>(rint_f(qf[g * kGrp + j] * (1.f / s))));
            } else if (q16(qm)) {  // the fix: a 16-bit code q (256 / s), split hi * 256 + lo, lo in [-128, 127]
              const int32_t q16 = static_cast<int32_t>(rint_f(qf[g * kGrp + j] * (256.f / s)));
              const int32_t h8 = (q16 + 128) >> 8;
              hi = static_cast<int8_t>(h8);
              lo = static_cast<int8_t>(q16 - h8 * 256);
            }
            qa[(g * kG + h) * kGrp + j] = hi;
            ql[(g * kG + h) * kGrp + j] = lo;
            qmd[(g * kG + h) * kGrp + j] = md;
          }
          if (qm == QMode::q24) {
            qs[h * kNGrp + g] = s * (1.f / 1048576.f);
            continue;
          }
          qs[h * kNGrp + g] = (q16(qm) ? s * (1.f / 256.f) : s) * (1.f / 16.f);
        }
      }
      std::vector<float> o(kDQ * kNT * kG * 16, 0.f);  // per item dq: [dim tile][head][16 dims]
      float mrun[kG], lrun[kG];
      std::fill(mrun, mrun + kG, -INFINITY);
      std::fill(lrun, lrun + kG, 0.f);
      for (int t0 = t_lo; t0 < t_hi; t0 += 16) {
        int lt[16], tok[16], slot[16];
        bool dead[16];
        for (int L = 0; L < 16; ++L) {
          lt[L] = L + t0;
          dead[L] = lt[L] >= t_hi;
          if (dead[L]) lt[L] = t_hi - 1;
          if (every) {
            tok[L] = lt[L];
          } else {
            const int bi = lt[L] / kCompress;
            const int bc = bi >= nsel ? (nsel - 1 > 0 ? nsel - 1 : 0) : bi;
            const int sb = d.sel[static_cast<size_t>(r) * kTopBlocks + bc];
            tok[L] = bi >= nsel ? nblk * kCompress + (lt[L] - nsel * kCompress) : sb * kCompress + (lt[L] % kCompress);
          }
          const int pg = d.pages[tok[L] / kPage];
          slot[L] = (pg * 1 + 0) * kPage + (tok[L] % kPage);
        }
        // K codes [token][64 dwords], V scale dwords [j][token], K scale per token
        std::vector<uint32_t> kt(16 * kKDw), vsd(16 * kScDw);
        float kst[16];
        for (int t = 0; t < 16; ++t)
          for (int w = 0; w < kKDw; ++w) kt[t * kKDw + w] = k32[static_cast<size_t>(slot[t]) * kKDw + w];
        for (int j = 0; j < kScDw; ++j)
          for (int L = 0; L < 16; ++L) vsd[j * 16 + L] = vs32[static_cast<size_t>(slot[L]) * kScDw + j];
        for (int L = 0; L < 16; ++L) kst[L] = d.ks[slot[L]];
        // scores [head][token]
        float sc[kG * 16] = {};
        for (int g = 0; g < kNGrp; ++g) {
          uint32_t bd[kGDw * 16];
          for (int q4 = 0; q4 < kGDw; ++q4)
            for (int L = 0; L < 16; ++L) bd[q4 * 16 + L] = kt[L * kKDw + g * kGDw + q4];  // select<16, kKDw>(g kGDw + q4)
          int8_t b[512];
          std::memcpy(b, bd, 512);
          int32_t acc[128] = {};
          float af[128];
          if (qm == QMode::exact) {  // isolation: fp32 q against the same B operand (no int8 q)
            for (int m = 0; m < 8; ++m)
              for (int n = 0; n < 16; ++n) {
                double s = 0;
                for (int k = 0; k < 32; ++k)
                  s += static_cast<double>(bf16_val(d.q[(static_cast<size_t>(r) * kG + m) * kD + g * kGrp + k])) * b[((k / 4) * 16 + n) * 4 + (k % 4)];
                af[m * 16 + n] = static_cast<float>(s);
              }
          } else {
            dpas_s8(acc, b, &qa[g * 256]);
            if (q16(qm)) {  // acc = hi . k; then (acc << 8) + lo . k on the same B: exact in int32
              for (int i = 0; i < 128; ++i) acc[i] <<= 8;
              dpas_s8(acc, b, &ql[g * 256]);
            }
            for (int i = 0; i < 128; ++i) af[i] = static_cast<float>(acc[i]);
          }
          if (qm == QMode::q24) {  // (hi . k << 8) + mid . k, lo . k apart, the last step in fp32
            int32_t acl[128] = {};
            std::fill(acc, acc + 128, 0);
            dpas_s8(acc, b, &qa[g * 256]);
            for (int i = 0; i < 128; ++i) acc[i] <<= 8;
            dpas_s8(acc, b, &qmd[g * 256]);
            dpas_s8(acl, b, &ql[g * 256]);
            for (int i = 0; i < 128; ++i) af[i] = static_cast<float>(acc[i]) * 256.f + static_cast<float>(acl[i]);
          }
          for (int h = 0; h < kG; ++h) {
            const float qsc = qm == QMode::exact ? 1.f / 16.f : qs[h * kNGrp + g];
            for (int L = 0; L < 16; ++L) sc[h * 16 + L] += af[h * 16 + L] * (kst[L] * qsc);
          }
        }
        if (probe) {  // the kernel's scores vs float64 (live lanes)
          for (int h = 0; h < kG; ++h)
            for (int L = 0; L < 16; ++L) {
              if (dead[L]) continue;
              double s = 0;
              for (int j = 0; j < kD; ++j)
                s += static_cast<double>(bf16_val(d.q[(static_cast<size_t>(r) * kG + h) * kD + j])) * d.k[static_cast<size_t>(slot[L]) * kD + j];
              s = s * d.ks[slot[L]] / 16.0;
              const double e = std::fabs(sc[h * 16 + L] - s);
              probe->score_max_abs = std::max(probe->score_max_abs, e);
              probe->score_max_rel = std::max(probe->score_max_rel, e / std::max(std::fabs(s), 1.0));
            }
        }
        // online softmax per head
        float pe[kG * 16], al[kG];
        for (int h = 0; h < kG; ++h) {
          float sv[16], mx = -INFINITY;
          for (int L = 0; L < 16; ++L) {
            sv[L] = dead[L] ? -INFINITY : sc[h * 16 + L];
            mx = std::max(mx, sv[L]);
          }
          const float mo = mrun[h], lo = lrun[h], mn = mo > mx ? mo : mx;
          const float a0 = std::exp(mo - mn);
          float sum = 0.f;
          for (int L = 0; L < 16; ++L) {
            pe[h * 16 + L] = dead[L] ? 0.f : std::exp(sv[L] - mn);
            sum += pe[h * 16 + L];
          }
          al[h] = a0;
          lrun[h] = lo * a0 + sum;
          mrun[h] = mn;
        }
        for (int dq = 0; dq < kDQ; ++dq) {
          float *od = &o[static_cast<size_t>(dq) * kNT * kG * 16];
          for (int nt = 0; nt < kNT; ++nt)
            for (int h = 0; h < kG; ++h)
              for (int j = 0; j < 16; ++j) od[(nt * kG + h) * 16 + j] *= al[h];
          const int d0 = dq * kDims;
          std::vector<uint32_t> vt(16 * kVDw);
          for (int t = 0; t < 16; ++t)
            for (int w = 0; w < kVDw; ++w) vt[t * kVDw + w] = v32[(static_cast<size_t>(slot[t]) * (kD / 2) + d0 / 2) / 4 + w];
          for (int nt = 0; nt < kNT; ++nt) {
            const int g = (d0 + nt * 16) / kGrp;
            float vsg[16], pw[kG * 16], ph[kG * 16], pl[kG * 16], bv[256];
            for (int L = 0; L < 16; ++L) vsg[L] = scale_of(vsd[(g / 2) * 16 + L], g);
            for (int h = 0; h < kG; ++h)
              for (int L = 0; L < 16; ++L) pw[h * 16 + L] = pe[h * 16 + L] * vsg[L];
            for (int i = 0; i < kG * 16; ++i) {
              ph[i] = bfr(pw[i]);
              pl[i] = bfr(pw[i] - ph[i]);
            }
            for (int w = 0; w < 2; ++w) {
              int32_t di[16];
              for (int L = 0; L < 16; ++L) di[L] = static_cast<int32_t>(vt[L * kVDw + nt * 2 + w]);  // select<16, kVDw>(nt 2 + w)
              for (int j = 0; j < 8; ++j) {
                const int n = w * 8 + j;
                float vb[16];
                for (int L = 0; L < 16; ++L) vb[L] = bfr(static_cast<float>(static_cast<int32_t>(static_cast<uint32_t>(di[L]) << (28 - 4 * j)) >> 28));
                for (int i = 0; i < 8; ++i) {
                  bv[2 * n + 32 * i] = vb[2 * i];          // select<8, 32>(2 n) = vb.select<8, 2>(0)
                  bv[2 * n + 1 + 32 * i] = vb[2 * i + 1];  // select<8, 32>(2 n + 1) = vb.select<8, 2>(1)
                }
              }
            }
            float *ot = od + nt * 128;
            dpas_bf16(ot, bv, ph);
            dpas_bf16(ot, bv, pl);
          }
        }
      }
      for (int h = 0; h < kG; ++h) {
        float *pp = P.at(r, tg, h);
        for (int dq = 0; dq < kDQ; ++dq)
          for (int nt = 0; nt < kNT; ++nt)
            for (int j = 0; j < 16; ++j) pp[dq * kDims + nt * 16 + j] = o[(static_cast<size_t>(dq) * kNT * kG + nt * kG + h) * 16 + j];
        pp[kD] = mrun[h];
        pp[kD + 1] = lrun[h];
      }
    }
  }
  return P;
}

// ---- qsa_pf2.cpp transcribed: 64-token steps; item i scores tokens 16 i .. of the step (q as a 24-bit code per head,
// hi / mid / lo int8 on s8 x s8 DPAS chained over the dim groups), heads 2 i, 2 i + 1's softmax over the step, P V as
// qsa_pf.cpp's over the item's 64 dims ----
Parts emu_pf2(const Data &d, XmxProbe *probe, bool ipv = false) {
  constexpr int kDQ = 4, kDims = kD / kDQ, kNT = kDims / 16, kStep = 64, kKDw = kD / 4, kHalfDw = kKDw / 2, kVDw = kDims / 8, kScDw = kNGrp / 2;
  constexpr int kTG = (kTiles + kPfTiles - 1) / kPfTiles;
  Parts P{kPfTiles, std::vector<float>(static_cast<size_t>(d.M) * kTiles * kG * kPartStride, 0.f)};
  const uint32_t *k32 = reinterpret_cast<const uint32_t *>(d.k.data());
  const uint32_t *v32 = reinterpret_cast<const uint32_t *>(d.v.data());
  const uint32_t *vs32 = reinterpret_cast<const uint32_t *>(d.vs.data());
  auto scale_of = [](uint32_t dw, int g) { return f_of((g & 1) ? (dw & 0xFFFF0000u) : (dw << 16)); };
  for (int r = 0; r < d.M; ++r) {
    const int p = d.pos[r], nblk = (p + 1) / kCompress;
    const bool every = nblk <= kTopBlocks;
    const int nsel = every ? nblk : d.sel_n[r];
    const int ntok = nsel * kCompress + (p + 1 - nblk * kCompress);
    for (int tg = 0; tg < kTG; ++tg) {
      const int t_lo = tg * kPfTiles * kTile;
      if (t_lo >= ntok) continue;
      const int t_hi = std::min(ntok, t_lo + kPfTiles * kTile);
      auto slots_at = [&](int t0, int dq, int *slot) {  // the item's 16 tokens
        for (int L = 0; L < 16; ++L) {
          int lt = t0 + 16 * dq + L;
          if (lt >= t_hi) lt = t_hi - 1;
          int tok;
          if (every) {
            tok = lt;
          } else {
            const int bi = lt / kCompress;
            const int bc = bi >= nsel ? (nsel - 1 > 0 ? nsel - 1 : 0) : bi;
            const int sb = d.sel[static_cast<size_t>(r) * kTopBlocks + bc];
            tok = bi >= nsel ? nblk * kCompress + (lt - nsel * kCompress) : sb * kCompress + (lt % kCompress);
          }
          slot[L] = d.pages[tok / kPage] * kPage + tok % kPage;
        }
      };
      // prologue: q codes [part][group][head][32], q scales
      int8_t qc[3][kNGrp * kG * kGrp];
      float qsc[kG];
      for (int h = 0; h < kG; ++h) {
        float qf[kD], am = 0.f;
        for (int j = 0; j < kD; ++j) {
          qf[j] = bf16_val(d.q[(static_cast<size_t>(r) * kG + h) * kD + j]);
          am = std::max(am, std::fabs(qf[j]));
        }
        const float s0 = am > 1e-30f ? am / 127.f : 1.f;
        const float s = f_of((u_of(s0) + 0x007FFFFFu) & 0x7F800000u);
        for (int j = 0; j < kD; ++j) {
          const int32_t Q = static_cast<int32_t>(rint_f(qf[j] * (65536.f / s)));
          const int32_t lo = ((Q + 128) & 255) - 128, q1 = (Q - lo) >> 8, mid = ((q1 + 128) & 255) - 128, hi = (q1 - mid) >> 8;
          const int g = j / kGrp, e = j % kGrp;
          qc[0][(g * kG + h) * kGrp + e] = static_cast<int8_t>(hi);
          qc[1][(g * kG + h) * kGrp + e] = static_cast<int8_t>(mid);
          qc[2][(g * kG + h) * kGrp + e] = static_cast<int8_t>(lo);
        }
        qsc[h] = s * (1.f / 1048576.f);
      }
      int ts[kStep];  // the step's slots (SLM)
      std::vector<float> o(static_cast<size_t>(kDQ) * kNT * kG * 16, 0.f);
      float mrun[kG], lrun[kG];
      std::fill(mrun, mrun + kG, -INFINITY);
      std::fill(lrun, lrun + kG, 0.f);
      for (int t0 = t_lo; t0 < t_hi; t0 += kStep) {
        float S[kG][kStep], Pm[kG][kStep], AL[kG];
        // A
        for (int dq = 0; dq < kDQ; ++dq) {
          int slot[16];
          slots_at(t0, dq, slot);
          std::copy(slot, slot + 16, ts + 16 * dq);
          const int my0 = t0 + 16 * dq;
          for (int h = 0; h < kG; ++h)
            for (int L = 0; L < 16; ++L) S[h][16 * dq + L] = -INFINITY;
          if (my0 >= t_hi) continue;
          int32_t ah[128] = {}, amd[128] = {}, alo[128] = {};
          for (int hf = 0; hf < 2; ++hf) {
            std::vector<uint32_t> kt(16 * kHalfDw);
            for (int t = 0; t < 16; ++t)
              for (int w = 0; w < kHalfDw; ++w) kt[t * kHalfDw + w] = k32[static_cast<size_t>(slot[t]) * kKDw + hf * kHalfDw + w];
            for (int g4 = 0; g4 < 4; ++g4) {
              const int g = hf * 4 + g4;
              uint32_t bd[128];
              for (int q4 = 0; q4 < 8; ++q4)
                for (int L = 0; L < 16; ++L) bd[q4 * 16 + L] = kt[L * kHalfDw + g4 * 8 + q4];
              int8_t bb[512];
              std::memcpy(bb, bd, 512);
              dpas_s8(ah, bb, &qc[0][g * kG * kGrp]);
              dpas_s8(amd, bb, &qc[1][g * kG * kGrp]);
              dpas_s8(alo, bb, &qc[2][g * kG * kGrp]);
            }
          }
          for (int h = 0; h < kG; ++h)
            for (int L = 0; L < 16; ++L) {
              const int i = h * 16 + L;
              const int32_t hm = (ah[i] << 8) + amd[i];
              const float f = static_cast<float>(hm) * 256.f + static_cast<float>(alo[i]);
              const float v = f * (d.ks[slot[L]] * qsc[h]);
              if (my0 + L < t_hi) {
                S[h][16 * dq + L] = v;
                if (probe) {
                  double s = 0;
                  for (int j = 0; j < kD; ++j)
                    s += static_cast<double>(bf16_val(d.q[(static_cast<size_t>(r) * kG + h) * kD + j])) * d.k[static_cast<size_t>(slot[L]) * kD + j];
                  s = s * d.ks[slot[L]] / 16.0;
                  const double e = std::fabs(v - s);
                  probe->score_max_abs = std::max(probe->score_max_abs, e);
                  probe->score_max_rel = std::max(probe->score_max_rel, e / std::max(std::fabs(s), 1.0));
                }
              }
            }
        }
        // B
        for (int h = 0; h < kG; ++h) {
          float mx = -INFINITY;
          for (int t = 0; t < kStep; ++t) mx = std::max(mx, S[h][t]);
          const float mn = mrun[h] > mx ? mrun[h] : mx;
          const float a0 = std::exp(mrun[h] - mn);
          float sum = 0.f;
          for (int t = 0; t < kStep; ++t) {
            Pm[h][t] = std::exp(S[h][t] - mn);
            sum += Pm[h][t];
          }
          lrun[h] = lrun[h] * a0 + sum;
          mrun[h] = mn;
          AL[h] = a0;
        }
        // C
        for (int dq = 0; dq < kDQ; ++dq) {
          float *od = &o[static_cast<size_t>(dq) * kNT * kG * 16];
          for (int nt = 0; nt < kNT; ++nt)
            for (int h = 0; h < kG; ++h)
              for (int j = 0; j < 16; ++j) od[(nt * kG + h) * 16 + j] *= AL[h];
          const int d0 = dq * kDims;
          if (ipv) {
            // XEN_QSA_PF_XMX=3: P V on u8 x s4 DPAS, 32 tokens a call. P' = p x the token's V scale (fp32) per (head, group of
            // 32 dims) as a 24-bit unsigned code against S = the smallest power of two >= the 32 tokens' largest P' of the
            // head (Q = min(rne(P' 2^24 / S), 2^24 - 1), bytes hi | mid | lo); V's int4 codes as they lie, 8 tokens' nibbles
            // of a dim per dword (an 8 x 8 nibble transpose); (hi . v << 8) + mid . v exact in int32 (< 2^25), lo . v apart,
            // o += (fp32(hm) 256 + fp32(lo)) x S / 2^24. (A 16-bit code: 1.2-3.8 % of outputs off the decode path's bf16.)
            for (int c = 0; c < 2; ++c) {
              if (t0 + 32 * c >= t_hi) break;
              const int *sl = ts + 32 * c;
              uint32_t vsd[32], vt[32 * kVDw];
              for (int L = 0; L < 32; ++L) vsd[L] = vs32[static_cast<size_t>(sl[L]) * kScDw + dq];
              for (int t = 0; t < 32; ++t)
                for (int w = 0; w < kVDw; ++w) vt[t * kVDw + w] = v32[(static_cast<size_t>(sl[t]) * (kD / 2) + d0 / 2) / 4 + w];
              uint32_t tr[4][kVDw][8];  // [8-token group][dword w][dim j of the dword]: the 8 tokens' nibbles
              for (int tq = 0; tq < 4; ++tq)
                for (int w = 0; w < kVDw; ++w) {
                  uint32_t r8[8];
                  for (int i = 0; i < 8; ++i) r8[i] = vt[(8 * tq + i) * kVDw + w];
                  nib_transpose8(r8);
                  for (int j = 0; j < 8; ++j) tr[tq][w][j] = r8[j];
                }
              for (int gg = 0; gg < 2; ++gg) {
                const int g = 2 * dq + gg;
                uint8_t ah[kG * 32], am8[kG * 32], al8[kG * 32];
                float sh[kG];
                for (int h = 0; h < kG; ++h) {
                  float pw[32], mx = 0.f;
                  for (int L = 0; L < 32; ++L) {
                    pw[L] = Pm[h][32 * c + L] * scale_of(vsd[L], g);
                    mx = std::max(mx, pw[L]);
                  }
                  // (the kernel's: a power of two >= 2^-100, so 2^24 / S stays finite next to denormal P)
                  const float S = std::max(f_of((u_of(mx) + 0x007FFFFFu) & 0x7F800000u), f_of(27u << 23));
                  for (int L = 0; L < 32; ++L) {
                    const int32_t Q = std::min(static_cast<int32_t>(rint_f(pw[L] * (16777216.f / S))), 16777215);
                    ah[h * 32 + L] = static_cast<uint8_t>(Q >> 16);
                    am8[h * 32 + L] = static_cast<uint8_t>((Q >> 8) & 255);
                    al8[h * 32 + L] = static_cast<uint8_t>(Q & 255);
                  }
                  sh[h] = S * (1.f / 16777216.f);
                }
                for (int tt = 0; tt < 2; ++tt) {
                  const int nt = gg * 2 + tt, base = 4 * gg + 2 * tt;
                  uint32_t B[64];
                  for (int tq = 0; tq < 4; ++tq)
                    for (int n = 0; n < 16; ++n) B[tq * 16 + n] = tr[tq][base + n / 8][n % 8];
                  int32_t acc[128] = {}, acl[128] = {};
                  dpas_u8s4(acc, B, ah);
                  for (int i = 0; i < 128; ++i) acc[i] <<= 8;
                  dpas_u8s4(acc, B, am8);
                  dpas_u8s4(acl, B, al8);
                  float *ot = od + nt * 128;
                  for (int h = 0; h < kG; ++h)
                    for (int n = 0; n < 16; ++n) {
                      const float f = static_cast<float>(acc[h * 16 + n]) * 256.f + static_cast<float>(acl[h * 16 + n]);
                      ot[h * 16 + n] += f * sh[h];
                    }
                }
              }
            }
            continue;
          }
          for (int u = 0; u < kDQ; ++u) {
            if (t0 + 16 * u >= t_hi) break;
            const int *sl = ts + 16 * u;
            uint32_t vsd[16], vt[16 * kVDw];
            for (int L = 0; L < 16; ++L) vsd[L] = vs32[static_cast<size_t>(sl[L]) * kScDw + dq];
            for (int t = 0; t < 16; ++t)
              for (int w = 0; w < kVDw; ++w) vt[t * kVDw + w] = v32[(static_cast<size_t>(sl[t]) * (kD / 2) + d0 / 2) / 4 + w];
            for (int nt = 0; nt < kNT; ++nt) {
              const int g = (d0 + nt * 16) / kGrp;
              float pw[kG * 16], ph[kG * 16], pl[kG * 16], bv[256];
              for (int h = 0; h < kG; ++h)
                for (int L = 0; L < 16; ++L) pw[h * 16 + L] = Pm[h][16 * u + L] * scale_of(vsd[L], g);
              for (int i = 0; i < kG * 16; ++i) {
                ph[i] = bfr(pw[i]);
                pl[i] = bfr(pw[i] - ph[i]);
              }
              for (int w = 0; w < 2; ++w)
                for (int j = 0; j < 8; ++j) {
                  const int n = w * 8 + j;
                  for (int L = 0; L < 16; ++L) {
                    const int32_t di = static_cast<int32_t>(vt[L * kVDw + nt * 2 + w]);
                    bv[(L / 2) * 32 + 2 * n + (L % 2)] = static_cast<float>(static_cast<int32_t>(static_cast<uint32_t>(di) << (28 - 4 * j)) >> 28);
                  }
                }
              float *ot = od + nt * 128;
              dpas_bf16(ot, bv, ph);
              dpas_bf16(ot, bv, pl);
            }
          }
        }
      }
      for (int h = 0; h < kG; ++h) {
        float *pp = P.at(r, tg, h);
        for (int dq = 0; dq < kDQ; ++dq)
          for (int nt = 0; nt < kNT; ++nt)
            for (int j = 0; j < 16; ++j) pp[dq * kDims + nt * 16 + j] = o[(static_cast<size_t>(dq) * kNT * kG + nt * kG + h) * 16 + j];
        pp[kD] = mrun[h];
        pp[kD + 1] = lrun[h];
      }
    }
  }
  return P;
}

// ---- merge_kv: LSE over the partials in 8-partial rounds, o / l rotated back, bf16, the bf16 gate ----
struct Out {
  std::vector<float> a;        // [M][8][256] o / l in the original basis (fp32, before bf16)
  std::vector<uint16_t> attn;  // [M][8][256] the o_proj input (bf16(a) x bf16 sigmoid, bf16)
};
Out merge(const Data &d, Parts &P) {
  Out O{std::vector<float>(static_cast<size_t>(d.M) * kG * kD), std::vector<uint16_t>(static_cast<size_t>(d.M) * kG * kD)};
  for (int r = 0; r < d.M; ++r) {
    const RowToks rt = row_toks(d, r);
    const int nt = ((rt.ntok + kTile - 1) / kTile + P.tpw - 1) / P.tpw;
    for (int h = 0; h < kG; ++h) {
      float M = -INFINITY;
      for (int t = 0; t < nt; ++t) M = std::max(M, P.at(r, t, h)[kD]);
      float a[kD];
      float L = 0.f;
      std::vector<float> Ov(kD, 0.f);
      for (int t0 = 0; t0 < nt; t0 += 8)
        for (int j = 0; j < 8; ++j) {
          if (t0 + j >= nt) continue;  // (weight 0 exactly)
          const float *pp = P.at(r, t0 + j, h);
          const float e = std::exp(pp[kD] - M);
          L += pp[kD + 1] * e;
          for (int dd = 0; dd < kD; ++dd) Ov[dd] += pp[dd] * e;
        }
      for (int dd = 0; dd < kD; ++dd) a[dd] = Ov[dd] / L;
      if (d.vrot) vrot_ref(a, kD);
      for (int dd = 0; dd < kD; ++dd) {
        const size_t i = (static_cast<size_t>(r) * kG + h) * kD + dd;
        O.a[i] = a[dd];
        const float gt = bf16_val(d.gate[i]);
        const float sg = bfr(1.f / (1.f + std::exp(-gt)));
        O.attn[i] = bf16_bits(bfr(a[dd]) * sg);
      }
    }
  }
  return O;
}

// ---- comparisons ----
struct Cmp {  // test_qsa.cpp's BoundCmp over rows of `len`
  double scaled = 0;
  size_t off = 0, n = 0;
  void add_row(const float *dev, const double *ref, int len) {
    double ss = 0;
    for (int i = 0; i < len; ++i) ss += ref[i] * ref[i];
    const double rms = std::sqrt(ss / len);
    for (int i = 0; i < len; ++i) {
      ++n;
      off += dev[i] != bfr(static_cast<float>(ref[i]));
      scaled = std::max(scaled, std::fabs(dev[i] - ref[i]) / std::max({std::fabs(ref[i]), rms, 1e-30}));
    }
  }
  bool ok(double bound, double frac) const { return scaled <= bound && off <= frac * n; }
  std::string text() const {
    char b[160];
    std::snprintf(b, sizeof b, "worst %.2e, %zu / %zu differ (%.2f %%)", scaled, off, n, 100.0 * off / std::max<size_t>(1, n));
    return b;
  }
};
// o_proj input of one path against another's (test_qsa: rows of hq x 256)
Cmp cmp_attn(const Out &dev, const Out &ref) {
  Cmp c;
  const size_t K = static_cast<size_t>(kG) * kD;
  std::vector<float> a(K);
  std::vector<double> b(K);
  for (size_t r = 0; r < dev.attn.size() / K; ++r) {
    for (size_t j = 0; j < K; ++j) {
      a[j] = bf16_val(dev.attn[r * K + j]);
      b[j] = bf16_val(ref.attn[r * K + j]);
    }
    c.add_row(a.data(), b.data(), static_cast<int>(K));
  }
  return c;
}
// the o_proj input against the float64 reference's (its o / l, bf16, gated the device's way in double)
Cmp cmp_attn_ref(const Data &d, const Out &dev, const Ref &R) {
  Cmp c;
  const size_t K = static_cast<size_t>(kG) * kD;
  std::vector<float> a(K);
  std::vector<double> b(K);
  for (int r = 0; r < d.M; ++r) {
    for (size_t j = 0; j < K; ++j) {
      const size_t i = r * K + j;
      a[j] = bf16_val(dev.attn[i]);
      const double sg = 1.0 / (1.0 + std::exp(-static_cast<double>(bf16_val(d.gate[i]))));
      b[j] = R.o[i] * sg;
    }
    c.add_row(a.data(), b.data(), static_cast<int>(K));
  }
  return c;
}
// localisation: the fp32 o / l against float64 by q head, by 32-dim group and by the row's tile groups
void localise(const Data &d, const Out &dev, const Ref &R, const char *tag) {
  double by_head[kG] = {}, by_grp[kNGrp] = {}, by_ntg[6] = {};
  double sum_sq = 0, sum_ref = 0;
  for (int r = 0; r < d.M; ++r) {
    const RowToks rt = row_toks(d, r);
    const int ntg = std::min(5, ((rt.ntok + kTile - 1) / kTile + kPfTiles - 1) / kPfTiles);
    for (int h = 0; h < kG; ++h) {
      const size_t b = (static_cast<size_t>(r) * kG + h) * kD;
      double ss = 0;
      for (int j = 0; j < kD; ++j) ss += R.o[b + j] * R.o[b + j];
      const double rms = std::sqrt(ss / kD);
      for (int j = 0; j < kD; ++j) {
        const double e = std::fabs(dev.a[b + j] - R.o[b + j]) / std::max(rms, 1e-30);
        by_head[h] = std::max(by_head[h], e);
        by_grp[j / kGrp] = std::max(by_grp[j / kGrp], e);
        by_ntg[ntg] = std::max(by_ntg[ntg], e);
        sum_sq += (dev.a[b + j] - R.o[b + j]) * (dev.a[b + j] - R.o[b + j]);
        sum_ref += R.o[b + j] * R.o[b + j];
      }
    }
  }
  std::printf("    %-6s o/l vs f64 (|err| / row-head rms): rel rms %.2e | by head", tag, std::sqrt(sum_sq / sum_ref));
  for (double x : by_head) std::printf(" %.1e", x);
  std::printf(" | by 32-dim group");
  for (double x : by_grp) std::printf(" %.1e", x);
  std::printf(" | by tile groups (1..5)");
  for (int i = 1; i <= 5; ++i) std::printf(" %.1e", by_ntg[i]);
  std::printf("\n");
}

const char *kv_name(Kv kv) { return kv == Kv::i8v4 ? "int8-v4" : "int8-v4h"; }

// ================= XRV fixtures (qsa.attention.g8): make / cpu / compare =================
// A fixture is a directory of little-endian tensors and manifest.json (XRV schema v2's fields; kernel
// qsa.attention.g8): one card's kv head at TP2 (8 q heads), rows at consecutive positions of one slot, the selection, the
// cache in its int8-v4 / int8-v4h layout, and expected_output: the float64 reference's o / l rounded as production does
// (bf16 o / l, the bf16 sigmoid of the bf16 gate, their bf16 product), the o_proj input.

struct Sha256 {
  uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint64_t len = 0;
  uint8_t buf[64];
  size_t nb = 0;
  static uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void block(const uint8_t *p) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu,
        0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau,
        0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u,
        0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) | (uint32_t(p[4 * i + 2]) << 8) | p[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3), s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t t1 = hh + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
      const uint32_t t2 = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  void add(const void *data, size_t n) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    len += n;
    while (n--) {
      buf[nb++] = *p++;
      if (nb == 64) { block(buf); nb = 0; }
    }
  }
  std::string hex() {
    const uint64_t bits = len * 8;
    const uint8_t one = 0x80, zero = 0;
    add(&one, 1);
    while (nb != 56) add(&zero, 1);
    uint8_t lb[8];
    for (int i = 0; i < 8; ++i) lb[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
    add(lb, 8);
    char s[65];
    for (int i = 0; i < 8; ++i) std::snprintf(s + 8 * i, 9, "%08x", h[i]);
    return s;
  }
};

std::vector<uint8_t> read_file(const std::string &p) {
  std::vector<uint8_t> v;
  FILE *f = std::fopen(p.c_str(), "rb");
  if (!f) return v;
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  v.resize(n > 0 ? static_cast<size_t>(n) : 0);
  if (n > 0 && std::fread(v.data(), 1, v.size(), f) != v.size()) v.clear();
  std::fclose(f);
  return v;
}
bool write_file(const std::string &p, const void *data, size_t n) {
  FILE *f = std::fopen(p.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(data, 1, n, f) == n;
  return std::fclose(f) == 0 && ok;
}
template <typename T>
std::vector<T> as_vec(const std::vector<uint8_t> &b) {
  std::vector<T> v(b.size() / sizeof(T));
  if (!v.empty()) std::memcpy(v.data(), b.data(), v.size() * sizeof(T));
  return v;
}

// the golden: production's rounding of the float64 o / l (merge_kv: bf16(o / l) x bf16(sigmoid(bf16 gate)), bf16)
std::vector<uint16_t> golden(const Data &d, const Ref &R) {
  std::vector<uint16_t> g(R.o.size());
  for (size_t i = 0; i < g.size(); ++i) {
    const double gt = bf16_val(d.gate[i]);
    const float sg = bfr(static_cast<float>(1.0 / (1.0 + std::exp(-gt))));
    g[i] = bf16_bits(bfr(static_cast<float>(R.o[i])) * sg);
  }
  return g;
}
// output bits against the golden's: scaled error per (row, head) rms, bitwise mismatches
struct GoldCmp {
  double scaled = 0;
  size_t mism = 0, n = 0;
  int wr = -1, wh = -1, wd = -1;
  void run(const std::vector<uint16_t> &dev, const std::vector<uint16_t> &gold) {
    const size_t rows_heads = gold.size() / kD;
    for (size_t rh = 0; rh < rows_heads; ++rh) {
      double ss = 0;
      for (int j = 0; j < kD; ++j) ss += double(bf16_val(gold[rh * kD + j])) * bf16_val(gold[rh * kD + j]);
      const double rms = std::sqrt(ss / kD);
      for (int j = 0; j < kD; ++j) {
        const size_t i = rh * kD + j;
        ++n;
        mism += dev[i] != gold[i];
        const double e = bf16_val(gold[i]), a = bf16_val(dev[i]);
        const double se = std::isfinite(a) ? std::fabs(a - e) / std::max({std::fabs(e), rms, 1e-30}) : INFINITY;
        if (!(se <= scaled)) { scaled = se; wr = static_cast<int>(rh / kG); wh = static_cast<int>(rh % kG); wd = j; }
      }
    }
  }
};
// the fixtures' tolerance: test_qsa's scaled bound and XRV's K8V4 mismatch bound (0.5 %; the SIMD paths measure <= 0.22 % on
// the committed fixtures, printed by `cpu`)
constexpr double kTolScaled = 1.0 / 64, kTolMismatch = 0.005;

struct TensorDesc { const char *name, *file, *dtype; std::vector<int> shape; const void *data; size_t bytes; };

int make_fixture(const std::string &dir, const std::string &id, const Case &c, const char *dist_name) {
  const Data d = make_data(c);
  const Ref R = reference(d);
  const std::vector<uint16_t> gold = golden(d, R);
  const int M = d.M, P = d.P;
  std::vector<TensorDesc> ts = {
      {"query", "query.u16le", "uint16", {M, kG, kD}, d.q.data(), d.q.size() * 2},
      {"gate", "gate.u16le", "uint16", {M, kG, kD}, d.gate.data(), d.gate.size() * 2},
      {"positions", "positions.i32le", "int32", {M}, d.pos.data(), d.pos.size() * 4},
      {"page_table", "page_table.i32le", "int32", {P}, d.pages.data(), d.pages.size() * 4},
      {"keys", "keys.i8", "int8", {P, 1, kPage, kD}, d.k.data(), d.k.size()},
      {"key_scales", "key_scales.f32le", "float32", {P, 1, kPage}, d.ks.data(), d.ks.size() * 4},
      {"values", "values.u8", "uint8", {P, 1, kPage, kD / 2}, d.v.data(), d.v.size()},
      {"value_scales", "value_scales.u16le", "uint16", {P, 1, kPage, kNGrp}, d.vs.data(), d.vs.size() * 2},
      {"selected_ids", "selected_ids.i32le", "int32", {M, kTopBlocks}, d.sel.data(), d.sel.size() * 4},
      {"selected_counts", "selected_counts.i32le", "int32", {M}, d.sel_n.data(), d.sel_n.size() * 4},
      {"expected_output", "expected_output.u16le", "uint16", {M, kG, kD}, gold.data(), gold.size() * 2}};
  std::string tj;
  for (size_t i = 0; i < ts.size(); ++i) {
    const TensorDesc &t = ts[i];
    if (!write_file(dir + "/" + t.file, t.data, t.bytes)) { std::fprintf(stderr, "cannot write %s/%s\n", dir.c_str(), t.file); return 1; }
    Sha256 h;
    h.add(t.data, t.bytes);
    std::string shape;
    for (size_t k = 0; k < t.shape.size(); ++k) shape += (k ? ", " : "") + std::to_string(t.shape[k]);
    char b[512];
    std::snprintf(b, sizeof b, "    \"%s\": {\"file\": \"%s\", \"dtype\": \"%s\", \"shape\": [%s], \"byte_order\": \"little\", \"size_bytes\": %zu, \"sha256\": \"%s\"}%s\n",
                  t.name, t.file, t.dtype, shape.c_str(), t.bytes, h.hex().c_str(), i + 1 < ts.size() ? "," : "");
    tj += b;
  }
  const bool rot = c.kv == Kv::i8v4h;
  char m[4096];
  std::snprintf(m, sizeof m,
                "{\n  \"schema\": \"org.xenithium.xrv.fixture\",\n  \"schema_version\": 2,\n  \"fixture_id\": \"%s\",\n"
                "  \"kernel\": {\"id\": \"qsa.attention.g8\", \"version\": 1, \"implementation\": \"xenithium::kernels::xrv::qsa_attention\"},\n"
                "  \"operation\": {\"rows\": %d, \"first_position\": %d, \"q_heads\": 16, \"kv_heads\": 2, \"cards\": 2, \"local_q_heads\": 8, \"local_kv_heads\": 1, \"pool_pages\": %d, \"slots\": 1, \"tree_word_hex\": \"%llx\"},\n"
                "  \"tp\": {\"rank\": 0, \"size\": 2},\n"
                "  \"quantization\": {\"kv\": \"%s\", \"key_scale\": \"float32-per-token\", \"value_scale\": \"bf16-per-32-dims\", \"value_rotation\": \"%s\"},\n"
                "  \"position\": {\"causal\": true, \"tokens_per_block\": 4, \"page_size\": 64, \"top_blocks\": 512, \"rows\": \"consecutive positions from first_position, slot 0, the page table maps its logical pages\"},\n"
                "  \"masks\": [],\n  \"mutable_state\": [],\n"
                "  \"model_fingerprint\": {\"model\": \"none (synthetic)\", \"shape\": \"Qwen4-35B-A3B QSA: 16 q / 2 kv heads, head dim 256\"},\n"
                "  \"runtime_fingerprint\": {\"generator\": \"tools/xrv/qsa_pf_emu.cpp make\"},\n"
                "  \"reference\": {\"independent\": true, \"source\": \"float64 softmax attention over the dequantised cache (qsa_pf_emu reference()), rotated back per 32-dim block for int8-v4h, then production rounding: bf16(o / l) x bf16(sigmoid(bf16 gate)), bf16\", "
                "\"tolerance\": {\"scaled_error_max\": %.10g, \"bf16_mismatch_fraction_max\": %.10g}},\n"
                "  \"provenance\": {\"origin\": \"synthetic\", \"distribution\": \"%s\", \"seed\": %llu},\n"
                "  \"tensors\": {\n",
                id.c_str(), M, c.p0, P, static_cast<unsigned long long>(c.tree), kv_name(c.kv), rot ? "hadamard-32 per 32-dim block (vrot.hpp)" : "none", kTolScaled, kTolMismatch, dist_name,
                static_cast<unsigned long long>(c.seed));
  const std::string man = std::string(m) + tj + "  }\n}\n";
  if (!write_file(dir + "/manifest.json", man.data(), man.size())) return 1;
  std::printf("fixture %s: %d rows at %d, %d pages, %s\n", dir.c_str(), M, c.p0, P, kv_name(c.kv));
  return 0;
}

// a manifest's integer / string field (the first occurrence after `after`)
long long json_int(const std::string &s, const std::string &key, size_t after = 0) {
  const size_t k = s.find("\"" + key + "\":", after);
  return k == std::string::npos ? -1 : std::atoll(s.c_str() + k + key.size() + 3);
}
std::string json_str(const std::string &s, const std::string &key, size_t after = 0) {
  size_t k = s.find("\"" + key + "\": \"", after);
  if (k == std::string::npos) return "";
  k += key.size() + 5;
  return s.substr(k, s.find('"', k) - k);
}

struct Fixture {
  Data d;
  std::vector<uint16_t> gold;
  std::string kv;
};
bool load_fixture(const std::string &dir, Fixture &F) {
  const std::vector<uint8_t> mb = read_file(dir + "/manifest.json");
  const std::string man(mb.begin(), mb.end());
  if (man.find("\"qsa.attention.g8\"") == std::string::npos) { std::fprintf(stderr, "%s: not a qsa.attention.g8 fixture\n", dir.c_str()); return false; }
  const std::vector<std::string> names = {"query", "gate", "positions", "page_table", "keys", "key_scales", "values", "value_scales", "selected_ids", "selected_counts", "expected_output"};
  std::vector<std::vector<uint8_t>> b;
  const size_t tpos = man.find("\"tensors\"");
  for (const std::string &n : names) {
    const size_t at = man.find("\"" + n + "\": {", tpos);
    const std::string file = json_str(man, "file", at), sha = json_str(man, "sha256", at);
    if (at == std::string::npos || file.empty() || file.find('/') != std::string::npos || file.find('\\') != std::string::npos) { std::fprintf(stderr, "tensor %s: bad entry\n", n.c_str()); return false; }
    b.push_back(read_file(dir + "/" + file));
    Sha256 h;
    h.add(b.back().data(), b.back().size());
    if (h.hex() != sha || static_cast<long long>(b.back().size()) != json_int(man, "size_bytes", at)) { std::fprintf(stderr, "tensor %s: size / SHA-256 mismatch\n", n.c_str()); return false; }
  }
  Data &d = F.d;
  d.M = static_cast<int>(json_int(man, "rows"));
  d.P = static_cast<int>(json_int(man, "pool_pages"));
  F.kv = json_str(man, "kv", man.find("\"quantization\""));
  d.vrot = F.kv == "int8-v4h";
  d.tw = std::strtoull(json_str(man, "tree_word_hex").c_str(), nullptr, 16);
  d.q = as_vec<uint16_t>(b[0]); d.gate = as_vec<uint16_t>(b[1]); d.pos = as_vec<int>(b[2]); d.pages = as_vec<int>(b[3]);
  d.k = as_vec<int8_t>(b[4]); d.ks = as_vec<float>(b[5]); d.v = as_vec<uint8_t>(b[6]); d.vs = as_vec<uint16_t>(b[7]);
  d.sel = as_vec<int32_t>(b[8]); d.sel_n = as_vec<int32_t>(b[9]); F.gold = as_vec<uint16_t>(b[10]);
  const size_t M = d.M, T = static_cast<size_t>(d.P) * kPage;
  if (d.M < 1 || d.P < 1 || (F.kv != "int8-v4" && F.kv != "int8-v4h") || d.q.size() != M * kG * kD || d.gate.size() != d.q.size() || d.pos.size() != M ||
      d.pages.size() != static_cast<size_t>(d.P) || d.k.size() != T * kD || d.ks.size() != T || d.v.size() != T * kD / 2 || d.vs.size() != T * kNGrp ||
      d.sel.size() != M * kTopBlocks || d.sel_n.size() != M || F.gold.size() != d.q.size()) { std::fprintf(stderr, "%s: tensor shapes disagree with the manifest\n", dir.c_str()); return false; }
  for (int r = 0; r < d.M; ++r) {
    const int p = d.pos[r], nblk = (vpos(d, r) + 1) / kCompress;
    if ((d.tw && (d.M > 16 || ((d.tw & 1) && r > 0 && tree_parent(d.tw, r) >= r))) || p != d.pos[0] + r || p < 0 || p / kPage >= d.P || d.sel_n[r] != std::min(nblk, kTopBlocks)) { std::fprintf(stderr, "row %d: position / count invalid\n", r); return false; }
    for (int i = 0; i < d.sel_n[r] && nblk > kTopBlocks; ++i) {
      const int s = d.sel[static_cast<size_t>(r) * kTopBlocks + i];
      if (s < 0 || s >= nblk || (i && s <= d.sel[static_cast<size_t>(r) * kTopBlocks + i - 1])) { std::fprintf(stderr, "row %d: selection not ascending / in range\n", r); return false; }
    }
  }
  for (int pg : d.pages) if (pg < 0 || pg >= d.P) { std::fprintf(stderr, "page table out of range\n"); return false; }
  return true;
}

int cmd_cpu(const std::string &dir) {
  Fixture F;
  if (!load_fixture(dir, F)) return 1;
  const Data &d = F.d;
  const Ref R = reference(d);
  if (golden(d, R) != F.gold) { std::printf("FAIL %s: the independent golden does not reproduce (a refresh needs review)\n", dir.c_str()); return 1; }
  std::printf("%s: %s, %d rows at %d%s; golden reproduced\n", dir.c_str(), F.kv.c_str(), d.M, d.pos[0], d.tw ? " (a draft tree)" : "");
  int fails = 0;
  auto check = [&](const char *name, Parts &&p) {
    const Out o = merge(d, p);
    GoldCmp g;
    g.run(o.attn, F.gold);
    const bool ok = g.scaled <= kTolScaled && g.mism <= kTolMismatch * g.n;
    std::printf("  %-28s vs golden: scaled %.3e (row %d head %d dim %d), %zu / %zu bits differ (%.3f %%) %s\n", name, g.scaled, g.wr, g.wh, g.wd, g.mism, g.n,
                100.0 * g.mism / g.n, ok ? "ok" : "FAIL");
    fails += !ok;
  };
  check(d.tw ? "simd decode tiling, tree" : "simd decode tiling (tpw 1)", emu_simd(d, 1));
  if (!d.tw) {  // (tree steps run the decode tiling only)
    check("simd prefill (tpw 8)", emu_simd(d, kPfTiles));
    check("xmx form 1 (q24 per group)", emu_xmx(d, QMode::q24, nullptr));
    check("xmx form 2 (pf2)", emu_pf2(d, nullptr));
    check("xmx form 3 (pf2, u8 x s4 P V)", emu_pf2(d, nullptr, true));
  }
  std::printf("%s\n", fails ? "FAIL" : "ok");
  return fails ? 1 : 0;
}

int cmd_compare(const std::string &dir, const std::string &out) {
  Fixture F;
  if (!load_fixture(dir, F)) return 1;
  const std::vector<uint16_t> dev = as_vec<uint16_t>(read_file(out));
  if (dev.size() != F.gold.size()) { std::printf("FAIL: %s holds %zu outputs, the fixture %zu\n", out.c_str(), dev.size(), F.gold.size()); return 1; }
  GoldCmp g;
  g.run(dev, F.gold);
  const bool ok = g.scaled <= kTolScaled && g.mism <= kTolMismatch * g.n;
  std::printf("{\"fixture\": \"%s\", \"status\": \"%s\", \"max_scaled_error\": %.6g, \"bf16_mismatches\": %zu, \"outputs\": %zu, \"mismatch_fraction\": %.6g, "
              "\"worst\": [%d, %d, %d], \"tolerance\": {\"scaled_error_max\": %.6g, \"bf16_mismatch_fraction_max\": %.6g}}\n",
              dir.c_str(), ok ? "pass" : "fail", g.scaled, g.mism, g.n, double(g.mism) / g.n, g.wr, g.wh, g.wd, kTolScaled, kTolMismatch);
  return ok ? 0 : 1;
}

}  // namespace

int run_suite(int argc, char **argv) {
  std::vector<Case> cases;
  std::vector<QMode> modes = {QMode::int8, QMode::hilo2, QMode::q24, QMode::exact};
  bool quick = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--quick") quick = true;
    else if (a == "--q" && i + 1 < argc) {
      const std::string m = argv[++i];
      modes = {m == "int8" ? QMode::int8 : m == "hilo" ? QMode::hilo : m == "hilo2" ? QMode::hilo2 : m == "hilo2h" ? QMode::hilo2h : m == "q24" ? QMode::q24 : QMode::exact};
    } else {
      std::fprintf(stderr, "usage: qsa_pf_emu [--quick] [--q int8|hilo|hilo2|hilo2h|q24|exact]\n"
                           "       qsa_pf_emu make DIR ID int8-v4|int8-v4h gauss|peaky|massive FIRST_POS ROWS SEED\n"
                           "       qsa_pf_emu make-tree DIR ID int8-v4|int8-v4h DIST FIRST_POS PARENTS SEED  (PARENTS of rows 1..: 0,1,1,0,...)\n"
                           "       qsa_pf_emu cpu DIR          (verify the golden, run the CPU candidates against it)\n"
                           "       qsa_pf_emu compare DIR OUT  (a device replay's output.u16le against the golden)\n");
      return 2;
    }
  }
  for (Kv kv : {Kv::i8v4h, Kv::i8v4}) {
    // test_qsa's two failing shapes, then a long row past the budget (four full tile groups and the tail's)
    cases.push_back({kv, Dist::gauss, 2000, quick ? 40 : 300, 11});
    cases.push_back({kv, Dist::gauss, 6, 37, 12});
    cases.push_back({kv, Dist::peaky, 2000, quick ? 24 : 96, 13});
    if (!quick) cases.push_back({kv, Dist::peaky, 9000, 16, 14});
    cases.push_back({kv, Dist::massive, 2000, quick ? 16 : 48, 15});
  }
  int fails = 0;
  if (!nib_transpose8_selftest()) {
    std::printf("FAIL: the 8 x 8 nibble transpose\n");
    return 1;
  }
  for (const Case &c : cases) {
    const Data d = make_data(c);
    std::printf("== %s, %s, %d rows at %d ==\n", kv_name(c.kv), c.dist == Dist::gauss ? "gauss" : c.dist == Dist::peaky ? "peaky" : "massive", c.M, c.p0);
    const Ref R = reference(d);
    Parts p1 = emu_simd(d, 1), p8 = emu_simd(d, kPfTiles);
    const Out o1 = merge(d, p1), o8 = merge(d, p8);
    const Cmp c8 = cmp_attn(o8, o1);
    std::printf("  simd8 vs decode path (test_qsa's bound 1/64, 10 %%): %s %s\n", c8.text().c_str(), c8.ok(1.0 / 64, 0.10) ? "ok" : "FAIL");
    std::printf("  simd1 vs f64: %s; simd8 vs f64: %s\n", cmp_attn_ref(d, o1, R).text().c_str(), cmp_attn_ref(d, o8, R).text().c_str());
    localise(d, o1, R, "simd1");
    localise(d, o8, R, "simd8");
    for (QMode qm : modes) {
      XmxProbe pr;
      Parts px = emu_xmx(d, qm, &pr);
      const Out ox = merge(d, px);
      const Cmp cx = cmp_attn(ox, o1);
      const bool ok = cx.ok(1.0 / 64, 0.10);
      std::printf("  xmx q=%-5s vs decode path: %s %s | vs f64: %s | scores vs f64: max abs %.3e, max rel %.3e\n", qmode_name(qm), cx.text().c_str(),
                  ok ? "ok" : "FAIL", cmp_attn_ref(d, ox, R).text().c_str(), pr.score_max_abs, pr.score_max_rel);
      localise(d, ox, R, qmode_name(qm));
      if ((qm == QMode::exact || qm == QMode::q24) && !ok) ++fails;
    }
    {
      XmxProbe pr;
      Parts px = emu_pf2(d, &pr);
      const Out ox = merge(d, px);
      const Cmp cx = cmp_attn(ox, o1);
      const bool ok = cx.ok(1.0 / 64, 0.10);
      std::printf("  pf2 (q24 per head) vs decode path: %s %s | vs f64: %s | scores vs f64: max abs %.3e, max rel %.3e\n", cx.text().c_str(),
                  ok ? "ok" : "FAIL", cmp_attn_ref(d, ox, R).text().c_str(), pr.score_max_abs, pr.score_max_rel);
      localise(d, ox, R, "pf2");
      if (!ok) ++fails;
    }
    {
      Parts px = emu_pf2(d, nullptr, true);
      const Out ox = merge(d, px);
      const Cmp cx = cmp_attn(ox, o1);
      const bool ok = cx.ok(1.0 / 64, 0.10);
      std::printf("  pf3 (pf2 + u8 x s4 P V) vs decode path: %s %s | vs f64: %s\n", cx.text().c_str(), ok ? "ok" : "FAIL", cmp_attn_ref(d, ox, R).text().c_str());
      localise(d, ox, R, "pf3");
      if (!ok) ++fails;
    }
  }
  std::printf("%s\n", fails ? "FAIL" : "ok: qsa_pf.cpp (q24) and qsa_pf2.cpp pass test_qsa's bound on every case");
  return fails ? 1 : 0;
}

int main(int argc, char **argv) {
  const std::string c = argc > 1 ? argv[1] : "";
  if (c == "make" && argc == 9) {
    Case k;
    const std::string kv = argv[4], dist = argv[5];
    if ((kv != "int8-v4" && kv != "int8-v4h") || (dist != "gauss" && dist != "peaky" && dist != "massive")) return run_suite(2, argv);
    k.kv = kv == "int8-v4" ? Kv::i8v4 : Kv::i8v4h;
    k.dist = dist == "gauss" ? Dist::gauss : dist == "peaky" ? Dist::peaky : Dist::massive;
    k.p0 = std::atoi(argv[6]);
    k.M = std::atoi(argv[7]);
    k.seed = std::strtoull(argv[8], nullptr, 10);
    if (k.p0 < 0 || k.M < 1 || k.M > 4096) return run_suite(2, argv);
    return make_fixture(argv[2], argv[3], k, argv[5]);
  }
  if (c == "make-tree" && argc == 9) {  // make-tree DIR ID KV DIST FIRST_POS PARENTS SEED (PARENTS: rows 1.. as "0,1,1,0")
    Case k;
    const std::string kv = argv[4], dist = argv[5];
    k.kv = kv == "int8-v4" ? Kv::i8v4 : Kv::i8v4h;
    k.dist = dist == "gauss" ? Dist::gauss : dist == "peaky" ? Dist::peaky : Dist::massive;
    k.p0 = std::atoi(argv[6]);
    k.seed = std::strtoull(argv[8], nullptr, 10);
    k.tree = 1;
    int j = 1;
    for (const char *s = argv[7]; *s; ++j) {
      const int par = std::atoi(s);
      if (j > 15 || par < 0 || par >= j) return run_suite(2, argv);
      k.tree |= static_cast<uint64_t>(par) << (4 * j);
      while (*s && *s != ',') ++s;
      if (*s == ',') ++s;
    }
    k.M = j;
    return make_fixture(argv[2], argv[3], k, argv[5]);
  }
  if (c == "cpu" && argc == 3) return cmd_cpu(argv[2]);
  if (c == "compare" && argc == 4) return cmd_compare(argv[2], argv[3]);
  return run_suite(argc, argv);
}
