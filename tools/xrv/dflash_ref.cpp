// XRV: the DFlash 2 drafter's pass kernels at Qwen4's drafter shape (RadixArk/Qwen4-35B-A3B-Dflash2: 16 q / 2 kv heads
// of 128, block 8, a 2,048-token window, causal block attention; one TP2 card: 8 q / 1 kv head), host side. It makes the
// fixtures, checks their goldens, and compares a device replay (tools/xrv/dflash_xpu.cpp) with them.
//
//  dflash.attention.g8  df_attn, causal: one 8-row block at `start` over the ring keys of the window, clipped at 0 and
//                       wrapping the ring, then block keys 0..j. Golden: float64 softmax attention, bf16(o / l).
//  dflash.topk          df_topk on one card's columns (no wire): the 16 best bf16 logits per row, ties to the lower
//                       global index, NaN lowest. Golden: an independent sort; exact.
//  dflash.tree          df_tree (DDTree, budget 15) and df_select (the chain) on given candidates, hidden projection
//                       and codebooks. Golden: the host walk, df_tree_ref / df_select_ref restated (what probe
//                       --dflash-check gates the drafts against); exact.
//
//   dflash_ref make-attn DIR ID START SEED | make-topk DIR ID SEED | make-tree DIR ID CUT SEED
//   dflash_ref cpu DIR                     the golden reproduced (+ an fp32 restatement against the attention's)
//   dflash_ref compare DIR OUT_DIR         out.bin as the adapter writes it (per kind)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "xrv_host.hpp"

using namespace xrvh;

namespace {

constexpr int kD = 128, kHq = 8, kHkv = 1, kB = 8, kWindow = 2048, kRing = kWindow + 32, kTopK = 16, kTreeRows = 16;
constexpr int kTopN = 8192, kColBase = 124160;          // one TP2 card's columns of a 248,320 vocabulary (a slice)
constexpr int kRank = 256, kVocab = 512, kTreeInts = 1 + 2 * kTreeRows;
constexpr double kTolScaled = 1.0 / 64, kTolMismatch = 0.01;

// ---- shared ----
std::string manifest(const std::string &id, const std::string &kernel, const std::string &impl, const std::string &op, const std::string &ref,
                     const std::string &tol, uint64_t seed, const std::string &tensors) {
  return "{\n  \"schema\": \"org.xenithium.xrv.fixture\",\n  \"schema_version\": 2,\n  \"fixture_id\": \"" + id + "\",\n  \"kernel\": {\"id\": \"" + kernel +
         "\", \"version\": 1, \"implementation\": \"" + impl + "\"},\n  \"operation\": {" + op +
         "},\n  \"tp\": {\"rank\": 0, \"size\": 2},\n  \"masks\": [],\n  \"mutable_state\": [],\n"
         "  \"model_fingerprint\": {\"model\": \"none (synthetic)\", \"shape\": \"RadixArk/Qwen4-35B-A3B-Dflash2: 16 q / 2 kv heads of 128, block 8, window 2048, causal, selector rank 256, top 16\"},\n"
         "  \"runtime_fingerprint\": {\"generator\": \"tools/xrv/dflash_ref.cpp\"},\n  \"reference\": {\"independent\": true, \"source\": \"" + ref +
         "\", \"tolerance\": " + tol + "},\n  \"provenance\": {\"origin\": \"synthetic\", \"seed\": " + std::to_string(seed) + "},\n  \"tensors\": {\n" + tensors +
         "  }\n}\n";
}
std::string read_manifest(const std::string &dir, const char *kernel) {
  const std::vector<uint8_t> mb = read_file(dir + "/manifest.json");
  const std::string man(mb.begin(), mb.end());
  return man.find(std::string("\"") + kernel + "\"") == std::string::npos ? "" : man;
}
std::string kind_of(const std::string &dir) {
  for (const char *k : {"dflash.attention.g8", "dflash.topk", "dflash.tree"})
    if (!read_manifest(dir, k).empty()) return k;
  return "";
}

// ---- attention ----
struct Attn {
  int start = 0;
  std::vector<uint16_t> q, kb, vb, rk, rv;  // [kB][kHq][kD], [kB][kHkv][kD] x2, [kRing][kHkv][kD] x2
};
// positions row j reads: the ring's (start + j - window, start) clipped at 0, then block keys 0..j
template <typename T>
std::vector<uint16_t> attn_ref(const Attn &a) {
  std::vector<uint16_t> out(static_cast<size_t>(kB) * kHq * kD);
  const T scale = T(1) / std::sqrt(T(kD));
  for (int j = 0; j < kB; ++j)
    for (int h = 0; h < kHq; ++h) {
      const int kvh = h / (kHq / kHkv);
      const uint16_t *qr = &a.q[(static_cast<size_t>(j) * kHq + h) * kD];
      std::vector<const uint16_t *> ks, vs;
      for (int p = std::max(0, a.start + j - kWindow + 1); p < a.start; ++p) {
        ks.push_back(&a.rk[(static_cast<size_t>(p % kRing) * kHkv + kvh) * kD]);
        vs.push_back(&a.rv[(static_cast<size_t>(p % kRing) * kHkv + kvh) * kD]);
      }
      for (int b = 0; b <= j; ++b) {
        ks.push_back(&a.kb[(static_cast<size_t>(b) * kHkv + kvh) * kD]);
        vs.push_back(&a.vb[(static_cast<size_t>(b) * kHkv + kvh) * kD]);
      }
      std::vector<T> s(ks.size());
      T m = -std::numeric_limits<T>::infinity();
      for (size_t i = 0; i < ks.size(); ++i) {
        T acc = 0;
        for (int d = 0; d < kD; ++d) acc += T(bf16_val(qr[d])) * T(bf16_val(ks[i][d]));
        s[i] = acc * scale;
        m = std::max(m, s[i]);
      }
      T l = 0;
      for (auto &v : s) l += (v = std::exp(v - m));
      for (int d = 0; d < kD; ++d) {
        T o = 0;
        for (size_t i = 0; i < ks.size(); ++i) o += s[i] * T(bf16_val(vs[i][d]));
        out[(static_cast<size_t>(j) * kHq + h) * kD + d] = bf16_bits(static_cast<float>(o / l));
      }
    }
  return out;
}
struct GoldCmp {
  double scaled = 0;
  size_t mism = 0, n = 0;
  void run(const std::vector<uint16_t> &dev, const std::vector<uint16_t> &gold) {
    for (size_t rh = 0; rh < gold.size() / kD; ++rh) {
      double ss = 0;
      for (int j = 0; j < kD; ++j) ss += double(bf16_val(gold[rh * kD + j])) * bf16_val(gold[rh * kD + j]);
      const double rms = std::sqrt(ss / kD);
      for (int j = 0; j < kD; ++j) {
        const size_t i = rh * kD + j;
        ++n;
        mism += dev[i] != gold[i];
        const double e = bf16_val(gold[i]), a = bf16_val(dev[i]);
        scaled = std::max(scaled, std::isfinite(a) ? std::fabs(a - e) / std::max({std::fabs(e), rms, 1e-30}) : INFINITY);
      }
    }
  }
  bool ok() const { return scaled <= kTolScaled && mism <= kTolMismatch * static_cast<double>(n); }
  std::string text() const {
    char b[200];
    std::snprintf(b, sizeof b, "scaled %.3e, %zu / %zu bits differ (%.3f %%) %s", scaled, mism, n, 100.0 * mism / std::max<size_t>(n, 1), ok() ? "ok" : "FAIL");
    return b;
  }
};
Attn make_attn(int start, uint64_t seed) {
  Attn a;
  a.start = start;
  Rng g(seed);
  auto fill = [&](std::vector<uint16_t> &v, size_t n, double sd) {
    v.resize(n);
    for (auto &e : v) e = bf16_bits(static_cast<float>(sd * g.gauss()));
  };
  // q . k / sqrt(128) ~ N(0, 2): a softmax with a few dominant keys among ~2,000
  fill(a.q, static_cast<size_t>(kB) * kHq * kD, 1.2);
  fill(a.kb, static_cast<size_t>(kB) * kHkv * kD, 1.2);
  fill(a.vb, static_cast<size_t>(kB) * kHkv * kD, 1.0);
  fill(a.rk, static_cast<size_t>(kRing) * kHkv * kD, 1.2);
  fill(a.rv, static_cast<size_t>(kRing) * kHkv * kD, 1.0);
  return a;
}
int make_attn_fixture(const std::string &dir, const std::string &id, int start, uint64_t seed) {
  if (start < 1) return 2;
  const Attn a = make_attn(start, seed);
  const std::vector<uint16_t> gold = attn_ref<double>(a);
  const std::string tj = write_tensors(dir, {tensor("query", "query.u16le", "uint16", {kB, kHq, kD}, a.q), tensor("block_keys", "block_keys.u16le", "uint16", {kB, kHkv, kD}, a.kb),
                                             tensor("block_values", "block_values.u16le", "uint16", {kB, kHkv, kD}, a.vb),
                                             tensor("ring_keys", "ring_keys.u16le", "uint16", {kRing, kHkv, kD}, a.rk),
                                             tensor("ring_values", "ring_values.u16le", "uint16", {kRing, kHkv, kD}, a.rv),
                                             tensor("expected_output", "expected_output.u16le", "uint16", {kB, kHq, kD}, gold)});
  if (tj.empty()) return 1;
  char op[512], tol[160];
  std::snprintf(op, sizeof op, "\"rows\": %d, \"seg_rows\": %d, \"start\": %d, \"q_heads\": %d, \"kv_heads\": %d, \"window\": %d, \"ring\": %d, \"causal\": true, \"slot\": 0", kB, kB,
                start, kHq, kHkv, kWindow, kRing);
  std::snprintf(tol, sizeof tol, "{\"scaled_error_max\": %.10g, \"bf16_mismatch_fraction_max\": %.10g}", kTolScaled, kTolMismatch);
  const std::string man = manifest(id, "dflash.attention.g8", "xenithium::kernels::df_attn (causal)", op,
                                   "float64 softmax attention over the ring's window keys (clipped at 0, position p at p % ring) and block keys 0..j, bf16(o / l)", tol, seed, tj);
  if (!write_file(dir + "/manifest.json", man.data(), man.size())) return 1;
  std::printf("fixture %s: an %d-row causal block at %d over a %d-token window (ring %d)\n", dir.c_str(), kB, start, kWindow, kRing);
  return 0;
}
bool load_attn(const std::string &dir, Attn &a, std::vector<uint16_t> &gold) {
  const std::string man = read_manifest(dir, "dflash.attention.g8");
  if (man.empty() || json_int(man, "rows") != kB || json_int(man, "q_heads") != kHq || json_int(man, "kv_heads") != kHkv || json_int(man, "window") != kWindow ||
      json_int(man, "ring") != kRing)
    return false;
  a.start = static_cast<int>(json_int(man, "start"));
  bool ok = true;
  auto get = [&](const char *n, size_t elems) {
    auto b = read_tensor(dir, man, n, elems * 2);
    ok &= !b.empty();
    return as_vec<uint16_t>(b);
  };
  a.q = get("query", static_cast<size_t>(kB) * kHq * kD);
  a.kb = get("block_keys", static_cast<size_t>(kB) * kHkv * kD);
  a.vb = get("block_values", static_cast<size_t>(kB) * kHkv * kD);
  a.rk = get("ring_keys", static_cast<size_t>(kRing) * kHkv * kD);
  a.rv = get("ring_values", static_cast<size_t>(kRing) * kHkv * kD);
  gold = get("expected_output", static_cast<size_t>(kB) * kHq * kD);
  return ok;
}

// ---- top-k keys (head.cpp greedy_pick's: an order-preserving 16-bit image of the bf16 logit, ties to the lower index) ----
uint32_t ordered_bf16(uint16_t b) {
  if ((b & 0x7fff) > 0x7f80) return 0;
  if (b == 0x8000) b = 0;
  return (b & 0x8000) ? static_cast<uint32_t>(~b & 0xffff) : static_cast<uint32_t>(b | 0x8000);
}
uint64_t make_key(float logit, uint32_t index) { return (static_cast<uint64_t>(ordered_bf16(bf16_bits(logit))) << 32) | (0xFFFFFFFEu - index); }
int64_t key_index(uint64_t key) { return static_cast<int64_t>(0xFFFFFFFEu - static_cast<uint32_t>(key)); }
float key_value(uint64_t key) {
  const uint32_t o = static_cast<uint32_t>(key >> 32);
  const uint16_t b = (o & 0x8000) ? static_cast<uint16_t>(o & 0x7fff) : static_cast<uint16_t>(~o & 0xffff);
  return bf16_val(b);
}
// independent of the key image: order by the bf16 value (NaN lowest, -0 == +0), then the lower index
std::vector<uint64_t> topk_ref(const std::vector<float> &lg) {
  std::vector<uint64_t> keys(static_cast<size_t>(kB) * kTopK);
  for (int r = 0; r < kB; ++r) {
    std::vector<int> idx(kTopN);
    for (int i = 0; i < kTopN; ++i) idx[i] = i;
    auto val = [&](int i) {
      const float v = bf16_val(bf16_bits(lg[static_cast<size_t>(r) * kTopN + i]));
      return std::isnan(v) ? -std::numeric_limits<double>::infinity() : static_cast<double>(v);
    };
    auto isnan_ = [&](int i) { return std::isnan(bf16_val(bf16_bits(lg[static_cast<size_t>(r) * kTopN + i]))); };
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
      if (isnan_(a) != isnan_(b)) return isnan_(b);  // NaN after everything (below -inf)
      return val(a) > val(b);
    });
    for (int k = 0; k < kTopK; ++k) keys[static_cast<size_t>(r) * kTopK + k] = make_key(lg[static_cast<size_t>(r) * kTopN + idx[k]], static_cast<uint32_t>(kColBase + idx[k]));
  }
  return keys;
}
int make_topk_fixture(const std::string &dir, const std::string &id, uint64_t seed) {
  Rng g(seed);
  std::vector<float> lg(static_cast<size_t>(kB) * kTopN);
  for (int r = 0; r < kB; ++r)
    for (int i = 0; i < kTopN; ++i) {
      float v = static_cast<float>(2.0 * g.gauss());
      if (r == 1) v = std::round(v * 4.f) / 4.f;          // coarse values: many bf16 ties across the top 16
      if (r == 2 && i % 97 == 0) v = 9.0f;                 // a run of exact ties at the top
      if (r == 3 && i % 1000 == 7) v = std::numeric_limits<float>::quiet_NaN();
      if (r == 3 && i == 4096) v = std::numeric_limits<float>::infinity();
      if (r == 4) v = -std::fabs(v) - 1.f;                 // all negative
      if (r == 5 && i < 40) v = (i % 2) ? 0.0f : -0.0f;    // signed zeros tie at the top of a row of negatives
      if (r == 5 && i >= 40) v = -std::fabs(v) - 1.f;
      if (r == 6) v = 10.f + static_cast<float>(1e-3 * g.gauss());  // values that round to few bf16 codes
      lg[static_cast<size_t>(r) * kTopN + i] = v;
    }
  const std::vector<uint64_t> keys = topk_ref(lg);
  const std::string tj =
      write_tensors(dir, {tensor("logits", "logits.f32le", "float32", {kB, kTopN}, lg), tensor("expected_keys", "expected_keys.u64le", "uint64", {kB, kTopK}, keys)});
  if (tj.empty()) return 1;
  char op[256];
  std::snprintf(op, sizeof op, "\"rows\": %d, \"columns\": %d, \"col_base\": %d, \"top_k\": %d, \"cards\": 1, \"key\": \"ordered bf16 << 32 | 0xFFFFFFFE - global index\"", kB,
                kTopN, kColBase, kTopK);
  const std::string man = manifest(id, "dflash.topk", "xenithium::kernels::df_topk (wire null)", op,
                                   "a stable sort by bf16 value (NaN lowest, signed zeros equal), ties to the lower index", "\"exact\"", seed, tj);
  if (!write_file(dir + "/manifest.json", man.data(), man.size())) return 1;
  std::printf("fixture %s: %d rows x %d logits at column %d (ties, NaN, inf, signed zeros)\n", dir.c_str(), kB, kTopN, kColBase);
  return 0;
}

// ---- the selector and the tree (the host walk: dflash.cpp df_select_ref / df_tree_ref, restated; no noise, no sub-vocabulary) ----
struct TreeFx {
  std::vector<uint64_t> keys;          // [kB][16], best first
  std::vector<float> hp;               // [kB][kRank]
  std::vector<uint16_t> pred, succ;    // [kVocab][kRank]
  int32_t anchor = 0;
  int budget = kTreeRows - 1;
  float cut = 0.f;
};
std::vector<int32_t> select_walk(const TreeFx &f) {
  std::vector<int32_t> drafts(kB - 1);
  int32_t pred = f.anchor;
  for (int j = 1; j < kB; ++j) {
    const uint64_t *kr = &f.keys[static_cast<size_t>(j) * kTopK];
    const float *hr = &f.hp[static_cast<size_t>(j) * kRank];
    double best = -1e300;
    int32_t bt = -1;
    for (int b = 0; b < kTopK; ++b) {
      const int32_t t = static_cast<int32_t>(key_index(kr[b]));
      double a = 0;
      for (int i = 0; i < kRank; ++i)
        a += static_cast<double>(bfr(bf16_val(f.pred[static_cast<size_t>(pred) * kRank + i]) * bfr(hr[i]))) * bf16_val(f.succ[static_cast<size_t>(t) * kRank + i]);
      const double sc = key_value(kr[b]) + a;
      if (sc > best) best = sc, bt = t;
    }
    drafts[j - 1] = pred = bt;
  }
  return drafts;
}
std::vector<int32_t> tree_walk(const TreeFx &f) {
  constexpr int kN = kTreeRows, kParts = 16;
  const int D = kB - 1, per = kRank / kParts;
  int32_t ntok[kN] = {f.anchor}, npar[kN] = {-1}, ndep[kN] = {0}, nnext[kN] = {0};
  float nw[kN] = {0.f}, clp[kN][kTopK] = {}, nw1[kN] = {0.f}, clp1[kN][kTopK] = {};
  int32_t ctok[kN][kTopK] = {};
  auto cands = [&](int node) {  // the device's fp32 sums in its order (16 parts of 16)
    const int row = ndep[node] + 1;
    float sc[kTopK];
    for (int b = 0; b < kTopK; ++b) {
      const uint64_t key = f.keys[static_cast<size_t>(row) * kTopK + b];
      const int32_t t = static_cast<int32_t>(key_index(key));
      float tot = 0.f;
      for (int pp = 0; pp < kParts; ++pp) {
        float acc = 0.f;
        for (int i = pp * per; i < (pp + 1) * per; ++i)
          acc += bfr(bf16_val(f.pred[static_cast<size_t>(ntok[node]) * kRank + i]) * bfr(f.hp[static_cast<size_t>(row) * kRank + i])) *
                 bf16_val(f.succ[static_cast<size_t>(t) * kRank + i]);
        tot += acc;
      }
      sc[b] = key_value(key) + tot;  // (inv_temp 1: the scaled scores are the temperature-1 ones)
    }
    float mx = sc[0];
    for (int i = 1; i < kTopK; ++i) mx = std::fmax(mx, sc[i]);
    float se = 0.f;
    for (int i = 0; i < kTopK; ++i) se += std::exp(sc[i] - mx);
    for (int b = 0; b < kTopK; ++b) {
      int rk = 0;
      for (int i = 0; i < kTopK; ++i) rk += sc[i] > sc[b] || (sc[i] == sc[b] && i < b);
      ctok[node][rk] = static_cast<int32_t>(key_index(f.keys[static_cast<size_t>(row) * kTopK + b]));
      clp[node][rk] = clp1[node][rk] = sc[b] - mx - std::log(se);
    }
  };
  const float lcut = f.cut > 0.f ? std::log(f.cut) : -std::numeric_limits<float>::infinity();
  int n = 1;
  if (D >= 1) cands(0);
  while (n - 1 < f.budget) {
    int bi = -1;
    float bw = 0.f, bw1 = 0.f;
    for (int i = 0; i < n; ++i)
      if (ndep[i] < D && nnext[i] < kTopK) {
        const float w = nw[i] + clp[i][nnext[i]];
        const float w1 = f.cut > 0.f ? nw1[i] + clp1[i][nnext[i]] : 0.f;
        if (w1 >= lcut && (bi < 0 || w > bw)) bi = i, bw = w, bw1 = w1;
      }
    if (bi < 0) break;
    ntok[n] = ctok[bi][nnext[bi]], npar[n] = bi, ndep[n] = ndep[bi] + 1, nnext[n] = 0, nw[n] = bw, nw1[n] = bw1;
    ++nnext[bi];
    if (ndep[n] < D) cands(n);
    ++n;
  }
  std::vector<int32_t> tree(kTreeInts, 0);
  tree[0] = n - 1;
  for (int x = 1; x < n; ++x) tree[x] = ntok[x], tree[kN + x] = npar[x];
  return tree;
}
int make_tree_fixture(const std::string &dir, const std::string &id, float cut, uint64_t seed) {
  Rng g(seed);
  TreeFx f;
  f.cut = cut;
  f.anchor = static_cast<int32_t>(g.next() % kVocab);
  f.keys.resize(static_cast<size_t>(kB) * kTopK);
  for (int r = 0; r < kB; ++r) {  // 16 distinct candidates per row, logits descending (a peaked row, then flatter ones)
    std::vector<int> ids;
    while (ids.size() < kTopK) {
      const int t = static_cast<int>(g.next() % kVocab);
      if (std::find(ids.begin(), ids.end(), t) == ids.end()) ids.push_back(t);
    }
    std::vector<float> lv(kTopK);
    for (auto &v : lv) v = static_cast<float>(3.0 * g.gauss() / (1 + r % 3));
    std::sort(lv.begin(), lv.end(), std::greater<float>());
    std::vector<uint64_t> kr(kTopK);
    for (int b = 0; b < kTopK; ++b) kr[b] = make_key(lv[b], static_cast<uint32_t>(ids[b]));
    std::sort(kr.begin(), kr.end(), std::greater<uint64_t>());
    std::copy(kr.begin(), kr.end(), f.keys.begin() + static_cast<size_t>(r) * kTopK);
  }
  f.hp.resize(static_cast<size_t>(kB) * kRank);
  for (auto &v : f.hp) v = static_cast<float>(g.gauss());
  f.pred.resize(static_cast<size_t>(kVocab) * kRank);
  f.succ.resize(f.pred.size());
  for (auto &v : f.pred) v = bf16_bits(static_cast<float>(g.gauss() * 0.25));
  for (auto &v : f.succ) v = bf16_bits(static_cast<float>(g.gauss() * 0.25));
  const std::vector<int32_t> anchors = {f.anchor}, tree = tree_walk(f), drafts = select_walk(f);
  const std::string tj = write_tensors(dir, {tensor("keys", "keys.u64le", "uint64", {kB, kTopK}, f.keys), tensor("hidden_projection", "hidden_projection.f32le", "float32", {kB, kRank}, f.hp),
                                             tensor("pred_codebook", "pred_codebook.u16le", "uint16", {kVocab, kRank}, f.pred),
                                             tensor("succ_codebook", "succ_codebook.u16le", "uint16", {kVocab, kRank}, f.succ),
                                             tensor("anchors", "anchors.i32le", "int32", {1}, anchors), tensor("expected_tree", "expected_tree.i32le", "int32", {1, kTreeInts}, tree),
                                             tensor("expected_drafts", "expected_drafts.i32le", "int32", {1, kB - 1}, drafts)});
  if (tj.empty()) return 1;
  char op[384];
  std::snprintf(op, sizeof op, "\"segs\": 1, \"seg_rows\": %d, \"rank\": %d, \"vocab\": %d, \"sub_k\": 0, \"budget\": %d, \"cut\": %.9g, \"inv_temp\": 1, \"noise\": null", kB, kRank,
                kVocab, f.budget, static_cast<double>(cut));
  const std::string man = manifest(id, "dflash.tree", "xenithium::kernels::df_tree and df_select", op,
                                   "the host walk (dflash.cpp df_tree_ref / df_select_ref restated: probe --dflash-check's reference for the drafts)", "\"exact\"", seed, tj);
  if (!write_file(dir + "/manifest.json", man.data(), man.size())) return 1;
  std::printf("fixture %s: a tree of %d nodes (cut %g), the chain", dir.c_str(), tree[0], static_cast<double>(cut));
  for (int32_t t : drafts) std::printf(" %d", t);
  std::printf("\n");
  return 0;
}
bool load_tree(const std::string &dir, TreeFx &f, std::vector<int32_t> &tree, std::vector<int32_t> &drafts) {
  const std::string man = read_manifest(dir, "dflash.tree");
  if (man.empty() || json_int(man, "seg_rows") != kB || json_int(man, "rank") != kRank || json_int(man, "vocab") != kVocab) return false;
  f.budget = static_cast<int>(json_int(man, "budget"));
  const size_t at = man.find("\"cut\":");
  f.cut = at == std::string::npos ? 0.f : static_cast<float>(std::atof(man.c_str() + at + 6));
  bool ok = true;
  auto get = [&](const char *n, size_t bytes) {
    auto b = read_tensor(dir, man, n, bytes);
    ok &= !b.empty();
    return b;
  };
  f.keys = as_vec<uint64_t>(get("keys", static_cast<size_t>(kB) * kTopK * 8));
  f.hp = as_vec<float>(get("hidden_projection", static_cast<size_t>(kB) * kRank * 4));
  f.pred = as_vec<uint16_t>(get("pred_codebook", static_cast<size_t>(kVocab) * kRank * 2));
  f.succ = as_vec<uint16_t>(get("succ_codebook", static_cast<size_t>(kVocab) * kRank * 2));
  const auto an = as_vec<int32_t>(get("anchors", 4));
  tree = as_vec<int32_t>(get("expected_tree", kTreeInts * 4));
  drafts = as_vec<int32_t>(get("expected_drafts", (kB - 1) * 4));
  if (!an.empty()) f.anchor = an[0];
  return ok;
}

int cmd_cpu(const std::string &dir) {
  const std::string kind = kind_of(dir);
  if (kind == "dflash.attention.g8") {
    Attn a;
    std::vector<uint16_t> gold;
    if (!load_attn(dir, a, gold)) return 1;
    if (attn_ref<double>(a) != gold) return std::printf("%s: FAIL: the golden does not reproduce\n", dir.c_str()), 1;
    GoldCmp c;
    c.run(attn_ref<float>(a), gold);
    std::printf("%s: df_attn causal, block at %d; golden reproduced\n  fp32 restatement vs golden: %s\n%s\n", dir.c_str(), a.start, c.text().c_str(), c.ok() ? "ok" : "FAIL");
    return c.ok() ? 0 : 1;
  }
  if (kind == "dflash.topk") {
    const std::string man = read_manifest(dir, "dflash.topk");
    const auto lg = as_vec<float>(read_tensor(dir, man, "logits", static_cast<size_t>(kB) * kTopN * 4));
    const auto keys = as_vec<uint64_t>(read_tensor(dir, man, "expected_keys", static_cast<size_t>(kB) * kTopK * 8));
    if (lg.empty() || keys.empty()) return 1;
    // the golden two ways: the independent sort and a partial sort of the key image (dflash.cpp df_topk_ref's form)
    std::vector<uint64_t> alt(keys.size());
    for (int r = 0; r < kB; ++r) {
      std::vector<uint64_t> v(kTopN);
      for (int i = 0; i < kTopN; ++i) v[i] = make_key(lg[static_cast<size_t>(r) * kTopN + i], static_cast<uint32_t>(kColBase + i));
      std::partial_sort(v.begin(), v.begin() + kTopK, v.end(), std::greater<uint64_t>());
      std::copy(v.begin(), v.begin() + kTopK, alt.begin() + static_cast<size_t>(r) * kTopK);
    }
    const bool ok = topk_ref(lg) == keys && alt == keys;
    std::printf("%s: df_topk; golden reproduced by the value sort%s\n%s\n", dir.c_str(), ok ? " and the key-image partial sort agree" : ": FAIL (the two sorts disagree)", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
  }
  if (kind == "dflash.tree") {
    TreeFx f;
    std::vector<int32_t> tree, drafts;
    if (!load_tree(dir, f, tree, drafts)) return 1;
    const bool ok = tree_walk(f) == tree && select_walk(f) == drafts;
    std::printf("%s: df_tree (%d nodes, cut %g) and df_select; the host walk %s\n%s\n", dir.c_str(), tree.empty() ? 0 : tree[0], static_cast<double>(f.cut),
                ok ? "reproduced" : "does NOT reproduce", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
  }
  std::fprintf(stderr, "%s: not a dflash fixture\n", dir.c_str());
  return 1;
}

int cmd_compare(const std::string &dir, const std::string &out) {
  const std::string kind = kind_of(dir);
  if (kind == "dflash.attention.g8") {
    Attn a;
    std::vector<uint16_t> gold;
    if (!load_attn(dir, a, gold)) return 1;
    const auto dev = as_vec<uint16_t>(read_file(out + "/out.bin"));
    if (dev.size() != gold.size()) return std::fprintf(stderr, "%s/out.bin: size\n", out.c_str()), 1;
    GoldCmp c;
    c.run(dev, gold);
    std::printf("%s vs %s: df_attn causal: %s\n%s\n", out.c_str(), dir.c_str(), c.text().c_str(), c.ok() ? "ok" : "FAIL");
    return c.ok() ? 0 : 1;
  }
  if (kind == "dflash.topk") {
    const std::string man = read_manifest(dir, "dflash.topk");
    const auto keys = as_vec<uint64_t>(read_tensor(dir, man, "expected_keys", static_cast<size_t>(kB) * kTopK * 8));
    const auto dev = as_vec<uint64_t>(read_file(out + "/out.bin"));
    if (keys.empty() || dev.size() != keys.size()) return std::fprintf(stderr, "%s/out.bin: size\n", out.c_str()), 1;
    int bad = 0;
    for (int r = 0; r < kB; ++r) {
      const bool same = std::equal(keys.begin() + r * kTopK, keys.begin() + (r + 1) * kTopK, dev.begin() + r * kTopK);
      bad += !same;
      if (!same) {
        std::printf("  row %d: device", r);
        for (int k = 0; k < kTopK; ++k) std::printf(" %lld:%g", static_cast<long long>(key_index(dev[r * kTopK + k])), static_cast<double>(key_value(dev[r * kTopK + k])));
        std::printf("\n         golden");
        for (int k = 0; k < kTopK; ++k) std::printf(" %lld:%g", static_cast<long long>(key_index(keys[r * kTopK + k])), static_cast<double>(key_value(keys[r * kTopK + k])));
        std::printf("\n");
      }
    }
    std::printf("%s vs %s: df_topk: %d / %d rows differ\n%s\n", out.c_str(), dir.c_str(), bad, kB, bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
  }
  if (kind == "dflash.tree") {
    TreeFx f;
    std::vector<int32_t> tree, drafts;
    if (!load_tree(dir, f, tree, drafts)) return 1;
    const auto dev = as_vec<int32_t>(read_file(out + "/out.bin"));  // [tree kTreeInts | drafts kB - 1]
    if (dev.size() != tree.size() + drafts.size()) return std::fprintf(stderr, "%s/out.bin: size\n", out.c_str()), 1;
    const bool tok = std::equal(tree.begin(), tree.end(), dev.begin()), dok = std::equal(drafts.begin(), drafts.end(), dev.begin() + kTreeInts);
    auto show = [](const char *what, const int32_t *t) {
      std::printf("  %s: %d nodes:", what, t[0]);
      for (int x = 1; x <= t[0] && x < kTreeRows; ++x) std::printf(" %d<-%d", t[x], t[kTreeRows + x]);
      std::printf("\n");
    };
    if (!tok) show("device", dev.data()), show("golden", tree.data());
    std::printf("%s vs %s: df_tree %s, df_select drafts %s\n%s\n", out.c_str(), dir.c_str(), tok ? "== the host walk" : "DIFFERS", dok ? "== the host walk" : "DIFFER",
                tok && dok ? "ok" : "FAIL");
    return tok && dok ? 0 : 1;
  }
  std::fprintf(stderr, "%s: not a dflash fixture\n", dir.c_str());
  return 1;
}

}  // namespace

int main(int argc, char **argv) {
  const std::string c = argc > 1 ? argv[1] : "";
  if (c == "make-attn" && argc == 6) return make_attn_fixture(argv[2], argv[3], std::atoi(argv[4]), std::strtoull(argv[5], nullptr, 10));
  if (c == "make-topk" && argc == 5) return make_topk_fixture(argv[2], argv[3], std::strtoull(argv[4], nullptr, 10));
  if (c == "make-tree" && argc == 6) return make_tree_fixture(argv[2], argv[3], static_cast<float>(std::atof(argv[4])), std::strtoull(argv[5], nullptr, 10));
  if (c == "cpu" && argc == 3) return cmd_cpu(argv[2]);
  if (c == "compare" && argc == 4) return cmd_compare(argv[2], argv[3]);
  std::fprintf(stderr,
               "usage: dflash_ref make-attn DIR ID START SEED | make-topk DIR ID SEED | make-tree DIR ID CUT SEED\n"
               "       dflash_ref cpu DIR\n"
               "       dflash_ref compare DIR OUT_DIR\n");
  return 2;
}
