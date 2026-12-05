// XRV: the GDN decode core's 8-row draft-tree instances (gdn_core8.cpp core_launch8_tree, and the NOSAVE form,
// XEN_GDN_TREE_NOSAVE=1), host side. It makes the fixtures (kernel id gdn.tree_core), checks a fixture's golden with
// an fp32 restatement of the same reference, and compares a device replay (tools/xrv/gdn_tree_xpu.cpp) with the golden.
//
// The operation is two steps of one sequence on records, at Qwen4's per-head shape: hidden 2048, value heads reading
// key head h / 2, head dim 128, sigmoid output gate. The fixture has 2 key / 4 value heads; one card at TP2 has 8 / 16.
//  A. an R-row tree (parents in the record, its tree_aux_word, accept 0, parity 0) on the committed state
//     (S0, the window win0). Every row's core output y is what a chain of its ancestors computes from (S0, win0).
//     The committed state stays (S0, win0): nothing is accepted yet.
//  B. one committing row (parity 1) whose record accepts A's root-to-node path (tree_path_word): the core replays the
//     path's rows from A's log into the committed state, then runs its own row and commits S and the window after it.
//     Its y and the committed S / window are a chain over the path and the row.
// The golden is gdn.hpp's semantics restated in float64: the conv's taps, bf16(silu), l2 norms, the gates
// from the bf16 a / b dots, the delta rule on S, bf16 o, the gated RMSNorm, and bf16 y. It does not use the library's
// gdn_ref_core. Projections q|k|v|z are fixture inputs (bf16 values): the qkvz GEMM is not part of the operation.
//
//   gdn_tree_ref make DIR ID PARENTS NODE SEED   PARENTS of rows 1..: "0,1,2,0,4,5,6"; NODE: the accepted path's end
//   gdn_tree_ref cpu DIR                         the golden reproduced; the fp32 restatement against it (the tolerance's basis)
//   gdn_tree_ref compare DIR OUT_DIR             core_a.u16le core_b.u16le s_a.f32le s_b.f32le win_a.u16le win_b.u16le
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "xrv_host.hpp"

using namespace xrvh;

namespace {

constexpr int kH = 2048, kKH = 2, kVH = 4, kD = 128, kRep = kVH / kKH;
constexpr int kKW = kKH * kD, kVW = kVH * kD, kCC = 2 * kKW + kVW, kQN = kCC + kVW, kSE = kVH * kD * kD;
constexpr double kEps = 1e-6;
// the tolerance (y: per (row, value head) rms-scaled error and bf16 mismatches; S: per-head error / rms)
constexpr double kTolYScaled = 1.0 / 64, kTolYMismatch = 0.02, kTolS = 1e-4;

struct Fx {
  int R = 0, node = 0;
  std::vector<int> par, path;  // parents (row 0: -1); the accepted root-to-node path
  std::vector<uint16_t> x, proj;  // [R + 1][kH], [R + 1][kQN] bf16: rows 0..R-1 step A's, row R step B's
  std::vector<uint16_t> wa, wb, conv, alog, dtb, norm, win0;  // [kVH][kH] x2, [kCC][4], [kVH] x2, [kD], [3][kCC]
  std::vector<float> S0;  // [kVH][kD][kD]
};

template <typename T>
struct St {
  std::vector<T> S;
  std::vector<float> win;  // [3][kCC] oldest first (bf16 values)
};

template <typename T>
T sigm(T x) { return T(1) / (T(1) + std::exp(-x)); }

// one row through the core: from its projections and x (the a / b dots), advancing st; y [kVW] (bf16 values)
template <typename T>
void core_row(const Fx &f, St<T> &st, int row, float *y) {
  const uint16_t *pr = &f.proj[static_cast<size_t>(row) * kQN];
  const uint16_t *xr = &f.x[static_cast<size_t>(row) * kH];
  float ab[2 * kVH];
  for (int h = 0; h < kVH; ++h)
    for (int m = 0; m < 2; ++m) {
      const uint16_t *w = &(m ? f.wb : f.wa)[static_cast<size_t>(h) * kH];
      T a = 0;
      for (int k = 0; k < kH; ++k) a += T(bf16_val(xr[k])) * T(bf16_val(w[k]));
      ab[m * kVH + h] = bfr(static_cast<double>(a));
    }
  std::vector<float> c(kCC);
  for (int ch = 0; ch < kCC; ++ch) {
    const uint16_t *wt = &f.conv[static_cast<size_t>(ch) * 4];
    const float u = bf16_val(pr[ch]);
    const T acc = T(bf16_val(wt[0])) * T(st.win[ch]) + T(bf16_val(wt[1])) * T(st.win[kCC + ch]) + T(bf16_val(wt[2])) * T(st.win[2 * kCC + ch]) +
                  T(bf16_val(wt[3])) * T(u);
    c[ch] = bfr(static_cast<double>(acc * sigm(acc)));
    st.win[ch] = st.win[kCC + ch];
    st.win[kCC + ch] = st.win[2 * kCC + ch];
    st.win[2 * kCC + ch] = u;
  }
  const T scale = T(1) / std::sqrt(T(kD));
  std::vector<T> qn(kD), kn(kD), ov(kD);
  for (int hv = 0; hv < kVH; ++hv) {
    const int kh = hv / kRep;
    T sq = 0, sk = 0;
    for (int d = 0; d < kD; ++d) {
      sq += T(c[kh * kD + d]) * T(c[kh * kD + d]);
      sk += T(c[kKW + kh * kD + d]) * T(c[kKW + kh * kD + d]);
    }
    for (int d = 0; d < kD; ++d) {
      qn[d] = T(c[kh * kD + d]) / std::sqrt(sq + T(1e-6)) * scale;
      kn[d] = T(c[kKW + kh * kD + d]) / std::sqrt(sk + T(1e-6));
    }
    const T xx = T(ab[hv]) + T(bf16_val(f.dtb[hv]));
    const T sp = xx > T(20) ? xx : std::log1p(std::exp(xx));
    const T decay = std::exp(-std::exp(T(bf16_val(f.alog[hv]))) * sp);
    const T beta = sigm(T(ab[kVH + hv]));
    T *Sh = &st.S[static_cast<size_t>(hv) * kD * kD];
    T ss = 0;
    for (int v = 0; v < kD; ++v) {
      T *rw = Sh + static_cast<size_t>(v) * kD;
      T kv = 0;
      for (int k = 0; k < kD; ++k) {
        rw[k] *= decay;
        kv += rw[k] * kn[k];
      }
      const T dl = (T(c[2 * kKW + hv * kD + v]) - kv) * beta;
      T oo = 0;
      for (int k = 0; k < kD; ++k) {
        rw[k] += dl * kn[k];
        oo += rw[k] * qn[k];
      }
      ov[v] = T(bfr(static_cast<double>(oo)));
      ss += ov[v] * ov[v];
    }
    const T rr = T(1) / std::sqrt(ss / T(kD) + T(kEps));
    for (int v = 0; v < kD; ++v) {
      const T z = T(bf16_val(pr[kCC + hv * kD + v]));
      y[hv * kD + v] = bfr(static_cast<double>(ov[v] * rr * T(bf16_val(f.norm[v])) * sigm(z)));
    }
  }
}

template <typename T>
St<T> start(const Fx &f) {
  St<T> s;
  s.S.assign(f.S0.begin(), f.S0.end());
  s.win.resize(f.win0.size());
  for (size_t i = 0; i < s.win.size(); ++i) s.win[i] = bf16_val(f.win0[i]);
  return s;
}
std::vector<int> ancestors(const Fx &f, int j) {
  std::vector<int> p;
  for (int a = j; a >= 0; a = f.par[static_cast<size_t>(a)]) p.insert(p.begin(), a);
  return p;
}

struct Out {
  std::vector<uint16_t> ya, yb, wa, wb;  // [R][kVW], [kVW], windows [3][kCC] after A / B
  std::vector<float> sa, sb;  // S after A / B
};
template <typename T>
Out run(const Fx &f) {
  Out o;
  std::vector<float> y(kVW);
  for (int j = 0; j < f.R; ++j) {  // A: each row a chain over its ancestors from (S0, win0)
    St<T> st = start<T>(f);
    for (int a : ancestors(f, j)) core_row<T>(f, st, a, y.data());
    for (float v : y) o.ya.push_back(bf16_bits(v));
  }
  o.sa = f.S0;
  o.wa = f.win0;
  St<T> st = start<T>(f);  // B: the path, then its own row
  for (int a : f.path) core_row<T>(f, st, a, y.data());
  core_row<T>(f, st, f.R, y.data());
  for (float v : y) o.yb.push_back(bf16_bits(v));
  o.sb.resize(kSE);
  for (int i = 0; i < kSE; ++i) o.sb[i] = static_cast<float>(st.S[i]);
  for (float v : st.win) o.wb.push_back(bf16_bits(v));
  return o;
}

Fx make(const std::vector<int> &par, int node, uint64_t seed) {
  Fx f;
  f.R = static_cast<int>(par.size());
  f.par = par;
  f.node = node;
  f.path = ancestors(f, node);
  Rng g(seed);
  auto fill = [&](std::vector<uint16_t> &v, size_t n, double sd, double mean = 0) {
    v.resize(n);
    for (auto &e : v) e = bf16_bits(static_cast<float>(mean + sd * g.gauss()));
  };
  fill(f.x, static_cast<size_t>(f.R + 1) * kH, 1.0);
  fill(f.proj, static_cast<size_t>(f.R + 1) * kQN, 1.0);
  fill(f.wa, static_cast<size_t>(kVH) * kH, 1.0 / std::sqrt(double(kH)));
  fill(f.wb, static_cast<size_t>(kVH) * kH, 1.0 / std::sqrt(double(kH)));
  fill(f.conv, static_cast<size_t>(kCC) * 4, 0.5);
  f.alog.resize(kVH);
  f.dtb.resize(kVH);
  for (int h = 0; h < kVH; ++h) {  // A in [1, 8]; dt in [1e-3, 0.1] (dt_bias = softplus^-1(dt))
    f.alog[h] = bf16_bits(static_cast<float>(std::log(1.0 + 7.0 * g.uni())));
    const double dt = std::exp(std::log(1e-3) + g.uni() * (std::log(0.1) - std::log(1e-3)));
    f.dtb[h] = bf16_bits(static_cast<float>(std::log(std::expm1(dt))));
  }
  fill(f.norm, kD, 0.1, 1.0);
  fill(f.win0, 3ull * kCC, 1.0);
  f.S0.resize(kSE);
  for (auto &e : f.S0) e = static_cast<float>(0.3 * g.gauss());
  return f;
}

std::string join(const std::vector<int> &v, size_t from) {
  std::string s;
  for (size_t i = from; i < v.size(); ++i) s += (i > from ? "," : "") + std::to_string(v[i]);
  return s;
}
uint64_t tree_word(const Fx &f) {
  uint64_t w = 1;
  for (int j = 1; j < f.R; ++j) w |= static_cast<uint64_t>(f.par[static_cast<size_t>(j)]) << (4 * j);
  return w;
}

int cmd_make(const std::string &dir, const std::string &id, const char *parents, int node, uint64_t seed) {
  std::vector<int> par = {-1};
  for (const char *s = parents; *s;) {
    const int p = std::atoi(s);
    const int j = static_cast<int>(par.size());
    if (j > 7 || p < 0 || p >= j) {
      std::fprintf(stderr, "parents: rows 1..7, each an earlier row\n");
      return 2;
    }
    par.push_back(p);
    while (*s && *s != ',') ++s;
    if (*s == ',') ++s;
  }
  if (node < 0 || node >= static_cast<int>(par.size())) {
    std::fprintf(stderr, "node: a row of the tree\n");
    return 2;
  }
  const Fx f = make(par, node, seed);
  const Out g = run<double>(f);
  const int R = f.R;
  const std::vector<Tensor> ts = {
      tensor("x", "x.u16le", "uint16", {R + 1, kH}, f.x),
      tensor("projections", "projections.u16le", "uint16", {R + 1, kQN}, f.proj),
      tensor("in_proj_a", "in_proj_a.u16le", "uint16", {kVH, kH}, f.wa),
      tensor("in_proj_b", "in_proj_b.u16le", "uint16", {kVH, kH}, f.wb),
      tensor("conv", "conv.u16le", "uint16", {kCC, 4}, f.conv),
      tensor("a_log", "a_log.u16le", "uint16", {kVH}, f.alog),
      tensor("dt_bias", "dt_bias.u16le", "uint16", {kVH}, f.dtb),
      tensor("norm", "norm.u16le", "uint16", {kD}, f.norm),
      tensor("state", "state.f32le", "float32", {kVH, kD, kD}, f.S0),
      tensor("window", "window.u16le", "uint16", {3, kCC}, f.win0),
      tensor("expected_core_a", "expected_core_a.u16le", "uint16", {R, kVW}, g.ya),
      tensor("expected_core_b", "expected_core_b.u16le", "uint16", {1, kVW}, g.yb),
      tensor("expected_state_b", "expected_state_b.f32le", "float32", {kVH, kD, kD}, g.sb),
      tensor("expected_window_b", "expected_window_b.u16le", "uint16", {3, kCC}, g.wb)};
  const std::string tj = write_tensors(dir, ts);
  if (tj.empty()) return 1;
  char m[4096];
  std::snprintf(m, sizeof m,
                "{\n  \"schema\": \"org.xenithium.xrv.fixture\",\n  \"schema_version\": 2,\n  \"fixture_id\": \"%s\",\n"
                "  \"kernel\": {\"id\": \"gdn.tree_core\", \"version\": 1, \"implementation\": \"xenithium::kernels::xrv::gdn_core (gdn_core8.cpp core_launch8_tree / _nosave)\"},\n"
                "  \"operation\": {\"hidden\": %d, \"k_heads\": %d, \"v_heads\": %d, \"k_dim\": %d, \"v_dim\": %d, \"cards\": 1, \"output_gate\": \"sigmoid\", \"eps\": 1e-06, \"log_rows\": 8, "
                "\"tree_rows\": %d, \"tree_parents\": \"%s\", \"tree_word_hex\": \"%llx\", \"path_node\": %d, \"path\": \"%s\", "
                "\"step_a\": {\"rows\": %d, \"parity\": 0, \"accept\": 0, \"commit\": false, \"tree\": true}, "
                "\"step_b\": {\"rows\": 1, \"parity\": 1, \"accept\": %d, \"commit\": true, \"tree\": false, \"replays\": \"the path's rows of step a's log\"}},\n"
                "  \"masks\": [\"tree: row j reads its ancestors only\"],\n"
                "  \"mutable_state\": [\"state (S, fp32) and window (bf16) in; after a: unchanged (accept 0), the window rewritten to win[0]; after b: expected_state_b, expected_window_b (win[1])\"],\n"
                "  \"model_fingerprint\": {\"model\": \"none (synthetic)\", \"shape\": \"Qwen4-35B-A3B GDN per head: hidden 2048, head dim 128, 2 value heads per key head (one TP2 card: 8 key / 16 value heads)\"},\n"
                "  \"runtime_fingerprint\": {\"generator\": \"tools/xrv/gdn_tree_ref.cpp make\"},\n"
                "  \"reference\": {\"independent\": true, \"source\": \"gdn.hpp's semantics in float64 per row, each tree row a chain over its ancestors (gdn_tree_ref.cpp core_row), bf16 where production rounds\", "
                "\"tolerance\": {\"core_scaled_error_max\": %.10g, \"core_bf16_mismatch_fraction_max\": %.10g, \"state_error_over_head_rms_max\": %.10g, \"windows\": \"bit exact\", \"state_after_a\": \"bit exact\"}},\n"
                "  \"provenance\": {\"origin\": \"synthetic\", \"seed\": %llu},\n"
                "  \"tensors\": {\n",
                id.c_str(), kH, kKH, kVH, kD, kD, R, join(f.par, 1).c_str(), static_cast<unsigned long long>(tree_word(f)), node, join(f.path, 0).c_str(), R,
                static_cast<int>(f.path.size()), kTolYScaled, kTolYMismatch, kTolS, static_cast<unsigned long long>(seed));
  const std::string man = std::string(m) + tj + "  }\n}\n";
  if (!write_file(dir + "/manifest.json", man.data(), man.size())) return 1;
  std::printf("fixture %s: a %d-row tree (parents %s), path %s\n", dir.c_str(), R, join(f.par, 1).c_str(), join(f.path, 0).c_str());
  return 0;
}

struct Loaded {
  Fx f;
  std::vector<uint16_t> ya, yb, wb;
  std::vector<float> sb;
};
bool load(const std::string &dir, Loaded &L) {
  const std::vector<uint8_t> mb = read_file(dir + "/manifest.json");
  const std::string man(mb.begin(), mb.end());
  if (man.find("\"gdn.tree_core\"") == std::string::npos) {
    std::fprintf(stderr, "%s: not a gdn.tree_core fixture\n", dir.c_str());
    return false;
  }
  Fx &f = L.f;
  f.R = static_cast<int>(json_int(man, "tree_rows"));
  f.node = static_cast<int>(json_int(man, "path_node"));
  if (f.R < 1 || f.R > 8 || json_int(man, "hidden") != kH || json_int(man, "k_heads") != kKH || json_int(man, "v_heads") != kVH) {
    std::fprintf(stderr, "%s: the shape is not this tool's\n", dir.c_str());
    return false;
  }
  f.par = {-1};
  const std::string ps = json_str(man, "tree_parents");
  for (const char *s = ps.c_str(); *s;) {
    f.par.push_back(std::atoi(s));
    while (*s && *s != ',') ++s;
    if (*s == ',') ++s;
  }
  if (static_cast<int>(f.par.size()) != f.R) return false;
  for (int j = 1; j < f.R; ++j)
    if (f.par[static_cast<size_t>(j)] < 0 || f.par[static_cast<size_t>(j)] >= j) return false;
  f.path = ancestors(f, f.node);
  const size_t R = static_cast<size_t>(f.R);
  bool ok = true;
  auto get = [&](const char *n, size_t bytes) {
    std::vector<uint8_t> b = read_tensor(dir, man, n, bytes);
    ok &= !b.empty();
    return b;
  };
  f.x = as_vec<uint16_t>(get("x", (R + 1) * kH * 2));
  f.proj = as_vec<uint16_t>(get("projections", (R + 1) * kQN * 2));
  f.wa = as_vec<uint16_t>(get("in_proj_a", static_cast<size_t>(kVH) * kH * 2));
  f.wb = as_vec<uint16_t>(get("in_proj_b", static_cast<size_t>(kVH) * kH * 2));
  f.conv = as_vec<uint16_t>(get("conv", static_cast<size_t>(kCC) * 8));
  f.alog = as_vec<uint16_t>(get("a_log", kVH * 2));
  f.dtb = as_vec<uint16_t>(get("dt_bias", kVH * 2));
  f.norm = as_vec<uint16_t>(get("norm", kD * 2));
  f.S0 = as_vec<float>(get("state", static_cast<size_t>(kSE) * 4));
  f.win0 = as_vec<uint16_t>(get("window", 3ull * kCC * 2));
  L.ya = as_vec<uint16_t>(get("expected_core_a", R * kVW * 2));
  L.yb = as_vec<uint16_t>(get("expected_core_b", kVW * 2));
  L.sb = as_vec<float>(get("expected_state_b", static_cast<size_t>(kSE) * 4));
  L.wb = as_vec<uint16_t>(get("expected_window_b", 3ull * kCC * 2));
  return ok;
}

// y against the golden: per (row, value head) rms-scaled error, bf16 mismatches
struct YCmp {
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
        const double se = std::isfinite(a) ? std::fabs(a - e) / std::max({std::fabs(e), rms, 1e-30}) : INFINITY;
        scaled = std::max(scaled, se);
      }
    }
  }
  bool ok() const { return scaled <= kTolYScaled && mism <= kTolYMismatch * static_cast<double>(n); }
  std::string text() const {
    char b[200];
    std::snprintf(b, sizeof b, "scaled %.3e, %zu / %zu bits differ (%.3f %%) %s", scaled, mism, n, 100.0 * mism / std::max<size_t>(n, 1), ok() ? "ok" : "FAIL");
    return b;
  }
};
// S against the golden: per value head, max |error| / the head's rms
double s_err(const std::vector<float> &dev, const std::vector<float> &gold) {
  double worst = 0;
  for (int h = 0; h < kVH; ++h) {
    double ss = 0, e = 0;
    for (int i = h * kD * kD; i < (h + 1) * kD * kD; ++i) {
      ss += double(gold[i]) * gold[i];
      const double d = std::fabs(double(dev[i]) - gold[i]);
      e = std::isfinite(d) ? std::max(e, d) : INFINITY;
    }
    worst = std::max(worst, e / std::max(std::sqrt(ss / (kD * kD)), 1e-30));
  }
  return worst;
}

int cmd_cpu(const std::string &dir) {
  Loaded L;
  if (!load(dir, L)) return 1;
  const Out g = run<double>(L.f);
  if (g.ya != L.ya || g.yb != L.yb || g.sb != L.sb || g.wb != L.wb) {
    std::printf("%s: FAIL: the golden does not reproduce\n", dir.c_str());
    return 1;
  }
  std::printf("%s: a %d-row tree, path %s; golden reproduced\n", dir.c_str(), L.f.R, join(L.f.path, 0).c_str());
  const Out o = run<float>(L.f);  // the same expressions in fp32: about the device's arithmetic, not its order
  YCmp ca, cb;
  ca.run(o.ya, L.ya);
  cb.run(o.yb, L.yb);
  const double se = s_err(o.sb, L.sb);
  std::printf("  fp32 restatement: core a %s | core b %s | S after b %.3e (bound %.0e) %s | window b %s\n", ca.text().c_str(), cb.text().c_str(), se, kTolS,
              se <= kTolS ? "ok" : "FAIL", o.wb == L.wb ? "exact" : "FAIL");
  const bool ok = ca.ok() && cb.ok() && se <= kTolS && o.wb == L.wb;
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}

int cmd_compare(const std::string &dir, const std::string &out) {
  Loaded L;
  if (!load(dir, L)) return 1;
  const size_t R = static_cast<size_t>(L.f.R);
  auto rd = [&](const char *n, size_t bytes) {
    std::vector<uint8_t> b = read_file(out + "/" + n);
    if (b.size() != bytes) std::fprintf(stderr, "%s/%s: %zu bytes, want %zu\n", out.c_str(), n, b.size(), bytes);
    return b;
  };
  const auto ya = as_vec<uint16_t>(rd("core_a.u16le", R * kVW * 2)), yb = as_vec<uint16_t>(rd("core_b.u16le", kVW * 2));
  const auto sa = as_vec<float>(rd("s_a.f32le", static_cast<size_t>(kSE) * 4)), sb = as_vec<float>(rd("s_b.f32le", static_cast<size_t>(kSE) * 4));
  const auto wa = as_vec<uint16_t>(rd("win_a.u16le", 3ull * kCC * 2)), wb = as_vec<uint16_t>(rd("win_b.u16le", 3ull * kCC * 2));
  if (ya.size() != R * kVW || yb.size() != kVW || sa.size() != static_cast<size_t>(kSE) || sb.size() != static_cast<size_t>(kSE) || wa.size() != 3ull * kCC ||
      wb.size() != 3ull * kCC)
    return 1;
  YCmp ca, cb;
  ca.run(ya, L.ya);
  cb.run(yb, L.yb);
  const double se = s_err(sb, L.sb);
  const bool sa_ok = std::equal(sa.begin(), sa.end(), L.f.S0.begin(), [](float a, float b) { return u_of(a) == u_of(b); });
  const bool wa_ok = wa == L.f.win0, wb_ok = wb == L.wb;
  std::printf("%s vs %s:\n  step a (tree) core %s\n  step a state %s, window %s\n  step b (path replay + commit) core %s\n  step b state %.3e (bound %.0e) %s, window %s\n",
              out.c_str(), dir.c_str(), ca.text().c_str(), sa_ok ? "unchanged (exact)" : "CHANGED (FAIL)", wa_ok ? "exact" : "FAIL", cb.text().c_str(), se, kTolS,
              se <= kTolS ? "ok" : "FAIL", wb_ok ? "exact" : "FAIL");
  if (!ca.ok()) {  // the worst rows
    for (size_t j = 0; j < R; ++j) {
      YCmp c;
      c.run(std::vector<uint16_t>(ya.begin() + j * kVW, ya.begin() + (j + 1) * kVW), std::vector<uint16_t>(L.ya.begin() + j * kVW, L.ya.begin() + (j + 1) * kVW));
      std::printf("    row %zu (parent %d): %s\n", j, L.f.par[j], c.text().c_str());
    }
  }
  const bool ok = ca.ok() && cb.ok() && sa_ok && wa_ok && se <= kTolS && wb_ok;
  std::printf("%s\n", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char **argv) {
  const std::string c = argc > 1 ? argv[1] : "";
  if (c == "make" && argc == 7) return cmd_make(argv[2], argv[3], argv[4], std::atoi(argv[5]), std::strtoull(argv[6], nullptr, 10));
  if (c == "cpu" && argc == 3) return cmd_cpu(argv[2]);
  if (c == "compare" && argc == 4) return cmd_compare(argv[2], argv[3]);
  std::fprintf(stderr,
               "usage: gdn_tree_ref make DIR ID PARENTS NODE SEED   (PARENTS of rows 1..: 0,1,2,0,4,5,6)\n"
               "       gdn_tree_ref cpu DIR\n"
               "       gdn_tree_ref compare DIR OUT_DIR\n");
  return 2;
}
