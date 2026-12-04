// Gate H1 (docs/qwen4-executor.md P1): the qwen38 host references, composed into a whole forward pass, against
// transformers' Qwen4MoeForCausalLM on a tiny synthetic qwen4_moe (scripts/qwen4-golden.py: hidden 256, 8 layers,
// 16 q / 2 kv heads x 256, 2 key / 4 value GDN heads, 16 experts top-4, HC rank 32, PLE at layer 1, budget 16, MTP).
//
// XEN_QWEN4_GOLDEN=DIR (DIR/model = the checkpoint, DIR/golden.safetensors = the dumps); skipped when unset.
// Two passes per prompt:
//   teacher-forced: every module runs on the golden input of that module; its output is compared with the golden output
//                   (per module: the fraction of values within one bf16 step, the largest step count, the worst
//                   difference relative to the reference's rms), the n-gram row ids, the routes and the QSA selections
//                   compared exactly;
//   free-running:   the whole chain on its own outputs: final logits and the greedy ids.
// The references: kernels/residual/hc.hpp hc_mix_ref, kernels/embed/ple_ref.hpp, kernels/linear_attention/gdn.hpp
// gdn_ref_*, kernels/attention/qsa_ref.hpp, kernels/moe/moe.hpp moe_ref; the MTP fusion as arch/qwen38 MTP
// (tools/mtp_ref): e = bf16(gemma_rms(embed(x[p+1]))), hn = bf16(gemma_rms(h_p)) over all S x H, x_s = bf16(bf16(e Wfe^T) +
// bf16(hn_s Wfh^T)).
// Needs no device (SYCL-compiled only because the references live in the kernels' translation units).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <filesystem>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/qwen38/arch.hpp"
#include "xenithium/kernels/attention/qsa_ref.hpp"
#include "xenithium/kernels/embed/ple_ref.hpp"
#include "xenithium/kernels/linear_attention/gdn.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/residual/hc.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"

namespace k = xenithium::kernels;
namespace m = xenithium::model;
using Vec = std::vector<float>;

namespace {

int g_fail = 0;
void expect(bool ok, const std::string &what) {
  std::printf("%s %s\n", ok ? "[ OK ]" : "[FAIL]", what.c_str());
  if (!ok) ++g_fail;
}

float bfr(double v) { return k::bf16_value(k::bf16_bits(static_cast<float>(v))); }
float sigm(float x) { return 1.f / (1.f + std::exp(-x)); }

// ---- safetensors reading ----
struct File {
  std::string path;
  std::map<std::string, m::TensorInfo> t;
  explicit File(const std::string &p) : path(p) {
    m::ShardInfo sh;
    for (auto &ti : m::read_safetensors_header(p, &sh)) t[ti.name] = ti;
  }
  bool has(const std::string &n) const { return t.count(n) != 0; }
};
std::vector<uint8_t> raw(const std::string &path, const m::TensorInfo &ti) {
  std::vector<uint8_t> b(ti.bytes);
  std::ifstream f(path, std::ios::binary);
  f.seekg(static_cast<std::streamoff>(ti.offset));
  f.read(reinterpret_cast<char *>(b.data()), static_cast<std::streamsize>(b.size()));
  if (!f) throw std::runtime_error("short read of " + ti.name);
  return b;
}
Vec floats(const std::string &path, const m::TensorInfo &ti) {
  const auto b = raw(path, ti);
  Vec v(static_cast<size_t>(ti.numel()));
  if (ti.dtype == m::DType::bf16) {
    for (size_t i = 0; i < v.size(); ++i) {
      uint16_t h;
      std::memcpy(&h, b.data() + 2 * i, 2);
      v[i] = k::bf16_value(h);
    }
  } else if (ti.dtype == m::DType::f32) {
    std::memcpy(v.data(), b.data(), v.size() * 4);
  } else if (ti.dtype == m::DType::i64) {
    for (size_t i = 0; i < v.size(); ++i) {
      int64_t x;
      std::memcpy(&x, b.data() + 8 * i, 8);
      v[i] = static_cast<float>(x);
    }
  } else {
    throw std::runtime_error("unsupported dtype " + ti.dtype_str + " of " + ti.name);
  }
  return v;
}
std::vector<int64_t> ints(const std::string &path, const m::TensorInfo &ti) {
  if (ti.dtype == m::DType::i32) {
    const auto b = raw(path, ti);
    std::vector<int64_t> v(b.size() / 4);
    for (size_t i = 0; i < v.size(); ++i) {
      int32_t x;
      std::memcpy(&x, b.data() + 4 * i, 4);
      v[i] = x;
    }
    return v;
  }
  if (ti.dtype != m::DType::i64) throw std::runtime_error(ti.name + " is not I64 / I32");
  const auto b = raw(path, ti);
  std::vector<int64_t> v(b.size() / 8);
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}

struct Ckpt {
  m::Checkpoint ck;
  explicit Ckpt(const std::string &dir) : ck(m::Checkpoint::open(dir)) {}
  Vec f(const std::string &n) const {
    const auto &ti = ck.at(n);
    return floats(ck.shards().at(ti.shard).path, ti);
  }
  std::vector<int64_t> i(const std::string &n) const {
    const auto &ti = ck.at(n);
    return ints(ck.shards().at(ti.shard).path, ti);
  }
  bool has(const std::string &n) const { return ck.find(n) != nullptr; }
  // bytes [r * row_bytes, (r + 1) * row_bytes) of a 2-D tensor
  std::vector<uint8_t> row(const std::string &n, int64_t r) const {
    const auto &ti = ck.at(n);
    const uint64_t rb = ti.bytes / static_cast<uint64_t>(ti.dim(0));
    m::TensorInfo one = ti;
    one.offset = ti.offset + static_cast<uint64_t>(r) * rb;
    one.bytes = rb;
    return raw(ck.shards().at(ti.shard).path, one);
  }
  // one bf16 row as floats
  Vec row_bf16(const std::string &n, int64_t r) const {
    const auto b = row(n, r);
    Vec v(b.size() / 2);
    for (size_t j = 0; j < v.size(); ++j) {
      uint16_t h;
      std::memcpy(&h, b.data() + 2 * j, 2);
      v[j] = k::bf16_value(h);
    }
    return v;
  }
  // An FP8 block-scaled matrix [n][k] (F8_E4M3 + F32 weight_scale_inv [n / B][k / B]) as exact floats code x scale (the
  // engine's W8A16: the widened code times the block scale, no bf16 rounding of the product).
  Vec fp8(const std::string &w, const std::string &sname, int B) const {
    const auto &ti = ck.at(w);
    const auto b = raw(ck.shards().at(ti.shard).path, ti);
    const Vec sc = f(sname);
    const int64_t n = ti.dim(0), kd = ti.dim(1), sk = (kd + B - 1) / B;
    Vec v(static_cast<size_t>(n * kd));
    for (int64_t r = 0; r < n; ++r)
      for (int64_t c = 0; c < kd; ++c) v[static_cast<size_t>(r * kd + c)] = e4m3(b[static_cast<size_t>(r * kd + c)]) * sc[static_cast<size_t>((r / B) * sk + c / B)];
    return v;
  }
  static float e4m3(uint8_t x) {
    const int s = x >> 7, e = (x >> 3) & 15, mt = x & 7;
    const float v = e ? std::ldexp(1.f + mt / 8.f, e - 7) : std::ldexp(mt / 8.f, -6);
    return s ? -v : v;
  }
};

// ---- comparison ----
// one bf16 step of the larger magnitude (exponent of x, 7 mantissa bits)
double step_of(double x) {
  x = std::fabs(x);
  if (x == 0) return std::ldexp(1.0, -133);
  int e;
  std::frexp(x, &e);
  return std::ldexp(1.0, e - 8);
}
struct Cmp {
  size_t n = 0, within1 = 0;
  double max_steps = 0, worst_rel = 0;  // worst |d| / max(|ref|, rms(ref))
  double e2 = 0, r2 = 0;  // sum of squared differences / of squared references (normwise error)
  double rel() const { return r2 > 0 ? std::sqrt(e2 / r2) : 0; }
  void add(const float *got, const float *ref, size_t cnt) {
    for (size_t i = 0; i < cnt; ++i) e2 += (static_cast<double>(got[i]) - ref[i]) * (static_cast<double>(got[i]) - ref[i]), r2 += static_cast<double>(ref[i]) * ref[i];
    double ss = 0;
    for (size_t i = 0; i < cnt; ++i) ss += static_cast<double>(ref[i]) * ref[i];
    const double rms = std::sqrt(ss / std::max<size_t>(cnt, 1));
    for (size_t i = 0; i < cnt; ++i) {
      const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
      const double st = d / step_of(std::max(std::fabs(static_cast<double>(got[i])), std::fabs(static_cast<double>(ref[i]))));
      ++n;
      if (st <= 1.0 + 1e-9) ++within1;
      max_steps = std::max(max_steps, st);
      worst_rel = std::max(worst_rel, d / std::max(std::fabs(static_cast<double>(ref[i])), rms));
    }
  }
  double frac() const { return n ? static_cast<double>(within1) / n : 1.0; }
};
std::map<std::string, Cmp> g_cmp;  // per module kind, over prompts / layers: ours vs the reference forward
std::map<std::string, Cmp> g_tf;  // the same for transformers' bf16 chain vs the reference forward (the yardstick)
std::map<std::string, std::pair<int, int>> g_exact;  // per kind: (equal, total)

void exact(const std::string &kind, bool eq) {
  auto &e = g_exact[kind];
  e.second++;
  if (eq) e.first++;
}

// ---- model ----
struct Model {
  xenithium::arch::qwen38::Config c;
  Ckpt w;
  k::HcShape hs;
  explicit Model(const std::string &dir) : c(xenithium::arch::qwen38::Config::parse(m::ModelConfig::load(dir))), w(dir) {
    hs = k::HcShape{c.hc, c.hidden, c.hc_lowrank, static_cast<float>(c.rms_eps)};
  }
};

// y [rows][n] = bf16(x [rows][k] . W^T), W [n][k] float, sums in double
Vec gemm(const Vec &x, int rows, const Vec &W, int n, int kd) {
  Vec y(static_cast<size_t>(rows) * n);
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < n; ++j) {
      double s = 0;
      const float *a = x.data() + static_cast<size_t>(r) * kd, *b = W.data() + static_cast<size_t>(j) * kd;
      for (int i = 0; i < kd; ++i) s += static_cast<double>(a[i]) * b[i];
      y[static_cast<size_t>(r) * n + j] = bfr(s);
    }
  return y;
}
// Gemma RMSNorm (1 + w), fp32 math, bf16 out (hc.cpp's form: fma(y, w, y))
void gemma_rms(const float *x, const float *w, int n, float eps, float *out) {
  double ss = 0;
  for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
  const float rr = 1.f / std::sqrt(static_cast<float>(ss / n) + eps);
  for (int i = 0; i < n; ++i) {
    const float y = x[i] * rr;
    out[i] = bfr(std::fma(y, w[i], y));
  }
}
std::vector<uint16_t> bits(const Vec &v) {
  std::vector<uint16_t> b(v.size());
  for (size_t i = 0; i < v.size(); ++i) b[i] = k::bf16_bits(v[i]);
  return b;
}
Vec vals(const std::vector<uint16_t> &b) {
  Vec v(b.size());
  for (size_t i = 0; i < b.size(); ++i) v[i] = k::bf16_value(b[i]);
  return v;
}

struct Mixer {
  std::vector<uint16_t> norm;
  Vec down, up;  // down: [R (+ S inject rows)][W]
  int dn = 0;
};
Mixer mixer(const Model &M, const std::string &pre, bool inject) {
  Mixer x;
  x.norm = bits(M.w.f(pre + "hc_norm.weight"));
  x.down = M.w.f(pre + "input_mix_weight_down.weight");
  x.up = M.w.f(pre + "input_mix_weight_up.weight");
  x.dn = M.c.hc_lowrank;
  if (inject) {
    const Vec inj = M.w.f(pre + "block_inject_weight.weight");
    x.down.insert(x.down.end(), inj.begin(), inj.end());
    x.dn += M.c.hc;
  }
  return x;
}
// res [rows][S H] (updated in place when block), block [rows][H], inj [rows][S] logits: -> out [rows][H], lora [rows][dn]
Vec run_mixer(const Model &M, const Mixer &x, int rows, Vec &res, const Vec *block, const Vec *inj, Vec *lora) {
  const int W = M.hs.width(), H = M.c.hidden;
  auto rb = bits(res);
  std::vector<uint16_t> blk = block ? bits(*block) : std::vector<uint16_t>{}, xn(static_cast<size_t>(rows) * W), out(static_cast<size_t>(rows) * H);
  Vec lo(static_cast<size_t>(rows) * x.dn);
  k::RefMatrix d{x.down.data(), nullptr, x.dn, W}, u{x.up.data(), nullptr, W, M.c.hc_lowrank};
  k::hc_mix_ref(M.hs, rows, rb.data(), block ? blk.data() : nullptr, inj ? inj->data() : nullptr, x.norm.data(), d, u, xn.data(), lo.data(), out.data());
  res = vals(rb);
  if (lora) *lora = lo;
  return vals(out);
}
// inject logits [rows][S] (columns R.. of the down output) and the weights 2 sigmoid(bf16(l) / S) as bf16
Vec inj_logits(const Model &M, const Vec &lora, int rows) {
  const int S = M.c.hc, R = M.c.hc_lowrank, dn = R + S;
  Vec l(static_cast<size_t>(rows) * S);
  for (int r = 0; r < rows; ++r)
    for (int s = 0; s < S; ++s) l[static_cast<size_t>(r) * S + s] = lora[static_cast<size_t>(r) * dn + R + s];
  return l;
}
Vec inj_weights(const Model &M, const Vec &logits) {
  Vec w(logits.size());
  for (size_t i = 0; i < w.size(); ++i) w[i] = bfr(2.f * sigm(bfr(logits[i]) / static_cast<float>(M.c.hc)));
  return w;
}
// the engine's combine: bf16(res + block * w) (fma, one rounding)
Vec combine(const Model &M, int rows, const Vec &res, const Vec &block, const Vec &inj_l) {
  const int S = M.c.hc, H = M.c.hidden;
  Vec out(res.size());
  for (int r = 0; r < rows; ++r)
    for (int s = 0; s < S; ++s) {
      const float mul = 2.f * sigm(bfr(inj_l[static_cast<size_t>(r) * S + s]) / static_cast<float>(S));
      for (int i = 0; i < H; ++i) {
        const size_t at = (static_cast<size_t>(r) * S + s) * H + i;
        out[at] = bfr(std::fma(block[static_cast<size_t>(r) * H + i], mul, res[at]));
      }
    }
  return out;
}

// ---- GDN ----
Vec run_gdn(const Model &M, int l, const Vec &x, int T) {
  const auto &c = M.c;
  k::GdnShape s{c.hidden, c.lin_k_heads, c.lin_v_heads, c.lin_k_dim, c.lin_v_dim, 1, 0, static_cast<float>(c.rms_eps)};
  const std::string p = std::string(xenithium::arch::qwen38::kPrefix) + "layers." + std::to_string(l) + ".linear_attn.";
  k::GdnRefWeights w;
  w.qkvz = M.w.f(p + "in_proj_qkv.weight");
  const Vec z = M.w.f(p + "in_proj_z.weight");
  w.qkvz.insert(w.qkvz.end(), z.begin(), z.end());
  w.ab = M.w.f(p + "in_proj_a.weight");
  const Vec b = M.w.f(p + "in_proj_b.weight");
  w.ab.insert(w.ab.end(), b.begin(), b.end());
  w.out = M.w.f(p + "out_proj.weight");
  w.conv = M.w.f(p + "conv1d.weight");
  w.a_log = M.w.f(p + "A_log");
  w.dt_bias = M.w.f(p + "dt_bias");
  w.norm = M.w.f(p + "norm.weight");
  k::GdnRefState st;
  st.reset(s);
  Vec out(static_cast<size_t>(T) * c.hidden), qkvz(s.qkvz_n()), ab(s.ab_n()), o(s.val_w()), y(s.val_w());
  std::vector<double> part(c.hidden);
  for (int t = 0; t < T; ++t) {
    k::gdn_ref_proj(s, w, x.data() + static_cast<size_t>(t) * c.hidden, qkvz.data(), ab.data());
    k::gdn_ref_core(s, w, st, qkvz.data(), ab.data(), o.data(), y.data());
    k::gdn_ref_out(s, w, y.data(), part.data());
    for (int i = 0; i < c.hidden; ++i) out[static_cast<size_t>(t) * c.hidden + i] = bfr(part[i]);
  }
  return out;
}

// ---- QSA (prefix: "...layers.L.self_attn." or "mtp.layers.0.self_attn.") ----
struct QsaOut {
  Vec out;
  std::vector<std::vector<int>> blocks;  // selected blocks per position (ascending)
  std::vector<double> gap;  // relative gap between the k-th and (k+1)-th block score (inf: every block selected)
};
constexpr double kTieRel = 1.0 / 128;
QsaOut run_qsa(const Model &M, const std::string &p, const Vec &x, int T, const std::vector<uint16_t> &rope) {
  const auto &c = M.c;
  const int H = c.hidden, D = c.head_dim, HQ = c.q_heads, HK = c.kv_heads, G = HQ / HK, ID = c.idx_head_dim, IH = c.idx_heads;
  const int topb = c.idx_budget / c.idx_compress;
  const float eps = static_cast<float>(c.rms_eps);
  const Vec q = gemm(x, T, M.w.f(p + "q_proj.weight"), 2 * HQ * D, H), kk = gemm(x, T, M.w.f(p + "k_proj.weight"), HK * D, H),
            v = gemm(x, T, M.w.f(p + "v_proj.weight"), HK * D, H), iqk = gemm(x, T, M.w.f(p + "indexer.index_qk_proj.weight"), (IH + 1) * ID, H);
  const Vec qn = M.w.f(p + "q_norm.weight"), kn = M.w.f(p + "k_norm.weight"), iqn = M.w.f(p + "indexer.q_layernorm.weight"),
            ikn = M.w.f(p + "indexer.k_layernorm.weight");
  Vec Q(static_cast<size_t>(T) * HQ * D), K(static_cast<size_t>(T) * HK * D), IQ(static_cast<size_t>(T) * IH * ID), IK(static_cast<size_t>(T) * ID);
  for (int t = 0; t < T; ++t) {
    const uint16_t *rr = rope.data() + static_cast<size_t>(t) * k::kQsaRopeRow;
    for (int h = 0; h < HQ; ++h)
      k::qsa_ref_norm_rope(q.data() + (static_cast<size_t>(t) * HQ + h) * 2 * D, qn.data(), D, rr, eps, Q.data() + (static_cast<size_t>(t) * HQ + h) * D);
    for (int h = 0; h < HK; ++h)
      k::qsa_ref_norm_rope(kk.data() + (static_cast<size_t>(t) * HK + h) * D, kn.data(), D, rr, eps, K.data() + (static_cast<size_t>(t) * HK + h) * D);
    for (int h = 0; h < IH; ++h)
      k::qsa_ref_norm_rope(iqk.data() + static_cast<size_t>(t) * (IH + 1) * ID + h * ID, iqn.data(), ID, rr, eps, IQ.data() + (static_cast<size_t>(t) * IH + h) * ID);
    std::copy_n(iqk.data() + static_cast<size_t>(t) * (IH + 1) * ID + IH * ID, ID, IK.data() + static_cast<size_t>(t) * ID);
  }
  // compressed keys of the complete blocks
  const int nb = T / c.idx_compress;
  Vec KC(static_cast<size_t>(nb) * ID);
  for (int b = 0; b < nb; ++b)
    k::qsa_ref_compress(IK.data() + static_cast<size_t>(b) * 4 * ID, ikn.data(), rope.data() + static_cast<size_t>(b) * 4 * k::kQsaRopeRow, eps,
                        KC.data() + static_cast<size_t>(b) * ID);
  QsaOut r;
  Vec att(static_cast<size_t>(T) * HQ * D);
  std::vector<float> Ks, Vs;
  std::vector<double> o(D);
  Vec go(D);
  for (int t = 0; t < T; ++t) {
    const int nblk = (t + 1) / c.idx_compress;
    std::vector<int> blocks(nblk);
    std::iota(blocks.begin(), blocks.end(), 0);
    double gap = INFINITY;
    if (nblk > topb) {
      std::vector<double> sc(nblk);
      for (int b = 0; b < nblk; ++b) sc[b] = k::qsa_ref_score(IQ.data() + static_cast<size_t>(t) * IH * ID, KC.data() + static_cast<size_t>(b) * ID);
      std::stable_sort(blocks.begin(), blocks.end(), [&](int a, int b) { return sc[a] > sc[b]; });
      gap = (sc[blocks[topb - 1]] - sc[blocks[topb]]) / std::max(std::fabs(sc[blocks[topb - 1]]), 1e-30);
      blocks.resize(topb);
      std::sort(blocks.begin(), blocks.end());
    }
    r.blocks.push_back(blocks);
    r.gap.push_back(gap);
    const auto toks = k::qsa_ref_tokens(blocks, t);
    for (int h = 0; h < HQ; ++h) {
      const int kvh = h / G;
      Ks.resize(toks.size() * D), Vs.resize(toks.size() * D);
      for (size_t j = 0; j < toks.size(); ++j) {
        std::copy_n(K.data() + (static_cast<size_t>(toks[j]) * HK + kvh) * D, D, Ks.data() + j * D);
        std::copy_n(v.data() + (static_cast<size_t>(toks[j]) * HK + kvh) * D, D, Vs.data() + j * D);
      }
      k::qsa_ref_attend(Q.data() + (static_cast<size_t>(t) * HQ + h) * D, static_cast<int>(toks.size()), Ks.data(), Vs.data(), o.data());
      k::qsa_ref_gate(o.data(), q.data() + (static_cast<size_t>(t) * HQ + h) * 2 * D + D, go.data());
      std::copy_n(go.data(), D, att.data() + (static_cast<size_t>(t) * HQ + h) * D);
    }
  }
  r.out = gemm(att, T, M.w.f(p + "o_proj.weight"), H, HQ * D);
  return r;
}
// the golden selection's blocks per position: tokens of the first budget entries / compress (the open block's tail after)
std::vector<std::vector<int>> golden_blocks(const std::vector<int64_t> &sel, int T, int budget, int compress) {
  const int w = static_cast<int>(sel.size()) / T;
  std::vector<std::vector<int>> out(T);
  for (int t = 0; t < T; ++t) {
    std::set<int> b;
    for (int j = 0; j < budget; ++j)
      if (sel[static_cast<size_t>(t) * w + j] >= 0) b.insert(static_cast<int>(sel[static_cast<size_t>(t) * w + j] / compress));
    out[t].assign(b.begin(), b.end());
  }
  return out;
}

// ---- MoE ----
struct MoeW {
  k::MoeRefWeights w;
  std::vector<k::MoeRefExpert> ex;
};
MoeW moe_weights(const Model &M, const std::string &p, const Vec &x, int rows) {
  const auto &c = M.c;
  const int H = c.hidden, I = c.moe_inter, E = c.experts;
  MoeW r;
  r.w.router = M.w.f(p + "gate.weight");
  r.w.shared_gate = M.w.f(p + "shared_expert_gate.weight");
  r.w.s_gate = M.w.f(p + "shared_expert.gate_proj.weight");
  r.w.s_up = M.w.f(p + "shared_expert.up_proj.weight");
  r.w.s_down = M.w.f(p + "shared_expert.down_proj.weight");  // [H][SI]
  r.ex.resize(E);
  r.w.experts.assign(E, nullptr);
  std::set<int> need;
  {
    k::MoeShape ms{H, I, E, c.topk, c.shared_inter, 1, 0};
    k::MoeRefOut ro;
    k::moe_route_ref(ms, rows, x.data(), r.w, ro);
    need.insert(ro.ids.begin(), ro.ids.end());
  }
  auto put = [&](int e, const float *g, const float *u, const float *d) {  // g, u [I][H], d [H][I] (rows = outputs)
    auto &xe = r.ex[e];
    xe.gate.resize(static_cast<size_t>(H) * I), xe.up.resize(static_cast<size_t>(H) * I), xe.down.resize(static_cast<size_t>(I) * H);
    for (int j = 0; j < I; ++j)
      for (int i = 0; i < H; ++i) {
        xe.gate[static_cast<size_t>(i) * I + j] = g[static_cast<size_t>(j) * H + i];
        xe.up[static_cast<size_t>(i) * I + j] = u[static_cast<size_t>(j) * H + i];
      }
    for (int o = 0; o < H; ++o)
      for (int j = 0; j < I; ++j) xe.down[static_cast<size_t>(j) * H + o] = d[static_cast<size_t>(o) * I + j];
    r.w.experts[e] = &xe;
  };
  if (M.w.has(p + "experts.gate_up_proj")) {  // fused BF16 [E][2I][H], [E][H][I]
    const Vec gu = M.w.f(p + "experts.gate_up_proj"), dn = M.w.f(p + "experts.down_proj");
    for (int e : need)
      put(e, gu.data() + static_cast<size_t>(e) * 2 * I * H, gu.data() + (static_cast<size_t>(e) * 2 * I + I) * H, dn.data() + static_cast<size_t>(e) * H * I);
  } else {  // per-expert FP8 blocks
    for (int e : need) {
      const std::string q = p + "experts." + std::to_string(e) + ".";
      const Vec g = M.w.fp8(q + "gate_proj.weight", q + "gate_proj.weight_scale_inv", c.fp8_block),
                u = M.w.fp8(q + "up_proj.weight", q + "up_proj.weight_scale_inv", c.fp8_block),
                d = M.w.fp8(q + "down_proj.weight", q + "down_proj.weight_scale_inv", c.fp8_block);
      put(e, g.data(), u.data(), d.data());
    }
  }
  return r;
}

// ---- golden ----
struct Golden {
  File f;
  std::unique_ptr<File> tf;  // transformers' bf16 run when f is the fp32 one
  explicit Golden(const std::string &p, const std::string &bf16 = "") : f(p) {
    if (!bf16.empty()) tf = std::make_unique<File>(bf16);
  }
  Vec v(const std::string &n) const { return floats(f.path, f.t.at(n)); }
  std::vector<int64_t> i(const std::string &n) const { return ints(f.path, f.t.at(n)); }
  bool has(const std::string &n) const { return f.has(n); }
};

const Golden *g_golden = nullptr;
// ours vs the golden tensor `key`; with the bf16 yardstick, also transformers-bf16 vs the same tensor
void cmpk(const std::string &kind, const Vec &got, const std::string &key, const std::vector<int> *skip_rows = nullptr) {
  Vec ref = g_golden->v(key);
  if (got.size() != ref.size()) throw std::runtime_error(kind + ": size " + std::to_string(got.size()) + " vs " + std::to_string(ref.size()));
  Vec g2 = got;
  Vec tf;
  if (g_golden->tf) tf = floats(g_golden->tf->path, g_golden->tf->t.at(key));
  if (skip_rows && !skip_rows->empty()) {  // rows decided by a tie (a route or a selection): left out of both
    const size_t rows = skip_rows->size(), w = ref.size() / rows;
    Vec a, b, c;
    for (size_t r = 0; r < rows; ++r)
      if (!(*skip_rows)[r]) {
        a.insert(a.end(), g2.begin() + r * w, g2.begin() + (r + 1) * w);
        b.insert(b.end(), ref.begin() + r * w, ref.begin() + (r + 1) * w);
        if (!tf.empty()) c.insert(c.end(), tf.begin() + r * w, tf.begin() + (r + 1) * w);
      }
    g2 = a, ref = b, tf = c;
  }
  g_cmp[kind].add(g2.data(), ref.data(), g2.size());
  if (!tf.empty()) g_tf[kind].add(tf.data(), ref.data(), tf.size());
}
void cmp(const std::string &kind, const Vec &got, const Vec &ref) {
  if (got.size() != ref.size()) throw std::runtime_error(kind + ": size " + std::to_string(got.size()) + " vs " + std::to_string(ref.size()));
  g_cmp[kind].add(got.data(), ref.data(), got.size());
}

// One prompt: teacher = golden inputs per module; returns the final logits [T][V].
Vec run_prompt(const Model &M, const Golden &G, const std::string &pn, bool teacher) {
  const auto &c = M.c;
  const int H = c.hidden, S = c.hc, W = S * H, V = static_cast<int>(c.vocab);
  const std::string P = pn + ".";
  const auto ids = G.i(P + "ids");
  const int T = static_cast<int>(ids.size());
  const auto rope = k::qsa_rope_table(T + 8, k::kQsaRot, c.rope_theta, k::QsaYarn{});
  const std::string LM = xenithium::arch::qwen38::kPrefix;
  const std::string tag = teacher ? "" : "free.";
  // embedding -> 4 streams
  Vec x(static_cast<size_t>(T) * W);
  for (int t = 0; t < T; ++t) {
    const Vec e = M.w.row_bf16(LM + "embed_tokens.weight", ids[t]);
    for (int s = 0; s < S; ++s) std::copy_n(e.data(), H, x.data() + (static_cast<size_t>(t) * S + s) * H);
  }
  // PLE state
  const auto L = k::PleLayout::derive(c.vocab, c.ngram, c.heads_per_ngram, c.ngram_vocab_base, c.ple_seed, 0, c.ple_divisor, c.eos.at(0));
  for (int l = 0; l < c.layers; ++l) {
    const std::string gl = P + "L" + std::to_string(l) + ".", wl = LM + "layers." + std::to_string(l) + ".";
    if (teacher) x = G.v(gl + "in");
    else cmpk(tag + "layer input", x, gl + "in");
    if (l == c.ple_layer) {
      // n-gram ids
      std::vector<int64_t> rid(static_cast<size_t>(T) * L.heads);
      k::PleContext ctx;
      ctx.reset(L);
      for (int t = 0; t < T; ++t) {
        k::ple_ngram_ids(L, ids[t], ctx.prev.data(), rid.data() + static_cast<size_t>(t) * L.heads);
        ctx.push(L, ids[t]);
      }
      exact("ple n-gram row ids", rid == G.i(gl + "ngram_ids"));
      // the rows from the shards, one row read per id
      const int hd = c.ple_head_dim();
      const std::string tp = wl + "ple.ple_embedding.ngram_embedding.";
      const int64_t rps = M.w.ck.at(tp + "shard_0.weight").dim(0);
      const bool f8 = M.w.ck.at(tp + "shard_0.weight").dtype == m::DType::f8_e4m3;
      std::array<uint16_t, 256> lut{};
      if (f8) lut = k::ple_fp8_lut(k::bf16_bits(M.w.f(tp + "weight_scale")[0]));
      Vec e(static_cast<size_t>(T) * c.ple_dim);
      for (size_t j = 0; j < rid.size(); ++j) {
        const std::string sn = tp + "shard_" + std::to_string(rid[j] / rps) + ".weight";
        if (f8) {
          const auto b = M.w.row(sn, rid[j] % rps);
          for (int i = 0; i < hd; ++i) e[j * hd + i] = k::bf16_value(lut[b[i]]);
        } else {
          const Vec rr = M.w.row_bf16(sn, rid[j] % rps);
          std::copy_n(rr.data(), hd, e.data() + j * hd);
        }
      }
      Vec kvw = M.w.f(wl + "ple.key_proj.weight");
      const Vec vw = M.w.f(wl + "ple.value_proj.weight");
      const Vec key = gemm(e, T, kvw, W, c.ple_dim), val = gemm(e, T, vw, H, c.ple_dim);
      const Vec nk = M.w.f(wl + "ple.norm_key.weight"), nq = M.w.f(wl + "ple.norm_query.weight"), ncw = M.w.f(wl + "ple.norm_conv.weight"),
                cw = M.w.f(wl + "ple.conv1d.weight");
      Vec gated(static_cast<size_t>(T) * W), normed(static_cast<size_t>(T) * W), res = x;
      for (int t = 0; t < T; ++t)
        k::ple_ref_gate(H, S, key.data() + static_cast<size_t>(t) * W, val.data() + static_cast<size_t>(t) * H, x.data() + static_cast<size_t>(t) * W, nk.data(),
                        nq.data(), ncw.data(), static_cast<float>(c.rms_eps), gated.data() + static_cast<size_t>(t) * W, normed.data() + static_cast<size_t>(t) * W);
      for (int t = 0; t < T; ++t) {
        const float *taps[k::kPleTaps];
        for (int j = 0; j < k::kPleTaps; ++j) {
          const int tt = t - (k::kPleTaps - 1 - j) * k::kPleDil;
          taps[j] = tt >= 0 ? normed.data() + static_cast<size_t>(tt) * W : nullptr;
        }
        k::ple_ref_conv(W, taps, cw.data(), gated.data() + static_cast<size_t>(t) * W, res.data() + static_cast<size_t>(t) * W);
      }
      // golden: in + ple (one bf16 add)
      const Vec gin = G.v(gl + "in"), gple = G.v(gl + "ple");
      Vec want(gin.size());
      for (size_t i = 0; i < want.size(); ++i) want[i] = bfr(static_cast<double>(gin[i]) + gple[i]);
      cmp(tag + "ple block (res + ple)", res, want);
      x = teacher ? want : res;
    }
    // attention mixer (no pending block: the previous layer's MLP combine is in L.in)
    const Mixer am = mixer(M, wl + "attn_hyper_connection.", true), mm = mixer(M, wl + "mlp_hyper_connection.", true);
    Vec res = x, lora;
    Vec u = run_mixer(M, am, T, res, nullptr, nullptr, &lora);
    cmpk(tag + "hc mix (block input)", u, gl + "attn_mix");
    const Vec al = inj_logits(M, lora, T);
    cmpk(tag + "hc injection weights", inj_weights(M, al), gl + "attn_inj");
    if (teacher) u = G.v(gl + "attn_mix");
    Vec y;
    if (!c.full_attention[l]) {
      y = run_gdn(M, l, u, T);
      cmpk(tag + "gdn block", y, gl + "attn_out");
    } else {
      auto q = run_qsa(M, wl + "self_attn.", u, T, rope);
      const auto gb = golden_blocks(G.i(gl + "sel"), T, c.idx_budget, c.idx_compress);
      int same = 0, ties = 0;
      std::vector<int> skip(T, 0);
      for (int t = 0; t < T; ++t) {
        if (q.blocks[t] == gb[t]) {
          ++same;
          continue;
        }
        skip[t] = 1;
        ties += q.gap[t] < kTieRel;  // our k-th and (k+1)-th block scores within 2^-7 of each other
      }
      exact(tag + "qsa selected blocks (positions)", same + ties == T);
      if (same != T)
        std::printf("       %s%s L%d: %d / %d positions select the golden blocks, %d of the others at a score tie (< 2^-7 apart)%s\n", tag.c_str(),
                    pn.c_str(), l, same, T, ties, same + ties == T ? "" : "  <-- NOT a tie");
      cmpk(tag + "qsa block", q.out, gl + "attn_out", &skip);
      y = q.out;
    }
    if (teacher) y = G.v(gl + "attn_out");
    // MLP mixer with the attention combine pending
    Vec res2 = res, lora2;
    Vec u2 = run_mixer(M, mm, T, res2, &y, &al, &lora2);
    cmpk(tag + "hc combine (state after the block)", res2, gl + "mid");
    cmpk(tag + "hc mix (block input)", u2, gl + "mlp_mix");
    const Vec ml = inj_logits(M, lora2, T);
    cmpk(tag + "hc injection weights", inj_weights(M, ml), gl + "mlp_inj");
    if (teacher) u2 = G.v(gl + "mlp_mix"), res2 = G.v(gl + "mid");
    // MoE
    const MoeW mw = moe_weights(M, wl + "mlp.", u2, T);
    k::MoeShape ms{H, c.moe_inter, c.experts, c.topk, c.shared_inter, 1, 0};
    k::MoeRefOut mo;
    k::moe_ref(ms, T, u2.data(), mw.w, mo);
    std::vector<int> mskip(T, 0);
    {
      const auto gid = G.i(gl + "route_ids");
      const Vec gw = G.v(gl + "route_w"), glog = G.v(gl + "router_logits");
      int same = 0, ties = 0;
      Vec wgot, wref;
      for (int t = 0; t < T; ++t) {
        std::map<int, float> a, b;
        for (int j = 0; j < c.topk; ++j) {
          a[mo.ids[static_cast<size_t>(t) * c.topk + j]] = mo.topw[static_cast<size_t>(t) * c.topk + j];
          b[static_cast<int>(gid[static_cast<size_t>(t) * c.topk + j])] = gw[static_cast<size_t>(t) * c.topk + j];
        }
        bool eq = a.size() == b.size();
        for (auto &kv : a)
          if (!b.count(kv.first)) eq = false;
        if (eq) {
          ++same;
          for (auto &kv : a) wgot.push_back(bfr(kv.second)), wref.push_back(b[kv.first]);
          continue;
        }
        mskip[t] = 1;
        // a tie at the engine's router resolution: the golden's k-th and (k+1)-th logits within two bf16 steps
        std::vector<float> lg(glog.begin() + static_cast<size_t>(t) * c.experts, glog.begin() + static_cast<size_t>(t + 1) * c.experts);
        std::sort(lg.begin(), lg.end(), std::greater<float>());
        ties += lg[c.topk - 1] - lg[c.topk] <= 2 * step_of(lg[c.topk - 1]);
      }
      exact(tag + "moe route ids (positions)", same + ties == T);
      if (same != T)
        std::printf("       %s%s L%d: %d / %d positions route like the golden, %d of the others at a bf16 router tie%s\n", tag.c_str(), pn.c_str(), l, same,
                    T, ties, same + ties == T ? "" : "  <-- NOT a tie");
      if (!wgot.empty()) cmp(tag + "moe route weights", wgot, wref);
      if (G.tf) {  // the yardstick: transformers-bf16's weights at the positions where it routes like the reference
        const auto tid = ints(G.tf->path, G.tf->t.at(gl + "route_ids"));
        const Vec tw = floats(G.tf->path, G.tf->t.at(gl + "route_w"));
        Vec a, b;
        for (int t = 0; t < T; ++t) {
          std::map<int, float> x, y;
          for (int j = 0; j < c.topk; ++j) {
            x[static_cast<int>(tid[static_cast<size_t>(t) * c.topk + j])] = tw[static_cast<size_t>(t) * c.topk + j];
            y[static_cast<int>(gid[static_cast<size_t>(t) * c.topk + j])] = gw[static_cast<size_t>(t) * c.topk + j];
          }
          bool eq = x.size() == y.size();
          for (auto &kv : x) eq = eq && y.count(kv.first);
          if (eq)
            for (auto &kv : x) a.push_back(kv.second), b.push_back(y[kv.first]);
        }
        if (!a.empty()) g_tf[tag + "moe route weights"].add(a.data(), b.data(), a.size());
      }
      cmpk(tag + "moe router logits", Vec(mo.logits.begin(), mo.logits.end()), gl + "router_logits");
    }
    Vec mout(mo.out.begin(), mo.out.end());
    cmpk(tag + "moe block", mout, gl + "mlp_out", &mskip);
    if (teacher) mout = G.v(gl + "mlp_out");
    x = combine(M, T, res2, mout, ml);
    cmpk(tag + "hc combine (layer output)", x, gl + "out");
  }
  // final mixer + lm_head
  if (teacher) x = G.v(P + "L" + std::to_string(c.layers - 1) + ".out");
  const Mixer fm = mixer(M, LM + "hyper_connection_mixer.", false);
  Vec res = x;
  Vec fin = run_mixer(M, fm, T, res, nullptr, nullptr, nullptr);
  cmpk(tag + "final mixer", fin, P + "final_mix");
  if (teacher) fin = G.v(P + "final_mix");
  const Vec logits = gemm(fin, T, M.w.f("lm_head.weight"), V, H);
  cmpk(tag + "lm_head logits", logits, P + "logits");
  return logits;
}

// Greedy ids of ours vs the reference's logits at T positions: misses, the misses that are not a bf16 tie (the
// reference's best two logits more than 2 bf16 steps apart), and transformers' bf16 run's own misses (the yardstick).
struct Greedy {
  int n = 0, same = 0, hard = 0, tf_miss = 0;
  std::string ours, theirs;
};
Greedy greedy_of(const Vec &got, const std::string &key, int V) {
  const Vec gl = g_golden->v(key);
  Vec tf;
  if (g_golden->tf) tf = floats(g_golden->tf->path, g_golden->tf->t.at(key));
  const int T = static_cast<int>(gl.size()) / V;
  Greedy g;
  auto am = [&](const Vec &v, int t) { return std::max_element(v.begin() + static_cast<size_t>(t) * V, v.begin() + static_cast<size_t>(t + 1) * V) - v.begin() - static_cast<long>(t) * V; };
  for (int t = 0; t < T; ++t) {
    const auto a = am(got, t), b = am(gl, t);
    ++g.n;
    g.same += a == b;
    if (a != b) {
      std::vector<float> lg(gl.begin() + static_cast<size_t>(t) * V, gl.begin() + static_cast<size_t>(t + 1) * V);
      std::partial_sort(lg.begin(), lg.begin() + 2, lg.end(), std::greater<float>());
      g.hard += lg[0] - lg[1] > 2 * step_of(lg[0]);
    }
    if (!tf.empty()) g.tf_miss += am(tf, t) != b;
    g.ours += " " + std::to_string(a), g.theirs += " " + std::to_string(b);
  }
  return g;
}
Greedy g_mtp_greedy;

// MTP, teacher-forced on the golden target state (positions 0..T-2).
void run_mtp(const Model &M, const Golden &G, const std::string &pn) {
  const auto &c = M.c;
  const int H = c.hidden, S = c.hc, W = S * H, V = static_cast<int>(c.vocab);
  const std::string P = pn + ".";
  const auto ids = G.i(P + "ids");
  const int T = static_cast<int>(ids.size()) - 1;
  if (T < 1) return;
  const auto rope = k::qsa_rope_table(T + 8, k::kQsaRot, c.rope_theta, k::QsaYarn{});
  const Vec h = G.v(P + "L" + std::to_string(c.layers - 1) + ".out");
  const Vec ne = M.w.f("mtp.pre_fc_norm_embedding.weight"), nh = M.w.f("mtp.pre_fc_norm_hidden.weight");
  Vec e(static_cast<size_t>(T) * H), hn(static_cast<size_t>(T) * W);
  for (int t = 0; t < T; ++t) {
    const Vec er = M.w.row_bf16(std::string(xenithium::arch::qwen38::kPrefix) + "embed_tokens.weight", ids[t + 1]);
    gemma_rms(er.data(), ne.data(), H, static_cast<float>(c.rms_eps), e.data() + static_cast<size_t>(t) * H);
    gemma_rms(h.data() + static_cast<size_t>(t) * W, nh.data(), W, static_cast<float>(c.rms_eps), hn.data() + static_cast<size_t>(t) * W);
  }
  const Vec fe = gemm(e, T, M.w.f("mtp.fc_embedding.weight"), H, H), fh = gemm(hn, T * S, M.w.f("mtp.fc_hidden.weight"), H, H);
  Vec x0(static_cast<size_t>(T) * W);
  for (int t = 0; t < T; ++t)
    for (int s = 0; s < S; ++s)
      for (int i = 0; i < H; ++i)
        x0[(static_cast<size_t>(t) * S + s) * H + i] = bfr(static_cast<double>(fh[(static_cast<size_t>(t) * S + s) * H + i]) + fe[static_cast<size_t>(t) * H + i]);
  cmpk("mtp fusion (x0)", x0, P + "mtp.x0");
  const std::string L = "mtp.layers.0.";
  const Mixer am = mixer(M, L + "attn_hyper_connection.", true), mm = mixer(M, L + "mlp_hyper_connection.", true);
  Vec res = G.v(P + "mtp.x0"), lora;
  Vec u = run_mixer(M, am, T, res, nullptr, nullptr, &lora);
  cmpk("mtp hc mix (block input)", u, P + "mtp.mix_in");
  const Vec al = inj_logits(M, lora, T);
  u = G.v(P + "mtp.mix_in");
  auto q = run_qsa(M, L + "self_attn.", u, T, rope);
  Vec res2 = res, lora2;
  Vec u2 = run_mixer(M, mm, T, res2, &q.out, &al, &lora2);
  const MoeW mw = moe_weights(M, L + "mlp.", u2, T);
  k::MoeShape ms{H, c.moe_inter, c.experts, c.topk, c.shared_inter, 1, 0};
  k::MoeRefOut mo;
  k::moe_ref(ms, T, u2.data(), mw.w, mo);
  const Vec out = combine(M, T, res2, Vec(mo.out.begin(), mo.out.end()), inj_logits(M, lora2, T));
  cmpk("mtp layer output (chained from x0)", out, P + "mtp.out");
  const Mixer fm = mixer(M, "mtp.hyper_connection_mixer.", false);
  Vec r3 = G.v(P + "mtp.out");
  Vec fin = run_mixer(M, fm, T, r3, nullptr, nullptr, nullptr);
  cmpk("mtp final mixer", fin, P + "mtp.final");
  const Vec logits = gemm(G.v(P + "mtp.final"), T, M.w.f("lm_head.weight"), V, H);
  cmpk("mtp logits", logits, P + "mtp.logits");
  const Greedy g = greedy_of(logits, P + "mtp.logits", V);
  g_mtp_greedy.n += g.n, g_mtp_greedy.same += g.same, g_mtp_greedy.hard += g.hard, g_mtp_greedy.tf_miss += g.tf_miss;
}

// One suite: every prompt of the golden file, teacher-forced then free-running (+ the MTP when the golden has it).
void suite(const std::string &model_dir, const std::string &golden, const std::string &golden_tf, const std::string &gate) {
  g_cmp.clear();
  g_tf.clear();
  g_exact.clear();
  const Model M(model_dir);
  expect(M.c.family == xenithium::arch::qwen38::Config::Family::qwen4, gate + " config parses as the qwen4 family");
  const Golden G(golden, golden_tf);
  g_golden = &G;
  std::set<std::string> prompts;
  for (const auto &kv : G.f.t) prompts.insert(kv.first.substr(0, kv.first.find('.')));
  Greedy fr;  // free-running, over the prompts
  g_mtp_greedy = Greedy{};
  for (const auto &pn : prompts) {
    run_prompt(M, G, pn, true);
    const Vec lf = run_prompt(M, G, pn, false);
    const Greedy g = greedy_of(lf, pn + ".logits", static_cast<int>(M.c.vocab));
    fr.n += g.n, fr.same += g.same, fr.hard += g.hard, fr.tf_miss += g.tf_miss;
    std::printf("       prompt %s greedy ours:%s\n       prompt %s greedy reference:%s\n", pn.c_str(), g.ours.c_str(), pn.c_str(), g.theirs.c_str());
    if (G.has(pn + ".mtp.x0")) run_mtp(M, G, pn);
  }
  std::printf("\n  %-40s %9s %10s %9s %10s %11s %11s\n", "module (vs the reference forward)", "values", "<= 1 step", "max steps", "worst rel", "rel rms", "tf-bf16 rel");
  for (const auto &kv : g_cmp) {
    const auto it = g_tf.find(kv.first);
    std::printf("  %-40s %9zu %9.3f%% %9.1f %10.2e %11.2e %11s\n", kv.first.c_str(), kv.second.n, 100.0 * kv.second.frac(), kv.second.max_steps,
                kv.second.worst_rel, kv.second.rel(), it == g_tf.end() ? "-" : std::to_string(it->second.rel()).substr(0, 9).c_str());
  }
  std::printf("\n");
  for (const auto &kv : g_exact) std::printf("  %-44s %d / %d identical\n", kv.first.c_str(), kv.second.first, kv.second.second);
  auto gline = [&](const char *what, const Greedy &g) {
    std::printf("  %-44s %d / %d identical; %d misses not at a bf16 tie%s\n", what, g.same, g.n, g.hard,
                g_golden->tf ? (", transformers-bf16 misses " + std::to_string(g.tf_miss)).c_str() : "");
  };
  gline("free-running greedy ids", fr);
  if (g_mtp_greedy.n) gline("mtp greedy drafts (teacher-forced)", g_mtp_greedy);
  std::printf("\n");
  // Ids identical, routes / selections identical but at ties; teacher-forced modules no further from the fp32 forward
  // than transformers' own bf16 chain (the rounding points differ from the engine's; both approximate fp32).
  for (const auto &kv : g_exact)
    if (kv.first.rfind("free.", 0) != 0) expect(kv.second.first == kv.second.second, gate + " " + kv.first);
  for (const auto &kv : g_cmp)
    if (kv.first.rfind("free.", 0) != 0) {
      // Against the fp32 forward of the same weights: ours within transformers' own bf16 chain's error (x 1.25), or
      // within 2^-8 normwise (one bf16 rounding) where there is no yardstick or it is smaller.
      const auto it = g_tf.find(kv.first);
      const double bar = std::max(1.0 / 256, it == g_tf.end() ? 0.0 : 1.25 * it->second.rel());
      expect(kv.second.rel() <= bar, gate + " " + kv.first + ": normwise error " + std::to_string(kv.second.rel()) + " <= " + std::to_string(bar));
    }
  // greedy ids: every miss at a bf16 tie, or no more misses than transformers' own bf16 run has
  expect(fr.hard <= fr.tf_miss, gate + " free-running greedy ids: " + std::to_string(fr.hard) + " misses not at a tie <= transformers-bf16's " + std::to_string(fr.tf_miss));
  if (g_mtp_greedy.n)
    expect(g_mtp_greedy.hard <= g_mtp_greedy.tf_miss,
           gate + " mtp greedy drafts: " + std::to_string(g_mtp_greedy.hard) + " misses not at a tie <= transformers-bf16's " + std::to_string(g_mtp_greedy.tf_miss));
}

}  // namespace

// XEN_QWEN4_GOLDEN=DIR: gate H1 on the tiny model (DIR/model, DIR/golden.safetensors).
// XEN_QWEN4_REAL=FILE + XEN_QWEN4_CKPT=DIR: gate H2, the same on the real checkpoint against scripts/qwen4-real-golden.py.
int main() {
  const char *dir = std::getenv("XEN_QWEN4_GOLDEN");
  const char *real = std::getenv("XEN_QWEN4_REAL");
  const char *ckpt = std::getenv("XEN_QWEN4_CKPT");
  if ((!dir || !*dir) && (!real || !*real)) {
    std::printf("[SKIP] XEN_QWEN4_GOLDEN / XEN_QWEN4_REAL unset (scripts/qwen4-golden.py, scripts/qwen4-real-golden.py)\n");
    return 0;
  }
  try {
    // H1: the fp32 forward is the reference, transformers' bf16 run the yardstick
    if (dir && *dir) suite(std::string(dir) + "/model", std::string(dir) + "/golden_fp32.safetensors", std::string(dir) + "/golden.safetensors", "H1");
    // H2: the real checkpoint. With golden_fp32.safetensors next to the bf16 file (QWEN4_FP32=1 qwen4-real-golden.py) the
    // fp32 forward is the reference and the bf16 run the yardstick, as in H1; else the bf16 run alone (bar 2^-8)
    if (real && *real && ckpt && *ckpt) {
      const std::string r(real), f32 = r.substr(0, r.find_last_of('/') + 1) + "golden_fp32.safetensors";
      if (std::filesystem::exists(f32)) suite(ckpt, f32, r, "H2");
      else suite(ckpt, r, "", "H2");
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    ++g_fail;
  }
  std::printf(g_fail ? "FAILED: %d failure(s)\n" : "OK: %d failure(s)\n", g_fail);
  return g_fail ? 1 : 0;
}
