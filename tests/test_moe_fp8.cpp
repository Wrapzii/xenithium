// Gate G3 for the FP8 routed experts (MoeShape::fp8, kernels/moe/moe_fp8.hpp): E4M3 codes with 128 x 128 block scales,
// widened in the DPAS tile, against the host reference on the dequantised experts (e4m3 value x scale, sums in double).
// Cases, at Qwen4-35B-A3B's dims (hidden 2048, inter 512, shared 512, top-8):
//   synthetic   64 experts, codes from N(0, 0.02) quantised per block (amax / 448), random bf16 router, int8 shared;
//   real rows   the FP8 checkpoint's own experts, router and shared expert of a layer (and of the MTP layer), read
//               tensor by tensor ($XEN_FP8_CKPT, default ~/models/qwen4-35b-a3b-fp8; skipped when absent);
//               only the experts the rows route to are read.
// Paths: decode (moe_decode, one card, TP1: every shape 4 / 8 / 16 / 32), prefill rows (moe_rows, TP1), and the TP2
// halves on one card: card 0's then card 1's blobs (decode: the route record from the reference's logits, then the FP8
// pair; rows: moe_rows in split mode), each card's partial vs its half of the reference, and p0 + p1 vs the whole.
// Gate: >= 95 % of the outputs within one bf16 step of the reference (the spacing of bf16 at |ref|), the top-8 ids
// identical to the reference's, run-to-run bit-identical.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "xenithium/kernels/moe/fp8_experts.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_fp8.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

// ---- the metric: within one bf16 step of the reference ----------------------------------------------------------
struct Gate {
  size_t n = 0, within = 0;
  double max_abs = 0, max_steps = 0, worst_scaled = 0;
  void add(double dev, double ref, double rms) {
    ++n;
    const double d = std::fabs(dev - ref);
    int e = 0;
    std::frexp(ref, &e);
    const double step = ref == 0 ? 0 : std::ldexp(1.0, e - 8);  // bf16: 8 significant bits
    if (d <= step) ++within;
    max_abs = std::max(max_abs, d);
    if (step > 0) max_steps = std::max(max_steps, d / step);
    worst_scaled = std::max(worst_scaled, d / std::max({std::fabs(ref), rms, 1e-30}));
  }
  // rows of `row` values; rms per row of the reference
  void add_rows(const float *dev, const double *ref, size_t count, size_t row) {
    for (size_t r0 = 0; r0 < count; r0 += row) {
      double ss = 0;
      for (size_t i = r0; i < r0 + row; ++i) ss += ref[i] * ref[i];
      const double rms = std::sqrt(ss / static_cast<double>(row));
      for (size_t i = r0; i < r0 + row; ++i) add(dev[i], ref[i], rms);
    }
  }
  double frac() const { return n ? static_cast<double>(within) / static_cast<double>(n) : 0; }
  bool ok() const { return n > 0 && frac() >= 0.95; }
  std::string text() const {
    char b[200];
    std::snprintf(b, sizeof b, "%.2f %% of %zu within 1 bf16 step, max |d| %.3g (%.1f steps), worst %.2e of max(|ref|, rms)", 100.0 * frac(), n, max_abs,
                  max_steps, worst_scaled);
    return b;
  }
};

// ---- an expert bank: the checkpoint tensors of the experts in use, their dequantised reference ----------------------
struct Src {
  std::vector<uint8_t> g, u, d;
  std::vector<float> gs, us, ds;
  k::Fp8ExpertSrc view() const { return {g.data(), u.data(), d.data(), gs.data(), us.data(), ds.data()}; }
};
struct Bank {
  std::string name;
  int H = 2048, I = 512, E = 0, K = 8, SI = 512;
  int router_n = 0;
  std::vector<uint16_t> router_bits;  // [router_n][H]: E rows, the shared gate, zeros
  std::vector<int8_t> sgu_p, sdn_p;
  std::vector<float> sgu_s, sdn_s;
  k::MoeRefWeights ref;
  std::map<int, Src> src;
  std::map<int, std::unique_ptr<k::MoeRefExpert>> deq;
  std::function<Src(int)> load;
  void ensure(int e) {
    if (src.count(e)) return;
    src[e] = load(e);
    auto r = std::make_unique<k::MoeRefExpert>();
    k::fp8_dequant_expert(H, I, src[e].view(), r->gate, r->up, r->down);
    ref.experts[static_cast<size_t>(e)] = r.get();
    deq[e] = std::move(r);
  }
};

// Nearest E4M3 code (ties to the even code), saturating at 448.
uint8_t e4m3_code(float v) {
  static float table[127];
  static bool init = false;
  if (!init) {
    for (int c = 0; c < 127; ++c) table[c] = k::e4m3_value(static_cast<uint8_t>(c));
    init = true;
  }
  const float a = std::fabs(v);
  int lo = static_cast<int>(std::upper_bound(table, table + 127, a) - table) - 1;
  lo = std::clamp(lo, 0, 126);
  int c = lo;
  if (lo + 1 < 127) {
    const float dl = a - table[lo], dh = table[lo + 1] - a;
    if (dh < dl || (dh == dl && (lo + 1) % 2 == 0)) c = lo + 1;
  }
  return static_cast<uint8_t>(c | (v < 0 ? 0x80 : 0));
}
// [n][kk] values from N(0, sd), one scale per 128 x 128 block (amax / 448), as the checkpoint's quantiser.
void quant_fp8(std::mt19937 &rng, int n, int kk, float sd, std::vector<uint8_t> &codes, std::vector<float> &sc) {
  std::normal_distribution<float> nd(0.f, sd);
  std::vector<float> w(static_cast<size_t>(n) * kk);
  for (auto &v : w) v = nd(rng);
  const int nb = n / 128, kb = kk / 128;
  sc.assign(static_cast<size_t>(nb) * kb, 0.f);
  codes.assign(w.size(), 0);
  for (int bi = 0; bi < nb; ++bi)
    for (int bj = 0; bj < kb; ++bj) {
      float amax = 0;
      for (int r = 0; r < 128; ++r)
        for (int c = 0; c < 128; ++c) amax = std::max(amax, std::fabs(w[static_cast<size_t>(bi * 128 + r) * kk + bj * 128 + c]));
      const float s = amax > 0 ? amax / 448.f : 1.f;
      sc[static_cast<size_t>(bi) * kb + bj] = s;
      for (int r = 0; r < 128; ++r)
        for (int c = 0; c < 128; ++c) {
          const size_t at = static_cast<size_t>(bi * 128 + r) * kk + bj * 128 + c;
          codes[at] = e4m3_code(w[at] / s);
        }
    }
}
void make_i8(std::mt19937 &rng, int n, int kk, float smax, std::vector<int8_t> &packed, std::vector<float> &scale, std::vector<float> &deq) {
  std::vector<int8_t> codes(static_cast<size_t>(n) * kk);
  std::uniform_int_distribution<int> uc(-127, 127);
  for (auto &v : codes) v = static_cast<int8_t>(uc(rng));
  std::uniform_real_distribution<float> us(0.5f * smax, smax);
  scale.resize(static_cast<size_t>(n));
  for (auto &v : scale) v = us(rng);
  packed.assign(k::dense_packed_elems(n, kk), 0);
  k::pack_dense_i8(codes.data(), n, kk, packed.data());
  deq.resize(codes.size());
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < kk; ++c) deq[static_cast<size_t>(r) * kk + c] = codes[static_cast<size_t>(r) * kk + c] * scale[static_cast<size_t>(r)];
}
// bf16 [n][kk] -> per-row int8 (the engine's dense plan for the shared expert), packed + dequantised.
void i8_of_bf16(const std::vector<uint16_t> &w, int n, int kk, std::vector<int8_t> &packed, std::vector<float> &scale, std::vector<float> &deq) {
  std::vector<int8_t> codes(static_cast<size_t>(n) * kk);
  scale.resize(static_cast<size_t>(n));
  k::quantize_i8_rows(w.data(), n, kk, codes.data(), scale.data());
  packed.assign(k::dense_packed_elems(n, kk), 0);
  k::pack_dense_i8(codes.data(), n, kk, packed.data());
  deq.resize(codes.size());
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < kk; ++c) deq[static_cast<size_t>(r) * kk + c] = codes[static_cast<size_t>(r) * kk + c] * scale[static_cast<size_t>(r)];
}
void set_shared(Bank &b, const std::vector<float> &sgu_deq, const std::vector<float> &sdn_deq) {
  b.ref.s_gate.assign(sgu_deq.begin(), sgu_deq.begin() + static_cast<std::ptrdiff_t>(b.SI) * b.H);
  b.ref.s_up.assign(sgu_deq.begin() + static_cast<std::ptrdiff_t>(b.SI) * b.H, sgu_deq.end());
  b.ref.s_down = sdn_deq;
}
void set_router(Bank &b, const std::vector<uint16_t> &rows /* [E + 1][H] */) {
  b.router_n = (b.E + 1 + 15) / 16 * 16;
  b.router_bits.assign(static_cast<size_t>(b.router_n) * b.H, 0);
  std::copy(rows.begin(), rows.end(), b.router_bits.begin());
  b.ref.router.resize(static_cast<size_t>(b.E) * b.H);
  b.ref.shared_gate.resize(static_cast<size_t>(b.H));
  for (int r = 0; r <= b.E; ++r)
    for (int c = 0; c < b.H; ++c) {
      const float v = k::bf16_value(rows[static_cast<size_t>(r) * b.H + c]);
      (r < b.E ? b.ref.router[static_cast<size_t>(r) * b.H + c] : b.ref.shared_gate[static_cast<size_t>(c)]) = v;
    }
  b.ref.experts.assign(static_cast<size_t>(b.E), nullptr);
}

std::unique_ptr<Bank> synthetic_bank(uint32_t seed) {
  auto b = std::make_unique<Bank>();
  b->name = "synthetic";
  b->E = 64;
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f / std::sqrt(static_cast<float>(b->H)));
  std::vector<uint16_t> rows(static_cast<size_t>(b->E + 1) * b->H);
  for (auto &v : rows) v = k::bf16_bits(nd(rng));
  set_router(*b, rows);
  std::vector<float> sgu_deq, sdn_deq;
  make_i8(rng, 2 * b->SI, b->H, 0.0006f, b->sgu_p, b->sgu_s, sgu_deq);
  make_i8(rng, b->H, b->SI, 0.0006f, b->sdn_p, b->sdn_s, sdn_deq);
  set_shared(*b, sgu_deq, sdn_deq);
  const int H = b->H, I = b->I;
  b->load = [H, I, seed](int e) {
    std::mt19937 r(seed * 7919u + static_cast<uint32_t>(e));
    Src s;
    quant_fp8(r, I, H, 0.02f, s.g, s.gs);
    quant_fp8(r, I, H, 0.02f, s.u, s.us);
    quant_fp8(r, H, I, 0.02f, s.d, s.ds);
    return s;
  };
  return b;
}

// ---- the checkpoint, read one tensor at a time --------------------------------------------------------------------
struct Reader {
  xenithium::model::Checkpoint ck;
  explicit Reader(const std::string &dir) : ck(xenithium::model::Checkpoint::open(dir, false)) {}
  std::vector<uint8_t> raw(const std::string &name, xenithium::model::DType want, const std::vector<int64_t> &shape) const {
    const auto &t = ck.at(name);
    if (t.dtype != want || t.shape != shape) throw std::runtime_error(name + ": unexpected dtype or shape");
    std::vector<uint8_t> v(t.bytes);
    const int fd = ::open(ck.shards()[t.shard].path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + ck.shards()[t.shard].path);
    size_t done = 0;
    while (done < v.size()) {
      const ssize_t r = ::pread(fd, v.data() + done, v.size() - done, static_cast<off_t>(t.offset + done));
      if (r <= 0) {
        ::close(fd);
        throw std::runtime_error("short read of " + name);
      }
      done += static_cast<size_t>(r);
    }
    ::close(fd);
    return v;
  }
  std::vector<float> f32(const std::string &name, const std::vector<int64_t> &shape) const {
    const auto v = raw(name, xenithium::model::DType::f32, shape);
    std::vector<float> f(v.size() / 4);
    std::memcpy(f.data(), v.data(), v.size());
    return f;
  }
  std::vector<uint16_t> b16(const std::string &name, const std::vector<int64_t> &shape) const {
    const auto v = raw(name, xenithium::model::DType::bf16, shape);
    std::vector<uint16_t> f(v.size() / 2);
    std::memcpy(f.data(), v.data(), v.size());
    return f;
  }
};

// mlp = "model.language_model.layers.L.mlp." or "mtp.layers.0.mlp."
std::unique_ptr<Bank> real_bank(std::shared_ptr<Reader> rd, const std::string &mlp) {
  auto b = std::make_unique<Bank>();
  b->name = "real " + mlp;
  b->E = 256;
  const int H = b->H, I = b->I, SI = b->SI, E = b->E;
  auto rows = rd->b16(mlp + "gate.weight", {E, H});
  const auto sg = rd->b16(mlp + "shared_expert_gate.weight", {1, H});
  rows.insert(rows.end(), sg.begin(), sg.end());
  set_router(*b, rows);
  auto gu = rd->b16(mlp + "shared_expert.gate_proj.weight", {SI, H});
  const auto su = rd->b16(mlp + "shared_expert.up_proj.weight", {SI, H});
  gu.insert(gu.end(), su.begin(), su.end());
  const auto sd = rd->b16(mlp + "shared_expert.down_proj.weight", {H, SI});
  std::vector<float> sgu_deq, sdn_deq;
  i8_of_bf16(gu, 2 * SI, H, b->sgu_p, b->sgu_s, sgu_deq);
  i8_of_bf16(sd, H, SI, b->sdn_p, b->sdn_s, sdn_deq);
  set_shared(*b, sgu_deq, sdn_deq);
  b->load = [rd, mlp, H, I](int e) {
    using xenithium::model::DType;
    const std::string p = mlp + "experts." + std::to_string(e) + ".";
    Src s;
    s.g = rd->raw(p + "gate_proj.weight", DType::f8_e4m3, {I, H});
    s.u = rd->raw(p + "up_proj.weight", DType::f8_e4m3, {I, H});
    s.d = rd->raw(p + "down_proj.weight", DType::f8_e4m3, {H, I});
    s.gs = rd->f32(p + "gate_proj.weight_scale_inv", {I / 128, H / 128});
    s.us = rd->f32(p + "up_proj.weight_scale_inv", {I / 128, H / 128});
    s.ds = rd->f32(p + "down_proj.weight_scale_inv", {H / 128, I / 128});
    return s;
  };
  return b;
}

// ---- the device side ---------------------------------------------------------------------------------------------
struct Dev {
  sycl::queue *q = nullptr;
  std::vector<void *> mem;
  k::MoeShape s;
  k::MoeWeights w;
  k::MoeScratch sc;
  k::MoeRowsScratch rs;
  bf16 *x = nullptr, *out = nullptr;
  float *logits_in = nullptr;  // decode halves: the reference's logits
};
template <typename T>
T *up(xenithium::Fabric &f, const std::vector<T> &v, std::vector<void *> &mem) {
  auto *p = static_cast<T *>(f.alloc(0, std::max<size_t>(64, v.size() * sizeof(T))));
  f.compute(0).memcpy(p, v.data(), v.size() * sizeof(T)).wait();
  mem.push_back(p);
  return p;
}
// cards / card: whose blobs (card 0's or card 1's half under TP2); every expert the bank holds, the rest of the table at
// the first blob (never read: not routed). x: rows [R][H].
Dev make_dev(xenithium::Fabric &f, const Bank &b, int cards, int card, const std::vector<uint16_t> &xb, int R) {
  Dev d;
  d.q = &f.compute(0);
  k::MoeShape &s = d.s;
  s = k::MoeShape{b.H, b.I, b.E, b.K, b.SI, cards, card};
  s.tp = true, s.fp8 = true;
  std::vector<uint16_t> rp(k::dense_packed_elems(b.router_n, b.H));
  k::pack_dense_bf16(b.router_bits.data(), b.router_n, b.H, rp.data());
  d.w.router = k::DenseWeights{up(f, rp, d.mem), nullptr, k::DenseKind::bf16, b.router_n, b.H};
  d.w.shared_gu = k::DenseWeights{up(f, b.sgu_p, d.mem), up(f, b.sgu_s, d.mem), k::DenseKind::i8, 2 * b.SI, b.H};
  d.w.shared_down = k::DenseWeights{up(f, b.sdn_p, d.mem), up(f, b.sdn_s, d.mem), k::DenseKind::i8, b.H, b.SI};
  size_t stride = 0;
  d.w.blob = k::moe_fp8_blob(b.H, b.I, cards, &stride);
  const k::Fp8ExpertLayout lay = k::fp8_expert_layout(b.H, b.I, cards);
  std::vector<uint8_t> all(b.src.size() * stride);
  std::vector<int> idx(static_cast<size_t>(b.E), 0);
  int i = 0;
  for (const auto &[e, src] : b.src) {
    k::fp8_pack_expert(lay, src.view(), card, all.data() + static_cast<size_t>(i) * stride);
    idx[static_cast<size_t>(e)] = i++;
  }
  const uint8_t *blobs = up(f, all, d.mem);
  std::vector<const uint8_t *> table(static_cast<size_t>(b.E));
  for (int e = 0; e < b.E; ++e) table[static_cast<size_t>(e)] = blobs + static_cast<size_t>(idx[static_cast<size_t>(e)]) * stride;
  d.w.blobs = up(f, table, d.mem);
  auto dev = [&](size_t bytes) {
    void *p = f.alloc(0, std::max<size_t>(bytes, 64));
    d.mem.push_back(p);
    return p;
  };
  const size_t cap = static_cast<size_t>(s.rows_cap);
  d.sc.logits = static_cast<float *>(dev(cap * b.router_n * 4));
  d.sc.route = static_cast<k::MoeRoute *>(dev(sizeof(k::MoeRoute)));
  d.sc.h = static_cast<bf16 *>(dev(k::moe_h_elems(s) * 2));
  d.sc.partial = static_cast<float *>(dev(k::moe_partial_elems(s) * 4));
  const auto z = k::moe_rows_sizes(s, R, b.router_n);
  k::MoeRowsScratch &rs = d.rs;
  rs.logits = static_cast<float *>(dev(z.logits * 4));
  rs.ids = static_cast<int32_t *>(dev(z.ids * 4));
  rs.topw = static_cast<float *>(dev(z.ids * 4));
  rs.sg = static_cast<float *>(dev(z.sg * 4));
  rs.slot = static_cast<int32_t *>(dev(z.ids * 4));
  rs.row = static_cast<int32_t *>(dev(z.row * 4));
  rs.seg = static_cast<int32_t *>(dev(z.seg * 4));
  rs.seg_n = static_cast<int32_t *>(dev(64));
  rs.h = static_cast<bf16 *>(dev(z.h * 2));
  rs.y = static_cast<bf16 *>(dev(z.y * 2));
  rs.sgu = static_cast<float *>(dev(z.sgu * 4));
  rs.sh = static_cast<bf16 *>(dev(z.sh * 2));
  rs.sy = static_cast<float *>(dev(z.sy * 4));
  rs.xq = static_cast<int8_t *>(dev(z.xq));
  rs.xs = static_cast<float *>(dev(z.xs * 4));
  rs.hq = static_cast<int8_t *>(dev(z.hq));
  rs.hs = static_cast<float *>(dev(z.hs * 4));
  rs.part = static_cast<float *>(dev(static_cast<size_t>(R) * b.H * 4));
  d.x = reinterpret_cast<bf16 *>(up(f, xb, d.mem));
  d.out = static_cast<bf16 *>(dev(std::max<size_t>(static_cast<size_t>(R), cap) * b.H * 2));
  d.logits_in = static_cast<float *>(dev(cap * (b.E + 1) * 4));
  return d;
}
void free_dev(xenithium::Fabric &f, Dev &d) {
  for (void *p : d.mem) f.release(p);
  d.mem.clear();
}
std::vector<uint16_t> read16(sycl::queue &q, const bf16 *p, size_t n) {
  std::vector<uint16_t> v(n);
  q.memcpy(v.data(), p, n * 2).wait();
  return v;
}
std::vector<double> as_double(const std::vector<float> &v) { return {v.begin(), v.end()}; }
std::vector<float> bf_floats(const std::vector<uint16_t> &v) {
  std::vector<float> f(v.size());
  for (size_t i = 0; i < v.size(); ++i) f[i] = k::bf16_value(v[i]);
  return f;
}
bool ids_equal(const std::vector<int32_t> &dev, const std::vector<int32_t> &ref, int rows, int K) {
  for (int r = 0; r < rows; ++r) {
    std::vector<int32_t> a(dev.begin() + r * K, dev.begin() + (r + 1) * K), b(ref.begin() + r * K, ref.begin() + (r + 1) * K);
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    if (a != b) return false;
  }
  return true;
}
// h of the reference's (row, expert) keys vs the device's: bf16 values equal / off by more than one ulp.
struct HStat {
  size_t n = 0, off = 0, far = 0;
  std::string text() const {
    char b[120];
    std::snprintf(b, sizeof b, "h: %zu / %zu differ, %zu by more than 1 ulp", off, n, far);
    return b;
  }
};
void h_add(HStat &st, float dev, float ref) {
  ++st.n;
  if (dev != ref) {
    ++st.off;
    auto lin = [](float v) {
      const int bb = k::bf16_bits(v);
      return (bb & 0x8000) ? -(bb & 0x7fff) : bb;
    };
    if (std::abs(lin(dev) - lin(ref)) > 1) ++st.far;
  }
}

// ---- decode, one card, TP1 -----------------------------------------------------------------------------------------
void test_decode(xenithium::Fabric &f, Bank &b, const std::vector<float> &x, const std::vector<int> &rows_list) {
  const int R = static_cast<int>(x.size()) / b.H;
  std::vector<uint16_t> xb(x.size());
  for (size_t i = 0; i < x.size(); ++i) xb[i] = k::bf16_bits(x[i]);
  Dev d = make_dev(f, b, 1, 0, xb, R);
  const k::MoeShape &s = d.s;
  const int HW = std::max(s.inter, s.shared_inter);
  for (const int rows : rows_list) {
    k::MoeRefOut o;
    k::moe_ref(s, rows, x.data(), b.ref, o);
    const int M = k::row_shape(rows);
    std::vector<uint16_t> first;
    for (const int ks : {1, 8}) {
      d.q->fill(d.out, bf16(-777.f), static_cast<size_t>(M) * s.hidden).wait();
      k::moe_decode(*d.q, s, rows, d.x, d.w, d.sc, nullptr, 0, d.out, ks, 0);
      d.q->wait_and_throw();
      const auto got = read16(*d.q, d.out, static_cast<size_t>(rows) * s.hidden);
      k::MoeRoute rt;
      d.q->memcpy(&rt, d.sc.route, sizeof rt).wait();
      std::vector<int32_t> ids(static_cast<size_t>(rows) * s.topk);
      for (int r = 0; r < rows; ++r)
        for (int j = 0; j < s.topk; ++j) ids[static_cast<size_t>(r) * s.topk + j] = rt.ids[r][j];
      // the device's h (routed slots, the shared slot) as reference keys: teacher forcing at the h rounding point
      std::vector<uint16_t> hb(k::moe_h_elems(s));
      d.q->memcpy(hb.data(), d.sc.h, hb.size() * 2).wait();
      k::MoeRefH dh;
      HStat hs;
      for (int u = 0; u < rt.count; ++u)
        for (int r = 0; r < rows; ++r)
          if ((rt.mask[u] >> r) & 1u) {
            auto &v = dh[{r, rt.expert[u]}];
            v.resize(static_cast<size_t>(s.inter));
            for (int i = 0; i < s.inter; ++i) v[static_cast<size_t>(i)] = k::bf16_value(hb[(static_cast<size_t>(u) * M + r) * HW + i]);
            const auto it = o.h.find({r, rt.expert[u]});
            if (it != o.h.end())
              for (int i = 0; i < s.inter; ++i) h_add(hs, v[static_cast<size_t>(i)], it->second[static_cast<size_t>(i)]);
          }
      for (int r = 0; r < rows; ++r) {
        auto &v = dh[{r, -1}];
        v.assign(static_cast<size_t>(s.shared_inter), 0.f);
        for (int i = rt.shared_lo * 16; i < rt.shared_hi * 16; ++i)
          v[static_cast<size_t>(i)] = k::bf16_value(hb[(static_cast<size_t>(M) * s.topk * M + r) * HW + i]);
      }
      k::MoeRefOut of;
      k::moe_ref(s, rows, x.data(), b.ref, of, &dh);
      Gate free_g, forced;
      const auto gf = bf_floats(got);
      free_g.add_rows(gf.data(), as_double(o.out).data(), gf.size(), static_cast<size_t>(s.hidden));
      forced.add_rows(gf.data(), as_double(of.out).data(), gf.size(), static_cast<size_t>(s.hidden));
      char what[400];
      std::snprintf(what, sizeof what, "%s decode TP1 rows %d (shape %d) ks %d: top-8 ids == reference", b.name.c_str(), rows, M, ks);
      expect(ids_equal(ids, o.ids, rows, s.topk), what);
      std::snprintf(what, sizeof what, "%s decode TP1 rows %d ks %d: out %s (from the device's h: %.2f %%); %s", b.name.c_str(), rows, ks, free_g.text().c_str(),
                    100.0 * forced.frac(), hs.text().c_str());
      expect(free_g.ok() && forced.ok(), what);
      if (ks == 1) {
        first = got;
        k::moe_decode(*d.q, s, rows, d.x, d.w, d.sc, nullptr, 0, d.out, ks, 0);
        const auto again = read16(*d.q, d.out, static_cast<size_t>(rows) * s.hidden);
        std::snprintf(what, sizeof what, "%s decode TP1 rows %d: run-to-run bit-identical", b.name.c_str(), rows);
        expect(again == first, what);
      }
    }
  }
  free_dev(f, d);
}

// ---- decode, TP2 halves: card 0's then card 1's blobs on this card ----------------------------------------------------
void test_decode_halves(xenithium::Fabric &f, Bank &b, const std::vector<float> &x, const std::vector<int> &rows_list) {
  const int R = static_cast<int>(x.size()) / b.H, H = b.H, I = b.I, E = b.E, K = b.K;
  std::vector<uint16_t> xb(x.size());
  for (size_t i = 0; i < x.size(); ++i) xb[i] = k::bf16_bits(x[i]);
  k::MoeShape s1{H, I, E, K, b.SI, 1, 0};
  s1.tp = true;
  for (const int rows : rows_list) {
    k::MoeRefOut o;
    k::moe_ref(s1, rows, x.data(), b.ref, o);
    const int M = k::row_shape(rows);
    // the route's input: the reference's bf16 logits, the shared gate's in column E
    std::vector<float> lg(static_cast<size_t>(M) * (E + 1), 0.f);
    for (int r = 0; r < rows; ++r) {
      for (int e = 0; e < E; ++e) lg[static_cast<size_t>(r) * (E + 1) + e] = o.logits[static_cast<size_t>(r) * E + e];
      double a = 0;
      for (int c = 0; c < H; ++c) a += static_cast<double>(x[static_cast<size_t>(r) * H + c]) * b.ref.shared_gate[static_cast<size_t>(c)];
      lg[static_cast<size_t>(r) * (E + 1) + E] = static_cast<float>(bf16(static_cast<float>(a)));
    }
    std::map<std::pair<int, int>, std::vector<float>> y[2];  // (row, expert) -> the card's y
    HStat hs;
    bool ids_ok = true;
    for (int c = 0; c < 2; ++c) {
      Dev d = make_dev(f, b, 2, c, xb, R);
      const k::MoeShape &s = d.s;
      const int HW = std::max(s.inter, s.shared_inter);
      d.q->memcpy(d.logits_in, lg.data(), lg.size() * 4).wait();
      k::moe_route(*d.q, s, rows, d.logits_in, E + 1, d.w.blobs, d.sc.route);
      const int live = rows * K;
      k::moe_fp8_gate_up(*d.q, s, M, live, d.x, d.w, d.sc, 8);
      k::moe_fp8_down(*d.q, s, M, live, d.w, d.sc);
      d.q->wait_and_throw();
      k::MoeRoute rt;
      d.q->memcpy(&rt, d.sc.route, sizeof rt).wait();
      std::vector<int32_t> ids(static_cast<size_t>(rows) * K);
      for (int r = 0; r < rows; ++r)
        for (int j = 0; j < K; ++j) ids[static_cast<size_t>(r) * K + j] = rt.ids[r][j];
      ids_ok &= ids_equal(ids, o.ids, rows, K);
      std::vector<uint16_t> hb(k::moe_h_elems(s));
      d.q->memcpy(hb.data(), d.sc.h, hb.size() * 2).wait();
      std::vector<float> pb(k::moe_partial_elems(s));
      d.q->memcpy(pb.data(), d.sc.partial, pb.size() * 4).wait();
      const int ic = s.inter_local();
      for (int u = 0; u < rt.count; ++u)
        for (int r = 0; r < rows; ++r)
          if ((rt.mask[u] >> r) & 1u) {
            const auto &hr = o.h.at({r, rt.expert[u]});
            for (int i = 0; i < ic; ++i) h_add(hs, k::bf16_value(hb[(static_cast<size_t>(u) * M + r) * HW + i]), hr[static_cast<size_t>(c * ic + i)]);
            const float *p = pb.data() + (static_cast<size_t>(u) * M + r) * H;
            y[c][{r, rt.expert[u]}].assign(p, p + H);
          }
      free_dev(f, d);
    }
    // the reference: y_c = h (reference) . down over card c's k half; the whole y over every k
    Gate g[2], sum;
    bool keys = y[0].size() == y[1].size() && y[0].size() == static_cast<size_t>(rows) * K;
    for (const auto &[key, y0] : y[0]) {
      const auto it = y[1].find(key);
      if (it == y[1].end()) {
        keys = false;
        continue;
      }
      const auto &h = o.h.at(key);
      const k::MoeRefExpert *ex = b.ref.experts[static_cast<size_t>(key.second)];
      std::vector<double> yr[2], yw(static_cast<size_t>(H));
      std::vector<float> ys(static_cast<size_t>(H));
      for (int c = 0; c < 2; ++c) {
        yr[c].assign(static_cast<size_t>(H), 0.0);
        for (int kk = c * I / 2; kk < (c + 1) * I / 2; ++kk)
          for (int n = 0; n < H; ++n) yr[c][static_cast<size_t>(n)] += static_cast<double>(h[static_cast<size_t>(kk)]) * ex->down[static_cast<size_t>(kk) * H + n];
      }
      for (int n = 0; n < H; ++n) {
        yw[static_cast<size_t>(n)] = yr[0][static_cast<size_t>(n)] + yr[1][static_cast<size_t>(n)];
        ys[static_cast<size_t>(n)] = y0[static_cast<size_t>(n)] + it->second[static_cast<size_t>(n)];
      }
      g[0].add_rows(y0.data(), yr[0].data(), static_cast<size_t>(H), static_cast<size_t>(H));
      g[1].add_rows(it->second.data(), yr[1].data(), static_cast<size_t>(H), static_cast<size_t>(H));
      sum.add_rows(ys.data(), yw.data(), static_cast<size_t>(H), static_cast<size_t>(H));
    }
    char what[500];
    std::snprintf(what, sizeof what, "%s decode TP2 halves rows %d: top-8 ids == reference on both cards, every (row, expert) on both", b.name.c_str(), rows);
    expect(ids_ok && keys, what);
    for (int c = 0; c < 2; ++c) {
      std::snprintf(what, sizeof what, "%s decode TP2 rows %d card %d: y half %s", b.name.c_str(), rows, c, g[c].text().c_str());
      expect(g[c].ok(), what);
    }
    std::snprintf(what, sizeof what, "%s decode TP2 rows %d: y card 0 + card 1 vs whole y %s; %s", b.name.c_str(), rows, sum.text().c_str(), hs.text().c_str());
    expect(sum.ok(), what);
  }
}

// ---- prefill rows (moe_rows): TP1 whole, and the TP2 halves in split mode ---------------------------------------------
void test_rows(xenithium::Fabric &f, Bank &b, const std::vector<float> &x, int M) {
  const int R = static_cast<int>(x.size()) / b.H, H = b.H, I = b.I, E = b.E, K = b.K;
  std::vector<uint16_t> xb(x.size());
  for (size_t i = 0; i < x.size(); ++i) xb[i] = k::bf16_bits(x[i]);
  char what[500];
  k::MoeShape s1{H, I, E, K, b.SI, 1, 0};
  s1.tp = true, s1.down_bf16 = true;  // moe_rows rounds each y_e to bf16
  k::MoeRefOut o;
  k::moe_ref(s1, M, x.data(), b.ref, o);
  {  // TP1 whole
    Dev d = make_dev(f, b, 1, 0, xb, R);
    std::vector<uint16_t> got[2];
    for (int a8 = 0; a8 < 2; ++a8) {
      k::moe_rows(*d.q, d.s, M, d.x, d.w, d.rs, nullptr, 0, d.out, a8 != 0);
      d.q->wait_and_throw();
      got[a8] = read16(*d.q, d.out, static_cast<size_t>(M) * H);
    }
    std::vector<int32_t> ids(static_cast<size_t>(M) * K);
    d.q->memcpy(ids.data(), d.rs.ids, ids.size() * 4).wait();
    k::moe_rows(*d.q, d.s, M, d.x, d.w, d.rs, nullptr, 0, d.out, false);
    const auto again = read16(*d.q, d.out, static_cast<size_t>(M) * H);
    Gate g;
    const auto gf = bf_floats(got[0]);
    g.add_rows(gf.data(), as_double(o.out).data(), gf.size(), static_cast<size_t>(H));
    std::snprintf(what, sizeof what, "%s rows TP1 m %d: top-8 ids == reference", b.name.c_str(), M);
    expect(ids_equal(ids, o.ids, M, K), what);
    std::snprintf(what, sizeof what, "%s rows TP1 m %d: out %s", b.name.c_str(), M, g.text().c_str());
    expect(g.ok(), what);
    std::snprintf(what, sizeof what, "%s rows TP1 m %d: run-to-run bit-identical, a8 ignored (the same bits)", b.name.c_str(), M);
    expect(again == got[0] && got[1] == got[0], what);
    free_dev(f, d);
  }
  // TP2 halves: each card's fp32 sum of w x bf16(y_c) in split mode
  std::vector<float> part[2];
  bool ids_ok = true;
  for (int c = 0; c < 2; ++c) {
    Dev d = make_dev(f, b, 2, c, xb, R);
    k::MoeRowsWire rw;
    rw.split = true, rw.rows_max = R;
    k::moe_rows(*d.q, d.s, M, d.x, d.w, d.rs, &rw, 0, d.out, false);
    d.q->wait_and_throw();
    part[c].resize(static_cast<size_t>(M) * H);
    d.q->memcpy(part[c].data(), d.rs.part, part[c].size() * 4).wait();
    std::vector<int32_t> ids(static_cast<size_t>(M) * K);
    d.q->memcpy(ids.data(), d.rs.ids, ids.size() * 4).wait();
    ids_ok &= ids_equal(ids, o.ids, M, K);
    free_dev(f, d);
  }
  std::vector<double> pr[2], whole(static_cast<size_t>(M) * H, 0.0);
  pr[0].assign(whole.size(), 0.0);
  pr[1].assign(whole.size(), 0.0);
  for (int r = 0; r < M; ++r)
    for (int j = 0; j < K; ++j) {
      const int e = o.ids[static_cast<size_t>(r) * K + j];
      const double wv = o.topw[static_cast<size_t>(r) * K + j];
      const auto &h = o.h.at({r, e});
      const k::MoeRefExpert *ex = b.ref.experts[static_cast<size_t>(e)];
      for (int c = 0; c < 2; ++c)
        for (int n = 0; n < H; ++n) {
          double yc = 0;
          for (int kk = c * I / 2; kk < (c + 1) * I / 2; ++kk) yc += static_cast<double>(h[static_cast<size_t>(kk)]) * ex->down[static_cast<size_t>(kk) * H + n];
          const size_t at = static_cast<size_t>(r) * H + n;
          pr[c][at] += wv * k::bf16_value(k::bf16_bits(static_cast<float>(yc)));
          whole[at] += wv * yc;
        }
    }
  // The TP2 reference rounds each card's y_e half to bf16 (moe_ref: tp, down_bf16), so p0 + p1 is held to pr0 + pr1;
  // against the unrounded whole (one card's y before its own rounding) it is reported only.
  Gate g[2], sum, raw;
  std::vector<float> ps(whole.size());
  std::vector<double> pref(whole.size());
  for (size_t i = 0; i < ps.size(); ++i) ps[i] = part[0][i] + part[1][i], pref[i] = pr[0][i] + pr[1][i];
  for (int c = 0; c < 2; ++c) g[c].add_rows(part[c].data(), pr[c].data(), part[c].size(), static_cast<size_t>(H));
  sum.add_rows(ps.data(), pref.data(), ps.size(), static_cast<size_t>(H));
  raw.add_rows(ps.data(), whole.data(), ps.size(), static_cast<size_t>(H));
  std::snprintf(what, sizeof what, "%s rows TP2 m %d: top-8 ids == reference on both cards", b.name.c_str(), M);
  expect(ids_ok, what);
  for (int c = 0; c < 2; ++c) {
    std::snprintf(what, sizeof what, "%s rows TP2 m %d card %d: expert sum %s", b.name.c_str(), M, c, g[c].text().c_str());
    expect(g[c].ok(), what);
  }
  std::snprintf(what, sizeof what, "%s rows TP2 m %d: card 0 + card 1 vs the TP2 reference (each half's y in bf16) %s; vs the unrounded whole %.2f %%",
                b.name.c_str(), M, sum.text().c_str(), 100.0 * raw.frac());
  expect(sum.ok(), what);
}

std::vector<float> make_x(int H, int rows, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> x(static_cast<size_t>(rows) * H);
  for (auto &v : x) v = k::bf16_value(k::bf16_bits(nd(rng)));
  return x;
}
// The experts the first `rows` rows route to (the reference's routing), loaded into the bank.
void load_routed(Bank &b, const std::vector<float> &x, int rows) {
  k::MoeShape s{b.H, b.I, b.E, b.K, b.SI, 1, 0};
  k::MoeRefOut o;
  k::moe_route_ref(s, rows, x.data(), b.ref, o);
  std::set<int> want(o.ids.begin(), o.ids.end());
  for (const int e : want) b.ensure(e);
  std::printf("[INFO] %s: %zu experts routed by %d rows\n", b.name.c_str(), want.size(), rows);
}

// The host packer's layout and bytes against the definition, element by element (a few experts, both cards).
void test_pack(Bank &b) {
  const k::Fp8ExpertLayout l2 = k::fp8_expert_layout(b.H, b.I, 2);
  bool ok = l2.stride % 1024 == 0 && l2.dn_codes == static_cast<size_t>(b.H) * b.I && l2.gu_scales == l2.dn_codes + static_cast<size_t>(b.H) * b.I / 2;
  std::vector<uint8_t> blob(l2.stride);
  const auto &[e, src] = *b.src.begin();
  for (int c = 0; c < 2 && ok; ++c) {
    k::fp8_pack_expert(l2, src.view(), c, blob.data());
    const int IC = b.I / 2, TI = IC / 16, T = b.H / 16;
    for (int n = 0; n < IC && ok; n += 37)
      for (int kk = 0; kk < b.H; kk += 13) {
        const int t = n / 16, lane = n % 16, g = kk / 128, j = (kk % 128) / 16, kin = kk % 16;
        const size_t in = static_cast<size_t>(j) * 256 + (kin / 2) * 32 + lane * 2 + (kin & 1);
        ok &= blob[l2.gu_codes + (static_cast<size_t>(g) * 2 * TI + t) * 2048 + in] == src.g[static_cast<size_t>(c * IC + n) * b.H + kk];
        ok &= blob[l2.gu_codes + (static_cast<size_t>(g) * 2 * TI + TI + t) * 2048 + in] == src.u[static_cast<size_t>(c * IC + n) * b.H + kk];
      }
    for (int n = 0; n < b.H && ok; n += 41)
      for (int kk = 0; kk < IC; kk += 7) {
        const int t = n / 16, lane = n % 16, g = kk / 128, j = (kk % 128) / 16, kin = kk % 16;
        const size_t in = static_cast<size_t>(j) * 256 + (kin / 2) * 32 + lane * 2 + (kin & 1);
        ok &= blob[l2.dn_codes + (static_cast<size_t>(g) * T + t) * 2048 + in] == src.d[static_cast<size_t>(n) * b.I + c * IC + kk];
      }
    const auto *gs = reinterpret_cast<const float *>(blob.data() + l2.gu_scales);
    const auto *ds = reinterpret_cast<const float *>(blob.data() + l2.dn_scales);
    ok &= gs[3 * 4 + 1] == src.gs[static_cast<size_t>(c * 2 + 1) * 16 + 3] && gs[5 * 4 + 2 + 0] == src.us[static_cast<size_t>(c * 2) * 16 + 5];
    ok &= ds[1 * 16 + 9] == src.ds[static_cast<size_t>(9) * 4 + c * 2 + 1];
  }
  expect(ok, b.name + " packer: TP2 blob bytes and scales where the layout says (expert " + std::to_string(e) + ", both cards)");
}

void run_bank(xenithium::Fabric &f, Bank &b, int R, const std::vector<int> &dec, const std::vector<int> &halves, const std::vector<int> &rows_m, uint32_t seed) {
  const auto x = make_x(b.H, R, seed);
  load_routed(b, x, R);
  test_pack(b);
  test_decode(f, b, x, dec);
  test_decode_halves(f, b, x, halves);
  for (const int M : rows_m) test_rows(f, b, x, M);
}

}  // namespace

int main() {
  try {
    const auto loader = xenithium::l0::Loader::open();
    xenithium::Fabric f(loader, std::vector<size_t>{0});
    {
      auto b = synthetic_bank(17u);
      run_bank(f, *b, 37, {1, 3, 4, 5, 8, 12, 16, 24, 32}, {1, 4, 8, 16, 32}, {1, 8, 37}, 501u);
    }
    const char *env = std::getenv("XEN_FP8_CKPT");
    const char *home = std::getenv("HOME");
    const std::string dir = env ? env : std::string(home ? home : "") + "/models/qwen4-35b-a3b-fp8";
    if (std::getenv("XEN_FP8_SKIP_REAL") || !std::ifstream(dir + "/config.json").good()) {
      std::printf("[SKIP] real rows: XEN_FP8_SKIP_REAL set, or no checkpoint at %s\n", dir.c_str());
    } else {
      auto rd = std::make_shared<Reader>(dir);
      const char *pl = std::getenv("XEN_FP8_PREFIXES");
      std::string list = pl ? pl : "model.language_model.layers.20.mlp.,mtp.layers.0.mlp.";
      uint32_t seed = 900u;
      for (size_t at = 0; at < list.size();) {
        const size_t comma = list.find(',', at);
        const std::string mlp = list.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        at = comma == std::string::npos ? list.size() : comma + 1;
        auto b = real_bank(rd, mlp);
        run_bank(f, *b, 16, {1, 4, 8, 16}, {1, 8, 16}, {16}, seed++);
      }
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
