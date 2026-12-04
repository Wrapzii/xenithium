// XRV: Qwen4's routed MoE in prefill (moe_rows, moe_rows_gu.cpp) on one TP2 card, plus the decode route (moe_route).
// Qwen4-35B-A3B's shape: hidden 2048, 256 experts of 512 intermediate columns (256 per card under the expert TP layout),
// top 8, a 512-column shared expert. Run as production does: split mode (the card's fp32 expert sum in
// MoeRowsScratch:part, no exchange), the block lists, W4A16 or prefill_moe_a8 (W4A8 on s8 x s4).
//
// Data: deterministic synthetic weights. Every one of the 256 experts is its own GPTQ-style int4 tensor; they are not
// aliased, so the replay reads 256 distinct blobs as the model does. The rows are a 4,096-row chunk routed Zipf-style: each row's 8 experts are
// drawn without replacement with weights (rank + 1 + A)^-S over a random permutation of the ids, and x carries them in
// a routing code the router reads (x[e] = 4 + 1/16 x rank on the chosen experts, small elsewhere; the router is the
// identity on those dims plus noise). The histogram printed is the one the device routed. (Top 8 of 256 over 4,096 rows
// is 32,768 assignments: 128 rows per expert on average, whatever the skew.)
//
// Timing: device events per launch over --repeat calls after --warmup. Achieved TOPS per kernel come from the
// useful MACs. Peaks are nominal, from the device's EUs x max clock x (256 bf16 / 512 int8 ops per EU per clock, Xe2
// XMX). Weight bandwidth is the unique experts' bytes per launch over the launch time, against 456 GB/s.
// Correctness: --check-rows rows, spread over the chunk, against a float64 reference of this card's expert sum (bf16 g,
// u, h and per-expert y as production rounds, fp32 / float64 sums): ids exact, weights within 1e-5. Bounds for W4A16:
// rel rms <= 4e-3, max |err| / row rms <= 1/32. W4A8 is lossy by design, so its error is reported against the same
// reference with no bound.
//
// --fused LIST (with the a8 path; default 32,64,64w,64l; none = off): after the block pair, the fused W4A8 kernel
// (moe_rows_t8.cpp, XEN_MOE_PF_FUSED) in each form (64l: 64 with XEN_MOE_PF_LPT=1, tiles longest first): timed the same way (one launch: gate_up + down on one line), and its
// expert sum must equal the block pair's bit for bit on every row.
//
// xenithium-xrv-moe-rows [--rows 4096] [--path w4a16|a8|both] [--blocks 1|0] [--fused LIST] [--zipf S A | --uniform] [--seed N]
//                        [--warmup N] [--repeat N] [--check-rows N] [--device N]
// xenithium-xrv-moe-rows --route [--seed N] [--device N]      the decode route launch, 8 rows with ties, vs the host
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xrv_host.hpp"

namespace k = xenithium::kernels;
using namespace xrvh;
using bf = k::moe_bf16;

namespace {

constexpr int kH = 2048, kI = 512, kE = 256, kK = 8, kSI = 512, kCards = 2, kCard = 0, kIL = kI / kCards;

[[noreturn]] void fail(const std::string &m) {
  std::fprintf(stderr, "xrv moe rows: %s\n", m.c_str());
  std::exit(1);
}

// One expert's GPTQ tensors (qweight [k/8][n] nibbles, fp16 scales [k/128][n]), from its own seed.
struct Gptq {
  std::vector<uint32_t> qg, qu, qd;
  std::vector<sycl::half> sg, su, sd;
};
void gptq(Rng &g, int n, int kk, std::vector<uint32_t> &qw, std::vector<sycl::half> &sc) {
  qw.resize(static_cast<size_t>(kk / 8) * n);
  sc.resize(static_cast<size_t>(kk / 128) * n);
  for (auto &v : qw) v = static_cast<uint32_t>(g.next());
  for (auto &v : sc) v = sycl::half(static_cast<float>(0.01 + 0.01 * g.uni()));
}
Gptq expert(uint64_t seed, int e) {
  Rng g(seed * 1000003ull + static_cast<uint64_t>(e) + 17);
  Gptq x;
  gptq(g, kI, kH, x.qg, x.sg);
  gptq(g, kI, kH, x.qu, x.su);
  gptq(g, kH, kI, x.qd, x.sd);
  return x;
}
float deq(const std::vector<uint32_t> &qw, const std::vector<sycl::half> &sc, int n, int r, int c) {
  const int q = static_cast<int>((qw[static_cast<size_t>(r / 8) * n + c] >> (4 * (r % 8))) & 15u);
  return static_cast<float>(q - 8) * static_cast<float>(sc[static_cast<size_t>(r / 128) * n + c]);
}
// test_moe's full-blob layout (pack_w4_gptq_cat_s4 / pack_w4_gptq), then this card's TP cut
k::MoeBlobLayout full_layout(size_t *stride) {
  k::MoeBlobLayout l;
  l.gu_codes = 0;
  l.dn_codes = static_cast<size_t>(kH) * 2 * kI / 2;
  l.gu_scales = l.dn_codes + static_cast<size_t>(kI) * kH / 2;
  l.dn_scales = l.gu_scales + static_cast<size_t>(kH / 128) * 2 * kI * 2;
  *stride = (l.dn_scales + static_cast<size_t>(kI / 128) * kH * 2 + 4095) / 4096 * 4096;
  return l;
}
std::vector<uint8_t> full_blob(const Gptq &x, const k::MoeBlobLayout &lay, size_t stride) {
  std::vector<uint8_t> b(stride, 0);
  k::pack_w4_gptq_cat_s4(x.qg.data(), x.qu.data(), kI, 2 * kI, kH, b.data() + lay.gu_codes);
  k::pack_w4_gptq(x.qd.data(), kH, kI, b.data() + lay.dn_codes);
  auto *gs = reinterpret_cast<sycl::half *>(b.data() + lay.gu_scales);
  for (int gi = 0; gi < kH / 128; ++gi)
    for (int c = 0; c < kI; ++c) {
      gs[static_cast<size_t>(gi) * 2 * kI + c] = x.sg[static_cast<size_t>(gi) * kI + c];
      gs[static_cast<size_t>(gi) * 2 * kI + kI + c] = x.su[static_cast<size_t>(gi) * kI + c];
    }
  std::memcpy(b.data() + lay.dn_scales, x.sd.data(), x.sd.size() * 2);
  return b;
}

double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5))];
}
double ev_ms(const sycl::event &e) {
  try {
    return (e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-6;
  } catch (...) {
    return -1;
  }
}

struct Args {
  int rows = 4096, blocks = 1, warmup = 2, repeat = 10, check = 32, device = 0;
  std::string path = "both", fused = "32,64,64w,64l";
  double zs = 1.0, za = 20;
  bool uniform = false, route = false;
  uint64_t seed = 7;
};

// ---- the decode route (moe_route): 8 rows of logits with ties, the record vs the host ----
int run_route(sycl::queue &q, const Args &a) {
  k::MoeShape s{kH, kI, kE, kK, kSI, kCards, kCard};
  s.tp = true;
  const int rows = 8, ld = (kE + 1 + 15) / 16 * 16;
  Rng g(a.seed + 99);
  std::vector<float> lg(static_cast<size_t>(rows) * ld, 0.f);
  for (int r = 0; r < rows; ++r)
    for (int e = 0; e <= kE; ++e) {
      float v = static_cast<float>(g.gauss());
      if (r == 1) v = std::round(v * 2.f) / 2.f;              // coarse: ties inside the top 8
      if (r == 2 && e % 31 == 0) v = 5.f;                      // nine exact ties at the top
      if (r == 3) v = 3.f + static_cast<float>(1e-4 * g.gauss());  // one bf16 value for most experts
      if (r == 4 && (e == 0 || e == 255)) v = std::nanf("");
      if (r == 5 && e < 12) v = (e % 2) ? 0.f : -0.f;          // signed zeros at the top of negatives
      if (r == 5 && e >= 12) v = -1.f - std::fabs(v);
      lg[static_cast<size_t>(r) * ld + e] = v;
    }
  float *dl = sycl::malloc_device<float>(lg.size(), q);
  q.memcpy(dl, lg.data(), lg.size() * 4).wait();
  std::vector<const uint8_t *> tab(kE);
  static uint8_t dummy[kE];
  for (int e = 0; e < kE; ++e) tab[e] = dummy + e;  // (never dereferenced by the route)
  const uint8_t **dt = sycl::malloc_device<const uint8_t *>(kE, q);
  q.memcpy(dt, tab.data(), kE * sizeof(void *)).wait();
  k::MoeRoute *rt = sycl::malloc_device<k::MoeRoute>(1, q);
  q.memset(rt, 0, sizeof(k::MoeRoute)).wait();
  k::moe_route(q, s, rows, dl, ld, dt, rt).wait_and_throw();
  k::MoeRoute h;
  q.memcpy(&h, rt, sizeof h).wait();
  int bad = 0;
  for (int r = 0; r < rows; ++r) {
    std::vector<std::pair<float, int>> v(kE);
    for (int e = 0; e < kE; ++e) {
      const float l = bfr(lg[static_cast<size_t>(r) * ld + e]);
      v[e] = {l == 0.f ? 0.f : l, e};
    }
    std::stable_sort(v.begin(), v.end(), [](const auto &x, const auto &y) {
      const bool xn = std::isnan(x.first), yn = std::isnan(y.first);
      if (xn != yn) return yn;
      return x.first > y.first;
    });
    double z = 0;
    std::vector<double> ex(kK);
    for (int j = 0; j < kK; ++j) z += ex[j] = std::exp(static_cast<double>(v[j].first) - v[0].first);
    const double sgate = 1.0 / (1.0 + std::exp(-static_cast<double>(bfr(lg[static_cast<size_t>(r) * ld + kE]))));
    bool ok = std::fabs(h.shared_gate[r] - sgate) <= 1e-5;
    for (int j = 0; j < kK; ++j) ok &= h.ids[r][j] == v[j].second && std::fabs(h.topw[r][j] - ex[j] / z) <= 1e-5;
    // the row's slots: ascending experts, each listing the row in its mask with the row's weight
    ok &= h.row_n[r] == kK;
    for (int j = 0; j < kK && j < h.row_n[r]; ++j) {
      const int sl = h.row_slot[r][j];
      ok &= sl >= 0 && sl < h.count && ((h.mask[sl] >> r) & 1u) && (j == 0 || h.expert[h.row_slot[r][j - 1]] < h.expert[sl]);
    }
    if (!ok) {
      ++bad;
      std::printf("  row %d: device", r);
      for (int j = 0; j < kK; ++j) std::printf(" %d:%.4f", h.ids[r][j], h.topw[r][j]);
      std::printf("\n         host  ");
      for (int j = 0; j < kK; ++j) std::printf(" %d:%.4f", v[j].second, ex[j] / z);
      std::printf("\n");
    }
  }
  std::printf("moe_route (decode, 8 rows, top 8 of 256, TP card 0; ties, NaN, signed zeros): %d / %d rows differ, %d unique experts\n%s\n", bad, rows, h.count,
              bad ? "FAIL" : "ok");
  return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char **argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string f = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) fail("flag " + f + " needs a value");
      return argv[++i];
    };
    if (f == "--rows") a.rows = std::atoi(next().c_str());
    else if (f == "--path") a.path = next();
    else if (f == "--blocks") a.blocks = std::atoi(next().c_str());
    else if (f == "--fused") a.fused = next();
    else if (f == "--zipf") a.zs = std::atof(next().c_str()), a.za = std::atof(next().c_str());
    else if (f == "--uniform") a.uniform = true;
    else if (f == "--seed") a.seed = std::strtoull(next().c_str(), nullptr, 10);
    else if (f == "--warmup") a.warmup = std::atoi(next().c_str());
    else if (f == "--repeat") a.repeat = std::atoi(next().c_str());
    else if (f == "--check-rows") a.check = std::atoi(next().c_str());
    else if (f == "--device") a.device = std::atoi(next().c_str());
    else if (f == "--route") a.route = true;
    else fail("unknown flag " + f);
  }
  const std::vector<sycl::device> devs = sycl::device::get_devices(sycl::info::device_type::gpu);
  if (a.device < 0 || a.device >= static_cast<int>(devs.size())) fail("no GPU " + std::to_string(a.device));
  sycl::queue q(devs[a.device], sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
  if (a.route) return run_route(q, a);
  if (a.rows < 16 || a.rows > 16384 || (a.path != "w4a16" && a.path != "a8" && a.path != "both") || a.repeat < 1) fail("flags");
  const int M = a.rows;

  k::MoeShape s{kH, kI, kE, kK, kSI, kCards, kCard};
  s.tp = true;
  const int router_n = (kE + 1 + 15) / 16 * 16;

  // ---- routing plan and x ----
  Rng g(a.seed);
  std::vector<int> perm(kE);
  std::iota(perm.begin(), perm.end(), 0);
  for (int i = kE - 1; i > 0; --i) std::swap(perm[i], perm[g.next() % (i + 1)]);
  std::vector<double> lw(kE);
  for (int r = 0; r < kE; ++r) lw[perm[r]] = a.uniform ? 0.0 : -a.zs * std::log(r + 1 + a.za);
  std::vector<uint16_t> xb(static_cast<size_t>(M) * kH);
  for (int r = 0; r < M; ++r) {
    std::vector<std::pair<double, int>> key(kE);
    for (int e = 0; e < kE; ++e) key[e] = {lw[e] - std::log(-std::log(g.uni())), e};  // Gumbel top-8 = weighted draws without replacement
    std::partial_sort(key.begin(), key.begin() + kK, key.end(), std::greater<>());
    uint16_t *xr = &xb[static_cast<size_t>(r) * kH];
    for (int c = 0; c < kH; ++c) xr[c] = bf16_bits(static_cast<float>((c < kE ? 0.5 : 1.0) * g.gauss()));
    for (int j = 0; j < kK; ++j) xr[key[j].second] = bf16_bits(4.f + 0.0625f * static_cast<float>(kK - j));
  }
  std::vector<uint16_t> router(static_cast<size_t>(router_n) * kH, 0);
  for (int e = 0; e <= kE; ++e)
    for (int c = 0; c < kH; ++c)
      router[static_cast<size_t>(e) * kH + c] = bf16_bits(static_cast<float>((e < kE && c == e ? 1.0 : 0.0) + (e < kE ? 0.002 : 1.0 / std::sqrt(double(kH))) * g.gauss()));
  // shared expert: int8 codes, a scale per output row
  auto make_i8 = [&](int n, int kk, std::vector<int8_t> &codes, std::vector<float> &scale) {
    codes.resize(static_cast<size_t>(n) * kk);
    for (auto &v : codes) v = static_cast<int8_t>(static_cast<int>(g.next() % 255) - 127);
    scale.resize(n);
    for (auto &v : scale) v = static_cast<float>(0.0003 + 0.0003 * g.uni());
  };
  std::vector<int8_t> sgu_c, sdn_c;
  std::vector<float> sgu_s, sdn_s;
  make_i8(2 * kSI, kH, sgu_c, sgu_s);
  make_i8(kH, kSI, sdn_c, sdn_s);

  // ---- device weights: 256 distinct TP blobs (card 0's cut) ----
  auto dev = [&](size_t bytes, const void *src) {
    void *p = sycl::malloc_device(std::max<size_t>(bytes, 64), q);
    if (!p) fail("device allocation of " + std::to_string(bytes) + " bytes");
    if (src) q.memcpy(p, src, bytes).wait();
    else q.memset(p, 0, std::max<size_t>(bytes, 64)).wait();
    return p;
  };
  size_t fstride = 0, tstride = 0;
  const k::MoeBlobLayout flay = full_layout(&fstride), tlay = k::moe_tp_layout(kH, kI, kCards, &tstride);
  uint8_t *blobs = static_cast<uint8_t *>(dev(tstride * kE, nullptr));
  {
    std::vector<uint8_t> cut(tstride);
    for (int e = 0; e < kE; ++e) {
      const std::vector<uint8_t> full = full_blob(expert(a.seed, e), flay, fstride);
      std::fill(cut.begin(), cut.end(), 0);
      k::moe_split_tp(flay, kH, kI, kCards, kCard, full.data(), tlay, cut.data());
      q.memcpy(blobs + static_cast<size_t>(e) * tstride, cut.data(), tstride).wait();
    }
  }
  std::vector<const uint8_t *> tab(kE);
  for (int e = 0; e < kE; ++e) tab[e] = blobs + static_cast<size_t>(e) * tstride;
  k::MoeWeights w;
  w.blobs = static_cast<const uint8_t *const *>(dev(kE * sizeof(void *), tab.data()));
  w.blob = tlay;
  {
    std::vector<uint16_t> rp(k::dense_packed_elems(router_n, kH));
    k::pack_dense_bf16(router.data(), router_n, kH, rp.data());
    w.router = k::DenseWeights{dev(rp.size() * 2, rp.data()), nullptr, k::DenseKind::bf16, router_n, kH};
    std::vector<int8_t> p1(k::dense_packed_elems(2 * kSI, kH)), p2(k::dense_packed_elems(kH, kSI));
    k::pack_dense_i8(sgu_c.data(), 2 * kSI, kH, p1.data());
    k::pack_dense_i8(sdn_c.data(), kH, kSI, p2.data());
    w.shared_gu = k::DenseWeights{dev(p1.size(), p1.data()), static_cast<const float *>(dev(sgu_s.size() * 4, sgu_s.data())), k::DenseKind::i8, 2 * kSI, kH};
    w.shared_down = k::DenseWeights{dev(p2.size(), p2.data()), static_cast<const float *>(dev(sdn_s.size() * 4, sdn_s.data())), k::DenseKind::i8, kH, kSI};
  }
  // ---- scratch (production's: the block lists, split mode) ----
  const auto z = k::moe_rows_sizes(s, M, router_n);
  k::MoeRowsScratch rs;
  rs.logits = static_cast<float *>(dev(z.logits * 4, nullptr));
  rs.ids = static_cast<int32_t *>(dev(z.ids * 4, nullptr));
  rs.topw = static_cast<float *>(dev(z.ids * 4, nullptr));
  rs.sg = static_cast<float *>(dev(z.sg * 4, nullptr));
  rs.slot = static_cast<int32_t *>(dev(z.ids * 4, nullptr));
  rs.row = static_cast<int32_t *>(dev(z.row * 4, nullptr));
  rs.seg = static_cast<int32_t *>(dev(z.seg * 4, nullptr));
  rs.seg_n = static_cast<int32_t *>(dev(64, nullptr));
  rs.h = static_cast<bf *>(dev(z.h * 2, nullptr));
  rs.y = static_cast<bf *>(dev(z.y * 2, nullptr));
  rs.sgu = static_cast<float *>(dev(z.sgu * 4, nullptr));
  rs.sh = static_cast<bf *>(dev(z.sh * 2, nullptr));
  rs.sy = static_cast<float *>(dev(z.sy * 4, nullptr));
  rs.xq = static_cast<int8_t *>(dev(z.xq, nullptr));
  rs.xs = static_cast<float *>(dev(z.xs * 4, nullptr));
  rs.hq = static_cast<int8_t *>(dev(z.hq, nullptr));
  rs.hs = static_cast<float *>(dev(z.hs * 4, nullptr));
  rs.xr = static_cast<bf *>(dev(z.xr * 2, nullptr));
  if (a.blocks) {
    rs.blk = static_cast<int32_t *>(dev(z.blk * 4, nullptr));
    rs.blk_n = static_cast<int32_t *>(dev(64, nullptr));
  }
  rs.part = static_cast<float *>(dev(static_cast<size_t>(M) * kH * 4, nullptr));
  const bf *x = static_cast<const bf *>(dev(xb.size() * 2, xb.data()));
  bf *out = static_cast<bf *>(dev(static_cast<size_t>(M) * kH * 2, nullptr));
  k::MoeRowsWire wire;
  wire.rows_max = M;
  wire.split = true;

  // ---- peaks ----
  const auto &d = devs[a.device];
  const double eus = d.get_info<sycl::info::device::max_compute_units>(), mhz = d.get_info<sycl::info::device::max_clock_frequency>();
  const double peak_bf16 = eus * mhz * 1e6 * 256 / 1e12, peak_i8 = eus * mhz * 1e6 * 512 / 1e12, bw = 456.0;
  std::printf("device %s: %.0f EUs at %.0f MHz: nominal peaks %.1f TFLOPS bf16 / %.1f TOPS int8 (EUs x clock x 256 / 512 ops), %.0f GB/s\n",
              d.get_info<sycl::info::device::name>().c_str(), eus, mhz, peak_bf16, peak_i8, bw);
  std::printf("moe_rows: %d rows, hidden %d, %d experts x %d columns (%d on this card, expert TP), top %d, shared %d; split mode, %s\n", M, kH, kE, kI, kIL, kK, kSI,
              a.blocks ? "block lists (production)" : "segment kernels (no block lists)");

  const double A = static_cast<double>(M) * kK;  // assignments
  const double ops_gu = 2.0 * A * kH * 2 * kIL, ops_dn = 2.0 * A * kIL * kH, ops_router = 2.0 * M * kH * router_n, ops_sgu = 2.0 * M * kH * 2 * kSI,
               ops_sdn = 2.0 * M * kSI * kH;
  const double gu_bytes = static_cast<double>(tlay.dn_codes - tlay.gu_codes) + static_cast<double>(kH / 128) * 2 * kIL * 2;  // codes + scales per expert
  const double dn_bytes = static_cast<double>(kIL) * kH / 2 + static_cast<double>(k::moe_tp_scale_rows(kI, kCards)) * kH * 2;

  std::vector<std::string> paths;  // w4a16, a8, then a8 fused forms (a8:32 ...)
  if (a.path == "both" || a.path == "w4a16") paths.push_back("w4a16");
  if (a.path == "both" || a.path == "a8") {
    paths.push_back("a8");
    if (a.blocks && a.fused != "none")
      for (size_t at = 0; at < a.fused.size();) {
        const size_t c = a.fused.find(',', at);
        paths.push_back("a8:" + a.fused.substr(at, c == std::string::npos ? std::string::npos : c - at));
        at = c == std::string::npos ? a.fused.size() : c + 1;
      }
  }
  int fails = 0;
  std::vector<float> part_w4, part_a8;
  for (const std::string &p : paths) {
    const bool a8 = p != "w4a16";
    const std::string form = p.size() > 3 ? p.substr(3) : "0";
    const bool lpt = form == "64l";
    if (setenv("XEN_MOE_PF_FUSED", lpt ? "64" : form.c_str(), 1) || setenv("XEN_MOE_PF_LPT", lpt ? "1" : "0", 1)) fail("setenv");
    std::map<std::string, std::vector<double>> t;
    bool one = false;  // the fused launch: gate_up and down are one event
    for (int it = 0; it < a.warmup + a.repeat; ++it) {
      const k::MoeEvents e = k::moe_rows(q, s, M, x, w, rs, &wire, 0, out, a8);
      q.wait_and_throw();
      one = e.gate_up == e.down;
      if (it < a.warmup) continue;
      const std::pair<const char *, const sycl::event *> evs[] = {{"router", &e.router}, {"topk", &e.topk},           {"group", &e.route},
                                                                  {"gate_up", &e.gate_up}, {"down", &e.down},         {"shared_gu", &e.shared_gu},
                                                                  {"shared_down", &e.shared_down}, {"combine", &e.combine}};
      for (const auto &[n, ev] : evs) t[n].push_back(ev_ms(*ev));
      try {
        t["total"].push_back((e.combine.get_profiling_info<sycl::info::event_profiling::command_end>() -
                              e.router.get_profiling_info<sycl::info::event_profiling::command_start>()) *
                             1e-6);
      } catch (...) {
      }
    }
    // the routing the device made (the histogram, the unique experts)
    std::vector<int32_t> ids(static_cast<size_t>(M) * kK);
    std::vector<float> topw(ids.size());
    q.memcpy(ids.data(), rs.ids, ids.size() * 4).wait();
    q.memcpy(topw.data(), rs.topw, topw.size() * 4).wait();
    std::vector<int> cnt(kE, 0);
    for (int32_t id : ids)
      if (id >= 0 && id < kE) ++cnt[id];
    std::vector<int> sc = cnt;
    std::sort(sc.rbegin(), sc.rend());
    const int uniq = static_cast<int>(std::count_if(cnt.begin(), cnt.end(), [](int c) { return c > 0; }));
    if (p == paths[0])
      std::printf("routing: rows per expert max %d, top 5 %d %d %d %d %d, median %d, min %d; %d experts >= 300, %d in 10..60, %d unique\n", sc[0], sc[0], sc[1], sc[2],
                  sc[3], sc[4], sc[kE / 2], sc[kE - 1], static_cast<int>(std::count_if(cnt.begin(), cnt.end(), [](int c) { return c >= 300; })),
                  static_cast<int>(std::count_if(cnt.begin(), cnt.end(), [](int c) { return c >= 10 && c <= 60; })), uniq);
    std::printf("== %s (%s%s)\n", a8 ? "W4A8 (prefill_moe_a8: s8 x s4)" : "W4A16 (bf16 activations, int4 widened)", p.c_str(),
                form != "0" ? ": fused kernel, XEN_MOE_PF_FUSED" : "");
    const double pk = a8 ? peak_i8 : peak_bf16;
    auto line = [&](const char *n, double ops, double wbytes, double peak) {
      const double ms = pct(t[n], 0.5);
      if (ms < 0) {
        std::printf("  %-12s (no event)\n", n);
        return;
      }
      std::printf("  %-12s %8.3f ms (p90 %.3f)", n, ms, pct(t[n], 0.9));
      if (ops > 0) std::printf("  %7.2f TOPS = %5.1f %% of %.0f", ops / (ms * 1e-3) / 1e12, 100.0 * ops / (ms * 1e-3) / 1e12 / peak, peak);
      if (wbytes > 0) std::printf("  weights %6.1f GB/s", wbytes / (ms * 1e-3) / 1e9);
      std::printf("\n");
    };
    line("router", ops_router, 0, peak_bf16);
    line("topk", 0, 0, 0);
    line("group", 0, 0, 0);
    if (one) {
      t["gate_up+down"] = t["gate_up"];
      line("gate_up+down", ops_gu + ops_dn, uniq * (gu_bytes + dn_bytes), pk);
    } else {
      line("gate_up", ops_gu, uniq * gu_bytes, pk);
      line("down", ops_dn, uniq * dn_bytes, pk);
    }
    line("shared_gu", ops_sgu, 0, peak_bf16);
    line("shared_down", ops_sdn, 0, peak_bf16);
    line("combine", 0, 0, 0);
    line("total", ops_gu + ops_dn + ops_router + ops_sgu + ops_sdn, 0, pk);

    // ---- the float64 reference of this card's expert sum on sampled rows ----
    std::vector<float> part(static_cast<size_t>(M) * kH);
    q.memcpy(part.data(), rs.part, part.size() * 4).wait();
    if (!a8) part_w4 = part;
    if (p == "a8") part_a8 = part;
    if (form != "0") {
      size_t diff = part_a8.size() == part.size() ? 0 : part.size();
      for (size_t i = 0; i < part.size() && i < part_a8.size(); ++i) diff += std::memcmp(&part[i], &part_a8[i], 4) != 0;
      std::printf("  fused vs the block pair: %zu / %zu expert-sum floats differ %s\n", diff, part.size(), part_a8.empty() ? "(no block-pair run)" : diff ? "FAIL" : "ok (bit-identical)");
      fails += diff != 0 || part_a8.empty();
    }
    std::map<int, Gptq> cache;
    auto ex = [&](int e) -> const Gptq & {
      auto it = cache.find(e);
      if (it == cache.end()) it = cache.emplace(e, expert(a.seed, e)).first;
      return it->second;
    };
    double se = 0, sr = 0, worst = 0;
    int route_bad = 0, checked = 0;
    for (int ci = 0; ci < a.check; ++ci) {
      const int r = static_cast<int>((static_cast<long long>(ci) * (M - 1)) / std::max(1, a.check - 1));
      const uint16_t *xr = &xb[static_cast<size_t>(r) * kH];
      // routing: bf16 logits, top 8 (ties to the lower id), softmax of the 8
      std::vector<std::pair<float, int>> v(kE);
      for (int e = 0; e < kE; ++e) {
        double acc = 0;
        for (int c = 0; c < kH; ++c) acc += double(bf16_val(xr[c])) * bf16_val(router[static_cast<size_t>(e) * kH + c]);
        const float l = bfr(acc);
        v[e] = {l == 0.f ? 0.f : l, e};
      }
      std::stable_sort(v.begin(), v.end(), [](const auto &l, const auto &rr) { return l.first > rr.first; });
      double zz = 0;
      std::vector<double> wexp(kK);
      for (int j = 0; j < kK; ++j) zz += wexp[j] = std::exp(double(v[j].first) - v[0].first);
      bool rok = true;
      for (int j = 0; j < kK; ++j)
        rok &= ids[static_cast<size_t>(r) * kK + j] == v[j].second && std::fabs(topw[static_cast<size_t>(r) * kK + j] - wexp[j] / zz) <= 1e-5;
      route_bad += !rok;
      // this card's expert sum: ascending id, y_e = bf16(h_c . Wd_c) per expert
      std::vector<std::pair<int, double>> sel(kK);
      for (int j = 0; j < kK; ++j) sel[j] = {v[j].second, wexp[j] / zz};
      std::sort(sel.begin(), sel.end());
      std::vector<double> ref(kH, 0.0);
      for (const auto &[e, wt] : sel) {
        const Gptq &G = ex(e);
        std::vector<double> h(kIL);
        for (int i = 0; i < kIL; ++i) {
          const int col = kCard * kIL + i;
          double gg = 0, uu = 0;
          for (int c = 0; c < kH; ++c) {
            const double xv = bf16_val(xr[c]);
            gg += xv * deq(G.qg, G.sg, kI, c, col);
            uu += xv * deq(G.qu, G.su, kI, c, col);
          }
          const double gb = bfr(gg), ub = bfr(uu);
          h[i] = bfr(gb / (1.0 + std::exp(-gb)) * ub);
        }
        for (int n = 0; n < kH; ++n) {
          double y = 0;
          for (int i = 0; i < kIL; ++i) y += h[i] * deq(G.qd, G.sd, kH, kCard * kIL + i, n);
          ref[n] += wt * bfr(y);
        }
      }
      double rss = 0;
      for (double vv : ref) rss += vv * vv;
      const double rms = std::sqrt(rss / kH);
      for (int n = 0; n < kH; ++n) {
        const double dlt = part[static_cast<size_t>(r) * kH + n] - ref[n];
        se += dlt * dlt, sr += ref[n] * ref[n];
        worst = std::max(worst, std::fabs(dlt) / std::max(rms, 1e-30));
      }
      ++checked;
    }
    const double rel = std::sqrt(se / std::max(sr, 1e-300));
    const bool ok = route_bad == 0 && (a8 || (rel <= 4e-3 && worst <= 1.0 / 32));
    std::printf("  check vs float64 (%d rows): routing %s; expert sum rel rms %.3e, max |err| / row rms %.3e %s\n", checked, route_bad ? "DIFFERS" : "exact (ids; weights 1e-5)",
                rel, worst, a8 ? "(W4A8: lossy by design, reported)" : ok ? "ok" : "FAIL");
    if (a8 && form == "0" && !part_w4.empty()) {
      double dd = 0, nn = 0;
      for (size_t i = 0; i < part.size(); ++i) dd += double(part[i] - part_w4[i]) * (part[i] - part_w4[i]), nn += double(part_w4[i]) * part_w4[i];
      std::printf("  W4A8 vs W4A16 on the device, every row: rel rms %.3e\n", std::sqrt(dd / std::max(nn, 1e-300)));
    }
    fails += !ok;
  }
  std::printf("%s\n", fails ? "FAIL" : "ok");
  return fails ? 1 : 0;
}
