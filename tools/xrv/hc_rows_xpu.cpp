// XRV: Qwen4's hyper-connection mixer in prefill (hc_mixer_rows: combine + norm, the down GEMM + silu, the up GEMM +
// gate mix) at Qwen4's shape: 4 streams of hidden 2048, low rank 256, 4 injection rows in the down matrix (n 260, padded
// to 272), bf16 weights. Correctness and timing on one card.
//
// Data: deterministic synthetic. Residual streams and the pending block N(0, 1), injection logits N(0, 1), weights
// N(0, 1 / sqrt(k)), norm weights N(0, 0.1). The mixer runs as production calls it: pending block, injection logits
// from the previous mixer's down output.
// Correctness: --check-rows rows, spread over the chunk, against hc_mix_ref (hc.hpp's host reference: the mixer's steps in
// float64 with production's bf16 rounding points). Compared: the combined residual, the down output (low-rank
// lora + the next injection logits), and the mixer's output (bf16).
// Bounds: output and residual bf16 scaled error <= 1/64 with <= 2 % of bits differing (bf16 GEMM outputs may round one
// ulp apart); the down output rounded to bf16 rel rms <= 1e-3. The device keeps it in fp32 but every consumer reads it
// through bf16 (the silu's input, the next combine's injection logits) and the reference's GEMM rounds it to bf16: the
// unrounded fp32 sits ~1.6e-3 rel rms from that by the rounding alone (printed, not gated).
// Timing: per stage from the in-order queue's device events over --repeat calls after --warmup (combine + norm; down
// GEMM + sum + silu; up GEMM + gate mix), the residual re-uploaded before each call. Achieved TFLOPS of the two GEMMs
// against the nominal bf16 peak (EUs x max clock x 256).
//
// xenithium-xrv-hc-rows [--rows 4096] [--seed N] [--warmup N] [--repeat N] [--check-rows N] [--device N]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/residual/hc.hpp"
#include "xrv_host.hpp"

namespace k = xenithium::kernels;
using namespace xrvh;
using bf = k::hc_bf16;

namespace {
constexpr int kS = 4, kHd = 2048, kW = kS * kHd, kR = 256, kDn = (kR + kS + 15) / 16 * 16;
[[noreturn]] void fail(const std::string &m) {
  std::fprintf(stderr, "xrv hc rows: %s\n", m.c_str());
  std::exit(1);
}
double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5))];
}
uint64_t t_start(const sycl::event &e) { return e.get_profiling_info<sycl::info::event_profiling::command_start>(); }
uint64_t t_end(const sycl::event &e) { return e.get_profiling_info<sycl::info::event_profiling::command_end>(); }
// bf16 rows vs the reference's: per row rms-scaled error, bits differing
struct BCmp {
  double scaled = 0;
  size_t mism = 0, n = 0;
  void add(const uint16_t *d, const uint16_t *g, int len) {
    double ss = 0;
    for (int i = 0; i < len; ++i) ss += double(bf16_val(g[i])) * bf16_val(g[i]);
    const double rms = std::sqrt(ss / len);
    for (int i = 0; i < len; ++i) {
      ++n;
      mism += d[i] != g[i];
      const double a = bf16_val(d[i]), e = bf16_val(g[i]);
      scaled = std::max(scaled, std::isfinite(a) ? std::fabs(a - e) / std::max({std::fabs(e), rms, 1e-30}) : INFINITY);
    }
  }
  bool ok() const { return scaled <= 1.0 / 64 && mism <= 0.02 * static_cast<double>(n); }
  std::string text() const {
    char b[160];
    std::snprintf(b, sizeof b, "scaled %.3e, %zu / %zu bits differ (%.3f %%) %s", scaled, mism, n, 100.0 * mism / std::max<size_t>(n, 1), ok() ? "ok" : "FAIL");
    return b;
  }
};
}  // namespace

int main(int argc, char **argv) {
  int M = 4096, warmup = 2, repeat = 10, check = 32, device = 0;
  uint64_t seed = 11;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--rows") M = std::atoi(v.c_str());
    else if (a == "--seed") seed = std::strtoull(v.c_str(), nullptr, 10);
    else if (a == "--warmup") warmup = std::atoi(v.c_str());
    else if (a == "--repeat") repeat = std::atoi(v.c_str());
    else if (a == "--check-rows") check = std::atoi(v.c_str());
    else if (a == "--device") device = std::atoi(v.c_str());
    else fail("unknown flag " + a);
  }
  if (M < 1 || M > 16384 || repeat < 1 || check < 1) fail("flags");
  k::HcShape s;
  s.streams = kS;
  s.hidden = kHd;
  s.lowrank = kR;
  if (!k::hc_fast_supported(s)) fail("hc_fast_supported is false at 4 x 2048 / 256: hc_mixer_rows refuses the shape");

  Rng g(seed);
  auto gen = [&](size_t n, double sd) {
    std::vector<uint16_t> v(n);
    for (auto &e : v) e = bf16_bits(static_cast<float>(sd * g.gauss()));
    return v;
  };
  const std::vector<uint16_t> res0 = gen(static_cast<size_t>(M) * kW, 1.0), block = gen(static_cast<size_t>(M) * kHd, 1.0), norm = gen(kW, 0.1);
  std::vector<uint16_t> down = gen(static_cast<size_t>(kDn) * kW, 1.0 / std::sqrt(double(kW))), up = gen(static_cast<size_t>(kW) * kR, 1.0 / std::sqrt(double(kR)));
  for (size_t i = static_cast<size_t>(kR + kS) * kW; i < down.size(); ++i) down[i] = 0;  // the padding rows
  std::vector<float> lora_in(static_cast<size_t>(M) * kDn, 0.f);  // the previous mixer's down output: its injection logits
  for (int r = 0; r < M; ++r)
    for (int j = 0; j < kS; ++j) lora_in[static_cast<size_t>(r) * kDn + kR + j] = static_cast<float>(g.gauss());

  const std::vector<sycl::device> devs = sycl::device::get_devices(sycl::info::device_type::gpu);
  if (device < 0 || device >= static_cast<int>(devs.size())) fail("no GPU " + std::to_string(device));
  sycl::queue q(devs[device], sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
  auto dev = [&](size_t bytes, const void *src) {
    void *p = sycl::malloc_device(std::max<size_t>(bytes, 64), q);
    if (!p) fail("device allocation");
    if (src) q.memcpy(p, src, bytes).wait();
    else q.memset(p, 0, std::max<size_t>(bytes, 64)).wait();
    return p;
  };
  k::HcWeights w;
  w.norm = static_cast<const bf *>(dev(norm.size() * 2, norm.data()));
  {
    std::vector<uint16_t> pd(k::dense_packed_elems(kDn, kW)), pu(k::dense_packed_elems(kW, kR));
    k::pack_dense_bf16(down.data(), kDn, kW, pd.data());
    k::pack_dense_bf16(up.data(), kW, kR, pu.data());
    w.down = k::DenseWeights{dev(pd.size() * 2, pd.data()), nullptr, k::DenseKind::bf16, kDn, kW};
    w.up = k::DenseWeights{dev(pu.size() * 2, pu.data()), nullptr, k::DenseKind::bf16, kW, kR};
  }
  k::HcState st;
  st.res[0] = static_cast<bf *>(dev(res0.size() * 2, res0.data()));
  st.res[1] = static_cast<bf *>(dev(res0.size() * 2, nullptr));
  st.lora[0] = static_cast<float *>(dev(lora_in.size() * 4, lora_in.data()));
  st.lora[1] = static_cast<float *>(dev(lora_in.size() * 4, nullptr));
  st.cur = 0, st.lcur = 0, st.lora_ld = kDn;
  k::HcRowsScratch sc;
  sc.xn = static_cast<bf *>(dev(static_cast<size_t>(M) * kW * 2, nullptr));
  sc.s = static_cast<bf *>(dev(static_cast<size_t>(M) * kR * 2, nullptr));
  sc.gate = static_cast<float *>(dev(static_cast<size_t>(M) * kW * 4, nullptr));
  sc.part = static_cast<float *>(dev(static_cast<size_t>(k::kHcDownKs) * M * kDn * 4, nullptr));
  const bf *blk = static_cast<const bf *>(dev(block.size() * 2, block.data()));
  bf *out = static_cast<bf *>(dev(static_cast<size_t>(M) * kHd * 2, nullptr));

  std::vector<double> tn, td, tu, tt;
  for (int it = 0; it < warmup + repeat; ++it) {
    q.memcpy(st.res[0], res0.data(), res0.size() * 2).wait();  // the combine updates the residual in place
    const k::HcEvents e = k::hc_mixer_rows_part(q, s, 0, M, st, blk, w, sc, out);
    q.wait_and_throw();
    if (it < warmup) continue;
    tn.push_back((t_end(e.norm) - t_start(e.norm)) * 1e-6);
    td.push_back((t_end(e.down) - t_end(e.norm)) * 1e-6);
    tu.push_back((t_end(e.up) - t_end(e.down)) * 1e-6);
    tt.push_back((t_end(e.up) - t_start(e.norm)) * 1e-6);
  }
  const auto &d = devs[device];
  const double eus = d.get_info<sycl::info::device::max_compute_units>(), mhz = d.get_info<sycl::info::device::max_clock_frequency>();
  const double peak = eus * mhz * 1e6 * 256 / 1e12;
  const double ops_dn = 2.0 * M * kW * (kR + kS), ops_up = 2.0 * M * kR * kW;
  std::printf("device %s: nominal bf16 peak %.1f TFLOPS (%.0f EUs x %.0f MHz x 256)\n", d.get_info<sycl::info::device::name>().c_str(), peak, eus, mhz);
  std::printf("hc_mixer_rows: %d rows, %d streams x %d, low rank %d (+%d injection rows, down n %d)\n", M, kS, kHd, kR, kS, kDn);
  std::printf("  combine + norm      %8.3f ms (p90 %.3f)  %6.1f GB/s (res in + out, block, xn out)\n", pct(tn, 0.5), pct(tn, 0.9),
              (static_cast<double>(M) * (kW * 2 * 2 + kHd * 2 + kW * 2)) / (pct(tn, 0.5) * 1e-3) / 1e9);
  std::printf("  down GEMM + silu    %8.3f ms (p90 %.3f)  %6.2f TFLOPS = %5.1f %% of peak\n", pct(td, 0.5), pct(td, 0.9), ops_dn / (pct(td, 0.5) * 1e-3) / 1e12,
              100.0 * ops_dn / (pct(td, 0.5) * 1e-3) / 1e12 / peak);
  std::printf("  up GEMM + gate mix  %8.3f ms (p90 %.3f)  %6.2f TFLOPS = %5.1f %% of peak\n", pct(tu, 0.5), pct(tu, 0.9), ops_up / (pct(tu, 0.5) * 1e-3) / 1e12,
              100.0 * ops_up / (pct(tu, 0.5) * 1e-3) / 1e12 / peak);
  std::printf("  mixer               %8.3f ms (p90 %.3f)\n", pct(tt, 0.5), pct(tt, 0.9));

  // ---- correctness on sampled rows (the last call's results) ----
  std::vector<uint16_t> dres(res0.size()), dout(static_cast<size_t>(M) * kHd);
  std::vector<float> dlora(lora_in.size());
  q.memcpy(dres.data(), st.res[0], dres.size() * 2).wait();
  q.memcpy(dout.data(), out, dout.size() * 2).wait();
  q.memcpy(dlora.data(), st.lora[1], dlora.size() * 4).wait();
  std::vector<float> dw(down.size()), uw(up.size());
  for (size_t i = 0; i < down.size(); ++i) dw[i] = bf16_val(down[i]);
  for (size_t i = 0; i < up.size(); ++i) uw[i] = bf16_val(up[i]);
  const k::RefMatrix rd{dw.data(), nullptr, kDn, kW}, ru{uw.data(), nullptr, kW, kR};
  BCmp cres, cout;
  double le = 0, ln = 0, le32 = 0;
  for (int ci = 0; ci < check; ++ci) {
    const int r = static_cast<int>((static_cast<long long>(ci) * (M - 1)) / std::max(1, check - 1));
    std::vector<uint16_t> rr(res0.begin() + static_cast<size_t>(r) * kW, res0.begin() + static_cast<size_t>(r + 1) * kW), xn(kW), o(kHd);
    std::vector<float> inj(kS), lo(kDn);
    for (int j = 0; j < kS; ++j) inj[j] = lora_in[static_cast<size_t>(r) * kDn + kR + j];
    k::hc_mix_ref(s, 1, rr.data(), block.data() + static_cast<size_t>(r) * kHd, inj.data(), norm.data(), rd, ru, xn.data(), lo.data(), o.data());
    cres.add(dres.data() + static_cast<size_t>(r) * kW, rr.data(), kW);
    cout.add(dout.data() + static_cast<size_t>(r) * kHd, o.data(), kHd);
    for (int c = 0; c < kR + kS; ++c) {
      const float dv = dlora[static_cast<size_t>(r) * kDn + c];
      const double dd = double(bfr(dv)) - lo[c], d32 = double(dv) - lo[c];
      le += dd * dd, le32 += d32 * d32, ln += double(lo[c]) * lo[c];
    }
  }
  const double lrel = std::sqrt(le / std::max(ln, 1e-300)), lrel32 = std::sqrt(le32 / std::max(ln, 1e-300));
  const bool ok = cres.ok() && cout.ok() && lrel <= 1e-3;
  std::printf("  check vs hc_mix_ref (%d rows): residual %s | output %s | down output (lora + injection) as bf16 rel rms %.3e %s (its fp32 %.3e: bf16 "
              "rounding)\n%s\n", check, cres.text().c_str(), cout.text().c_str(), lrel, lrel <= 1e-3 ? "ok" : "FAIL", lrel32, ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}
