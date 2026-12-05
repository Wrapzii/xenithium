// XRV: Qwen4's PLE block in prefill (ple_rows: the step's n-gram rows up from pinned host memory, the kv GEMM on int8
// weights, the gate, the dilated conv + residual) at Qwen4's shape: 4 streams of hidden 2048, n-gram embedding 16 x 128
// = 2048, kv n = 4 x 2048 + 2048. One card, one sequence at position 0 (the conv's taps before 0 read zero), the server's
// gate slices (kPleRowsSub rows).
//
// Data: deterministic synthetic: embedding rows N(0, 0.3), residual N(0, 0.7), kv weights N(0, 0.02) quantised to int8
// per row (quantize_i8_rows, as the loader does), norms N(0, 0.2), conv N(0, 0.4) (test_ple's model).
// Correctness: --check-rows rows spread over the chunk (with rows 0..9, whose taps start before 0) against an
// independent host chain: kv in float64 from the int8 weights then bf16, ple_ref_gate, the conv inputs of the row and
// its three taps from the same chain, ple_ref_conv. Bound: the residual's bf16 scaled error <= 1/64 with <= 5 % of
// bits differing (a kv value one bf16 ulp apart moves the gate; test_ple's bounds).
// Timing: device events over --repeat calls after --warmup: the call (first launch's start to the conv's end) and each
// returned launch (the last of its kind). The kv GEMM's TFLOPS against the nominal bf16 peak (bf16 x int8 weights).
//
// xenithium-xrv-ple-rows [--rows 4096] [--seed N] [--warmup N] [--repeat N] [--check-rows N] [--device N]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/embed/ple.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xrv_host.hpp"

namespace k = xenithium::kernels;
using namespace xrvh;
using bf = k::ple_bf16;

namespace {
constexpr int kHd = 2048, kS = 4, kEmb = 2048, kC = kS * kHd, kKV = kC + kHd;
[[noreturn]] void fail(const std::string &m) {
  std::fprintf(stderr, "xrv ple rows: %s\n", m.c_str());
  std::exit(1);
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
}  // namespace

int main(int argc, char **argv) {
  int M = 4096, warmup = 2, repeat = 10, check = 24, device = 0;
  uint64_t seed = 13;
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
  if (M < 16 || M > 16384 || repeat < 1 || check < 1) fail("flags");
  const k::PleShape s{kHd, kS, kEmb, 1e-6f};

  Rng g(seed);
  auto vec = [&](size_t n, double sd) {
    std::vector<float> v(n);
    for (auto &x : v) x = bfr(sd * g.gauss());
    return v;
  };
  const std::vector<float> nk = vec(kC, 0.2), nq = vec(kC, 0.2), ncw = vec(kC, 0.2), cw = vec(static_cast<size_t>(kC) * k::kPleTaps, 0.4);
  std::vector<uint16_t> wb(static_cast<size_t>(kKV) * kEmb);
  for (auto &x : wb) x = bf16_bits(static_cast<float>(0.02 * g.gauss()));
  std::vector<int8_t> codes(wb.size());
  std::vector<float> wsc(kKV);
  k::quantize_i8_rows(wb.data(), kKV, kEmb, codes.data(), wsc.data(), 1);
  std::vector<uint16_t> emb(static_cast<size_t>(M) * kEmb), res0(static_cast<size_t>(M) * kC);
  for (auto &x : emb) x = bf16_bits(static_cast<float>(0.3 * g.gauss()));
  for (auto &x : res0) x = bf16_bits(static_cast<float>(0.7 * g.gauss()));
  auto bits = [](const std::vector<float> &v) {
    std::vector<uint16_t> b(v.size());
    for (size_t i = 0; i < v.size(); ++i) b[i] = bf16_bits(v[i]);
    return b;
  };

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
  k::PleWeights w;
  {
    std::vector<int8_t> packed(k::dense_packed_elems(kKV, kEmb));
    k::pack_dense_i8(codes.data(), kKV, kEmb, packed.data());
    w.kv = k::DenseWeights{dev(packed.size(), packed.data()), static_cast<const float *>(dev(wsc.size() * 4, wsc.data())), k::DenseKind::i8, kKV, kEmb};
    const auto bnk = bits(nk), bnq = bits(nq), bncw = bits(ncw), bcw = bits(cw);
    w.nk = static_cast<const bf *>(dev(bnk.size() * 2, bnk.data()));
    w.nq = static_cast<const bf *>(dev(bnq.size() * 2, bnq.data()));
    w.ncw = static_cast<const bf *>(dev(bncw.size() * 2, bncw.data()));
    w.conv = static_cast<const bf *>(dev(bcw.size() * 2, bcw.data()));
  }
  k::PleState st;
  st.ring = static_cast<bf *>(dev(k::ple_ring_elems(s) * 2, nullptr));
  k::PleRowsScratch sc;
  sc.sub_rows = M > k::kPleRowsSub ? k::kPleRowsSub : 0;
  const size_t sub = sc.sub_rows > 0 ? static_cast<size_t>(sc.sub_rows) : static_cast<size_t>(M);
  sc.emb = static_cast<bf *>(dev(sub * kEmb * 2, nullptr));
  sc.kv = static_cast<float *>(dev(sub * kKV * 4, nullptr));
  sc.gated = static_cast<bf *>(dev(static_cast<size_t>(M) * kC * 2, nullptr));
  sc.x = static_cast<bf *>(dev(static_cast<size_t>(M) * kC * 2, nullptr));
  bf *res = static_cast<bf *>(dev(res0.size() * 2, nullptr));
  auto *pinned = static_cast<uint16_t *>(sycl::malloc_host(emb.size() * 2, q));
  if (!pinned) fail("pinned allocation");
  std::memcpy(pinned, emb.data(), emb.size() * 2);

  std::vector<double> tcall, tk, tg, tc, tu;
  for (int it = 0; it < warmup + repeat; ++it) {
    q.memcpy(res, res0.data(), res0.size() * 2).wait();
    q.memset(st.ring, 0x7f, k::ple_ring_elems(s) * 2).wait();  // garbage: positions < 0 must not be read
    const k::PleEvents e = k::ple_rows(q, s, M, 0, reinterpret_cast<const bf *>(pinned), w, st, sc, res);
    q.wait_and_throw();
    if (it < warmup) continue;
    try {
      tcall.push_back((e.conv.get_profiling_info<sycl::info::event_profiling::command_end>() - e.up.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-6);
    } catch (...) {
    }
    tu.push_back(ev_ms(e.up)), tk.push_back(ev_ms(e.kv)), tg.push_back(ev_ms(e.gate)), tc.push_back(ev_ms(e.conv));
  }
  const auto &d = devs[device];
  const double eus = d.get_info<sycl::info::device::max_compute_units>(), mhz = d.get_info<sycl::info::device::max_clock_frequency>();
  const double peak = eus * mhz * 1e6 * 256 / 1e12, ops = 2.0 * M * kEmb * kKV;
  std::printf("device %s: nominal bf16 peak %.1f TFLOPS\n", d.get_info<sycl::info::device::name>().c_str(), peak);
  std::printf("ple_rows: %d rows at position 0, %d streams x %d, emb %d, kv n %d, gate slices of %zu rows\n", M, kS, kHd, kEmb, kKV, sub);
  std::printf("  call (first launch to the conv's end) %8.3f ms (p90 %.3f): kv GEMM %.1f G ops = %.2f TFLOPS over the whole call (%.1f %% of peak)\n", pct(tcall, 0.5),
              pct(tcall, 0.9), ops / 1e9, ops / (pct(tcall, 0.5) * 1e-3) / 1e12, 100.0 * ops / (pct(tcall, 0.5) * 1e-3) / 1e12 / peak);
  std::printf("  last launch of each kind: rows up %.3f ms, kv GEMM %.3f ms, gate %.3f ms, conv %.3f ms\n", pct(tu, 0.5), pct(tk, 0.5), pct(tg, 0.5), pct(tc, 0.5));

  // ---- the host chain on sampled rows ----
  std::vector<uint16_t> dres(res0.size());
  q.memcpy(dres.data(), res, dres.size() * 2).wait();
  std::vector<float> deq(codes.size());
  for (int n = 0; n < kKV; ++n)
    for (int j = 0; j < kEmb; ++j) deq[static_cast<size_t>(n) * kEmb + j] = codes[static_cast<size_t>(n) * kEmb + j] * wsc[n];
  struct RowRef {
    std::vector<float> gated, normed;
  };
  std::vector<int> want;
  for (int r = 0; r < 10 && r < M; ++r) want.push_back(r);
  for (int ci = 0; ci < check; ++ci) want.push_back(static_cast<int>((static_cast<long long>(ci) * (M - 1)) / std::max(1, check - 1)));
  std::sort(want.begin(), want.end());
  want.erase(std::unique(want.begin(), want.end()), want.end());
  std::vector<RowRef> cache(M);
  auto gate_of = [&](int r) -> const RowRef & {
    RowRef &R = cache[r];
    if (!R.gated.empty()) return R;
    std::vector<float> e(kEmb), key(kC), val(kHd), rv(kC);
    for (int j = 0; j < kEmb; ++j) e[j] = bf16_val(emb[static_cast<size_t>(r) * kEmb + j]);
    for (int n = 0; n < kKV; ++n) {
      double acc = 0;
      for (int j = 0; j < kEmb; ++j) acc += static_cast<double>(deq[static_cast<size_t>(n) * kEmb + j]) * e[j];
      (n < kC ? key[n] : val[n - kC]) = bfr(acc);
    }
    for (int i = 0; i < kC; ++i) rv[i] = bf16_val(res0[static_cast<size_t>(r) * kC + i]);
    R.gated.resize(kC), R.normed.resize(kC);
    k::ple_ref_gate(kHd, kS, key.data(), val.data(), rv.data(), nk.data(), nq.data(), ncw.data(), s.eps, R.gated.data(), R.normed.data());
    return R;
  };
  size_t mism = 0, n = 0;
  double scaled = 0;
  for (int r : want) {
    const RowRef &R = gate_of(r);
    const float *taps[k::kPleTaps];
    for (int j = 0; j < k::kPleTaps; ++j) {
      const int t = r - k::kPleDil * (k::kPleTaps - 1 - j);
      taps[j] = t >= 0 ? gate_of(t).normed.data() : nullptr;
    }
    std::vector<float> o(kC);
    for (int i = 0; i < kC; ++i) o[i] = bf16_val(res0[static_cast<size_t>(r) * kC + i]);
    k::ple_ref_conv(kC, taps, cw.data(), R.gated.data(), o.data());
    double ss = 0;
    for (float v : o) ss += double(v) * v;
    const double rms = std::sqrt(ss / kC);
    for (int i = 0; i < kC; ++i) {
      const uint16_t db = dres[static_cast<size_t>(r) * kC + i], rb = bf16_bits(o[i]);
      ++n;
      mism += db != rb;
      const double a = bf16_val(db), b = o[i];
      scaled = std::max(scaled, std::isfinite(a) ? std::fabs(a - b) / std::max({std::fabs(b), rms, 1e-30}) : INFINITY);
    }
  }
  const bool ok = scaled <= 1.0 / 64 && mism <= 0.05 * static_cast<double>(n);
  std::printf("  check vs the host chain (%zu rows, incl. rows 0-9): residual scaled %.3e, %zu / %zu bits differ (%.3f %%) %s\n%s\n", want.size(), scaled, mism, n,
              100.0 * mism / std::max<size_t>(n, 1), ok ? "ok" : "FAIL", ok ? "ok" : "FAIL");
  sycl::free(pinned, q);
  return ok ? 0 : 1;
}
