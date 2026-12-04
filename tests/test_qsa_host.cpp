// Host-only gate for QSA (precise floating point, like the code under test): YaRN correction
// bounds, the rotary table, the int8 KV codes.
#include <algorithm>
#include <cstring>
#include <functional>
#include <iterator>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/attention/qsa_ref.hpp"
#include "xenithium/kernels/attention/trained_qsa_pages.hpp"

namespace {
namespace k = xenithium::kernels;
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
float bfr(float v) { return k::bf16_value(k::bf16_bits(v)); }

void test_host() {
  {
    bool ok = true;
    const int dims[3] = {64, 128, 256}, lo[3] = {14, 28, 56}, hi[3] = {22, 43, 85};
    for (int i = 0; i < 3; ++i) {
      const auto b = k::qsa_yarn_bounds(dims[i], 1e7, 262144, 32, 1);
      ok &= b.low == lo[i] && b.high == hi[i];
    }
    expect(ok, "YaRN correction bounds at factor 2, theta 1e7, 262,144 trained: 14/22, 28/43, 56/85 (rotary 64 / 128 / 256)");
  }
  {
    const auto t = k::qsa_rope_table(300000, 64, 1e7, k::QsaYarn{});
    bool ok = true;
    for (int64_t p : {0LL, 1LL, 777LL, 262143LL, 299999LL})
      for (int i = 0; i < 32; ++i) {
        const float inv = 1.0f / std::pow(1e7f, static_cast<float>(2 * i) / 64.f);
        const float ang = static_cast<float>(p) * inv;
        ok &= t[p * 64 + i] == k::bf16_bits(static_cast<float>(std::cos(static_cast<double>(ang))));
        ok &= t[p * 64 + 32 + i] == k::bf16_bits(static_cast<float>(std::sin(static_cast<double>(ang))));
      }
    k::QsaYarn y2;
    y2.factor = 2;
    const auto t2 = k::qsa_rope_table(4, 64, 1e7, y2);
    const auto b = k::qsa_yarn_bounds(64, 1e7, 262144, 32, 1);
    const float mscale = static_cast<float>(1 + 0.1 * std::log(2.0));
    ok &= t2[0] == k::bf16_bits(mscale);  // cos(0) = attention factor
    for (int i = 0; i < 32; ++i) {
      const float pf = std::pow(1e7f, static_cast<float>(2 * i) / 64.f);
      const float want = i < b.low ? 1.0f / pf : (i > b.high ? 1.0f / (2.f * pf) : -1.f);
      if (want < 0) continue;
      ok &= t2[64 + i] == k::bf16_bits(static_cast<float>(std::cos(static_cast<double>(1.f * want))) * mscale);
    }
    expect(ok, "rotary table: factor 1 == the plain fp32-angle formula; YaRN 2: cos(0) = 1 + 0.1 ln 2, pairs below / above the ramp keep / halve");
  }
  {
    // The load's automatic factor for a max context (qsa_yarn_for): 1 up to the trained positions, past them the
    // smallest factor in steps of 0.01 reaching it; whole factors exact, so their tables equal the integer rule's.
    struct Case {
      int64_t ctx, trained;
      double factor;
    };
    const Case cs[] = {{64, 262144, 1.0},        {262144, 262144, 1.0},    {262208, 262144, 1.01},  {333000, 262144, 1.28},
                       {524288, 262144, 2.0},    {524352, 262144, 2.01},   {1048576, 262144, 4.0},  {1048576, 524288, 2.0},
                       {600000, 524288, 1.15}};
    bool ok = true;
    for (const Case &c : cs) {
      const k::QsaYarn y = k::qsa_yarn_for(c.ctx, c.trained);
      const bool hit = y.factor == c.factor && y.orig == c.trained && y.attn_factor == 0;
      const bool reaches = static_cast<double>(c.trained) * y.factor >= static_cast<double>(c.ctx);
      const bool smallest = y.factor == 1.0 || static_cast<double>(c.trained) * (y.factor - 0.01) < static_cast<double>(c.ctx);
      if (!(hit && reaches && smallest))
        std::printf("  qsa_yarn_for(%lld, %lld) = %.6f (want %.2f)\n", static_cast<long long>(c.ctx), static_cast<long long>(c.trained), y.factor, c.factor);
      ok &= hit && reaches && smallest;
    }
    k::QsaYarn whole;  // the integer rule: factor ceil(context / trained), orig 262,144
    whole.factor = 4;
    ok &= k::qsa_rope_table(4096, 64, 1e7, k::qsa_yarn_for(1048576, 262144)) == k::qsa_rope_table(4096, 64, 1e7, whole);
    ok &= k::qsa_rope_table(4096, 64, 1e7, k::qsa_yarn_for(262144, 262144)) == k::qsa_rope_table(4096, 64, 1e7, k::QsaYarn{});
    expect(ok, "YaRN auto factor: 1 to the trained positions, then the smallest 0.01 step reaching the context (333,000 -> 1.28); "
               "whole factors give the integer rule's table, factor 1 the plain table");
  }
  {
    // int8 KV codes: the amax element at +-127, every code the nearest multiple of the scale, an
    // all-zero row = 0 codes / 0 scale.
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.f, 3.f);
    bool ok = true;
    double e8 = 0, ss = 0;
    for (int rep = 0; rep < 200 && ok; ++rep) {
      std::vector<float> x(256);
      const float sc = std::ldexp(1.f, rep % 40 - 20);
      for (auto &v : x) v = bfr(nd(rng) * sc);
      std::vector<int8_t> c(256);
      float s;
      k::qsa_ref_i8(x.data(), 256, c.data(), &s);
      int top = 0;
      for (int i = 0; i < 256; ++i) {
        const double q = static_cast<double>(c[i]) * s;
        // nearest up to the rounding of 127 / amax vs amax / 127 (a tie can go either way)
        ok &= c[i] >= -127 && c[i] <= 127 && std::fabs(q - x[i]) <= 0.5 * s * (1 + 1e-4);
        top = std::max(top, std::abs(static_cast<int>(c[i])));
        e8 += (q - x[i]) * (q - x[i]);
        ss += static_cast<double>(x[i]) * x[i];
      }
      ok &= top == 127;
    }
    std::vector<float> z(256, 0.f);
    std::vector<int8_t> cz(256, 1);
    float sz = 1.f;
    k::qsa_ref_i8(z.data(), 256, cz.data(), &sz);
    ok &= sz == 0.f && std::all_of(cz.begin(), cz.end(), [](int8_t v) { return v == 0; });
    char what[200];
    std::snprintf(what, sizeof what, "int8 KV codes: amax at +-127, every code the nearest, zero row = 0 (relative RMS error %.2e)",
                  std::sqrt(e8 / ss));
    expect(ok, what);
  }
}

void test_trained_pages() {
  std::vector<int32_t> ids(k::kTrainedQsaTopBlocks);
  std::iota(ids.begin(), ids.end(), 0);
  int32_t entries[k::kTrainedQsaPages]{};
  expect(k::trained_qsa_pack_row(2047, ids.data(), 512, entries) == 0 &&
         k::trained_qsa_pack_row(2048, ids.data(), 512, entries) == 0,
         "trained page pack: all-visible prefix and first partial block stay dense");

  // 512 selected blocks end on page 31; the current block on page 33 is
  // mandatory even though the intermediate page wasn't selected.
  const int pos = 33 * k::kQsaPage + 4;
  const int n = k::trained_qsa_pack_row(pos, ids.data(), 512, entries);
  const uint32_t last = k::trained_qsa_mask(entries[32]);
  expect(n == 33 && k::trained_qsa_page(entries[31]) == 31 && k::trained_qsa_mask(entries[31]) == 0xffffu &&
         k::trained_qsa_page(entries[32]) == 33 && last == 2 &&
         !k::trained_qsa_keeps(last, 3) && k::trained_qsa_keeps(last, 4) && !k::trained_qsa_keeps(last, 8),
         "trained page pack: ordered logical pages include the current block without adding skipped blocks");

  int32_t physical[34]{};
  physical[33] = 7;
  expect(k::trained_qsa_page_base(physical, k::trained_qsa_page(entries[32]), 3, 1) == (7 * 3 + 1) * k::kQsaPage,
         "trained page walk uses the slot's nonidentity physical page table");
  ids.back() = (pos + 1) / k::kQsaCompress;
  const bool rejects_future = k::trained_qsa_pack_row(pos, ids.data(), 512, entries) == -1;
  ids.back() = ids[510];
  expect(rejects_future && k::trained_qsa_pack_row(pos, ids.data(), 512, entries) == -1,
         "trained page pack rejects future and duplicate blocks");
}

// The packed plan is shared by the decode handoff and the XMX prefill mask
// path. Test mixed dense/sparse rows and per-head fallback without a GPU.
void test_trained_plan_regressions() {
  std::vector<int32_t> first(512); std::iota(first.begin(), first.end(), 0);
  std::vector<int32_t> with_own=first; with_own.back()=528;
  int32_t a[k::kTrainedQsaPages]{}, b[k::kTrainedQsaPages]{};
  const int n0=k::trained_qsa_pack_row(2115,first.data(),512,a);
  const int n1=k::trained_qsa_pack_row(2115,with_own.data(),512,b);
  expect(n0==33 && n1==33 && k::trained_qsa_page(a[32])==33 && k::trained_qsa_mask(a[32])==1 &&
         k::trained_qsa_page(b[32])==33 && k::trained_qsa_mask(b[32])==1,
         "trained plan: current block appears exactly once whether selected or appended");

  auto reversed=first; std::reverse(reversed.begin(),reversed.end());
  const std::vector<k::TrainedQsaRow> mixed={{2047,first},{2115,reversed}};
  const auto plan=k::trained_qsa_plan(mixed,4);
  bool ok=plan.sparse() && plan.counts.size()==8 && plan.entries.size()==2*k::kTrainedQsaPages;
  if(ok) {
    for(int h=0;h<4;++h) ok &= plan.counts[h]==0 && plan.counts[4+h]==n0;
    ok &= std::all_of(plan.entries.begin(),plan.entries.begin()+k::kTrainedQsaPages,[](int x){return x==0;});
    ok &= std::equal(a,a+n0,plan.entries.begin()+k::kTrainedQsaPages);
  }
  expect(ok,"trained plan: mixed dense/sparse rows retain per-head dense fallback and sort unsorted input");
  const std::vector<k::TrainedQsaRow> all_dense={{2047,first}};
  const auto dense=k::trained_qsa_plan(all_dense,1);
  expect(!dense.sparse() && dense.counts.empty(),"trained plan: all-visible rows use stock dense dispatch");

  bool duplicate=false, future=false, missing=false, bad_heads=false;
  auto rejects=[&](const std::vector<int32_t> &v){try { const std::vector<k::TrainedQsaRow> rows={{2115,v}}; (void)k::trained_qsa_plan(rows,1); return false; } catch(const std::invalid_argument&) { return true; }};
  auto bad=first; bad.back()=bad[510]; duplicate=rejects(bad);
  bad=first; bad.back()=529; future=rejects(bad);
  bad=first; bad.pop_back(); missing=rejects(bad);
  try { (void)k::trained_qsa_plan(mixed,0); } catch(const std::invalid_argument&) { bad_heads=true; }
  expect(duplicate && future && missing && bad_heads,"trained plan: duplicate, future, incomplete and invalid head count rejected");

  int32_t pages[34]{}; pages[0]=19; pages[33]=7;
  expect(k::trained_qsa_page_base(pages,0,4,3)==(19*4+3)*k::kQsaPage &&
         k::trained_qsa_page_base(pages,33,4,3)==(7*4+3)*k::kQsaPage,
         "trained plan: separated logical pages use nonidentity slot mapping for every KV head");
}

}  // namespace

// ---- 4-bit KV formats and the fp8 index-key cache (host studies, synthetic data) ----
// Rows like a roped, normed key: N(0, 1) x (1 + w), a few outlier channels (x 6..10, fixed per head) and the 64 roped
// dims at 2x. Relative error ||x - deq|| / ||x|| over many rows for: int8 per row (int8 K), int4 + bf16 scale per 32
// (int8-v4's V), the same rotated per 32-dim block (int8-v4h's V, k4v4's K and V), NVFP4 (e2m1, e4m3 scale per 16; the
// format the checkpoint's KV was trained for) plain and rotated.
void test_kv4_study() {
  std::mt19937 rng(41);
  std::normal_distribution<float> nd(0.f, 1.f);
  constexpr int D = k::kQsaDim, N = 4000;
  std::vector<float> w(D), amp(D, 1.f);
  for (auto &v : w) v = 0.2f * nd(rng);
  for (int i = 0; i < k::kQsaRot; ++i) amp[i] = 2.f;
  for (int c : {5, 77, 140, 201}) amp[c] = 6.f + static_cast<float>(c % 5);
  double e8 = 0, e4 = 0, e4h = 0, ef = 0, efh = 0, nx = 0;
  bool k4_ok = true;
  for (int r = 0; r < N; ++r) {
    std::vector<float> x(D), deq(D), xr(D);
    for (int i = 0; i < D; ++i) x[i] = bfr(nd(rng) * amp[i] * (1.f + w[i]));
    auto err = [&](const std::vector<float> &a) {
      double s = 0;
      for (int i = 0; i < D; ++i) s += (static_cast<double>(a[i]) - x[i]) * (static_cast<double>(a[i]) - x[i]);
      return s;
    };
    for (int i = 0; i < D; ++i) nx += static_cast<double>(x[i]) * x[i];
    std::vector<int8_t> c(D);
    uint16_t sc[k::kQsaV4Scales];
    float s8;
    k::qsa_ref_i8(x.data(), D, c.data(), &s8);
    for (int i = 0; i < D; ++i) deq[i] = c[i] * s8;
    e8 += err(deq);
    k::qsa_ref_v4(x.data(), c.data(), sc);
    for (int i = 0; i < D; ++i) deq[i] = c[i] * k::bf16_value(sc[i / k::kQsaV4Group]);
    e4 += err(deq);
    k::qsa_ref_k4(x.data(), c.data(), sc);  // rotated codes; back to the original basis for the error
    for (int i = 0; i < D; ++i) deq[i] = c[i] * k::bf16_value(sc[i / k::kQsaV4Group]);
    k::qsa_ref_vrot(deq.data(), D);
    e4h += err(deq);
    {  // qsa_ref_k4 == qsa_ref_v4 of qsa_ref_vrot's row
      xr = x;
      k::qsa_ref_vrot(xr.data(), D);
      std::vector<int8_t> c2(D);
      uint16_t s2[k::kQsaV4Scales];
      k::qsa_ref_v4(xr.data(), c2.data(), s2);
      std::vector<int8_t> c3(D);
      uint16_t s3[k::kQsaV4Scales];
      k::qsa_ref_k4(x.data(), c3.data(), s3);
      k4_ok &= c2 == c3 && std::equal(s2, s2 + k::kQsaV4Scales, s3);
    }
    k::qsa_ref_nvfp4(x.data(), D, deq.data());
    ef += err(deq);
    k::qsa_ref_nvfp4(xr.data(), D, deq.data());
    k::qsa_ref_vrot(deq.data(), D);
    efh += err(deq);
  }
  auto rel = [&](double e) { return std::sqrt(e / nx); };
  char b[480];
  std::snprintf(b, sizeof b,
                "4-bit KV study (%d rows of 256, outlier channels): relative error int8/row %.4f, int4/32 %.4f, int4/32 rotated (int8-v4h V, k4v4) %.4f, "
                "NVFP4 %.4f, NVFP4 rotated %.4f; rotated int4 below plain int4 and qsa_ref_k4 == v4 of the rotated row",
                N, rel(e8), rel(e4), rel(e4h), rel(ef), rel(efh));
  expect(k4_ok && e4h < e4 && e8 < e4h, b);
  // e4m3 rounding: exact on the format's values, ties to even, saturation, subnormals
  bool f8 = k::qsa_ref_e4m3(448.f) == 448.f && k::qsa_ref_e4m3(1000.f) == 448.f && k::qsa_ref_e4m3(-1.0625f) == -1.f &&
            k::qsa_ref_e4m3(1.1875f) == 1.25f && k::qsa_ref_e4m3(std::ldexp(1.f, -9)) == std::ldexp(1.f, -9) &&
            k::qsa_ref_e4m3(std::ldexp(3.f, -11)) == std::ldexp(1.f, -9) && k::qsa_ref_e4m3(0.f) == 0.f && k::qsa_ref_e4m3(240.f) == 240.f &&
            k::qsa_ref_e4m3(232.f) == 224.f;
  expect(f8, "e4m3 rounding: 448 kept, 1000 -> 448, 1.0625 -> 1 and 1.1875 -> 1.25 (ties to even), 2^-9 kept, 1.5 x 2^-10 -> 2^-9, 232 -> 224");
}

// The fp8 index-key cache (e4m3 + an fp32 scale per compressed key: 132 B per key instead of 256): top-512 selections
// over keys stored that way against bf16 keys, same queries. Two key sets: independent keys (spread scores) and keys
// around one direction (many near ties). Every block selected by one side and not the other must sit within a small
// relative margin of the bf16 512th score (a near tie), and the overlap is reported.
void test_fp8_index_study() {
  std::mt19937 rng(43);
  std::normal_distribution<float> nd(0.f, 1.f);
  constexpr int Dk = k::kQsaIdxDim, NB = 16384, K = k::kQsaTopBlocks;
  struct Res {
    double overlap = 0, worst_margin = 0, key_err = 0;
  };
  auto run = [&](float spread) {
    std::vector<float> base(Dk);
    for (auto &v : base) v = nd(rng);
    std::vector<float> kc(static_cast<size_t>(NB) * Dk), kq(kc.size());
    double ss = 0, se = 0;
    for (int b = 0; b < NB; ++b) {
      float *x = &kc[static_cast<size_t>(b) * Dk];
      for (int i = 0; i < Dk; ++i) x[i] = bfr(base[i] * (1.f - spread) + nd(rng) * spread * 1.5f);
      k::qsa_ref_fp8_key(x, Dk, &kq[static_cast<size_t>(b) * Dk]);
      for (int i = 0; i < Dk; ++i) ss += static_cast<double>(x[i]) * x[i], se += std::pow(static_cast<double>(x[i]) - kq[static_cast<size_t>(b) * Dk + i], 2);
    }
    Res res;
    res.key_err = std::sqrt(se / ss);
    const int Q = 16;
    double ov = 0;
    for (int qi = 0; qi < Q; ++qi) {
      std::vector<float> iq(4 * Dk);
      for (size_t i = 0; i < iq.size(); ++i) iq[i] = bfr(nd(rng) + 0.5f * base[i % Dk]);
      std::vector<uint32_t> k16(NB), k8(NB);
      std::vector<double> s16(NB);
      for (int b = 0; b < NB; ++b) {
        s16[b] = k::qsa_ref_score(iq.data(), &kc[static_cast<size_t>(b) * Dk]);
        const float f16 = static_cast<float>(s16[b]), f8 = static_cast<float>(k::qsa_ref_score(iq.data(), &kq[static_cast<size_t>(b) * Dk]));
        std::memcpy(&k16[b], &f16, 4);
        std::memcpy(&k8[b], &f8, 4);
      }
      const auto a = k::qsa_ref_select(k16.data(), NB, K), c = k::qsa_ref_select(k8.data(), NB, K);
      std::vector<double> sorted(s16);
      std::nth_element(sorted.begin(), sorted.begin() + (K - 1), sorted.end(), std::greater<double>());
      const double thr = sorted[K - 1];
      std::vector<int> both;
      std::set_intersection(a.begin(), a.end(), c.begin(), c.end(), std::back_inserter(both));
      ov += static_cast<double>(both.size()) / K;
      std::vector<int> diff;
      std::set_symmetric_difference(a.begin(), a.end(), c.begin(), c.end(), std::back_inserter(diff));
      for (int bb : diff) res.worst_margin = std::max(res.worst_margin, std::fabs(s16[bb] - thr) / std::max(std::fabs(thr), 1e-30));
    }
    res.overlap = ov / Q;
    return res;
  };
  const Res r1 = run(1.f), r2 = run(0.15f);
  char b[480];
  std::snprintf(b, sizeof b,
                "fp8 index keys (e4m3 + fp32 scale per key, 132 B vs 256): key error %.4f / %.4f; top-512 of 16,384 blocks vs bf16 keys: overlap %.4f (spread "
                "keys), %.4f (near-tie keys); every differing block within %.4f / %.4f of the 512th score",
                r1.key_err, r2.key_err, r1.overlap, r2.overlap, r1.worst_margin, r2.worst_margin);
  // (a study for the fp8 index cache's decision: the selection moves only at near ties, so the bound is on the margin)
  expect(r1.overlap >= 0.95 && r1.worst_margin <= 0.05 && r2.worst_margin <= 0.05, b);
}

int main() {
  test_host();
  test_trained_pages();
  test_trained_plan_regressions();
  test_kv4_study();
  test_fp8_index_study();
  if (g_failures) {
    std::printf("FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("OK: 0 failure(s)\n");
  return 0;
}
