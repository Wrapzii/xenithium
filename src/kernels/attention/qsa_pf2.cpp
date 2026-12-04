// Xenithium · the QSA prefill attention on integer XMX, second form (qsa_pf.hpp: XEN_QSA_PF_XMX=2), for int8-v4 /
// int8-v4h KV at 8 q heads per kv head (Qwen4 at TP2). The first form (qsa_pf.cpp) gave every one of its four items
// the whole score work of the tile (the same DPAS, K loads and softmax four times over) and ran at 256 GRF (half the
// threads per EU); this one splits that work, keeps q in SLM and compiles at 128 GRF.
//
// A work-group = (row, kv head, 512-token tile group), four items; item i owns dims [64 i, 64 i + 64) of o and heads
// 2 i, 2 i + 1 of the softmax state. The group's tokens go 64 per step, three phases a step:
//  A. scores: item i takes tokens 16 i .. 16 i + 15 of the step for all 8 heads. q (bf16) is a 24-bit code per head,
//     Q = rne(q 65536 / s), s = the smallest power of two >= amax / 127, split Q = hi 2^16 + mid 2^8 + lo (int8 parts,
//     quantised once by the work-group into SLM): hi, mid and lo against the token's int8 K codes on s8 x s8 DPAS,
//     chained over the 8 dim groups in int32 (|hi . k| << 8 + mid . k < 2^31; int8 K has one scale per token), so
//     score = ((hi . k << 8 + mid . k) 256 + lo . k) x the token's K scale x s / 65536 / 16. The code is q within
//     amax 2^-24 (exact for every element >= amax 2^-15): bf16 q's own bits survive even next to a 64x outlier dim,
//     where a 16-bit code did not (tools/xrv/qsa_pf_emu.cpp, "massive"). Scores -> SLM [head][64].
//  B. softmax: item i, heads 2 i and 2 i + 1, over the 64 scores: the running max / sum, P = exp(s - max) -> SLM, the
//     heads' rescale of o -> SLM.
//  C. P V: every item over its 64 dims, 16 tokens at a time: P x the token's V scale of the 32-dim group (fp32) as
//     bf16 hi + lo, V's int4 codes widened exactly to bf16, two bf16 DPAS per 16-dim tile (qsa_pf.cpp's P V).
// The next step's token slots and K scales are found during this step and its K / V rows prefetched to L1.
// Partials as attn<KV, 8, kQsaPfTiles>'s (o unnormalised, max, sum per q head): merge_kv folds them unchanged.
#include "attention/qsa_pf.hpp"

#include <cmath>
#include <functional>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = qsa_bf16;

constexpr int kD = kQsaDim;                          // 256
constexpr int kG = 8;                                // q heads per kv head
constexpr int kGrp = 32;                             // dims per DPAS K step / V scale
constexpr int kNGrp = kD / kGrp;                     // 8
constexpr int kTPW = kQsaPfTiles;                    // tiles per work-group (the prefill's partial per 8 tiles)
constexpr int kTG = (kQsaTiles + kTPW - 1) / kTPW;   // tile groups per (row, kv head)
constexpr int kPartStride = kD + 16;                 // qsa.cpp's: o[256] | max, sum
constexpr int kDQ = 4;                               // items per work-group
constexpr int kDims = kD / kDQ;                      // 64 dims of o per item
constexpr int kNT = kDims / 16;                      // 16-dim P V tiles per item
constexpr int kStep = 16 * kDQ;                      // tokens per step
constexpr int kKDw = kD / 4;                         // 64 dwords of a token's K
constexpr int kHalfDw = kKDw / 2;                    // K loaded in halves (dim groups 0-3, 4-7): 32 GRF, not 64
constexpr int kVRow = kD / 2;                        // V code bytes per token
constexpr int kVDw = kDims / 8;                      // 8 dwords of an item's V quarter
constexpr int kScDw = kQsaV4Scales / 2;              // 4 dwords of bf16 V scale pairs per token
static_assert(kNGrp == kQsaV4Scales && kGrp == kQsaV4Group, "a bf16 V scale per 32 dims");
static_assert(kStep * kTPW * kQsaTile / kStep == kTPW * kQsaTile && (kTPW * kQsaTile) % kStep == 0, "whole steps per tile group");

// SLM, bytes
constexpr int kQcOff = 0;                                   // q codes [part 3][dim group 8][head 8][32] int8
constexpr int kQcPart = kNGrp * kG * kGrp;                  // 2,048
constexpr int kQsOff = kQcOff + 3 * kQcPart;                // q scales [8] (s / 65536 / 16)
constexpr int kTsOff = kQsOff + 16 * 4;                     // token slots [2 parities][64]
constexpr int kScOff = kTsOff + 2 * kStep * 4;              // scores [8][64]
constexpr int kPOff = kScOff + kG * kStep * 4;              // P [8][64]
constexpr int kAlOff = kPOff + kG * kStep * 4;              // o's rescale [8]
constexpr int kSlm = kAlOff + 16 * 4;                       // 10,880

class QsaAttnPf2K;

// the bf16 scale of group g (two per dword: the even group in the low half) of each lane's dword, as fp32
inline esimd::simd<float, 16> scale_of(esimd::simd<uint32_t, 16> dw, int g) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 16> b = (g & 1) ? (dw & 0xFFFF0000u) : (dw << 16);
  return b.template bit_cast_view<float>();
}

}  // namespace

sycl::event qsa_attn_pf2(sycl::queue &q, int rows, int hkv, int aq, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                         const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, float *part) {
  if (rows < 1 || hkv < 1 || aq != hkv * kG || !c.k || !c.v || !c.ks || !c.vs || !c.pages || !qrows || !part)
    throw std::invalid_argument("qsa_attn_pf2: rows, 8 q heads per kv head, the cache with its scales and the scratch");
  const uint32_t *kp = reinterpret_cast<const uint32_t *>(c.k);
  const uint8_t *vp = c.v;
  const float *ksp = c.ks;
  const uint32_t *vsp = reinterpret_cast<const uint32_t *>(c.vs);
  const int32_t *pages0 = c.pages;
  const int slot_pages = c.slot_pages;
  return q.parallel_for<QsaAttnPf2K>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(kTG) * kDQ}, {1, 1, kDQ}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm>();
        const int r = static_cast<int>(it.get_group(0)), kvh = static_cast<int>(it.get_group(1)), tg = static_cast<int>(it.get_group(2));
        const int dq = static_cast<int>(it.get_local_id(2)), d0 = dq * kDims;
        const SegRow srw = seg_row(rec, rstride, seg_rows, r);
        const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
        const int p = srw.pos, nblk = (p + 1) / kQsaCompress;
        const bool every = nblk <= kQsaTopBlocks;
        const int nsel = every ? nblk : sel_n[r];
        const int tail = p + 1 - nblk * kQsaCompress;
        const int ntok = nsel * kQsaCompress + tail;
        const int t_lo = tg * kTPW * kQsaTile;
        if (t_lo >= ntok) return;  // (every item alike: merge_kv reads the partials of the row's tiles only)
        const int t_hi = ntok < t_lo + kTPW * kQsaTile ? ntok : t_lo + kTPW * kQsaTile;
        const esimd::simd<int32_t, 16> lane(0, 1);

        // this item's 16 tokens of the step at t0: slots (tokens past t_hi repeat the last token)
        auto slots_at = [&](int t0) SYCL_ESIMD_FUNCTION {
          esimd::simd<int32_t, 16> lt = lane + (t0 + 16 * dq);
          lt.merge(esimd::simd<int32_t, 16>(t_hi - 1), lt >= t_hi);
          esimd::simd<int32_t, 16> tok;
          if (every) {
            tok = lt;
          } else {
            const esimd::simd<int32_t, 16> bi = lt / kQsaCompress;
            esimd::simd<int32_t, 16> bc = bi;
            bc.merge(esimd::simd<int32_t, 16>(nsel - 1 > 0 ? nsel - 1 : 0), bi >= nsel);
            const esimd::simd<uint32_t, 16> so = esimd::simd<uint32_t, 16>(bc) * 4u;
            const esimd::simd<int32_t, 16> sb = esimd::gather<int32_t, 16>(sel + static_cast<size_t>(r) * kQsaTopBlocks, so);
            tok = sb * kQsaCompress + (lt % kQsaCompress);
            tok.merge(nblk * kQsaCompress + (lt - nsel * kQsaCompress), bi >= nsel);
          }
          const esimd::simd<uint32_t, 16> po = esimd::simd<uint32_t, 16>(tok / kQsaPage) * 4u;
          const esimd::simd<int32_t, 16> pg = esimd::gather<int32_t, 16>(pages, po);
          return esimd::simd<int32_t, 16>((pg * hkv + kvh) * kQsaPage + (tok % kQsaPage));
        };
        constexpr auto pfp = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<16>};
        auto prefetch_rows = [&](esimd::simd<int32_t, 16> sl) SYCL_ESIMD_FUNCTION {
#pragma unroll
          for (int t = 0; t < 16; ++t) {
            esimd::prefetch<uint32_t, kKDw>(kp + static_cast<size_t>(sl[t]) * kKDw, pfp);
            esimd::prefetch<uint32_t, kVRow / 4>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(sl[t]) * kVRow), pfp);
          }
        };

        // ---- prologue: q codes of heads 2 dq, 2 dq + 1 into SLM; the first step's slots ----
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int h = 2 * dq + hh;
          const esimd::simd<float, kD> qf = esimd::block_load<bf16, kD>(qrows + (static_cast<size_t>(r) * aq + kvh * kG + h) * kD);
          const float am = esimd::hmax<float>(esimd::abs<float>(qf));
          const float s0 = am > 1e-30f ? am / 127.f : 1.f;  // (tinier heads: every code 0)
          const float s = sycl::bit_cast<float>((sycl::bit_cast<uint32_t>(s0) + 0x007FFFFFu) & 0x7F800000u);
          const esimd::simd<int32_t, kD> Q = esimd::rnde<float>(qf * (65536.f / s));
          // balanced base-256 digits, each in [-128, 127] (|Q| <= 127 2^16: hi in [-127, 127])
          const esimd::simd<int32_t, kD> lo = ((Q + 128) & 255) - 128;
          const esimd::simd<int32_t, kD> q1 = (Q - lo) >> 8;
          const esimd::simd<int32_t, kD> mid = ((q1 + 128) & 255) - 128;
          const esimd::simd<int32_t, kD> hi = (q1 - mid) >> 8;
          esimd::simd<int8_t, kD> part8[3];
          part8[0] = hi;
          part8[1] = mid;
          part8[2] = lo;
#pragma unroll
          for (int pt = 0; pt < 3; ++pt)
#pragma unroll
            for (int g = 0; g < kNGrp; ++g) {
              esimd::simd<int8_t, kGrp> cg = part8[pt].template select<kGrp, 1>(g * kGrp);
              esimd::slm_block_store<uint32_t, kGrp / 4>(kQcOff + pt * kQcPart + (g * kG + h) * kGrp, cg.template bit_cast_view<uint32_t>().read());
            }
          esimd::slm_scalar_store<float>(kQsOff + h * 4, s * (1.f / 1048576.f));  // s / 65536 / 16
        }
        esimd::simd<int32_t, 16> slot = slots_at(t_lo);
        esimd::simd<float, 16> kst = esimd::gather<float, 16>(ksp, esimd::simd<uint32_t, 16>(slot) * 4u);
        esimd::slm_block_store<int32_t, 16>(kTsOff + (16 * dq) * 4, slot);
        esimd::barrier();
        const esimd::simd<float, kG> qsc = esimd::slm_block_load<float, kG>(kQsOff);

        esimd::simd<float, kNT * kG * 16> o(0.f);  // [dim tile][head][16 dims]
        float mrun[2] = {-INFINITY, -INFINITY}, lrun[2] = {0.f, 0.f};  // heads 2 dq, 2 dq + 1

#pragma unroll 1
        for (int t0 = t_lo, st = 0; t0 < t_hi; t0 += kStep, ++st) {
          const int b = st & 1;
          // the next step's slots and K scales now, its rows to L1
          esimd::simd<int32_t, 16> nslot;
          esimd::simd<float, 16> nkst;
          const bool more = t0 + kStep < t_hi;
          if (more) {
            nslot = slots_at(t0 + kStep);
            nkst = esimd::gather<float, 16>(ksp, esimd::simd<uint32_t, 16>(nslot) * 4u);
            esimd::slm_block_store<int32_t, 16>(kTsOff + ((b ^ 1) * kStep + 16 * dq) * 4, nslot);
            prefetch_rows(nslot);
          }

          // ---- A: scores of this item's 16 tokens, every head ----
          const int my0 = t0 + 16 * dq;
          esimd::simd<float, kG * 16> sc(-INFINITY);  // [head][token]
          if (my0 < t_hi) {
            esimd::simd<int32_t, 128> ah(0), amd(0), alo(0);
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              esimd::simd<uint32_t, 16 * kHalfDw> kt;  // [token][32 dwords]
#pragma unroll
              for (int t = 0; t < 16; ++t)
                kt.template select<kHalfDw, 1>(t * kHalfDw) = esimd::block_load<uint32_t, kHalfDw>(kp + static_cast<size_t>(slot[t]) * kKDw + hf * kHalfDw);
#pragma unroll
              for (int g4 = 0; g4 < kNGrp / 2; ++g4) {
                const int g = hf * (kNGrp / 2) + g4;
                // B dword (row q4, token) = the token's dword of dims g 32 + 4 q4 .. + 3
                esimd::simd<uint32_t, 128> bd;
#pragma unroll
                for (int q4 = 0; q4 < 8; ++q4) bd.template select<16, 1>(q4 * 16) = kt.template select<16, kHalfDw>(g4 * 8 + q4);
                const esimd::simd<int8_t, 512> bb = bd.template bit_cast_view<int8_t>();
                const esimd::simd<uint32_t, 64> a0 = esimd::slm_block_load<uint32_t, 64>(kQcOff + 0 * kQcPart + g * kG * kGrp);
                const esimd::simd<uint32_t, 64> a1 = esimd::slm_block_load<uint32_t, 64>(kQcOff + 1 * kQcPart + g * kG * kGrp);
                const esimd::simd<uint32_t, 64> a2 = esimd::slm_block_load<uint32_t, 64>(kQcOff + 2 * kQcPart + g * kG * kGrp);
                ah = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                    ah, bb, esimd::simd<int8_t, 256>(a0.template bit_cast_view<int8_t>()));
                amd = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                    amd, bb, esimd::simd<int8_t, 256>(a1.template bit_cast_view<int8_t>()));
                alo = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                    alo, bb, esimd::simd<int8_t, 256>(a2.template bit_cast_view<int8_t>()));
              }
            }
            const esimd::simd<int32_t, 128> hm = (ah << 8) + amd;
            const esimd::simd<float, 128> f = esimd::simd<float, 128>(hm) * 256.f + esimd::simd<float, 128>(alo);
            const esimd::simd_mask<16> dead = (lane + my0) >= t_hi;
#pragma unroll
            for (int h = 0; h < kG; ++h) {
              esimd::simd<float, 16> v = f.template select<16, 1>(h * 16) * (kst * static_cast<float>(qsc[h]));
              v.merge(esimd::simd<float, 16>(-INFINITY), dead);
              sc.template select<16, 1>(h * 16) = v;
            }
          }
#pragma unroll
          for (int h = 0; h < kG; ++h) esimd::slm_block_store<float, 16>(kScOff + (h * kStep + 16 * dq) * 4, sc.template select<16, 1>(h * 16).read());
          esimd::barrier();

          // ---- B: the softmax of heads 2 dq, 2 dq + 1 over the step's 64 scores ----
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int h = 2 * dq + hh;
            const esimd::simd<float, kStep> sv = esimd::slm_block_load<float, kStep>(kScOff + h * kStep * 4);
            const float mx = esimd::hmax<float>(sv), mo = mrun[hh];
            const float mn = mo > mx ? mo : mx;
            esimd::simd<float, 2> d2;
            d2[0] = mo - mn;
            d2[1] = 0.f;
            const esimd::simd<float, 2> e2 = esimd::exp(d2);
            const esimd::simd<float, kStep> pv = esimd::exp(sv - mn);  // (dead tokens: exp(-inf) = 0)
            lrun[hh] = lrun[hh] * e2[0] + esimd::reduce<float>(pv, std::plus<>());
            mrun[hh] = mn;
            esimd::slm_block_store<float, kStep>(kPOff + h * kStep * 4, pv);
            esimd::slm_scalar_store<float>(kAlOff + h * 4, e2[0]);
          }
          esimd::barrier();

          // ---- C: P V over this item's 64 dims ----
          const esimd::simd<float, kG> al = esimd::slm_block_load<float, kG>(kAlOff);
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
            for (int h = 0; h < kG; ++h) o.template select<16, 1>((nt * kG + h) * 16) *= static_cast<float>(al[h]);
#pragma unroll 1
          for (int u = 0; u < kDQ; ++u) {
            if (t0 + 16 * u >= t_hi) break;
            const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(kTsOff + (b * kStep + 16 * u) * 4);
            const esimd::simd<uint32_t, 16> vsd = esimd::gather<uint32_t, 16>(vsp, (esimd::simd<uint32_t, 16>(sl) * static_cast<uint32_t>(kScDw) + static_cast<uint32_t>(dq)) * 4u);
            esimd::simd<uint32_t, 16 * kVDw> vt;  // [token][8 dwords]
#pragma unroll
            for (int t = 0; t < 16; ++t)
              vt.template select<kVDw, 1>(t * kVDw) = esimd::block_load<uint32_t, kVDw>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(sl[t]) * kVRow + d0 / 2));
            esimd::simd<float, kG * 16> pe;
#pragma unroll
            for (int h = 0; h < kG; ++h) pe.template select<16, 1>(h * 16) = esimd::slm_block_load<float, 16>(kPOff + (h * kStep + 16 * u) * 4);
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
              const int g = (d0 + nt * 16) / kGrp;  // the tile's V scale group (dword dq: groups 2 dq, 2 dq + 1)
              const esimd::simd<float, 16> vsg = scale_of(vsd, g);
              esimd::simd<float, kG * 16> pw;
#pragma unroll
              for (int h = 0; h < kG; ++h) pw.template select<16, 1>(h * 16) = pe.template select<16, 1>(h * 16) * vsg;
              const esimd::simd<bf16, kG * 16> ph = pw;
              const esimd::simd<bf16, kG * 16> pl = pw - esimd::simd<float, kG * 16>(ph);
              // V's 16 tokens x 16 dims as B in token-pair VNNI order: (t / 2) * 32 + n * 2 + t % 2
              esimd::simd<bf16, 256> bv;
#pragma unroll
              for (int w = 0; w < 2; ++w) {
                const esimd::simd<uint32_t, 16> dw = vt.template select<16, kVDw>(nt * 2 + w);  // the 16 tokens' dword
                const esimd::simd<int32_t, 16> di = dw.template bit_cast_view<int32_t>().read();
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                  const int n = w * 8 + j;
                  const esimd::simd<int32_t, 16> nib = (di << (28 - 4 * j)) >> 28;  // sign-extended nibble (exact)
                  const esimd::simd<bf16, 16> vb = esimd::simd<float, 16>(nib);
                  bv.template select<8, 32>(2 * n) = vb.template select<8, 2>(0);
                  bv.template select<8, 32>(2 * n + 1) = vb.template select<8, 2>(1);
                }
              }
              esimd::simd<float, 128> ot = o.template select<128, 1>(nt * 128);
              ot = xmx::dpas<8, 8, float, float, bf16, bf16>(ot, bv, ph);
              ot = xmx::dpas<8, 8, float, float, bf16, bf16>(ot, bv, pl);
              o.template select<128, 1>(nt * 128) = ot;
            }
          }
          if (more) {
            slot = nslot;
            kst = nkst;
          }
        }

        // ---- the partials: this item's dims of every head's o; heads 2 dq, 2 dq + 1's max and sum ----
#pragma unroll
        for (int h = 0; h < kG; ++h) {
          float *ph = part + ((static_cast<size_t>(r * hkv + kvh) * kQsaTiles + tg) * kG + h) * kPartStride;
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt) esimd::block_store<float, 16>(ph + d0 + nt * 16, o.template select<16, 1>((nt * kG + h) * 16).read());
          if (h / 2 == dq) {
            esimd::simd<float, 2> ml;
            ml[0] = mrun[h % 2];
            ml[1] = lrun[h % 2];
            esimd::block_store<float, 2>(ph + kD, ml);
          }
        }
      });
}

}  // namespace xenithium::kernels
