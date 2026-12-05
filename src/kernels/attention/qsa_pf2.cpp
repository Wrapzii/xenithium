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
//     IPV (XEN_QSA_PF_XMX=3), 32 tokens at a time with no widening: P' = P x the V scale as a 24-bit unsigned code per
//     (head, 32-dim group) against S = a power of two >= the 32 tokens' largest P' (bytes hi | mid | lo), V's int4
//     codes as stored, 8 tokens' nibbles of a dim per dword (an 8 x 8 nibble transpose by three delta swaps), as the
//     s4 operand of u8 x s4 DPAS: (hi . v << 8) + mid . v exact in int32 (< 2^25), lo . v apart, o += (hm 256 + lo) x
//     S / 2^24. A 16-bit code put 1.2-3.8 % of the outputs off the decode path's bf16; 24 bits, 0.06-0.19 % (the
//     SIMD 8-tile path's level; tools/xrv/qsa_pf_emu.cpp "pf3").
// The next step's token slots and K scales are found during this step; XEN_QSA_PF_PREF=1 prefetches its K / V rows to
// L1, =2 K to L1 and V to L2 only, 0 (the default) none: on the B60 the prefetch cost more than it saved (pf2048
// replays, form 3 with the gather: 4.21 ms at 0, 4.59 at 1).
// XEN_QSA_PF_KG (on by default; =0 off): A's K operand by one LSC gather per dim group (16 lanes = the item's tokens, 8
// dwords each: the load's element-major order is the B operand's [dword row][token]) instead of the tokens' half rows
// in registers and a strided copy per dword row (~1,000 movs per step and 160 scratch fills: the half rows' 32 GRF
// spill at 128 GRF). The same bits; form 3's pf2048x12288 replay 5.49 -> 4.59 ms, kl.tok's 4096-row chunk 625 -> 607 ms.
// XEN_QSA_PF_QPRE (on by default; =0 off): q's codes and scales are made once per (row, kv head) by a small kernel
// (QsaPf2QPreK, the prologue's arithmetic unchanged) into a per-device buffer, and each work-group copies that image
// into SLM instead of quantising its row's 8 heads again: a row's ~5 tile groups (work-groups) did it ~5 times. The same
// bits (the replays ~1.5 % faster).
// XEN_QSA_PF_QG=1 (implies QPRE): phase A reads q's codes from that image in global memory (L1-resident: 6 KB a row
// and kv head) instead of an SLM copy: the work-group's SLM drops from 10,880 to 4,672 bytes (16 work-groups an
// Xe-core by SLM instead of ~11). The same bits.
// XEN_QSA_PF_GRF=256: the same kernels from a copy of this file in the 256-GRF device library (qsa_pf2_xl.cpp,
// XEN_QSA_PF2_XL): no scratch, half the threads per EU. The same bits.
// Partials as attn<KV, 8, kQsaPfTiles>'s (o unnormalised, max, sum per q head): merge_kv folds them unchanged.
#include "attention/qsa_pf.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/rows.hpp"

#ifndef XEN_QSA_PF2_XL
#define XEN_QSA_PF2_XL 0  // 1: the 256-GRF library's copy (qsa_pf2_xl.cpp): its own kernel names and entry point
#endif
#if XEN_QSA_PF2_XL
#define XEN_PF2_NS pf2_xl
#define XEN_PF2_ENTRY qsa_attn_pf2_xl
#else
#define XEN_PF2_NS pf2
#define XEN_PF2_ENTRY qsa_attn_pf2
#endif

namespace xenithium::kernels {
namespace XEN_PF2_NS {  // (named: the two libraries' kernels must not share names)

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = qsa_bf16;

constexpr int kD = kQsaDim;                          // 256
constexpr int kG = 8;                                // q heads per kv head
constexpr int kGrp = 32;                             // dims per DPAS K step / V scale
constexpr int kNGrp = kD / kGrp;                     // 8
constexpr int kTPW = kQsaPfTiles;                    // tiles per work-group (the prefill's partial per 8 tiles)
constexpr int kTG = (kQsaTiles + kTPW - 1) / kTPW;   // tile groups per (row, kv head)
static_assert(kTG == qsa_part_slots(kTPW), "the partials' slots: one per tile group");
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
constexpr int kQImg = kTsOff;                               // q's image (XEN_QSA_PF_QPRE): SLM [0, kTsOff) per (row, kv head)
constexpr int kQImgPart = 3 * kQcPart / kDQ;                // 1,536 code bytes an item copies
static_assert(kQcOff == 0 && kQImg % 16 == 0 && kQImgPart % 512 == 0, "the image in 512-byte blocks, 16-byte aligned rows");

template <bool IPV, bool KG, bool QG>
class QsaAttnPf2K;
class QsaPf2QPreK;

// q of head h of (row r, kv head kvh) as the 24-bit code's three int8 parts into SLM-image order (codes [part][dim group]
// [head][32], scale s / 65536 / 16 at kQsOff + 4 h), at `put` (the work-group's SLM, or a row's image in global memory)
template <class Put, class PutScale>
inline void q_code_head(const qsa_bf16 *qrows, int aq, int r, int kvh, int h, Put put, PutScale put_scale) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, kD> qf = esimd::block_load<qsa_bf16, kD>(qrows + (static_cast<size_t>(r) * aq + kvh * kG + h) * kD);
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
      put(kQcOff + pt * kQcPart + (g * kG + h) * kGrp, cg.template bit_cast_view<uint32_t>().read());
    }
  put_scale(kQsOff + h * 4, s * (1.f / 1048576.f));  // s / 65536 / 16
}

// XEN_QSA_PF_QPRE's image buffer, per (context, device), grown on demand; `last` = the last attention that read it
struct QImgBuf {
  sycl::context ctx;
  sycl::device dev;
  uint8_t *p = nullptr;
  size_t n = 0;
  sycl::event last;
};
// (never destroyed: at exit the SYCL runtime may already be gone, and destroying a context or event then crashed:
// test-qsa at QPRE=1 passed every case, then segfaulted in the static destructors)
std::mutex g_qimg_mu;
std::vector<QImgBuf> &g_qimg = *new std::vector<QImgBuf>;

// the bf16 scale of group g (two per dword: the even group in the low half) of each lane's dword, as fp32
inline esimd::simd<float, 16> scale_of(esimd::simd<uint32_t, 16> dw, int g) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 16> b = (g & 1) ? (dw & 0xFFFF0000u) : (dw << 16);
  return b.template bit_cast_view<float>();
}
template <int N>
inline esimd::simd<float, N> scale_of_n(esimd::simd<uint32_t, N> dw, int g) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> b = (g & 1) ? (dw & 0xFFFF0000u) : (dw << 16);
  return b.template bit_cast_view<float>();
}

// the 8 x 8 nibble transpose, lane-wise over 32 lanes: r(i) = t[32 i, 32 i + 32); r(i) nibble j -> r(j) nibble i
inline void nib_transpose8(esimd::simd<uint32_t, 256> &t) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const esimd::simd<uint32_t, 32> a = t.template select<32, 1>(32 * i), b = t.template select<32, 1>(32 * (i + 4));
    const esimd::simd<uint32_t, 32> x = ((a >> 16) ^ b) & 0x0000FFFFu;
    t.template select<32, 1>(32 * (i + 4)) = b ^ x;
    t.template select<32, 1>(32 * i) = a ^ (x << 16);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = (k & 1) + (k & 2) * 2;  // 0, 1, 4, 5
    const esimd::simd<uint32_t, 32> a = t.template select<32, 1>(32 * i), b = t.template select<32, 1>(32 * (i + 2));
    const esimd::simd<uint32_t, 32> x = ((a >> 8) ^ b) & 0x00FF00FFu;
    t.template select<32, 1>(32 * (i + 2)) = b ^ x;
    t.template select<32, 1>(32 * i) = a ^ (x << 8);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = 2 * k;  // 0, 2, 4, 6
    const esimd::simd<uint32_t, 32> a = t.template select<32, 1>(32 * i), b = t.template select<32, 1>(32 * (i + 1));
    const esimd::simd<uint32_t, 32> x = ((a >> 4) ^ b) & 0x0F0F0F0Fu;
    t.template select<32, 1>(32 * (i + 1)) = b ^ x;
    t.template select<32, 1>(32 * i) = a ^ (x << 4);
  }
}

template <bool IPV, bool KG, bool QG>
sycl::event attn_pf2(sycl::queue &q, int rows, int hkv, int aq, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                     const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, float *part, int pref, const uint8_t *qimg,
                     const std::vector<sycl::event> &deps) {
  if (rows < 1 || hkv < 1 || aq != hkv * kG || !c.k || !c.v || !c.ks || !c.vs || !c.pages || !qrows || !part)
    throw std::invalid_argument("qsa_attn_pf2: rows, 8 q heads per kv head, the cache with its scales and the scratch");
  const uint32_t *kp = reinterpret_cast<const uint32_t *>(c.k);
  const uint8_t *vp = c.v;
  const float *ksp = c.ks;
  const uint32_t *vsp = reinterpret_cast<const uint32_t *>(c.vs);
  const int32_t *pages0 = c.pages;
  const int slot_pages = c.slot_pages;
  if (QG && !qimg) throw std::invalid_argument("qsa_attn_pf2: XEN_QSA_PF_QG reads q's image (QPRE)");
  constexpr int kSh = QG ? kTsOff : 0;  // QG: no q in SLM, the token slots at 0
  return q.parallel_for<QsaAttnPf2K<IPV, KG, QG>>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(kTG) * kDQ}, {1, 1, kDQ}), deps,
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm - kSh>();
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
        // QG: q's image of (r, kvh) in global memory; phase A's operand rows (part pt, dim group g) from there or SLM
        [[maybe_unused]] const uint32_t *qsrc = QG ? reinterpret_cast<const uint32_t *>(qimg + (static_cast<size_t>(r) * hkv + kvh) * kQImg) : nullptr;
        auto qcode = [&](int pt, int g) SYCL_ESIMD_FUNCTION {
          if constexpr (QG) return esimd::block_load<uint32_t, 64>(qsrc + (kQcOff + pt * kQcPart + g * kG * kGrp) / 4);
          else return esimd::slm_block_load<uint32_t, 64>(kQcOff + pt * kQcPart + g * kG * kGrp);
        };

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
        constexpr auto pf2p = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<16>};
        auto prefetch_rows = [&](esimd::simd<int32_t, 16> sl) SYCL_ESIMD_FUNCTION {  // (pref: uniform over the work-group)
          if (pref == 0) return;
#pragma unroll
          for (int t = 0; t < 16; ++t) {
            esimd::prefetch<uint32_t, kKDw>(kp + static_cast<size_t>(sl[t]) * kKDw, pfp);
            if (pref == 1) esimd::prefetch<uint32_t, kVRow / 4>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(sl[t]) * kVRow), pfp);
            else esimd::prefetch<uint32_t, kVRow / 4>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(sl[t]) * kVRow), pf2p);
          }
        };

        // ---- prologue: q codes of heads 2 dq, 2 dq + 1 into SLM (or this item's quarter of the row's image); the first
        // step's slots ----
        if constexpr (QG) {
          // q stays in the image (global memory): nothing to copy
        } else if (qimg) {  // (uniform over the launch)
          const uint32_t *src = reinterpret_cast<const uint32_t *>(qimg + (static_cast<size_t>(r) * hkv + kvh) * kQImg);
#pragma unroll
          for (int k = 0; k < kQImgPart / 512; ++k)
            esimd::slm_block_store<uint32_t, 128>(dq * kQImgPart + k * 512, esimd::block_load<uint32_t, 128>(src + (dq * kQImgPart + k * 512) / 4));
          if (dq == 0) esimd::slm_block_store<uint32_t, 16>(kQsOff, esimd::block_load<uint32_t, 16>(src + kQsOff / 4));
        } else {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh)
            q_code_head(
                qrows, aq, r, kvh, 2 * dq + hh,
                [&](int off, esimd::simd<uint32_t, kGrp / 4> v) SYCL_ESIMD_FUNCTION { esimd::slm_block_store<uint32_t, kGrp / 4>(off, v); },
                [&](int off, float v) SYCL_ESIMD_FUNCTION { esimd::slm_scalar_store<float>(off, v); });
        }
        esimd::simd<int32_t, 16> slot = slots_at(t_lo);
        esimd::simd<float, 16> kst = esimd::gather<float, 16>(ksp, esimd::simd<uint32_t, 16>(slot) * 4u);
        esimd::slm_block_store<int32_t, 16>((kTsOff - kSh) + (16 * dq) * 4, slot);
        esimd::barrier();
        esimd::simd<float, kG> qsc;
        if constexpr (QG) qsc = esimd::block_load<float, kG>(reinterpret_cast<const float *>(qsrc) + kQsOff / 4);
        else qsc = esimd::slm_block_load<float, kG>(kQsOff);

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
            prefetch_rows(nslot);  // (the slots go to SLM after A's barrier: see there)
          }

          // ---- A: scores of this item's 16 tokens, every head ----
          const int my0 = t0 + 16 * dq;
          esimd::simd<float, kG * 16> sc(-INFINITY);  // [head][token]
          if (my0 < t_hi) {
            esimd::simd<int32_t, 128> ah(0), amd(0), alo(0);
            if constexpr (KG) {
              // per dim group g one gather: lane t = token t's 8 dwords of dims 32 g ..; element-major = [dword row][token]
              const esimd::simd<uint32_t, 16> kofs = esimd::simd<uint32_t, 16>(slot) * static_cast<uint32_t>(kKDw * 4);
#pragma unroll
              for (int g = 0; g < kNGrp; ++g) {
                esimd::simd<uint32_t, 128> bd = esimd::gather<uint32_t, 128, 8>(kp + g * (kGrp / 4), kofs);
                const esimd::simd<int8_t, 512> bb = bd.template bit_cast_view<int8_t>();
                esimd::simd<uint32_t, 64> a0 = qcode(0, g);
                esimd::simd<uint32_t, 64> a1 = qcode(1, g);
                esimd::simd<uint32_t, 64> a2 = qcode(2, g);
                ah = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                    ah, bb, esimd::simd<int8_t, 256>(a0.template bit_cast_view<int8_t>()));
                amd = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                    amd, bb, esimd::simd<int8_t, 256>(a1.template bit_cast_view<int8_t>()));
                alo = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                    alo, bb, esimd::simd<int8_t, 256>(a2.template bit_cast_view<int8_t>()));
              }
            } else {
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
                esimd::simd<uint32_t, 64> a0 = qcode(0, g);
                esimd::simd<uint32_t, 64> a1 = qcode(1, g);
                esimd::simd<uint32_t, 64> a2 = qcode(2, g);
                ah = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                    ah, bb, esimd::simd<int8_t, 256>(a0.template bit_cast_view<int8_t>()));
                amd = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                    amd, bb, esimd::simd<int8_t, 256>(a1.template bit_cast_view<int8_t>()));
                alo = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                    alo, bb, esimd::simd<int8_t, 256>(a2.template bit_cast_view<int8_t>()));
              }
            }
            }
            const esimd::simd<int32_t, 128> hm = (ah << 8) + amd;
            esimd::simd<float, 128> f = esimd::simd<float, 128>(hm) * 256.f + esimd::simd<float, 128>(alo);
            const esimd::simd_mask<16> dead = (lane + my0) >= t_hi;
#pragma unroll
            for (int h = 0; h < kG; ++h) {
              esimd::simd<float, 16> v = f.template select<16, 1>(h * 16) * (kst * static_cast<float>(qsc[h]));
              v.merge(esimd::simd<float, 16>(-INFINITY), dead);
              sc.template select<16, 1>(h * 16) = v;
            }
          }
#pragma unroll
          for (int h = 0; h < kG; ++h) esimd::slm_block_store<float, 16>((kScOff - kSh) + (h * kStep + 16 * dq) * 4, sc.template select<16, 1>(h * 16).read());
          esimd::barrier();
          // The next step's slots into parity b ^ 1 only now: until this barrier another item may still be in the previous
          // step's C, which reads all four items' slots of that parity (a store before it raced those reads: wrong V rows)
          if (more) esimd::slm_block_store<int32_t, 16>((kTsOff - kSh) + ((b ^ 1) * kStep + 16 * dq) * 4, nslot);

          // ---- B: the softmax of heads 2 dq, 2 dq + 1 over the step's 64 scores ----
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int h = 2 * dq + hh;
            const esimd::simd<float, kStep> sv = esimd::slm_block_load<float, kStep>((kScOff - kSh) + h * kStep * 4);
            const float mx = esimd::hmax<float>(sv), mo = mrun[hh];
            const float mn = mo > mx ? mo : mx;
            esimd::simd<float, 2> d2;
            d2[0] = mo - mn;
            d2[1] = 0.f;
            const esimd::simd<float, 2> e2 = esimd::exp(d2);
            const esimd::simd<float, kStep> pv = esimd::exp(sv - mn);  // (dead tokens: exp(-inf) = 0)
            lrun[hh] = lrun[hh] * e2[0] + esimd::reduce<float>(pv, std::plus<>());
            mrun[hh] = mn;
            esimd::slm_block_store<float, kStep>((kPOff - kSh) + h * kStep * 4, pv);
            esimd::slm_scalar_store<float>((kAlOff - kSh) + h * 4, e2[0]);
          }
          esimd::barrier();

          // ---- C: P V over this item's 64 dims ----
          const esimd::simd<float, kG> al = esimd::slm_block_load<float, kG>((kAlOff - kSh));
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
            for (int h = 0; h < kG; ++h) o.template select<16, 1>((nt * kG + h) * 16) *= static_cast<float>(al[h]);
          if constexpr (IPV) {
#pragma unroll 1
            for (int c2 = 0; c2 < 2; ++c2) {
              if (t0 + 32 * c2 >= t_hi) break;
              const esimd::simd<int32_t, 32> sl = esimd::slm_block_load<int32_t, 32>((kTsOff - kSh) + (b * kStep + 32 * c2) * 4);
              const esimd::simd<uint32_t, 32> vsd = esimd::gather<uint32_t, 32>(vsp, (esimd::simd<uint32_t, 32>(sl) * static_cast<uint32_t>(kScDw) + static_cast<uint32_t>(dq)) * 4u);
              // V: r(i) lane tq 8 + w = token 8 tq + i's dword w of this item's dims; transposed, r(j) lane tq 8 + w = tokens
              // 8 tq .. 8 tq + 7's nibbles (token i at nibble i) of dim d0 + 8 w + j
              esimd::simd<uint32_t, 256> tv;
#pragma unroll
              for (int t = 0; t < 32; ++t)
                tv.template select<kVDw, 1>(32 * (t % 8) + 8 * (t / 8)) = esimd::block_load<uint32_t, kVDw>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(sl[t]) * kVRow + d0 / 2));
              nib_transpose8(tv);
#pragma unroll
              for (int gg = 0; gg < 2; ++gg) {
                const int g = 2 * dq + gg;
                const esimd::simd<float, 32> vsg = scale_of_n<32>(vsd, g);
                esimd::simd<float, kG * 32> pw;  // [head][token]
#pragma unroll
                for (int h = 0; h < kG; ++h) pw.template select<32, 1>(h * 32) = esimd::slm_block_load<float, 32>((kPOff - kSh) + (h * kStep + 32 * c2) * 4) * vsg;
                // per head: S = max(the power of two >= max P', 2^-100); 2^24 / S and S / 2^24 from S's exponent (exact)
                esimd::simd<float, kG> mx;
#pragma unroll
                for (int h = 0; h < kG; ++h) mx[h] = esimd::hmax<float>(pw.template select<32, 1>(h * 32).read());
                esimd::simd<uint32_t, kG> se = (mx.template bit_cast_view<uint32_t>() + 0x007FFFFFu) & 0x7F800000u;
                se.merge(esimd::simd<uint32_t, kG>(27u << 23), se < (27u << 23));
                esimd::simd<uint32_t, kG> ie = (esimd::simd<uint32_t, kG>(278u << 23) - se);  // 2^24 / S
                esimd::simd<uint32_t, kG> oe = se - (24u << 23);                                // S / 2^24
                const esimd::simd<float, kG> inv = ie.template bit_cast_view<float>(), sh = oe.template bit_cast_view<float>();
                esimd::simd<int32_t, kG * 32> Q;
#pragma unroll
                for (int h = 0; h < kG; ++h) {
                  const esimd::simd<float, 32> qf = esimd::rnde<float>(pw.template select<32, 1>(h * 32) * static_cast<float>(inv[h]));
                  Q.template select<32, 1>(h * 32) = esimd::simd<int32_t, 32>(qf);
                }
                Q = esimd::min<int32_t>(Q, esimd::simd<int32_t, kG * 32>(16777215));
                const esimd::simd<uint8_t, kG * 32> ahi = Q >> 16, amd = (Q >> 8) & 255, alo = Q & 255;
#pragma unroll
                for (int tt = 0; tt < 2; ++tt) {
                  const int nt = 2 * gg + tt, w0 = 4 * gg + 2 * tt;  // dims d0 + 16 nt .. + 15: dwords w0, w0 + 1
                  // B dword (tq, n) = tokens 8 tq .. + 7 of dim d0 + 16 nt + n: r(n % 8) lane tq 8 + w0 + n / 8
                  esimd::simd<uint32_t, 64> bd;
#pragma unroll
                  for (int tq = 0; tq < 4; ++tq)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) bd.template select<8, 1>(tq * 16 + hh * 8) = tv.template select<8, 32>(tq * 8 + w0 + hh);
                  const esimd::simd<uint8_t, 256> bb = bd.template bit_cast_view<uint8_t>();
                  esimd::simd<int32_t, 128> acc(0), acl(0);
                  acc = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8, 128, 256, 256>(acc, bb, ahi);
                  acc = acc << 8;
                  acc = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8, 128, 256, 256>(acc, bb, amd);
                  acl = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8, 128, 256, 256>(acl, bb, alo);
                  esimd::simd<float, 128> f = esimd::simd<float, 128>(acc) * 256.f + esimd::simd<float, 128>(acl);
#pragma unroll
                  for (int h = 0; h < kG; ++h) o.template select<16, 1>((nt * kG + h) * 16) += f.template select<16, 1>(h * 16) * static_cast<float>(sh[h]);
                }
              }
            }
          } else {
#pragma unroll 1
          for (int u = 0; u < kDQ; ++u) {
            if (t0 + 16 * u >= t_hi) break;
            const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>((kTsOff - kSh) + (b * kStep + 16 * u) * 4);
            const esimd::simd<uint32_t, 16> vsd = esimd::gather<uint32_t, 16>(vsp, (esimd::simd<uint32_t, 16>(sl) * static_cast<uint32_t>(kScDw) + static_cast<uint32_t>(dq)) * 4u);
            esimd::simd<uint32_t, 16 * kVDw> vt;  // [token][8 dwords]
#pragma unroll
            for (int t = 0; t < 16; ++t)
              vt.template select<kVDw, 1>(t * kVDw) = esimd::block_load<uint32_t, kVDw>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(sl[t]) * kVRow + d0 / 2));
            esimd::simd<float, kG * 16> pe;
#pragma unroll
            for (int h = 0; h < kG; ++h) pe.template select<16, 1>(h * 16) = esimd::slm_block_load<float, 16>((kPOff - kSh) + (h * kStep + 16 * u) * 4);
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
                esimd::simd<uint32_t, 16> dw = vt.template select<16, kVDw>(nt * 2 + w);  // the 16 tokens' dword
                const esimd::simd<int32_t, 16> di = dw.template bit_cast_view<int32_t>().read();
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                  const int n = w * 8 + j;
                  const esimd::simd<int32_t, 16> nib = (di << (28 - 4 * j)) >> 28;  // sign-extended nibble (exact)
                  esimd::simd<bf16, 16> vb = esimd::simd<float, 16>(nib);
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
          }  // (IPV)
          if (more) {
            slot = nslot;
            kst = nkst;
          }
        }

        // ---- the partials: this item's dims of every head's o; heads 2 dq, 2 dq + 1's max and sum ----
#pragma unroll
        for (int h = 0; h < kG; ++h) {
          float *ph = part + ((static_cast<size_t>(r * hkv + kvh) * kTG + tg) * kG + h) * kPartStride;  // (qsa_part_slots(kTPW) a row)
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

}  // namespace XEN_PF2_NS

using namespace XEN_PF2_NS;
sycl::event XEN_PF2_ENTRY(sycl::queue &q, int rows, int hkv, int aq, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                          const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, float *part, bool ipv) {
#if !XEN_QSA_PF2_XL
  // XEN_QSA_PF_GRF=256: the 256-GRF library's copy (the same kernels, arguments and bits)
  if (const char *ge = std::getenv("XEN_QSA_PF_GRF"); ge && *ge) {
    const int grf = std::atoi(ge);
    if (grf != 128 && grf != 256) throw std::invalid_argument("XEN_QSA_PF_GRF: 128 or 256");
    if (grf == 256) return qsa_attn_pf2_xl(q, rows, hkv, aq, c, rec, rstride, seg_rows, qrows, sel, sel_n, part, ipv);
  }
#endif
  // A / B switches, read per call (host, once per layer): XEN_QSA_PF_KG (K by gather; on unless 0) and XEN_QSA_PF_PREF
  // (0, the default; 1, 2)
  const char *kge = std::getenv("XEN_QSA_PF_KG"), *pfe = std::getenv("XEN_QSA_PF_PREF");
  const bool kg = !kge || !*kge || std::strcmp(kge, "0");
  const int pref = pfe && *pfe ? std::atoi(pfe) : 0;
  if (pref < 0 || pref > 2) throw std::invalid_argument("XEN_QSA_PF_PREF: 0 (none), 1 (K and V to L1) or 2 (K to L1, V to L2)");
  // XEN_QSA_PF_QPRE: q's image once per (row, kv head) first (the buffer is reused: the image kernel waits for the last
  // attention that read it; the attention waits for the image)
  const char *qpe = std::getenv("XEN_QSA_PF_QPRE"), *qge = std::getenv("XEN_QSA_PF_QG");
  const bool qg = qge && *qge && std::strcmp(qge, "0");  // (q from the image in global memory: QPRE's image)
  const bool qpre = qg || !qpe || !*qpe || std::strcmp(qpe, "0");  // (on unless 0)
  const uint8_t *qimg = nullptr;
  std::vector<sycl::event> deps;
  std::unique_lock<std::mutex> lk(g_qimg_mu, std::defer_lock);
  QImgBuf *buf = nullptr;
  if (qpre) {
    if (rows < 1 || hkv < 1 || aq != hkv * kG || !qrows) throw std::invalid_argument("qsa_attn_pf2: rows, 8 q heads per kv head, q");
    lk.lock();
    const sycl::context ctx = q.get_context();
    const sycl::device dv = q.get_device();
    for (QImgBuf &b : g_qimg)
      if (b.ctx == ctx && b.dev == dv) buf = &b;
    if (!buf) {
      g_qimg.push_back(QImgBuf{ctx, dv, nullptr, 0, sycl::event{}});
      buf = &g_qimg.back();
    }
    const size_t need = static_cast<size_t>(rows) * hkv * kQImg;
    if (buf->n < need) {
      buf->last.wait();
      if (buf->p) sycl::free(buf->p, buf->ctx);
      buf->p = static_cast<uint8_t *>(sycl::malloc_device(need, q));
      if (!buf->p) throw std::runtime_error("qsa_attn_pf2: the q image buffer");
      buf->n = need;
      buf->last = sycl::event{};
    }
    uint8_t *img = buf->p;
    const sycl::event e = q.parallel_for<QsaPf2QPreK>(
        sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(kG)}, {1, 1, static_cast<size_t>(kG)}), buf->last,
        [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
          const int r = static_cast<int>(it.get_group(0)), kvh = static_cast<int>(it.get_group(1)), h = static_cast<int>(it.get_local_id(2));
          uint8_t *dst = img + (static_cast<size_t>(r) * hkv + kvh) * kQImg;
          q_code_head(
              qrows, aq, r, kvh, h,
              [&](int off, esimd::simd<uint32_t, kGrp / 4> v) SYCL_ESIMD_FUNCTION { esimd::block_store<uint32_t, kGrp / 4>(reinterpret_cast<uint32_t *>(dst + off), v); },
              [&](int off, float v) SYCL_ESIMD_FUNCTION { *reinterpret_cast<float *>(dst + off) = v; });
        });
    deps.push_back(e);
    qimg = img;
  }
  using T = std::true_type;
  using F = std::false_type;
  const auto launch = [&](auto I, auto K, auto Q) {
    return attn_pf2<decltype(I)::value, decltype(K)::value, decltype(Q)::value>(q, rows, hkv, aq, c, rec, rstride, seg_rows, qrows, sel, sel_n, part,
                                                                                  pref, qimg, deps);
  };
  const auto by_qg = [&](auto I, auto K) { return qg ? launch(I, K, T{}) : launch(I, K, F{}); };
  const auto by_kg = [&](auto I) { return kg ? by_qg(I, T{}) : by_qg(I, F{}); };
  const sycl::event ev = ipv ? by_kg(T{}) : by_kg(F{});
  if (buf) buf->last = ev;
  return ev;
}

}  // namespace xenithium::kernels
