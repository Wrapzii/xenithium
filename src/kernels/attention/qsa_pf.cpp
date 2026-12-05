// Xenithium · the QSA prefill attention on integer XMX (qsa_pf.hpp), for the KV dtypes with int4 V + a bf16 scale per 32
// dims (int8-v4 / int8-v4h: K int8 + a scale per token; k4v4: K int4 codes, two per byte, dims 2j in the low nibble, + a
// bf16 scale per 32 dims, q and K rotated alike). q.k = sum over the 32-dim groups of the K scale x (q . codes).
//
// One work-item owns a (row, kv head, tile group) and a quarter of the dims of its o: it walks the group's tokens 16 at
// a time with an online softmax, so nothing goes through SLM and there is no barrier.
//  - scores: q as a 24-bit code per (head, 32-dim group) once per item, three int8 digits (below); per group three
//    DPAS chained in int32, s8 x s8 (int8 K) or s4 x s8
//    (k4v4), B = the 16 tokens' K codes as they lie in the cache (a dword = 4 or 8 dims of a token, no widening), int32
//    sums scaled by the token's K scale (of the group) and q's scale; the four items of a work-group compute the same scores (24
//    DPAS per 16 tokens), each keeps the softmax state of every head;
//  - P V: P (fp32, the token's V scale of the 32-dim group folded in) as bf16 hi + lo parts, V's int4 codes widened
//    exactly to bf16 for the item's 64 dims (four 16-dim DPAS tiles).
// The partials match attn<KV, 8, kQsaPfTiles>'s layout and meaning (o unnormalised, max, sum per q head): merge_kv
// folds them as before. Bits differ from the SIMD kernel (q's 24-bit code vs bf16 q, scores within ~1e-6 of float64):
// test_qsa's 8-tile bound, then the KL of the prompt rows.
#include "attention/qsa_pf.hpp"

#include <cmath>
#include <cstdlib>
#include <functional>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = qsa_bf16;

constexpr int kD = kQsaDim;                         // 256
constexpr int kG = 8;                               // q heads per kv head
constexpr int kGrp = 32;                            // dims per K / V scale (and per s4 x s8 DPAS)
constexpr int kNGrp = kD / kGrp;                    // 8
constexpr int kTPW = kQsaPfTiles;                   // tiles per work-group (the prefill's partial per 8 tiles)
constexpr int kTG = (kQsaTiles + kTPW - 1) / kTPW;  // tile groups per (row, kv head)
constexpr int kPartStride = kD + 16;                // qsa.cpp's: o[256] | max, sum
constexpr int kDQ = 4;                              // items per work-group: dim quarters of o
constexpr int kDims = kD / kDQ;                     // 64 dims of o per item
constexpr int kNT = kDims / 16;                     // 16-dim DPAS tiles per item
constexpr int kVRow = kD / 2;                       // V code bytes per token (int4)
constexpr int kScDw = kQsaV4Scales / 2;             // 4 dwords of bf16 scale pairs per token
static_assert(kNGrp == kQsaV4Scales && kGrp == kQsaV4Group, "k4v4: a bf16 scale per 32 dims of K and of V");

template <bool K4>
class QsaAttnPfK;

// the bf16 scale of group g (two per dword: the even group in the low half) of each lane's dword, as fp32
inline esimd::simd<float, 16> scale_of(esimd::simd<uint32_t, 16> dw, int g) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 16> b = (g & 1) ? (dw & 0xFFFF0000u) : (dw << 16);
  return b.template bit_cast_view<float>();
}

}  // namespace

int qsa_pf_xmx_mode() {
  const char *e = std::getenv("XEN_QSA_PF_XMX");  // read per call (host, once per layer): a test switches it
  const int m = e ? std::atoi(e) : 0;             // off by default until its KL gate on the served model passes
  return m >= 1 && m <= 3 ? m : 0;
}

namespace {
template <bool K4>
sycl::event attn_pf(sycl::queue &q, int rows, int hkv, int aq, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                    const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, float *part) {
  constexpr int kKRow = K4 ? kD / 2 : kD;        // K code bytes per token
  constexpr int kKDw = kKRow / 4;                // 32 / 64 dwords
  constexpr int kGDw = kGrp * (K4 ? 1 : 2) / 8;  // dwords of a token's 32-dim group: 4 (int4) / 8 (int8)
  const uint8_t *kp = c.k, *vp = c.v;
  const uint32_t *ksp = reinterpret_cast<const uint32_t *>(c.ks), *vsp = reinterpret_cast<const uint32_t *>(c.vs);
  const int32_t *pages0 = c.pages;
  const int slot_pages = c.slot_pages;
  return q.parallel_for<QsaAttnPfK<K4>>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(kTG) * kDQ}, {1, 1, kDQ}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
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
        if (t_lo >= ntok) return;  // (merge_kv reads the partials of the row's tiles only)
        const int t_hi = ntok < t_lo + kTPW * kQsaTile ? ntok : t_lo + kTPW * kQsaTile;

        // ---- q as a 16-bit code per (head, 32-dim group), split into two int8 A operands [group][head][32] ----
        // One int8 code per element (am / 127 steps) moved the scores by up to ~3e-2 and the o_proj input by 4-5 % of
        // its rms (test_qsa's group-8 failures; tools/xrv/qsa_pf_emu.cpp reproduces them on the CPU), and a 16-bit code
        // still moved them by 5e-3 next to a 64x outlier dim. Instead q (65536 / s) rounds to a 24-bit code Q, s = the
        // smallest power of two >= am / 127 (65536 / s and the scale products exact), as balanced base-256 digits
        // Q = hi 2^16 + mid 2^8 + lo (each in [-128, 127]): q within am 2^-24, its bf16 bits kept for every element
        // >= am 2^-15. The DPAS per digit chain in int32: (hi . k << 8 + mid . k) (<< 8 + lo . k with int4 K;
        // int8 K: lo . k on its own accumulator, the sum's last step in fp32).
        esimd::simd<uint8_t, kNGrp * kG * kGrp> qa, qm, ql;
        esimd::simd<float, kG * kNGrp> qs;  // [head][group]: s / 65536 x 1 / sqrt(256)
#pragma unroll
        for (int h = 0; h < kG; ++h) {
          esimd::simd<float, kD> qf = esimd::block_load<bf16, kD>(qrows + (static_cast<size_t>(r) * aq + kvh * kG + h) * kD);
#pragma unroll
          for (int g = 0; g < kNGrp; ++g) {
            const esimd::simd<float, kGrp> v = qf.template select<kGrp, 1>(g * kGrp).read();
            const float am = esimd::hmax<float>(esimd::abs<float>(v));
            const float s0 = am > 1e-30f ? am / 127.f : 1.f;  // (tinier groups: every code 0)
            const float s = sycl::bit_cast<float>((sycl::bit_cast<uint32_t>(s0) + 0x007FFFFFu) & 0x7F800000u);
            const esimd::simd<int32_t, kGrp> Q = esimd::rnde<float>(v * (65536.f / s));
            const esimd::simd<int32_t, kGrp> lo = ((Q + 128) & 255) - 128;
            const esimd::simd<int32_t, kGrp> q1 = (Q - lo) >> 8;
            const esimd::simd<int32_t, kGrp> mid = ((q1 + 128) & 255) - 128;
            const esimd::simd<int32_t, kGrp> hi = (q1 - mid) >> 8;
            esimd::simd<int8_t, kGrp> h8 = hi, m8 = mid, l8 = lo;
            qa.template select<kGrp, 1>((g * kG + h) * kGrp) = h8.template bit_cast_view<uint8_t>();
            qm.template select<kGrp, 1>((g * kG + h) * kGrp) = m8.template bit_cast_view<uint8_t>();
            ql.template select<kGrp, 1>((g * kG + h) * kGrp) = l8.template bit_cast_view<uint8_t>();
            qs[h * kNGrp + g] = s * (1.f / 1048576.f);
          }
        }

        esimd::simd<float, kNT * kG * 16> o(0.f);  // [dim tile][head][16 dims]
        esimd::simd<float, kG> mrun(-INFINITY), lrun(0.f);
        const esimd::simd<int32_t, 16> lane(0, 1);

#pragma unroll 1
        for (int t0 = t_lo; t0 < t_hi; t0 += 16) {
          // ---- the 16 tokens' slots (dead lanes repeat the last token; their scores are masked) ----
          esimd::simd<int32_t, 16> lt = lane + t0;
          const esimd::simd_mask<16> dead = lt >= t_hi;
          lt.merge(esimd::simd<int32_t, 16>(t_hi - 1), dead);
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
          const esimd::simd<int32_t, 16> slot = (pg * hkv + kvh) * kQsaPage + (tok % kQsaPage);
          const esimd::simd<uint32_t, 16> su = slot;

          // ---- K codes of the 16 tokens [token][32 dwords], their scales ----
          esimd::simd<uint32_t, 16 * kKDw> kt;
#pragma unroll
          for (int t = 0; t < 16; ++t)
            kt.template select<kKDw, 1>(t * kKDw) = esimd::block_load<uint32_t, kKDw>(reinterpret_cast<const uint32_t *>(kp + static_cast<size_t>(slot[t]) * kKRow));
          esimd::simd<uint32_t, 16 * kScDw> ksd, vsd;  // [scale dword][token] (K4: K's bf16 pairs; V's always)
#pragma unroll
          for (int j = 0; j < kScDw; ++j) {
            const esimd::simd<uint32_t, 16> off = (su * static_cast<uint32_t>(kScDw) + static_cast<uint32_t>(j)) * 4u;
            if constexpr (K4) ksd.template select<16, 1>(j * 16) = esimd::gather<uint32_t, 16>(ksp, off);
            vsd.template select<16, 1>(j * 16) = esimd::gather<uint32_t, 16>(vsp, off);
          }
          [[maybe_unused]] esimd::simd<float, 16> kst;  // int8 K: the token's scale
          if constexpr (!K4) kst = esimd::gather<float, 16>(reinterpret_cast<const float *>(ksp), su * 4u);

          // ---- scores [head][token]: per 32-dim group one DPAS; B dword (row, token) = the token's dword g kGDw + row
          esimd::simd<float, kG * 16> sc(0.f);
#pragma unroll
          for (int g = 0; g < kNGrp; ++g) {
            esimd::simd<uint32_t, kGDw * 16> bd;
#pragma unroll
            for (int q4 = 0; q4 < kGDw; ++q4) bd.template select<16, 1>(q4 * 16) = kt.template select<16, kKDw>(g * kGDw + q4);
            esimd::simd<uint8_t, 256> a = qa.template select<256, 1>(g * 256), am8 = qm.template select<256, 1>(g * 256),
                                      al8 = ql.template select<256, 1>(g * 256);
            esimd::simd<int32_t, 128> acc(0);
            esimd::simd<float, 128> af;
            if constexpr (K4) {  // |hi . k| <= 32 x 127 x 7: the three digits chain in int32 (< 2^31)
              esimd::simd<uint8_t, 256> b = bd.template bit_cast_view<uint8_t>();
              acc = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 128, 256, 256>(acc, b, a);
              acc = acc << 8;
              acc = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 128, 256, 256>(acc, b, am8);
              acc = acc << 8;
              acc = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 128, 256, 256>(acc, b, al8);
              af = acc;
            } else {  // |hi . k| <= 32 x 127 x 127: hi and mid chain, lo on its own
              esimd::simd<int8_t, 512> b = bd.template bit_cast_view<int8_t>();
              esimd::simd<int8_t, 256> as = a.template bit_cast_view<int8_t>(), ms = am8.template bit_cast_view<int8_t>(), ls = al8.template bit_cast_view<int8_t>();
              esimd::simd<int32_t, 128> acl(0);
              acc = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(acc, b, as);
              acc = acc << 8;
              acc = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(acc, b, ms);
              acl = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(acl, b, ls);
              af = esimd::simd<float, 128>(acc) * 256.f + esimd::simd<float, 128>(acl);
            }
            esimd::simd<float, 16> kg;
            if constexpr (K4) kg = scale_of(ksd.template select<16, 1>((g / 2) * 16), g);
            else kg = kst;
#pragma unroll
            for (int h = 0; h < kG; ++h)
              sc.template select<16, 1>(h * 16) += af.template select<16, 1>(h * 16) * (kg * static_cast<float>(qs[h * kNGrp + g]));
          }

          // ---- online softmax per head ----
          esimd::simd<float, kG * 16> pe;
          esimd::simd<float, kG> al;
#pragma unroll
          for (int h = 0; h < kG; ++h) {
            esimd::simd<float, 16> sv = sc.template select<16, 1>(h * 16);
            sv.merge(esimd::simd<float, 16>(-INFINITY), dead);
            const float mx = esimd::hmax<float>(sv), mo = mrun[h], lo = lrun[h];
            const float mn = mo > mx ? mo : mx;
            esimd::simd<float, 2> d2;
            d2[0] = mo - mn;
            d2[1] = 0.f;
            const esimd::simd<float, 2> e2 = esimd::exp(d2);
            const float a0 = e2[0];
            esimd::simd<float, 16> pv = esimd::exp(sv - mn);
            pv.merge(esimd::simd<float, 16>(0.f), dead);
            al[h] = a0;
            lrun[h] = lo * a0 + esimd::reduce<float>(pv, std::plus<>());
            mrun[h] = mn;
            pe.template select<16, 1>(h * 16) = pv;
          }
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
            for (int h = 0; h < kG; ++h) o.template select<16, 1>((nt * kG + h) * 16) *= static_cast<float>(al[h]);

          // ---- P V over this item's dims: V codes [token][dwords of the quarter] ----
          constexpr int kVDw = kDims / 8;  // 8 dwords (64 dims) a token
          esimd::simd<uint32_t, 16 * kVDw> vt;
#pragma unroll
          for (int t = 0; t < 16; ++t)
            vt.template select<kVDw, 1>(t * kVDw) =
                esimd::block_load<uint32_t, kVDw>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(slot[t]) * kVRow + d0 / 2));
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt) {
            const int g = (d0 + nt * 16) / kGrp;  // the tile's V scale group
            const esimd::simd<float, 16> vsg = scale_of(vsd.template select<16, 1>((g / 2) * 16), g);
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

        // ---- the partials: this item's dims of every head's o; item 0 the heads' max and sum ----
#pragma unroll
        for (int h = 0; h < kG; ++h) {
          float *ph = part + ((static_cast<size_t>(r * hkv + kvh) * kTG + tg) * kG + h) * kPartStride;  // (qsa_part_slots(kTPW) a row)
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt) esimd::block_store<float, 16>(ph + d0 + nt * 16, o.template select<16, 1>((nt * kG + h) * 16));
          if (dq == 0) {
            esimd::simd<float, 2> ml;
            ml[0] = mrun[h];
            ml[1] = lrun[h];
            esimd::block_store<float, 2>(ph + kD, ml);
          }
        }
      });
}
}  // namespace

sycl::event qsa_attn_pf_xmx(sycl::queue &q, QsaKv kv, int rows, int hkv, int aq, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                            const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, float *part) {
  if (rows < 1 || hkv < 1 || aq != hkv * kG || !c.k || !c.v || !c.ks || !c.vs || !c.pages || !qrows || !part)
    throw std::invalid_argument("qsa_attn_pf_xmx: rows, 8 q heads per kv head, the cache with its scales and the scratch");
  if (kv == QsaKv::k4v4) return attn_pf<true>(q, rows, hkv, aq, c, rec, rstride, seg_rows, qrows, sel, sel_n, part);
  if (qsa_kv_v4(kv)) return attn_pf<false>(q, rows, hkv, aq, c, rec, rstride, seg_rows, qrows, sel, sel_n, part);
  throw std::invalid_argument("qsa_attn_pf_xmx: int4 V (int8-v4, int8-v4h, k4v4) only");
}

}  // namespace xenithium::kernels
