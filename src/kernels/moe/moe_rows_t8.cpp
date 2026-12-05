// Xenithium · moe_rows' fused W4A8 expert kernel (XEN_MOE_PF_FUSED): gate_up -> SwiGLU -> int8 h -> down in one launch, a
// work-group per tile of up to 32 or 64 list rows of one expert, at 256 columns per card (Qwen4's 512 at two cards). Its own TU
// at 256 GRF (xenithium_kernels_xl). Same bits as the block pair (moe_rows_gate_up8_blk + moe_rows_down8_blk): every
// (row, column) keeps their chains and rounding points; only the tiling, the h round trip and the order of tiles change.
//
// - Tiles: group() lists the tiles (RT rows) by expert, so an expert's tiles run together on its weights in L2
//   (XEN_MOE_PF_LPT=1: longest first, every full tile, then the partial tiles by rows, descending).
// - gate_up: kTI = 16 threads, thread j owns the 16-column gate and up tiles j. Per KG 128-k groups the tile's int8 x rows
//   are staged in SLM as s8 A tiles [8-row block][call][8][32] (+ the rows' group scales), double-buffered. Per group a
//   thread loads its two s4 blocks once and, per 8-row block, runs the gate and up int32 chains of four s8 x s4 calls,
//   then acc += float(sum) x (column scale x row scale) (blk8's chain, folded per block: the partial sums never hold
//   more than one block, so 64 rows fit beside the accumulators).
// - h: bf16 SwiGLU, the (row, segment) amax across the segment's threads through SLM, int8 h into SLM as the down's A tiles
//   [8-row block][piece][8][32] with the segment scales: the h never goes to memory.
// - down: thread j walks output tile groups of NCT tiles; per segment its four 32-k pieces' codes are reordered to s4
//   once (w4a8::to_s4) and used for every 8-row block; acc = / += float(sum) x (column scale x row scale); bf16 y.
// EP2 (form kMoeFusedEp, MoeRowsScratch::ep_place): the same body over whole 512-column experts in the full layout - 32-row
// tiles, thread j owning gate|up tiles j and j + 16, four 128-k h segments, the down's pieces in 1 KB blocks of 128 k.
// The CPU emulation of this indexing is tools/xrv/moe_fused_emu.cpp (bit-exact against blk8's operation order).
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/moe/moe_rows.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/tile/w4_tile.hpp"
#include "xenithium/kernels/tile/w4a8_tile.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = moe_bf16;

constexpr int kW = 16, kGroup = 128, kK8 = w4a8::kK8, kOp8 = w4a8::kOp8, kTile = 8 * kK8;
constexpr int kTI = 16;  // threads per work-group (TP2: a gate and up tile each; EP2: two of each)

template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}

// NT: the blob's gate (and up) column tiles = the h columns / 16 (16: TP2's 256 per card; 32: EP2's whole 512-column
// expert). Thread j owns tiles j + c x kTI (c < NT / kTI). SUB: 32-k pieces per down blob piece (2: the TP cut's 64-k
// halves; 4: the full layout's 1 KB blocks of 128 k).
template <int RT, int KG, int NT>
inline constexpr int kSlotT = RT * kGroup + RT * 4;  // one group's A tiles + the rows' scales
template <int RT, int KG, int NT>
inline constexpr int kHOff = 2 * KG * kSlotT<RT, KG, NT>;
template <int RT, int KG, int NT>
inline constexpr int kSOff = kHOff<RT, KG, NT> + RT * (NT / 2) * kK8;
template <int RT, int KG, int NT>
inline constexpr int kSlm = kSOff<RT, KG, NT> + (NT / 8) * RT * 4;

struct BlobOff {
  size_t guc, gus, dnc, dns;
};

template <int RT, int NCT, int KG, int NRB, int NT, int SUB>
inline void fused8_body(int j, int n, int p0, int H, int k0, const uint8_t *blob, BlobOff bo, const int32_t *row, const int8_t *xq, const float *xs,
                        bf16 *y) SYCL_ESIMD_FUNCTION {
  constexpr int R = NRB * 8, kMine = (R + kTI - 1) / kTI, ST = kSlotT<RT, KG, NT>;
  constexpr int NC = NT / kTI, NP = NT / 2, NS = NT / 8;  // tiles per thread, 32-k h pieces, 128-k h segments
  constexpr uint32_t HO = kHOff<RT, KG, NT>, SO = kSOff<RT, KG, NT>;
  constexpr int I = NT * kW;
  const int G = H / kGroup, tiles = H / kW;
  const uint8_t *codes = blob + bo.guc;
  const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + bo.gus);
  // ---- gate_up ----
  int rr[kMine];
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    const int r = j + i * kTI;
    rr[i] = r < R ? row[p0 + (r < n ? r : n - 1)] : -1;
  }
  auto stage = [&](int g, int slot) SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int i = 0; i < kMine; ++i) {
      const int r = j + i * kTI;
      if (rr[i] < 0) break;
      esimd::simd<int8_t, kGroup> a = esimd::block_load<int8_t, kGroup>(xq + static_cast<size_t>(rr[i]) * H + g * kGroup);
      const int rb = r / 8, rl = r % 8;
#pragma unroll
      for (int jc = 0; jc < 4; ++jc)
        esimd::slm_block_store<int8_t, kK8>(static_cast<uint32_t>(slot * ST + ((rb * 4 + jc) * 8 + rl) * kK8), a.template select<kK8, 1>(jc * kK8).read());
      esimd::slm_scalar_store<float>(static_cast<uint32_t>(slot * ST + RT * kGroup + r * 4), xs[static_cast<size_t>(rr[i]) * G + g]);
    }
  };
  esimd::simd<float, NC * R * kW> ag(0.f), au(0.f);  // [c][row][16]
#pragma unroll
  for (int gi = 0; gi < KG; ++gi) stage(gi, gi);
  esimd::barrier();
  for (int g = 0; g < G; ++g) {
    if (g % KG == 0 && g + KG < G)
#pragma unroll
      for (int gi = 0; gi < KG; ++gi) stage(g + KG + gi, ((g / KG + 1) & 1) * KG + gi);
    const uint32_t base = static_cast<uint32_t>((((g / KG) & 1) * KG + g % KG) * ST);
    const esimd::simd<float, R> sa = esimd::slm_block_load<float, R>(base + RT * kGroup);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      const int t = j + c * kTI;  // the thread's c-th gate (and up) tile
      esimd::simd<uint8_t, kW4BlockBytes> bg = w4::load_block(codes + (static_cast<size_t>(g) * 2 * NT + t) * kW4BlockBytes);
      esimd::simd<uint8_t, kW4BlockBytes> bu = w4::load_block(codes + (static_cast<size_t>(g) * 2 * NT + NT + t) * kW4BlockBytes);
      const esimd::simd<float, kW> sg = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * 2 * I + t * kW);
      const esimd::simd<float, kW> su = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * 2 * I + I + t * kW);
#pragma unroll
      for (int rb = 0; rb < NRB; ++rb) {
        esimd::simd<uint8_t, 4 * kTile> at = esimd::slm_block_load<uint8_t, 4 * kTile>(base + static_cast<uint32_t>(rb * 4 * kTile));
        esimd::simd<int32_t, 8 * kW> pg(0), pu(0);
#pragma unroll
        for (int jc = 0; jc < 4; ++jc) {
          const esimd::simd<uint8_t, kTile> a = at.template select<kTile, 1>(jc * kTile);
          pg = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 8 * kW, kOp8, kTile>(
              pg, bg.template select<kOp8, 1>(jc * kOp8).read(), a);
          pu = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 8 * kW, kOp8, kTile>(
              pu, bu.template select<kOp8, 1>(jc * kOp8).read(), a);
        }
#pragma unroll
        for (int rl = 0; rl < 8; ++rl) {
          const int r = rb * 8 + rl;
          ag.template select<kW, 1>((c * R + r) * kW) += esimd::simd<float, kW>(pg.template select<kW, 1>(rl * kW)) * (sg * static_cast<float>(sa[r]));
          au.template select<kW, 1>((c * R + r) * kW) += esimd::simd<float, kW>(pu.template select<kW, 1>(rl * kW)) * (su * static_cast<float>(sa[r]));
        }
      }
    }
    if ((g + 1) % KG == 0) esimd::barrier();  // the last group ends on one: the staging region is free for the amaxes
  }
  // ---- h: bf16 SwiGLU, the segment amax, int8 into SLM (blk8's quantiser) ----
  esimd::simd<float, NC * R> am;
#pragma unroll
  for (int c = 0; c < NC; ++c)
#pragma unroll
    for (int rb = 0; rb < NRB; ++rb) {
      const int at0 = (c * R + rb * 8) * kW;
      const esimd::simd<float, 8 * kW> gb = esimd::simd<bf16, 8 * kW>(ag.template select<8 * kW, 1>(at0));
      const esimd::simd<float, 8 * kW> ub = esimd::simd<bf16, 8 * kW>(au.template select<8 * kW, 1>(at0));
      const esimd::simd<bf16, 8 * kW> hv = gb * sigmoid_v<8 * kW>(gb) * ub;
      ag.template select<8 * kW, 1>(at0) = hv;
#pragma unroll
      for (int r = 0; r < 8; ++r) am[c * R + rb * 8 + r] = esimd::hmax<float>(esimd::abs(ag.template select<kW, 1>(at0 + r * kW).read()));
    }
#pragma unroll
  for (int c = 0; c < NC; ++c) esimd::slm_block_store<float, R>(static_cast<uint32_t>((c * kTI + j) * R * 4), am.template select<R, 1>(c * R).read());
  esimd::barrier();
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    const int T = j + c * kTI;  // the tile's columns T x 16 ..
    const int seg = (k0 + T * kW) / kGroup - k0 / kGroup;
    esimd::simd<float, R> sm(0.f);
#pragma unroll
    for (int t = 0; t < NT; ++t)
      if ((k0 + t * kW) / kGroup - k0 / kGroup == seg) sm = esimd::max(sm, esimd::slm_block_load<float, R>(static_cast<uint32_t>(t * R * 4)));
    esimd::simd<float, R> inv(0.f), sv(0.f);
    const esimd::simd_mask<R> nz = sm > 0.f;
    inv.merge(esimd::div_ieee(esimd::simd<float, R>(127.f), sm), nz);
    sv.merge(esimd::div_ieee(sm, esimd::simd<float, R>(127.f)), nz);
    const bool first = T == 0 || (k0 + (T - 1) * kW) / kGroup - k0 / kGroup != seg;  // writes the segment's scales
#pragma unroll
    for (int r = 0; r < R; ++r) {  // every row of the blocks (past n: the last row's copy), for the down's A tiles
      const esimd::simd<float, kW> t = esimd::rnde<float, kW>(ag.template select<kW, 1>((c * R + r) * kW) * static_cast<float>(inv[r]));
      const esimd::simd<int8_t, kW> qv = esimd::max(esimd::min(t, 127.f), -127.f);
      esimd::slm_block_store<int8_t, kW>(HO + static_cast<uint32_t>((((r / 8) * NP + T / 2) * 8 + r % 8) * kK8 + (T % 2) * kW), qv);
    }
    if (first) {
      const esimd::simd<float, R> s = sv;
      esimd::slm_block_store<float, R>(SO + static_cast<uint32_t>(seg * RT * 4), s);
    }
  }
  esimd::barrier();
  // ---- down ----
  const uint8_t *dcodes = blob + bo.dnc;
  const sycl::half *dsc = reinterpret_cast<const sycl::half *>(blob + bo.dns);
  constexpr size_t tstride = static_cast<size_t>(SUB) * kOp8;  // bytes per tile in a blob piece (SUB x 32 k)
  const size_t pstride = static_cast<size_t>(tiles) * tstride;
  esimd::simd<float, NS * R> sa2;
#pragma unroll
  for (int sg = 0; sg < NS; ++sg) sa2.template select<R, 1>(sg * R) = esimd::slm_block_load<float, R>(SO + static_cast<uint32_t>(sg * RT * 4));
  constexpr auto hint = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<32>};
  for (int pt = j; pt < tiles / NCT; pt += kTI) {
    const int t0 = pt * NCT;
    esimd::simd<float, NCT * R * kW> acc;
#pragma unroll
    for (int sg = 0; sg < NS; ++sg) {
      const int g0 = sg * 4;  // every segment has four 32-k pieces (the card's columns start on a 128-k group)
      esimd::simd<uint8_t, NCT * 4 * kOp8> b;  // [tile][piece] s4 operands
#pragma unroll
      for (int c = 0; c < NCT; ++c)
#pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
          const int g = g0 + gi;
          b.template select<kOp8, 1>((c * 4 + gi) * kOp8) =
              w4a8::to_s4<1>(esimd::block_load<uint8_t, kOp8>(dcodes + static_cast<size_t>(g / SUB) * pstride + static_cast<size_t>(t0 + c) * tstride + static_cast<size_t>(g % SUB) * kOp8));
        }
      esimd::simd<float, NCT * kW> sc;
#pragma unroll
      for (int c = 0; c < NCT; ++c) sc.template select<kW, 1>(c * kW) = esimd::simd<float, kW>(esimd::block_load<sycl::half, kW>(dsc + static_cast<size_t>(sg) * H + (t0 + c) * kW));
#pragma unroll
      for (int rb = 0; rb < NRB; ++rb) {
        esimd::simd<uint8_t, 4 * kTile> at = esimd::slm_block_load<uint8_t, 4 * kTile>(HO + static_cast<uint32_t>((rb * NP + g0) * kTile));
#pragma unroll
        for (int c = 0; c < NCT; ++c) {
          esimd::simd<int32_t, 8 * kW> s = xmx::dpas<8, 8, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8>(
              b.template select<kOp8, 1>(c * 4 * kOp8).read(), at.template select<kTile, 1>(0).read());
#pragma unroll
          for (int gi = 1; gi < 4; ++gi)
            s = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 8 * kW, kOp8, kTile>(
                s, b.template select<kOp8, 1>((c * 4 + gi) * kOp8).read(), at.template select<kTile, 1>(gi * kTile).read());
          const esimd::simd<float, kW> scc = sc.template select<kW, 1>(c * kW);
#pragma unroll
          for (int rl = 0; rl < 8; ++rl) {
            const int r = rb * 8 + rl;
            const float ra = sa2[sg * R + r];
            const esimd::simd<float, kW> f = s.template select<kW, 1>(rl * kW);
            if (sg == 0) acc.template select<kW, 1>((c * R + r) * kW) = f * (scc * ra);
            else acc.template select<kW, 1>((c * R + r) * kW) += f * (scc * ra);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r >= n) break;
      esimd::simd<bf16, NCT * kW> v;
#pragma unroll
      for (int c = 0; c < NCT; ++c) v.template select<kW, 1>(c * kW) = acc.template select<kW, 1>((c * R + r) * kW);
      esimd::block_store<bf16, NCT * kW>(y + static_cast<size_t>(p0 + r) * H + t0 * kW, v, hint);
    }
  }
}

template <int RT, int NCT, int KG, int NT>
class MrFused8;
template <int RT, int NCT, int KG, int NT, int SUB>
sycl::event fused8(sycl::queue &q, const MoeShape &s, int max_tiles, const MoeWeights &w, const MoeRowsScratch &sc) {
  static_assert(kSlm<RT, KG, NT> <= 65536, "fused8: SLM");
  static_assert(NT * RT * 4 <= kHOff<RT, KG, NT>, "fused8: the amaxes must fit the staging region");
  const int H = s.hidden, k0 = s.tp ? s.card * s.inter_local() : 0;
  const BlobOff bo{w.blob.gu_codes, w.blob.gu_scales, w.blob.dn_codes, w.blob.dn_scales};
  const uint8_t *const *blobs = w.blobs;
  const int32_t *blk = sc.blk, *blk_n = sc.blk_n, *row = sc.row;
  const int8_t *xq = sc.xq;
  const float *xs = sc.xs;
  bf16 *y = sc.y;
  return q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for<MrFused8<RT, NCT, KG, NT>>(sycl::nd_range<1>(static_cast<size_t>(max_tiles) * kTI, kTI), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<kSlm<RT, KG, NT>>();
      const int b = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
      if (b >= blk_n[0]) return;  // the whole work-group
      const esimd::simd<int32_t, 4> bp = esimd::block_load<int32_t, 4>(blk + static_cast<size_t>(b) * 4);
      const int e = bp[0], p0 = bp[1], n = bp[2];
      const uint8_t *blob = blobs[e];
      switch ((n + 7) / 8) {  // uniform over the work-group
        case 1: fused8_body<RT, NCT, KG, 1, NT, SUB>(j, n, p0, H, k0, blob, bo, row, xq, xs, y); break;
        case 2: fused8_body<RT, NCT, KG, 2, NT, SUB>(j, n, p0, H, k0, blob, bo, row, xq, xs, y); break;
        case 3: fused8_body<RT, NCT, KG, 3, NT, SUB>(j, n, p0, H, k0, blob, bo, row, xq, xs, y); break;
        case 4: fused8_body<RT, NCT, KG, 4, NT, SUB>(j, n, p0, H, k0, blob, bo, row, xq, xs, y); break;
        default:
          if constexpr (RT == 64) {
            switch ((n + 7) / 8) {
              case 5: fused8_body<RT, NCT, KG, 5, NT, SUB>(j, n, p0, H, k0, blob, bo, row, xq, xs, y); break;
              case 6: fused8_body<RT, NCT, KG, 6, NT, SUB>(j, n, p0, H, k0, blob, bo, row, xq, xs, y); break;
              case 7: fused8_body<RT, NCT, KG, 7, NT, SUB>(j, n, p0, H, k0, blob, bo, row, xq, xs, y); break;
              default: fused8_body<RT, NCT, KG, 8, NT, SUB>(j, n, p0, H, k0, blob, bo, row, xq, xs, y); break;
            }
          }
          break;
      }
    });
  });
}

}  // namespace

int moe_rows_fused_form() {
  const char *v = std::getenv("XEN_MOE_PF_FUSED");
  if (!v || !*v || !std::strcmp(v, "0")) return 0;
  if (!std::strcmp(v, "32")) return 1;
  if (!std::strcmp(v, "64")) return 2;
  if (!std::strcmp(v, "64w")) return 3;
  throw std::invalid_argument(std::string("XEN_MOE_PF_FUSED: 0, 32, 64 or 64w, not ") + v);
}
int moe_rows_fused_rows(int form) { return form == 1 || form == kMoeFusedEp ? 32 : 64; }
bool moe_rows_own_sum() {
  const char *v = std::getenv("XEN_MOE_PF_OWNSUM");
  return v && *v && std::strcmp(v, "0");
}
bool moe_rows_fused_lpt() {
  const char *v = std::getenv("XEN_MOE_PF_LPT");
  return v && *v && std::strcmp(v, "0");
}
bool moe_rows_fused8_shape(const MoeShape &s) {
  // 256 columns per card in 64-k blob pieces whose first 128-k segment is whole (TP2 of 512), hidden in pairs of groups
  return s.tp && moe_rows_blk8_shape(s) && s.inter_local() == kTI * kW && moe_tp_piece(s.inter_local()) == 2 * kK8 && (s.card * s.inter_local()) % kGroup == 0 &&
         s.hidden % (2 * kGroup) == 0;
}
bool moe_rows_fused8_ep_shape(const MoeShape &s) {
  // EP2: whole 512-column experts in the full layout (32 tiles, four 128-k h segments), hidden in pairs of groups
  return !s.tp && !s.fp8 && !s.rot && s.inter == 2 * kTI * kW && s.hidden % (2 * kGroup) == 0 && s.hidden / kW >= 2 * kTI;
}
sycl::event moe_rows_fused8(sycl::queue &q, const MoeShape &s, int max_tiles, const MoeWeights &w, const MoeRowsScratch &sc, int form) {
  if (!sc.blk || !sc.blk_n || !sc.xq || !sc.xs || !sc.y) throw std::invalid_argument("moe_rows_fused8: scratch");
  if (form == kMoeFusedEp) {
    if (!moe_rows_fused8_ep_shape(s)) throw std::invalid_argument("moe_rows_fused8: EP2 runs whole 512-column experts (the full layout)");
    return fused8<32, 2, 2, 2 * kTI, 4>(q, s, max_tiles, w, sc);
  }
  if (!moe_rows_fused8_shape(s)) throw std::invalid_argument("moe_rows_fused8: 256 columns per card (TP2 of 512)");
  switch (form) {
    case 1: return fused8<32, 2, 2, kTI, 2>(q, s, max_tiles, w, sc);
    case 2: return fused8<64, 1, 1, kTI, 2>(q, s, max_tiles, w, sc);
    case 3: return fused8<64, 2, 1, kTI, 2>(q, s, max_tiles, w, sc);
    default: throw std::invalid_argument("moe_rows_fused8: form");
  }
}

}  // namespace xenithium::kernels
