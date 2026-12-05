// Xenithium · the GDN decode core's 8-row instances (an 8-row verify of one sequence for the DFlash 2
// drafter, its draft trees, and every step after an accept of more than 4 rows). Compiled at 128 GRF with the other
// static kernels: the staged rows live in shared local memory and nothing spills. A 256-GRF instance would sit between
// the GDN projections' 128-GRF launches in every GDN layer and pay a register-file switch on both sides, and from three
// segments its grid (32 items per segment and value head) outgrows the threads a 256-GRF card holds at once.
#include "linear_attention/gdn_core.hpp"

namespace xenithium::kernels::gdn_detail {

template <bool SWISH>
sycl::event core_launch8(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity, const float *ystep,
                         bf16 *core_out) {
  return core_launch_km<SWISH, kGdnMaxRows>(q, s, rows, x, w, st, parity, ystep, core_out);
}

template <bool SWISH>
sycl::event core_launch8_tree(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity,
                              const float *ystep, bf16 *core_out) {
  return core_abi<SWISH, kGdnMaxRows, kGdnMaxRows, kGdnMaxRows, true>(q, s, rows, x, w, st, parity, ystep, core_out);
}

template <bool SWISH>
sycl::event core_launch8_tree_nosave(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity,
                                     const float *ystep, bf16 *core_out) {
  return core_abi<SWISH, kGdnMaxRows, kGdnMaxRows, kGdnMaxRows, true, true>(q, s, rows, x, w, st, parity, ystep, core_out);
}

template sycl::event core_launch8_tree<true>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *, bf16 *);
template sycl::event core_launch8_tree<false>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *, bf16 *);
template sycl::event core_launch8_tree_nosave<true>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *, bf16 *);
template sycl::event core_launch8_tree_nosave<false>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *, bf16 *);
template sycl::event core_launch8<true>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *, bf16 *);
template sycl::event core_launch8<false>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *, bf16 *);

}  // namespace xenithium:kernels:gdn_detail
