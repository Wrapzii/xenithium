// Xenithium · XRV entry for the GDN decode core alone (tools/xrv/gdn_tree_xpu.cpp): the core launch gdn_decode makes,
// on projections the caller put in ystep, without the qkvz / out GEMMs or the pair reduce.
#pragma once

#include "xenithium/kernels/linear_attention/gdn.hpp"

namespace xenithium::kernels::xrv {

// st on records (st.seg; st.tree for the tree instances, XEN_GDN_TREE_NOSAVE picks the 8-row tree core's form);
// ystep: [rows][w.qkvz.n] fp32 projections (bf16 values); w: a / b / conv / a_log / dt_bias / norm, qkvz.n the
// projections' stride; core_out: [rows][val_w] bf16.
sycl::event gdn_core(sycl::queue &q, const GdnShape &s, int rows, const gdn_bf16 *x, const GdnWeights &w, const GdnState &st, int parity, const float *ystep,
                     gdn_bf16 *core_out);

}  // namespace xenithium::kernels::xrv
