// Xenithium · XRV's replay boundary for the QSA attention (tools/xrv/qsa_attention_g8_xpu.cpp): the production attention
// (attn_kv) and its merge (merge_kv: LSE over the partials, the int8-v4h rotation back, the bf16 gate) from projected q,
// the projections' gates, the selection and a filled cache. No projections, scoring, selection or o_proj.
#pragma once

#include <cstdint>

#include "xenithium/kernels/attention/qsa.hpp"

namespace xenithium::kernels::xrv {

// rec / stride / seg_rows: the rows' records (rows.hpp; stride 0: one int, row 0's position, rows consecutive on slot 0).
// sc.y: [rows][ldy] projections (the gate of q head h at h 2 256 + 256). tpw: 1 (the decode tiling) or kQsaPfTiles (the
// prefill's; XEN_QSA_PF_XMX picks its kernel at group 8). tree: the tree-verify instances (attn_kv<true>, merge_kv<true>;
// tpw 1, records of kSegRec ints whose kSegTree words hold the draft trees). sc.attn receives the o_proj input.
QsaEvents qsa_attention(sycl::queue &q, const QsaShape &s, int rows, const QsaCache &c, const int32_t *rec, int stride, int seg_rows,
                        const QsaScratch &sc, int ldy, int tpw, bool tree = false);

}  // namespace xenithium::kernels::xrv
