// Xenithium · the QSA prefill attention on integer XMX (int8-v4 / int8-v4h / k4v4 KV, 8 q heads per kv head: Qwen4 on
// one or two cards).
// qsa.cpp's attn_tpw routes the prefill's tiling (kQsaPfTiles per work-group, no tree, no split by tokens) here; the
// decode keeps its own instance and bits. Same partials as attn<KV, 8, kQsaPfTiles> (sc.part: o, max, sum per
// (row, kv head, tile group, q head)), so merge_kv folds them unchanged.
#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/qsa.hpp"

namespace xenithium::kernels {

// Whether the integer path takes this call (XEN_QSA_PF_XMX=1; else the SIMD kernel: an A/B switch).
bool qsa_pf_xmx_on();

// rows: the batch's rows; hkv: kv heads on this card; aq: q heads on this card (q rows' stride); rec / rstride /
// seg_rows: the rows' positions and slots (rows.hpp seg_row); q: [rows][aq][256] (rotated, as the K codes);
// sel / sel_n: the rows' selected blocks; part: the partials (qsa.hpp QsaScratch::part).
sycl::event qsa_attn_pf_xmx(sycl::queue &q, QsaKv kv, int rows, int hkv, int aq, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                            const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, float *part);

}  // namespace xenithium::kernels
