// Xenithium · qsa_pf2.cpp's kernels in the 256-GRF device library (XEN_QSA_PF_GRF=256): at 128 GRF phase A's K rows
// spill (640-1,472 scratch bytes a thread); here they fit, at half the threads per EU. Its own kernel names
// (namespace pf2_xl) and entry point (qsa_attn_pf2_xl); the same arithmetic and bits.
#define XEN_QSA_PF2_XL 1
#include "attention/qsa_pf2.cpp"
