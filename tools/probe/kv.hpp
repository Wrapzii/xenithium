// Probe helper: the KV dtype a probe command runs. --kv-bytes 2 = bf16, 1 = int8; with --kv-v4 1 qwen38's
// QSA model35 / gqa35) 1 = int8 K + int4 V; --kv-v4 2 the same with V rotated (int8-v4h, qwen35 models only).
// The qwen38 commands (model, seqs) take probe_kv38: --kv-v4 2 = int8-v4h, 3 = k4v4 (the server's --kv names).
#pragma once

#include "xenithium/kernels/attention/qsa.hpp"

extern int g_kv_v4;  // --kv-v4 0|1|2|3 (flags.cpp)

inline xenithium::kernels::QsaKv probe_kv(int kv_bytes) {
  using xenithium::kernels::QsaKv;
  return kv_bytes == 2 ? QsaKv::bf16 : g_kv_v4 ? QsaKv::i8v4 : QsaKv::i8;
}
inline xenithium::kernels::QsaKv probe_kv38(int kv_bytes) {
  using xenithium::kernels::QsaKv;
  if (kv_bytes == 2) return QsaKv::bf16;
  return g_kv_v4 == 3 ? QsaKv::k4v4 : g_kv_v4 == 2 ? QsaKv::i8v4h : g_kv_v4 ? QsaKv::i8v4 : QsaKv::i8;
}
inline bool probe_kv_vrot(int kv_bytes) { return kv_bytes == 1 && g_kv_v4 == 2; }  // qwen35 ModelOptions::kv_vrot
inline const char *probe_kv_name(xenithium::kernels::QsaKv kv) {
  using xenithium::kernels::QsaKv;
  return kv == QsaKv::i8 ? "int8" : kv == QsaKv::i8v4 ? "int8-v4" : kv == QsaKv::i8v4h ? "int8-v4h" : kv == QsaKv::k4v4 ? "k4v4" : "bf16";
}
