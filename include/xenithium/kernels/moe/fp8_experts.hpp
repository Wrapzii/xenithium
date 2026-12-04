// Xenithium · FP8 E4M3 routed experts with 128 x 128 block scales (the Qwen4 FP8 checkpoint): the per-card blob under
// expert TP, its packer from the checkpoint tensors, and the dequantisation for the host reference. Host-only (no SYCL):
// the loader, the tests and the device kernels (moe_fp8.hpp) share these definitions.
//
// Checkpoint: gate / up weight F8_E4M3 [inter][hidden], down [hidden][inter], each with weight_scale_inv F32
// [rows / 128][cols / 128]; value = e4m3(code) x scale[row / 128][col / 128].
//
// Card c of `cards` holds its inter_c = inter / cards intermediate columns of every expert (gate / up rows
// [c inter_c, (c + 1) inter_c), down's k range the same); inter_c must be a multiple of 128, so no scale block straddles
// two cards. One card's blob:
//   gate|up codes   e4m3 [hidden / 128][2 inter_c / 16][2048]: tile t < inter_c / 16 holds gate columns c inter_c + 16 t ..,
//                   tile inter_c / 16 + t the same up columns
//   down codes      e4m3 [inter_c / 128][hidden / 16][2048]: k group g = intermediate rows c inter_c + 128 g ..
//   gate|up scales  f32 [hidden / 128][2 inter_c / 128]: (k group g, column block b) = weight_scale_inv[c inter_c / 128 + b][g],
//                   the gate blocks, then the up blocks
//   down scales     f32 [inter_c / 128][hidden / 128]: (k group g, column block b) = weight_scale_inv[b][c inter_c / 128 + g]
// A (128-k group, 16-column tile) block is 8 DPAS calls of 16 k x 16 columns; element (kin, lane) of call j sits at byte
// j * 256 + (kin / 2) * 32 + lane * 2 + (kin & 1) (pack_dense_i8's order): the bf16 VNNI B operand once fp8t::widen has
// widened the bytes. stride = bytes rounded up to 1 KiB (every block stays 1024-aligned).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace xenithium::kernels {

inline constexpr int kFp8Block = 128;       // weight_block_size, both dimensions
inline constexpr int kFp8TileBytes = 2048;  // one (128-k group, 16-column tile) block

struct Fp8ExpertLayout {
  int hidden = 0, inter = 0, cards = 1, inter_c = 0;
  size_t gu_codes = 0, dn_codes = 0, gu_scales = 0, dn_scales = 0;  // section offsets
  size_t bytes = 0, stride = 0;
};
// Throws unless hidden and inter / cards are multiples of 128.
Fp8ExpertLayout fp8_expert_layout(int hidden, int inter, int cards);

// One expert's checkpoint tensors (row-major, as stored).
struct Fp8ExpertSrc {
  const uint8_t *gate = nullptr, *up = nullptr;  // [inter][hidden]
  const uint8_t *down = nullptr;                 // [hidden][inter]
  const float *gate_s = nullptr, *up_s = nullptr;  // [inter / 128][hidden / 128]
  const float *down_s = nullptr;                   // [hidden / 128][inter / 128]
};

// Card `card`'s blob of one expert into out (lay.stride bytes; the padding zeroed).
void fp8_pack_expert(const Fp8ExpertLayout &lay, const Fp8ExpertSrc &src, int card, uint8_t *out);

// The dequantised expert for the host reference (MoeRefExpert's orientation): gate, up [hidden][inter] (k-major), down
// [inter][hidden]; each value e4m3_value(code) x scale in float.
void fp8_dequant_expert(int hidden, int inter, const Fp8ExpertSrc &src, std::vector<float> &gate, std::vector<float> &up, std::vector<float> &down);

}  // namespace xenithium::kernels
