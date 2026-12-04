// Xenithium · FP8 routed experts: the per-card blob layout, its packer and the host dequantisation (fp8_experts.hpp).
#include "xenithium/kernels/moe/fp8_experts.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {

namespace {
constexpr int kW = 16;  // columns per tile
// Byte of (kin, lane) inside a 2048-byte block, k = 16 j + kin.
inline size_t in_block(int kk, int lane) {
  const int j = kk / 16, kin = kk % 16;
  return static_cast<size_t>(j) * 256 + static_cast<size_t>(kin / 2) * 32 + static_cast<size_t>(lane) * 2 + static_cast<size_t>(kin & 1);
}
}  // namespace

Fp8ExpertLayout fp8_expert_layout(int hidden, int inter, int cards) {
  if (cards < 1 || inter % cards || hidden % kFp8Block || (inter / cards) % kFp8Block)
    throw std::invalid_argument("fp8_expert_layout: hidden and inter / cards must be multiples of 128 (hidden " + std::to_string(hidden) + ", inter " +
                                std::to_string(inter) + ", cards " + std::to_string(cards) + ")");
  Fp8ExpertLayout l;
  l.hidden = hidden, l.inter = inter, l.cards = cards, l.inter_c = inter / cards;
  const size_t H = static_cast<size_t>(hidden), IC = static_cast<size_t>(l.inter_c);
  l.gu_codes = 0;
  l.dn_codes = H * 2 * IC;
  l.gu_scales = l.dn_codes + IC * H;
  l.dn_scales = l.gu_scales + (H / kFp8Block) * 2 * (IC / kFp8Block) * 4;
  l.bytes = l.dn_scales + (IC / kFp8Block) * (H / kFp8Block) * 4;
  l.stride = (l.bytes + 1023) / 1024 * 1024;
  return l;
}

void fp8_pack_expert(const Fp8ExpertLayout &lay, const Fp8ExpertSrc &src, int card, uint8_t *out) {
  if (card < 0 || card >= lay.cards) throw std::invalid_argument("fp8_pack_expert: card");
  const int H = lay.hidden, I = lay.inter, IC = lay.inter_c, TI = IC / kW, T = H / kW, HB = H / kFp8Block, IB = I / kFp8Block,
            CB = IC / kFp8Block, c0 = card * IC;
  // gate|up: tile t (proj p) lane l = checkpoint row c0 + 16 t + l; its k = hidden.
  for (int p = 0; p < 2; ++p) {
    const uint8_t *w = p == 0 ? src.gate : src.up;
    for (int t = 0; t < TI; ++t)
      for (int lane = 0; lane < kW; ++lane) {
        const uint8_t *row = w + static_cast<size_t>(c0 + t * kW + lane) * H;
        for (int g = 0; g < HB; ++g) {
          uint8_t *blk = out + lay.gu_codes + (static_cast<size_t>(g) * 2 * TI + static_cast<size_t>(p) * TI + t) * kFp8TileBytes;
          for (int kk = 0; kk < kFp8Block; ++kk) blk[in_block(kk, lane)] = row[g * kFp8Block + kk];
        }
      }
  }
  // down: tile t lane l = output column 16 t + l (checkpoint row); k = this card's intermediate columns.
  for (int t = 0; t < T; ++t)
    for (int lane = 0; lane < kW; ++lane) {
      const uint8_t *row = src.down + static_cast<size_t>(t * kW + lane) * I + c0;
      for (int g = 0; g < CB; ++g) {
        uint8_t *blk = out + lay.dn_codes + (static_cast<size_t>(g) * T + t) * kFp8TileBytes;
        for (int kk = 0; kk < kFp8Block; ++kk) blk[in_block(kk, lane)] = row[g * kFp8Block + kk];
      }
    }
  auto *gs = reinterpret_cast<float *>(out + lay.gu_scales);
  for (int g = 0; g < HB; ++g)
    for (int b = 0; b < CB; ++b) {
      gs[static_cast<size_t>(g) * 2 * CB + b] = src.gate_s[static_cast<size_t>(card * CB + b) * HB + g];
      gs[static_cast<size_t>(g) * 2 * CB + CB + b] = src.up_s[static_cast<size_t>(card * CB + b) * HB + g];
    }
  auto *ds = reinterpret_cast<float *>(out + lay.dn_scales);
  for (int g = 0; g < CB; ++g)
    for (int b = 0; b < HB; ++b) ds[static_cast<size_t>(g) * HB + b] = src.down_s[static_cast<size_t>(b) * IB + card * CB + g];
  if (lay.stride > lay.bytes) std::memset(out + lay.bytes, 0, lay.stride - lay.bytes);
}

void fp8_dequant_expert(int hidden, int inter, const Fp8ExpertSrc &src, std::vector<float> &gate, std::vector<float> &up, std::vector<float> &down) {
  if (hidden % kFp8Block || inter % kFp8Block) throw std::invalid_argument("fp8_dequant_expert: dims must be multiples of 128");
  float lut[256];
  for (int c = 0; c < 256; ++c) lut[c] = e4m3_value(static_cast<uint8_t>(c));
  const int H = hidden, I = inter, HB = H / kFp8Block, IB = I / kFp8Block;
  gate.assign(static_cast<size_t>(H) * I, 0.f);
  up.assign(gate.size(), 0.f);
  down.assign(gate.size(), 0.f);
  for (int n = 0; n < I; ++n)
    for (int kk = 0; kk < H; ++kk) {
      const size_t at = static_cast<size_t>(n) * H + kk, sb = static_cast<size_t>(n / kFp8Block) * HB + kk / kFp8Block;
      gate[static_cast<size_t>(kk) * I + n] = lut[src.gate[at]] * src.gate_s[sb];
      up[static_cast<size_t>(kk) * I + n] = lut[src.up[at]] * src.up_s[sb];
    }
  for (int n = 0; n < H; ++n)
    for (int kk = 0; kk < I; ++kk)
      down[static_cast<size_t>(kk) * H + n] = lut[src.down[static_cast<size_t>(n) * I + kk]] * src.down_s[static_cast<size_t>(n / kFp8Block) * IB + kk / kFp8Block];
}

}  // namespace xenithium::kernels
