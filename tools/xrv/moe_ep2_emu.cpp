// XRV CPU study: EP2 for Qwen4's prefill MoE (each card computes whole experts) against the fused kernel on expert TP
// (each card half of every expert), per 4,096-row chunk. Placements, per layer:
//   static-id      experts 0..127 on card 0, the rest on card 1;
//   static-greedy  by calibration counts (the other chunks' mean; synthetic: the expected popularity), 128 per card;
//   hot-R          static-greedy for all but the R hottest experts, which sit on both cards (R x 1.5 MB x layers more
//                  VRAM per card) and go to the lighter card per chunk, by this chunk's counts (greedy, descending);
//   dynamic        every expert on both cards (+7.7 GB per card), greedy per chunk.
// Each (chunk, layer) costs the slower card. A card's time is an estimate (the fused kernel's tile model, as
// moe_fused_emu): 64-row tiles, a tile = max(weights, DPAS) with 40 work-groups in flight; expert TP: 768 KB per tile at
// 10.2 us, 5.1 us per 8-row block; EP: 1.5 MB, 20.5 us and 10.2 us (twice the columns). The DRAM side per card: the used
// experts' weights + the bf16 y written and read back (+ the fp32 partial), at 456 GB/s. Per layer max(DPAS, DRAM),
// summed over the layers: ms per chunk for the MoE's routed part on the slower card.
// Routing: --trace F, a probe --pf-route-trace dump (XLA1: per call per layer xa, xm bf16 [m][hidden], ids int32
// [m][topk]; only ids are read), or synthetic: per layer a Zipf popularity (S 1, A 20) over a random order, and per
// chunk a log-normal drift (sigma --drift) of each expert's weight.
// --place-out F [--place-hot R (16)]: also writes the EP2 placement file (qwen38 EpPlace, ModelOptions::moe_ep_place) from
// every call's counts per layer (synthetic: the popularity): the R hottest replicated (their primaries split R / 2 per
// card, greedy by rows), the rest static greedy by rows with 128 - R / 2 per card; card c's ids [128 c, 128 c + 128) are
// its experts in ascending checkpoint id. A replica costs a blob on the other card: R / 2 x 1.5 MB x layers per card.
// xenithium-xrv-moe-ep2-emu [--trace F] [--chunks N (8)] [--layers N (40)] [--drift S (0.7)] [--seed N] [--place-out F] [--place-hot R]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

#include "xrv_host.hpp"

using namespace xrvh;

namespace {
constexpr int kE = 256, kK = 8, kH = 2048, kSlots = 40;
constexpr double kTpW = 10.24, kTpRb = 5.12, kEpW = 20.48, kEpRb = 10.24;  // us per tile (weights), per 8-row block
constexpr double kTpBlobMB = 0.768, kEpBlobMB = 1.536, kBw = 456.0;          // MB, MB per ms (456 GB/s)

int seek_cur(std::FILE *f, int64_t off) {
#ifdef _WIN32
  return _fseeki64(f, off, SEEK_CUR);
#else
  return fseeko(f, off, SEEK_CUR);
#endif
}
// counts[chunk][layer][expert]
using Counts = std::vector<std::vector<std::vector<int>>>;

bool read_trace(const std::string &path, Counts &out, int &rows) {
  std::FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  uint32_t magic = 0;
  int32_t hdr[4];
  uint64_t st = 0;
  if (std::fread(&magic, 4, 1, f) != 1 || magic != 0x31414C58u || std::fread(hdr, 4, 4, f) != 4 || std::fread(&st, 8, 1, f) != 1) return std::fclose(f), false;
  const int L = hdr[0], E = hdr[1], K = hdr[2], H = hdr[3];
  if (E != kE || K != kK) return std::fclose(f), false;
  int32_t rec[4];
  while (std::fread(rec, 4, 4, f) == 4) {
    const int m = rec[3];
    rows = std::max(rows, m);
    std::vector<std::vector<int>> c(L, std::vector<int>(kE, 0));
    std::vector<int32_t> ids(static_cast<size_t>(m) * K);
    for (int l = 0; l < L; ++l) {
      if (seek_cur(f, static_cast<int64_t>(m) * H * 2 * 2)) return std::fclose(f), false;
      if (std::fread(ids.data(), 4, ids.size(), f) != ids.size()) return std::fclose(f), false;
      for (int32_t id : ids)
        if (id >= 0 && id < kE) ++c[l][id];
    }
    out.push_back(c);
  }
  std::fclose(f);
  return !out.empty();
}

// the time model of one card's experts (counts n_e, the ones it computes): ms of DPAS-bound tiles, ms of DRAM
struct CardTime {
  double dpas, dram;
};
CardTime card_time(const std::vector<int> &n, const std::vector<char> &mine, bool ep, double part_mb) {
  double work = 0, wmb = 0, assigns = 0;
  for (int e = 0; e < kE; ++e) {
    if (!mine[e] || !n[e]) continue;
    const int full = n[e] / 64, rem = n[e] % 64;
    const double W = ep ? kEpW : kTpW, Rb = ep ? kEpRb : kTpRb;
    work += full * std::max(W, Rb * 8) + (rem ? std::max(W, Rb * ((rem + 7) / 8)) : 0.0);
    wmb += ep ? kEpBlobMB : kTpBlobMB;
    assigns += n[e];
  }
  const double ymb = 2.0 * assigns * kH * 2 / 1e6;  // bf16 y written, read back by combine
  return {work / 1000 / kSlots, (wmb + ymb + part_mb) / kBw};
}

}  // namespace

int main(int argc, char **argv) {
  std::string trace;
  int chunks = 8, layers = 40;
  double drift = 0.7;
  uint64_t seed = 31;
  std::string place_out;
  int place_hot = 16;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--trace") trace = v;
    else if (a == "--chunks") chunks = std::atoi(v.c_str());
    else if (a == "--layers") layers = std::atoi(v.c_str());
    else if (a == "--drift") drift = std::atof(v.c_str());
    else if (a == "--seed") seed = std::strtoull(v.c_str(), nullptr, 10);
    else if (a == "--place-out") place_out = v;
    else if (a == "--place-hot") place_hot = std::atoi(v.c_str());
    else {
      std::fprintf(stderr, "usage: xenithium-xrv-moe-ep2-emu [--trace F] [--chunks N] [--layers N] [--drift S] [--seed N] [--place-out F] [--place-hot R]\n");
      return 2;
    }
  }
  Counts C;
  int rows = 4096;
  std::vector<std::vector<double>> pop;  // synthetic: the expected popularity per layer (the calibration)
  if (!trace.empty()) {
    rows = 0;
    if (!read_trace(trace, C, rows)) {
      std::fprintf(stderr, "cannot read the XLA1 trace %s\n", trace.c_str());
      return 1;
    }
    layers = static_cast<int>(C[0].size());
    chunks = static_cast<int>(C.size());
    std::printf("routing: %s, %d prefill calls of up to %d rows, %d layers\n", trace.c_str(), chunks, rows, layers);
  } else {
    Rng g(seed);
    pop.assign(layers, std::vector<double>(kE));
    for (int l = 0; l < layers; ++l) {
      std::vector<int> perm(kE);
      std::iota(perm.begin(), perm.end(), 0);
      for (int i = kE - 1; i > 0; --i) std::swap(perm[i], perm[g.next() % (i + 1)]);
      for (int r = 0; r < kE; ++r) pop[l][perm[r]] = std::pow(r + 1 + 20.0, -1.0);
    }
    C.assign(chunks, std::vector<std::vector<int>>(layers, std::vector<int>(kE, 0)));
    std::vector<std::pair<double, int>> key(kE);
    for (int c = 0; c < chunks; ++c)
      for (int l = 0; l < layers; ++l) {
        std::vector<double> lw(kE);
        for (int e = 0; e < kE; ++e) lw[e] = std::log(pop[l][e]) + drift * g.gauss();
        for (int r = 0; r < rows; ++r) {
          for (int e = 0; e < kE; ++e) key[e] = {lw[e] - std::log(-std::log(std::max(g.uni(), 1e-300))), e};
          std::partial_sort(key.begin(), key.begin() + kK, key.end(), std::greater<>());
          for (int j = 0; j < kK; ++j) ++C[c][l][key[j].second];
        }
      }
    std::printf("routing: synthetic, %d chunks of %d rows, %d layers, Zipf S 1 A 20 per layer, chunk drift sigma %.2f\n", chunks, rows, layers, drift);
  }
  // calibration counts per (chunk, layer): the other chunks' mean (leave one out), or the synthetic popularity
  auto calib = [&](int c, int l) {
    std::vector<double> v(kE, 0.0);
    if (!pop.empty()) {
      for (int e = 0; e < kE; ++e) v[e] = pop[l][e];
      return v;
    }
    for (int o = 0; o < chunks; ++o)
      if (o != c || chunks == 1)
        for (int e = 0; e < kE; ++e) v[e] += C[o][l][e];
    return v;
  };
  const double part_mb = static_cast<double>(rows) * kH * 4 / 1e6;
  struct Acc {
    double ms = 0, worst = 0, sum_imb = 0;
    int n = 0;
  };
  const int Rs[] = {0, 16, 32, 64};
  const char *names[] = {"expert TP (fused, today's layout)", "EP2 static-id", "EP2 static-greedy", "EP2 hot-16", "EP2 hot-32", "EP2 hot-64", "EP2 dynamic (all on both)"};
  Acc acc[7];
  for (int c = 0; c < chunks; ++c)
    for (int l = 0; l < layers; ++l) {
      const std::vector<int> &n = C[c][l];
      // expert TP: both cards compute every expert's half; the slower = either
      const std::vector<char> all(kE, 1);
      const CardTime tp = card_time(n, all, false, part_mb);
      const double t_tp = std::max(tp.dpas, tp.dram);
      acc[0].ms += t_tp;
      ++acc[0].n;
      const std::vector<double> cal = calib(c, l);
      std::vector<int> ord(kE);
      std::iota(ord.begin(), ord.end(), 0);
      std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return cal[a] > cal[b]; });
      auto evaluate = [&](int slot, const std::vector<char> &on0) {
        std::vector<char> on1(kE);
        for (int e = 0; e < kE; ++e) on1[e] = !on0[e];
        const CardTime a = card_time(n, on0, true, part_mb), b = card_time(n, on1, true, part_mb);
        const double ta = std::max(a.dpas, a.dram), tb = std::max(b.dpas, b.dram);
        long na = 0, nb = 0;
        for (int e = 0; e < kE; ++e) (on0[e] ? na : nb) += n[e];
        const double imb = std::max(na, nb) / (0.5 * (na + nb));
        Acc &x = acc[slot];
        x.ms += std::max(ta, tb), x.worst = std::max(x.worst, imb), x.sum_imb += imb, ++x.n;
      };
      // static-id
      {
        std::vector<char> on0(kE, 0);
        for (int e = 0; e < kE / 2; ++e) on0[e] = 1;
        evaluate(1, on0);
      }
      // static-greedy (128 per card) and hot-R: the R hottest by calibration float per chunk
      for (int ri = 0; ri < 4; ++ri) {
        const int R = Rs[ri];
        std::vector<char> on0(kE, 0), hot(kE, 0);
        for (int i = 0; i < R; ++i) hot[ord[i]] = 1;
        double la = 0, lb = 0;
        int ca = 0, cb = 0;
        for (int e : ord) {  // the static part by calibration, half the static experts each
          if (hot[e]) continue;
          const bool to_a = (la <= lb && ca < (kE - R) / 2) || cb >= (kE - R) / 2;
          (to_a ? la : lb) += cal[e];
          (to_a ? ca : cb) += 1;
          on0[e] = to_a;
        }
        // this chunk's loads of the static part, then the hot experts to the lighter card, heaviest first
        double xa = 0, xb = 0;
        for (int e = 0; e < kE; ++e)
          if (!hot[e]) (on0[e] ? xa : xb) += n[e];
        std::vector<int> h;
        for (int e = 0; e < kE; ++e)
          if (hot[e]) h.push_back(e);
        std::stable_sort(h.begin(), h.end(), [&](int a, int b) { return n[a] > n[b]; });
        for (int e : h) {
          const bool to_a = xa <= xb;
          (to_a ? xa : xb) += n[e];
          on0[e] = to_a;
        }
        evaluate(2 + ri, on0);
      }
      // dynamic: every expert to the lighter card by this chunk's counts
      {
        std::vector<int> o(kE);
        std::iota(o.begin(), o.end(), 0);
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return n[a] > n[b]; });
        std::vector<char> on0(kE, 0);
        double xa = 0, xb = 0;
        for (int e : o) {
          const bool to_a = xa <= xb;
          (to_a ? xa : xb) += n[e];
          on0[e] = to_a;
        }
        evaluate(6, on0);
      }
    }
  if (!place_out.empty()) {  // the placement file (EpPlace): from every call's counts (synthetic: the popularity)
    const int R = place_hot;
    if (R < 0 || R % 2 || R > kE / 2) {
      std::fprintf(stderr, "--place-hot: an even count up to %d\n", kE / 2);
      return 2;
    }
    std::FILE *f = std::fopen(place_out.c_str(), "wb");
    if (!f) {
      std::fprintf(stderr, "cannot write %s\n", place_out.c_str());
      return 1;
    }
    const uint32_t magic = 0x31504558u;  // 'XEP1'
    const int32_t hdr[2] = {layers, kE};
    bool ok = std::fwrite(&magic, 4, 1, f) == 1 && std::fwrite(hdr, 4, 2, f) == 2;
    double worst = 0, sum = 0;
    for (int l = 0; l < layers && ok; ++l) {
      std::vector<double> cnt(kE, 0.0);
      if (!pop.empty()) cnt = pop[l];
      else
        for (int c = 0; c < chunks; ++c)
          for (int e = 0; e < kE; ++e) cnt[e] += C[c][l][e];
      std::vector<int> ord(kE);
      std::iota(ord.begin(), ord.end(), 0);
      std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return cnt[x] > cnt[y]; });
      std::vector<int> card(kE, 0);
      std::vector<bool> hot(kE, false);
      double ld[2] = {0, 0};
      int n[2] = {0, 0}, nh[2] = {0, 0};
      for (int i = 0; i < kE; ++i) {  // the hot primaries R / 2 per card, the rest (kE - R) / 2 per card, greedy by rows
        const int e = ord[i];
        hot[e] = i < R;
        int *nn = hot[e] ? nh : n;
        const int cap = hot[e] ? R / 2 : (kE - R) / 2;
        const int to = nn[1] >= cap ? 0 : nn[0] >= cap ? 1 : ld[0] <= ld[1] ? 0 : 1;
        card[e] = to, ++nn[to];
        if (!hot[e]) ld[to] += cnt[e];
      }
      // the static loads' balance (every expert on its primary: decode, and prefill without the replicas)
      double s0 = 0, s1 = 0;
      for (int e = 0; e < kE; ++e) (card[e] ? s1 : s0) += cnt[e];
      const double imb = 2 * std::max(s0, s1) / std::max(1e-9, s0 + s1);
      worst = std::max(worst, imb), sum += imb;
      std::vector<int16_t> perm;
      std::vector<int8_t> pl;
      for (int c = 0; c < 2; ++c)
        for (int e = 0; e < kE; ++e)
          if (card[e] == c) perm.push_back(static_cast<int16_t>(e)), pl.push_back(static_cast<int8_t>(hot[e] ? 2 : c));
      ok = perm.size() == static_cast<size_t>(kE) && std::fwrite(perm.data(), 2, kE, f) == static_cast<size_t>(kE) && std::fwrite(pl.data(), 1, kE, f) == static_cast<size_t>(kE);
    }
    ok = std::fclose(f) == 0 && ok;
    std::printf("placement %s: %d layers, the %d hottest replicated (+%.2f GB VRAM per card); rows per card by the counts, every expert on its primary: "
                "max / mean mean %.3f, worst %.3f %s\n",
                place_out.c_str(), layers, R, R / 2 * kEpBlobMB * layers / 1000, sum / layers, worst, ok ? "ok" : "WRITE FAILED");
    if (!ok) return 1;
  }
  std::printf("per chunk (%d layers), the routed experts on the slower card, max(DPAS, DRAM) per layer (estimates):\n", layers);
  for (int i = 0; i < 7; ++i) {
    std::printf("  %-36s %7.2f ms per chunk", names[i], acc[i].ms / chunks);
    if (i > 0) std::printf("   assignments max / mean: mean %.3f, worst %.3f", acc[i].sum_imb / acc[i].n, acc[i].worst);
    if (i >= 3 && i <= 5) std::printf("   (+%.2f GB VRAM per card)", Rs[i - 2] / 2 * kEpBlobMB * layers / 1000);  // (R / 2 replicas per card)
    if (i == 6) std::printf("   (+%.2f GB VRAM per card)", kE / 2 * kEpBlobMB * layers / 1000);
    std::printf("\n");
  }
  return 0;
}
