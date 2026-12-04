// XRV CPU study: can the prefill MoE's combine consume the fused kernel's expert outputs without the bf16 y round trip
// (128 MB written by down and read back by combine per layer per card at a 4,096-row chunk)? Qwen4's TP2 shape (hidden
// 2048, 256 experts, top 8), Zipf routing, the fused kernel's 64-row tile list (longest first).
//
// 1. Numerics of each way to sum a row's 8 weighted expert outputs, on synthetic bf16 y (row scales spread over 1e-4..1e2):
//    a. today's combine: ascending expert, acc = fma(y, w, acc) in fp32 (the reference for bits);
//    b. fp32 atomics into the card partial in tile order: the sum's order follows the tile schedule, so the bits move
//       between schedules (run to run on the device);
//    c. int64 fixed-point atomics (value x 2^F, rounded once per contribution): integer adds are associative, so every
//       order gives the same bits; then one conversion to fp32. Checked: three orders, identical; error against float64
//       next to (a)'s; the range left before overflow.
// 2. DRAM bytes per layer per card from an L2 model (an estimate): 18 MB, 64-byte lines, LRU, write-back; 40 tiles in
//    flight, interleaved row by row; each tile streams its expert's 768 KB of weights first. Ways: today's y (bf16 per
//    assignment, streaming writes, read back by combine), fp32 atomics into the partial (32 MB), int64 atomics (64 MB),
//    the same at 2,048-row chunks (two passes of the weights), and EP2's half y.
// xenithium-xrv-moe-combine-emu [--rows 4096] [--seed N] [--frac-bits 40]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "xrv_host.hpp"

using namespace xrvh;

namespace {

constexpr int kH = 2048, kE = 256, kK = 8;

std::vector<int> zipf_ids(int m, double S, double A, Rng &g) {
  std::vector<int> perm(kE);
  std::iota(perm.begin(), perm.end(), 0);
  for (int i = kE - 1; i > 0; --i) std::swap(perm[i], perm[g.next() % (i + 1)]);
  std::vector<double> lw(kE);
  for (int r = 0; r < kE; ++r) lw[perm[r]] = -S * std::log(r + 1 + A);
  std::vector<int> ids(static_cast<size_t>(m) * kK);
  std::vector<std::pair<double, int>> key(kE);
  for (int r = 0; r < m; ++r) {
    for (int e = 0; e < kE; ++e) key[e] = {lw[e] - std::log(-std::log(std::max(g.uni(), 1e-300))), e};
    std::partial_sort(key.begin(), key.begin() + kK, key.end(), std::greater<>());
    for (int j = 0; j < kK; ++j) ids[static_cast<size_t>(r) * kK + j] = key[j].second;
  }
  return ids;
}
struct Tile {
  int e, p0, n;
};
// group(): the list by expert (rows ascending inside an expert here), the 64-row tiles longest first
void tiles_lpt(const std::vector<int> &ids, int RT, std::vector<int> &row, std::vector<Tile> &t, bool lpt = true) {
  std::vector<int> cnt(kE, 0), off(kE, 0), cur(kE, 0);
  for (int id : ids) ++cnt[id];
  for (int e = 1; e < kE; ++e) off[e] = off[e - 1] + cnt[e - 1];
  row.assign(ids.size(), 0);
  for (size_t a = 0; a < ids.size(); ++a) row[off[ids[a]] + cur[ids[a]]++] = static_cast<int>(a / kK);
  t.clear();
  for (int e = 0; e < kE; ++e)
    for (int j = 0; j < (lpt ? cnt[e] / RT : (cnt[e] + RT - 1) / RT); ++j) t.push_back({e, off[e] + j * RT, std::min(RT, cnt[e] - j * RT)});
  if (!lpt) return;
  std::vector<Tile> part;
  for (int e = 0; e < kE; ++e)
    if (cnt[e] % RT) part.push_back({e, off[e] + cnt[e] / RT * RT, cnt[e] % RT});
  std::stable_sort(part.begin(), part.end(), [](const Tile &a, const Tile &b) { return a.n > b.n; });
  t.insert(t.end(), part.begin(), part.end());
}

// ---- L2 model ----
struct L2 {
  size_t cap;
  std::list<uint64_t> lru;
  std::unordered_map<uint64_t, std::pair<std::list<uint64_t>::iterator, bool>> map;  // line -> (lru pos, dirty)
  double rd = 0, wr = 0;
  explicit L2(size_t bytes) : cap(bytes / 64) { map.reserve(cap * 2); }
  void touch(uint64_t line, bool write, bool alloc_read) {
    auto it = map.find(line);
    if (it != map.end()) {
      lru.splice(lru.begin(), lru, it->second.first);
      it->second.second |= write;
      return;
    }
    if (alloc_read) rd += 64;
    lru.push_front(line);
    map[line] = {lru.begin(), write};
    if (map.size() > cap) {
      const uint64_t v = lru.back();
      auto vi = map.find(v);
      if (vi->second.second) wr += 64;
      map.erase(vi);
      lru.pop_back();
    }
  }
  void flush() {
    for (auto &kv : map)
      if (kv.second.second) wr += 64;
  }
};
constexpr uint64_t kWeightBase = 1ull << 40, kAccBase = 2ull << 40;

// DRAM bytes of one way. elem: the partial's bytes per element (0 = today's y, streamed and read back); rows chunk.
struct Traffic {
  double weights, acc_rd, acc_wr, y, total;
};
Traffic model(const std::vector<int> &ids, int m, int elem, int slots, int part_rows, int RT = 64, bool lpt = true) {
  // part_rows < m: the chunk in passes of part_rows tokens (each pass its own tiles; the weights again)
  Traffic T{0, 0, 0, 0, 0};
  for (int r0 = 0; r0 < m; r0 += part_rows) {
    const int mm = std::min(part_rows, m - r0);
    std::vector<int> sub(ids.begin() + static_cast<size_t>(r0) * kK, ids.begin() + static_cast<size_t>(r0 + mm) * kK);
    std::vector<int> row;
    std::vector<Tile> tl;
    tiles_lpt(sub, RT, row, tl, lpt);
    L2 c(18u << 20);
    double wbytes = 0;
    // round robin over `slots` tiles in flight, row by row
    struct Act {
      size_t t;
      int r;
    };
    std::vector<Act> act;
    size_t next = 0;
    auto start = [&](size_t ti) {
      const Tile &x = tl[ti];
      for (uint64_t l = 0; l < 768 * 1024 / 64; ++l) {  // the expert's card half: 768 KB
        const double before = c.rd;
        c.touch(kWeightBase + static_cast<uint64_t>(x.e) * 16384 + l, false, true);
        wbytes += c.rd - before;
      }
      act.push_back({ti, 0});
    };
    while (next < tl.size() && static_cast<int>(act.size()) < slots) start(next++);
    while (!act.empty()) {
      for (size_t i = 0; i < act.size();) {
        Act &a = act[i];
        const Tile &x = tl[a.t];
        const int tok = row[x.p0 + a.r];
        if (elem > 0) {
          const uint64_t lines = static_cast<uint64_t>(kH) * elem / 64;
          for (uint64_t l = 0; l < lines; ++l) c.touch(kAccBase + static_cast<uint64_t>(r0 + tok) * lines + l, true, true);
        }
        if (++a.r >= x.n) {
          act.erase(act.begin() + static_cast<long>(i));
          if (next < tl.size()) start(next++);
        } else {
          ++i;
        }
      }
    }
    c.flush();
    T.weights += wbytes;
    T.acc_rd += c.rd - wbytes;
    T.acc_wr += c.wr;
  }
  if (elem == 0) T.y = 2.0 * ids.size() * kH * 2 + static_cast<double>(m) * kH * 4;  // y written + read back, the fp32 partial written
  T.total = T.weights + T.acc_rd + T.acc_wr + T.y;
  return T;
}

}  // namespace

int main(int argc, char **argv) {
  int m = 4096, F = 40;
  uint64_t seed = 21;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--rows") m = std::atoi(argv[i + 1]);
    else if (a == "--seed") seed = std::strtoull(argv[i + 1], nullptr, 10);
    else if (a == "--frac-bits") F = std::atoi(argv[i + 1]);
    else {
      std::fprintf(stderr, "usage: xenithium-xrv-moe-combine-emu [--rows N] [--seed N] [--frac-bits F]\n");
      return 2;
    }
  }
  Rng g(seed);
  const std::vector<int> ids = zipf_ids(m, 1.0, 20, g);
  std::vector<int> row;
  std::vector<Tile> tl;
  tiles_lpt(ids, 64, row, tl);
  std::printf("%d rows, Zipf S 1 A 20, %zu tiles of <= 64 rows (longest first)\n", m, tl.size());

  // ---- 1. numerics on a sample of rows (every column) ----
  const int R = std::min(m, 256);
  std::vector<float> rowscale(R), w(static_cast<size_t>(R) * kK);
  std::vector<uint16_t> y(static_cast<size_t>(R) * kK * kH);
  for (int r = 0; r < R; ++r) {
    rowscale[r] = static_cast<float>(std::pow(10.0, -4.0 + 6.0 * g.uni()));
    double z = 0;
    for (int j = 0; j < kK; ++j) z += w[static_cast<size_t>(r) * kK + j] = static_cast<float>(std::exp(1.5 * g.gauss()));
    for (int j = 0; j < kK; ++j) w[static_cast<size_t>(r) * kK + j] = static_cast<float>(w[static_cast<size_t>(r) * kK + j] / z);
    for (int j = 0; j < kK; ++j)
      for (int n = 0; n < kH; ++n) y[(static_cast<size_t>(r) * kK + j) * kH + n] = bf16_bits(static_cast<float>(rowscale[r] * g.gauss() * (g.uni() < 0.001 ? 50 : 1)));
  }
  // the row's experts in ascending id = j order here (ids sorted per row below)
  double e_fma = 0, e_fix = 0, e_atom = 0, ref2 = 0, worst_fix_rel_rms = 0;
  size_t flips_atom = 0, flips_fix_orders = 0, fix_vs_fma = 0, n = 0;
  double maxabs = 0;
  const double scale = std::ldexp(1.0, F);
  for (int r = 0; r < R; ++r) {
    std::vector<int> ord1(kK), ord2(kK), ord3(kK);
    std::iota(ord1.begin(), ord1.end(), 0);
    ord2 = ord1, ord3 = ord1;
    for (int i = kK - 1; i > 0; --i) std::swap(ord2[i], ord2[g.next() % (i + 1)]), std::swap(ord3[i], ord3[g.next() % (i + 1)]);
    double rss = 0, rsse = 0;
    for (int c = 0; c < kH; ++c) {
      auto yv = [&](int j) { return bf16_val(y[(static_cast<size_t>(r) * kK + j) * kH + c]); };
      auto wv = [&](int j) { return w[static_cast<size_t>(r) * kK + j]; };
      double exact = 0;
      for (int j = 0; j < kK; ++j) exact += static_cast<double>(yv(j)) * wv(j);
      float fma = 0, at2 = 0;
      for (int j : ord1) fma = std::fma(yv(j), wv(j), fma);
      for (int j : ord2) at2 = std::fma(yv(j), wv(j), at2);  // an atomic add of the product in another order: fp32 add, not fma
      float at2b = 0;
      for (int j : ord2) at2b += yv(j) * wv(j);
      float at3b = 0;
      for (int j : ord3) at3b += yv(j) * wv(j);
      auto fix = [&](const std::vector<int> &o) {
        int64_t acc = 0;
        for (int j : o) acc += static_cast<int64_t>(std::nearbyint(static_cast<double>(yv(j) * wv(j)) * scale));  // the fp32 product, then x 2^F
        return acc;
      };
      const int64_t f1 = fix(ord1), f2 = fix(ord2), f3 = fix(ord3);
      flips_fix_orders += f1 != f2 || f1 != f3;
      const float ff = static_cast<float>(static_cast<double>(f1) / scale);
      fix_vs_fma += u_of(ff) != u_of(fma);
      flips_atom += u_of(at2b) != u_of(at3b);
      e_fma += (fma - exact) * (fma - exact);
      e_fix += (ff - exact) * (ff - exact);
      e_atom += (at2b - exact) * (at2b - exact);
      ref2 += exact * exact;
      rss += exact * exact;
      rsse += (ff - exact) * (ff - exact);
      maxabs = std::max(maxabs, std::fabs(exact));
      ++n;
      (void)at2;
    }
    worst_fix_rel_rms = std::max(worst_fix_rel_rms, std::sqrt(rsse / std::max(rss, 1e-300)));
  }
  std::printf("numerics, %d rows x %d columns (row scales 1e-4 .. 1e2, 0.1 %% of y at 50x):\n", R, kH);
  std::printf("  a. combine (ascending expert, fp32 fma)        rel rms vs float64 %.3e\n", std::sqrt(e_fma / ref2));
  std::printf("  b. fp32 atomic adds, two other orders          rel rms %.3e; %zu / %zu sums differ between the two orders (run-to-run bits)\n", std::sqrt(e_atom / ref2), flips_atom, n);
  std::printf("  c. int64 fixed point, 2^-%d                    rel rms %.3e (worst row %.3e); three orders: %zu sums differ; %zu / %zu differ from (a)'s bits\n", F,
              std::sqrt(e_fix / ref2), worst_fix_rel_rms, flips_fix_orders, fix_vs_fma, n);
  std::printf("     range: |sum| < 2^%d = %.3g before int64 overflows; the largest here %.3g\n", 62 - F, std::ldexp(1.0, 62 - F), maxabs);

  // ---- 2. DRAM bytes per layer per card (L2 model, estimates) ----
  std::printf("DRAM bytes per layer per card (L2 model: 18 MB LRU write-back, 64 B lines, 40 tiles in flight; estimates):\n");
  struct Way {
    const char *name;
    int elem, part_rows, RT = 64;
    bool lpt = true;
  };
  const Way ways[] = {{"y, 64-row tiles by expert (no lpt)", 0, m, 64, false},
                      {"y, 32-row tiles by expert (the block pair's order)", 0, m, 32, false},
                      {"y, 64-row tiles longest first (fused default)", 0, m},
                      {"fp32 atomics into the card partial", 4, m},
                      {"int64 fixed-point atomics", 8, m},
                      {"fp32 atomics, 2,048-row passes", 4, 2048},
                      {"int64 atomics, 2,048-row passes", 8, 2048},
                      {"int64 atomics, 1,024-row passes", 8, 1024}};
  for (const Way &wy : ways) {
    const Traffic T = model(ids, m, wy.elem, 40, wy.part_rows, wy.RT, wy.lpt);
    // the accumulator's clear (a memset before the launch) and, for int64, the pass to the fp32 partial (read 8, write 4)
    const double extra = (wy.elem > 0 ? static_cast<double>(m) * kH * wy.elem : 0) + (wy.elem == 8 ? static_cast<double>(m) * kH * (8 + 4) : 0);
    const double tot = T.total + extra;
    std::printf("  %-50s weights %6.0f MB, partial rd %6.0f wr %6.0f MB, y %6.0f MB%s: %6.0f MB = %.2f ms at 456 GB/s\n", wy.name, T.weights / 1e6, T.acc_rd / 1e6, T.acc_wr / 1e6,
                T.y / 1e6, wy.elem == 8 ? ", + clear + int64 -> fp32 pass" : wy.elem ? ", + clear" : "", tot / 1e6, tot / 456e9 * 1e3);
  }
  // ---- 3. the own-row combine inside the two-card split sum (XEN_MOE_PF_OWNSUM), on 512 rows of the routing ----
  {
    const int M = std::min(m, 512);
    std::vector<int> cnt(kE, 0), off(kE, 0), cur(kE, 0);
    for (size_t a = 0; a < static_cast<size_t>(M) * kK; ++a) ++cnt[ids[a]];
    for (int e = 1; e < kE; ++e) off[e] = off[e - 1] + cnt[e - 1];
    std::vector<int> slot(static_cast<size_t>(M) * kK);
    std::vector<size_t> order(slot.size());
    std::iota(order.begin(), order.end(), 0);
    for (size_t i = order.size() - 1; i > 0; --i) std::swap(order[i], order[g.next() % (i + 1)]);  // the atomics' list order
    for (size_t a : order) slot[a] = off[ids[a]] + cur[ids[a]]++;
    std::vector<float> topw(slot.size()), sy(static_cast<size_t>(M) * kH), sg(M);
    for (int r = 0; r < M; ++r) {
      double z = 0;
      for (int j = 0; j < kK; ++j) z += topw[static_cast<size_t>(r) * kK + j] = static_cast<float>(std::exp(g.gauss()));
      for (int j = 0; j < kK; ++j) topw[static_cast<size_t>(r) * kK + j] = static_cast<float>(topw[static_cast<size_t>(r) * kK + j] / z);
      sg[r] = static_cast<float>(g.uni());
    }
    for (auto &v : sy) v = static_cast<float>(g.gauss());
    std::vector<uint16_t> yc[2];  // each card's y (its half of every expert's columns: different values)
    for (int c = 0; c < 2; ++c) {
      yc[c].resize(slot.size() * kH);
      for (auto &v : yc[c]) v = bf16_bits(static_cast<float>(0.05 * g.gauss()));
    }
    // moe_rows' combine of one row on one card (ascending expert, acc = y x w + acc from 0)
    auto combine_row = [&](int c, int r, int n) {
      int ei[kK], pi[kK];
      float wi[kK];
      for (int j = 0; j < kK; ++j) {
        const size_t at = static_cast<size_t>(r) * kK + j;
        int x = j;
        while (x > 0 && ei[x - 1] > ids[at]) ei[x] = ei[x - 1], pi[x] = pi[x - 1], wi[x] = wi[x - 1], --x;
        ei[x] = ids[at], pi[x] = slot[at], wi[x] = topw[at];
      }
      float acc = 0.f;
      for (int j = 0; j < kK; ++j) acc = std::fma(bf16_val(yc[c][static_cast<size_t>(pi[j]) * kH + n]), wi[j], acc);
      return acc;
    };
    size_t diff = 0, total = 0;
    for (int c = 0; c < 2; ++c) {
      const int lo = M * c / 2, hi = M * (c + 1) / 2, peer = 1 - c;  // pair_split_owner_rows
      // today: part[c] over every row; the peer's rows of its partial copied into recv; out = bf16(p s + (own + peer))
      for (int r = lo; r < hi; ++r)
        for (int n = 0; n < kH; ++n) {
          const float own_part = combine_row(c, r, n);  // read back from part
          const float recv = combine_row(peer, r, n);   // the peer's partial row (its combine, sent)
          const float today = std::fma(sy[static_cast<size_t>(r) * kH + n], sg[r], own_part + recv);
          // fused (PairSumYK): own from y in the sum kernel, row r = r0 + local row; recv / add at local row
          const float fused_own = combine_row(c, lo + (r - lo), n);
          const float fused = std::fma(sy[static_cast<size_t>(r) * kH + n], sg[r], fused_own + recv);
          diff += bf16_bits(today) != bf16_bits(fused);
          ++total;
        }
    }
    std::printf("own-row combine inside the split sum (XEN_MOE_PF_OWNSUM), %d rows on two cards (owner halves, shuffled list):\n"
                "  %zu / %zu outputs differ from combine -> partial -> sum; the partial's own rows no longer move: %.0f MB per card per layer at %d rows (write + read)\n",
                M, diff, total, 2.0 * (m / 2) * kH * 4 / 1e6, m);
    if (diff) return 1;
  }
  const double ep2_y = static_cast<double>(ids.size()) * kH * 2;  // half the assignments per card, written + read
  std::printf("  %-50s y %.0f MB instead of %.0f MB (half the assignments per card), the weights as today\n", "EP2: bf16 y as today", ep2_y / 1e6, 2 * ep2_y / 1e6);
  return 0;
}
