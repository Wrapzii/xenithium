// XEN_ACCEPT_BATCH: the batched accept of a speculative step == today's per-segment launches, byte for
// byte, on the same random inputs (one card):
//   - the trained QSA history (detail::accept_many vs detail::accept_one per segment and bank, Device::accept's body):
//     every bank's tail, fp16 / fp32 pool and the shared pf_raw, chain and tree steps (paths and chain segments), 1-8
//     segments, accept counts 1 (no draft kept) .. the segment's rows, positions at every 4-row block phase;
//   - gqa_kv_move_many vs gqa_kv_move per segment (int8, int8-v4, bf16 KV; 16 caches; paths across a page boundary);
//   - gqa_bounds_pages vs gqa_bounds_page per (slot, page).
// XEN_TQSA_ACCEPT_BENCH=1: host submit us and GPU us per step, per segment vs batched, at 1 / 2 / 4 / 8 segments.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "xenithium/arch/qwen35/trained_qsa_accept.hpp"
#include "xenithium/kernels/attention/gqa.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
namespace tq = xenithium::arch::qwen35::trained_qsa;
namespace td = tq::detail;
using tq::dim;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
template <typename T>
std::vector<T> rd(sycl::queue &q, const T *p, size_t n) {
  std::vector<T> v(n);
  q.memcpy(v.data(), p, n * sizeof(T)).wait();
  return v;
}
template <typename T>
bool same(sycl::queue &q, const T *a, const T *b, size_t n) {
  const auto x = rd(q, a, n), y = rd(q, b, n);
  return std::memcmp(x.data(), y.data(), n * sizeof(T)) == 0;
}
template <typename T>
T *dev(sycl::queue &q, size_t n) {
  return sycl::malloc_device<T>(std::max<size_t>(n, 1), q);
}
template <typename T>
void put(sycl::queue &q, T *p, const std::vector<T> &v) {
  q.memcpy(p, v.data(), v.size() * sizeof(T)).wait();
}

// ---- the trained QSA history of one card ----
constexpr int kSlots = 8, kCap = 2048, kStaged = 64, kPf = 32;
// M-RoPE: every slot a nonzero delta, and the h / w frequencies of mrope_section [11, 11, 10] (the 27B's config)
constexpr int kMaxDelta = 24;
const xenithium::model::Mrope kMrope{{11, 11, 10}};
struct Banks {
  std::vector<td::History> h;  // host records (device pointers)
  td::History *table = nullptr;
  int32_t *open = nullptr;  // the banks' shared open-block entries (position, t, h, w per slot)
  std::vector<void *> mem;
};
struct BankCfg {
  bool pool16 = true, pool32 = false, shared_pf = true;
};
// random contents, the same for every seed: two calls give two equal states
Banks make_banks(sycl::queue &q, int L, const BankCfg &cfg, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-2.f, 2.f);
  auto rnd = [&](size_t n) {
    std::vector<float> v(n);
    for (auto &x : v) x = u(rng);
    return v;
  };
  Banks b;
  auto fl = [&](size_t n) {
    float *p = dev<float>(q, n);
    b.mem.push_back(p);
    put(q, p, rnd(n));
    return p;
  };
  float *rope = fl(size_t(kCap) * 64);
  float *pf = cfg.shared_pf ? fl(size_t(kPf) * dim) : nullptr;
  std::vector<int32_t> deltas(kSlots);
  for (auto &d : deltas) d = 1 + static_cast<int>(rng() % kMaxDelta);
  int32_t *delta = dev<int32_t>(q, deltas.size());
  b.mem.push_back(delta);
  put(q, delta, deltas);
  b.open = dev<int32_t>(q, size_t(kSlots) * 4);
  b.mem.push_back(b.open);
  put(q, b.open, std::vector<int32_t>(size_t(kSlots) * 4, -1));
  for (int l = 0; l < L; ++l) {
    td::History h{};
    h.cap = kCap;
    h.delta = delta;
    h.open = b.open;
    h.hmask = kMrope.axis_mask(1);
    h.wmask = kMrope.axis_mask(2);
    h.tail = fl(size_t(kSlots) * 4 * dim);
    h.staged = fl(size_t(kStaged) * dim);
    h.closed = fl(size_t(kStaged) * dim);
    h.query = nullptr;
    h.pf_raw = cfg.shared_pf ? pf : fl(size_t(kPf) * dim);
    h.norm = fl(3 * dim);
    h.rope = rope;
    if (cfg.pool16) {
      std::vector<sycl::half> v(size_t(kSlots) * (kCap / 4) * dim);
      for (auto &x : v) x = sycl::half(u(rng));
      h.pool16 = dev<sycl::half>(q, v.size());
      b.mem.push_back(h.pool16);
      put(q, h.pool16, v);
    }
    if (cfg.pool32) h.pool = fl(size_t(kSlots) * (kCap / 4) * dim);
    b.h.push_back(h);
  }
  b.table = dev<td::History>(q, b.h.size());
  b.mem.push_back(b.table);
  put(q, b.table, b.h);
  return b;
}
void free_banks(sycl::queue &q, Banks &b) {
  for (void *p : b.mem) sycl::free(p, q);
  b.mem.clear();
}
bool same_banks(sycl::queue &q, const Banks &a, const Banks &b, std::string &where) {
  for (size_t l = 0; l < a.h.size(); ++l) {
    const auto &x = a.h[l], &y = b.h[l];
    if (!same(q, x.tail, y.tail, size_t(kSlots) * 4 * dim)) return where = "tail of bank " + std::to_string(l), false;
    if (x.pool16 && !same(q, x.pool16, y.pool16, size_t(kSlots) * (kCap / 4) * dim)) return where = "fp16 pool of bank " + std::to_string(l), false;
    if (x.pool && !same(q, x.pool, y.pool, size_t(kSlots) * (kCap / 4) * dim)) return where = "fp32 pool of bank " + std::to_string(l), false;
    if (!same(q, x.pf_raw, y.pf_raw, size_t(kPf) * dim)) return where = "pf_raw of bank " + std::to_string(l), false;
    if (!same(q, x.staged, y.staged, size_t(kStaged) * dim) || !same(q, x.closed, y.closed, size_t(kStaged) * dim))
      return where = "staged / closed of bank " + std::to_string(l), false;
  }
  return true;
}
// a step of n segments of `rows` rows each (rows <= 16): distinct slots, random accept counts and positions (every
// phase), tree paths (tree: ascending rows from 0; some segments chains) or chains
std::vector<td::AcceptSeg> make_step(std::mt19937 &rng, int n, int rows, bool tree) {
  std::vector<int> slots(kSlots);
  std::iota(slots.begin(), slots.end(), 0);
  std::shuffle(slots.begin(), slots.end(), rng);
  std::vector<td::AcceptSeg> segs;
  for (int i = 0; i < n; ++i) {
    td::AcceptSeg g;
    g.slot = slots[static_cast<size_t>(i)];
    g.row0 = i * rows;
    const int r = static_cast<int>(rng() % 4);
    g.keep = r == 0 ? 1 : r == 1 ? rows : 1 + static_cast<int>(rng() % rows);
    g.pos = 8 + static_cast<int>(rng() % (kCap - 64));
    if (tree && rng() % 3 != 0) {  // a path: rows[0] = 0, ascending, below `rows`
      std::vector<int> pr(1, 0);
      for (int j = 1; j < g.keep; ++j) {
        const int lo = pr.back() + 1, hi = rows - (g.keep - j);
        pr.push_back(lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)));
      }
      g.path = k::tree_path_word(pr.data(), g.keep);
    }
    segs.push_back(g);
  }
  return segs;
}
// every other segment's slot gets an open block an earlier prefill wrote (its first row an image row's (t, h, w)), which
// the accept closes; the rest close blocks from text rows
void open_blocks(std::mt19937 &rng, const std::vector<td::AcceptSeg> &segs, std::initializer_list<const Banks *> banks, sycl::queue &q) {
  std::vector<int32_t> e(size_t(kSlots) * 4, -1);
  for (const auto &g : segs)
    if (g.pos % 4 && rng() % 2) {
      int32_t *o = e.data() + size_t(g.slot) * 4;
      o[0] = g.pos - g.pos % 4;
      for (int i = 1; i < 4; ++i) o[i] = static_cast<int32_t>(rng() % kCap);
    }
  for (const Banks *b : banks) put(q, b->open, e);
}
void per_segment(sycl::queue &q, const Banks &b, const std::vector<td::AcceptSeg> &segs, bool tree, float eps) {
  for (const auto &g : segs)  // Device::accept per segment: every bank in order
    for (const auto &h : b.h) td::accept_one(q, h, eps, g.slot, g.pos, g.row0, g.keep, tree, g.path);
}
void batched(sycl::queue &q, const Banks &b, const std::vector<td::AcceptSeg> &segs, bool tree, float eps) {
  td::AcceptStep a;
  if (!td::accept_step(segs.data(), static_cast<int>(segs.size()), tree, a)) throw std::logic_error("accept_step");
  td::accept_many(q, b.table, static_cast<int>(b.h.size()), eps, a, tree);
}

// every position phase (pos % 4) x every accept count 1 .. rows, one segment, in sequence on the same state: the block
// phases the random steps below only sample
void sweep_phases(sycl::queue &q, const BankCfg &cfg, bool tree, const char *name, float eps) {
  const int rows = 16;
  Banks a = make_banks(q, 16, cfg, 7), b = make_banks(q, 16, cfg, 7);
  std::mt19937 rng(11);
  int bad = 0, steps = 0;
  std::string where;
  for (int phase = 0; phase < 4; ++phase)
    for (int keep = 1; keep <= rows; ++keep) {
      td::AcceptSeg g;
      g.slot = (phase * rows + keep) % kSlots, g.row0 = keep <= 8 ? static_cast<int>(rng() % 2) * 8 : 0, g.keep = keep;
      g.pos = 8 + 4 * static_cast<int>(rng() % 100) + phase;
      if (tree && keep % 2 == 0) {  // an ascending path from row 0, every row below 16
        std::vector<int> pr(1, 0);
        for (int j = 1; j < g.keep; ++j) pr.push_back(pr.back() + 1 + (rng() % 2 && pr.back() + 1 + (g.keep - 1 - j) < rows - 1 ? 1 : 0));
        g.path = k::tree_path_word(pr.data(), g.keep);
      }
      const std::vector<td::AcceptSeg> segs{g};
      open_blocks(rng, segs, {&a, &b}, q);
      per_segment(q, a, segs, tree, eps);
      batched(q, b, segs, tree, eps);
      q.wait_and_throw();
      std::string w;
      if (!same_banks(q, a, b, w)) ++bad, where = w + " (phase " + std::to_string(phase) + ", keep " + std::to_string(keep) + ")";
      ++steps;
    }
  expect(bad == 0, std::string("trained QSA accept_many == accept: every block phase x accept count 1-16: ") + name + (tree ? ", tree" : ", chain") + ", " +
                       std::to_string(steps) + " steps" + (bad ? " (differs: " + where + ")" : ""));
  free_banks(q, a), free_banks(q, b);
}

void test_tqsa(sycl::queue &q) {
  const float eps = 1e-6f;
  const int L = 16;
  struct Case {
    const char *name;
    BankCfg cfg;
  };
  const std::vector<Case> cases = {{"fp16 pool, shared pf_raw (served)", {true, false, true}},
                                   {"fp16 + fp32 pools, shared pf_raw", {true, true, true}},
                                   {"fp32 pool, own pf_raw", {false, true, false}}};
  uint32_t seed = 100;
  for (const auto &c : cases)
    for (bool tree : {false, true}) sweep_phases(q, c.cfg, tree, c.name, eps);
  for (const auto &c : cases)
    for (bool tree : {false, true})
      for (int n : {1, 2, 3, 4, 8}) {
        const int rows = n <= 2 ? 16 : n <= 4 ? 8 : 4;
        int bad = 0, steps = 0;
        std::string where;
        for (int rep = 0; rep < 6; ++rep, ++seed) {
          std::mt19937 rng(seed);
          const auto segs = make_step(rng, n, rows, tree);
          Banks a = make_banks(q, L, c.cfg, seed), b = make_banks(q, L, c.cfg, seed);
          open_blocks(rng, segs, {&a, &b}, q);
          per_segment(q, a, segs, tree, eps);
          batched(q, b, segs, tree, eps);
          q.wait_and_throw();
          std::string w;
          if (!same_banks(q, a, b, w)) ++bad, where = w;
          ++steps;
          free_banks(q, a), free_banks(q, b);
        }
        expect(bad == 0, std::string("trained QSA accept_many == accept per segment: ") + c.name + (tree ? ", tree" : ", chain") + ", " + std::to_string(n) +
                             " segments x " + std::to_string(rows) + " rows, " + std::to_string(steps) + " steps" + (bad ? " (differs: " + where + ")" : ""));
      }
}

// ---- the KV caches of one card (16 attention layers) ----
struct Caches {
  k::GqaShape s;
  std::vector<k::GqaCache> c;
  std::vector<void *> mem;
  size_t pages = 0;
};
constexpr int kKvSlots = 8, kSlotPages = 4;
Caches make_caches(sycl::queue &q, k::QsaKv kv, int n_caches, uint32_t seed, bool bounds) {
  Caches x;
  x.s.q_heads = 24, x.s.kv_heads = 4, x.s.cards = 2, x.s.kv = kv;
  std::mt19937 rng(seed);
  x.pages = size_t(kKvSlots) * kSlotPages + 3;
  std::vector<int32_t> table(size_t(kKvSlots) * kSlotPages);
  std::vector<int32_t> phys(x.pages);
  std::iota(phys.begin(), phys.end(), 0);
  std::shuffle(phys.begin(), phys.end(), rng);
  for (size_t i = 0; i < table.size(); ++i) table[i] = phys[i];  // distinct pages per slot
  int32_t *tp = dev<int32_t>(q, table.size());
  put(q, tp, table);
  x.mem.push_back(tp);
  auto bytes = [&](size_t n) {
    std::vector<uint8_t> v(n);
    for (auto &b : v) b = static_cast<uint8_t>(rng());
    uint8_t *p = dev<uint8_t>(q, n);
    put(q, p, v);
    x.mem.push_back(p);
    return p;
  };
  auto floats = [&](size_t n) {
    std::vector<float> v(n);
    for (auto &f : v) f = 0.001f + static_cast<float>(rng() % 1000) * 1e-4f;
    float *p = dev<float>(q, n);
    put(q, p, v);
    x.mem.push_back(p);
    return p;
  };
  const bool scaled = k::qsa_kv_scaled(kv);
  for (int l = 0; l < n_caches; ++l) {
    k::GqaCache c;
    c.k = bytes(x.pages * k::gqa_page_kv_bytes(x.s));
    c.v = bytes(x.pages * k::gqa_page_v_bytes(x.s));
    if (scaled) {
      c.ks = floats(x.pages * k::gqa_page_scale_floats(x.s));
      c.vs = floats(x.pages * k::gqa_page_vscale_floats(x.s));
    }
    c.pages = tp;
    c.max_tokens = kSlotPages * k::kQsaPage;
    c.slot_pages = kSlotPages;
    if (bounds) {
      c.kmin = reinterpret_cast<k::gqa_bf16 *>(bytes(x.pages * k::gqa_page_bound_bytes(x.s) / 2));
      c.kmax = reinterpret_cast<k::gqa_bf16 *>(bytes(x.pages * k::gqa_page_bound_bytes(x.s) / 2));
    }
    x.c.push_back(c);
  }
  return x;
}
void free_caches(sycl::queue &q, Caches &x) {
  for (void *p : x.mem) sycl::free(p, q);
  x.mem.clear();
}
bool same_caches(sycl::queue &q, const Caches &a, const Caches &b) {
  for (size_t l = 0; l < a.c.size(); ++l) {
    const auto &x = a.c[l], &y = b.c[l];
    if (!same(q, x.k, y.k, a.pages * k::gqa_page_kv_bytes(a.s)) || !same(q, x.v, y.v, a.pages * k::gqa_page_v_bytes(a.s))) return false;
    if (x.ks && (!same(q, x.ks, y.ks, a.pages * k::gqa_page_scale_floats(a.s)) || !same(q, x.vs, y.vs, a.pages * k::gqa_page_vscale_floats(a.s)))) return false;
    if (x.kmin && (!same(q, reinterpret_cast<const uint8_t *>(x.kmin), reinterpret_cast<const uint8_t *>(y.kmin), a.pages * k::gqa_page_bound_bytes(a.s) / 2) ||
                   !same(q, reinterpret_cast<const uint8_t *>(x.kmax), reinterpret_cast<const uint8_t *>(y.kmax), a.pages * k::gqa_page_bound_bytes(a.s) / 2)))
      return false;
  }
  return true;
}
std::vector<k::GqaMoveSeg> make_moves(std::mt19937 &rng, int n) {
  std::vector<int> slots(kKvSlots);
  std::iota(slots.begin(), slots.end(), 0);
  std::shuffle(slots.begin(), slots.end(), rng);
  std::vector<k::GqaMoveSeg> m;
  for (int i = 0; i < n; ++i) {
    k::GqaMoveSeg g;
    g.slot = slots[static_cast<size_t>(i)];
    const int keep = 1 + static_cast<int>(rng() % 16);
    g.p0 = rng() % 2 ? k::kQsaPage - 1 - static_cast<int>(rng() % 12) : static_cast<int>(rng() % (2 * k::kQsaPage));  // across a page boundary
    int from = 0;
    for (int j = 0; j < keep; ++j) {
      g.mv.from[j] = from, g.mv.to[j] = j;
      from += 1 + static_cast<int>(rng() % 2);
      if (from >= k::kTreeRows) {
        g.mv.n = j + 1;
        break;
      }
      g.mv.n = j + 1;
    }
    m.push_back(g);
  }
  return m;
}

void test_kv(sycl::queue &q) {
  uint32_t seed = 900;
  for (const auto kv : {k::QsaKv::i8v4, k::QsaKv::i8, k::QsaKv::bf16}) {
    int bad_mv = 0, bad_bd = 0, steps = 0;
    for (int NC : {16, 3})  // a full launch and a partial one (the kernel's item -> (segment, cache) split)
    for (int n : {1, 2, 3, 4, 8})
      for (int rep = 0; rep < 4; ++rep, ++seed) {
        std::mt19937 rng(seed);
        const auto mv = make_moves(rng, n);
        Caches a = make_caches(q, kv, NC, seed, true), b = make_caches(q, kv, NC, seed, true);
        for (const auto &g : mv) k::gqa_kv_move(q, a.s, a.c.data(), NC, g.slot, g.p0, g.mv);
        k::gqa_kv_move_many(q, b.s, b.c.data(), NC, mv.data(), n);
        q.wait_and_throw();
        bad_mv += !same_caches(q, a, b);
        // the bounds of one page per segment's slot (any of its pages)
        std::vector<int32_t> sl, pg;
        for (const auto &g : mv) sl.push_back(g.slot), pg.push_back(static_cast<int32_t>(rng() % kSlotPages));
        for (size_t i = 0; i < sl.size(); ++i) k::gqa_bounds_page(q, a.s, a.c.data(), NC, sl[i], pg[i]);
        k::gqa_bounds_pages(q, b.s, b.c.data(), NC, sl.data(), pg.data(), static_cast<int>(sl.size()));
        q.wait_and_throw();
        bad_bd += !same_caches(q, a, b);
        ++steps;
        free_caches(q, a), free_caches(q, b);
      }
    const char *nm = kv == k::QsaKv::i8 ? "int8" : kv == k::QsaKv::i8v4 ? "int8-v4" : "bf16";
    expect(bad_mv == 0, std::string("gqa_kv_move_many == gqa_kv_move per segment (") + nm + ", 16 and 3 caches, 1-8 segments, " + std::to_string(steps) + " steps)");
    expect(bad_bd == 0, std::string("gqa_bounds_pages == gqa_bounds_page per (slot, page) (") + nm + ", 16 and 3 caches, 1-8 pages)");
  }
}

// ---- bench: host submit and GPU time per step ----
// A spin kernel first: the step's launches are queued before the card reaches them, so the barriers around them time
// the GPU's work alone; the host time is the submission calls.
struct Timed {
  double host_us = 0, gpu_us = 0;
};
template <typename F>
Timed time_step(sycl::queue &q, float *spin, F &&submit, int reps) {
  using clk = std::chrono::steady_clock;
  using namespace sycl::info::event_profiling;
  Timed t;
  for (int r = 0; r < reps; ++r) {
    q.single_task([=] {
      float x = 1.f;
      for (int i = 0; i < 200000; ++i) x = x * 1.0000001f + 1e-7f;
      *spin = x;
    });
    const auto e0 = q.ext_oneapi_submit_barrier();
    const auto h0 = clk::now();
    submit();
    const auto h1 = clk::now();
    const auto e1 = q.ext_oneapi_submit_barrier();
    q.wait_and_throw();
    t.host_us += std::chrono::duration<double, std::micro>(h1 - h0).count();
    t.gpu_us += (e1.get_profiling_info<command_end>() - e0.get_profiling_info<command_end>()) * 1e-3;
  }
  t.host_us /= reps, t.gpu_us /= reps;
  return t;
}
void bench(sycl::queue &q) {
  float *spin = dev<float>(q, 1);
  const float eps = 1e-6f;
  const int reps = 40;
  for (bool tree : {false, true})
    for (int n : {1, 2, 4, 8}) {
      std::mt19937 rng(77 + n);
      const int rows = n <= 2 ? 16 : n <= 4 ? 8 : 4;
      auto segs = make_step(rng, n, rows, tree);
      for (auto &g : segs) g.keep = std::max(1, rows / 2);  // a typical accept
      Banks b = make_banks(q, 16, BankCfg{}, 5);
      const Timed p = time_step(q, spin, [&] { per_segment(q, b, segs, tree, eps); }, reps);
      const Timed m = time_step(q, spin, [&] { batched(q, b, segs, tree, eps); }, reps);
      std::printf("BENCH tqsa_accept %s segs=%d banks=16 keep=%d per_segment host_us=%.1f gpu_us=%.1f batched host_us=%.1f gpu_us=%.1f\n", tree ? "tree " : "chain", n,
                  segs[0].keep, p.host_us, p.gpu_us, m.host_us, m.gpu_us);
      free_banks(q, b);
    }
  for (int n : {1, 2, 4, 8}) {
    std::mt19937 rng(55 + n);
    const auto mv = make_moves(rng, n);
    Caches c = make_caches(q, k::QsaKv::i8v4, 16, 3, true);
    const Timed p = time_step(q, spin, [&] { for (const auto &g : mv) k::gqa_kv_move(q, c.s, c.c.data(), 16, g.slot, g.p0, g.mv); }, reps);
    const Timed m = time_step(q, spin, [&] { k::gqa_kv_move_many(q, c.s, c.c.data(), 16, mv.data(), n); }, reps);
    std::printf("BENCH kv_move int8-v4 segs=%d caches=16 per_segment host_us=%.1f gpu_us=%.1f batched host_us=%.1f gpu_us=%.1f\n", n, p.host_us, p.gpu_us, m.host_us, m.gpu_us);
    std::vector<int32_t> sl, pg;
    for (const auto &g : mv) sl.push_back(g.slot), pg.push_back(1);
    const Timed bp = time_step(q, spin, [&] { for (size_t i = 0; i < sl.size(); ++i) k::gqa_bounds_page(q, c.s, c.c.data(), 16, sl[i], pg[i]); }, reps);
    const Timed bm = time_step(q, spin, [&] { k::gqa_bounds_pages(q, c.s, c.c.data(), 16, sl.data(), pg.data(), n); }, reps);
    std::printf("BENCH bounds int8-v4 pages=%d caches=16 per_segment host_us=%.1f gpu_us=%.1f batched host_us=%.1f gpu_us=%.1f\n", n, bp.host_us, bp.gpu_us, bm.host_us,
                bm.gpu_us);
    free_caches(q, c);
  }
  sycl::free(spin, q);
}
}  // namespace

int main() {
  try {
    const auto loader = xenithium::l0::Loader::open();
    xenithium::Fabric f(loader, std::vector<size_t>{0});
    sycl::queue q(f.card_context(0), f.device(0), sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    test_tqsa(q);
    test_kv(q);
    if (const char *b = std::getenv("XEN_TQSA_ACCEPT_BENCH"); b && b[0] == '1') {
      try {
        bench(q);
      } catch (const std::exception &e) {
        std::printf("BENCH unavailable: %s\n", e.what());  // (the barriers' profiling; not a check)
      }
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("tqsa-accept: %d failed\n", g_failures);
  return g_failures ? 1 : 0;
}
