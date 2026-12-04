// XRV adapter: replays a DFlash 2 drafter fixture (tools/xrv/dflash_ref.cpp) through the production kernels on one card:
// dflash.attention.g8 -> df_attn (causal), dflash.topk -> df_topk (no wire), dflash.tree -> df_tree + df_select. Writes
// OUT_DIR/out.bin (the attention's bf16 out, the 16 keys per row, or the tree's ints then the chain's drafts) for
// dflash_ref compare DIR OUT_DIR, and prints device-event timing over --repeat runs after --warmup.
//
// xenithium-xrv-dflash --fixture DIR --out-dir DIR [--warmup N] [--repeat N] [--device N]
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/drafter/dflash.hpp"
#include "xrv_host.hpp"

namespace k = xenithium::kernels;
using namespace xrvh;

namespace {

[[noreturn]] void fail(const std::string &m) {
  std::fprintf(stderr, "xrv dflash: %s\n", m.c_str());
  std::exit(1);
}
double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5))];
}

}  // namespace

int main(int argc, char **argv) {
  std::string dir, out;
  int warmup = 3, repeat = 20, device = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--fixture") dir = v;
    else if (a == "--out-dir") out = v;
    else if (a == "--warmup") warmup = std::atoi(v.c_str());
    else if (a == "--repeat") repeat = std::atoi(v.c_str());
    else if (a == "--device") device = std::atoi(v.c_str());
    else fail("unknown flag " + a);
  }
  if (dir.empty() || out.empty() || warmup < 0 || repeat < 1) fail("--fixture DIR --out-dir DIR [--warmup N] [--repeat N] [--device N]");
  const std::vector<uint8_t> mb = read_file(dir + "/manifest.json");
  const std::string man(mb.begin(), mb.end());
  std::string kind;
  for (const char *kd : {"dflash.attention.g8", "dflash.topk", "dflash.tree"})
    if (man.find(std::string("\"") + kd + "\"") != std::string::npos) kind = kd;
  if (kind.empty()) fail(dir + " is not a dflash fixture");
  auto get = [&](const char *n, size_t bytes) {
    std::vector<uint8_t> b = read_tensor(dir, man, n, bytes);
    if (b.empty()) fail(std::string("tensor ") + n);
    return b;
  };

  const std::vector<sycl::device> devs = sycl::device::get_devices(sycl::info::device_type::gpu);
  if (device < 0 || device >= static_cast<int>(devs.size())) fail("no GPU " + std::to_string(device));
  sycl::queue q(devs[device], sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
  auto dev = [&](size_t bytes, const void *src) {
    void *p = sycl::malloc_device(std::max<size_t>(bytes, 64), q);
    if (!p) fail("device allocation");
    if (src) q.memcpy(p, src, bytes);
    else q.memset(p, 0, std::max<size_t>(bytes, 64));
    return p;
  };
  using bf = k::df_bf16;
  std::function<sycl::event()> run;  // one replay; its last event
  std::function<std::vector<uint8_t>()> result;
  char what[256];

  if (kind == "dflash.attention.g8") {
    const int rows = static_cast<int>(json_int(man, "rows")), hq = static_cast<int>(json_int(man, "q_heads")), hkv = static_cast<int>(json_int(man, "kv_heads"));
    const int window = static_cast<int>(json_int(man, "window")), ring = static_cast<int>(json_int(man, "ring")), start = static_cast<int>(json_int(man, "start"));
    const bool causal = man.find("\"causal\": true") != std::string::npos;
    if (rows < 1 || rows > k::kMaxRows || hq < 1 || hkv < 1 || window < 2 || ring < window + k::kMaxRows || start < 0) fail("manifest shape");
    const size_t D = k::kDfDim, QE = static_cast<size_t>(rows) * hq * D, BE = static_cast<size_t>(rows) * hkv * D, RE = static_cast<size_t>(ring) * hkv * D;
    const auto qh = get("query", QE * 2), kbh = get("block_keys", BE * 2), vbh = get("block_values", BE * 2), rkh = get("ring_keys", RE * 2), rvh = get("ring_values", RE * 2);
    const bf *qb = static_cast<const bf *>(dev(qh.size(), qh.data())), *kb = static_cast<const bf *>(dev(kbh.size(), kbh.data())),
             *vb = static_cast<const bf *>(dev(vbh.size(), vbh.data()));
    k::DfRing rg;
    rg.k = static_cast<bf *>(dev(rkh.size(), rkh.data()));
    rg.v = static_cast<bf *>(dev(rvh.size(), rvh.data()));
    rg.ring = ring;
    rg.hkv = hkv;
    std::vector<int32_t> rec(k::kSegRec, 0);
    rec[k::kDfRecStart] = start;
    rec[k::kDfRecCtx] = start;
    rec[k::kDfRecSlot] = 0;
    const int32_t *recd = static_cast<const int32_t *>(dev(rec.size() * 4, rec.data()));
    float *part = static_cast<float *>(dev(k::df_attn_part_floats(rows, rows, hq, window) * 4, nullptr));
    bf *o = static_cast<bf *>(dev(QE * 2, nullptr));
    run = [=, &q] { return k::df_attn(q, rows, rows, recd, hq, hkv, qb, kb, vb, rg, window, part, o, causal); };
    result = [=, &q] {
      std::vector<uint8_t> h(QE * 2);
      q.memcpy(h.data(), o, h.size()).wait();
      return h;
    };
    std::snprintf(what, sizeof what, "df_attn %s, %d rows at %d, %d / %d heads, window %d", causal ? "causal" : "full", rows, start, hq, hkv, window);
  } else if (kind == "dflash.topk") {
    const int rows = static_cast<int>(json_int(man, "rows")), n = static_cast<int>(json_int(man, "columns")), cb = static_cast<int>(json_int(man, "col_base"));
    if (rows < 1 || rows > k::kMaxRows || n < k::kDfTopK || cb < 0) fail("manifest shape");
    const auto lg = get("logits", static_cast<size_t>(rows) * n * 4);
    const float *ld = static_cast<const float *>(dev(lg.size(), lg.data()));
    void *scratch = dev(k::df_topk_scratch_bytes(n), nullptr);
    uint64_t *keys = static_cast<uint64_t *>(dev(static_cast<size_t>(rows) * k::kDfTopK * 8, nullptr));
    run = [=, &q] { return k::df_topk(q, ld, n, rows, n, cb, scratch, nullptr, keys); };
    result = [=, &q] {
      std::vector<uint8_t> h(static_cast<size_t>(rows) * k::kDfTopK * 8);
      q.memcpy(h.data(), keys, h.size()).wait();
      return h;
    };
    std::snprintf(what, sizeof what, "df_topk, %d rows x %d columns at %d", rows, n, cb);
  } else {
    const int sr = static_cast<int>(json_int(man, "seg_rows")), rank = static_cast<int>(json_int(man, "rank")), vocab = static_cast<int>(json_int(man, "vocab"));
    const int budget = static_cast<int>(json_int(man, "budget"));
    const size_t at = man.find("\"cut\":");
    const float cut = at == std::string::npos ? 0.f : static_cast<float>(std::atof(man.c_str() + at + 6));
    if (sr < 2 || sr > k::kTreeRows || rank < 16 || rank % 16 || vocab < 1 || budget < 1 || budget >= k::kTreeRows) fail("manifest shape");
    const auto kh = get("keys", static_cast<size_t>(sr) * k::kDfTopK * 8), hh = get("hidden_projection", static_cast<size_t>(sr) * rank * 4);
    const auto ph = get("pred_codebook", static_cast<size_t>(vocab) * rank * 2), sh = get("succ_codebook", static_cast<size_t>(vocab) * rank * 2), ah = get("anchors", 4);
    const uint64_t *keys = static_cast<const uint64_t *>(dev(kh.size(), kh.data()));
    const float *hp = static_cast<const float *>(dev(hh.size(), hh.data()));
    const bf *pc = static_cast<const bf *>(dev(ph.size(), ph.data())), *sc = static_cast<const bf *>(dev(sh.size(), sh.data()));
    const int32_t *an = static_cast<const int32_t *>(dev(ah.size(), ah.data()));
    int32_t *tree = static_cast<int32_t *>(dev(k::kDfTreeInts * 4, nullptr)), *drafts = static_cast<int32_t *>(dev(static_cast<size_t>(sr - 1) * 4, nullptr));
    run = [=, &q] {
      k::df_tree(q, 1, sr, keys, hp, rank, pc, sc, an, 0, 0, budget, cut, tree, 1.0f, k::DraftTreeNoise{});
      return k::df_select(q, 1, sr, keys, hp, rank, pc, sc, an, 0, 0, drafts);
    };
    result = [=, &q] {
      std::vector<uint8_t> h((k::kDfTreeInts + sr - 1) * 4);
      q.memcpy(h.data(), tree, k::kDfTreeInts * 4).wait();
      q.memcpy(h.data() + k::kDfTreeInts * 4, drafts, static_cast<size_t>(sr - 1) * 4).wait();
      return h;
    };
    std::snprintf(what, sizeof what, "df_tree (budget %d, cut %g) + df_select, %d rows, rank %d", budget, static_cast<double>(cut), sr, rank);
  }
  q.wait_and_throw();

  std::vector<double> ev, wall;
  for (int it = 0; it < warmup + repeat; ++it) {
    const auto t0 = std::chrono::steady_clock::now();
    const sycl::event e = run();
    e.wait_and_throw();
    const auto t1 = std::chrono::steady_clock::now();
    if (it < warmup) continue;
    ev.push_back((e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3);
    wall.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  const std::vector<uint8_t> h = result();
  if (!write_file(out + "/out.bin", h.data(), h.size())) fail("cannot write " + out + "/out.bin");
  std::printf("{\"fixture\": \"%s\", \"kernel\": \"%s\", \"what\": \"%s\", \"device\": \"%s\", \"timing\": {\"last_kernel_us\": {\"median\": %.2f, \"p90\": %.2f, \"min\": %.2f}, "
              "\"host_wall_us\": {\"median\": %.2f, \"p90\": %.2f}, \"warmup\": %d, \"repeat\": %d, \"scope\": \"the last launch's device event; host wall = launches + wait\"}}\n",
              dir.c_str(), kind.c_str(), what, devs[device].get_info<sycl::info::device::name>().c_str(), pct(ev, 0.5), pct(ev, 0.9), pct(ev, 0.0), pct(wall, 0.5),
              pct(wall, 0.9), warmup, repeat);
  return 0;
}
