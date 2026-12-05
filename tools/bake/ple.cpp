// xenithium-bake ple: the PLE n-gram table, BF16 -> int8 rows (one fp32 scale per row).
// xenithium-bake ple --src BF16_DIR --out DIR [--shards A-B] [--per-file 16] [--threads 32]
// Every table shard...ngram_embedding.shard_S.weight` BF16 [rows][dim] becomes U8 [rows][dim + 4]
// (export.hpp: dim int8 codes, then the fp32 scale amax / 127), the same tensor name, in
// DIR/ple-int8-NN.safetensors (per-file shards each); the first file also carries the table's
// index tensors (layer_multipliers, ngram_heads_offsets, ngram_heads_vocab_sizes) unchanged.
// Prints the relative error of the table (Frobenius, every row).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#include "bake.hpp"
#include "xenithium/arch/qwen38/arch.hpp"
#include "xenithium/arch/qwen38/ple_table.hpp"
#include "xenithium/kernels/embed/ple_ref.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/quant/export.hpp"

namespace xenithium::bake {

namespace q = xenithium::quant;
namespace m = xenithium::model;

int cmd_ple(const Args &a) {
  const auto ck = m::Checkpoint::open(a.str("src", home() + "/models/Qwen3.8-Flash-Next-Uncensored"));
  const std::string out = a.str("out");
  if (out.empty()) throw std::runtime_error("--out DIR is required");
  std::filesystem::create_directories(out);
  const int threads = static_cast<int>(a.num("threads", std::thread::hardware_concurrency()));
  const int per_file = static_cast<int>(a.num("per-file", 16));
  // find the table
  std::string base;
  for (const auto &t : ck.tensors()) {
    const size_t p = t.name.find("ple.ple_embedding.ngram_embedding.shard_");
    if (p != std::string::npos) {
      base = t.name.substr(0, p) + "ple.ple_embedding.";
      break;
    }
  }
  if (base.empty()) throw std::runtime_error("no PLE n-gram table in the source");
  int shards = 0;
  while (ck.find(base + "ngram_embedding.shard_" + std::to_string(shards) + ".weight")) ++shards;
  int s0 = 0, s1 = shards;
  if (a.has("shards")) {
    const std::string r = a.str("shards");
    const size_t d = r.find('-');
    s0 = std::stoi(r.substr(0, d));
    s1 = (d == std::string::npos ? s0 : std::stoi(r.substr(d + 1))) + 1;
    if (s0 < 0 || s1 > shards || s0 >= s1) throw std::runtime_error("--shards out of range");
  }
  std::printf("PLE table: %s* , %d shards, baking %d..%d\n", base.c_str(), shards, s0, s1 - 1);
  double e2 = 0, r2 = 0;
  int64_t rows_all = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (int f0 = s0; f0 < s1; f0 += per_file) {
    const int f1 = std::min(s1, f0 + per_file);
    std::vector<std::vector<uint8_t>> store;
    std::vector<q::StTensor> ts;
    store.reserve(static_cast<size_t>(f1 - f0) + 3);
    if (f0 == 0)
      for (const char *nm : {"layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"}) {
        const auto &t = ck.at(base + nm);
        store.emplace_back(t.bytes);
        read_tensor_range(ck, t, 0, t.bytes, store.back().data());
        ts.push_back({t.name, t.dtype_str, t.shape, store.back().data(), t.bytes});
      }
    for (int s = f0; s < f1; ++s) {
      const auto &t = ck.at(base + "ngram_embedding.shard_" + std::to_string(s) + ".weight");
      if (t.dtype != m::DType::bf16 || t.shape.size() != 2) throw std::runtime_error(t.name + ": want BF16 [rows, dim]");
      const int64_t rows = t.dim(0);
      const int dim = static_cast<int>(t.dim(1));
      std::vector<uint16_t> src(static_cast<size_t>(t.bytes / 2));
      // parallel preads + conversion by row blocks
      store.emplace_back(static_cast<size_t>(rows) * (dim + 4));
      uint8_t *dst = store.back().data();
      std::vector<double> pe(static_cast<size_t>(threads), 0.0), pr(static_cast<size_t>(threads), 0.0);
      std::atomic<int64_t> next{0};
      const int64_t blk = 65536;
      std::vector<std::thread> pool;
      for (int ti = 0; ti < threads; ++ti)
        pool.emplace_back([&, ti] {
          for (int64_t b; (b = next.fetch_add(blk)) < rows;) {
            const int64_t n = std::min(blk, rows - b);
            read_tensor_range(ck, t, static_cast<uint64_t>(b) * dim * 2, static_cast<uint64_t>(n) * dim * 2, src.data() + b * dim);
            q::ple_int8_rows(src.data() + b * dim, n, dim, dst + static_cast<size_t>(b) * (dim + 4), &pe[static_cast<size_t>(ti)],
                             &pr[static_cast<size_t>(ti)]);
          }
        });
      for (auto &p : pool) p.join();
      for (int ti = 0; ti < threads; ++ti) e2 += pe[static_cast<size_t>(ti)], r2 += pr[static_cast<size_t>(ti)];
      rows_all += rows;
      ts.push_back({t.name, "U8", {rows, dim + 4}, dst, store.back().size()});
    }
    char name[64];
    std::snprintf(name, sizeof name, "/ple-int8-%02d.safetensors", f0 / per_file);
    q::write_safetensors(out + name, ts,
                         {{"format", "pt"}, {"xenithium_scheme", "ple-int8-row-f32scale"}, {"row_layout", "dim x int8 q | f32 LE s; s = amax / 127; q = rne(x / s)"}});
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("shards %3d..%3d -> %s  (%.0f s, rel error so far %.5f)\n", f0, f1 - 1, name + 1, sec, std::sqrt(e2 / r2));
    std::fflush(stdout);
  }
  std::printf("PLE int8: %lld rows, relative error %.5f (Frobenius)\n", static_cast<long long>(rows_all), std::sqrt(e2 / r2));
  return 0;
}

// xenithium-bake ple-rank: the PLE table's rows ranked by how often a corpus reads them, for the server's hot-row
// cache (XEN_PLE_HOT; ple_table.hpp). Rank on public text only.
// xenithium-bake ple-rank --model DIR --tokens A.i32[,B.i32..] --out FILE [--rows 8388608] [--sidecar 1] [--ple-dir DIR]
// Each token file is raw int32 token ids, one sequence (the n-gram context starts at eos). Counts every row id read
// (a saturating u16 per table row: 2 bytes x the padded rows), keeps the --rows most read (ties: lower id first),
// and writes u32 "XPH1", u32 heads, u64 padded rows, u64 n, then the n u32 ids, most read first.
// --test FILES: held-out token files read as the server's prefill reads them, through the caches (rows per token).
// Then (--sidecar 1, the default) FILE.rows: the listed rows themselves, read by one scan of the table (--ple-dir: the
// table's directory when it is not the model's), which the server loads instead of scanning the table at each start.
int cmd_ple_rank(const Args &a) {
  const std::string dir = a.str("model"), out = a.str("out"), toks = a.str("tokens");
  if (dir.empty() || out.empty() || toks.empty()) throw std::runtime_error("--model DIR, --tokens FILES and --out FILE are required");
  const auto cfg = xenithium::arch::qwen38::Config::parse(m::ModelConfig::load(dir));
  if (cfg.ple_layer < 0 || cfg.eos.empty()) throw std::runtime_error("the model has no PLE table");
  namespace k = xenithium::kernels;
  const k::PleLayout L = k::PleLayout::derive(cfg.vocab, cfg.ngram, cfg.heads_per_ngram, cfg.ngram_vocab_base, cfg.ple_seed, 0, cfg.ple_divisor, cfg.eos[0]);
  const size_t want = static_cast<size_t>(a.num("rows", 8388608));
  std::vector<uint16_t> cnt(static_cast<size_t>(L.padded_rows), 0);
  uint64_t lookups = 0;
  std::vector<int64_t> ids(static_cast<size_t>(L.heads));
  std::stringstream ss(toks);
  for (std::string f; std::getline(ss, f, ',');) {
    if (f.empty()) continue;
    std::ifstream in(f, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + f);
    k::PleContext ctx;
    ctx.reset(L);
    uint64_t n = 0;
    for (int32_t t; in.read(reinterpret_cast<char *>(&t), 4); ++n) {
      if (t < 0 || t >= cfg.vocab) throw std::runtime_error(f + ": token " + std::to_string(t) + " out of the vocabulary");
      k::ple_ngram_ids(L, t, ctx.prev.data(), ids.data());
      ctx.push(L, t);
      for (int64_t r : ids)
        if (cnt[static_cast<size_t>(r)] != 0xFFFF) ++cnt[static_cast<size_t>(r)];
    }
    lookups += n * static_cast<uint64_t>(L.heads);
    std::printf("ple-rank: %s: %llu tokens\n", f.c_str(), static_cast<unsigned long long>(n));
  }
  // the count threshold: the most read rows down to the count where `want` is reached
  std::vector<uint64_t> hist(65536, 0);
  for (uint16_t c : cnt) ++hist[c];
  uint64_t above = 0;
  int thr = 65535;
  for (; thr > 0 && above + hist[static_cast<size_t>(thr)] < want; --thr) above += hist[static_cast<size_t>(thr)];
  std::vector<std::pair<uint16_t, uint32_t>> top;  // (count, id)
  top.reserve(std::min<uint64_t>(want, above + hist[static_cast<size_t>(std::max(thr, 1))]));
  for (size_t r = 0; r < cnt.size(); ++r)
    if (cnt[r] > thr) top.push_back({cnt[r], static_cast<uint32_t>(r)});
  for (size_t r = 0; r < cnt.size() && thr > 0 && top.size() < want; ++r)
    if (cnt[r] == thr) top.push_back({cnt[r], static_cast<uint32_t>(r)});
  std::stable_sort(top.begin(), top.end(), [](const auto &x, const auto &y) { return x.first > y.first; });
  uint64_t covered = 0, distinct = 0;
  for (const auto &t : top) covered += t.first;
  for (size_t c = 1; c < hist.size(); ++c) distinct += hist[c];
  std::ofstream o(out, std::ios::binary);
  const uint32_t head[2] = {0x31485058u, static_cast<uint32_t>(L.heads)};
  const uint64_t rows = static_cast<uint64_t>(L.padded_rows), n = top.size();
  o.write(reinterpret_cast<const char *>(head), 8);
  o.write(reinterpret_cast<const char *>(&rows), 8);
  o.write(reinterpret_cast<const char *>(&n), 8);
  for (const auto &t : top) o.write(reinterpret_cast<const char *>(&t.second), 4);
  o.close();  // flushed before the sidecar step reads the list back
  if (!o) throw std::runtime_error("write failed: " + out);
  std::printf("ple-rank: %llu lookups, %llu distinct rows; kept %llu rows (count >= %d), %.1f%% of the lookups -> %s\n",
              static_cast<unsigned long long>(lookups), static_cast<unsigned long long>(distinct), static_cast<unsigned long long>(n), std::max(thr, 1),
              lookups ? 100.0 * static_cast<double>(covered) / static_cast<double>(lookups) : 0.0, out.c_str());
  std::vector<uint16_t>().swap(cnt);
  // the sidecar: the listed rows themselves (LIST.rows), so a server loads them in a second instead of scanning the table
  if (a.num("sidecar", 1) != 0) {
    const auto ck = m::Checkpoint::open(a.str("ple-dir", dir));
    xenithium::arch::qwen38::PleTable tab(ck, cfg, 16);
    const std::string side = xenithium::arch::qwen38::PleTable::sidecar_path(out);
    if (!tab.load_hot(out, want, true) || !tab.save_hot(side)) throw std::runtime_error("the sidecar could not be made: " + side);
    const auto cs = tab.cache_stats();
    std::printf("ple-rank: sidecar %s: %zu rows (%.2f GiB) by a scan of the table in %.1f s\n", side.c_str(), cs.hot_rows,
                cs.hot_rows * static_cast<double>(tab.row_bytes()) / (1u << 30), cs.fill_s);
  }
  // --test FILES: held-out text read as the server reads a prompt (4,096-token chunks, each distinct row once), with
  // the hot cache at 1/8, 1/4, 1/2 and all of the kept rows, and with the recent cache (the last 8 chunks' rows not
  // in the hot cache) on top of all of them: rows read from the drive per token.
  const std::string test = a.str("test");
  if (!test.empty()) {
    constexpr size_t kChunk = 4096, kRecent = 8, kParts = 4;
    std::vector<std::vector<uint32_t>> hot(kParts);
    for (size_t p = 0; p < kParts; ++p) {
      const size_t m = top.size() >> (kParts - 1 - p);
      for (size_t i = 0; i < m; ++i) hot[p].push_back(top[i].second);
      std::sort(hot[p].begin(), hot[p].end());
    }
    const auto in_hot = [&](size_t p, int64_t id) { return std::binary_search(hot[p].begin(), hot[p].end(), static_cast<uint32_t>(id)); };
    std::stringstream ts(test);
    for (std::string f; std::getline(ts, f, ',');) {
      if (f.empty()) continue;
      std::ifstream in(f, std::ios::binary);
      if (!in) throw std::runtime_error("cannot open " + f);
      std::vector<int32_t> tk;
      for (int32_t t; in.read(reinterpret_cast<char *>(&t), 4);) tk.push_back(t);
      k::PleContext ctx;
      ctx.reset(L);
      std::deque<std::vector<int64_t>> recent;
      uint64_t uniq_n = 0, rec_only = 0, both = 0;
      std::vector<uint64_t> miss(kParts, 0);
      for (size_t c0 = 0; c0 < tk.size(); c0 += kChunk) {
        const size_t c1 = std::min(tk.size(), c0 + kChunk);
        std::vector<int64_t> u;
        u.reserve((c1 - c0) * static_cast<size_t>(L.heads));
        for (size_t i = c0; i < c1; ++i) {
          k::ple_ngram_ids(L, tk[i], ctx.prev.data(), ids.data());
          ctx.push(L, tk[i]);
          u.insert(u.end(), ids.begin(), ids.end());
        }
        std::sort(u.begin(), u.end());
        u.erase(std::unique(u.begin(), u.end()), u.end());
        uniq_n += u.size();
        std::vector<int64_t> keep;
        for (int64_t id : u) {
          bool rec = false;
          for (const auto &r : recent) rec = rec || std::binary_search(r.begin(), r.end(), id);
          rec_only += !rec;
          for (size_t p = 0; p < kParts; ++p) miss[p] += !in_hot(p, id);
          if (!in_hot(kParts - 1, id)) {
            keep.push_back(id);
            both += !rec;
          }
        }
        recent.push_back(std::move(keep));
        if (recent.size() > kRecent) recent.pop_front();
      }
      const double t = static_cast<double>(tk.size());
      const auto rate = [&](uint64_t reads) { return 1e5 * t / static_cast<double>(std::max<uint64_t>(reads, 1)); };
      std::printf("ple-rank test %s: %zu tokens; rows read per token (tok/s at 100K reads/s): distinct per chunk %.2f (%.0f), + recent %.2f (%.0f)\n",
                  f.c_str(), tk.size(), uniq_n / t, rate(uniq_n), rec_only / t, rate(rec_only));
      for (size_t p = 0; p < kParts; ++p)
        std::printf("  hot %8zu rows (%.2f GiB of int8 rows): %.2f (%.0f)\n", hot[p].size(), hot[p].size() * (cfg.ple_head_dim() + 4.0) / (1u << 30),
                    miss[p] / t, rate(miss[p]));
      std::printf("  hot %8zu rows + recent: %.2f (%.0f)\n", hot.back().size(), both / t, rate(both));
    }
  }
  return 0;
}

}  // namespace xenithium:bake
