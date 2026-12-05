// Xenithium · qwen38 PLE n-gram table on the host: the layout derived from config.json (checked
// against the buffers the checkpoint stores), the token ids -> table row ids, and the rows read
// in place from the shards (model::RowReader) and dequantised to bf16 (FP8 code table, int8 rows or BF16).
//
// The table is 320,001,536 rows x 160 FP8 (47.68 GiB) in 128 shard tensors over 10 files; it
// does not fit next to the rest of the model in a 64 GB host, so a step reads its rows from the
// drive: heads (16) rows per token.
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/arch/qwen38/arch.hpp"
#include "xenithium/kernels/embed/ple_ref.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/row_reader.hpp"

namespace xenithium::arch::qwen38 {

class PleTable {
 public:
  // Derives the layout, compares it with the checkpoint's layer_multipliers /
  // ngram_heads_vocab_sizes / ngram_heads_offsets (throws on any difference: every row would be
  // wrong), checks the shard tensors cover exactly the padded rows, opens the reader.
  PleTable(const model::Checkpoint &ck, const Config &cfg, int threads);
  ~PleTable();
  PleTable(const PleTable &) = delete;
  PleTable &operator=(const PleTable &) = delete;

  const kernels::PleLayout &layout() const { return L_; }
  int heads() const { return L_.heads; }
  int head_dim() const { return head_dim_; }
  int dim() const { return L_.heads * head_dim_; }
  uint16_t scale_bits() const { return scale_; }
  const std::array<uint16_t, 256> &lut() const { return lut_; }
  model::RowReader &reader() { return *reader_; }

  // ids [n][heads] of n consecutive tokens of one sequence; ctx is advanced past them.
  void ids(const int64_t *tokens, int n, kernels::PleContext &ctx, int64_t *ids) const;
  // The table's row format: FP8 E4M3 + one global scale (code table, exact), int8 rows with an fp32
  // scale each (the bake's,: dequant bf16(q * s)), or BF16 rows (a BF16 source, copied).
  enum class Format : uint8_t { fp8, int8_rows, bf16 };
  Format format() const { return fmt_; }
  size_t row_bytes() const { return row_bytes_; }
  // Raw rows of ids [n][heads] -> codes [n][heads][row_bytes] (the step's read). A many-row read (a prompt chunk) reads
  // each distinct row once and copies it to its other places (the same bytes). Returns the rows read.
  size_t read(const int64_t *ids, int n, uint8_t *codes);
  // The read-ahead (prefill): read_ahead queues the rows of ids [n][heads] on its own reader and threads (a decode
  // step's read never waits for it); take_ahead copies the codes of ids [n][heads] when a queued read's ids begin with
  // exactly those ids (waiting for it to finish) and drops it and every read queued before it. It returns false, and
  // copies nothing, when no queued read matches: the caller reads as before. The bytes are the table's either way.
  // XEN_PLE_AHEAD=0 turns read_ahead off.
  // first: queue it ahead of the reads already queued (a call's own rows, needed before the hint for its next call; a
  // take drops the reads queued before the one it takes).
  void read_ahead(const int64_t *ids, int n, bool first = false);
  bool take_ahead(const int64_t *ids, int n, uint8_t *codes);
  // True when a queued read (running or not) begins with exactly ids [n][heads]: take_ahead would find it.
  bool ahead_queued(const int64_t *ids, int n) const;
  struct AheadStats {
    uint64_t queued = 0, taken = 0, missed = 0, dropped = 0;
    double wait_ms = 0;  // take_ahead's waits for a read still running
  };
  AheadStats ahead_stats() const;
  // The row caches in host RAM, both serving the table's own bytes (lossless) to read and the read-ahead:
  // - hot rows: the first XEN_PLE_HOT_ROWS (default 8,388,608: ~1.03 GiB of int8 rows) ids of the ranked list in
  //   XEN_PLE_HOT (a file of `xenithium-bake ple-rank`: the rows most used on a corpus, most used first), loaded on a
  //   background thread at load (reads miss it until then): from the list's sidecar (LIST.rows, written by ple-rank:
  //   the rows themselves, a ~1 s read) when it matches the list and this table, else by one sequential scan of the
  //   table (a 21 GB read: the fallback);
  // - recent rows: the distinct rows of the last XEN_PLE_RECENT (default 0 = off) many-row reads (a prompt's earlier
  //   chunks: ~7 MB each at 4,096 rows).
  struct CacheStats {
    uint64_t rows = 0, hot = 0, recent = 0, read = 0;  // distinct rows asked for; served by each cache; read from the drive
    size_t hot_rows = 0;                               // rows in the hot cache (0 until it is loaded)
    bool sidecar = false;                              // loaded from the sidecar (else the scan)
    double fill_s = 0;                                 // the load's seconds
  };
  CacheStats cache_stats() const;
  // Loads the hot cache from LIST (its first `rows` ids) now (wait) or on the background thread; false when the list
  // does not fit this table (or, waiting, the load failed). Replaces nothing once a cache is loaded or loading.
  bool load_hot(const std::string &list, size_t rows, bool wait);
  // Waits for the hot cache's load (tests); false when there is none or it failed.
  bool wait_hot() const;
  // Writes the loaded hot cache as LIST's sidecar (sidecar_path(list)); false when there is no cache or the write fails.
  bool save_hot(const std::string &path) const;
  static std::string sidecar_path(const std::string &list) { return list + ".rows"; }
  // codes -> bf16 bits [n][dim].
  void dequant(const uint8_t *codes, int n, uint16_t *emb) const;

 private:
  kernels::PleLayout L_;
  int head_dim_ = 0;
  Format fmt_ = Format::fp8;
  size_t row_bytes_ = 0;
  uint16_t scale_ = 0;
  std::array<uint16_t, 256> lut_{};
  std::unique_ptr<model::RowReader> reader_;

  // Rows of ids [total] -> codes through the caches: each distinct row once (from kDedupMin ids), hot rows, then
  // recent rows, then the drive. remember: a many-row read adds its distinct rows to the recent cache. Returns the
  // rows read from the drive.
  size_t gather(model::RowReader &rd, const int64_t *ids, size_t total, uint8_t *codes);
  void hot_fill(std::vector<uint32_t> ids, std::string sidecar);
  bool hot_from_sidecar(const std::string &path, const std::vector<uint32_t> &ids, std::vector<uint8_t> &rows) const;
  uint64_t table_print() const;  // the table's segments (file sizes, offsets, rows) and row format: a sidecar's key
  bool read_row(int64_t id, uint8_t *dst) const;  // one row by pread (not through a reader: safe beside them)
  std::vector<uint32_t> hot_ids_;  // sorted ascending
  std::vector<uint8_t> hot_rows_;  // [hot_ids_.size()][row_bytes_]
  std::atomic<bool> hot_ready_{false}, hot_stop_{false};
  mutable std::mutex hot_mu_;
  mutable std::condition_variable hot_cv_;
  bool hot_done_ = true;  // the scan finished (or none)
  std::thread hot_thread_;
  double hot_fill_s_ = 0;
  bool hot_sidecar_ = false;
  struct Recent {
    std::vector<int64_t> ids;   // sorted ascending
    std::vector<uint8_t> rows;  // [ids.size()][row_bytes_]
  };
  size_t recent_max_ = 0;
  mutable std::mutex recent_mu_;
  std::deque<std::shared_ptr<const Recent>> recent_;  // oldest first
  std::atomic<uint64_t> st_rows_{0}, st_hot_{0}, st_recent_{0}, st_read_{0};

  // the read-ahead: a worker thread running the queued reads one by one on ahead_reader_
  struct AheadJob {
    std::vector<int64_t> ids;
    std::vector<uint8_t> codes;
    bool done = false, failed = false;
  };
  void ahead_work();
  std::vector<model::RowReader::Segment> segs_;
  int threads_ = 0;
  bool ahead_on_ = true;
  std::unique_ptr<model::RowReader> ahead_reader_;  // made with the worker, on the first read_ahead
  std::thread ahead_thread_;
  mutable std::mutex ahead_mu_;
  std::condition_variable ahead_cv_, ahead_done_cv_;
  std::deque<std::shared_ptr<AheadJob>> ahead_q_;  // queued and running reads, oldest first
  std::shared_ptr<AheadJob> ahead_running_;
  bool ahead_stop_ = false;
  AheadStats ahead_st_;
  static constexpr size_t kAheadMax = 2;  // reads kept queued (each a chunk's rows: ~8.6 MB at 4,096 rows)
};

// The table's tensor names: "<layer>.ple.ple_embedding.ngram_embedding.shard_<i>.weight".
std::string ple_prefix(int layer);

}  // namespace xenithium::arch::qwen38
