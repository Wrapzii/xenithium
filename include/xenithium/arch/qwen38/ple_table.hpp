// Xenithium · qwen38 PLE n-gram table on the host: the layout derived from config.json (checked
// against the buffers the checkpoint stores), the token ids -> table row ids, and the rows read
// in place from the shards (model::RowReader) and dequantised to bf16 (FP8 code table, int8 rows or BF16).
//
// The table is 320,001,536 rows x 160 FP8 (47.68 GiB) in 128 shard tensors over 10 files; it
// does not fit next to the rest of the model in a 64 GB host, so a step reads its rows from the
// drive: heads (16) rows per token.
#pragma once

#include <array>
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
  void read_ahead(const int64_t *ids, int n);
  bool take_ahead(const int64_t *ids, int n, uint8_t *codes);
  struct AheadStats {
    uint64_t queued = 0, taken = 0, missed = 0, dropped = 0;
    double wait_ms = 0;  // take_ahead's waits for a read still running
  };
  AheadStats ahead_stats() const;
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
