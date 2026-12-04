#include "xenithium/arch/qwen38/ple_table.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace xenithium::arch::qwen38 {

namespace {

std::vector<uint8_t> read_tensor(const model::Checkpoint &ck, const std::string &name) {
  const model::TensorInfo &t = ck.at(name);
  std::vector<uint8_t> b(t.bytes);
  const int fd = ::open(ck.shards().at(t.shard).path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error("ple: open " + ck.shards().at(t.shard).path + ": " + std::strerror(errno));
  size_t got = 0;
  while (got < b.size()) {
    const ssize_t r = ::pread(fd, b.data() + got, b.size() - got, static_cast<off_t>(t.offset + got));
    if (r <= 0) {
      ::close(fd);
      throw std::runtime_error("ple: short read of " + name);
    }
    got += static_cast<size_t>(r);
  }
  ::close(fd);
  return b;
}

std::vector<int64_t> read_i64(const model::Checkpoint &ck, const std::string &name) {
  const auto b = read_tensor(ck, name);
  if (ck.at(name).dtype != model::DType::i64) throw std::runtime_error("ple: " + name + " is not I64");
  std::vector<int64_t> v(b.size() / 8);
  std::memcpy(v.data(), b.data(), v.size() * 8);
  return v;
}

}  // namespace

std::string ple_prefix(int layer) { return std::string(kPrefix) + "layers." + std::to_string(layer) + ".ple.ple_embedding."; }

PleTable::PleTable(const model::Checkpoint &ck, const Config &cfg, int threads) {
  if (cfg.ple_layer < 0) throw std::runtime_error("ple: the model has no PLE layer");
  if (cfg.eos.empty()) throw std::runtime_error("ple: config has no eos_token_id");
  const std::string P = ple_prefix(cfg.ple_layer);
  // layer_index: the block's index among the PLE layers (one here).
  L_ = kernels::PleLayout::derive(cfg.vocab, cfg.ngram, cfg.heads_per_ngram, cfg.ngram_vocab_base, cfg.ple_seed, 0, cfg.ple_divisor, cfg.eos[0]);
  head_dim_ = cfg.ple_head_dim();
  const auto mult = read_i64(ck, P + "layer_multipliers"), sizes = read_i64(ck, P + "ngram_heads_vocab_sizes"),
             offs = read_i64(ck, P + "ngram_heads_offsets");
  if (mult != L_.mult || sizes != L_.size || offs != L_.offset)
    throw std::runtime_error("ple: the derived n-gram layout differs from the checkpoint's buffers (multipliers / sizes / offsets)");

  const std::string E = P + "ngram_embedding.";
  // Row format from the first shard: F8_E4M3 [rows, hd] + one bf16 weight_scale (the RadixArk table),
  // U8 [rows, hd + 4] int8 rows with an fp32 scale each (the bake), or BF16 [rows, hd] (a
  // BF16 source checkpoint).
  const model::TensorInfo &t0 = ck.at(E + "shard_0.weight");
  if (t0.dtype == model::DType::f8_e4m3) {
    fmt_ = Format::fp8;
    row_bytes_ = static_cast<size_t>(head_dim_);
    const auto sc = read_tensor(ck, E + "weight_scale");
    if (ck.at(E + "weight_scale").dtype != model::DType::bf16 || sc.size() != 2) throw std::runtime_error("ple: weight_scale is not one bf16");
    std::memcpy(&scale_, sc.data(), 2);
    lut_ = kernels::ple_fp8_lut(scale_);
  } else if (t0.dtype == model::DType::u8) {
    fmt_ = Format::int8_rows;
    row_bytes_ = static_cast<size_t>(head_dim_) + 4;
  } else if (t0.dtype == model::DType::bf16) {
    fmt_ = Format::bf16;
    row_bytes_ = static_cast<size_t>(head_dim_) * 2;
  } else {
    throw std::runtime_error("ple: " + t0.name + ": " + t0.dtype_str + " rows (want F8_E4M3, U8 int8 rows or BF16)");
  }

  std::vector<model::RowReader::Segment> segs;
  int64_t rows = 0;
  for (int s = 0; s < cfg.ple_split_parts; ++s) {
    const model::TensorInfo &t = ck.at(E + "shard_" + std::to_string(s) + ".weight");
    if (t.dtype != t0.dtype || t.shape.size() != 2 || static_cast<size_t>(t.shape[1]) * (t.dtype == model::DType::bf16 ? 2 : 1) != row_bytes_)
      throw std::runtime_error("ple: " + t.name + " is not " + t0.dtype_str + " [rows, " + std::to_string(t0.shape[1]) + "] like shard 0");
    segs.push_back({ck.shards().at(t.shard).path, t.offset, t.shape[0]});
    rows += t.shape[0];
  }
  if (rows != L_.padded_rows)
    throw std::runtime_error("ple: the shards hold " + std::to_string(rows) + " rows, the layout wants " + std::to_string(L_.padded_rows));
  segs_ = segs;
  threads_ = threads;
  const char *ah = std::getenv("XEN_PLE_AHEAD");
  ahead_on_ = !(ah && std::strcmp(ah, "0") == 0);
  reader_ = std::make_unique<model::RowReader>(std::move(segs), row_bytes_, threads);
}

PleTable::~PleTable() {
  {
    std::lock_guard<std::mutex> lk(ahead_mu_);
    ahead_stop_ = true;
  }
  ahead_cv_.notify_all();
  if (ahead_thread_.joinable()) ahead_thread_.join();
}

void PleTable::ids(const int64_t *tokens, int n, kernels::PleContext &ctx, int64_t *ids) const {
  for (int i = 0; i < n; ++i) {
    kernels::ple_ngram_ids(L_, tokens[i], ctx.prev.data(), ids + static_cast<size_t>(i) * L_.heads);
    ctx.push(L_, tokens[i]);
  }
}

namespace {
// From this many row ids a read reads each distinct row once: a prompt chunk repeats its common n-grams (and every
// head of a repeated token pair). Below it (decode steps) the sort costs more than the few repeats save.
constexpr size_t kDedupMin = 256;

// Rows of ids [total] -> codes, each distinct row read once (row id << 24 | place, sorted: equal rows side by side; a
// run's row is read once and copied to its other places). Returns the rows read.
size_t gather_distinct(model::RowReader &rd, size_t row_bytes, const int64_t *ids, size_t total, uint8_t *codes) {
  if (total < kDedupMin || total >= (size_t{1} << 24)) {
    rd.gather(ids, total, codes);
    return total;
  }
  std::vector<uint64_t> key(total);
  for (size_t i = 0; i < total; ++i) key[i] = static_cast<uint64_t>(ids[i]) << 24 | i;
  std::sort(key.begin(), key.end());
  std::vector<int64_t> uniq;
  uniq.reserve(total);
  std::vector<uint32_t> run_of(total);  // place -> its row's index in uniq
  for (size_t i = 0; i < total; ++i) {
    const int64_t id = static_cast<int64_t>(key[i] >> 24);
    if (uniq.empty() || uniq.back() != id) uniq.push_back(id);
    run_of[key[i] & 0xFFFFFFu] = static_cast<uint32_t>(uniq.size() - 1);
  }
  if (uniq.size() == total) {  // nothing repeats: read in place
    rd.gather(ids, total, codes);
    return total;
  }
  std::vector<uint8_t> rows(uniq.size() * row_bytes);
  rd.gather(uniq.data(), uniq.size(), rows.data());
  for (size_t i = 0; i < total; ++i) std::memcpy(codes + i * row_bytes, rows.data() + static_cast<size_t>(run_of[i]) * row_bytes, row_bytes);
  return uniq.size();
}
}  // namespace

size_t PleTable::read(const int64_t *ids, int n, uint8_t *codes) {
  return gather_distinct(*reader_, row_bytes_, ids, static_cast<size_t>(n) * L_.heads, codes);
}

void PleTable::read_ahead(const int64_t *ids, int n) {
  if (!ahead_on_ || n < 1) return;
  auto job = std::make_shared<AheadJob>();
  job->ids.assign(ids, ids + static_cast<size_t>(n) * L_.heads);
  {
    std::lock_guard<std::mutex> lk(ahead_mu_);
    if (!ahead_thread_.joinable()) {
      ahead_reader_ = std::make_unique<model::RowReader>(segs_, row_bytes_, threads_);
      ahead_thread_ = std::thread([this] { ahead_work(); });
    }
    // the oldest reads not yet started give way (a prompt that was cancelled, or calls cut shorter than a chunk)
    while (ahead_q_.size() >= kAheadMax && ahead_q_.front() != ahead_running_) {
      ahead_q_.pop_front();
      ++ahead_st_.dropped;
    }
    ahead_q_.push_back(std::move(job));
    ++ahead_st_.queued;
  }
  ahead_cv_.notify_all();
}

void PleTable::ahead_work() {
  for (;;) {
    std::shared_ptr<AheadJob> job;
    {
      std::unique_lock<std::mutex> lk(ahead_mu_);
      ahead_cv_.wait(lk, [&] {
        if (ahead_stop_) return true;
        for (const auto &j : ahead_q_)
          if (!j->done) return true;
        return false;
      });
      if (ahead_stop_) return;
      for (const auto &j : ahead_q_)
        if (!j->done) {
          job = j;
          break;
        }
      ahead_running_ = job;
    }
    std::vector<uint8_t> codes;
    bool failed = false;
    try {
      codes.resize(job->ids.size() * row_bytes_);
      gather_distinct(*ahead_reader_, row_bytes_, job->ids.data(), job->ids.size(), codes.data());
    } catch (...) {
      failed = true;  // the step's own read reads them (and reports the error)
    }
    {
      std::lock_guard<std::mutex> lk(ahead_mu_);
      job->codes = std::move(codes);
      job->failed = failed;
      job->done = true;
      ahead_running_.reset();
    }
    ahead_done_cv_.notify_all();
  }
}

bool PleTable::take_ahead(const int64_t *ids, int n, uint8_t *codes) {
  const size_t total = static_cast<size_t>(n) * L_.heads;
  std::unique_lock<std::mutex> lk(ahead_mu_);
  if (ahead_q_.empty()) return false;
  size_t at = ahead_q_.size();
  for (size_t j = 0; j < ahead_q_.size(); ++j) {
    const AheadJob &a = *ahead_q_[j];
    if (a.ids.size() >= total && std::equal(ids, ids + total, a.ids.begin())) {
      at = j;
      break;
    }
  }
  if (at == ahead_q_.size()) {
    ++ahead_st_.missed;
    return false;
  }
  std::shared_ptr<AheadJob> job = ahead_q_[at];
  const auto t0 = std::chrono::steady_clock::now();
  ahead_done_cv_.wait(lk, [&] { return job->done; });
  ahead_st_.wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  // this read and the ones queued before it are spent (a running read is never dropped: it is done here)
  ahead_q_.erase(ahead_q_.begin(), ahead_q_.begin() + static_cast<std::ptrdiff_t>(at) + 1);
  if (job->failed) {
    ++ahead_st_.missed;
    return false;
  }
  std::memcpy(codes, job->codes.data(), total * row_bytes_);
  ++ahead_st_.taken;
  return true;
}

PleTable::AheadStats PleTable::ahead_stats() const {
  std::lock_guard<std::mutex> lk(ahead_mu_);
  return ahead_st_;
}

void PleTable::dequant(const uint8_t *codes, int n, uint16_t *emb) const {
  const size_t rows = static_cast<size_t>(n) * L_.heads, hd = static_cast<size_t>(head_dim_);
  if (fmt_ == Format::fp8) {
    for (size_t i = 0; i < rows * hd; ++i) emb[i] = lut_[codes[i]];
  } else if (fmt_ == Format::bf16) {
    std::memcpy(emb, codes, rows * hd * 2);
  } else {
    // int8 rows: bf16(q * s), round to nearest even (the bake's reference rounding)
    for (size_t r = 0; r < rows; ++r) {
      const uint8_t *row = codes + r * row_bytes_;
      float s;
      std::memcpy(&s, row + hd, 4);
      for (size_t i = 0; i < hd; ++i) {
        const float v = static_cast<float>(static_cast<int8_t>(row[i])) * s;
        uint32_t u;
        std::memcpy(&u, &v, 4);
        emb[r * hd + i] = static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
      }
    }
  }
}

}  // namespace xenithium::arch::qwen38
