#include "xenithium/arch/qwen38/ple_table.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdio>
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

std::vector<uint32_t> load_hot_list(const std::string &path, const kernels::PleLayout &L, size_t want);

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
  if (const char *rc = std::getenv("XEN_PLE_RECENT")) recent_max_ = static_cast<size_t>(std::strtoul(rc, nullptr, 10));
  if (const char *hp = std::getenv("XEN_PLE_HOT"); hp && *hp) {
    const char *hr = std::getenv("XEN_PLE_HOT_ROWS");
    load_hot(hp, hr ? static_cast<size_t>(std::strtoull(hr, nullptr, 10)) : size_t{8388608}, false);
  }
}

bool PleTable::load_hot(const std::string &list, size_t rows, bool wait) {
  {
    std::lock_guard<std::mutex> lk(hot_mu_);
    if (hot_thread_.joinable() || hot_ready_.load()) return false;
  }
  auto ids = load_hot_list(list, L_, rows);
  if (ids.empty()) return false;
  {
    std::lock_guard<std::mutex> lk(hot_mu_);
    hot_done_ = false;
    hot_thread_ = std::thread([this, h = std::move(ids), sc = sidecar_path(list)]() mutable { hot_fill(std::move(h), std::move(sc)); });
  }
  return wait ? wait_hot() : true;
}

PleTable::~PleTable() {
  hot_stop_ = true;
  if (hot_thread_.joinable()) hot_thread_.join();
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

// Index of id in the ascending v, searching forward from *at (ids asked in ascending order: a gallop, so a chunk's
// ~60K distinct rows walk an 8M-row list in cache-friendly steps); *at moves to the first entry >= id. -1: absent.
template <class T>
ptrdiff_t find_from(const std::vector<T> &v, size_t *at, int64_t id) {
  const size_t n = v.size();
  size_t lo = *at, hi = lo, step = 1;
  while (hi < n && static_cast<int64_t>(v[hi]) < id) {
    lo = hi + 1;
    hi = lo + step;
    step *= 2;
  }
  hi = std::min(hi, n);
  const auto it = std::lower_bound(v.begin() + static_cast<std::ptrdiff_t>(lo), v.begin() + static_cast<std::ptrdiff_t>(hi), id,
                                   [](T a, int64_t b) { return static_cast<int64_t>(a) < b; });
  *at = static_cast<size_t>(it - v.begin());
  return it != v.end() && static_cast<int64_t>(*it) == id ? static_cast<ptrdiff_t>(*at) : -1;
}

// The hot list file (xenithium-bake ple-rank): u32 magic "XPH1", u32 heads, u64 padded rows, u64 n, then n u32 row
// ids, most used first. Returns the first `want` ids, sorted; empty (with a warning) when the file does not fit.
std::vector<uint32_t> load_hot_list(const std::string &path, const kernels::PleLayout &L, size_t want) {
  std::vector<uint32_t> ids;
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  struct {
    uint32_t magic, heads;
    uint64_t rows, n;
  } h{};
  const bool head = fd >= 0 && ::pread(fd, &h, sizeof h, 0) == static_cast<ssize_t>(sizeof h);
  if (!head || h.magic != 0x31485058u || h.heads != static_cast<uint32_t>(L.heads) || h.rows != static_cast<uint64_t>(L.padded_rows)) {
    std::fprintf(stderr, "ple: hot-row list %s %s: no hot-row cache\n", path.c_str(),
                 fd < 0 ? "cannot be opened" : !head || h.magic != 0x31485058u ? "is not an XPH1 list" : "is for another table layout");
    if (fd >= 0) ::close(fd);
    return ids;
  }
  ids.resize(std::min<uint64_t>(h.n, want));
  size_t got = 0;
  const size_t bytes = ids.size() * 4;
  while (got < bytes) {
    const ssize_t r = ::pread(fd, reinterpret_cast<uint8_t *>(ids.data()) + got, bytes - got, static_cast<off_t>(sizeof h + got));
    if (r <= 0) break;
    got += static_cast<size_t>(r);
  }
  ::close(fd);
  if (got != bytes) {
    std::fprintf(stderr, "ple: hot-row list %s is short: no hot-row cache\n", path.c_str());
    return {};
  }
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  while (!ids.empty() && static_cast<int64_t>(ids.back()) >= L.padded_rows) ids.pop_back();
  return ids;
}
}  // namespace

size_t PleTable::gather(model::RowReader &rd, const int64_t *ids, size_t total, uint8_t *codes) {
  const size_t rb = row_bytes_;
  const bool hot = hot_ready_.load(std::memory_order_acquire);
  if (total < kDedupMin || total >= (size_t{1} << 24)) {  // a decode step's few rows: hot rows, then the drive
    st_rows_ += total;
    if (!hot) {
      rd.gather(ids, total, codes);
      st_read_ += total;
      return total;
    }
    std::vector<int64_t> miss;
    std::vector<size_t> at;
    for (size_t i = 0; i < total; ++i) {
      const auto it = std::lower_bound(hot_ids_.begin(), hot_ids_.end(), ids[i], [](uint32_t a, int64_t b) { return static_cast<int64_t>(a) < b; });
      if (it != hot_ids_.end() && static_cast<int64_t>(*it) == ids[i])
        std::memcpy(codes + i * rb, hot_rows_.data() + static_cast<size_t>(it - hot_ids_.begin()) * rb, rb);
      else
        miss.push_back(ids[i]), at.push_back(i);
    }
    if (!miss.empty()) {
      std::vector<uint8_t> buf(miss.size() * rb);
      rd.gather(miss.data(), miss.size(), buf.data());
      for (size_t j = 0; j < miss.size(); ++j) std::memcpy(codes + at[j] * rb, buf.data() + j * rb, rb);
    }
    st_hot_ += total - miss.size();
    st_read_ += miss.size();
    return miss.size();
  }
  // each distinct row once (row id << 24 | place, sorted: equal rows side by side; a run's row is fetched once and
  // copied to its other places)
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
  std::vector<std::shared_ptr<const Recent>> rec;
  if (recent_max_) {
    std::lock_guard<std::mutex> lk(recent_mu_);
    rec.assign(recent_.begin(), recent_.end());
  }
  std::vector<uint8_t> rows(uniq.size() * rb);
  std::vector<size_t> rpos(rec.size(), 0);
  std::vector<int64_t> miss;
  std::vector<uint32_t> miss_at, keep;  // keep: the rows not in the hot cache (the next recent entry)
  size_t hp = 0;
  uint64_t n_hot = 0, n_rec = 0;
  for (size_t j = 0; j < uniq.size(); ++j) {
    const int64_t id = uniq[j];
    uint8_t *dst = rows.data() + j * rb;
    if (hot) {
      const ptrdiff_t k = find_from(hot_ids_, &hp, id);
      if (k >= 0) {
        std::memcpy(dst, hot_rows_.data() + static_cast<size_t>(k) * rb, rb);
        ++n_hot;
        continue;
      }
    }
    keep.push_back(static_cast<uint32_t>(j));
    bool got = false;
    for (size_t r = rec.size(); r-- > 0 && !got;) {  // newest first
      const ptrdiff_t k = find_from(rec[r]->ids, &rpos[r], id);
      if (k >= 0) {
        std::memcpy(dst, rec[r]->rows.data() + static_cast<size_t>(k) * rb, rb);
        got = true;
      }
    }
    if (got) {
      ++n_rec;
      continue;
    }
    miss.push_back(id);
    miss_at.push_back(static_cast<uint32_t>(j));
  }
  if (!miss.empty()) {
    std::vector<uint8_t> buf(miss.size() * rb);
    rd.gather(miss.data(), miss.size(), buf.data());
    for (size_t j = 0; j < miss.size(); ++j) std::memcpy(rows.data() + static_cast<size_t>(miss_at[j]) * rb, buf.data() + j * rb, rb);
  }
  for (size_t i = 0; i < total; ++i) std::memcpy(codes + i * rb, rows.data() + static_cast<size_t>(run_of[i]) * rb, rb);
  if (recent_max_ && !keep.empty()) {
    auto e = std::make_shared<Recent>();
    e->ids.resize(keep.size());
    e->rows.resize(keep.size() * rb);
    for (size_t j = 0; j < keep.size(); ++j) {
      e->ids[j] = uniq[keep[j]];
      std::memcpy(e->rows.data() + j * rb, rows.data() + static_cast<size_t>(keep[j]) * rb, rb);
    }
    std::lock_guard<std::mutex> lk(recent_mu_);
    recent_.push_back(std::move(e));
    while (recent_.size() > recent_max_) recent_.pop_front();
  }
  st_rows_ += uniq.size();
  st_hot_ += n_hot;
  st_recent_ += n_rec;
  st_read_ += miss.size();
  return miss.size();
}

void PleTable::hot_fill(std::vector<uint32_t> ids, std::string sidecar) {
  // From the list's sidecar when it matches (a ~1 GiB sequential read), else one pass over the table in blocks of up
  // to 8 MiB (each from a hot row to the last hot row within 8 MiB of it), copying out the hot rows: for 8M of the 160M
  // rows a 21 GB sequential read instead of 8M random ones. The blocks leave the page cache behind it.
  const auto t0 = std::chrono::steady_clock::now();
  const size_t rb = row_bytes_, block_rows = (size_t{8} << 20) / rb;
  std::vector<uint8_t> rows(ids.size() * rb);
  const bool from_sidecar = hot_from_sidecar(sidecar, ids, rows);
  std::vector<uint8_t> buf(from_sidecar ? 0 : block_rows * rb);
  std::string err;
  size_t p = from_sidecar ? ids.size() : 0;  // next hot id
  int64_t first = 0;
  for (const auto &s : segs_) {
    if (from_sidecar) break;
    if (!err.empty() || hot_stop_) break;
    const int64_t end = first + s.rows;
    if (p < ids.size() && static_cast<int64_t>(ids[p]) < end) {
      const int fd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) {
        err = "open " + s.path + ": " + std::strerror(errno);
        break;
      }
      while (p < ids.size() && static_cast<int64_t>(ids[p]) < end && !hot_stop_) {
        // the block: from the next hot row to the last hot row within block_rows of it (sparse lists read little)
        const int64_t b0 = static_cast<int64_t>(ids[p]) - first, lim = first + std::min<int64_t>(b0 + static_cast<int64_t>(block_rows), s.rows);
        size_t q = p;
        while (q < ids.size() && static_cast<int64_t>(ids[q]) < lim) ++q;
        const size_t n = static_cast<size_t>(static_cast<int64_t>(ids[q - 1]) - first - b0 + 1);
        const off_t off = static_cast<off_t>(s.offset + static_cast<uint64_t>(b0) * rb);
        size_t got = 0;
        while (got < n * rb) {
          const ssize_t r = ::pread(fd, buf.data() + got, n * rb - got, off + static_cast<off_t>(got));
          if (r <= 0) break;
          got += static_cast<size_t>(r);
        }
        if (got != n * rb) {
          err = "short read of " + s.path;
          break;
        }
        (void)::posix_fadvise(fd, off, static_cast<off_t>(n * rb), POSIX_FADV_DONTNEED);
        const int64_t b1 = first + b0 + static_cast<int64_t>(n);
        for (; p < ids.size() && static_cast<int64_t>(ids[p]) < b1; ++p)
          std::memcpy(rows.data() + p * rb, buf.data() + static_cast<size_t>(static_cast<int64_t>(ids[p]) - first - b0) * rb, rb);
      }
      ::close(fd);
    }
    first = end;
  }
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const bool ok = err.empty() && !hot_stop_ && p == ids.size();
  if (ok) {
    hot_ids_ = std::move(ids);
    hot_rows_ = std::move(rows);
    hot_ready_.store(true, std::memory_order_release);
    std::fprintf(stderr, "ple: hot-row cache ready: %zu rows (%.2f GiB) in %.1f s (%s)\n", hot_ids_.size(),
                 static_cast<double>(hot_rows_.size()) / (1u << 30), sec, from_sidecar ? ("from " + sidecar).c_str() : "one scan of the table: no matching sidecar");
  } else if (!hot_stop_) {
    std::fprintf(stderr, "ple: hot-row cache off: the scan failed (%s)\n", err.empty() ? "rows missing" : err.c_str());
  }
  {
    std::lock_guard<std::mutex> lk(hot_mu_);
    hot_fill_s_ = sec;
    hot_sidecar_ = ok && from_sidecar;
    hot_done_ = true;
  }
  hot_cv_.notify_all();
}

namespace {
// The sidecar of a hot list: u32 "XPR1", u32 row bytes, u64 rows, u64 hash of the sorted ids, u64 the table's print,
// then the rows in ascending id order.
struct SidecarHead {
  uint32_t magic = 0x31525058u, row_bytes = 0;
  uint64_t n = 0, ids = 0, table = 0;
};
uint64_t fnv64(const void *p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
  const auto *b = static_cast<const uint8_t *>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
  return h;
}
bool read_full(int fd, uint8_t *dst, size_t n, uint64_t off) {
  size_t got = 0;
  while (got < n) {
    const ssize_t r = ::pread(fd, dst + got, n - got, static_cast<off_t>(off + got));
    if (r <= 0) return false;
    got += static_cast<size_t>(r);
  }
  return true;
}
}  // namespace

uint64_t PleTable::table_print() const {
  uint64_t h = fnv64(&L_.padded_rows, sizeof L_.padded_rows);
  h = fnv64(&row_bytes_, sizeof row_bytes_, h);
  h = fnv64(&fmt_, sizeof fmt_, h);
  for (const auto &s : segs_) {
    struct stat st{};
    const uint64_t size = ::stat(s.path.c_str(), &st) == 0 ? static_cast<uint64_t>(st.st_size) : 0;
    h = fnv64(&size, 8, h);
    h = fnv64(&s.offset, 8, h);
    h = fnv64(&s.rows, 8, h);
  }
  return h;
}

bool PleTable::read_row(int64_t id, uint8_t *dst) const {
  int64_t first = 0;
  for (const auto &s : segs_) {
    if (id < first + s.rows) {
      const int fd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) return false;
      const bool ok = read_full(fd, dst, row_bytes_, s.offset + static_cast<uint64_t>(id - first) * row_bytes_);
      ::close(fd);
      return ok;
    }
    first += s.rows;
  }
  return false;
}

bool PleTable::hot_from_sidecar(const std::string &path, const std::vector<uint32_t> &ids, std::vector<uint8_t> &rows) const {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  SidecarHead h, want;
  want.row_bytes = static_cast<uint32_t>(row_bytes_), want.n = ids.size();
  want.ids = fnv64(ids.data(), ids.size() * 4), want.table = table_print();
  bool ok = read_full(fd, reinterpret_cast<uint8_t *>(&h), sizeof h, 0) && h.magic == want.magic && h.row_bytes == want.row_bytes && h.n == want.n &&
            h.ids == want.ids && h.table == want.table;
  if (!ok) std::fprintf(stderr, "ple: hot-row sidecar %s does not match this list and table: scanning the table instead\n", path.c_str());
  ok = ok && read_full(fd, rows.data(), rows.size(), sizeof h);
  ::close(fd);
  // 16 rows (the first, the last, and evenly between) against the table itself
  std::vector<uint8_t> row(row_bytes_);
  for (int k = 0; ok && k < 16 && !ids.empty(); ++k) {
    const size_t i = (ids.size() - 1) * static_cast<size_t>(k) / 15;
    ok = read_row(ids[i], row.data()) && std::memcmp(row.data(), rows.data() + i * row_bytes_, row_bytes_) == 0;
    if (!ok) std::fprintf(stderr, "ple: hot-row sidecar %s: row %u differs from the table: scanning the table instead\n", path.c_str(), ids[i]);
  }
  return ok;
}

bool PleTable::save_hot(const std::string &path) const {
  if (!hot_ready_.load(std::memory_order_acquire)) return false;
  SidecarHead h;
  h.row_bytes = static_cast<uint32_t>(row_bytes_), h.n = hot_ids_.size();
  h.ids = fnv64(hot_ids_.data(), hot_ids_.size() * 4), h.table = table_print();
  const std::string part = path + ".part";
  std::FILE *f = std::fopen(part.c_str(), "wb");
  if (!f) return false;
  bool ok = std::fwrite(&h, sizeof h, 1, f) == 1 && std::fwrite(hot_rows_.data(), 1, hot_rows_.size(), f) == hot_rows_.size();
  ok = std::fclose(f) == 0 && ok;
  return ok && std::rename(part.c_str(), path.c_str()) == 0;
}

bool PleTable::wait_hot() const {
  std::unique_lock<std::mutex> lk(hot_mu_);
  hot_cv_.wait(lk, [&] { return hot_done_; });
  return hot_ready_.load(std::memory_order_acquire);
}

PleTable::CacheStats PleTable::cache_stats() const {
  CacheStats st;
  st.rows = st_rows_.load(), st.hot = st_hot_.load(), st.recent = st_recent_.load(), st.read = st_read_.load();
  if (hot_ready_.load(std::memory_order_acquire)) st.hot_rows = hot_ids_.size();
  std::lock_guard<std::mutex> lk(hot_mu_);
  st.fill_s = hot_fill_s_;
  st.sidecar = hot_sidecar_;
  return st;
}

size_t PleTable::read(const int64_t *ids, int n, uint8_t *codes) {
  return gather(*reader_, ids, static_cast<size_t>(n) * L_.heads, codes);
}

void PleTable::read_ahead(const int64_t *ids, int n, bool first) {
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
    if (first)
      ahead_q_.push_front(std::move(job));
    else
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
      gather(*ahead_reader_, job->ids.data(), job->ids.size(), codes.data());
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

bool PleTable::ahead_queued(const int64_t *ids, int n) const {
  const size_t total = static_cast<size_t>(n) * L_.heads;
  std::lock_guard<std::mutex> lk(ahead_mu_);
  for (const auto &a : ahead_q_)
    if (a->ids.size() >= total && std::equal(ids, ids + total, a->ids.begin())) return true;
  return false;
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
