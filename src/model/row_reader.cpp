#include "xenithium/model/row_reader.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cerrno>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>

namespace xenithium::model {

namespace {
// RowReader::claim_ packs the job number above the row index (a gather's rows fit 32 bits)
constexpr int kJobShift = 32;
constexpr uint64_t kRowMask = (uint64_t{1} << kJobShift) - 1;
}  // namespace

RowReader::RowReader(std::vector<Segment> segs, size_t row_bytes, int threads) : row_bytes_(row_bytes) {
  if (row_bytes == 0) throw std::runtime_error("row reader: row_bytes is 0");
  std::map<std::string, int> fds;  // one descriptor per file
  for (auto &s : segs) {
    auto it = fds.find(s.path);
    if (it == fds.end()) {
      const int fd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) throw std::runtime_error("row reader: open " + s.path + ": " + std::strerror(errno));
      // random rows: no readahead (a 128 KiB window per 128 B row fills the page cache with neighbours and, under host
      // memory pressure, evicts the rows that repeat)
      (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
      it = fds.emplace(s.path, fd).first;
      paths_.push_back(s.path);
    }
    segs_.push_back(Seg{it->second, s.offset, rows_, s.rows});
    rows_ += s.rows;
  }
  for (int t = 1; t < std::max(1, threads); ++t) workers_.emplace_back([this] { work(); });
}

RowReader::~RowReader() {
  {
    std::lock_guard<std::mutex> g(mu_);
    stop_ = true;
  }
  cv_job_.notify_all();
  for (auto &t : workers_) t.join();
  std::vector<int> closed;
  for (const auto &s : segs_)
    if (std::find(closed.begin(), closed.end(), s.fd) == closed.end()) {
      ::close(s.fd);
      closed.push_back(s.fd);
    }
}

void RowReader::read_one(size_t i) {
  const int64_t id = ids_[i];
  if (id < 0 || id >= rows_) {
    if (!failed_.exchange(true)) error_ = "row reader: id " + std::to_string(id) + " out of range";
    return;
  }
  // Segments are few (one per table shard); binary search by first row.
  size_t lo = 0, hi = segs_.size();
  while (hi - lo > 1) {
    const size_t mid = (lo + hi) / 2;
    if (segs_[mid].first <= id) lo = mid;
    else hi = mid;
  }
  const Seg &s = segs_[lo];
  const uint64_t off = s.offset + static_cast<uint64_t>(id - s.first) * row_bytes_;
  uint8_t *dst = out_ + i * row_bytes_;
  size_t got = 0;
  int tries = 0;
  while (got < row_bytes_) {
    const ssize_t r = ::pread(s.fd, dst + got, row_bytes_ - got, static_cast<off_t>(off + got));
    if (r <= 0) {
      const int e = r < 0 ? errno : 0;
      if (e == EINTR) continue;
      // transient failures (EAGAIN / EIO under memory pressure or a drive hiccup, a short read at a busy moment): a few
      // retries with a growing pause before the gather fails
      if (++tries <= kRetries) {
        retries_.fetch_add(1, std::memory_order_relaxed);
        std::this_thread::sleep_for(std::chrono::milliseconds(2 << tries));
        continue;
      }
      if (!failed_.exchange(true))
        error_ = "row reader: " + std::string(r < 0 ? std::strerror(e) : "short read") + " on row " + std::to_string(id) + " after " +
                 std::to_string(kRetries) + " retries";
      return;
    }
    got += static_cast<size_t>(r);
  }
}

void RowReader::work() {
  uint64_t seen = 0;
  for (;;) {
    size_t n = 0;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_job_.wait(lk, [&] { return stop_ || gen_ != seen; });
      if (stop_) return;
      seen = gen_;
      n = n_;
    }
    size_t mine = 0;
    for (size_t i = 0; claim(seen, n, &i);) {
      read_one(i);
      ++mine;
    }
    if (mine && done_.fetch_add(mine) + mine == n) {
      std::lock_guard<std::mutex> g(mu_);
      cv_done_.notify_all();
    }
  }
}

bool RowReader::claim(uint64_t job, size_t n, size_t *row) {
  const uint64_t tag = job << kJobShift;
  uint64_t c = claim_.load();
  while ((c & ~kRowMask) == tag && (c & kRowMask) < n)
    if (claim_.compare_exchange_weak(c, c + 1)) {
      *row = static_cast<size_t>(c & kRowMask);
      return true;
    }
  return false;
}

void RowReader::gather(const int64_t *ids, size_t n, uint8_t *out) {
  if (n == 0) return;
  const auto t0 = std::chrono::steady_clock::now();
  if (n > kRowMask) throw std::runtime_error("row reader: " + std::to_string(n) + " rows in one gather (at most 2^32 - 1)");
  uint64_t job = 0;
  {
    std::lock_guard<std::mutex> g(mu_);
    ids_ = ids;
    out_ = out;
    n_ = n;
    done_ = 0;
    failed_ = false;
    job = ++gen_;
    claim_ = job << kJobShift;
  }
  cv_job_.notify_all();
  size_t mine = 0;
  for (size_t i = 0; claim(job, n, &i);) {
    read_one(i);
    ++mine;
  }
  done_.fetch_add(mine);
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return done_.load() >= n; });
  }
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  ++gathers_;
  gather_ms_ += ms;
  max_ms_ = std::max(max_ms_, ms);
  if (ms >= slow_ms_) {
    ++slow_;
    // a slow gather is what makes a card's wait for the step's rows time out: say so (at most once per 64 slow ones)
    if ((slow_ - 1) % 64 == 0)
      std::fprintf(stderr, "row reader: slow gather, %zu rows in %.1f ms (%llu slow of %llu gathers, %llu retried reads, worst %.1f ms)\n", n, ms,
                   static_cast<unsigned long long>(slow_), static_cast<unsigned long long>(gathers_),
                   static_cast<unsigned long long>(retries_.load()), max_ms_);
  }
  if (failed_) throw std::runtime_error(error_);
}

RowReader::Stats RowReader::stats() const {
  Stats st;
  st.gathers = gathers_, st.slow = slow_, st.retries = retries_.load();
  st.mean_ms = gathers_ ? gather_ms_ / static_cast<double>(gathers_) : 0;
  st.max_ms = max_ms_;
  return st;
}

void RowReader::drop_cache() const {
  for (const auto &s : segs_) {
    (void)::posix_fadvise(s.fd, 0, 0, POSIX_FADV_DONTNEED);
  }
}

}  // namespace xenithium:model
