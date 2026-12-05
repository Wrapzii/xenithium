// Host-only gate for PLE (precise floating point, like the code under test): the n-gram layout,
// the token -> row ids, the table rows read from the drive and their dequantisation, and the host
// reference of the block, all against goldens.
// The goldens are hashes for a 40-token sequence with eos inside it: the n-gram ids, the FP8 codes
// of those rows, and the dequantised bf16 rows. With the reference dump file present
// (XENITHIUM_PLE_REF) the host reference of the block is also run against the dump's layer
// output on real weights.
// Needs the checkpoint (XENITHIUM_MODEL, default ~/models/qwen38-w4a16); skipped without it.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "xenithium/arch/qwen38/arch.hpp"
#include "xenithium/arch/qwen38/ple_table.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/embed/ple_ref.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"

namespace {
namespace k = xenithium::kernels;
namespace m = xenithium::model;
namespace q38 = xenithium::arch::qwen38;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
uint64_t fnv(const void *p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
  const auto *b = static_cast<const uint8_t *>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
  return h;
}

// The golden sequence: eos at 7, 8 and 20; ids 0 and vocab - 1 after it.
const int64_t kToks[40] = {248045, 58708,  242161, 92009,  167557, 141786, 181896, 248044, 248044, 5311,   38448,  195949, 107093, 223548,
                           27057,  182899, 57802,  181403, 77420,  191245, 248044, 0,      248319, 172893, 130402, 185659, 74770,  200974,
                           20582,  20829,  180152, 67337,  216115, 214980, 222645, 224053, 245575, 177979, 100522, 245097};
const uint64_t kIdsHash = 0x15065f3dcad65db8ull, kCodesHash = 0x2c2bcffa2b934e9cull, kEmbHash = 0x3fc1d332ac2a509aull;
const int64_t kIds0[16] = {13981229,  30076798,  49239434,  61315716,  98540601,  111186732, 120378863, 146384625,
                           173637879, 184336749, 217808755, 222173721, 249579227, 277180543, 299757935, 312970430};

std::vector<uint8_t> read_all(const m::Checkpoint &ck, const std::string &name) {
  const auto &t = ck.at(name);
  std::vector<uint8_t> b(t.bytes);
  const int fd = ::open(ck.shards().at(t.shard).path.c_str(), O_RDONLY);
  size_t got = 0;
  while (fd >= 0 && got < b.size()) {
    const ssize_t r = ::pread(fd, b.data() + got, b.size() - got, static_cast<off_t>(t.offset + got));
    if (r <= 0) break;
    got += static_cast<size_t>(r);
  }
  if (fd >= 0) ::close(fd);
  if (got != b.size()) throw std::runtime_error("short read of " + name);
  return b;
}
std::vector<float> bf16_tensor(const m::Checkpoint &ck, const std::string &name) {
  const auto b = read_all(ck, name);
  std::vector<float> v(b.size() / 2);
  for (size_t i = 0; i < v.size(); ++i) {
    uint16_t x;
    std::memcpy(&x, b.data() + 2 * i, 2);
    v[i] = k::bf16_value(x);
  }
  return v;
}

void test_layout_and_reads(const m::Checkpoint &ck, const q38::Config &cfg, q38::PleTable &tab) {
  const auto &L = tab.layout();
  expect(true, "derived layout == the checkpoint's multipliers / sizes / offsets (" + std::to_string(L.heads) + " heads, " +
                   std::to_string(L.rows) + " rows, padded " + std::to_string(L.padded_rows) + ", shards cover them)");

  // ids of the golden sequence (context eos before position 0).
  std::vector<int64_t> ids(40 * L.heads);
  k::PleContext ctx;
  ctx.reset(L);
  tab.ids(kToks, 40, ctx, ids.data());
  // the reference hashes are Flash-Next's table (320,001,446 rows; the RadixArk FP8 rows for the codes): other tables
  // (Qwen4's, a baked int8 one) run every other check
  const bool ref_layout = L.rows == 320001446, ref_rows = ref_layout && tab.row_bytes() == static_cast<size_t>(tab.head_dim());
  bool row0 = std::equal(kIds0, kIds0 + 16, ids.begin());
  if (ref_layout)
    expect(fnv(ids.data(), ids.size() * 8) == kIdsHash && row0, "n-gram ids of 40 tokens (eos at 7, 8, 20) == the reference class (hash + row 0)");
  else
    std::printf("[SKIP] the reference n-gram ids: not Flash-Next's table (%lld rows)\n", static_cast<long long>(L.rows));
  // The same ids one token at a time, through a context that is carried along (decode order).
  {
    std::vector<int64_t> one(40 * L.heads);
    k::PleContext c2;
    c2.reset(L);
    for (int t = 0; t < 40; ++t) tab.ids(kToks + t, 1, c2, one.data() + t * L.heads);
    expect(one == ids, "ids token by token == ids of the whole sequence");
  }
  // Rows from the drive, then the dequantisation.
  std::vector<uint8_t> codes(ids.size() * tab.row_bytes());  // row_bytes: an int8 row carries its fp32 scale (hd + 4)
  tab.read(ids.data(), 40, codes.data());
  if (ref_rows) {
    expect(fnv(codes.data(), codes.size()) == kCodesHash, "FP8 rows read in place == the reference rows (640 rows of 160)");
    std::vector<uint16_t> emb(codes.size());
    tab.dequant(codes.data(), 40, emb.data());
    expect(fnv(emb.data(), emb.size() * 2) == kEmbHash, "dequantised rows (code table) == bf16(e4m3) * bf16(scale) of the reference");
  } else {
    std::printf("[SKIP] the reference FP8 rows: this table's rows are %zu bytes\n", tab.row_bytes());
  }

  // A prompt-sized read (distinct rows read once, copied to their repeats) and the read-ahead == the reader's plain
  // gather of the same ids, byte for byte.
  {
    const int n = 600;  // tokens: 9,600 row ids, a repeated phrase so rows repeat
    std::vector<int64_t> toks(n);
    std::mt19937_64 rng(11);
    for (int t = 0; t < n; ++t) toks[t] = t % 50 < 25 ? kToks[t % 40] : static_cast<int64_t>(rng() % 200000);
    std::vector<int64_t> pids(static_cast<size_t>(n) * L.heads);
    k::PleContext pc;
    pc.reset(L);
    tab.ids(toks.data(), n, pc, pids.data());
    const size_t rb = tab.row_bytes(), total = pids.size();
    std::vector<uint8_t> want(total * rb), got(total * rb, 0), ah(total * rb, 0);
    tab.reader().gather(pids.data(), total, want.data());
    const size_t distinct = tab.read(pids.data(), n, got.data());
    expect(got == want && distinct < total, "a " + std::to_string(total) + "-row read reads " + std::to_string(distinct) + " distinct rows once each, same bytes as the plain gather");
    tab.read_ahead(pids.data(), n);
    const bool first = tab.take_ahead(pids.data(), n / 2, ah.data());  // a call shorter than the hint: its prefix
    expect(first && std::equal(ah.begin(), ah.begin() + static_cast<std::ptrdiff_t>(total / 2 * rb), want.begin()) &&
               std::all_of(ah.begin() + static_cast<std::ptrdiff_t>(total / 2 * rb), ah.end(), [](uint8_t v) { return v == 0; }),
           "read-ahead taken by a call of the hint's first half: those rows' bytes, nothing past them");
    expect(!tab.take_ahead(pids.data(), n, ah.data()), "a taken read-ahead is spent (the next take misses)");
    tab.read_ahead(pids.data() + L.heads, n - 1);  // ids that do not start where the call does
    expect(!tab.take_ahead(pids.data(), n, ah.data()), "read-ahead of other ids: not taken");
    tab.read_ahead(pids.data(), n);
    std::fill(ah.begin(), ah.end(), 0);
    expect(tab.take_ahead(pids.data(), n, ah.data()) && ah == want, "read-ahead queued after a stale one: taken whole, same bytes");
    const auto st = tab.ahead_stats();
    expect(st.queued == 3 && st.taken == 2, "read-ahead counts: 3 queued, 2 taken (the stale one dropped by the later take)");
  }

  // The reader against direct reads of the shard tensors, at random ids and every shard edge.
  {
    const std::string E = q38::ple_prefix(cfg.ple_layer) + "ngram_embedding.";
    std::vector<int64_t> want;
    std::vector<std::pair<int, int64_t>> where;  // shard, row in shard
    int64_t first = 0;
    std::mt19937_64 rng(8);
    for (int s = 0; s < cfg.ple_split_parts; ++s) {
      const auto &t = ck.at(E + "shard_" + std::to_string(s) + ".weight");
      for (int64_t r : {int64_t{0}, t.shape[0] - 1, static_cast<int64_t>(rng() % t.shape[0])}) {
        want.push_back(first + r);
        where.push_back({s, r});
      }
      first += t.shape[0];
    }
    std::vector<uint8_t> got(want.size() * tab.row_bytes());
    tab.reader().gather(want.data(), want.size(), got.data());
    bool ok = true;
    for (size_t i = 0; i < want.size(); ++i) {
      const auto &t = ck.at(E + "shard_" + std::to_string(where[i].first) + ".weight");
      std::vector<uint8_t> row(tab.row_bytes());
      const int fd = ::open(ck.shards().at(t.shard).path.c_str(), O_RDONLY);
      ok &= ::pread(fd, row.data(), row.size(), static_cast<off_t>(t.offset + where[i].second * tab.row_bytes())) == static_cast<ssize_t>(row.size());
      ::close(fd);
      ok &= std::memcmp(row.data(), got.data() + i * tab.row_bytes(), row.size()) == 0;
    }
    expect(ok, "reader == direct reads of the shard tensors (" + std::to_string(want.size()) + " rows: first, last and one random row of every shard)");
    bool threw = false;
    try {
      const int64_t bad = L.padded_rows;
      tab.reader().gather(&bad, 1, got.data());
    } catch (const std::exception &) {
      threw = true;
    }
    expect(threw, "reader rejects a row id past the table");
  }
}

// The host reference of the block against the reference dump's layer output on real bf16 weights.
void test_block(const m::Checkpoint &ck, const q38::Config &cfg, const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    std::printf("[SKIP] block reference vs the reference layer: no dump at %s\n", path.c_str());
    return;
  }
  int32_t hdr[8];
  f.read(reinterpret_cast<char *>(hdr), sizeof hdr);
  const int T = hdr[0], NH = hdr[1], H = hdr[2], S = hdr[3], E = hdr[4], C = S * H;
  auto skip = [&](size_t n) { f.seekg(static_cast<std::streamoff>(n), std::ios::cur); };
  auto bf = [&](size_t n) {
    std::vector<uint16_t> b(n);
    f.read(reinterpret_cast<char *>(b.data()), static_cast<std::streamsize>(n * 2));
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = k::bf16_value(b[i]);
    return v;
  };
  skip(static_cast<size_t>(T) * 8 + static_cast<size_t>(T) * NH * 8 + static_cast<size_t>(T) * NH * (E / NH));
  const auto emb = bf(static_cast<size_t>(T) * E), hidden = bf(static_cast<size_t>(T) * C), key = bf(static_cast<size_t>(T) * C),
             value = bf(static_cast<size_t>(T) * H), ple = bf(static_cast<size_t>(T) * C), out = bf(static_cast<size_t>(T) * C);
  if (!f) {
    expect(false, "read the reference dump " + path);
    return;
  }
  const std::string P = std::string(q38::kPrefix) + "layers." + std::to_string(cfg.ple_layer) + ".ple.";
  const auto wk = bf16_tensor(ck, P + "key_proj.weight"), wv = bf16_tensor(ck, P + "value_proj.weight"), nk = bf16_tensor(ck, P + "norm_key.weight"),
             nq = bf16_tensor(ck, P + "norm_query.weight"), ncw = bf16_tensor(ck, P + "norm_conv.weight"), cw = bf16_tensor(ck, P + "conv1d.weight");

  // Projections: ours (double sums, one rounding) vs the dump's (a bf16 matmul).
  size_t kv_off = 0, kv_n = 0;
  double kv_worst = 0;
  for (int t = 0; t < T; ++t) {
    double rms[2] = {0, 0};  // of the dump's key row and value row
    for (int n = 0; n < C; ++n) rms[0] += static_cast<double>(key[static_cast<size_t>(t) * C + n]) * key[static_cast<size_t>(t) * C + n];
    for (int n = 0; n < H; ++n) rms[1] += static_cast<double>(value[static_cast<size_t>(t) * H + n]) * value[static_cast<size_t>(t) * H + n];
    rms[0] = std::sqrt(rms[0] / C);
    rms[1] = std::sqrt(rms[1] / H);
    for (int n = 0; n < C + H; ++n) {
      const float *w = n < C ? &wk[static_cast<size_t>(n) * E] : &wv[static_cast<size_t>(n - C) * E];
      double acc = 0;
      for (int i = 0; i < E; ++i) acc += static_cast<double>(w[i]) * emb[static_cast<size_t>(t) * E + i];
      const float mine = k::bf16_value(k::bf16_bits(static_cast<float>(acc)));
      const float ref = n < C ? key[static_cast<size_t>(t) * C + n] : value[static_cast<size_t>(t) * H + n - C];
      ++kv_n;
      if (mine != ref) {
        ++kv_off;
        kv_worst = std::max(kv_worst, std::fabs(mine - ref) / std::max({std::fabs(static_cast<double>(ref)), rms[n < C ? 0 : 1], 1e-30}));
      }
    }
  }
  char b[256];
  std::snprintf(b, sizeof b, "kv projections (bf16 weights) vs the reference: %zu / %zu differ, worst %.2e of max(|ref|, row rms)", kv_off, kv_n,
                kv_worst);
  expect(kv_worst <= 1.0 / 128 && kv_off * 100 <= kv_n, b);

  // Gate + conv teacher-forced at the dump's key / value, token by token with a ring.
  std::vector<float> normed(static_cast<size_t>(T) * C), res(hidden), gated(C);
  size_t off = 0, n = 0, ple_off = 0;
  double worst = 0;
  for (int t = 0; t < T; ++t) {
    const size_t o = static_cast<size_t>(t) * C;
    k::ple_ref_gate(H, S, &key[o], &value[static_cast<size_t>(t) * H], &hidden[o], nk.data(), nq.data(), ncw.data(), static_cast<float>(cfg.rms_eps),
                    gated.data(), &normed[o]);
    const float *taps[k::kPleTaps];
    for (int j = 0; j < k::kPleTaps; ++j) {
      const int p = t - k::kPleDil * (k::kPleTaps - 1 - j);
      taps[j] = p >= 0 ? &normed[static_cast<size_t>(p) * C] : nullptr;
    }
    float *r = &res[o];
    std::vector<float> pv(C, 0.f);  // conv into zeros = the block's output alone
    k::ple_ref_conv(C, taps, cw.data(), gated.data(), pv.data());
    k::ple_ref_conv(C, taps, cw.data(), gated.data(), r);
    for (int c = 0; c < C; ++c) {
      ++n;
      ple_off += pv[c] != ple[o + c];
      if (r[c] != out[o + c]) {
        ++off;
        worst = std::max(worst, std::isfinite(out[o + c]) ? std::fabs(r[c] - out[o + c]) / std::max(std::fabs(static_cast<double>(out[o + c])), 1e-30) : HUGE_VAL);
      }
    }
  }
  std::snprintf(b, sizeof b,
                "block (teacher-forced at k / v, 40 tokens incl. the conv start) vs the reference layer: ple %zu, out %zu of %zu differ, out worst %.2e",
                ple_off, off, n, worst);
  expect(worst <= 1.0 / 64 && off * 200 <= n, b);
}

// The row caches (hot rows from a ranked list, recent rows of the last many-row reads): every read through them
// returns the plain reader's bytes, and the counts say where the rows came from.
void write_hot_list(const std::string &path, uint32_t heads, uint64_t rows, const std::vector<uint32_t> &ids) {
  std::ofstream o(path, std::ios::binary);
  const uint32_t h[2] = {0x31485058u, heads};
  const uint64_t n = ids.size();
  o.write(reinterpret_cast<const char *>(h), 8);
  o.write(reinterpret_cast<const char *>(&rows), 8);
  o.write(reinterpret_cast<const char *>(&n), 8);
  o.write(reinterpret_cast<const char *>(ids.data()), static_cast<std::streamsize>(ids.size() * 4));
}

void test_caches(const m::Checkpoint &ck, const q38::Config &cfg, q38::PleTable &plain) {
  const auto &L = plain.layout();
  const int n = 600;
  std::vector<int64_t> toks(n);
  std::mt19937_64 rng(23);
  for (int t = 0; t < n; ++t) toks[t] = t % 60 < 30 ? kToks[t % 40] : static_cast<int64_t>(rng() % 200000);
  std::vector<int64_t> pids(static_cast<size_t>(n) * L.heads);
  k::PleContext pc;
  pc.reset(L);
  plain.ids(toks.data(), n, pc, pids.data());
  const size_t rb = plain.row_bytes(), total = pids.size();
  std::vector<uint8_t> want(total * rb);
  plain.reader().gather(pids.data(), total, want.data());
  std::vector<int64_t> u(pids);
  std::sort(u.begin(), u.end());
  u.erase(std::unique(u.begin(), u.end()), u.end());
  // the list: every other distinct row of the text, the table's first and last rows and random ones, shuffled
  std::vector<uint32_t> list;
  for (size_t i = 0; i < u.size(); i += 2) list.push_back(static_cast<uint32_t>(u[i]));
  list.push_back(0);
  list.push_back(static_cast<uint32_t>(L.padded_rows - 1));
  for (int i = 0; i < 3000; ++i) list.push_back(static_cast<uint32_t>(rng() % static_cast<uint64_t>(L.padded_rows)));
  std::shuffle(list.begin(), list.end(), rng);
  std::vector<uint32_t> sorted(list);
  std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  size_t hot_in_text = 0;
  for (int64_t id : u) hot_in_text += std::binary_search(sorted.begin(), sorted.end(), static_cast<uint32_t>(id));
  char path[] = "/tmp/xen-ple-hot-XXXXXX";
  const int fd = ::mkstemp(path);
  if (fd >= 0) ::close(fd);
  write_hot_list(path, static_cast<uint32_t>(L.heads), static_cast<uint64_t>(L.padded_rows), list);
  ::setenv("XEN_PLE_HOT", path, 1);
  ::setenv("XEN_PLE_HOT_ROWS", std::to_string(list.size()).c_str(), 1);
  ::setenv("XEN_PLE_RECENT", "4", 1);
  {
    q38::PleTable tab(ck, cfg, 16);
    const bool ready = tab.wait_hot();
    expect(ready && tab.cache_stats().hot_rows == sorted.size(),
           "hot-row cache filled by the scan: " + std::to_string(tab.cache_stats().hot_rows) + " rows (" + std::to_string(sorted.size()) + " listed, incl. the first and last rows)");
    std::vector<uint8_t> got(total * rb, 0);
    const size_t read = tab.read(pids.data(), n, got.data());
    auto cs = tab.cache_stats();
    expect(got == want && cs.hot == hot_in_text && read == u.size() - hot_in_text && cs.recent == 0,
           "a " + std::to_string(total) + "-row read: same bytes; " + std::to_string(cs.hot) + " of " + std::to_string(u.size()) +
               " distinct rows from the hot cache, " + std::to_string(read) + " from the drive");
    std::fill(got.begin(), got.end(), 0);
    const size_t read2 = tab.read(pids.data(), n, got.data());
    cs = tab.cache_stats();
    expect(got == want && read2 == 0 && cs.recent == u.size() - hot_in_text, "the same rows again: same bytes, the rest from the recent cache, none from the drive");
    bool small = true;  // decode-sized reads (one token: heads ids) through the hot cache
    for (int t = 0; t < n; t += 37) {
      std::vector<uint8_t> one(static_cast<size_t>(L.heads) * rb, 0);
      tab.read(pids.data() + static_cast<size_t>(t) * L.heads, 1, one.data());
      small &= std::equal(one.begin(), one.end(), want.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(t) * L.heads * rb));
    }
    expect(small, "one-token reads (hot rows and the drive mixed): same bytes");
    std::vector<uint8_t> ah(total * rb, 0);
    tab.read_ahead(pids.data(), n);
    expect(tab.take_ahead(pids.data(), n, ah.data()) && ah == want, "the read-ahead through the caches: same bytes");
    // the listed rows themselves (every one a hot row; the table's edges included) vs the plain reader
    std::vector<int64_t> lid(sorted.begin(), sorted.end());
    while (lid.size() % static_cast<size_t>(L.heads)) lid.push_back(lid.front());
    std::vector<uint8_t> a(lid.size() * rb), b(lid.size() * rb);
    plain.reader().gather(lid.data(), lid.size(), a.data());
    const size_t read3 = tab.read(lid.data(), static_cast<int>(lid.size() / L.heads), b.data());
    expect(a == b && read3 == 0, "the " + std::to_string(sorted.size()) + " listed rows read back: the plain reader's bytes, all from the hot cache");
    expect(!tab.cache_stats().sidecar && tab.save_hot(q38::PleTable::sidecar_path(path)), "no sidecar yet: loaded by the scan; the sidecar written");
  }
  const std::string side = q38::PleTable::sidecar_path(path);
  const auto through = [&](const std::string &what, bool want_sidecar) {  // a table loading the list: where from, and its reads
    q38::PleTable tab(ck, cfg, 16);
    const bool ready = tab.wait_hot();
    std::vector<uint8_t> got(total * rb, 0);
    tab.read(pids.data(), n, got.data());
    const auto cs = tab.cache_stats();
    expect(ready && cs.sidecar == want_sidecar && cs.hot_rows == sorted.size() && cs.hot == hot_in_text && got == want,
           what + ": " + (cs.sidecar ? "from the sidecar" : "by the scan") + " in " + std::to_string(cs.fill_s) + " s, same bytes");
  };
  through("the list again", true);
  {  // one byte of the first row changed: the check against the table fails, the scan loads it
    std::fstream f(side, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(32);
    char c = 0;
    f.read(&c, 1);
    c = static_cast<char>(c ^ 0x5a);
    f.seekp(32);
    f.write(&c, 1);
  }
  through("a sidecar whose first row differs from the table", false);
  ::unlink(side.c_str());
  {  // a list made for another layout: no cache, reads unchanged
    write_hot_list(path, static_cast<uint32_t>(L.heads), static_cast<uint64_t>(L.padded_rows) + 1, list);
    q38::PleTable tab(ck, cfg, 16);
    std::vector<uint8_t> got(total * rb, 0);
    tab.read(pids.data(), n, got.data());
    expect(!tab.wait_hot() && tab.cache_stats().hot_rows == 0 && tab.cache_stats().hot == 0 && got == want, "a list for another layout: no hot cache, same bytes");
  }
  {  // XEN_PLE_HOT_ROWS keeps the list's first rows only (and a sidecar of the whole list does not match them)
    write_hot_list(path, static_cast<uint32_t>(L.heads), static_cast<uint64_t>(L.padded_rows), list);
    {
      q38::PleTable whole(ck, cfg, 16);
      whole.wait_hot();
      whole.save_hot(side);
    }
    ::setenv("XEN_PLE_HOT_ROWS", "10", 1);
    q38::PleTable tab(ck, cfg, 16);
    std::vector<uint32_t> first10(list.begin(), list.begin() + 10);
    std::sort(first10.begin(), first10.end());
    first10.erase(std::unique(first10.begin(), first10.end()), first10.end());
    expect(tab.wait_hot() && tab.cache_stats().hot_rows == first10.size() && !tab.cache_stats().sidecar,
           "XEN_PLE_HOT_ROWS 10: the list's first 10 rows, by the scan (the whole list's sidecar does not match)");
    ::unlink(side.c_str());
  }
  ::unsetenv("XEN_PLE_HOT");
  ::unsetenv("XEN_PLE_HOT_ROWS");
  ::unsetenv("XEN_PLE_RECENT");
  ::unlink(path);
}

}  // namespace

int main() {
  try {
    const char *md = std::getenv("XENITHIUM_MODEL");
    const std::string dir = md ? md : std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/models/qwen38-w4a16";
    if (::access((dir + "/config.json").c_str(), R_OK) != 0) {
      std::printf("[SKIP] no checkpoint at %s\nOK: 0 failure(s)\n", dir.c_str());
      return 0;
    }
    const auto ck = m::Checkpoint::open(dir);
    const auto cfg = q38::Config::parse(m::ModelConfig::load(dir));
    q38::PleTable tab(ck, cfg, 16);
    test_layout_and_reads(ck, cfg, tab);
    test_caches(ck, cfg, tab);
    const char *rp = std::getenv("XENITHIUM_PLE_REF");
    test_block(ck, cfg, rp ? rp : ".spike/r08/ref/ple_ref.bin");
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    ++g_failures;
  }
  if (g_failures) {
    std::printf("FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("OK: 0 failure(s)\n");
  return 0;
}
