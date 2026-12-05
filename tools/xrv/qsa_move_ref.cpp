// XRV: the accept / commit path's cache move after a tree step, qsa_kv_move (qsa.hpp), host side, at Qwen4's QSA shape on
// one TP2 card (1 kv head, int8-v4h: K int8 + an fp32 scale per token, V int4 + 8 bf16 scales per token; no KV split by
// tokens). Two layers' caches in one call (one slot, its pages permuted in the pool). The accepted path's per-position state
// moves to the chain's positions: for every x with from[x] != x, the K / V codes and their scales from position
// p0 + from[x] to p0 + x, the raw index key ring entry (p0 + from[x]) % 16 -> (p0 + x) % 16, and the pool's compressed key
// of the block that position p0 + x closes = the step's tkc[r0 + from[x]].
// The golden is this file's restatement, applied in path order. Its arrays are stored as SHA-256 in the manifest; compare
// recomputes them for the diagnosis. The comparison is exact.
// Also checked: the step's accept words for the path (rows.hpp tree_path_word, tree_path_moves), as the engine writes them.
//
//   qsa_move_ref make DIR ID P0 R0 PATH SEED    PATH: the accepted step rows, "0,4,5,6"
//   qsa_move_ref cpu DIR
//   qsa_move_ref compare DIR OUT_DIR            OUT_DIR/{k,v,ks,vs,kc,ring}.l{0,1}.bin after the device's move
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "xrv_host.hpp"

using namespace xrvh;

namespace {

constexpr int kLayers = 2, kPages = 6, kPage = 64, kKRow = 256, kVRow = 128, kVsBytes = 16, kID = 128, kRing = 16, kCompress = 4, kPageBlocks = 16;
constexpr int kStepRows = 64;  // tkc rows (rows.hpp kMaxRows)
constexpr int kTreeRowsMax = 13;  // qsa.hpp kQsaTreeRows (16 ring entries - 3)

struct Cache {
  std::vector<uint8_t> k, v, ks, vs, kc, ring, tkc;  // bytes: [pages][64][256], [pages][64][128], [pages][64] f32, [pages][64] x 16, [pages][16][128] bf16, [16][128] bf16, [64][128] bf16
};
struct Fx {
  int p0 = 0, r0 = 0;
  std::vector<int> path;  // from[x]
  std::vector<int32_t> pages;
  Cache c[kLayers];
};
const char *kNames[] = {"k", "v", "ks", "vs", "kc", "ring"};
std::vector<uint8_t> &arr(Cache &c, int i) { return i == 0 ? c.k : i == 1 ? c.v : i == 2 ? c.ks : i == 3 ? c.vs : i == 4 ? c.kc : c.ring; }
const std::vector<uint8_t> &arr(const Cache &c, int i) { return arr(const_cast<Cache &>(c), i); }
size_t bytes_of(int i) {
  const size_t T = static_cast<size_t>(kPages) * kPage;
  return i == 0 ? T * kKRow : i == 1 ? T * kVRow : i == 2 ? T * 4 : i == 3 ? T * kVsBytes : i == 4 ? static_cast<size_t>(kPages) * kPageBlocks * kID * 2 : static_cast<size_t>(kRing) * kID * 2;
}

// the move, restated
void move(Fx &f) {
  auto slot = [&](int p) { return static_cast<size_t>(f.pages[p / kPage]) * kPage + p % kPage; };
  for (Cache &c : f.c)
    for (int x = 1; x < static_cast<int>(f.path.size()); ++x) {
      const int fx = f.path[x];
      if (fx == x) continue;
      const size_t s = slot(f.p0 + fx), d = slot(f.p0 + x);
      std::copy_n(&c.k[s * kKRow], kKRow, &c.k[d * kKRow]);
      std::copy_n(&c.v[s * kVRow], kVRow, &c.v[d * kVRow]);
      std::copy_n(&c.ks[s * 4], 4, &c.ks[d * 4]);
      std::copy_n(&c.vs[s * kVsBytes], kVsBytes, &c.vs[d * kVsBytes]);
      std::copy_n(&c.ring[static_cast<size_t>((f.p0 + fx) % kRing) * kID * 2], kID * 2, &c.ring[static_cast<size_t>((f.p0 + x) % kRing) * kID * 2]);
      if ((f.p0 + x + 1) % kCompress == 0) {
        const int blk = (f.p0 + x) / kCompress;
        const size_t kr = static_cast<size_t>(f.pages[blk / kPageBlocks]) * kPageBlocks + blk % kPageBlocks;
        std::copy_n(&c.tkc[static_cast<size_t>(f.r0 + fx) * kID * 2], kID * 2, &c.kc[kr * kID * 2]);
      }
    }
}
uint64_t path_word(const std::vector<int> &p) {  // rows.hpp tree_path_word
  uint64_t w = 0;
  bool chain = true;
  for (size_t r = 0; r < p.size(); ++r) w |= static_cast<uint64_t>(p[r]) << (4 * r), chain &= p[r] == static_cast<int>(r);
  return chain ? 0ull : (w | 1ull);
}

Fx make(int p0, int r0, const std::vector<int> &path, uint64_t seed) {
  Fx f;
  f.p0 = p0, f.r0 = r0, f.path = path;
  Rng g(seed);
  f.pages.resize(kPages);
  for (int i = 0; i < kPages; ++i) f.pages[i] = i;
  for (int i = kPages - 1; i > 0; --i) std::swap(f.pages[i], f.pages[g.next() % (i + 1)]);
  for (Cache &c : f.c) {
    for (int i = 0; i < 6; ++i) {
      std::vector<uint8_t> &a = arr(c, i);
      a.resize(bytes_of(i));
      for (auto &b : a) b = static_cast<uint8_t>(g.next());
    }
    c.tkc.resize(static_cast<size_t>(kStepRows) * kID * 2);
    for (auto &b : c.tkc) b = static_cast<uint8_t>(g.next());
  }
  return f;
}
bool valid(const Fx &f) {
  if (f.path.empty() || f.path[0] != 0 || f.p0 < 0 || f.r0 < 0) return false;
  for (size_t x = 1; x < f.path.size(); ++x)
    if (f.path[x] <= f.path[x - 1] || f.path[x] >= kTreeRowsMax) return false;
  return f.r0 + f.path.back() < kStepRows && f.p0 + f.path.back() < kPages * kPage && static_cast<int>(f.path.size()) <= kTreeRowsMax;
}
std::string join(const std::vector<int> &v) {
  std::string s;
  for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
  return s;
}

int cmd_make(const std::string &dir, const std::string &id, int p0, int r0, const char *ps, uint64_t seed) {
  std::vector<int> path;
  for (const char *s = ps; *s;) {
    path.push_back(std::atoi(s));
    while (*s && *s != ',') ++s;
    if (*s == ',') ++s;
  }
  Fx f = make(p0, r0, path, seed);
  if (!valid(f)) return std::fprintf(stderr, "a path from 0, strictly increasing rows below %d, inside the pool\n", kTreeRowsMax), 2;
  std::vector<Tensor> ts = {tensor("page_table", "page_table.i32le", "int32", {kPages}, f.pages)};
  for (int l = 0; l < kLayers; ++l) {
    const std::string L = ".l" + std::to_string(l);
    for (int i = 0; i < 6; ++i)
      ts.push_back(tensor(std::string(kNames[i]) + L, std::string(kNames[i]) + L + ".bin", "uint8", {static_cast<int>(bytes_of(i))}, arr(f.c[l], i)));
    ts.push_back(tensor("tkc" + L, "tkc" + L + ".bin", "uint8", {kStepRows * kID * 2}, f.c[l].tkc));
  }
  const std::string tj = write_tensors(dir, ts);
  if (tj.empty()) return 1;
  Fx g = f;
  move(g);
  std::string ex;
  int moved_bytes = 0;
  for (int l = 0; l < kLayers; ++l)
    for (int i = 0; i < 6; ++i) {
      const auto &a = arr(g.c[l], i);
      for (size_t b = 0; b < a.size(); ++b) moved_bytes += a[b] != arr(f.c[l], i)[b];
      ex += std::string(ex.empty() ? "" : ", ") + "\"" + kNames[i] + ".l" + std::to_string(l) + "\": \"" + sha256_hex(a.data(), a.size()) + "\"";
    }
  const uint64_t pw = path_word(path);
  char op[768];
  std::snprintf(op, sizeof op,
                "\"layers\": %d, \"pool_pages\": %d, \"slot\": 0, \"kv\": \"int8-v4h\", \"q_heads\": 16, \"kv_heads\": 2, \"cards\": 2, \"local_kv_heads\": 1, \"p0\": %d, \"r0\": %d, "
                "\"path\": \"%s\", \"accept_words\": {\"kSegAccept\": %zu, \"path_word_hex\": \"%llx\", \"tree_path_moves\": %s}, \"expected_sha256\": {",
                kLayers, kPages, p0, r0, join(path).c_str(), path.size(), static_cast<unsigned long long>(pw), pw != 0 ? "true" : "false");
  const std::string man = "{\n  \"schema\": \"org.xenithium.xrv.fixture\",\n  \"schema_version\": 2,\n  \"fixture_id\": \"" + id +
                          "\",\n  \"kernel\": {\"id\": \"qsa.kv_move\", \"version\": 1, \"implementation\": \"xenithium::kernels::qsa_kv_move\"},\n  \"operation\": {" + op + ex + "}" +
                          "},\n  \"tp\": {\"rank\": 0, \"size\": 2},\n  \"masks\": [],\n  \"mutable_state\": [\"k, v, ks, vs, kc, ring of each layer: moved in place (expected_sha256)\"],\n"
                          "  \"model_fingerprint\": {\"model\": \"none (synthetic)\", \"shape\": \"Qwen4-35B-A3B QSA, one TP2 card: 1 kv head, int8-v4h\"},\n"
                          "  \"runtime_fingerprint\": {\"generator\": \"tools/xrv/qsa_move_ref.cpp make\"},\n"
                          "  \"reference\": {\"independent\": true, \"source\": \"qsa.hpp's qsa_kv_move semantics restated (qsa_move_ref.cpp move), path order\", \"tolerance\": \"exact\"},\n"
                          "  \"provenance\": {\"origin\": \"synthetic\", \"seed\": " + std::to_string(seed) + "},\n  \"tensors\": {\n" + tj + "  }\n}\n";
  if (!write_file(dir + "/manifest.json", man.data(), man.size())) return 1;
  std::printf("fixture %s: path %s at p0 %d (r0 %d), %d bytes move; path word %llx\n", dir.c_str(), join(path).c_str(), p0, r0, moved_bytes, static_cast<unsigned long long>(pw));
  return 0;
}

bool load(const std::string &dir, Fx &f, std::string &man) {
  const std::vector<uint8_t> mb = read_file(dir + "/manifest.json");
  man.assign(mb.begin(), mb.end());
  if (man.find("\"qsa.kv_move\"") == std::string::npos || json_int(man, "layers") != kLayers || json_int(man, "pool_pages") != kPages) return false;
  f.p0 = static_cast<int>(json_int(man, "p0"));
  f.r0 = static_cast<int>(json_int(man, "r0"));
  f.path.clear();
  const std::string ps = json_str(man, "path");
  for (const char *s = ps.c_str(); *s;) {
    f.path.push_back(std::atoi(s));
    while (*s && *s != ',') ++s;
    if (*s == ',') ++s;
  }
  if (!valid(f)) return false;
  bool ok = true;
  auto get = [&](const std::string &n, size_t bytes) {
    auto b = read_tensor(dir, man, n, bytes);
    ok &= !b.empty();
    return b;
  };
  f.pages = as_vec<int32_t>(get("page_table", kPages * 4));
  for (int l = 0; l < kLayers; ++l) {
    const std::string L = ".l" + std::to_string(l);
    for (int i = 0; i < 6; ++i) arr(f.c[l], i) = get(std::string(kNames[i]) + L, bytes_of(i));
    f.c[l].tkc = get("tkc" + L, static_cast<size_t>(kStepRows) * kID * 2);
  }
  return ok;
}

int cmd_cpu(const std::string &dir) {
  Fx f;
  std::string man;
  if (!load(dir, f, man)) return std::fprintf(stderr, "%s: not a valid qsa.kv_move fixture\n", dir.c_str()), 1;
  Fx g = f;
  move(g);
  bool ok = true;
  for (int l = 0; l < kLayers; ++l)
    for (int i = 0; i < 6; ++i) {
      const auto &a = arr(g.c[l], i);
      ok &= sha256_hex(a.data(), a.size()) == json_str(man, std::string(kNames[i]) + ".l" + std::to_string(l), man.find("\"expected_sha256\""));
    }
  const uint64_t pw = path_word(f.path);
  ok &= std::strtoull(json_str(man, "path_word_hex").c_str(), nullptr, 16) == pw && static_cast<size_t>(json_int(man, "kSegAccept")) == f.path.size();
  std::printf("%s: qsa_kv_move, path %s at %d; the golden %s; accept words (accept %zu, path word %llx, moves %s) %s\n%s\n", dir.c_str(), join(f.path).c_str(), f.p0,
              ok ? "reproduced" : "does NOT reproduce", f.path.size(), static_cast<unsigned long long>(pw), pw ? "yes" : "no", ok ? "match" : "", ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}

int cmd_compare(const std::string &dir, const std::string &out) {
  Fx f;
  std::string man;
  if (!load(dir, f, man)) return std::fprintf(stderr, "%s: not a valid qsa.kv_move fixture\n", dir.c_str()), 1;
  Fx g = f;
  move(g);
  int bad = 0;
  for (int l = 0; l < kLayers; ++l)
    for (int i = 0; i < 6; ++i) {
      const std::string n = std::string(kNames[i]) + ".l" + std::to_string(l);
      const auto dev = read_file(out + "/" + n + ".bin");
      const auto &want = arr(g.c[l], i);
      if (dev.size() != want.size()) {
        std::printf("  %s: %zu bytes, want %zu\n", n.c_str(), dev.size(), want.size());
        ++bad;
        continue;
      }
      size_t diff = 0, first = 0, unmoved = 0;
      for (size_t b = 0; b < want.size(); ++b)
        if (dev[b] != want[b]) {
          if (!diff++) first = b;
          unmoved += dev[b] == arr(f.c[l], i)[b];
        }
      if (diff) {
        std::printf("  %s: %zu bytes differ (first at %zu; %zu of them still hold the input)\n", n.c_str(), diff, first, unmoved);
        ++bad;
      }
    }
  std::printf("%s vs %s: qsa_kv_move, path %s at %d: %s\n%s\n", out.c_str(), dir.c_str(), join(f.path).c_str(), f.p0, bad ? "arrays differ" : "every array == the golden",
              bad ? "FAIL" : "ok");
  return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char **argv) {
  const std::string c = argc > 1 ? argv[1] : "";
  if (c == "make" && argc == 8) return cmd_make(argv[2], argv[3], std::atoi(argv[4]), std::atoi(argv[5]), argv[6], std::strtoull(argv[7], nullptr, 10));
  if (c == "cpu" && argc == 3) return cmd_cpu(argv[2]);
  if (c == "compare" && argc == 4) return cmd_compare(argv[2], argv[3]);
  std::fprintf(stderr,
               "usage: qsa_move_ref make DIR ID P0 R0 PATH SEED   (PATH: accepted step rows, 0,4,5,6)\n"
               "       qsa_move_ref cpu DIR\n"
               "       qsa_move_ref compare DIR OUT_DIR\n");
  return 2;
}
