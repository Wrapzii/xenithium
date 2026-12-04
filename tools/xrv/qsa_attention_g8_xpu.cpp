// XRV adapter: replays a qsa.attention.g8 fixture (tools/xrv/qsa_pf_emu.cpp make) through the production QSA attention
// and merge (xrv::qsa_attention: attn_kv + merge_kv) on one card, at the decode tiling (--tiles 1) or the prefill's
// (--tiles 8; XEN_QSA_PF_XMX in the environment picks the SIMD kernel or an integer XMX form), and writes the o_proj
// input as output.u16le. No model, no projections, no selection: the fixture's q, gates, selection and cache.
// Correctness: qsa_pf_emu compare DIR OUT (the fixture's float64 golden and tolerance). Timing: device events from the
// attention's start to the merge's end over --repeat runs after --warmup, and host wall per run (launch + wait).
//
// xenithium-xrv-qsa-attention-g8 --fixture DIR --output FILE [--tiles 1|8] [--warmup N] [--repeat N] [--device N]
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/qsa_xrv_attn.hpp"

namespace k = xenithium::kernels;

namespace {

std::vector<uint8_t> read_file(const std::string &p) {
  std::vector<uint8_t> v;
  FILE *f = std::fopen(p.c_str(), "rb");
  if (!f) return v;
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  v.resize(n > 0 ? static_cast<size_t>(n) : 0);
  if (n > 0 && std::fread(v.data(), 1, v.size(), f) != v.size()) v.clear();
  std::fclose(f);
  return v;
}
long long json_int(const std::string &s, const std::string &key) {
  const size_t at = s.find("\"" + key + "\":");
  return at == std::string::npos ? -1 : std::atoll(s.c_str() + at + key.size() + 3);
}
std::string json_str(const std::string &s, const std::string &key, size_t after) {
  size_t at = s.find("\"" + key + "\": \"", after);
  if (at == std::string::npos) return "";
  at += key.size() + 5;
  return s.substr(at, s.find('"', at) - at);
}
[[noreturn]] void fail(const std::string &m) {
  std::fprintf(stderr, "xrv qsa attention g8: %s\n", m.c_str());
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
  int tiles = k::kQsaPfTiles, warmup = 3, repeat = 20, device = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--fixture") dir = v;
    else if (a == "--output") out = v;
    else if (a == "--tiles") tiles = std::atoi(v.c_str());
    else if (a == "--warmup") warmup = std::atoi(v.c_str());
    else if (a == "--repeat") repeat = std::atoi(v.c_str());
    else if (a == "--device") device = std::atoi(v.c_str());
    else fail("unknown flag " + a);
  }
  if (dir.empty() || out.empty() || (tiles != 1 && tiles != k::kQsaPfTiles) || warmup < 0 || repeat < 1) fail("--fixture DIR --output FILE [--tiles 1|8] [--warmup N] [--repeat N]");
  const std::vector<uint8_t> mb = read_file(dir + "/manifest.json");
  const std::string man(mb.begin(), mb.end());
  if (man.find("\"qsa.attention.g8\"") == std::string::npos) fail(dir + " is not a qsa.attention.g8 fixture");
  const int rows = static_cast<int>(json_int(man, "rows")), p0 = static_cast<int>(json_int(man, "first_position")), P = static_cast<int>(json_int(man, "pool_pages"));
  const std::string kvn = json_str(man, "kv", man.find("\"quantization\""));
  const uint64_t tw = std::strtoull(json_str(man, "tree_word_hex", 0).c_str(), nullptr, 16);  // a draft tree step (one segment)
  if (tw && (tiles != 1 || rows > k::kTreeRows)) fail("a tree fixture replays the decode tiling (--tiles 1), at most 16 rows");
  if (rows < 1 || p0 < 0 || P < 1 || (kvn != "int8-v4" && kvn != "int8-v4h")) fail("manifest dimensions / kv");
  constexpr int kD = k::kQsaDim, kG = 8, kPage = k::kQsaPage;
  auto tensor = [&](const char *name, size_t bytes) {
    const std::string file = json_str(man, "file", man.find(std::string("\"") + name + "\": {", man.find("\"tensors\"")));
    if (file.empty() || file.find('/') != std::string::npos) fail(std::string("tensor ") + name);
    std::vector<uint8_t> b = read_file(dir + "/" + file);
    if (b.size() != bytes) fail(std::string("tensor ") + name + " size");
    return b;
  };
  const size_t T = static_cast<size_t>(P) * kPage, QE = static_cast<size_t>(rows) * kG * kD;
  const auto query = tensor("query", QE * 2), gate = tensor("gate", QE * 2), pages = tensor("page_table", P * 4ull);
  const auto keys = tensor("keys", T * kD), kscale = tensor("key_scales", T * 4), values = tensor("values", T * kD / 2), vscale = tensor("value_scales", T * 16);
  const auto sel = tensor("selected_ids", static_cast<size_t>(rows) * k::kQsaTopBlocks * 4), seln = tensor("selected_counts", rows * 4ull);

  k::QsaShape s;
  s.hidden = 2048;
  s.q_heads = 16;
  s.kv_heads = 2;
  s.cards = 2;
  s.card = 0;
  s.kv = kvn == "int8-v4h" ? k::QsaKv::i8v4h : k::QsaKv::i8v4;
  const std::vector<sycl::device> devs = sycl::device::get_devices(sycl::info::device_type::gpu);
  if (device < 0 || device >= static_cast<int>(devs.size())) fail("no GPU " + std::to_string(device));
  sycl::queue q(devs[device], sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
  auto dev = [&](size_t bytes, const void *src) {
    void *p = sycl::malloc_device(std::max<size_t>(bytes, 64), q);
    if (!p) fail("device allocation");
    if (src) q.memcpy(p, src, bytes);
    else q.memset(p, 0, bytes);
    return p;
  };
  k::QsaCache c;
  c.k = static_cast<uint8_t *>(dev(keys.size(), keys.data()));
  c.v = static_cast<uint8_t *>(dev(values.size(), values.data()));
  c.ks = static_cast<float *>(dev(kscale.size(), kscale.data()));
  c.vs = static_cast<float *>(dev(vscale.size(), vscale.data()));
  c.pages = static_cast<const int32_t *>(dev(pages.size(), pages.data()));
  c.max_tokens = static_cast<int>(T);
  c.slot_pages = P;
  const int ldy = s.qkv_n();
  std::vector<float> y(static_cast<size_t>(rows) * ldy, 0.f);
  for (int r = 0; r < rows; ++r)
    for (int h = 0; h < kG; ++h)
      for (int d = 0; d < kD; ++d) {
        uint16_t b;
        std::memcpy(&b, &gate[((static_cast<size_t>(r) * kG + h) * kD + d) * 2], 2);
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        std::memcpy(&y[static_cast<size_t>(r) * ldy + h * 2 * kD + kD + d], &u, 4);
      }
  k::QsaScratch sc;
  sc.q = static_cast<k::qsa_bf16 *>(dev(query.size(), query.data()));
  sc.y = static_cast<float *>(dev(y.size() * 4, y.data()));
  sc.sel = static_cast<int32_t *>(dev(sel.size(), sel.data()));
  sc.sel_n = static_cast<int32_t *>(dev(seln.size(), seln.data()));
  sc.part = static_cast<float *>(dev(static_cast<size_t>(rows) * s.hkv() * k::kQsaTiles * kG * (kD + 16) * 4, nullptr));
  sc.attn = static_cast<k::qsa_bf16 *>(dev(QE * 2, nullptr));
  // records: stride 0 (one int: row 0's position, rows consecutive on slot 0), or one tree segment's kSegRec ints
  std::vector<int32_t> recs(k::kSegRec, 0);
  recs[k::kSegPos] = p0;
  if (tw) k::rec_word_set(recs.data(), k::kSegTree, k::kSegTreeHi, tw);
  const int32_t *rec = static_cast<const int32_t *>(dev(recs.size() * 4, recs.data()));
  const int stride = tw ? k::kSegRec : 0, seg_rows = tw ? rows : 0;
  q.wait_and_throw();

  std::vector<double> ev_ms, wall_ms;
  for (int it = 0; it < warmup + repeat; ++it) {
    const auto t0 = std::chrono::steady_clock::now();
    const k::QsaEvents e = k::xrv::qsa_attention(q, s, rows, c, rec, stride, seg_rows, sc, ldy, tiles, tw != 0);
    e.merge.wait_and_throw();
    const auto t1 = std::chrono::steady_clock::now();
    if (it < warmup) continue;
    const uint64_t a = e.attn.get_profiling_info<sycl::info::event_profiling::command_start>();
    const uint64_t b = e.merge.get_profiling_info<sycl::info::event_profiling::command_end>();
    ev_ms.push_back((b - a) * 1e-6);
    wall_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::vector<uint16_t> o(QE);
  q.memcpy(o.data(), sc.attn, QE * 2).wait();
  FILE *f = std::fopen(out.c_str(), "wb");
  if (!f || std::fwrite(o.data(), 2, o.size(), f) != o.size() || std::fclose(f) != 0) fail("cannot write " + out);
  const char *xm = std::getenv("XEN_QSA_PF_XMX");
  std::printf("{\"fixture\": \"%s\", \"rows\": %d, \"first_position\": %d, \"kv\": \"%s\", \"tiles\": %d, \"tree_word_hex\": \"%llx\", \"XEN_QSA_PF_XMX\": \"%s\", \"device\": \"%s\", "
              "\"timing\": {\"device_event_ms\": {\"median\": %.4f, \"p90\": %.4f, \"min\": %.4f}, \"host_wall_ms\": {\"median\": %.4f, \"p90\": %.4f}, "
              "\"warmup\": %d, \"repeat\": %d, \"scope\": \"attention + merge, H2D / D2H excluded\"}}\n",
              dir.c_str(), rows, p0, kvn.c_str(), tiles, static_cast<unsigned long long>(tw), xm ? xm : "", devs[device].get_info<sycl::info::device::name>().c_str(), pct(ev_ms, 0.5), pct(ev_ms, 0.9),
              pct(ev_ms, 0.0), pct(wall_ms, 0.5), pct(wall_ms, 0.9), warmup, repeat);
  return 0;
}
