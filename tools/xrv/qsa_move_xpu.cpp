// XRV adapter: replays a qsa.kv_move fixture (tools/xrv/qsa_move_ref.cpp make) through qsa_kv_move on one card: the
// fixture's two layers' caches (one slot), the accepted path, p0 and r0, as the engine's commit_batch calls it. Writes
// every moved array of each layer to OUT_DIR ({k,v,ks,vs,kc,ring}.l{0,1}.bin) for qsa_move_ref compare DIR OUT_DIR.
//
// xenithium-xrv-qsa-move --fixture DIR --out-dir DIR [--device N]
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/qsa.hpp"
#include "xrv_host.hpp"

namespace k = xenithium::kernels;
using namespace xrvh;

namespace {
[[noreturn]] void fail(const std::string &m) {
  std::fprintf(stderr, "xrv qsa move: %s\n", m.c_str());
  std::exit(1);
}
constexpr int kLayers = 2, kPage = 64, kStepRows = 64;
const char *kNames[] = {"k", "v", "ks", "vs", "kc", "ring"};
}  // namespace

int main(int argc, char **argv) {
  std::string dir, out;
  int device = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--fixture") dir = v;
    else if (a == "--out-dir") out = v;
    else if (a == "--device") device = std::atoi(v.c_str());
    else fail("unknown flag " + a);
  }
  if (dir.empty() || out.empty()) fail("--fixture DIR --out-dir DIR [--device N]");
  const std::vector<uint8_t> mb = read_file(dir + "/manifest.json");
  const std::string man(mb.begin(), mb.end());
  if (man.find("\"qsa.kv_move\"") == std::string::npos || json_int(man, "layers") != kLayers) fail(dir + " is not a qsa.kv_move fixture");
  const int P = static_cast<int>(json_int(man, "pool_pages")), p0 = static_cast<int>(json_int(man, "p0")), r0 = static_cast<int>(json_int(man, "r0"));
  k::QsaMove mv;
  const std::string ps = json_str(man, "path");
  for (const char *s = ps.c_str(); *s && mv.n < k::kTreeRows;) {
    mv.from[mv.n++] = std::atoi(s);
    while (*s && *s != ',') ++s;
    if (*s == ',') ++s;
  }
  if (P < 1 || mv.n < 1) fail("manifest");

  k::QsaShape s;
  s.hidden = 2048;
  s.q_heads = 16;
  s.kv_heads = 2;
  s.cards = 2;
  s.card = 0;
  s.kv = k::QsaKv::i8v4h;
  if (s.hkv() != 1 || s.kv_ways() != 1 || s.k_row_bytes() != 256 || s.v_row_bytes() != 128) fail("the shape is not the fixture's (1 kv head, int8-v4h, no split)");
  const size_t T = static_cast<size_t>(P) * kPage;
  const size_t bytes[6] = {T * 256, T * 128, T * 4, T * 16, static_cast<size_t>(P) * k::kQsaPageBlocks * k::kQsaIdxDim * 2, static_cast<size_t>(k::kQsaRing) * k::kQsaIdxDim * 2};

  const std::vector<sycl::device> devs = sycl::device::get_devices(sycl::info::device_type::gpu);
  if (device < 0 || device >= static_cast<int>(devs.size())) fail("no GPU " + std::to_string(device));
  sycl::queue q(devs[device], sycl::property_list{sycl::property::queue::in_order()});
  auto dev = [&](size_t n, const void *src) {
    void *p = sycl::malloc_device(std::max<size_t>(n, 64), q);
    if (!p) fail("device allocation");
    q.memcpy(p, src, n).wait();  // (the sources are loop-scoped host vectors: an async copy read them after they were freed)
    return p;
  };
  const auto pt = read_tensor(dir, man, "page_table", static_cast<size_t>(P) * 4);
  if (pt.empty()) fail("tensor page_table");
  const int32_t *pages = static_cast<const int32_t *>(dev(pt.size(), pt.data()));
  std::vector<k::QsaCache> caches(kLayers);
  std::vector<void *> arrays[kLayers];
  for (int l = 0; l < kLayers; ++l) {
    const std::string L = ".l" + std::to_string(l);
    for (int i = 0; i < 6; ++i) {
      const auto b = read_tensor(dir, man, std::string(kNames[i]) + L, bytes[i]);
      if (b.empty()) fail(std::string("tensor ") + kNames[i] + L);
      arrays[l].push_back(dev(b.size(), b.data()));
    }
    const auto tk = read_tensor(dir, man, "tkc" + L, static_cast<size_t>(kStepRows) * k::kQsaIdxDim * 2);
    if (tk.empty()) fail("tensor tkc" + L);
    k::QsaCache &c = caches[l];
    c.k = static_cast<uint8_t *>(arrays[l][0]);
    c.v = static_cast<uint8_t *>(arrays[l][1]);
    c.ks = static_cast<float *>(arrays[l][2]);
    c.vs = static_cast<float *>(arrays[l][3]);
    c.kc = static_cast<k::qsa_bf16 *>(arrays[l][4]);
    c.ring = static_cast<k::qsa_bf16 *>(arrays[l][5]);
    c.tkc = static_cast<k::qsa_bf16 *>(dev(tk.size(), tk.data()));
    c.pages = pages;
    c.max_tokens = static_cast<int>(T);
    c.slot_pages = P;
  }
  q.wait_and_throw();
  k::qsa_kv_move(q, s, caches.data(), kLayers, 0, p0, r0, mv);
  q.wait_and_throw();
  for (int l = 0; l < kLayers; ++l)
    for (int i = 0; i < 6; ++i) {
      std::vector<uint8_t> h(bytes[i]);
      q.memcpy(h.data(), arrays[l][i], h.size()).wait();
      const std::string f = out + "/" + kNames[i] + ".l" + std::to_string(l) + ".bin";
      if (!write_file(f, h.data(), h.size())) fail("cannot write " + f);
    }
  std::printf("{\"fixture\": \"%s\", \"path\": \"%s\", \"p0\": %d, \"r0\": %d, \"layers\": %d, \"device\": \"%s\"}\n", dir.c_str(), ps.c_str(), p0, r0, kLayers,
              devs[device].get_info<sycl::info::device::name>().c_str());
  return 0;
}
