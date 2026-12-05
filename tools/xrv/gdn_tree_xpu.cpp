// XRV adapter: replays a gdn.tree_core fixture (tools/xrv/gdn_tree_ref.cpp make) through the production GDN decode core
// (xrv::gdn_core: the 8-row tree instances; XEN_GDN_TREE_NOSAVE=1 in the environment picks the form without the saved
// state's shared memory) on one card: step a (the tree, accept 0, parity 0) and step b (one committing row replaying the
// accepted path, parity 1), on records as the engine sends them. It writes the core outputs, the committed S and the
// committed windows after each step to OUT_DIR, for gdn_tree_ref compare DIR OUT_DIR. Timing: step a's core over --repeat
// runs after --warmup (it is idempotent: accept 0 commits nothing new), device events, then step b once.
//
// xenithium-xrv-gdn-tree --fixture DIR --out-dir DIR [--warmup N] [--repeat N] [--device N]
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/linear_attention/gdn_xrv.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xrv_host.hpp"

namespace k = xenithium::kernels;
using namespace xrvh;

namespace {

[[noreturn]] void fail(const std::string &m) {
  std::fprintf(stderr, "xrv gdn tree: %s\n", m.c_str());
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
  int warmup = 3, repeat = 20, device = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--fixture") dir = v;
    else if (a == "--out-dir") out = v;
    else if (a == "--warmup") warmup = std::atoi(v.c_str());
    else if (a == "--repeat") repeat = std::atoi(v.c_str());
    else if (a == "--device") device = std::atoi(v.c_str());
    else fail("unknown flag " + a);
  }
  if (dir.empty() || out.empty() || warmup < 0 || repeat < 1) fail("--fixture DIR --out-dir DIR [--warmup N] [--repeat N] [--device N]");
  const std::vector<uint8_t> mb = read_file(dir + "/manifest.json");
  const std::string man(mb.begin(), mb.end());
  if (man.find("\"gdn.tree_core\"") == std::string::npos) fail(dir + " is not a gdn.tree_core fixture");

  k::GdnShape s;
  s.hidden = static_cast<int>(json_int(man, "hidden"));
  s.k_heads = static_cast<int>(json_int(man, "k_heads"));
  s.v_heads = static_cast<int>(json_int(man, "v_heads"));
  s.k_dim = static_cast<int>(json_int(man, "k_dim"));
  s.v_dim = static_cast<int>(json_int(man, "v_dim"));
  s.cards = 1;
  s.eps = 1e-6f;
  s.swish = false;
  const int R = static_cast<int>(json_int(man, "tree_rows")), node = static_cast<int>(json_int(man, "path_node"));
  if (s.k_dim != k::kGdnDim || s.v_dim != k::kGdnDim || s.k_heads < 1 || s.v_heads % s.k_heads || R < 1 || R > k::kGdnMaxRows || node < 0 || node >= R)
    fail("manifest shape");
  std::vector<int> par = {-1};
  const std::string ps = json_str(man, "tree_parents");
  for (const char *p = ps.c_str(); *p;) {
    par.push_back(std::atoi(p));
    while (*p && *p != ',') ++p;
    if (*p == ',') ++p;
  }
  if (static_cast<int>(par.size()) != R) fail("tree_parents");
  for (int j = 1; j < R; ++j)
    if (par[j] < 0 || par[j] >= j) fail("tree_parents: each an earlier row");
  std::vector<int> path;
  for (int a = node; a >= 0; a = par[a]) path.insert(path.begin(), a);
  const int H = s.hidden, QN = s.qkvz_n(), VW = s.val_w(), VH = s.vh(), CC = s.conv_ch();
  const size_t SE = k::gdn_S_elems(s), WE = k::gdn_win_elems(s);
  auto get = [&](const char *n, size_t bytes) {
    std::vector<uint8_t> b = read_tensor(dir, man, n, bytes);
    if (b.empty()) fail(std::string("tensor ") + n);
    return b;
  };
  const auto x = get("x", static_cast<size_t>(R + 1) * H * 2), proj = get("projections", static_cast<size_t>(R + 1) * QN * 2);
  const auto wa = get("in_proj_a", static_cast<size_t>(VH) * H * 2), wb = get("in_proj_b", static_cast<size_t>(VH) * H * 2);
  const auto conv = get("conv", static_cast<size_t>(CC) * 8), alog = get("a_log", VH * 2ull), dtb = get("dt_bias", VH * 2ull), norm = get("norm", s.v_dim * 2ull);
  const auto S0 = get("state", SE * 4), win0 = get("window", WE * 2);
  // the projections as the GEMM leaves them: fp32 holding bf16 values
  std::vector<float> yp(static_cast<size_t>(R + 1) * QN);
  for (size_t i = 0; i < yp.size(); ++i) {
    uint16_t b;
    std::memcpy(&b, &proj[i * 2], 2);
    yp[i] = bf16_val(b);
  }

  const std::vector<sycl::device> devs = sycl::device::get_devices(sycl::info::device_type::gpu);
  if (device < 0 || device >= static_cast<int>(devs.size())) fail("no GPU " + std::to_string(device));
  sycl::queue q(devs[device], sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
  auto dev = [&](size_t bytes, const void *src) {
    void *p = sycl::malloc_device(std::max<size_t>(bytes, 64), q);
    if (!p) fail("device allocation");
    if (src) q.memcpy(p, src, bytes);
    else q.memset(p, 0, std::max<size_t>(bytes, 64));
    return p;
  };
  using bf = k::gdn_bf16;
  k::GdnWeights w;
  w.qkvz.n = QN;
  w.qkvz.k = H;
  w.a = static_cast<const bf *>(dev(wa.size(), wa.data()));
  w.b = static_cast<const bf *>(dev(wb.size(), wb.data()));
  w.conv = static_cast<const bf *>(dev(conv.size(), conv.data()));
  w.a_log = static_cast<const bf *>(dev(alog.size(), alog.data()));
  w.dt_bias = static_cast<const bf *>(dev(dtb.size(), dtb.data()));
  w.norm = static_cast<const bf *>(dev(norm.size(), norm.data()));
  k::GdnState st;
  constexpr int LR = k::kGdnMaxRows;
  st.log_rows = LR;
  st.slot_S = SE;
  st.slot_win = WE;
  st.slot_y = static_cast<size_t>(LR) * QN;
  st.slot_ab = static_cast<size_t>(LR) * s.ab_n();
  st.S = static_cast<float *>(dev(SE * 4, S0.data()));
  for (int p = 0; p < 2; ++p) {
    st.win[p] = static_cast<bf *>(dev(WE * 2, win0.data()));  // step a (parity 0) reads win[1]; both hold the committed window
    st.y[p] = static_cast<float *>(dev(st.slot_y * 4, nullptr));
    st.ab[p] = static_cast<float *>(dev(st.slot_ab * 4, nullptr));
  }
  int32_t *rec = static_cast<int32_t *>(dev(k::kSegRec * 4ull, nullptr));
  st.seg = rec;
  st.tree = true;
  st.tree_S = static_cast<float *>(dev(k::gdn_tree_S_elems(s) * 4, nullptr));
  bf *xd = static_cast<bf *>(dev(x.size(), x.data()));
  float *yd = static_cast<float *>(dev(yp.size() * 4, yp.data()));
  bf *core = static_cast<bf *>(dev(static_cast<size_t>(k::kGdnMaxRows) * VW * 2, nullptr));
  q.wait_and_throw();

  auto set_rec = [&](int accept, int parity, uint64_t tw, uint64_t pw, uint64_t aux) {
    std::vector<int32_t> r(k::kSegRec, 0);
    r[k::kSegAccept] = accept;
    r[k::kSegParity] = parity;
    r[k::kSegSlot] = 0;
    k::rec_word_set(r.data(), k::kSegTree, k::kSegTreeHi, tw);
    k::rec_word_set(r.data(), k::kSegPath, k::kSegPathHi, pw);
    k::rec_word_set(r.data(), k::kSegTreeAux, k::kSegTreeAux2, aux);
    q.memcpy(rec, r.data(), r.size() * 4).wait();
  };
  auto save_bf = [&](const std::string &name, const void *src, size_t n) {
    std::vector<uint8_t> h(n);
    q.memcpy(h.data(), src, n).wait();
    if (!write_file(out + "/" + name, h.data(), h.size())) fail("cannot write " + out + "/" + name);
  };

  // step a: the tree
  uint64_t tw = k::kTreeFlag;
  for (int j = 1; j < R; ++j) tw |= static_cast<uint64_t>(par[j]) << (4 * j);
  const uint64_t aux = k::tree_aux_word(par.data(), R);
  set_rec(0, 0, tw, 0, aux);
  k::GdnState sa = st;
  sa.seg_rows = R;
  sa.accept_max = 0;
  sa.commit = R == 1;
  std::vector<double> ev;
  for (int it = 0; it < warmup + repeat; ++it) {
    sycl::event e = k::xrv::gdn_core(q, s, R, xd, w, sa, 0, yd, core);
    e.wait_and_throw();
    if (it >= warmup)
      ev.push_back((e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3);
  }
  save_bf("core_a.u16le", core, static_cast<size_t>(R) * VW * 2);
  save_bf("s_a.f32le", st.S, SE * 4);
  save_bf("win_a.u16le", st.win[0], WE * 2);

  // step b: one committing row accepting the path
  const uint64_t pw = k::tree_path_word(path.data(), static_cast<int>(path.size()));
  set_rec(static_cast<int>(path.size()), 1, 0, pw, 0);
  k::GdnState sb = st;
  sb.seg_rows = 1;
  sb.accept_max = static_cast<int>(path.size());
  sb.commit = true;
  sycl::event eb = k::xrv::gdn_core(q, s, 1, xd + static_cast<size_t>(R) * H, w, sb, 1, yd + static_cast<size_t>(R) * QN, core);
  eb.wait_and_throw();
  const double b_us = (eb.get_profiling_info<sycl::info::event_profiling::command_end>() - eb.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
  save_bf("core_b.u16le", core, static_cast<size_t>(VW) * 2);
  save_bf("s_b.f32le", st.S, SE * 4);
  save_bf("win_b.u16le", st.win[1], WE * 2);

  const char *ns = std::getenv("XEN_GDN_TREE_NOSAVE");
  std::printf("{\"fixture\": \"%s\", \"tree_rows\": %d, \"tree_word_hex\": \"%llx\", \"aux_hex\": \"%llx\", \"path_word_hex\": \"%llx\", \"XEN_GDN_TREE_NOSAVE\": \"%s\", "
              "\"device\": \"%s\", \"timing\": {\"step_a_core_us\": {\"median\": %.2f, \"p90\": %.2f, \"min\": %.2f}, \"step_b_core_us\": %.2f, \"warmup\": %d, \"repeat\": %d, "
              "\"scope\": \"one core launch, device events; v_heads %d (a TP2 card has 16)\"}}\n",
              dir.c_str(), R, static_cast<unsigned long long>(tw), static_cast<unsigned long long>(aux), static_cast<unsigned long long>(pw), ns ? ns : "",
              devs[device].get_info<sycl::info::device::name>().c_str(), pct(ev, 0.5), pct(ev, 0.9), pct(ev, 0.0), b_us, warmup, repeat, s.v_heads);
  return 0;
}
