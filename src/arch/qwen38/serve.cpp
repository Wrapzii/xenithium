// Xenithium · Qwen3.8 Flash-Next's serving backend: TP2 + EP2 (its experts spread over both cards), TP4, or TP1 on one
// card (every expert whole); the hot-expert placement, the MTP drafter checkpoint (--mtp, TP2), step graphs recorded
// ahead for every QSA bound bucket.
#include "xenithium/arch/qwen38/serve.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <span>
#include <sstream>
#include <string_view>

#include "xenithium/arch/common/vision.hpp"
#include "xenithium/arch/qwen38/model.hpp"
#include "xenithium/arch/qwen38/step_model.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/arch/qwen38/experts.hpp"
#include "xenithium/kernels/gemm/onednn_pf.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/util/host_mem.hpp"

namespace xenithium::arch::qwen38 {

namespace {

constexpr int kDenseOneDnnRows = 1024;  // rows per call from which the int8 trunk runs on oneDNN

// The rows a decode step may carry when --step-rows is 0 (the model's default). Four cards take the 64-row shape: the
// budget follows the stream count (StepModelAdapter::step_rows_at: 16 rows below 6 streams, 32 from 6, 64 from 9), so
// few streams keep their narrow steps. Its cost is the 64-row step's scratch (plan(): 0.42 GiB per card, 3-4 % of the
// KV pool's tokens). One and two cards keep 16 (their wider steps are opt-in).
constexpr int kDefaultStepRows = kernels::kStepRows16, kDefaultStepRowsTp4 = kernels::kMaxRows;
int step_rows_of(const serve::Options &o) { return o.step_rows_or(o.tp == 4 ? kDefaultStepRowsTp4 : kDefaultStepRows); }

// The prefill experts' form when --prefill-moe is auto. Four cards take W4A8: their block kernels read int8 x and h on
// s8 x s4 DPAS (prompt read +3.1..3.4 % over w4a16 at 32K-128K, KL to the reference 0.038 against w4a16's 0.047). Two
// cards keep w4a16: their W4A8 blocks read the prompt at the same speed (the cold experts' reads set the pace there) and
// change the numerics. One card's W4A8 is the older per-segment form, slower than the W4A16 blocks.
std::string_view prefill_moe_of(const serve::Options &o) {
  if (o.prefill_moe != "auto") return o.prefill_moe;
  return o.tp == 4 ? "w4a8" : "w4a16";
}

// --vision 1 (serve::vision_plan): the tower's VRAM kept free through the reserve while the hot experts fill the cards;
// the tower loads after the model.
serve::VisionPlan vision_plan(const serve::Options &o, const model::ModelConfig &cfg) { return serve::vision_plan(o, cfg, o.tp); }

// --graph-gib auto: the graphs the warm-up and the record-ahead (up to 64K) hold at 8 slots, ~10 MiB each per card (the
// 2M-token 8-slot MTP launch: ~1.3 GiB from the end of the load to the end of the record-ahead)
constexpr double kGraphGiBAuto = 1.25;
double graph_gib_of(const serve::Options &o) { return !o.graphs ? 0.0 : o.graph_gib >= 0 ? o.graph_gib : kGraphGiBAuto; }

ModelOptions model_options(const serve::Options &o, const model::ModelConfig &cfg) {
  if (o.prefill_gemm == "onednn-all")  // (qwen35's int4 trunk only; this arch's trunk is int8)
    throw serve::OptionError("--prefill-gemm onednn-all: every int4 prefill GEMM on oneDNN is built for the dense 27B (qwen35); arch qwen38 takes onednn|esimd");
  ModelOptions mo;
  mo.slots = o.slots;
  mo.step_rows_cap = step_rows_of(o) > kernels::kStepRows32 ? kernels::kMaxRows : 0;  // 64-row steps (four cards)
  mo.context = o.context;
  mo.yarn_tiers = o.yarn_tiers == "on";  // YaRN per request past the trained positions
  // int8-v4h: int8-v4 with V rotated per 32-dim block (the QSA kernels' own value, QsaKv::i8v4h); k4v4: K and V 4-bit
  // (rotated, a bf16 scale per 32 dims; the checkpoints' KV was trained for NVFP4)
  mo.kv = o.kv == "bf16"       ? kernels::QsaKv::bf16
          : o.kv == "int8-v4"  ? kernels::QsaKv::i8v4
          : o.kv == "int8-v4h" ? kernels::QsaKv::i8v4h
          : o.kv == "k4v4"     ? kernels::QsaKv::k4v4
                               : kernels::QsaKv::i8;
  if (o.kv == "k4v4" && o.tp == 4)  // Flash-Next on four cards: 6 q heads per card and kv head
    throw serve::OptionError("--kv k4v4: the 4-bit K attention is built for 12 or 8 q heads per card and kv head (--tp 1 or 2)");
  if (o.kv_split == "tokens" && kernels::qsa_kv_vrot(mo.kv))
    throw serve::OptionError("--kv " + o.kv + ": the rotated KV is not built for the KV split by tokens (--kv-split heads)");
  if (o.kv_split == "tokens" && o.tp != 4)  // two cards per kv head: four cards (2 kv heads)
    throw serve::OptionError("--kv-split tokens: the two cards of a kv head split its tokens, so it needs four cards (--tp 4); at --tp " +
                             std::to_string(o.tp) + " each card holds whole kv heads");
  mo.kv_split = o.kv_split == "tokens" ? kernels::QsaKvSplit::tokens : kernels::QsaKvSplit::heads;
  // The MTP layer's KV in the target's dtype; its KV per token as a target QSA layer's (bf16: 1,088 B per card).
  mo.mtp_kv = mo.kv;
  mo.hot = o.hot > 0 ? o.hot : -1;  // 0 = measured from the free VRAM
  // the tower's VRAM and the graphs' stay free for them: the placement leaves --reserve free once both are in
  mo.reserve_gib = o.reserve_gib + vision_plan(o, cfg).max_gib() + graph_gib_of(o);
  mo.graph_floor_gib = o.reserve_gib;  // graph recordings keep --reserve free (Model::graph_room, the record-ahead)
  mo.graphs = o.graphs;
  mo.prefill_graphs = o.prefill_graphs;
  mo.prefill_chunk = o.prefill_chunk > 0 ? o.prefill_chunk : 4096;
  mo.prefill_moe_a8 = prefill_moe_of(o) == "w4a8";
  mo.prefill_moe_bias = o.prefill_moe == "w4a16-fast";
  mo.prefill_dense_a8 = o.prefill_dense == "w8a8" || o.prefill_dense == "w8a8-row";
  mo.prefill_dense_a8_row = o.prefill_dense == "w8a8-row";
  mo.decode_wire_bf16 = o.decode_wire == "bf16";    // auto = fp32 (a numerics change: opt-in)
  mo.prefill_wire_bf16 = o.prefill_wire == "bf16";  // auto = fp32 (a numerics change: opt-in)
  // --prefill-gemm onednn = the int8 trunk's prefill calls of >= kDenseOneDnnRows rows on oneDNN (same bits), only with
  // prefill chunks of >= 2 x kDenseOneDnnRows rows (below, the per-call repack outweighs it)
  mo.prefill_dense_onednn = o.prefill_gemm == "onednn" && mo.prefill_chunk >= 2 * kDenseOneDnnRows ? kDenseOneDnnRows : 0;
  mo.decode_moe_a8 = o.decode_moe == "auto" ? -1 : o.decode_moe == "w4a8" ? 1 : 0;
  mo.prefill_cold_stage = o.prefill_cold_stage;
  mo.prefill_fetch = o.prefill_fetch;
  mo.ple_dir = o.ple_dir;  // --ple-dir: the n-gram table from another folder (empty: the model's)
  mo.kv_lend = o.kv_lend == "on", mo.kv_lend_keep = o.kv_lend_keep;
  mo.exchange = o.expert_exchange == "on";
  mo.gdn_w4 = o.gdn_w4 == "int4" ? 3 : o.gdn_w4 == "int4-qkvz" ? 1 : 0;
  mo.threads = o.threads;
  // --mtp self: the MTP layer shipped in the model's own checkpoint (Qwen4: mtp.*, the target's expert format)
  mo.mtp_dir = o.mtp == "self" ? o.model_dir : o.mtp;
  // --drafter-model DIR = the DFlash 2 block drafter instead of the MTP layer (with --drafter-defer / --drafter-cut);
  // its depth is the block's 7 (adaptive below). With --mtp too and --drafter-mtp-from N > 0, both drafters: DFlash
  // drafts steps of fewer than N sequences, the MTP layer steps of N or more
  if (o.drafter != 0 && !o.drafter_model.empty()) {
    if (!arch::DFlashConfig::is_dflash(o.drafter_model))
      throw serve::OptionError("--drafter-model " + o.drafter_model + ": config.json does not name DFlash2DraftModel");
    const auto dc = arch::DFlashConfig::load(o.drafter_model);
    const auto tc = Config::parse(cfg);
    if (dc.hidden != tc.hidden || (dc.target_layers_total > 0 && dc.target_layers_total != tc.layers))  // e.g. the 27B's drafter from an env shared with qwen35
      throw serve::OptionError("--drafter-model " + o.drafter_model + ": a drafter for another target (hidden " + std::to_string(dc.hidden) + ", " +
                               std::to_string(dc.target_layers_total) + " target layers; this model: " + std::to_string(tc.hidden) + ", " +
                               std::to_string(tc.layers) + ")");
    mo.dflash_dir = o.drafter_model;
    if (o.drafter_mtp_from > 0 && !o.mtp.empty()) mo.mtp_from = o.drafter_mtp_from;
    else mo.mtp_dir.clear();
    mo.dflash_ctx_defer = o.drafter_defer;
    mo.dflash_conf_cut = o.drafter_cut;
    // draft trees (XEN_DRAFTER_TREE / _SEQS); chains beside the MTP layer (its pass 1 writes KV over the verify's rows)
    mo.dflash_tree = mo.mtp_dir.empty() ? o.drafter_tree : 0;
    mo.dflash_tree_seqs = o.drafter_tree_seqs;
    mo.dflash_tree_noise = arch::tree_noise_of(o.drafter_tree_noise);
    mo.dflash_feat_tap = o.drafter_feat_tap;  // 1: the drafter's features are the layers' attention inputs (the HC mix)
  }
  // a KV pool shared by the slots; auto = at least min(slots, 4) contexts, each counted at most at the trained
  // positions, and at least one whole context (past the trained positions the max context runs on YaRN)
  mo.kv_pool_tokens = o.kv_pool_tokens >= 0 ? o.kv_pool_tokens : serve::shared_pool_auto(o.slots, o.context, Config::parse(cfg).max_positions);
  mo.kv_pool_fill = o.kv_pool_tokens < 0;  // auto: also the VRAM every routed expert leaves (ModelOptions::kv_pool_fill)
  mo.snap_gib = o.prefix_cache ? o.prefix_cache_gib : 0;  // the prefix cache's snapshot store
  mo.mtp_vocab = o.draft_vocab;  // the drafter's lm_head on the draft vocabulary (0 = all)
  mo.rank_file = o.hot_rank;  // read when it exists (the placement), recorded while serving
  mo.moe_cpu.mode = o.moe_cpu;  // the decode MoE's CPU path for cold experts
  mo.moe_cpu.threads = o.moe_cpu_threads;
  mo.moe_cpu.pct = o.moe_cpu_pct;
  mo.moe_cpu.min_rows = o.moe_cpu_min_rows;
  mo.moe_cpu.min_cold = o.moe_cpu_min_cold;
  mo.moe_cpu.timeout_ms = o.moe_cpu_timeout_ms;
  if (!o.moe_cpu_cores.empty()) {
    std::stringstream ss(o.moe_cpu_cores);
    for (std::string t; std::getline(ss, t, ',');)
      if (!t.empty()) mo.moe_cpu.cores.push_back(std::atoi(t.c_str()));
  }
  return mo;
}

// --plan: the memory a launch will have, before it. An ESTIMATE of the load's own arithmetic, per card:
//   room    = the card - the weights - the runtime (scratch, states, graphs, staging) - the reserve
//   KV pool = a number: that many tokens; auto: the room every routed expert leaves (room - all experts), at least
//             min(slots, 4) contexts of at most the trained length (serve::shared_pool_auto), at most slots x max context
//   hot     = what the room holds after the pool, at most every expert (a pinned --hot is cut to it)
// Experts come before the pool: while some stay cold, every pool GiB is ~800 experts read over PCIe, so the auto pool
// grows past its least only once every expert has its place (TP4 here). Weights and KV bytes per token from the arch
// budget (the KV is exact: the QSA pages' K, V, scales and compressed keys); kRuntimeGiB (the rest the budget does not
// model: GDN states per slot, prefill scratch per chunk row, graphs, staging) and kMtpGiB = the --mtp drafter's weights
// per card are fitted to loads.
std::string plan(const serve::Options &o, const model::ModelConfig &cfg, std::string_view) {
  constexpr double G = 1073741824.0, kMtpGiB = 0.42;
  constexpr double kDFlashGiB = 0.37;  // the DFlash drafter (no KV pages in the pool)
  const int chunk_rows = o.prefill_chunk > 0 ? o.prefill_chunk : 4096;
  // + the 64-row step's scratch (--step-rows 64: the MoE's per-slot partials at 64 rows)
  const double kRuntimeGiB = 1.153 + 0.0525 * o.slots + 0.000533 * std::max(0, chunk_rows - 512) + (step_rows_of(o) > kernels::kStepRows32 ? 0.42 : 0.0);
  serve::Options oo = o;
  oo.hot_rank.clear();  // the ranking does not move the counts
  const ModelOptions mo = model_options(oo, cfg);
  const auto c = Config::parse(cfg);
  const auto ck = model::Checkpoint::open(o.model_dir);
  const auto arch = model::open_arch(cfg);
  model::DeployParams p;
  const int cards = o.tp;  // TP1, TP2 or TP4
  p.cards = cards, p.context = o.context, p.seqs = o.slots, p.kv_bytes = o.kv == "bf16" ? 2 : 1, p.kv_v4 = o.kv == "int8-v4" || o.kv == "int8-v4h" || o.kv == "k4v4", p.kv_k4 = o.kv == "k4v4", p.drafter = !mo.mtp_dir.empty();
  p.kv_shard = mo.kv_split == kernels::QsaKvSplit::tokens ? model::DeployParams::KvShard::tokens : model::DeployParams::KvShard::heads;
  const model::Budget b = arch->budget(ck, p);
  serve::MemPlan m;
  m.arch = "qwen38", m.exact = false, m.cards = cards, m.card_gib = p.vram_gib;
  for (const auto &r : b.rows)
    if (r.name.rfind("KV cache", 0) != 0) m.weights_gib += r.resident_bytes / G;
  if (!mo.mtp_dir.empty()) m.weights_gib += kMtpGiB;
  if (!mo.dflash_dir.empty()) m.weights_gib += kDFlashGiB;
  m.scratch_gib = kRuntimeGiB + o.reserve_gib + vision_plan(o, cfg).max_gib();
  if (mo.prefill_dense_onednn > 0)  // the oneDNN route's repack slots at the largest int8 matrix (the PLE kv)
    m.scratch_gib += static_cast<double>(kernels::onednn_dense_scratch_bytes(static_cast<size_t>(c.hc + 1) * c.hidden * c.ple_dim)) / G;
  size_t stride = 0;
  expert_card_layout(c, cards, true, &stride);  // TP2: each card holds its half of every expert; TP1 whole (int4 or FP8)
  m.moe_layers = c.layers, m.experts_total = static_cast<int64_t>(c.layers) * c.experts;
  // the KV pool in 64-token pages (Model::kv_pool_pages_for)
  constexpr int64_t kPage = 64;
  const double page = b.kv_bytes_per_token * kPage;
  const int64_t all_pages = static_cast<int64_t>(o.slots) * ((o.context + kPage - 1) / kPage);
  int64_t pages = mo.kv_pool_tokens > 0 ? std::min((mo.kv_pool_tokens + kPage - 1) / kPage, all_pages) : all_pages;
  if (mo.kv_pool_fill) {
    const double experts = static_cast<double>(m.experts_total) * static_cast<double>(stride);
    const double keep = Model::pool_fill_keep_gib((o.context + kPage - 1) / kPage * kPage);
    const double left = (m.card_gib - m.weights_gib - m.scratch_gib - keep) * G - experts;
    const int64_t least = pages;
    pages = std::clamp<int64_t>(left > 0 ? static_cast<int64_t>(left / page) : 0, least, all_pages);
    if (pages > least) m.scratch_gib += keep;  // the bound-bucket graphs then take it (it shows in the VRAM total)
  }
  m.kv_tokens = pages * kPage;
  m.kv_gib = static_cast<double>(pages) * page / G;
  const double room = (m.card_gib - m.weights_gib - m.kv_gib - m.scratch_gib) * G;
  const int64_t fit = std::clamp<int64_t>(static_cast<int64_t>(room / static_cast<double>(stride)), 0, m.experts_total);
  m.hot_experts = mo.hot >= 0 ? std::min<int64_t>(mo.hot, fit) : fit;  // the load cuts a pinned count to the fit
  m.hot_gib = static_cast<double>(m.hot_experts) * stride / G;
  m.context = o.context, m.slots = o.slots;
  m.cold_gib = static_cast<double>(m.experts_total - m.hot_experts) * stride * cards / G;
  m.embed_gib = static_cast<double>(c.vocab) * c.hidden * 2 / G;
  m.prefix_gib = mo.snap_gib;
  const util::HostMem hm = util::host_mem();
  m.host_total_gib = hm.total / G, m.host_available_gib = hm.available / G;
  m.host_other_gib = util::kLoadHostOverheadGib, m.host_keep_gib = util::kHostKeepGib;
  return serve::plan_json(m);
}

class Backend final : public serve::Backend {
 public:
  Backend(const serve::Options &o, const model::ModelConfig &cfg) : o_(o) {
    if (o_.drafter != 0 && !o_.drafter_model.empty()) o_.mtp_depth = 7;  // DFlash drafts its block - 1 (the adapter caps it)
    if (o_.mtp_depth < 1 || o_.mtp_depth > (o_.drafter_model.empty() || o_.drafter == 0 ? StepModelAdapter::kDepth : 7))
      throw serve::OptionError("--mtp-depth takes 1.." + std::to_string(StepModelAdapter::kDepth) + " (the MTP depth of one decoding sequence)");
    loader_ = std::make_unique<l0::Loader>(l0::Loader::open());
    const auto cards = serve::cards_for(*loader_, o_.tp, o_.card, "qwen38", true, true);  // TP2 + EP2, TP1 or TP4
    const ModelOptions mo = model_options(o_, cfg);
    // queue profiling only for XEN_PF_PROFILE (its phase splits read event times)
    fab_ = std::make_unique<Fabric>(*loader_, cards, util::env_flag("XEN_PF_PROFILE"));
    model_ = std::make_unique<Model>(*loader_, *fab_, o_.model_dir, mo);
    const Model &m = *model_;
    const auto &ls = m.load_stats();
    std::fprintf(stderr, "server: model loaded in %.1f s (%s); %d slots x %lld tokens, KV %s; hot experts %lld of %lld (%s); graphs %s%s%s\n",
                 ls.total_s, m.cards() == 1 ? ("TP1 on card " + std::to_string(o_.card)).c_str() : m.cards() == 4 ? "TP4" : "TP2", m.slots(), static_cast<long long>(m.capacity()), o_.kv.c_str(), static_cast<long long>(ls.hot[0]),
                 static_cast<long long>(ls.hot[0] + ls.cold[0]), m.cards() == 1 ? "whole on the card" : m.cards() == 4 ? "each split over the four cards" : "each split over both cards", o_.graphs ? "on" : "off",
                 m.has_dflash()  ? ("; DFlash 2 drafter " + o_.drafter_model + " (block " + std::to_string(model_->dflash()->config().block) + ")" +
                                     (m.dual_drafters() ? " + the MTP layer for steps of " + std::to_string(m.mtp_from()) + "+ sequences" : std::string())).c_str()
                 : m.has_drafter() ? ("; MTP drafter (depth " + std::to_string(o_.mtp_depth) + ")").c_str()
                                   : "",
                 m.has_dflash() && m.dflash()->draft_vocab() > 0 ? (" (draft vocabulary " + std::to_string(m.dflash()->draft_vocab()) + ")").c_str()
                 : m.mtp_draft_vocab() > 0                       ? (" (draft vocabulary " + std::to_string(m.mtp_draft_vocab()) + ")").c_str()
                                                                 : "");
    if (ls.hot_asked >= 0)
      std::fprintf(stderr, "server: --hot %lld cut to %lld: that is what the VRAM left after the KV pool, drafter and states holds minus --reserve %.2f GiB "
                           "(more would make the driver evict and page: every step many times slower)\n",
                   static_cast<long long>(ls.hot_asked), static_cast<long long>(ls.hot[0]), o_.reserve_gib);
    if (ls.onednn_gib > 0)
      std::fprintf(stderr, "server: prefill trunk GEMMs on oneDNN from %d rows per call (--prefill-gemm onednn; %.3f GiB per card of repack slots)\n",
                   mo.prefill_dense_onednn, ls.onednn_gib);
    serve::log_rope(m.capacity(), m.config().max_positions, m.yarn_factor(), nullptr, m.rope_tiers() > 1);
    {
      std::vector<std::pair<int64_t, double>> tiers;
      for (int i = 0; i < m.rope_tiers(); ++i) tiers.emplace_back(m.rope_tier_limit(i), m.rope_tier_factor(i));
      serve::log_rope_tiers(tiers);
    }
    serve::log_ranking(m.ranking(), o_.hot_rank);
    std::fprintf(stderr, "server: MoE CPU path %s\n", ls.moe_cpu.c_str());  // --moe-cpu
    std::fprintf(stderr, "server: KV lending %s\n", ls.kv_lend.c_str());  // --kv-lend
    std::fprintf(stderr, "server: expert exchange %s\n", ls.exchange.c_str());  // --expert-exchange
    std::fprintf(stderr, "server: prompt reads run the experts %.*s (--prefill-moe %s)\n", static_cast<int>(prefill_moe_of(o_).size()),
                 prefill_moe_of(o_).data(), o_.prefill_moe.c_str());
    if (ls.prefill_fetch > 0)  // --prefill-fetch
      std::fprintf(stderr, "server: prompt reads fetch each layer's cold experts ahead: %d blobs x %d per card\n", ls.prefill_fetch, kPfFetchBufs);
    else
      std::fprintf(stderr, "server: prompt reads fetch no cold experts ahead\n");
    if (o_.prefill_graphs)  // --prefill-graphs
      std::fprintf(stderr, "server: prompt calls of fewer than %d rows replay recorded graphs (a shape recorded on its run %d, up to %d kept)\n", kPfGraphMaxRows,
                   kPfGraphRecordAt, kPfGraphsMax);
    adapter_ = std::make_unique<StepModelAdapter>(*model_);
    adapter_->set_depth(o_.mtp_depth);
    adapter_->set_step_rows(step_rows_of(o_));  // --step-rows / XEN_STEP_ROWS, 0 = this setup's default
    if (o_.rows32_from > 0) {  // --rows32-from
      if (adapter_->max_rows() < kernels::kStepRows32) throw serve::OptionError("--rows32-from needs 32-row steps (--step-rows 32 or 64)");
      adapter_->set_rows32_from(o_.rows32_from);
      std::fprintf(stderr, "server: steps of %d+ streams take the 32-row budget (--rows32-from)\n", adapter_->rows32_from());
    }
    std::fprintf(stderr, "server: steps of up to %d rows\n", adapter_->max_rows());
    if (o_.conf_rows != 0 && m.has_dflash()) model_->dflash()->keep_draft_probs(true);  // --conf-rows: what the steps rank by
    std::fprintf(stderr, "server: KV %s, %lld tokens (%.2f / %.2f GiB on the cards); one request up to %lld tokens (max_model_len)\n",
                 m.kv_shared() ? "pool shared by the slots" : "fixed per slot", static_cast<long long>(m.kv_pool_tokens()), m.kv_bytes(0) / 1073741824.0,
                 m.kv_bytes(m.cards() - 1) / 1073741824.0, static_cast<long long>(m.capacity()));
    serve::log_prefix_cache(m.snap_capacity(), static_cast<double>(m.snap_bytes(0)), m.cards() > 1 ? static_cast<double>(m.snap_bytes(1)) : 0.0, o_, false,
                            std::max(0, m.cards() - 2));  // TP4
    if (const serve::VisionPlan vp = vision_plan(o_, cfg); vp.on) {  // the tower in the VRAM the reserve kept
      vis_ = serve::load_vision(*fab_, o_, vp, m.config().vocab);
      model_->set_vision(vis_.get());
      hook_ = serve::make_vision_hook(*vis_, o_);
    }
  }

  core::StepModel &step_model() override { return *adapter_; }
  server::MediaHook *media() override { return hook_.get(); }
  std::vector<server::Device> devices() const override { return serve::devices_of(*loader_, *fab_); }
  std::string drafter() const override {  // the --mtp checkpoint, a block drafter, or both (--drafter-mtp-from)
    const bool block = o_.drafter != 0 && !o_.drafter_model.empty();
    return serve::drafter_name(block ? o_.drafter_model : std::string(), !o_.mtp.empty() && (!block || o_.drafter_mtp_from > 0));
  }
  int64_t vocab() const override { return model_->config().vocab; }
  // four cards: parts of 90 ms with whole-chunk prompt calls (step_model.hpp prefill_long_parts); one / two cards keep
  // 12 ms with the stall budget's calls
  double prefill_part_ms() const override { return model_->cards() == 4 ? 90 : 12; }

  void start(core::BatchEngine &be, const text::Tokenizer &tok, bool warmup) override {
    if (!warmup) return;
    Model &m = *model_;
    const int g0 = m.graphs_recorded(), d0 = m.mtp_graphs_recorded();
    m.set_learning(false);  // synthetic warm-up traffic does not enter the recorded ranking
    const double ms = be.warm_up(serve::warm_plan(tok, adapter_->prefill_chunk(), adapter_->capacity(), be.model().prompt_logprobs, m.slots()));
    m.set_learning(true);
    std::fprintf(stderr, "server: warm-up took %.0f ms (step graphs recorded %d, drafter graphs %d)\n", ms, m.graphs_recorded() - g0, m.mtp_graphs_recorded() - d0);
    serve::log_warm_up_wire_errors(m.wire_errors());
    // The same graphs at every longer QSA bound bucket, recorded without running, so the first request past 65,536
    // tokens (131,072, ...) does not record them. With --conf-rows the layout set comes between: first the buckets
    // the layouts cover (up to kLayoutBoundMax), then the layouts there, then the longer buckets. The graph VRAM the
    // floors leave thus goes to the layouts that every step of an agent conversation can take before graphs that only
    // steps past kLayoutBoundMax replay (those record on first use once the floor is reached).
    auto buckets = m.bound_buckets();
    if (o_.graphs_ahead_max > 0) {  // --graphs-ahead-max: the longer buckets record on first use
      const size_t all = buckets.size();
      std::erase_if(buckets, [&](int64_t b) { return b > o_.graphs_ahead_max; });
      if (buckets.size() < all)
        std::fprintf(stderr, "server: bound-bucket graphs past %lld tokens record on first use (%zu of %zu buckets ahead; --graphs-ahead-max)\n",
                     static_cast<long long>(o_.graphs_ahead_max), buckets.size(), all);
    }
    const bool conf_layouts = o_.conf_rows != 0;
    const auto split = conf_layouts ? std::upper_bound(buckets.begin(), buckets.end(), kLayoutBoundMax) : buckets.begin();
    record_buckets_ahead({buckets.begin(), split});
    if (conf_layouts) record_conf_layouts();
    record_buckets_ahead({split, buckets.end()});
    const double f = serve::vram_free_gib(*loader_, *fab_);
    std::fprintf(stderr, "server: VRAM free after the warm-up %.3f GiB on the tighter card (--reserve %.2f GiB kept; %.2f GiB set aside for graphs)%s\n", f,
                 o_.reserve_gib, graph_gib_of(o_), f >= 0 && f < o_.reserve_gib ? " - BELOW --reserve" : "");
  }

 private:
  // The layouts' buckets: the first (2,048 tokens: rows that select every block) and the one up to 65,536 tokens
  // (Model::bound_bucket), which together hold every step whose rows sit within 64K tokens.
  static constexpr int64_t kLayoutBoundMax = 65536;

  // The step and drafter graphs of these bound buckets for every key recorded so far, recorded ahead without running.
  // Bucket by bucket, ascending, graph by graph, while the tighter card keeps --reserve + kGraphRoomMiB free
  // (Model::graph_floor_mib): the graphs hold VRAM outside the hot experts. Graphs past the floor record on first use.
  void record_buckets_ahead(std::span<const int64_t> buckets) {
    if (buckets.empty()) return;
    Model &m = *model_;
    const double floor_mib = m.graph_floor_mib();
    const int g1 = m.graphs_recorded(), d1 = m.mtp_graphs_recorded();
    const double v0 = serve::vram_free_gib(*loader_, *fab_);
    const auto tb = std::chrono::steady_clock::now();
    int nb = 0;
    size_t done = 0;
    int64_t upto = 0;
    bool floor_hit = false;
    for (const int64_t b : buckets) {
      const double f = serve::vram_free_gib(*loader_, *fab_);
      if (f >= 0 && f * 1024.0 < floor_mib) {
        floor_hit = true;
        break;
      }
      bool low = false;
      nb += m.record_bucket_graphs(b, floor_mib, &low);
      if (low) {  // part of this bucket: the rest record on first use
        floor_hit = true;
        break;
      }
      upto = b;
      ++done;
    }
    std::fprintf(stderr, "server: bound-bucket graphs recorded ahead: %d (step %d, drafter %d) in %.0f ms, %zu of %zu buckets, up to %lld of %lld tokens%s; VRAM free %.3f -> %.3f GiB\n",
                 nb, m.graphs_recorded() - g1, m.mtp_graphs_recorded() - d1, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count(), done,
                 buckets.size(), static_cast<long long>(upto), static_cast<long long>(m.capacity()), floor_hit ? " (stopped at --reserve)" : "", v0,
                 serve::vram_free_gib(*loader_, *fab_));
  }

  // --conf-rows: the step graphs of the layouts the steps may take (StepModelAdapter::conf_layouts) at the bound
  // buckets up to kLayoutBoundMax, recorded now so that no step records one while serving (a layout without its graph
  // is not taken). They stop where the tighter card would keep less than kLayoutGraphFloorMiB free: the room first-use
  // recordings keep (kGraphRoomMiB) plus a margin, so serving still records its first new shapes before evicting any.
  void record_conf_layouts() {
    Model &m = *model_;
    const double kLayoutGraphFloorMiB = m.graph_floor_mib() + 32;
    const auto layouts = adapter_->conf_graph_layouts();
    if (layouts.empty()) {
      std::fprintf(stderr, "server: rows by the drafts' confidence: off (it needs the DFlash drafter alone and steps of 4-row blocks)\n");
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const double v0 = serve::vram_free_gib(*loader_, *fab_);
    const int n = m.record_layout_graphs(layouts, kLayoutBoundMax, kLayoutGraphFloorMiB);
    std::fprintf(stderr, "server: rows by the drafts' confidence: %zu layouts, %d step graphs (bound buckets up to %lld tokens) recorded in %.0f ms; VRAM free %.3f -> %.3f GiB\n",
                 layouts.size(), n, static_cast<long long>(kLayoutBoundMax), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), v0,
                 serve::vram_free_gib(*loader_, *fab_));
  }
  serve::Options o_;
  std::unique_ptr<l0::Loader> loader_;
  std::unique_ptr<Fabric> fab_;
  std::unique_ptr<Model> model_;
  std::unique_ptr<StepModelAdapter> adapter_;
  std::unique_ptr<arch::VisionStore> vis_;  // --vision 1: destroyed before the fabric
  std::unique_ptr<server::MediaHook> hook_;
};

}  // namespace

serve::BackendEntry serve_entry() {
  return {"qwen38", {"qwen38"},
          [](const serve::Options &o, const model::ModelConfig &cfg, std::string_view) -> std::unique_ptr<serve::Backend> { return std::make_unique<Backend>(o, cfg); },
          plan};
}

}  // namespace xenithium::arch::qwen38
