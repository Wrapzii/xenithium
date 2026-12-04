// Xenithium - the trained QSA history's per-step pieces shared by trained_qsa_device.cpp and its tests: the bank
// History and its M-RoPE rotation (rotate), index_blocks / publish_tail, and the accept of a whole
// step on one card in one or two launches (accept_many, XEN_ACCEPT_BATCH).
#pragma once
#include <algorithm>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "xenithium/arch/qwen35/trained_qsa.hpp"
#include "xenithium/arch/qwen35/trained_qsa_device.hpp"  // AcceptSeg
#include "xenithium/kernels/attention/gqa.hpp"
#include "xenithium/kernels/rows.hpp"

namespace xenithium::arch::qwen35::trained_qsa::detail {
namespace k = kernels;
inline constexpr int workers = 32;
struct History {
  float *tail, *pool, *staged, *closed, *query, *pf_raw;
  sycl::half *pool16;
  const float *norm, *rope;
  int cap;
  // M-RoPE (image input). thw: this prefill call's own (t, h, w) per row, else null: a row at position p sits at
  // p + its slot's delta on all three (text; the delta is 0 until an image: with YaRN tiers on, a slot with a delta
  // keeps no selector coverage, Model::qsa_follows_rope_delta). open: per slot the first row of the open 4-row block
  // when a prefill wrote it (position, t, h, w; position -1: none). hmask / wmask: the rotary frequencies that take
  // h / w (Mrope::axis_mask); zero leaves every frequency on t, the text rope.
  const int32_t *thw=nullptr;
  const int32_t *delta=nullptr;
  int32_t *open=nullptr;
  uint32_t hmask=0, wmask=0;
};
struct Thw { int t, h, w; };
inline Thw text_thw(const History &h, int slot, int p) { const int q=p+h.delta[slot]; return {q,q,q}; }
inline Thw row_thw(const History &h, int r, int slot, int p) {
  if(h.thw) { const int32_t *t=h.thw+size_t(r)*3; return {t[0],t[1],t[2]}; }
  return text_thw(h,slot,p);
}
// a block's first row t0 written before this call: the slot's open entry when a prefill wrote that row (an image row
// can end a chunk), else a text row
inline Thw open_thw(const History &h, int slot, int t0) {
  const int32_t *o=h.open+size_t(slot)*4;
  return o[0]==t0?Thw{o[1],o[2],o[3]}:text_thw(h,slot,t0);
}
// rotate the pair (lane, lane + 32) by frequency lane at its section's position: the table's rows are cos | sin
inline void rotate(const History &h, const Thw &p, int lane, float &a0, float &a1) {
  const int at=(h.hmask>>lane&1u)?p.h:(h.wmask>>lane&1u)?p.w:p.t;
  const float *rot=h.rope+size_t(sycl::clamp(at,0,h.cap-1))*64;
  const float aa=a0, bb=a1;
  a0=aa*rot[lane]-bb*rot[lane+32];
  a1=bb*rot[lane]+aa*rot[lane+32];
}
inline sycl::event index_blocks(sycl::queue &q, const History &h, float eps, int rows, int slot, int pos,
                         k::GqaStep step, int32_t *eligible, bool draft,uint32_t track=~uint32_t(0)) {
  const auto *rec=step.pos;
  const int stride=step.stride, seg_rows=step.seg_rows;
  return q.parallel_for(sycl::nd_range<1>(size_t(rows)*workers,workers), [=](sycl::nd_item<1> it) {
    const int r=it.get_group(0), lane=it.get_local_id(0);
    const auto sr=draft?k::seg_row(rec,stride,seg_rows,r):k::SegRow{0,r,pos+r,slot};
    // every row's block count, tracked or not: the selection runs over all rows and reads it as the row's bound
    if (draft && lane==0) eligible[r]=(sr.pos+1)/4;
    if(draft && !(track&(uint32_t(1)<<r))) return;
    if (sr.pos%4!=3) return;
    const int start=draft?rec[sr.seg*stride+k::kSegPos]:pos;
    const float *tail=h.tail+size_t(sr.slot)*4*dim;
    const float *raw=draft?h.staged:h.pf_raw;
    float a[dim/workers], ss=0;
    for(int i=0;i<dim/workers;++i) {
      const int d=lane+i*workers;
      float sum=0;
      for(int t=sr.pos-3;t<=sr.pos;++t)
        sum+=t>=start?raw[size_t(r+t-sr.pos)*dim+d]:tail[size_t(t%4)*dim+d];
      a[i]=sum*.25f;
      ss+=a[i]*a[i];
    }
    const float inv=sycl::rsqrt(sycl::reduce_over_group(it.get_group(),ss,sycl::plus<float>())/dim+eps);
    for(int i=0;i<dim/workers;++i) a[i]=(a[i]*inv)*h.norm[2*dim+lane+i*workers];
    // the block's first row: in this call, else as open_thw; decode rows are text
    const int t0=sr.pos-3;
    rotate(h,t0<start?open_thw(h,sr.slot,t0):draft?text_thw(h,sr.slot,t0):row_thw(h,r-3,sr.slot,t0),lane,a[0],a[1]);
    const size_t at=(size_t(sr.slot)*(h.cap/4)+sr.pos/4)*dim;
    for(int i=0;i<dim/workers;++i) {
      const int d=lane+i*workers;
      if(draft) h.closed[size_t(r)*dim+d]=a[i];
      else {
        if(h.pool) h.pool[at+d]=a[i];
        if(h.pool16) h.pool16[at+d]=sycl::half(a[i]);
      }
    }
  });
}
inline void publish_tail(sycl::queue &q,const History &h,int slot,int pos,int rows,const float *raw) {
  const int end=pos+rows, from=std::max(pos,end-end%4), n=end-from;
  // A kernel, not q.memcpy: raw is often the banks' shared pf_raw, which the next bank overwrites right behind it on
  // the same in-order queue; on the B60 (L0 v2, copy offload) the d2d memcpy was overtaken by that kernel.
  if (n<=0) return;
  float *dst=h.tail+(size_t(slot)*4+from%4)*dim;
  const float *src=raw+size_t(from-pos)*dim;
  q.parallel_for(sycl::range<1>(size_t(n)*dim),[=](sycl::id<1> i) { dst[i]=src[i]; });
}

// ---- XEN_ACCEPT_BATCH: Device::accept of every segment of a step and every bank of a card at once ----
// Per segment and bank (accept_one): a tree step (tree_batch) packs the accepted path's staged rows into pf_raw,
// index_blocks closes the 4-row blocks from them (and the old tail) and publish_tail copies the open block's rows
// to the tail; a chain step copies the tail rows from staged and converts the verify's closed rows into the pool.
// accept_many does the same per (bank, segment, row) in one launch (chain) or two (tree: the blocks read the old
// tail, then the tails and pf_raw are written); the closing arithmetic is index_blocks' own, reading the packed row j
// straight from staged row row0 + path_row(path, j). pf_raw ends as the per-segment order leaves it: row j = the last
// segment's with keep > j (AcceptStep::pf_src), of the last bank holding that pf_raw. Segments of one step have distinct
// slots (disjoint tails / pool rows).
inline constexpr int kAcceptSegs = 16, kAcceptRows = 16;  // (keep <= kTreeRows on a tree step; <= 16 rows a segment)
struct AcceptStep {
  int n = 0, rmax = 0;
  AcceptSeg s[kAcceptSegs];
  int pf_src[kAcceptRows];  // tree: pf_raw row j's staged row (-1: untouched)
};
// The step's record (host): rmax, pf_src; false when it does not fit (the caller runs the per-segment path).
inline bool accept_step(const AcceptSeg *segs, int n, bool tree_batch, AcceptStep &a) {
  if (n < 1 || n > kAcceptSegs) return false;
  a = AcceptStep{};
  a.n = n;
  for (int j = 0; j < kAcceptRows; ++j) a.pf_src[j] = -1;
  for (int i = 0; i < n; ++i) {
    const AcceptSeg &g = segs[i];
    if (g.keep < 1 || g.keep > kAcceptRows) return false;
    a.s[i] = g;
    a.rmax = std::max(a.rmax, g.keep);
    if (tree_batch)
      for (int j = 0; j < g.keep; ++j) a.pf_src[j] = g.row0 + k::path_row(g.path, j);
  }
  return true;
}
// banks: device [nbanks] History (the card's bank layers, in order)
inline void accept_many(sycl::queue &q, const History *banks, int nbanks, float eps, const AcceptStep &a, bool tree_batch) {
  if (a.n < 1 || nbanks < 1) return;
  if (tree_batch) {
    const int R = a.rmax, S = a.n;
    // the blocks: index_blocks (pf mode) per (bank, segment, accepted row)
    q.parallel_for(sycl::nd_range<1>(size_t(nbanks) * S * R * workers, workers), [=](sycl::nd_item<1> it) {
      const int g = it.get_group(0), lane = it.get_local_id(0);
      const int r = g % R, si = (g / R) % S, l = g / (R * S);
      const AcceptSeg sg = a.s[si];
      if (r >= sg.keep) return;
      const History h = banks[l];
      const int slot = sg.slot, pos = sg.pos, spos = pos + r;
      if (spos % 4 != 3) return;
      const int start = pos;
      const float *tail = h.tail + size_t(slot) * 4 * dim;
      float av[dim / workers], ss = 0;
      for (int i = 0; i < dim / workers; ++i) {
        const int d = lane + i * workers;
        float sum = 0;
        for (int t = spos - 3; t <= spos; ++t)
          sum += t >= start ? h.staged[size_t(sg.row0 + k::path_row(sg.path, t - pos)) * dim + d] : tail[size_t(t % 4) * dim + d];
        av[i] = sum * .25f;
        ss += av[i] * av[i];
      }
      const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / dim + eps);
      for (int i = 0; i < dim / workers; ++i) av[i] = (av[i] * inv) * h.norm[2 * dim + lane + i * workers];
      // index_blocks' rotation: the banks' records carry no prefill rows (thw), so an accepted row is text
      const int t0 = spos - 3;
      rotate(h, t0 < start ? open_thw(h, slot, t0) : text_thw(h, slot, t0), lane, av[0], av[1]);
      const size_t at = (size_t(slot) * (h.cap / 4) + spos / 4) * dim;
      for (int i = 0; i < dim / workers; ++i) {
        const int d = lane + i * workers;
        if (h.pool) h.pool[at + d] = av[i];
        if (h.pool16) h.pool16[at + d] = sycl::half(av[i]);
      }
    });
    // then the tails (publish_tail of the packed rows) and pf_raw's packed rows
    q.parallel_for(sycl::range<2>(size_t(nbanks), size_t(S * 4 + kAcceptRows) * dim), [=](sycl::item<2> it) {
      const int l = static_cast<int>(it[0]), row = static_cast<int>(it[1] / dim), d = static_cast<int>(it[1] % dim);
      const History h = banks[l];
      if (row < S * 4) {
        const AcceptSeg sg = a.s[row / 4];
        const int j = row % 4, end = sg.pos + sg.keep, from = sycl::max(sg.pos, end - end % 4), m = j - from % 4;
        if (m >= 0 && m < end - from)
          h.tail[(size_t(sg.slot) * 4 + j) * dim + d] = h.staged[size_t(sg.row0 + k::path_row(sg.path, from - sg.pos + m)) * dim + d];
      } else if (const int src = a.pf_src[row - S * 4]; src >= 0) {
        // the banks may share pf_raw (the device's do): the last bank holding it writes it, as the last pack did
        for (int l2 = l + 1; l2 < nbanks; ++l2)
          if (banks[l2].pf_raw == h.pf_raw) return;
        h.pf_raw[size_t(row - S * 4) * dim + d] = h.staged[size_t(src) * dim + d];
      }
    });
    return;
  }
  // a chain step: the tail rows from staged, the closed blocks from the verify's closed rows
  const int S = a.n, B = a.rmax / 4 + 1, per = 4 + B;
  q.parallel_for(sycl::range<2>(size_t(nbanks), size_t(S * per) * dim), [=](sycl::item<2> it) {
    const int l = static_cast<int>(it[0]), row = static_cast<int>(it[1] / dim), d = static_cast<int>(it[1] % dim);
    const History h = banks[l];
    const AcceptSeg sg = a.s[row / per];
    const int j = row % per, pos = sg.pos;
    if (j < 4) {
      const int end = pos + sg.keep, from = sycl::max(pos, end - end % 4), m = j - from % 4;
      if (m >= 0 && m < end - from) h.tail[(size_t(sg.slot) * 4 + j) * dim + d] = h.staged[size_t(sg.row0 + from - pos + m) * dim + d];
      return;
    }
    const int b = j - 4, blocks = (pos + sg.keep) / 4 - pos / 4;
    if (b >= blocks) return;
    const int i0 = (pos / 4) * 4 + 3 - pos;
    const float v = h.closed[size_t(sg.row0 + i0 + 4 * b) * dim + d];
    const size_t at = (size_t(sg.slot) * (h.cap / 4) + pos / 4 + b) * dim + d;
    if (h.pool16) h.pool16[at] = sycl::half(v);
    if (h.pool) h.pool[at] = v;
  });
}
// The per-segment accept of one bank (Device::accept's loop body): the reference of the tests.
inline void accept_one(sycl::queue &q, const History &h, float eps, int slot, int pos, int row0, int keep, bool tree_batch, uint64_t path) {
  if (tree_batch) {
    q.parallel_for(sycl::range<1>(size_t(keep) * dim), [=](sycl::id<1> id) {
      const size_t i = id[0];
      h.pf_raw[i] = h.staged[(size_t(row0) + k::path_row(path, static_cast<int>(i / dim))) * dim + i % dim];
    });
    index_blocks(q, h, eps, keep, slot, pos, {}, nullptr, false);
    publish_tail(q, h, slot, pos, keep, h.pf_raw);
    return;
  }
  publish_tail(q, h, slot, pos, keep, h.staged + size_t(row0) * dim);
  const int blocks = (pos + keep) / 4 - pos / 4;
  if (blocks && h.pool16) {
    const int i0 = (pos / 4) * 4 + 3 - pos;
    auto *out = h.pool16 + (size_t(slot) * (h.cap / 4) + pos / 4) * dim;
    const auto *src = h.closed + size_t(row0 + i0) * dim;
    q.parallel_for(sycl::range<1>(size_t(blocks) * dim), [=](sycl::id<1> idx) {
      const size_t i = idx[0];
      out[i] = sycl::half(src[(i / dim) * 4 * dim + i % dim]);
    });
  }
  if (h.pool)
    for (int i = 0; i < keep; ++i)
      if ((pos + i) % 4 == 3) q.memcpy(h.pool + (size_t(slot) * (h.cap / 4) + (pos + i) / 4) * dim, h.closed + size_t(row0 + i) * dim, dim * sizeof(float));
}
}  // namespace xenithium::arch::qwen35::trained_qsa::detail
