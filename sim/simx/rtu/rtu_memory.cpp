// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "rtu_memory.h"

#include <cassert>
#include <cstring>
#include <cstdio>
#include <iostream>

#include "rtu_types.h"   // Context, CtxState, PerfStats

namespace vortex { namespace rtu {

namespace {
// Every fetch takes an entry and never gains a second waiter. Sized to the
// context array: each context has at most one fetch outstanding, so the table
// can never fill and so can never cap memory-level parallelism.
constexpr uint32_t kMshrEntries = VX_CFG_RTU_NUM_CTX;

// TTP-lat: demand-latency histogram bucket (ticks):
// <=4, 5-8, 9-16, 17-32, 33-64, 65-128, 129-256, 257+
inline uint32_t lat_bucket(uint64_t l) {
  return l <= 4 ? 0 : l <= 8 ? 1 : l <= 16 ? 2 : l <= 32 ? 3 :
         l <= 64 ? 4 : l <= 128 ? 5 : l <= 256 ? 6 : 7;
}
}  // namespace

void MemoryEngine::reset() {
  mshr_.assign(kMshrEntries, Mshr{});
  pending_.clear();
  next_tag_ = 0;
  rr_ctx_   = 0;
  ttp_rr_ctx_ = 0;
  recent_kind_.fill(0);   // TTP-dup
  recent_pos_ = 0;        // TTP-dup
}

// TTP-dup: remember a request in the 64-entry ring.
void MemoryEngine::note_recent(uint64_t addr, uint8_t kind) {
  recent_addr_[recent_pos_] = addr;
  recent_kind_[recent_pos_] = kind;
  recent_pos_ = (recent_pos_ + 1) % uint32_t(recent_addr_.size());
}

// TTP-dup: was this line among the last 64 requests? Returns its kind, or 0.
uint8_t MemoryEngine::recent_kind(uint64_t addr) const {
  for (uint32_t i = 0; i < recent_addr_.size(); ++i)
    if (recent_kind_[i] != 0 && recent_addr_[i] == addr) return recent_kind_[i];
  return 0;
}

void MemoryEngine::issue_memory() {
  ++tick_;
  if (mshr_.empty()) mshr_.assign(kMshrEntries, Mshr{}); // safety: table not built yet
  const uint32_t nctx = uint32_t(contexts_.size()); // total contexts
  bool issued_this_tick = false;

  for (auto& port : dcache_req_) {
    if (port.full()) continue; //if no cache ports available do nothing

    // SELECT — round-robin so a context that keeps losing eventually wins.
    uint32_t leader = nctx; //set the leder to the number of contexts (used later to see if no contexts need memory requests)
    for (uint32_t i = 0; i < nctx; ++i) {
      uint32_t idx = (rr_ctx_ + i) % nctx; //index the round robin from previous issue memory calls
      if (contexts_[idx].state == CtxState::REQ) { leader = idx; break; }
    }
    if (leader == nctx) {
      // There are no demand requests, so we'll try to issue a prefetch request
      if (VX_CFG_RTU_TTP_ENABLE) {
          this->issue_prefetch_requests();
      }
      break;
    }

    const uint64_t addr = contexts_[leader].req_addr; //Miki_(12/5) line the leader is requesting
    rr_ctx_ = (leader + 1) % nctx; //store the round robin index for the next call as the context after the current one serviced

    // The selected context is the whole group: concurrent requests for the same
    // line are not coalesced, so a fetch never gains a second waiter.
    std::vector<uint32_t> group{leader};

    // Allocate an entry and issue exactly one load for the whole group.
    uint32_t eidx = kMshrEntries;
    for (uint32_t i = 0; i < mshr_.size(); ++i) {
      if (!mshr_[i].valid) { eidx = i; break; }
    }
    if (eidx == kMshrEntries) {
      // Table full: the group stays in REQ and retries. Back-pressure, not a
      // correctness issue — but it caps memory-level parallelism, which is the
      // whole cost of a shallow table.
      ++perf_.mshr_full_stalls;
      break;
    }

    Mshr& e = mshr_[eidx];
    e.valid = true;
    e.is_pf = false;   // TTP-lat: demand entry
    e.addr  = addr;
    e.waiters = group;

    uint32_t tag = next_tag_++;
    pending_[tag] = eidx;

    MemReq m;
    m.addr    = addr;
    m.op      = MemOp::LD;
    m.tag     = tag;
    m.hart_id = 0;
    m.uuid    = 0;
    port.send(m);
    ++demand_cnt_;
    ++perf_.demand_sent;

    // TTP-lat: timestamp this demand; if this ray prefetched the line earlier,
    // the prefetch was "used" — record how far ahead it went out.
    {
      Context& lc = contexts_[leader];
      lc.req_tick = tick_;
      auto it = lc.ttp_sent_tick.find(addr);
      if (it != lc.ttp_sent_tick.end()) {
        ++perf_.ttp_used;
        perf_.ttp_lead_sum += tick_ - it->second;
      }
    }
    note_recent(addr, 1);   // TTP-dup: a demand for this line

    for (uint32_t c : group) contexts_[c].state = CtxState::WAIT;
    ++perf_.mem_reads;
    issued_this_tick = true;
  }

  if (issued_this_tick) ++perf_.mem_issue_ticks;
}

void MemoryEngine::issue_prefetch_requests() {
  bool issued_this_tick = false;

  // Send a prefetch request for each free port
  for (auto& port : dcache_req_) {
    if (port.full()) { continue; }

    const uint32_t nctx = uint32_t(contexts_.size()); // total contexts

    // round robin to get a context with waiting ttp lines
    uint32_t prefetch_ctx_idx = nctx;
    for (uint32_t i = 0; i < nctx; ++i) {
      uint32_t idx = (ttp_rr_ctx_ + i) % nctx;
      if (contexts_[idx].ttp_queue.size() > 0) { prefetch_ctx_idx = idx; break; }
    }

    if (prefetch_ctx_idx == nctx) {
      // Nobody currently has ttp lines queued
      break;
    }

#if VX_CFG_RTU_TTP_WAIT
    // TTP-wait = 1 (current behaviour): the ray is a waiter on its prefetch.
    std::vector<uint32_t> wait_group{prefetch_ctx_idx};

    // Allocate an MSHR entry and issue exactly one load for the whole group.
    uint32_t eidx = kMshrEntries;
    for (uint32_t i = 0; i < mshr_.size(); ++i) {
      if (!mshr_[i].valid) { eidx = i; break; }
    }
    if (eidx == kMshrEntries) {
      ++perf_.mshr_full_stalls;
      break;
    }
#endif

        // Take the first line from this ray's queue that is worth sending.
    // TTP-dup: a line another ray requested recently is flagged; with DEDUP=1 it
    // is skipped and the next queued line is tried in the same tick.
    auto& q = contexts_[prefetch_ctx_idx].ttp_queue;
    uint64_t pf_addr = 0;
    bool found = false;
    while (!q.empty()) {
      pf_addr = q.front();
      q.pop_front();
      if (recent_kind(pf_addr) != 0) {
        ++perf_.ttp_dup_flagged;
#if VX_CFG_RTU_TTP_DEDUP
        contexts_[prefetch_ctx_idx].ttp_sent.insert(pf_addr);  // don't re-queue it later
        continue;                                              // try the next queued line
#endif
      }
      found = true;
      break;
    }
    if (!found) {
      // This ray's whole queue was duplicates: move the round-robin on so the
      // next tick tries another ray.
      ttp_rr_ctx_ = (prefetch_ctx_idx + 1) % nctx;
      continue;
    }
    uint32_t tag = next_tag_++;

#if VX_CFG_RTU_TTP_WAIT
    // Create the MSHR entry
    Mshr& e = mshr_[eidx];
    e.valid   = true;
    e.is_pf   = true;   // TTP-lat: prefetch entry (its response is not a demand latency)
    e.addr    = pf_addr;
    e.waiters = wait_group;
    pending_[tag] = eidx;
#endif
    // TTP-wait = 0 (send-only): no MSHR entry, no waiter. The tag is not in
    // pending_, so drain_mem_rsp drops the response; the effect is the RTCache fill.

    MemReq m;
    m.addr    = pf_addr;
    m.op      = MemOp::LD;
    m.tag     = tag;
    m.hart_id = 0;
    m.uuid    = 0;
    port.send(m);
    contexts_[prefetch_ctx_idx].ttp_sent.insert(pf_addr);
    contexts_[prefetch_ctx_idx].ttp_sent_tick[pf_addr] = tick_;   // TTP-lat

    // TTP-dup: was this line just requested by any ray? (check BEFORE recording it)
    switch (recent_kind(pf_addr)) {
      case 1: ++perf_.ttp_dup_demand; break;
      case 2: ++perf_.ttp_dup_pf;     break;
      default: break;
    }
    note_recent(pf_addr, 2);

    //Miki_(12/9) testing
    // ── TTP stats: demand requests since the previous prefetch ──
    const uint64_t gap = demand_cnt_ - last_pf_demand_;
    last_pf_demand_ = demand_cnt_;
    const uint32_t b = gap == 0 ? 0 : gap == 1 ? 1 : gap == 2 ? 2 : gap <= 4 ? 3
                     : gap <= 8 ? 4 : gap <= 16 ? 5 : 6;
    ++perf_.ttp_gap_hist[b];
    perf_.ttp_gap_sum += gap;
    ++perf_.ttp_pf_sent;
    // ── round-robin check: how long does one context keep the prefetch slot? ──
    pf_streak_ = (prefetch_ctx_idx == last_pf_ctx_) ? pf_streak_ + 1 : 1;
    last_pf_ctx_ = prefetch_ctx_idx;
    if (pf_streak_ > perf_.ttp_ctx_streak_max) perf_.ttp_ctx_streak_max = pf_streak_;
    // ── first 40 prefetches, for a feel of the timing ──
    if (dbg_lines_ < 40) {
      ++dbg_lines_;
      std::fprintf(stderr, "[ttp-dbg] tick=%llu ctx=%u gap=%llu queue_left=%zu streak=%llu\n",
                   (unsigned long long)tick_, prefetch_ctx_idx, (unsigned long long)gap,
                   contexts_[prefetch_ctx_idx].ttp_queue.size(), (unsigned long long)pf_streak_);
    }

#if VX_CFG_RTU_TTP_WAIT
    for (uint32_t c : wait_group) contexts_[c].state = CtxState::WAIT;
#endif
    ++perf_.mem_reads;   // note: counts prefetches too (kept as before)
    issued_this_tick = true;

    // if this context has no more ttp lines, update the round robin index
    // to the next one
    if (contexts_[prefetch_ctx_idx].ttp_queue.size() == 0) {
        ttp_rr_ctx_ = (prefetch_ctx_idx + 1) % nctx;
    }
  }

  if (issued_this_tick) ++perf_.mem_issue_ticks;
}

void MemoryEngine::drain_mem_rsp() {
  // One response per port per cycle: the fill path is a single-line-wide drain,
  // and an unbounded drain would hide the memory pipeline's cost entirely.
  for (auto& ch : dcache_rsp_) {
    if (ch.empty()) continue;
    auto& rsp = ch.peek();
    auto it = pending_.find(uint32_t(rsp.tag));
    if (it == pending_.end()) {
      ch.pop();   // unknown tag (send-only prefetch): drop
      continue;
    }
    Mshr& e = mshr_.at(it->second);
    pending_.erase(it);

    for (uint32_t c : e.waiters) {
      Context& cx = contexts_.at(c);
      // A retired context waiting on a line means the group was formed from
      // something other than a live request, which selecting only a context in
      // REQ is meant to make impossible.
      assert(cx.state != CtxState::DONE && "RTU: retired context in a fill group");
      if (!cx.valid || cx.state != CtxState::WAIT) continue;
      if (rsp.data) {
        std::memcpy(cx.lines[e.addr].data(), rsp.data->data(),
                    VX_CFG_MEM_BLOCK_SIZE);
      }
      // TTP-lat: demand round-trip latency, split by whether this ray had
      // prefetched the line before demanding it.
      if (!e.is_pf) {
        const uint64_t lat = tick_ - cx.req_tick;
        if (cx.ttp_sent_tick.count(e.addr)) {
          perf_.lat_pf_sum += lat; ++perf_.lat_pf_n; ++perf_.lat_pf_hist[lat_bucket(lat)];
        } else {
          perf_.lat_np_sum += lat; ++perf_.lat_np_n; ++perf_.lat_np_hist[lat_bucket(lat)];
        }
      }
      cx.state = CtxState::PROBE;
    }
    e.valid = false;
    e.waiters.clear();
    ch.pop();
  }
}

}}  // namespace vortex::rtu