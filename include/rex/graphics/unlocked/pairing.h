// Unlocked frame rate, Stage 1: pairing the draws of tick N with those of tick N - 1 by their constants, so a
// predicted picture extrapolates each draw from its own previous values. Pure, header-only; host-tested by
// tests/host/unlocked_host_test.cpp.
//
// The rule is the Stage 0 spike's b11 register pairing (sdk-mx mx_spike.h, ledger U69), with the plan's
// deviations: the start is the n-th occurrence inside the key group (no stage-1 vertex fit before it); a key whose
// record counts differ between the ticks gets kNoPartner for every record of that key (the spike's PairDraws).
// In words: group = records with an equal DrawKey (all four fields), in draw order per tick; occurrence x of cur
// starts paired with occurrence x of prev. Inside a group of 2 to kPairGroupCap records, a record is eligible when
// it uses at least one predicted register (used != 0); a record with used == 0 keeps its occurrence partner and
// its slot is offered to no one. Candidate pairs (eligible cur record, offered prev slot) need equal `used`. They
// are taken greedily in the order: RegsDistance, own occurrence partner first, lower cur index, lower prev index.
// If an eligible record gets no slot, the whole group keeps the occurrence mapping. Otherwise each cycle of the
// change (occurrence -> greedy) is kept only when every member's own-pair and new-pair distances exist (equal
// masks both ways), its occurrence total is > 0 and its new total is <= kPairMargin x that total; other cycles
// keep the occurrence mapping.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <span>
#include <tuple>
#include <vector>

namespace rex::graphics::unlocked {

struct DrawKey {
  uint64_t vs, ps;
  uint32_t primitive, index_count;
};

struct DrawConsts {
  DrawKey key;
  // 48 floats: the twelve registers c21-c24 and c50-c57 in that order, 4 components each (the spike's kPredRegs).
  const float* regs;
  // Bit i set when the vertex shader's constant map uses register i of the twelve.
  uint16_t used;
};

inline constexpr uint32_t kNoPartner = UINT32_MAX;

// The number of predicted registers (c21-c24, c50-c57).
inline constexpr uint32_t kPredRegCount = 12;

// A re-paired cycle is kept when its distance total is at most this share of the occurrence mapping's total.
// Fitted on one stage (the Playground) in Stage 0; Task 6 re-measures.
inline constexpr double kPairMargin = 0.5;

// Key groups of more records than this keep the occurrence mapping (the greedy pass is n^2 in the group).
inline constexpr uint32_t kPairGroupCap = 64;

// Sum of |a - b| over the 4 components of every register both use, counting a component only when it is finite
// on both sides.
inline double RegsDistance(const DrawConsts& a, const DrawConsts& b) {
  const uint32_t both = uint32_t(a.used) & uint32_t(b.used);
  double sum = 0.0;
  for (uint32_t i = 0; i < kPredRegCount; ++i) {
    if (!(both & (1u << i))) continue;
    for (uint32_t k = 0; k < 4; ++k) {
      const float x = a.regs[i * 4 + k];
      const float y = b.regs[i * 4 + k];
      if (std::isfinite(x) && std::isfinite(y)) sum += std::fabs(double(x) - double(y));
    }
  }
  return sum;
}

namespace pairing_detail {

using KeyTuple = std::tuple<uint64_t, uint64_t, uint32_t, uint32_t>;

inline KeyTuple KeyOf(const DrawKey& k) { return KeyTuple{k.vs, k.ps, k.primitive, k.index_count}; }

// Record indices per key, in draw order.
inline std::map<KeyTuple, std::vector<uint32_t>> GroupByKey(std::span<const DrawConsts> tick) {
  std::map<KeyTuple, std::vector<uint32_t>> groups;
  for (uint32_t i = 0; i < uint32_t(tick.size()); ++i) groups[KeyOf(tick[i].key)].push_back(i);
  return groups;
}

// Re-pairs one key group of equal counts (ia: cur indices, ib: prev indices, occurrence x <-> x already written
// to partner_out). Slot y of the group is prev record ib[y]; record x's occurrence slot is x.
inline void RepairGroup(std::span<const DrawConsts> cur, std::span<const DrawConsts> prev,
                        const std::vector<uint32_t>& ia, const std::vector<uint32_t>& ib,
                        std::vector<uint32_t>& partner_out) {
  const uint32_t n = uint32_t(ia.size());
  std::vector<uint8_t> elig(n, 0);
  for (uint32_t x = 0; x < n; ++x) elig[x] = cur[ia[x]].used != 0;
  // rd[x * n + y]: the distance of candidate (x, y), or -1 when (x, y) is not a candidate.
  std::vector<double> rd(size_t(n) * n, -1.0);
  struct Candidate {
    double dist;
    uint32_t own, x, y;
  };
  std::vector<Candidate> cands;
  for (uint32_t x = 0; x < n; ++x) {
    if (!elig[x]) continue;
    const DrawConsts& d = cur[ia[x]];
    for (uint32_t y = 0; y < n; ++y) {
      if (!elig[y]) continue;  // slot y is held by occurrence y; offered only when that record is eligible
      const DrawConsts& q = prev[ib[y]];
      if (q.used != d.used) continue;
      const double dist = RegsDistance(d, q);
      rd[size_t(x) * n + y] = dist;
      cands.push_back(Candidate{dist, y == x ? 0u : 1u, x, y});
    }
  }
  std::sort(cands.begin(), cands.end(), [](const Candidate& l, const Candidate& r) {
    if (l.dist != r.dist) return l.dist < r.dist;
    if (l.own != r.own) return l.own < r.own;
    return l.x != r.x ? l.x < r.x : l.y < r.y;
  });
  std::vector<uint32_t> to(n, kNoPartner);
  std::vector<uint8_t> taken(n, 0);
  for (const Candidate& c : cands) {
    if (to[c.x] != kNoPartner || taken[c.y]) continue;
    to[c.x] = c.y;
    taken[c.y] = 1;
  }
  for (uint32_t x = 0; x < n; ++x) {
    if (elig[x] && to[x] == kNoPartner) return;  // an eligible record got no slot: the group keeps occurrence
  }
  // Cycles of the change: from record x, the next member is the record whose occurrence slot is to[x].
  std::vector<uint8_t> seen(n, 0);
  std::vector<uint32_t> fin(n);
  for (uint32_t x = 0; x < n; ++x) fin[x] = x;
  for (uint32_t x0 = 0; x0 < n; ++x0) {
    if (!elig[x0] || seen[x0] || to[x0] == x0) continue;
    double c_cur = 0.0, c_new = 0.0;
    bool closed = true;
    std::vector<uint32_t> cycle;
    for (uint32_t x = x0; !seen[x];) {
      seen[x] = 1;
      cycle.push_back(x);
      const double dc = rd[size_t(x) * n + x];
      const double dn = rd[size_t(x) * n + to[x]];
      if (dc < 0.0 || dn < 0.0) closed = false;
      c_cur += dc;
      c_new += dn;
      const uint32_t next = to[x];
      if (!elig[next]) {  // the slot's holder is not eligible (not reached: only eligible slots are offered)
        closed = false;
        break;
      }
      x = next;
    }
    if (!closed || !(c_cur > 0.0) || c_new > kPairMargin * c_cur) continue;
    for (uint32_t x : cycle) fin[x] = to[x];
  }
  for (uint32_t x = 0; x < n; ++x) partner_out[ia[x]] = ib[fin[x]];
}

}  // namespace pairing_detail

// partner_out is resized to cur.size(); partner_out[i] is an index into prev, or kNoPartner.
inline void PairByConstants(std::span<const DrawConsts> cur, std::span<const DrawConsts> prev,
                            std::vector<uint32_t>& partner_out) {
  partner_out.assign(cur.size(), kNoPartner);
  const auto groups_cur = pairing_detail::GroupByKey(cur);
  const auto groups_prev = pairing_detail::GroupByKey(prev);
  for (const auto& [key, ia] : groups_cur) {
    const auto it = groups_prev.find(key);
    // A key absent from prev, or whose record count differs, pairs none of its records.
    if (it == groups_prev.end() || it->second.size() != ia.size()) continue;
    const std::vector<uint32_t>& ib = it->second;
    for (uint32_t x = 0; x < uint32_t(ia.size()); ++x) partner_out[ia[x]] = ib[x];
    if (ia.size() < 2 || ia.size() > kPairGroupCap) continue;  // one record, or over the cap: occurrence
    pairing_detail::RepairGroup(cur, prev, ia, ib, partner_out);
  }
}

}  // namespace rex::graphics::unlocked
