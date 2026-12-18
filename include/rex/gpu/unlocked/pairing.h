// Unlocked frame rate, Stage 1: pairing the draws of tick N with those of tick N - 1 by their constants, so a
// predicted picture extrapolates each draw from its own previous values. Pure, header-only; host-tested by
// tests/host/unlocked_host_test.cpp.
//
// The rule is the Stage 0 spike's b11 register pairing (sdk-mx mx_spike.h, ledger U69), with the plan's
// deviations: the start is the n-th occurrence inside the key group (no stage-1 vertex fit before it). When a key's
// record counts differ between ticks (e.g. a repeated stage prop entering or leaving the frustum) and both sides are
// within kPairGroupCap, surviving records are greedily matched by smallest RegsDistance within kUnequalPairMaxStep;
// unmatched records get kNoPartner.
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
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace rex::gpu::unlocked {

struct DrawKey {
  uint64_t vs, ps;
  uint32_t primitive, index_count;
};

struct DrawConsts {
  DrawKey key;
  // kPredFloatCount (112) floats: 28 registers = 7 x 4x4 matrix groups in order:
  //   0..3:   c21-c24 (rigid MVP / main camera VP â€” SelectCamera / CameraStep read slots 0..3)
  //   4..7:   c50-c53 (bone 0 world matrix)
  //   8..11:  c54-c57 (bone 1 world matrix)
  //   12..15: c58-c61 (bone 2 world matrix â€” 4-bone skinned characters & dinosaurs)
  //   16..19: c62-c65 (bone 3 world matrix â€” 4-bone skinned characters & dinosaurs)
  //   20..23: c29-c32 (skinned / reflection / world-space camera VP)
  //   24..27: c12-c15 (shadow-map MVP)
  const float* regs;
  // Bit i set when the vertex shader's constant map uses register i of the 28.
  uint32_t used;
};

inline constexpr uint32_t kNoPartner = UINT32_MAX;

// The number of predicted registers (7 x 4x4 transform matrix groups: c21-24, c50-65, c29-32, c12-15).
inline constexpr uint32_t kPredRegCount = 28;
inline constexpr uint32_t kPredGroupCount = kPredRegCount / 4;
inline constexpr uint32_t kPredFloatCount = kPredRegCount * 4;

// A re-paired cycle is kept when its distance total is at most this share of the occurrence mapping's total.
// Fitted on one stage (the Playground) in Stage 0; Task 6 re-measures.
inline constexpr double kPairMargin = 0.5;

// Key groups of more records than this keep the occurrence mapping (the greedy pass is n^2 in the group).
inline constexpr uint32_t kPairGroupCap = 64;

// Cap for unequal-count groups (e.g. repeated stage props with >64 instances such as Biolab Core cloning-tube panels).
inline constexpr uint32_t kUnequalPairGroupCap = 256;

// Max per-component relative step (|a - b| / max(1, |a|)) allowed when pairing across frustum-entry/exit shifts
// (unequal-count groups and 1-in/1-out equal-count cycles). Keeps surviving props paired while refusing false
// cross-pairs between unrelated props.
inline constexpr float kUnequalPairMaxStep = 0.25f;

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

// Reusable scratch for zero-allocation per-tick pairing.
struct PairScratch {
  struct Entry {
    DrawKey key;
    uint32_t index;
  };
  struct Candidate {
    double dist;
    uint32_t own, x, y;
  };
  std::vector<Entry> cur_sorted;
  std::vector<Entry> prev_sorted;
  std::vector<Candidate> cands;
};

namespace pairing_detail {

inline bool KeyEqual(const DrawKey& a, const DrawKey& b) {
  return a.vs == b.vs && a.ps == b.ps && a.primitive == b.primitive && a.index_count == b.index_count;
}

inline bool KeyLess(const DrawKey& a, const DrawKey& b) {
  if (a.vs != b.vs) return a.vs < b.vs;
  if (a.ps != b.ps) return a.ps < b.ps;
  if (a.primitive != b.primitive) return a.primitive < b.primitive;
  return a.index_count < b.index_count;
}

inline bool EntryLess(const PairScratch::Entry& a, const PairScratch::Entry& b) {
  if (a.key.vs != b.key.vs) return a.key.vs < b.key.vs;
  if (a.key.ps != b.key.ps) return a.key.ps < b.key.ps;
  if (a.key.primitive != b.key.primitive) return a.key.primitive < b.key.primitive;
  if (a.key.index_count != b.key.index_count) return a.key.index_count < b.key.index_count;
  return a.index < b.index;
}

inline void BuildSorted(std::span<const DrawConsts> tick, std::vector<PairScratch::Entry>& out) {
  out.resize(tick.size());
  for (uint32_t i = 0; i < uint32_t(tick.size()); ++i) {
    out[i] = PairScratch::Entry{tick[i].key, i};
  }
  std::sort(out.begin(), out.end(), EntryLess);
}

// Max |a - b| / max(1, |a|) over shared used registers; +inf on any non-finite shared component.
inline float RelativeStep(const DrawConsts& a, const DrawConsts& b) {
  const uint32_t both = uint32_t(a.used) & uint32_t(b.used);
  float step = 0.0f;
  for (uint32_t i = 0; i < kPredRegCount; ++i) {
    if (!(both & (1u << i))) continue;
    for (uint32_t k = 0; k < 4; ++k) {
      const float x = a.regs[i * 4 + k];
      const float y = b.regs[i * 4 + k];
      if (!std::isfinite(x) || !std::isfinite(y)) return std::numeric_limits<float>::infinity();
      const float s = std::fabs(x - y) / std::max(1.0f, std::fabs(x));
      if (s > step) step = s;
    }
  }
  return step;
}

// Re-pairs one key group of equal counts (2 <= n <= kPairGroupCap) using stack arrays + reusable cands.
// Occurrence x <-> x is already written to partner_out.
inline void RepairGroup(std::span<const DrawConsts> cur, std::span<const DrawConsts> prev,
                        const PairScratch::Entry* ia, const PairScratch::Entry* ib, uint32_t n,
                        std::vector<PairScratch::Candidate>& cands, std::vector<uint32_t>& partner_out) {
  std::array<uint8_t, kPairGroupCap> elig{};
  for (uint32_t x = 0; x < n; ++x) elig[x] = cur[ia[x].index].used != 0 ? 1u : 0u;
  // rd[x * n + y]: the distance of candidate (x, y), or -1 when (x, y) is not a candidate.
  std::array<double, kPairGroupCap * kPairGroupCap> rd;
  const size_t nn = size_t(n) * n;
  for (size_t i = 0; i < nn; ++i) rd[i] = -1.0;
  cands.clear();
  for (uint32_t x = 0; x < n; ++x) {
    if (!elig[x]) continue;
    const DrawConsts& d = cur[ia[x].index];
    for (uint32_t y = 0; y < n; ++y) {
      if (!elig[y]) continue;  // slot y is held by occurrence y; offered only when that record is eligible
      const DrawConsts& q = prev[ib[y].index];
      if (q.used != d.used) continue;
      const double dist = RegsDistance(d, q);
      rd[size_t(x) * n + y] = dist;
      cands.push_back(PairScratch::Candidate{dist, y == x ? 0u : 1u, x, y});
    }
  }
  std::sort(cands.begin(), cands.end(), [](const PairScratch::Candidate& l, const PairScratch::Candidate& r) {
    if (l.dist != r.dist) return l.dist < r.dist;
    if (l.own != r.own) return l.own < r.own;
    return l.x != r.x ? l.x < r.x : l.y < r.y;
  });
  std::array<uint32_t, kPairGroupCap> to;
  std::array<uint8_t, kPairGroupCap> taken{};
  for (uint32_t x = 0; x < n; ++x) to[x] = kNoPartner;
  for (const PairScratch::Candidate& c : cands) {
    if (to[c.x] != kNoPartner || taken[c.y]) continue;
    to[c.x] = c.y;
    taken[c.y] = 1;
  }
  for (uint32_t x = 0; x < n; ++x) {
    if (elig[x] && to[x] == kNoPartner) return;  // an eligible record got no slot: the group keeps occurrence
  }
  // Cycles of the change: from record x, the next member is the record whose occurrence slot is to[x].
  std::array<uint8_t, kPairGroupCap> seen{};
  std::array<uint32_t, kPairGroupCap> fin;
  std::array<uint32_t, kPairGroupCap> cycle;
  for (uint32_t x = 0; x < n; ++x) fin[x] = x;
  for (uint32_t x0 = 0; x0 < n; ++x0) {
    if (!elig[x0] || seen[x0] || to[x0] == x0) continue;
    double c_cur = 0.0, c_new = 0.0;
    bool closed = true;
    uint32_t cycle_len = 0;
    for (uint32_t x = x0; !seen[x];) {
      seen[x] = 1;
      cycle[cycle_len++] = x;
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
    if (!closed || !(c_cur > 0.0)) continue;
    if (c_new <= kPairMargin * c_cur) {
      for (uint32_t k = 0; k < cycle_len; ++k) fin[cycle[k]] = to[cycle[k]];
      continue;
    }
    // 1-in / 1-out frustum shift salvage: when a cycle of length >= 3 is rejected only because one or more leftover
    // edges pair a newly-entered prop with an exited prop on the opposite edge (RelativeStep > kUnequalPairMaxStep),
    // keep the surviving edges (if they beat kPairMargin on their own) and leave only the mismatched edge(s) unpaired.
    if (cycle_len >= 3) {
      double g_cur = 0.0, g_new = 0.0;
      uint32_t good_cnt = 0, bad_cnt = 0;
      std::array<uint8_t, kPairGroupCap> is_good{};
      for (uint32_t k = 0; k < cycle_len; ++k) {
        const uint32_t x = cycle[k];
        if (RelativeStep(cur[ia[x].index], prev[ib[to[x]].index]) <= kUnequalPairMaxStep) {
          is_good[k] = 1;
          ++good_cnt;
          g_cur += rd[size_t(x) * n + x];
          g_new += rd[size_t(x) * n + to[x]];
        } else {
          ++bad_cnt;
        }
      }
      if (good_cnt >= 2 && bad_cnt >= 1 && g_cur > 0.0 && g_new <= kPairMargin * g_cur) {
        for (uint32_t k = 0; k < cycle_len; ++k) {
          fin[cycle[k]] = is_good[k] ? to[cycle[k]] : kNoPartner;
        }
      }
    }
  }
  for (uint32_t x = 0; x < n; ++x) {
    partner_out[ia[x].index] = (fin[x] == kNoPartner) ? kNoPartner : ib[fin[x]].index;
  }
}

// Greedily pairs surviving draws in a key group whose record count changed between ticks (cn != pn, both <= cap),
// e.g. when a repeated stage prop enters or leaves the camera frustum. Candidates require equal non-zero `used`
// masks and RelativeStep <= kUnequalPairMaxStep; unmatched draws stay kNoPartner.
inline void PairUnequalGroup(std::span<const DrawConsts> cur, std::span<const DrawConsts> prev,
                             const PairScratch::Entry* ia, uint32_t cn, const PairScratch::Entry* ib, uint32_t pn,
                             std::vector<PairScratch::Candidate>& cands, std::vector<uint32_t>& partner_out) {
  cands.clear();
  for (uint32_t x = 0; x < cn; ++x) {
    const DrawConsts& d = cur[ia[x].index];
    if (d.used == 0) continue;
    for (uint32_t y = 0; y < pn; ++y) {
      const DrawConsts& q = prev[ib[y].index];
      if (q.used != d.used) continue;
      if (RelativeStep(d, q) > kUnequalPairMaxStep) continue;
      const double dist = RegsDistance(d, q);
      cands.push_back(PairScratch::Candidate{dist, y == x ? 0u : 1u, x, y});
    }
  }
  std::sort(cands.begin(), cands.end(), [](const PairScratch::Candidate& l, const PairScratch::Candidate& r) {
    if (l.dist != r.dist) return l.dist < r.dist;
    if (l.own != r.own) return l.own < r.own;
    return l.x != r.x ? l.x < r.x : l.y < r.y;
  });
  std::array<uint8_t, kUnequalPairGroupCap> cur_taken{};
  std::array<uint8_t, kUnequalPairGroupCap> prev_taken{};
  for (const PairScratch::Candidate& c : cands) {
    if (cur_taken[c.x] || prev_taken[c.y]) continue;
    cur_taken[c.x] = 1;
    prev_taken[c.y] = 1;
    partner_out[ia[c.x].index] = ib[c.y].index;
  }
}

}  // namespace pairing_detail

// partner_out is resized to cur.size(); partner_out[i] is an index into prev, or kNoPartner.
// Reuses `scratch` to avoid heap allocations after warm-up.
inline void PairByConstants(std::span<const DrawConsts> cur, std::span<const DrawConsts> prev,
                            std::vector<uint32_t>& partner_out, PairScratch& scratch) {
  partner_out.assign(cur.size(), kNoPartner);
  if (cur.empty() || prev.empty()) return;
  pairing_detail::BuildSorted(cur, scratch.cur_sorted);
  pairing_detail::BuildSorted(prev, scratch.prev_sorted);
  const auto& cs = scratch.cur_sorted;
  const auto& ps = scratch.prev_sorted;
  size_t ci = 0, pi = 0;
  while (ci < cs.size() && pi < ps.size()) {
    const DrawKey& ck = cs[ci].key;
    size_t ce = ci + 1;
    while (ce < cs.size() && pairing_detail::KeyEqual(cs[ce].key, ck)) ++ce;
    // Advance pi until ps[pi].key >= ck.
    while (pi < ps.size() && pairing_detail::KeyLess(ps[pi].key, ck)) ++pi;
    if (pi == ps.size() || !pairing_detail::KeyEqual(ps[pi].key, ck)) {
      ci = ce;
      continue;
    }
    size_t pe = pi + 1;
    while (pe < ps.size() && pairing_detail::KeyEqual(ps[pe].key, ck)) ++pe;
    const uint32_t cn = uint32_t(ce - ci);
    const uint32_t pn = uint32_t(pe - pi);
    if (cn == pn) {
      for (uint32_t x = 0; x < cn; ++x) partner_out[cs[ci + x].index] = ps[pi + x].index;
      if (cn >= 2 && cn <= kPairGroupCap) {
        pairing_detail::RepairGroup(cur, prev, &cs[ci], &ps[pi], cn, scratch.cands, partner_out);
      }
    } else if (cn <= kUnequalPairGroupCap && pn <= kUnequalPairGroupCap) {
      pairing_detail::PairUnequalGroup(cur, prev, &cs[ci], cn, &ps[pi], pn, scratch.cands, partner_out);
    }
    ci = ce;
    pi = pe;
  }
}

// Convenience overload (allocates a local scratch; kept for callers and unit tests).
inline void PairByConstants(std::span<const DrawConsts> cur, std::span<const DrawConsts> prev,
                            std::vector<uint32_t>& partner_out) {
  PairScratch scratch;
  PairByConstants(cur, prev, partner_out, scratch);
}

}  // namespace rex::gpu::unlocked
