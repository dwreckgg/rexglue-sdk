// Unlocked frame rate, Stage 1 (plan Task 4, Phase B3c): the pure rules of the prediction's private constant copies
// and of its dev columns. Pure, header-only, standard headers only; host-tested by tests/host/unlocked_host_test.cpp.
//
// - SlotValidFor: a capture slot or partner array is a given tick's only when it was filled at that swap.
// - SplitBlock: one block's private copy as copies that never overlap: spans from the kept pool page, predicted rows
//   from the unit's ring (D3D12 does not order two copies into one region without a barrier; disjoint ones need none).
// - PlanCopies: one private copy per bound address, the first paired draw with predicted rows in draw order defines
//   it (the spike's per-view rule, mx@9d961717:5362-5378), with the counts cbv_conflict, cbv_unpaired and the held
//   reasons no_block and no_rows.
// - CountReversing: the csv's `reversing` over ticks N, N-1, N-2 (DampFor over whole register groups, 16 floats).
// - TopSteps and Occurrence: the pair log's top-8 selection and a draw's occurrence of its key.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

#include <rex/graphics/unlocked/pairing.h>
#include <rex/graphics/unlocked/predict_math.h>

namespace rex::graphics::unlocked {

// A slot (or partner array) stamped with `slot_swap` holds tick swap - back's data. UINT32_MAX = never filled; a
// swap below `back` has no such tick (swap 0 never sees a valid N - 1).
inline bool SlotValidFor(uint32_t slot_swap, uint32_t swap, uint32_t back) {
  return swap >= back && slot_swap == swap - back;
}

// One copy into a block's private copy: a pool span (first = byte offset in the block, count = bytes) or a ring run
// (first = the first predicted row's packed index, count = rows, 16 bytes each).
struct CopyPiece {
  bool ring;
  uint32_t first;
  uint32_t count;
};

// In: the block's size in bytes (a multiple of 16) and the sorted, distinct packed indices of its predicted rows.
// Out: copies in offset order that cover [0, size) exactly once; adjacent predicted rows are one ring run; no copy has
// 0 bytes. An index >= size / 16, an unsorted or repeated index, or a size of 0 or not a multiple of 16 is refused:
// false, `out` empty (a caller defect: the capture maps such an index to UINT32_MAX).
inline bool SplitBlock(uint32_t size, std::span<const uint32_t> rows, std::vector<CopyPiece>& out) {
  out.clear();
  if (size == 0 || size % 16 != 0) return false;
  const uint32_t float4s = size / 16;
  for (size_t i = 0; i < rows.size(); ++i) {
    if (rows[i] >= float4s) return false;
    if (i != 0 && rows[i] <= rows[i - 1]) return false;
  }
  uint32_t at = 0;  // bytes covered so far
  size_t i = 0;
  while (i < rows.size()) {
    const uint32_t first = rows[i];
    uint32_t n = 1;
    while (i + n < rows.size() && rows[i + n] == first + n) ++n;
    if (first * 16 > at) out.push_back(CopyPiece{false, at, first * 16 - at});
    out.push_back(CopyPiece{true, first, n});
    at = (first + n) * 16;
    i += n;
  }
  if (at < size) out.push_back(CopyPiece{false, at, size - at});
  return true;
}

// One draw of tick N as the copy plan sees it.
struct CopyDraw {
  uint64_t address;      // the bound address of its vertex float constants (meaningful only with `block`)
  bool block;            // a block was noted in this tick before the draw
  bool paired;           // it has a partner in tick N - 1
  uint16_t rows;         // its predicted rows: registers of the twelve used by it and its partner, packed in the block
  const uint32_t* pred;  // 48 predicted bits in pairing.h's order (the rows' components are read); null when rows == 0
};

// A private copy: the bound address and the draw (index into the plan's draws) whose predicted rows it carries.
struct CopyDef {
  uint64_t address;
  uint32_t draw;
};

struct CopyCounts {
  uint32_t conflict = 0;  // a later paired draw of a copied address whose predicted rows differ (drawn with the copy)
  uint32_t unpaired = 0;  // an unpaired draw of a copied address (drawn with the copy, accepted as in the spike)
  uint32_t no_block = 0;  // held: a paired draw with no block noted in this tick
  uint32_t no_rows = 0;   // held: a paired draw whose address gets no copy (no paired draw of it has predicted rows)
};

// The per-address first-wins rule. `order` is scratch (its capacity is kept). `defs` comes out sorted by address.
// For a copied address: every later paired draw with predicted rows is compared with the definer over the registers
// both carry (4 components each, by bits); a paired draw without rows neither defines nor is held. `held` =
// no_block + no_rows.
inline void PlanCopies(std::span<const CopyDraw> draws, std::vector<uint32_t>& order, std::vector<CopyDef>& defs,
                       CopyCounts& counts) {
  order.clear();
  defs.clear();
  counts = CopyCounts{};
  for (uint32_t i = 0; i < uint32_t(draws.size()); ++i) {
    if (draws[i].block) {
      order.push_back(i);
    } else if (draws[i].paired) {
      ++counts.no_block;
    }
  }
  // By address, then draw order (std::sort with the index as the tie-break: no allocation, unlike stable_sort).
  std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    return draws[a].address != draws[b].address ? draws[a].address < draws[b].address : a < b;
  });
  for (size_t g = 0; g < order.size();) {
    size_t e = g;
    while (e < order.size() && draws[order[e]].address == draws[order[g]].address) ++e;
    uint32_t def = kNoPartner;
    for (size_t x = g; x < e && def == kNoPartner; ++x) {
      if (draws[order[x]].paired && draws[order[x]].rows) def = order[x];
    }
    if (def != kNoPartner) defs.push_back(CopyDef{draws[def].address, def});
    for (size_t x = g; x < e; ++x) {
      const uint32_t i = order[x];
      const CopyDraw& d = draws[i];
      if (!d.paired) {
        if (def != kNoPartner) ++counts.unpaired;
        continue;
      }
      if (def == kNoPartner) {
        ++counts.no_rows;
        continue;
      }
      if (i == def || !d.rows) continue;
      const CopyDraw& f = draws[def];
      const uint32_t both = uint32_t(f.rows) & uint32_t(d.rows);
      bool differs = false;
      for (uint32_t r = 0; r < kPredRegCount && !differs; ++r) {
        if (!(both & (1u << r))) continue;
        for (uint32_t k = 0; k < 4; ++k) differs = differs || f.pred[r * 4 + k] != d.pred[r * 4 + k];
      }
      if (differs) ++counts.conflict;
    }
    g = e;
  }
}

// The csv's `reversing`: the number of draws i of tick N with a partner j in N - 1 (n_to_p) whose own partner k in
// N - 2 (p_to_pp) exists, for which some register group g (0: c21-c24, 1: c50-c53, 2: c54-c57) is used whole by all
// three ((used >> 4g) & 0xF == 0xF) and DampFor over its 16 floats with damp 0.5 is not 1.0 (the motion reversed).
// A draw reversing in several groups counts once.
inline uint32_t CountReversing(std::span<const DrawConsts> n, std::span<const DrawConsts> p,
                               std::span<const DrawConsts> pp, std::span<const uint32_t> n_to_p,
                               std::span<const uint32_t> p_to_pp) {
  uint32_t count = 0;
  for (uint32_t i = 0; i < uint32_t(n.size()) && i < uint32_t(n_to_p.size()); ++i) {
    const uint32_t j = n_to_p[i];
    if (j == kNoPartner || j >= p.size() || j >= p_to_pp.size()) continue;
    const uint32_t k = p_to_pp[j];
    if (k == kNoPartner || k >= pp.size()) continue;
    for (uint32_t g = 0; g < 3; ++g) {
      const uint32_t whole = ((uint32_t(n[i].used) >> (4 * g)) & 0xFu) & ((uint32_t(p[j].used) >> (4 * g)) & 0xFu) &
                             ((uint32_t(pp[k].used) >> (4 * g)) & 0xFu);
      if (whole != 0xFu) continue;
      if (DampFor(n[i].regs + 16 * g, p[j].regs + 16 * g, pp[k].regs + 16 * g, 16, 0.5) != 1.0) {
        ++count;
        break;
      }
    }
  }
  return count;
}

// The pair log's rows per tick.
inline constexpr uint32_t kPairLogTop = 8;

// Of the draws with a partner (partner[i] != kNoPartner), the kPairLogTop with the largest step, largest first; equal
// steps keep the lower draw index first. Returns how many were written to `out`.
inline uint32_t TopSteps(std::span<const uint32_t> partner, std::span<const float> step, uint32_t out[kPairLogTop]) {
  uint32_t n = 0;
  for (uint32_t i = 0; i < uint32_t(partner.size()) && i < uint32_t(step.size()); ++i) {
    if (partner[i] == kNoPartner) continue;
    uint32_t at = n;
    while (at > 0 && step[out[at - 1]] < step[i]) --at;
    if (at >= kPairLogTop) continue;
    const uint32_t last = n < kPairLogTop ? n : kPairLogTop - 1;
    for (uint32_t x = last; x > at; --x) out[x] = out[x - 1];
    out[at] = i;
    if (n < kPairLogTop) ++n;
  }
  return n;
}

// Draw i's occurrence of its key in its tick, from 0 (records before it with an equal DrawKey, all four fields).
inline uint32_t Occurrence(std::span<const DrawConsts> tick, uint32_t i) {
  uint32_t nth = 0;
  for (uint32_t j = 0; j < i && j < uint32_t(tick.size()); ++j) {
    const DrawKey& a = tick[j].key;
    const DrawKey& b = tick[i].key;
    if (a.vs == b.vs && a.ps == b.ps && a.primitive == b.primitive && a.index_count == b.index_count) ++nth;
  }
  return nth;
}

}  // namespace rex::graphics::unlocked
