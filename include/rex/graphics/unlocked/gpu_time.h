// Unlocked frame rate, Stage 1 (plan Task 4 Phase B3d): the pure rules of uf_tick.csv's three GPU-time columns
// (`real_gpu_ms`, `pass_gpu_ms`, `real_done_ms`, behind DOA4_UF_GPU_TIME=1) and the ledger of timestamp pairs and
// ticks the D3D12 unit drives. Pure and platform-neutral; standard headers only (the host test compiles it under
// /std:c++20), no D3D12 types: the unit records the stamps and reads the readback, this file decides what they mean.
//
// Definitions (brief task-4b3d rev 2):
// - The tick of a real submission: SubmissionTick(is_swap, SwapsEntered()) (the spike's SubmissionSwap, mx 2373).
//   NoteSwapEntry counts IssueSwap at its entry, so inside IssueSwap n the counter is n + 1 and the swap's own
//   EndSubmission(true) is tick n; a non-swap submission made inside IssueSwap n, and the prefetch submission after
//   it, count to tick n + 1 (accepted, m7).
// - real_gpu_ms (row n): the sum over tick n's real submissions of (end - begin); empty when there was none, when one
//   went untimed (its pair slot still busy), when one is still pending when row n is written, or (fix round 1, I1)
//   when tick n's own swap submission was not stamped.
// - pass_gpu_ms (row n): start save (end - begin) when one was executed for swap n, plus pass (end - begin) when the
//   pass of swap n was executed; empty when neither ran, or one is untimed or pending when row n is written.
// - real_done_ms (row n): ToStamp(end stamp of the refresh's submission of tick n) - V, V = the newest guest vblank
//   stamp read at OnSwapEntry n; empty when the refresh did not run, V is 0, no submission qualified, or the stamp is
//   untimed or pending when row n is written.
// - pass_end_ms (row n; fix round 1 of Task 4 Step 10, B-I1, ledger V70): ToStamp(end stamp of swap n's pass pair, the
//   kPass part only, never the start save's) minus the reference SetPassRef gave tick n (done_ref: the StampNow of
//   swap n's real refresh); empty when no pass pair of swap n was harvested timed when row n is written, or the
//   reference is 0. The GPU's own completion time of the pass, unlike pass_done_ms (a poll's upper bound).
// - ToStamp: cpu_cal + (gpu - gpu_cal) * qpc_freq / gpu_freq, signed, exact for 1 hour either side of the calibration
//   at gpu_freq up to 10^10 and qpc_freq up to 10^8 (M4); the remainder term truncates toward zero.
#pragma once

#include <cstdint>

namespace rex::graphics::unlocked::gpu {

// Rows are held this many swaps with GPU time on, so late GPU results still reach them (brief (6b)).
inline constexpr uint32_t kGpuHold = 3;
// Pair slots: the real ring (one pair per base submission, keyed by submission number; the spike's 256, mx 2875) and
// the unit ring (8 ticks, two parts each: start save and pass). A pair is queries 2i and 2i + 1.
inline constexpr uint32_t kRealPairs = 256;
inline constexpr uint32_t kUnitTicks = 8;
inline constexpr uint32_t kUnitPairs = 2 * kUnitTicks;
inline constexpr uint32_t kPairs = kRealPairs + kUnitPairs;
inline constexpr uint32_t kQueries = 2 * kPairs;
// Per-tick accumulators (tick % kTickRing); at most kGpuHold + 2 ticks are alive at once.
inline constexpr uint32_t kTickRing = 8;
inline constexpr uint32_t kNoPair = UINT32_MAX;

// The tick a real submission belongs to (`swaps_entered` = SwapsEntered() when EndSubmission runs).
constexpr uint32_t SubmissionTick(bool is_swap, uint32_t swaps_entered) {
  return is_swap ? swaps_entered - 1 : swaps_entered;
}

// OnSwapEntry(swap) writes the rows older than this: swap - kGpuHold with GPU time on (0 below kGpuHold), else swap
// (B3c's write-at-n+1, unchanged).
constexpr uint32_t FlushBound(uint32_t swap, bool gpu_time) {
  if (!gpu_time) return swap;
  return swap < kGpuHold ? 0 : swap - kGpuHold;
}

// GPU timestamp ticks to the platform clock's ticks (QPC), signed. q * qpc_freq <= 3.6e3 s * 1e8 and
// r * qpc_freq < 1e10 * 1e8 = 1e18 stay inside int64 for the stated range.
constexpr int64_t ToStamp(uint64_t gpu, uint64_t gpu_cal, int64_t cpu_cal, uint64_t gpu_freq, int64_t qpc_freq) {
  const int64_t d = static_cast<int64_t>(gpu - gpu_cal);  // modulo 2^64, then signed: a stamp may precede gpu_cal
  const int64_t f = static_cast<int64_t>(gpu_freq);
  const int64_t q = d / f;
  const int64_t r = d % f;  // same sign as d
  return cpu_cal + q * qpc_freq + r * qpc_freq / f;
}

// A cell is filled when its tick had at least one stamped item, none untimed and none still pending.
constexpr bool CellHave(uint32_t items, uint32_t untimed, uint32_t pending) {
  return items > 0 && untimed == 0 && pending == 0;
}

// The real pair of a base submission, and the unit pair of (tick, part).
enum class UnitPart : uint32_t { kStartSave = 0, kPass = 1 };
constexpr uint32_t RealPair(uint64_t submission) { return uint32_t(submission % kRealPairs); }
constexpr uint32_t UnitPair(uint32_t tick, UnitPart part) {
  return kRealPairs + (tick % kUnitTicks) * 2 + uint32_t(part);
}

// The newest clock calibration (GetClockCalibration on the direct queue) and both frequencies.
struct Calibration {
  uint64_t gpu = 0;
  int64_t cpu = 0;
  uint64_t gpu_freq = 0;
  int64_t qpc_freq = 0;
};

// Row n's three cells in clock ticks (the D3D12 unit converts them to ms).
struct Cells {
  bool have_real = false;
  uint64_t real_ticks = 0;  // GPU ticks
  bool have_pass = false;
  uint64_t pass_ticks = 0;  // GPU ticks
  bool have_done = false;
  int64_t done_qpc = 0;  // QPC ticks: the refresh's end stamp minus V
  bool have_pass_end = false;  // fix round 1 (B-I1): pass_end_ms
  int64_t pass_end_qpc = 0;    // QPC ticks: the pass pair's end stamp minus the tick's SetPassRef reference
};

struct Totals {
  uint64_t rows = 0;              // Take calls
  uint64_t real_lists = 0;        // real submissions seen (BeginReal)
  uint64_t real_lists_max = 0;    // the most real submissions in one taken tick
  uint64_t real_untimed = 0;      // real submissions whose slot was busy, or whose pair read end < begin
  uint64_t unit_untimed = 0;      // unit parts whose slot was busy, or whose pair read end < begin
  uint64_t unit_unexecuted = 0;   // unit pairs armed and disarmed (a stand-down after the begin stamp)
  uint64_t late = 0;              // results for a tick already written, and accumulators reused while unwritten
  uint64_t no_refresh_stamp = 0;  // a refresh ran but no submission qualified as its own
  uint64_t start_ticks = 0;       // harvested start save GPU ticks, total
  uint64_t pass_ticks = 0;        // harvested pass GPU ticks, total
};

// The pair-and-tick ledger (brief rev 2 M1, M2, M6): fixed arrays, no allocation.
// Pair states: free; armed (unit only: stamps recorded, list not executed); submitted (with the fence value that
// signals its completion). Only submitted pairs whose value the fence has passed are read; an armed pair never is.
class Ledger {
 public:
  enum : uint8_t { kFree = 0, kArmed = 1, kSubmitted = 2 };

  // A real submission (number `submission`, the value the base's fence signals for it) of tick `tick`: its pair, or
  // kNoPair when the slot is busy (that submission goes untimed). The base executes every list it closes, so the
  // pair is submitted at once. Remembered as the last real submission (MarkRefresh).
  uint32_t BeginReal(uint64_t submission, uint32_t tick, bool is_swap) {
    ++totals_.real_lists;
    last_ = Last{true, tick, is_swap, kNoPair};
    TickAcc* a = Open(tick);
    if (!a) return kNoPair;
    ++a->real_lists;
    const uint32_t i = RealPair(submission);
    Pair& p = pairs_[i];
    if (p.state != kFree) {
      ++a->real_untimed;
      ++totals_.real_untimed;
      return kNoPair;
    }
    p.state = kSubmitted;
    p.tick = tick;
    p.value = submission;
    ++a->real_pending;
    if (is_swap) a->swap_seen = true;  // fix round 1 (I1): the tick's own swap submission was stamped
    last_.pair = i;
    return i;
  }

  // The unit's begin stamp of `part` for tick `tick`: its pair (armed), or kNoPair when the slot is busy.
  uint32_t ArmUnit(UnitPart part, uint32_t tick) {
    Attempt& t = attempt_[uint32_t(part)];
    if (t.open) DisarmUnit(part);
    t = Attempt{true, tick, kNoPair};
    const uint32_t i = UnitPair(tick, part);
    Pair& p = pairs_[i];
    if (p.state != kFree) return kNoPair;
    p.state = kArmed;
    p.tick = tick;
    p.value = 0;
    t.pair = i;
    return i;
  }

  // Every return between the begin stamp and the line after the Signal: back to free, counted. No-op when nothing
  // was armed for `part`.
  void DisarmUnit(UnitPart part) {
    Attempt& t = attempt_[uint32_t(part)];
    if (!t.open) return;
    if (t.pair != kNoPair && pairs_[t.pair].state == kArmed) pairs_[t.pair].state = kFree;
    ++totals_.unit_unexecuted;
    t = Attempt{};
  }

  // The line after the Signal that followed the part's ExecuteCommandLists, with the value it signalled.
  void SubmitUnit(UnitPart part, uint64_t value) {
    Attempt& t = attempt_[uint32_t(part)];
    if (!t.open) return;
    TickAcc* a = Open(t.tick);
    if (t.pair != kNoPair) {
      Pair& p = pairs_[t.pair];
      if (a) {
        p.state = kSubmitted;
        p.value = value;
        ++a->unit_parts;
        ++a->unit_pending;
      } else {
        p.state = kFree;  // its tick is written already (never expected): not read
      }
    } else {
      ++totals_.unit_untimed;
      if (a) {
        ++a->unit_parts;
        ++a->unit_untimed;
      }
    }
    t = Attempt{};
  }

  // OnSwapEntry: the last real submission is forgotten (the refresh's is the last one between OnSwapEntry n and
  // AfterRefresh n).
  void ClearLast() { last_ = Last{}; }

  // AfterRefresh n with `refreshed` true: the last real submission is the refresh's when it was a swap submission of
  // tick n; otherwise no_refresh_stamp is counted and the cell stays empty.
  bool MarkRefresh(uint32_t tick) {
    TickAcc* a = Find(tick);
    if (!last_.valid || !last_.is_swap || last_.tick != tick || !a) {
      ++totals_.no_refresh_stamp;
      return false;
    }
    a->refresh_marked = true;
    a->refresh_pair = last_.pair;  // kNoPair: it went untimed, the cell stays empty
    return true;
  }

  // OnSwapEntry n: V, the newest guest vblank stamp (0 = none).
  void SetVblank(uint32_t tick, int64_t vblank) {
    if (TickAcc* a = Open(tick)) a->vblank = vblank;
  }

  // Fix round 1 (B-I1, V70): a pass of swap `tick` was made; `ref` = done_ref, the StampNow of swap tick's real
  // refresh (0 = none: the pass_end cell stays empty). Per tick, like the vblank.
  void SetPassRef(uint32_t tick, int64_t ref) {
    if (TickAcc* a = Open(tick)) a->pass_ref = ref;
  }

  // Reads every submitted pair whose fence value has been passed (real: the base's submission fence; unit: the
  // unit's fence), frees it and adds it to its tick; a result for a tick already written is counted late. `read(i,
  // begin, end)` reads pair i's two stamps. The refresh's end stamp converts with `cal`.
  template <typename Read>
  void Harvest(uint64_t real_completed, uint64_t unit_completed, Read&& read, const Calibration& cal) {
    for (uint32_t i = 0; i < kPairs; ++i) {
      Pair& p = pairs_[i];
      if (p.state != kSubmitted) continue;
      const bool real = i < kRealPairs;
      if (p.value > (real ? real_completed : unit_completed)) continue;
      uint64_t begin = 0, end = 0;
      read(i, begin, end);
      p.state = kFree;
      TickAcc* a = Find(p.tick);
      if (!a) {
        ++totals_.late;
        continue;
      }
      uint32_t& pending = real ? a->real_pending : a->unit_pending;
      if (pending) --pending;
      if (end < begin) {
        if (real) {
          ++a->real_untimed;
          ++totals_.real_untimed;
        } else {
          ++a->unit_untimed;
          ++totals_.unit_untimed;
        }
        continue;
      }
      const uint64_t span = end - begin;
      if (real) {
        a->real_sum += span;
        if (a->refresh_marked && a->refresh_pair == i) {
          a->done_have = true;
          a->done_stamp = ToStamp(end, cal.gpu, cal.cpu, cal.gpu_freq, cal.qpc_freq);
        }
      } else {
        a->unit_sum += span;
        if ((i - kRealPairs) % 2 == uint32_t(UnitPart::kStartSave)) {
          totals_.start_ticks += span;
          a->start_sum += span;
        } else {
          totals_.pass_ticks += span;
          a->pass_sum += span;
          // Fix round 1 (B-I1): the pass part's own end stamp (never the start save's), for pass_end_ms.
          a->pass_end_have = true;
          a->pass_end_stamp = ToStamp(end, cal.gpu, cal.cpu, cal.gpu_freq, cal.qpc_freq);
        }
      }
    }
  }

  // Batch 4: feed newly completed real-frame and pass GPU durations to the adaptive budget guard as soon as
  // their pairs are harvested (without waiting for the kGpuHold CSV flush delay).
  template <typename OnReal, typename OnPass>
  void DrainCompletedForGuard(OnReal&& on_real, OnPass&& on_pass) {
    for (TickAcc& a : accs_) {
      if (!a.used) continue;
      if (!a.guard_real_fed && a.swap_seen && CellHave(a.real_lists, a.real_untimed, a.real_pending)) {
        a.guard_real_fed = true;
        on_real(a.tick, a.real_sum);
      }
      if (!a.guard_pass_fed && a.pass_end_have && CellHave(a.unit_parts, a.unit_untimed, a.unit_pending)) {
        a.guard_pass_fed = true;
        on_pass(a.tick, a.pass_sum, a.start_sum);
      }
    }
  }

  // Row `tick` is written: its cells, then its accumulator is freed (a later result for it is late).
  Cells Take(uint32_t tick) {
    Cells c;
    ++totals_.rows;
    if (tick + 1 > next_take_) next_take_ = tick + 1;
    TickAcc* a = Find(tick);
    if (!a) return c;
    // Fix round 1 (I1): a tick whose swap submission was not stamped (the run's last tick, after Finish stopped the
    // stamping) holds only part of its submissions: no cell.
    c.have_real = a->swap_seen && CellHave(a->real_lists, a->real_untimed, a->real_pending);
    c.real_ticks = a->real_sum;
    c.have_pass = CellHave(a->unit_parts, a->unit_untimed, a->unit_pending);
    c.pass_ticks = a->unit_sum;
    c.have_done = a->done_have && a->vblank != 0;
    c.done_qpc = a->done_stamp - a->vblank;
    c.have_pass_end = a->pass_end_have && a->pass_ref != 0;
    c.pass_end_qpc = a->pass_end_stamp - a->pass_ref;
    if (a->real_lists > totals_.real_lists_max) totals_.real_lists_max = a->real_lists;
    *a = TickAcc{};
    return c;
  }

  const Totals& totals() const { return totals_; }
  // Fix round 1 (M1): pairs submitted and not yet harvested (Finish: their cells are empty; the exit line's
  // pending_at_finish). Armed pairs are not counted.
  uint64_t PendingCount() const {
    uint64_t n = 0;
    for (const Pair& p : pairs_) n += p.state == kSubmitted ? 1 : 0;
    return n;
  }
  uint8_t PairState(uint32_t i) const { return i < kPairs ? pairs_[i].state : kFree; }
  bool Holds(uint32_t tick) const {
    const TickAcc& a = accs_[tick % kTickRing];
    return a.used && a.tick == tick;
  }

 private:
  struct Pair {
    uint8_t state = kFree;
    uint32_t tick = 0;
    uint64_t value = 0;
  };
  struct TickAcc {
    bool used = false;
    uint32_t tick = 0;
    uint32_t real_lists = 0, real_untimed = 0, real_pending = 0;
    uint64_t real_sum = 0;
    bool swap_seen = false;  // fix round 1 (I1): its is_swap submission was stamped (required by real_gpu_ms)
    uint32_t unit_parts = 0, unit_untimed = 0, unit_pending = 0;
    uint64_t unit_sum = 0;
    uint64_t start_sum = 0;
    uint64_t pass_sum = 0;
    bool guard_real_fed = false;
    bool guard_pass_fed = false;
    int64_t vblank = 0;
    bool refresh_marked = false;
    uint32_t refresh_pair = kNoPair;
    bool done_have = false;
    int64_t done_stamp = 0;
    bool pass_end_have = false;  // fix round 1 (B-I1): the kPass pair was harvested timed
    int64_t pass_end_stamp = 0;  // its end through ToStamp (QPC ticks)
    int64_t pass_ref = 0;        // SetPassRef: done_ref of this tick's pass (0 = none)
  };
  struct Last {
    bool valid = false;
    uint32_t tick = 0;
    bool is_swap = false;
    uint32_t pair = kNoPair;
  };
  struct Attempt {
    bool open = false;
    uint32_t tick = 0;
    uint32_t pair = kNoPair;
  };

  // Tick `tick`'s accumulator, opened when absent; nullptr for a tick already written (counted late). A slot holding
  // another unwritten tick is reused: that tick's results are lost (counted late).
  TickAcc* Open(uint32_t tick) {
    if (tick < next_take_) {
      ++totals_.late;
      return nullptr;
    }
    TickAcc& a = accs_[tick % kTickRing];
    if (a.used && a.tick == tick) return &a;
    if (a.used) ++totals_.late;
    a = TickAcc{};
    a.used = true;
    a.tick = tick;
    return &a;
  }
  TickAcc* Find(uint32_t tick) {
    TickAcc& a = accs_[tick % kTickRing];
    return (a.used && a.tick == tick) ? &a : nullptr;
  }

  Pair pairs_[kPairs];
  TickAcc accs_[kTickRing];
  Attempt attempt_[2];
  Last last_;
  uint32_t next_take_ = 0;
  Totals totals_;
};

}  // namespace rex::graphics::unlocked::gpu
