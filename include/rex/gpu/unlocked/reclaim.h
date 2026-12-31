// Unlocked frame rate, Stage 1 (plan Task 4, ruling V36 M6): the cap on a frame opening's frame-indexed reclaims while
// a predicted pass is in flight, and the count of openings the cap held back (`reclaim_deferred` in the exit line).
// Pure and platform-neutral; standard headers only (the host test compiles it under /std:c++20), so the host test
// checks the same code the D3D12 unit runs.
//
// The three frame-indexed reclaims of D3D12CommandProcessor::BeginSubmission's frame opening (constant buffer pool,
// the two bindful heap pools; the primitive processor's index pool through BeginFrame) release pages whose frame is at
// or below the value they get. A pass queued after its tick's frame closed reads that frame's pages after the frame's
// own fence has signalled, so while the pass is in flight the value is capped at the frame before the pass's first.
#pragma once

#include <cstdint>

namespace rex::gpu::unlocked {

// F_safe with no pass in flight: no cap.
inline constexpr uint64_t kNoReclaimCap = UINT64_MAX;

// F_safe: the last frame whose pass is complete or which had no pass. With a pass in flight that is the frame before
// the pass's first frame (at most one pass is in flight: the next kept tick waits for it); with none, no cap.
constexpr uint64_t SafeFrame(bool pass_in_flight, uint64_t pass_first_frame) {
  if (!pass_in_flight) return kNoReclaimCap;
  return pass_first_frame == 0 ? 0 : pass_first_frame - 1;
}

// The value handed to a frame-indexed reclaim: min(frame_completed, F_safe).
constexpr uint64_t CappedReclaimFrame(uint64_t frame_completed, uint64_t f_safe) {
  return frame_completed < f_safe ? frame_completed : f_safe;
}

// Whether the cap is below frame_completed at this opening. A reclaim that takes no frame value is skipped exactly
// when this is true.
constexpr bool ReclaimCapped(uint64_t frame_completed, uint64_t f_safe) { return f_safe < frame_completed; }

// reclaim_deferred: openings where the cap was below frame_completed, counted once per opening however many of the
// opening's reclaims ask (an opening makes one to three frame-indexed calls and one skip test).
struct OpeningCounter {
  uint64_t deferred = 0;
  bool counted = false;  // the current opening is counted already

  // A BeginSubmission that may open a frame: a new opening for the count.
  void BeginOpening() { counted = false; }

  // One reclaim of the current opening asked; capped = ReclaimCapped(...).
  void Note(bool capped) {
    if (capped && !counted) {
      ++deferred;
      counted = true;
    }
  }
};

// The hold (R2, design 2) as a pure state machine (Task 5 pre-flight A-M1, review A M1): every decision of the D3D12
// unit's PassInFlight, EndPassHold, StartTick's hold part, OnBeginSubmission's end test, HoldReclaim, ForceRelease and
// OnEndSubmission's clear. The unit keeps the fences, the wait and the logging, and passes them in: `tick_kept` and
// `lists` are the recording tick's (kept, lists handed to the GPU so far); `complete` and `wait` are callables returning
// bool (the pass fence test and the one wait), asked only where the unit asked them, since the unit's fence test has
// side effects (the pass-done stamp).
enum class HoldStart {
  kNoHold,      // no hold was on: nothing asked, nothing released
  kEnded,       // the hold ended (complete, or the wait reached the pass's fence)
  kWaitFailed,  // fix round 1 (A-M5): the wait failed; the hold stays and the tick is not kept (the unit counts it)
};

struct HoldMachine {
  bool pass_hold = false;     // a closed kept tick's pass holds the reclaims until it is seen complete
  bool release_once = false;  // a hold ended: one release block runs before the recording tick hands a list over
  // held_in_tick (counted in every rate-120 run, dev or not; printed as the last field of the rate-120 exit line, never
  // at rate 60): release blocks skipped while the recording tick is kept and has
  // handed a list over (the case the hold of the tick itself, and the reclaim cap, exist for).
  uint64_t held_in_tick = 0;

  // CloseTick of a kept tick: its pass's hold starts.
  void BeginHold() { pass_hold = true; }

  // An open kept tick is aborted before CloseTick (e.g. rollback DrainGpu / discarded swap). Keeps any in-flight GPU
  // work from that tick (such as TakeStartSave) protected until its fence completes, without premature release.
  void AbortKeptTick() {
    pass_hold = true;
    release_once = false;
  }

  // PassInFlight: a hold whose pass is not complete; the fence is asked only while holding.
  template <typename Complete>
  bool InFlight(Complete&& complete) const {
    return pass_hold && !complete();
  }

  // EndPassHold. The one release block may run now while the recording tick has handed no list to the GPU (nothing of
  // that tick can be complete, so nothing of it is released); once it has, that tick's own hold keeps its resources.
  void EndHold(bool tick_kept, uint32_t lists) {
    pass_hold = false;
    if (!(tick_kept && lists > 0)) release_once = true;
  }

  // OnBeginSubmission: the hold ends when its pass is first seen complete. True when it ended.
  template <typename Complete>
  bool EndIfComplete(Complete&& complete, bool tick_kept, uint32_t lists) {
    if (!(pass_hold && complete())) return false;
    EndHold(tick_kept, lists);
    return true;
  }

  // StartTick of a kept tick: a hold still on is over at the latest here. Not complete: wait once; a reached wait ends
  // it, a failed one keeps it (kWaitFailed: the unit makes the tick unkept).
  template <typename Complete, typename Wait>
  HoldStart StartKeptTick(Complete&& complete, Wait&& wait, uint32_t lists) {
    if (!pass_hold) return HoldStart::kNoHold;
    if (!complete() && !wait()) return HoldStart::kWaitFailed;
    EndHold(true, lists);
    return HoldStart::kEnded;
  }

  // HoldReclaim (CheckSubmissionFence at rate 120): true = the release block is skipped. The one release after a hold
  // ended is consumed by the first call.
  bool HoldReclaim(bool tick_kept, uint32_t lists) {
    if (release_once) {
      release_once = false;
      return false;
    }
    if (tick_kept && lists > 0) ++held_in_tick;
    return pass_hold || tick_kept;
  }

  // ForceRelease: the one release block runs although no submission completed.
  bool ForceRelease() const { return release_once; }

  // OnEndSubmission at rate 120: a list of the recording tick goes to the GPU; no release outside the holds from here.
  void ListSubmitted() { release_once = false; }
};

}  // namespace rex::gpu::unlocked
