// Unlocked frame rate, Stage 1: pacing of the predicted picture between two real ones, and the late window that
// stands the feature down when too many predicted pictures miss. Pure, header-only; host-tested by
// tests/host/unlocked_host_test.cpp.
//
// A tick is 1000/60 = 16.667 ms. The predicted picture is shown from half a tick (8.333 ms) after the real
// picture's refresh to three quarters of a tick (12.5 ms) inclusive, and only when its pass is complete.
#pragma once

#include <cstdint>
#include <deque>

namespace rex::graphics::unlocked {

struct PaceLimits {
  int64_t qpc_per_second;
};

// real_refresh + qpc_per_second / 120 (half a tick).
inline int64_t HalfTick(int64_t real_refresh_qpc, PaceLimits limits) {
  return real_refresh_qpc + limits.qpc_per_second / 120;
}

// real_refresh + qpc_per_second * 3 / 240 (three quarters of a tick).
inline int64_t LatestShow(int64_t real_refresh_qpc, PaceLimits limits) {
  return real_refresh_qpc + limits.qpc_per_second * 3 / 240;
}

enum class PaceAction : uint8_t { kWait, kPresent, kLate, kDrop };

// vblank_woke -> kDrop; before HalfTick -> kWait; from HalfTick to LatestShow inclusive: pass_complete ? kPresent :
// kWait; after LatestShow -> kLate.
inline PaceAction AtCheck(int64_t now_qpc, int64_t real_refresh_qpc, bool pass_complete, bool vblank_woke,
                          PaceLimits limits) {
  if (vblank_woke) return PaceAction::kDrop;
  if (now_qpc < HalfTick(real_refresh_qpc, limits)) return PaceAction::kWait;
  if (now_qpc <= LatestShow(real_refresh_qpc, limits)) return pass_complete ? PaceAction::kPresent : PaceAction::kWait;
  return PaceAction::kLate;
}

// The window holds the last `window` ticks in which a pass was made; a tick with no pass does not enter it. When
// `limit` or more of them are late or dropped it trips at that call of Note. Allowed() is then false for the next
// `hold` calls of Note, made or not (every tick counts; those calls add nothing to the window), and true again
// after the hold-th, with an empty window. hold = 0 means until Reset(). Reset() empties the window and clears a
// trip. Stage 1 uses (60, 6, 0): kStage1LateWindow, kStage1LateLimit, kStage1LateHold below (D1 (e): no retry).
inline constexpr uint32_t kStage1LateWindow = 60;  // made ticks in the window
inline constexpr uint32_t kStage1LateLimit = 6;    // late or dropped ticks in it that stand the feature down
inline constexpr uint32_t kStage1LateHold = 0;     // 0: stood down until Reset() (the scene gate going false)

class LateWindow {
 public:
  LateWindow(uint32_t window, uint32_t limit, uint32_t hold) : window_(window), limit_(limit), hold_(hold) {}

  // Once every tick, made or not. late_or_dropped is ignored when made is false.
  void Note(bool made, bool late_or_dropped) {
    if (tripped_) {
      if (hold_ != 0 && ++held_ >= hold_) Clear();
      return;
    }
    if (!made) return;
    ticks_.push_back(late_or_dropped);
    if (late_or_dropped) ++late_;
    if (ticks_.size() > window_) {
      if (ticks_.front()) --late_;
      ticks_.pop_front();
    }
    if (late_ >= limit_) {
      tripped_ = true;
      held_ = 0;
    }
  }

  bool Allowed() const { return !tripped_; }

  // The scene gate going false.
  void Reset() { Clear(); }

 private:
  void Clear() {
    ticks_.clear();
    late_ = 0;
    held_ = 0;
    tripped_ = false;
  }

  uint32_t window_;
  uint32_t limit_;
  uint32_t hold_;
  std::deque<bool> ticks_;  // made ticks, oldest first; true = late or dropped
  uint32_t late_ = 0;       // true entries in ticks_
  uint32_t held_ = 0;       // Note calls since the trip
  bool tripped_ = false;
};

}  // namespace rex::graphics::unlocked
