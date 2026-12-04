// Unlocked frame rate (Batch 4): adaptive GPU/CPU budget guard.
// Pure, header-only, standard headers only; host-tested by tests/host/unlocked_host_test.cpp.
//
// Decides how many extra predicted passes fit inside a 60 Hz simulation tick (16.667 ms) without
// delaying the next real 60 Hz frame. Tracks asymmetric EWMA estimates of real-frame GPU time,
// predicted-pass GPU time, and start-save GPU time (fast rise on spikes, smooth decay on recovery),
// plus immediate backpressure cooldown whenever a hold_wait occurs.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace rex::graphics::unlocked {

struct BudgetConfig {
  double tick_ms = 1000.0 / 60.0;        // 16.6667 ms (60 Hz guest tick)
  double margin_one_ms = 1.5;            // safety headroom for 1 extra pass (120 fps)
  double margin_multi_ms = 2.0;          // safety headroom for 2+ extra passes (240 / unlocked)
  double rise_alpha = 0.35;              // fast EWMA rise on load spikes
  double fall_alpha = 0.10;              // smooth EWMA fall on recovery
  double skip_decay = 0.99;              // gentle decay of pass estimate while skipped
  double wait_bump_threshold_ms = 2.0;   // hold_wait above this triggers immediate cooldown + bump
  uint32_t wait_cooldown_ticks = 4;      // ticks to skip immediately after a real hold_wait stall
  uint32_t probe_interval = 60;          // re-probe once per 60 skipped ticks if real frame has room
};

class BudgetGuard {
 public:
  explicit BudgetGuard(BudgetConfig cfg = {}) : cfg_(cfg) {}

  void Reset() {
    have_real_ = false;
    have_pass_ = false;
    real_est_ms_ = 0.0;
    pass_est_ms_ = 0.0;
    start_est_ms_ = 0.0;
    replay_est_ms_ = 0.0;
    skipped_streak_ = 0;
    cooldown_ = 0;
  }

  void ObserveReal(double real_gpu_ms) {
    if (!(real_gpu_ms >= 0.0) || !std::isfinite(real_gpu_ms)) return;
    if (!have_real_) {
      real_est_ms_ = real_gpu_ms;
      have_real_ = true;
      return;
    }
    const double a = real_gpu_ms > real_est_ms_ ? cfg_.rise_alpha : cfg_.fall_alpha;
    real_est_ms_ += a * (real_gpu_ms - real_est_ms_);
  }

  // Observe a completed pass batch (`extra_count` >= 1 passes in one bracketed submission).
  // `pass_gpu_ms` is the total GPU time of that batch; `start_save_ms` is the tick's start save.
  void ObservePass(double pass_gpu_ms, double start_save_ms, uint32_t extra_count = 1) {
    if (!(pass_gpu_ms >= 0.0) || !std::isfinite(pass_gpu_ms)) return;
    if (!(start_save_ms >= 0.0) || !std::isfinite(start_save_ms)) start_save_ms = 0.0;
    const uint32_t count = extra_count == 0 ? 1u : extra_count;
    // Normalize single-pass cost and marginal per-extra-pass cost.
    const double per_pass = pass_gpu_ms / double(count);
    const double single_est = count == 1 ? pass_gpu_ms : per_pass;
    if (!have_pass_) {
      pass_est_ms_ = single_est;
      replay_est_ms_ = per_pass;
      start_est_ms_ = start_save_ms;
      have_pass_ = true;
    } else {
      const double ap = single_est > pass_est_ms_ ? cfg_.rise_alpha : cfg_.fall_alpha;
      pass_est_ms_ += ap * (single_est - pass_est_ms_);
      const double ar = per_pass > replay_est_ms_ ? cfg_.rise_alpha : cfg_.fall_alpha;
      replay_est_ms_ += ar * (per_pass - replay_est_ms_);
      const double as = start_save_ms > start_est_ms_ ? cfg_.rise_alpha : cfg_.fall_alpha;
      start_est_ms_ += as * (start_save_ms - start_est_ms_);
    }
    skipped_streak_ = 0;
  }

  // Immediate backpressure when the next kept tick had to wait on the previous pass's fence.
  void NoteHoldWait(double wait_ms) {
    if (!(wait_ms >= cfg_.wait_bump_threshold_ms) || !std::isfinite(wait_ms)) return;
    ++hold_wait_bumps_;
    cooldown_ = std::max(cooldown_, cfg_.wait_cooldown_ticks);
    // Reflect the overrun in pass_est_ms_ so we don't immediately re-enter a stall loop.
    if (have_pass_) {
      pass_est_ms_ += wait_ms * 0.5;
    } else {
      pass_est_ms_ = std::max(pass_est_ms_, cfg_.tick_ms - cfg_.margin_one_ms);
      have_pass_ = true;
    }
  }

  // Returns how many extra passes (0..target_extra) fit safely in the 16.667 ms tick.
  uint32_t AllowedExtraPasses(uint32_t target_extra) const {
    if (target_extra == 0) return 0;
    if (cooldown_ > 0) return 0;
    // Before we have both estimates, allow 1 warm-up probe pass to measure actual GPU cost.
    if (!have_real_ || !have_pass_) return 1;

    const double avail_one = cfg_.tick_ms - cfg_.margin_one_ms - real_est_ms_ - start_est_ms_;
    if (pass_est_ms_ <= avail_one) {
      if (target_extra == 1) return 1;
      const double avail_multi = cfg_.tick_ms - cfg_.margin_multi_ms - real_est_ms_ - start_est_ms_;
      const double marginal = std::max(replay_est_ms_, 0.25);
      if (pass_est_ms_ > avail_multi) return 1;
      const double extra_after_first = std::floor((avail_multi - pass_est_ms_) / marginal);
      const uint32_t total = 1u + (extra_after_first > 0.0 ? uint32_t(extra_after_first) : 0u);
      return std::min(target_extra, total);
    }

    // Over budget: allow a periodic probe only if the real frame itself leaves plausible room.
    if (cfg_.probe_interval > 0 && skipped_streak_ >= cfg_.probe_interval && avail_one >= 1.5) {
      return 1;
    }
    return 0;
  }

  // Whether StartTick should spend GPU time taking a start save for this tick.
  bool WantStartSave(uint32_t target_extra) const { return AllowedExtraPasses(target_extra) > 0; }

  // Called once per fight tick when the budget guard stood down (returned 0).
  void NoteSkipped() {
    ++skips_;
    if (cooldown_ > 0) {
      --cooldown_;
    } else {
      ++skipped_streak_;
    }
    if (have_pass_) {
      // Never decay below 75% of real_est_ms_ (a full scene replay cannot be wildly cheaper than real).
      const double floor_ms = have_real_ ? real_est_ms_ * 0.75 : 0.5;
      pass_est_ms_ = std::max(floor_ms, pass_est_ms_ * cfg_.skip_decay);
      replay_est_ms_ = std::max(floor_ms, replay_est_ms_ * cfg_.skip_decay);
    }
  }

  bool have_real() const { return have_real_; }
  bool have_pass() const { return have_pass_; }
  double real_est_ms() const { return real_est_ms_; }
  double pass_est_ms() const { return pass_est_ms_; }
  double start_est_ms() const { return start_est_ms_; }
  uint32_t cooldown() const { return cooldown_; }
  uint32_t skipped_streak() const { return skipped_streak_; }
  uint64_t skips() const { return skips_; }
  uint64_t hold_wait_bumps() const { return hold_wait_bumps_; }

 private:
  BudgetConfig cfg_;
  bool have_real_ = false;
  bool have_pass_ = false;
  double real_est_ms_ = 0.0;
  double pass_est_ms_ = 0.0;
  double start_est_ms_ = 0.0;
  double replay_est_ms_ = 0.0;
  uint32_t skipped_streak_ = 0;
  uint32_t cooldown_ = 0;
  uint64_t skips_ = 0;
  uint64_t hold_wait_bumps_ = 0;
};

}  // namespace rex::graphics::unlocked
