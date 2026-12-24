// Unlocked frame rate (Batch 4): adaptive GPU/CPU budget guard.
// Pure, header-only, standard headers only; host-tested by tests/host/unlocked_host_test.cpp.
//
// Decides how many extra predicted passes fit inside a 60 Hz simulation tick (16.667 ms) without
// delaying the next real 60 Hz frame. Tracks asymmetric EWMA estimates of real-frame GPU time,
// predicted-pass GPU time, and start-save GPU time (fast rise on spikes, smooth decay on recovery),
// plus immediate backpressure cooldown whenever a hold_wait occurs.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace rex::gpu::unlocked {

struct BudgetConfig {
  double tick_ms = 1000.0 / 60.0;        // 16.6667 ms (60 Hz guest tick)
  double margin_one_ms = 0.8;            // safety headroom for 1 extra pass (120 fps; fits tight 4x scales)
  double margin_multi_ms = 2.0;          // safety headroom for 2+ extra passes (180 / 240 / unlocked)
  double rise_alpha = 0.35;              // fast EWMA rise on load spikes
  double fall_alpha = 0.10;              // smooth EWMA fall on recovery
  double skip_decay = 0.99;              // gentle decay of pass estimate while skipped
  double wait_bump_threshold_ms = 2.0;        // single-pass hold_wait above this triggers immediate cooldown
  double multi_wait_bump_threshold_ms = 1.0;  // multi-pass hold_wait above this steps down max_extra_cap_
  uint32_t wait_cooldown_ticks = 4;           // ticks to skip immediately after a single-pass hold_wait stall
  uint32_t multi_backoff_ticks = 120;         // initial ticks to cap multi-pass extra count after a multi-pass hold_wait
  uint32_t multi_backoff_max_ticks = 600;     // maximum exponential backoff ticks (10 s) for repeated multi-pass overruns
  uint32_t multi_level_decay_ticks = 120;     // clean ticks at the pass count that failed, per backoff level given back
  uint32_t late_streak_threshold = 2;         // consecutive late ticks before backing off (avoids tripping on isolated hitches)
  uint32_t late_window_threshold = 3;         // wholly late multi-pass ticks among the last 8 that back off without a streak
  uint32_t late_cooldown_ticks = 30;          // initial ticks to stand down after sustained single-pass SlotLatest misses (0.5 s)
  uint32_t late_cooldown_max_ticks = 240;     // maximum exponential cooldown ticks (4 s) for repeated single-pass late probes
  uint32_t probe_interval = 60;               // re-probe once per 60 skipped ticks if real frame has room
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
    last_extra_ = 1;
    max_extra_cap_ = 3;
    multi_backoff_ = 0;
    multi_backoff_level_ = 0;
    multi_failed_extra_ = 0;
    multi_clean_ticks_ = 0;
    multi_unproven_ = false;
    consecutive_late_ticks_ = 0;
    whole_late_ticks_ = 0;
    whole_late_history_ = 0;
    late_backoff_level_ = 0;
  }

  // Called when a new scene starts (scene.h SceneSpan) so stale estimates from menus, loading screens, or a
  // lighter previous stage never cause a cold-start overshoot.
  void OnSceneEnter() { Reset(); }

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

  // Record how many extra passes were just submitted (so a hold_wait on the next tick knows whether to step down
  // multi-pass extra count rather than dropping all the way to 60 fps).
  void NoteSubmittedExtra(uint32_t extra_count) {
    last_extra_ = extra_count == 0 ? 1u : extra_count;
    if (multi_backoff_ > 0) {
      --multi_backoff_;
      if (multi_backoff_ == 0 && max_extra_cap_ < 3u) {
        ++max_extra_cap_;
        multi_unproven_ = true;
        if (max_extra_cap_ < 3u) {
          multi_backoff_ = cfg_.multi_backoff_ticks;
        }
      }
    }
  }

  // Observe a completed pass batch (`extra_count` >= 1 passes in one bracketed submission).
  // `pass_gpu_ms` is the total GPU time of that batch; `start_save_ms` is the tick's start save.
  void ObservePass(double pass_gpu_ms, double start_save_ms, uint32_t extra_count = 1) {
    if (!(pass_gpu_ms >= 0.0) || !std::isfinite(pass_gpu_ms)) return;
    if (!(start_save_ms >= 0.0) || !std::isfinite(start_save_ms)) start_save_ms = 0.0;
    const uint32_t count = extra_count == 0 ? 1u : extra_count;
    if (!have_pass_) {
      const double per_pass = pass_gpu_ms / double(count);
      pass_est_ms_ = count == 1 ? pass_gpu_ms : per_pass;
      replay_est_ms_ = count == 1 ? pass_gpu_ms * 0.85 : per_pass;
      start_est_ms_ = start_save_ms;
      have_pass_ = true;
    } else {
      if (count == 1) {
        const double ap = pass_gpu_ms > pass_est_ms_ ? cfg_.rise_alpha : cfg_.fall_alpha;
        pass_est_ms_ += ap * (pass_gpu_ms - pass_est_ms_);
        // Keep marginal replay estimate grounded relative to single-pass cost if never measured multi-pass.
        const double implied = pass_gpu_ms * 0.85;
        const double ar = implied > replay_est_ms_ ? cfg_.rise_alpha : cfg_.fall_alpha;
        replay_est_ms_ += ar * (implied - replay_est_ms_);
      } else {
        // Multi-pass batch: keep pass_est_ms_ intact (do not dilute it downward) and measure true marginal cost.
        const double avg = pass_gpu_ms / double(count);
        const double raw_marginal = (pass_gpu_ms - pass_est_ms_) / double(count - 1);
        const double marginal = std::clamp(raw_marginal, avg * 0.70, avg);
        const double ar = marginal > replay_est_ms_ ? cfg_.rise_alpha : cfg_.fall_alpha;
        replay_est_ms_ += ar * (marginal - replay_est_ms_);
      }
      const double as = start_save_ms > start_est_ms_ ? cfg_.rise_alpha : cfg_.fall_alpha;
      start_est_ms_ += as * (start_save_ms - start_est_ms_);
    }
    skipped_streak_ = 0;
  }

  // Immediate backpressure when the next kept tick had to wait on the previous pass's fence. That wait delays a real
  // frame, so one is enough for a step down. The backoff level is shared with NotePassPacing and sinks the same way,
  // so rare waits do not add up to long backoffs over a fight.
  void NoteHoldWait(double wait_ms) {
    const double threshold = last_extra_ > 1 ? cfg_.multi_wait_bump_threshold_ms : cfg_.wait_bump_threshold_ms;
    if (!(wait_ms >= threshold) || !std::isfinite(wait_ms)) return;
    ++hold_wait_bumps_;
    if (last_extra_ > 1) {
      // Multi-pass overran: step down max_extra_cap_ (e.g. 3->2 or 2->1) instead of dropping to 60 fps,
      // with exponential backoff so a heavy stage doesn't stall every second re-testing an unsustainable tier.
      StepDownMulti(last_extra_, 1u);
      if (have_pass_) {
        replay_est_ms_ += wait_ms * 0.5;
      }
      return;
    }
    cooldown_ = std::max(cooldown_, cfg_.wait_cooldown_ticks);
    // Reflect the overrun in pass_est_ms_ so we don't immediately re-enter a stall loop.
    if (have_pass_) {
      pass_est_ms_ += wait_ms * 0.5;
    } else {
      pass_est_ms_ = std::max(pass_est_ms_, cfg_.tick_ms - cfg_.margin_one_ms);
      have_pass_ = true;
    }
  }

  // Pacing feedback once a tick's submitted predicted batch finishes (or is dropped before the next swap).
  // Catches passes that fit the 16.67 ms GPU budget on paper but still miss SlotLatest (+12.50 ms for 120 fps),
  // preventing 100%-late thrash loops while tolerating isolated single-tick hitches: a step down needs
  // late_streak_threshold late ticks in a row. The wholly late ones among them count one step each, so a GPU that never
  // makes it ends up where a step per tick would have put it. A wholly late tick at a cap no clean tick has confirmed
  // yet (just lowered by this rule, or just raised) steps down at once; one with fewer passes than the cap says nothing
  // about it. late_window_threshold wholly late ticks among the last 8 step down too, in a row or not.
  void NotePassPacing(uint32_t extra_count, uint32_t presented_count, uint32_t late_or_dropped_count) {
    if (extra_count == 0) return;
    if (extra_count > 1) {
      const bool whole_late = late_or_dropped_count != 0 && presented_count == 0;
      whole_late_history_ = uint8_t((whole_late_history_ << 1) | (whole_late ? 1u : 0u));
    }
    if (late_or_dropped_count == 0) {
      if (presented_count > 0) {
        consecutive_late_ticks_ = 0;
        whole_late_ticks_ = 0;
        if (presented_count >= extra_count) {
          late_backoff_level_ = 0;
          NoteCleanMulti(extra_count);
        }
      }
      return;
    }
    ++consecutive_late_ticks_;
    if (extra_count > 1) {
      multi_clean_ticks_ = 0;
      if (presented_count == 0) ++whole_late_ticks_;
      const bool failed_again = multi_unproven_ && extra_count >= max_extra_cap_ && presented_count == 0;
      const bool often = presented_count == 0 && uint32_t(std::popcount(whole_late_history_)) >= cfg_.late_window_threshold;
      if (failed_again || often || consecutive_late_ticks_ >= cfg_.late_streak_threshold) {
        ++late_bumps_;
        StepDownMulti(extra_count, std::max(whole_late_ticks_, 1u));
        multi_unproven_ = true;
        consecutive_late_ticks_ = 0;
        whole_late_ticks_ = 0;
      }
      return;
    }
    if (late_backoff_level_ > 0 || consecutive_late_ticks_ >= cfg_.late_streak_threshold) {
      ++late_bumps_;
      consecutive_late_ticks_ = 0;
      whole_late_ticks_ = 0;
      const uint32_t shift = std::min<uint32_t>(late_backoff_level_, 4u);
      const uint32_t scaled = cfg_.late_cooldown_ticks << shift;
      const uint32_t backoff = std::min<uint32_t>(scaled, cfg_.late_cooldown_max_ticks);
      cooldown_ = std::max(cooldown_, backoff);
      if (late_backoff_level_ < 4u) ++late_backoff_level_;
    }
  }

  // Returns how many extra passes (0..target_extra) fit safely in the 16.667 ms tick.
  uint32_t AllowedExtraPasses(uint32_t target_extra) const {
    if (target_extra == 0) return 0;
    if (cooldown_ > 0) return 0;
    // Before we have both estimates, allow 1 warm-up probe pass to measure actual GPU cost —
    // unless we already observed a heavy real fight frame (e.g. cold GPU boost clock) that leaves
    // no plausible room for even one full replay pass.
    if (!have_real_ || !have_pass_) {
      if (have_real_ && real_est_ms_ * 1.85 + cfg_.margin_one_ms > cfg_.tick_ms) return 0;
      return 1;
    }

    const double avail_one = cfg_.tick_ms - cfg_.margin_one_ms - real_est_ms_ - start_est_ms_;
    if (pass_est_ms_ <= avail_one) {
      const uint32_t capped_target = std::min(target_extra, max_extra_cap_);
      if (capped_target <= 1) return 1;
      const double avail_multi = cfg_.tick_ms - cfg_.margin_multi_ms - real_est_ms_ - start_est_ms_;
      const double marginal = std::max(replay_est_ms_, 0.25);
      if (pass_est_ms_ > avail_multi) return 1;
      const double extra_after_first = std::floor((avail_multi - pass_est_ms_) / marginal);
      const uint32_t total = 1u + (extra_after_first > 0.0 ? uint32_t(extra_after_first) : 0u);
      return std::min(capped_target, total);
    }

    // Over budget: allow a periodic probe only if the real frame itself leaves plausible room.
    if (cfg_.probe_interval > 0 && skipped_streak_ >= cfg_.probe_interval && avail_one >= 1.5) {
      return 1;
    }
    return 0;
  }

  // Whether StartTick should spend GPU time taking a start save for this tick.
  bool WantStartSave(uint32_t target_extra) const { return AllowedExtraPasses(target_extra) > 0; }

  // Extra passes allowed for a tick at Pass() time. If StartTick already skipped the start save due to
  // BudgetGuard, stand down cleanly as no-headroom even if mid-tick GPU harvests lowered estimates,
  // avoiding wasted prediction work and false "no start save" pass failures.
  uint32_t AllowedExtraPassesForTick(uint32_t target_extra, bool start_skipped_for_guard) const {
    if (start_skipped_for_guard) return 0;
    return AllowedExtraPasses(target_extra);
  }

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
  uint32_t max_extra_cap() const { return max_extra_cap_; }
  uint32_t skipped_streak() const { return skipped_streak_; }
  uint64_t skips() const { return skips_; }
  uint64_t hold_wait_bumps() const { return hold_wait_bumps_; }
  uint64_t late_bumps() const { return late_bumps_; }

 private:
  // Lowers the cap `steps` below the pass count that failed; each step also lengthens the backoff. The cap counts as
  // confirmed here, so that a batch whose fence wait stepped down is not charged again by its own pacing report.
  void StepDownMulti(uint32_t failed_extra, uint32_t steps) {
    max_extra_cap_ = std::min(max_extra_cap_, failed_extra > steps ? failed_extra - steps : 1u);
    for (uint32_t i = 0; i < steps; ++i) {
      const uint32_t shift = std::min<uint32_t>(multi_backoff_level_, 4u);
      const uint32_t scaled = cfg_.multi_backoff_ticks << shift;
      multi_backoff_ = std::max(multi_backoff_, std::min<uint32_t>(scaled, cfg_.multi_backoff_max_ticks));
      if (multi_backoff_level_ < 4u) ++multi_backoff_level_;
    }
    multi_failed_extra_ = failed_extra;
    multi_clean_ticks_ = 0;
    multi_unproven_ = false;
    whole_late_history_ = 0;
  }

  // A tick whose passes were all in time. Only ticks with at least as many passes as the last failure had give a level
  // back: clean ticks with fewer passes, during the backoff itself, say nothing about the count that failed.
  void NoteCleanMulti(uint32_t extra_count) {
    if (extra_count >= max_extra_cap_) multi_unproven_ = false;
    if (multi_backoff_level_ == 0 || extra_count < multi_failed_extra_) return;
    if (++multi_clean_ticks_ >= cfg_.multi_level_decay_ticks) {
      multi_clean_ticks_ = 0;
      --multi_backoff_level_;
    }
  }

  BudgetConfig cfg_;
  bool have_real_ = false;
  bool have_pass_ = false;
  double real_est_ms_ = 0.0;
  double pass_est_ms_ = 0.0;
  double start_est_ms_ = 0.0;
  double replay_est_ms_ = 0.0;
  uint32_t skipped_streak_ = 0;
  uint32_t cooldown_ = 0;
  uint32_t last_extra_ = 1;
  uint32_t max_extra_cap_ = 3;
  uint32_t multi_backoff_ = 0;
  uint32_t multi_backoff_level_ = 0;
  uint32_t multi_failed_extra_ = 0;      // pass count of the last step down
  uint32_t multi_clean_ticks_ = 0;       // clean ticks in a row at that count or more, since the last level change
  bool multi_unproven_ = false;          // the cap changed and no clean tick has confirmed it yet
  uint32_t consecutive_late_ticks_ = 0;
  uint32_t whole_late_ticks_ = 0;        // those of the late streak that showed no predicted picture
  uint8_t whole_late_history_ = 0;       // the last 8 multi-pass ticks since a step down, newest in bit 0, 1 = no picture
  uint32_t late_backoff_level_ = 0;
  uint64_t skips_ = 0;
  uint64_t hold_wait_bumps_ = 0;
  uint64_t late_bumps_ = 0;
};

}  // namespace rex::gpu::unlocked
