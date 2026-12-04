/**
 * @file        apu/output_speed.h
 * @brief       Online output speed follower, production rate estimator, and silence edge fader
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <rex/netplay/audio_control.h>
#include <rex/types.h>

namespace rex::apu {

using rex::netplay::AudioSpeedStats;

/** One output chunk is 256 frames at 48 kHz (5.333 ms): 187.5 chunks a second at full speed. */
inline constexpr u32 kOutputChunkFrames = 256;
inline constexpr f64 kOutputChunksPerSecond = 48000.0 / 256.0;

struct SpeedFollowParams {
  f32 target_fraction; /**< Fraction of queue size where the depth term is 0. */
  f32 kp;              /**< Ratio change per chunk of smoothed depth error. */
  f32 smoothing;       /**< Weight of each new depth sample in the moving average, in (0, 1]. */
  f32 slew_down;       /**< Maximum ratio decrease per pop. */
  f32 slew_up;         /**< Maximum ratio increase per pop. */
  f32 floor;           /**< Minimum playback ratio (0.5). */
  u32 rate_window;     /**< Grant intervals in the production-rate window (a multiple of 8). */
};

inline constexpr SpeedFollowParams kSpeedFollowDefaults = {0.34375f, 0.012f, 0.03f, 0.002f,
                                                           0.012f,   0.5f,   24};
static_assert(kSpeedFollowDefaults.rate_window > 0 && kSpeedFollowDefaults.rate_window % 8 == 0);

/**
 * Estimates the game's sound production rate from lockstep advance grants (1.0 = full speed).
 * Over the last `window` intervals between grants, replaces the single longest interval with the
 * median so one stall does not bias the estimate. Not thread safe.
 */
class ProductionRate {
 public:
  explicit ProductionRate(u32 window)
      : window_(window > 0 ? window : 8),
        dt_(window_, 0.0),
        chunks_(window_, 0),
        sorted_(window_, 0.0) {
    assert(window > 0 && window % 8 == 0 && "ProductionRate: window must be a multiple of 8");
  }

  void OnGrant(u32 chunks, f64 t_s) {
    if (chunks == 0) {
      return;
    }
    if (have_last_) {
      const f64 dt = t_s - last_t_;
      dt_[head_] = dt > 0.0 ? dt : 0.0;
      chunks_[head_] = chunks;
      head_ = (head_ + 1) % window_;
      if (count_ < window_) {
        ++count_;
      }
    }
    have_last_ = true;
    last_t_ = t_s;
  }

  f32 Rate() const {
    if (count_ < window_) {
      return 1.0f;
    }
    f64 sum_dt = 0.0;
    u64 sum_chunks = 0;
    for (size_t i = 0; i < window_; ++i) {
      sum_dt += dt_[i];
      sum_chunks += chunks_[i];
      sorted_[i] = dt_[i];
    }
    std::sort(sorted_.begin(), sorted_.end());
    const size_t mid = window_ / 2;
    const f64 median = window_ % 2 == 0 ? (sorted_[mid - 1] + sorted_[mid]) / 2.0 : sorted_[mid];
    const f64 time = sum_dt - sorted_[window_ - 1] + median;
    if (!(time > 0.0)) {
      return 1.0f;
    }
    return static_cast<f32>(static_cast<f64>(sum_chunks) / time / kOutputChunksPerSecond);
  }

  void Reset() {
    have_last_ = false;
    last_t_ = 0.0;
    head_ = 0;
    count_ = 0;
  }

 private:
  size_t window_;
  std::vector<f64> dt_;
  std::vector<u32> chunks_;
  mutable std::vector<f64> sorted_;
  size_t head_ = 0;
  size_t count_ = 0;
  bool have_last_ = false;
  f64 last_t_ = 0.0;
};

/**
 * Computes the playback frequency ratio from queue depth and production rate, clamped to
 * [floor, 1.0] and slew-rate limited per pop. Not thread safe (mixing/device thread only).
 */
class SpeedFollower {
 public:
  SpeedFollower(SpeedFollowParams p, u32 queue_frames)
      : p_(p), queue_frames_(queue_frames), smoothed_(static_cast<f32>(queue_frames)) {}

  f32 OnPop(u32 depth_after_pop, f32 production_rate) {
    smoothed_ += p_.smoothing * (static_cast<f32>(depth_after_pop) - smoothed_);
    const f32 rate = std::isfinite(production_rate) ? production_rate : 1.0f;
    const f32 term = p_.kp * (smoothed_ - p_.target_fraction * static_cast<f32>(queue_frames_));
    f32 wanted = std::min(std::max(rate + term, p_.floor), 1.0f);
    if (static_cast<u64>(depth_after_pop) + 1 >= queue_frames_) {
      wanted = 1.0f;
    }
    if (wanted < ratio_) {
      ratio_ = std::max(wanted, ratio_ - p_.slew_down);
    } else {
      ratio_ = std::min(wanted, ratio_ + p_.slew_up);
    }
    return ratio_;
  }

  void Reset() {
    ratio_ = 1.0f;
    smoothed_ = static_cast<f32>(queue_frames_);
  }

  void Reconfigure(u32 queue_frames) {
    queue_frames_ = queue_frames;
    Reset();
  }

  f32 ratio() const { return ratio_; }
  f32 smoothed_depth() const { return smoothed_; }

 private:
  SpeedFollowParams p_;
  u32 queue_frames_;
  f32 smoothed_;
  f32 ratio_ = 1.0f;
};

/**
 * 2 ms (96-frame) linear ramp at each edge of a silence run on interleaved float samples.
 * Not thread safe (mixing/device thread only).
 */
class GapFade {
 public:
  static constexpr u32 kFadeFrames = 96;
  static constexpr u32 kMaxChannels = 8;

  void OnSound(f32* s, u32 frames, u32 channels) {
    if (frames == 0 || channels == 0) {
      return;
    }
    if (state_ == State::kRampedSilence) {
      const u32 n = std::min(frames, kFadeFrames);
      for (u32 i = 0; i < n; ++i) {
        const f32 g = static_cast<f32>(i + 1) / static_cast<f32>(kFadeFrames);
        for (u32 c = 0; c < channels; ++c) {
          s[static_cast<size_t>(i) * channels + c] *= g;
        }
      }
      ++fades_in_;
    }
    const f32* last = s + static_cast<size_t>(frames - 1) * channels;
    for (u32 c = 0; c < kMaxChannels; ++c) {
      last_[c] = c < channels ? last[c] : 0.0f;
    }
    state_ = State::kSound;
  }

  void OnSilence(f32* s, u32 frames, u32 channels) {
    if (frames == 0 || channels == 0) {
      return;
    }
    std::fill(s, s + static_cast<size_t>(frames) * channels, 0.0f);
    if (state_ != State::kSound) {
      return;
    }
    const u32 n = std::min(frames, kFadeFrames);
    for (u32 i = 0; i < n; ++i) {
      const f32 g = 1.0f - static_cast<f32>(i + 1) / static_cast<f32>(kFadeFrames);
      for (u32 c = 0; c < channels && c < kMaxChannels; ++c) {
        s[static_cast<size_t>(i) * channels + c] = last_[c] * g;
      }
    }
    ++fades_out_;
    state_ = State::kRampedSilence;
  }

  void Reset() {
    state_ = State::kIdle;
    last_.fill(0.0f);
  }

  u64 fades_out() const { return fades_out_; }
  u64 fades_in() const { return fades_in_; }

 private:
  enum class State { kIdle, kSound, kRampedSilence };
  State state_ = State::kIdle;
  std::array<f32, kMaxChannels> last_{};
  u64 fades_out_ = 0;
  u64 fades_in_ = 0;
};

/** Snaps ratios within 1e-4 of 1.0 to exactly 1.0 (bin 51). */
inline f32 SnapRatio(f32 r) {
  return std::fabs(1.0f - r) < 1e-4f ? 1.0f : r;
}

/** depth_hist bin: the depth, with the last bin holding 64 and above. */
inline u32 DepthHistBin(u32 depth) {
  return std::min<u32>(depth, 64);
}

/**
 * ratio_hist bin: min(50, floor((r - 0.5) * 100)) for r < 1, 51 for r >= 1.
 */
inline u32 RatioHistBin(f32 r) {
  if (r >= 1.0f) {
    return 51;
  }
  const f32 b = std::floor((r - 0.5f) * 100.0f);
  if (!(b > 0.0f)) {
    return 0;
  }
  return std::min<u32>(static_cast<u32>(b), 50);
}

}  // namespace rex::apu
