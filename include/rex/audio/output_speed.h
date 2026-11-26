// The output's speed follower: when an online match runs below full speed the game makes less sound than
// the speaker plays, so the output queue runs dry and the callback fills silence (a crackle). These parts
// let the speaker slow down with the game instead (SDL's stream frequency ratio), and fade whatever gap is
// left over 2 ms at each edge.
//   ProductionRate  how fast the game makes sound, from the audio lockstep's grants (1.0 = full speed).
//   SpeedFollower   the ratio to play at, from that rate and the queue depth: never above 1, floor 0.5.
//   GapFade         a 2 ms ramp down into a silence run and up out of it.
//   AudioSpeedStats cumulative counters for the driver's diagnostics.
// Pure (no SDL, no cvars, no clocks), so tests/host/output_speed_host_test.cpp can drive it.

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rex::audio {

// One output chunk is 256 frames at 48 kHz (5.333 ms): 187.5 chunks a second at full speed.
constexpr uint32_t kOutputChunkFrames = 256;
constexpr double kOutputChunksPerSecond = 48000.0 / 256.0;

struct SpeedFollowParams {
  // Of the queue size: the smoothed depth at which the depth term is 0.
  float target_fraction;
  // Ratio change per chunk of smoothed depth above (+) or below (-) the target.
  float kp;
  // Weight of each new depth sample in the moving average, in (0, 1].
  float smoothing;
  // The most the ratio moves per pop, down and up.
  float slew_down;
  float slew_up;
  // The lowest ratio (0.5: below 30 fps a gap is more honest than half-speed sound).
  float floor;
  // Grant intervals in the production-rate window (a multiple of 8).
  uint32_t rate_window;
};

// From the full-speed measurement (187.5 chunks a second, queue 8, full-speed rate noise) and a simulator
// sweep over the host test's pins (Task 3 Step 5, ledger A24): target 2.75 of 8 chunks, 0.012 per chunk of
// depth error, a slow depth average (0.03), slew 0.002 down / 0.012 up per pop, a 24-grant (0.4 s) rate
// window. floor is fixed by the design.
inline constexpr SpeedFollowParams kSpeedFollowDefaults = {0.34375f, 0.012f, 0.03f, 0.002f, 0.012f, 0.5f, 24};
static_assert(kSpeedFollowDefaults.rate_window > 0 && kSpeedFollowDefaults.rate_window % 8 == 0);

// The game's sound production rate, from the grants the audio lockstep hands out at each frame boundary.
// OnGrant is called once per grant with n > 0 chunks (a call with n == 0 is a wait and is not passed; one
// that arrives anyway is ignored: it moves neither the window nor the clock), with the host's steady
// clock in seconds. Rate() is, over the last `window` intervals between grants,
// the chunks of the grants that END those intervals over the sum of those intervals with the single
// longest one replaced by the median of the window's intervals (the mean of the two middle values),
// divided by 187.5 (R-I). Every grant's chunks are kept, and `window` is a multiple of 8 (whole
// 3,3,3,3,3,3,3,4 cycles), so a steady 60 fps reads exactly 1.0 and 50 fps 0.8333 from any phase, and one
// stall does not register. It is 1.0 until window + 1 grants have been seen, never negative, and may
// exceed 1 (the follower clamps). A clock step backwards counts as a zero interval. Not thread safe
// (Rate() sorts into a member scratch buffer).
class ProductionRate {
 public:
  explicit ProductionRate(uint32_t window)
      : window_(window > 0 ? window : 8), dt_(window_, 0.0), chunks_(window_, 0), sorted_(window_, 0.0) {
    assert(window > 0 && window % 8 == 0 && "ProductionRate: window must be a multiple of 8");
  }

  void OnGrant(uint32_t chunks, double t_s) {
    if (chunks == 0) return;
    if (have_last_) {
      const double dt = t_s - last_t_;
      dt_[head_] = dt > 0.0 ? dt : 0.0;
      chunks_[head_] = chunks;
      head_ = (head_ + 1) % window_;
      if (count_ < window_) ++count_;
    }
    have_last_ = true;
    last_t_ = t_s;
  }

  float Rate() const {
    if (count_ < window_) return 1.0f;
    double sum_dt = 0.0;
    uint64_t sum_chunks = 0;
    for (size_t i = 0; i < window_; ++i) {
      sum_dt += dt_[i];
      sum_chunks += chunks_[i];
      sorted_[i] = dt_[i];
    }
    std::sort(sorted_.begin(), sorted_.end());
    const size_t mid = window_ / 2;
    const double median = window_ % 2 == 0 ? (sorted_[mid - 1] + sorted_[mid]) / 2.0 : sorted_[mid];
    const double time = sum_dt - sorted_[window_ - 1] + median;  // the longest replaced by the median
    if (!(time > 0.0)) return 1.0f;  // no time measured (a clock that stood still)
    return float(double(sum_chunks) / time / kOutputChunksPerSecond);
  }

  void Reset() {
    have_last_ = false;
    last_t_ = 0.0;
    head_ = 0;
    count_ = 0;
  }

 private:
  size_t window_;
  std::vector<double> dt_;
  std::vector<uint32_t> chunks_;
  mutable std::vector<double> sorted_;
  size_t head_ = 0;
  size_t count_ = 0;
  bool have_last_ = false;
  double last_t_ = 0.0;
};

// The ratio the speaker plays at. OnPop is called once per chunk taken from the queue (not for a silence
// chunk: the ratio holds through a gap), with the depth left after the pop and the production rate:
//   smoothed += smoothing * (depth - smoothed)
//   wanted    = clamp(production_rate + kp * (smoothed - target_fraction * queue_frames), floor, 1)
//   (signed: a queue above the target pulls up, R-I)
//   if depth + 1 >= queue_frames, wanted = 1 (the queue was full before this pop: the producer may be
//   waiting, and then the measured rate is the speaker's own, R-I)
// and the ratio moves toward wanted by at most slew_down / slew_up. Reset: ratio 1, smoothed =
// queue_frames. Not thread safe (the device thread only).
class SpeedFollower {
 public:
  SpeedFollower(SpeedFollowParams p, uint32_t queue_frames)
      : p_(p), queue_frames_(queue_frames), smoothed_(float(queue_frames)) {}

  float OnPop(uint32_t depth_after_pop, float production_rate) {
    smoothed_ += p_.smoothing * (float(depth_after_pop) - smoothed_);
    const float rate = std::isfinite(production_rate) ? production_rate : 1.0f;
    const float term = p_.kp * (smoothed_ - p_.target_fraction * float(queue_frames_));
    float wanted = std::min(std::max(rate + term, p_.floor), 1.0f);
    if (uint64_t(depth_after_pop) + 1 >= queue_frames_) wanted = 1.0f;
    if (wanted < ratio_) {
      ratio_ = std::max(wanted, ratio_ - p_.slew_down);
    } else {
      ratio_ = std::min(wanted, ratio_ + p_.slew_up);
    }
    return ratio_;
  }

  void Reset() {
    ratio_ = 1.0f;
    smoothed_ = float(queue_frames_);
  }

  float ratio() const { return ratio_; }
  float smoothed_depth() const { return smoothed_; }

 private:
  SpeedFollowParams p_;
  uint32_t queue_frames_;
  float smoothed_;
  float ratio_ = 1.0f;
};

// A 2 ms (96-frame) ramp at each edge of a silence run, on interleaved float samples.
//   OnSilence: the FIRST silence chunk after sound writes frame i < 96 = last[c] * (1 - (i + 1) / 96)
//     (frame 95 = 0) from the last played frame, zeros after it, and counts a fade out; later chunks of
//     the same silence run are all zeros.
//   OnSound: the first sound chunk after a silence run that began with a ramp has frame i < 96
//     multiplied by (i + 1) / 96 (frame 95 unchanged) and counts a fade in. Every OnSound keeps the
//     chunk's last frame as played.
// At start-up and after Reset, silence is zeros and counts nothing, and the next sound is not faded in.
// Reset keeps the counters. Channels beyond kMaxChannels ramp from 0. Not thread safe.
class GapFade {
 public:
  static constexpr uint32_t kFadeFrames = 96;
  static constexpr uint32_t kMaxChannels = 8;

  void OnSound(float* s, uint32_t frames, uint32_t channels) {
    if (frames == 0 || channels == 0) return;
    if (state_ == State::kRampedSilence) {
      const uint32_t n = std::min(frames, kFadeFrames);
      for (uint32_t i = 0; i < n; ++i) {
        const float g = float(i + 1) / float(kFadeFrames);
        for (uint32_t c = 0; c < channels; ++c) s[size_t(i) * channels + c] *= g;
      }
      ++fades_in_;
    }
    const float* last = s + size_t(frames - 1) * channels;
    for (uint32_t c = 0; c < kMaxChannels; ++c) last_[c] = c < channels ? last[c] : 0.0f;
    state_ = State::kSound;
  }

  void OnSilence(float* s, uint32_t frames, uint32_t channels) {
    if (frames == 0 || channels == 0) return;
    std::fill(s, s + size_t(frames) * channels, 0.0f);
    if (state_ != State::kSound) return;
    const uint32_t n = std::min(frames, kFadeFrames);
    for (uint32_t i = 0; i < n; ++i) {
      const float g = 1.0f - float(i + 1) / float(kFadeFrames);
      for (uint32_t c = 0; c < channels && c < kMaxChannels; ++c) s[size_t(i) * channels + c] = last_[c] * g;
    }
    ++fades_out_;
    state_ = State::kRampedSilence;
  }

  void Reset() {
    state_ = State::kIdle;
    last_.fill(0.0f);
  }

  uint64_t fades_out() const { return fades_out_; }
  uint64_t fades_in() const { return fades_in_; }

 private:
  // kIdle: start-up or after Reset. kSound: the last chunk was sound. kRampedSilence: in a silence run
  // that began with a ramp.
  enum class State { kIdle, kSound, kRampedSilence };
  State state_ = State::kIdle;
  std::array<float, kMaxChannels> last_{};
  uint64_t fades_out_ = 0;
  uint64_t fades_in_ = 0;
};

// Cumulative output-speed counters since start (plain C layout: it crosses the DLL).
//   pops         chunks taken by the callback, silence included
//   silence      silence chunks (empty queue)
//   follow_pops  pops that fed the follower (ratio following on, a real chunk)
//   depth_hist   depth after each pop, bin DepthHistBin(depth)
//   ratio_hist   ratio after each pop, bin RatioHistBin(ratio), one count per pop
//   rate_sum     the production rate passed to each follow pop (window mean = delta / delta follow_pops)
//   fades_out, fades_in   GapFade's counters
//   queue_frames the queue size; drivers: output drivers created
struct AudioSpeedStats {
  uint64_t pops;
  uint64_t silence;
  uint64_t follow_pops;
  uint64_t depth_hist[65];
  uint64_t ratio_hist[52];
  double rate_sum;
  uint64_t fades_out;
  uint64_t fades_in;
  uint32_t queue_frames;
  uint32_t drivers;
};
// The game and the SDK DLL must agree on the layout.
static_assert(sizeof(AudioSpeedStats) == 992);

// depth_hist bin: the depth, the last bin holding 64 and above.
inline uint32_t DepthHistBin(uint32_t depth) {
  return std::min<uint32_t>(depth, 64);
}

// ratio_hist bin: min(50, floor((r - 0.5) * 100)) for r < 1 (clamped at 0 below the floor), 51 for r == 1
// (and above, which the follower never returns). A ratio in [0.5, 1) lands in 0..49; bin 50 stays empty.
inline uint32_t RatioHistBin(float r) {
  if (r >= 1.0f) return 51;
  const float b = std::floor((r - 0.5f) * 100.0f);
  if (!(b > 0.0f)) return 0;
  return std::min<uint32_t>(uint32_t(b), 50);
}

}  // namespace rex::audio
