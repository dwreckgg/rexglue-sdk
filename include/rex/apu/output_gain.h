/**
 * @file        apu/output_gain.h
 * @brief       Output stage master volume, stereo downmix make-up gain, and soft peak limiter
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <rex/netplay/audio_control.h>
#include <rex/types.h>

namespace rex::apu {

inline constexpr i32 kVolumePercentMin = rex::netplay::kVolumePercentMin;
inline constexpr i32 kVolumePercentMax = rex::netplay::kVolumePercentMax;
inline constexpr i32 kVolumePercentDefault = rex::netplay::kVolumePercentDefault;
inline constexpr f32 kStereoDownmixMakeup = rex::netplay::kStereoDownmixMakeup;

/**
 * Linear gain for a volume percentage (0..200) on a stream of `stream_channels` channels (2 or 6).
 */
inline f32 OutputGainFor(i32 volume_percent, u32 stream_channels) {
  const i32 percent = std::clamp(volume_percent, kVolumePercentMin, kVolumePercentMax);
  const f32 volume = static_cast<f32>(percent) / 100.0f;
  return stream_channels == 2 ? volume * kStereoDownmixMakeup : volume;
}

/**
 * Applies a gain to interleaved float samples chunk by chunk and keeps peaks inside the ceiling.
 * A chunk whose peak times gain exceeds kCeiling falls to the lower gain on a straight line that
 * starts at the gain of the chunk before, so the border has no step, and is steep enough that no
 * sample clips. Afterwards the reduction relaxes by kReleasePerChunk per chunk, ramped across the
 * chunk, and never faster than the current chunk allows. One instance per output mix; not thread
 * safe.
 */
class OutputGain {
 public:
  static constexpr f32 kCeiling = 0.98f;
  /** One chunk is 256 frames at 48 kHz (5.33 ms): full recovery takes about half a second. */
  static constexpr f32 kReleasePerChunk = 0.01f;

  /**
   * Scales `count` interleaved samples of `channels` channels in place. Returns true when the
   * limiter reduced any sample of this chunk.
   */
  bool Process(f32* samples, size_t count, u32 channels, f32 gain) {
    if (count == 0) {
      return false;
    }
    f32 peak = 0.0f;
    for (size_t i = 0; i < count; ++i) {
      if (!std::isfinite(samples[i])) {
        samples[i] = 0.0f;
      }
      peak = std::max(peak, std::fabs(samples[i]));
    }
    const f32 scaled = peak * gain;
    const f32 target = scaled > kCeiling ? kCeiling / scaled : 1.0f;
    const f32 start = reduction_;
    if (target < start) {
      Fall(samples, count, channels, gain, start, target);
      reduction_ = target;
      return true;
    }
    if (target == start) {
      if (gain == 1.0f && target == 1.0f) {
        return false;
      }
      const f32 factor = gain * target;
      for (size_t i = 0; i < count; ++i) {
        samples[i] *= factor;
      }
      return target < 1.0f;
    }
    reduction_ = std::min(target, start + kReleasePerChunk);
    const f32 step = (reduction_ - start) / static_cast<f32>(count);
    for (size_t i = 0; i < count; ++i) {
      samples[i] *= gain * (start + step * static_cast<f32>(i + 1));
    }
    return true;
  }

  void Reset() { reduction_ = 1.0f; }

  /** The limiter's factor after the last chunk: 1 when not reducing. */
  f32 reduction() const { return reduction_; }

 private:
  /** Lowers the reduction from `start` to `target` by the same amount per frame. */
  static void Fall(f32* samples, size_t count, u32 channels, f32 gain, f32 start, f32 target) {
    const size_t frames = count / channels;
    // The gentlest line that is under the ceiling at every loud frame.
    f32 step = 0.0f;
    for (size_t frame = 0; frame < frames; ++frame) {
      f32 peak = 0.0f;
      for (u32 channel = 0; channel < channels; ++channel) {
        peak = std::max(peak, std::fabs(samples[frame * channels + channel]));
      }
      const f32 scaled = peak * gain;
      if (scaled > kCeiling) {
        step = std::min(step, (kCeiling / scaled - start) / static_cast<f32>(frame + 1));
      }
    }
    for (size_t frame = 0; frame < frames; ++frame) {
      f32 peak = 0.0f;
      for (u32 channel = 0; channel < channels; ++channel) {
        peak = std::max(peak, std::fabs(samples[frame * channels + channel]));
      }
      const f32 scaled = peak * gain;
      f32 reduction = std::max(target, start + step * static_cast<f32>(frame + 1));
      if (scaled > kCeiling) {
        // The line is only as exact as its start, too coarse for a sample far out of range.
        reduction = std::min(reduction, kCeiling / scaled);
      }
      const f32 factor = gain * reduction;
      for (u32 channel = 0; channel < channels; ++channel) {
        samples[frame * channels + channel] *= factor;
      }
    }
  }

  f32 reduction_ = 1.0f;
};

}  // namespace rex::apu
