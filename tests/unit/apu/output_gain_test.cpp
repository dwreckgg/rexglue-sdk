/**
 * @file        tests/unit/apu/output_gain_test.cpp
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

#include <rex/apu/output_gain.h>
#include <rex/types.h>

namespace {

using rex::apu::OutputGain;

constexpr size_t kFrames = 256;
constexpr f32 kCeiling = 0.98f;
// Room for the rounding of one multiplication.
constexpr f32 kRounding = 1e-6f;

/** Interleaved samples, the same value on every channel of a frame. */
struct Signal {
  u32 channels = 2;
  std::vector<f32> samples;

  size_t frames() const { return samples.size() / channels; }
  f32 At(size_t frame, u32 channel = 0) const { return samples[frame * channels + channel]; }
};

template <typename Wave>
Signal Make(u32 channels, size_t chunks, Wave wave) {
  Signal signal{channels, {}};
  for (size_t frame = 0; frame < chunks * kFrames; ++frame) {
    signal.samples.insert(signal.samples.end(), channels, wave(frame));
  }
  return signal;
}

Signal Limit(Signal signal, OutputGain& gain, f32 volume = 1.0f) {
  const size_t chunk = kFrames * signal.channels;
  for (size_t at = 0; at < signal.samples.size(); at += chunk) {
    gain.Process(signal.samples.data() + at, chunk, signal.channels, volume);
  }
  return signal;
}

Signal Limit(Signal signal, f32 volume = 1.0f) {
  OutputGain gain;
  return Limit(std::move(signal), gain, volume);
}

f32 Peak(const Signal& signal) {
  f32 peak = 0.0f;
  for (const f32 sample : signal.samples) {
    peak = std::max(peak, std::fabs(sample));
  }
  return peak;
}

f32 LargestStep(const Signal& signal) {
  f32 largest = 0.0f;
  for (size_t frame = 1; frame < signal.frames(); ++frame) {
    largest = std::max(largest, std::fabs(signal.At(frame) - signal.At(frame - 1)));
  }
  return largest;
}

f32 LargestBorderStep(const Signal& signal) {
  f32 largest = 0.0f;
  for (size_t frame = kFrames; frame < signal.frames(); frame += kFrames) {
    largest = std::max(largest, std::fabs(signal.At(frame) - signal.At(frame - 1)));
  }
  return largest;
}

/** A 100 Hz tone that goes from amplitude 0.6 to 1.5 at `rise`. */
f32 RisingTone(size_t frame, size_t rise) {
  const f32 amplitude = frame < rise ? 0.6f : 1.5f;
  const f64 phase = 2.0 * std::numbers::pi * 100.0 * static_cast<f64>(frame) / 48000.0;
  return amplitude * static_cast<f32>(std::sin(phase));
}

}  // namespace

REX_TEST_CASE("the limiter adds no step at a chunk border to a tone that gets loud",
              "[apu][gain]") {
  // The tone itself moves by at most 1.5 * 2 * pi * 100 / 48000 a frame.
  const f32 own_step = 1.5f * 2.0f * std::numbers::pi_v<f32> * 100.0f / 48000.0f;
  for (const u32 channels : {2u, 6u}) {
    // The amplitude changes where the tone crosses zero, so the input has no step of its own.
    const auto wave = [](size_t frame) { return RisingTone(frame, 21 * 240); };
    const Signal in = Make(channels, 60, wave);
    REQUIRE(LargestStep(in) <= own_step * 1.001f);
    const Signal out = Limit(in);
    CAPTURE(channels, LargestBorderStep(out), LargestStep(out), own_step);
    CHECK(Peak(out) <= kCeiling + kRounding);
    // The gain falls within a chunk, which adds at most its fall per frame to the tone's own step.
    CHECK(LargestBorderStep(out) <= own_step + 0.004f);
    CHECK(LargestStep(out) <= own_step + 0.004f);
  }
}

REX_TEST_CASE("the limiter reaches the ceiling at a loud sample and not before it must",
              "[apu][gain]") {
  constexpr f32 kQuiet = 0.5f;
  constexpr f32 kLoud = 1.4f;
  for (const u32 channels : {2u, 6u}) {
    for (const size_t loud : {size_t{0}, size_t{1}, size_t{2}, size_t{100}, kFrames - 1}) {
      const Signal in =
          Make(channels, 3, [&](size_t frame) { return frame == kFrames + loud ? kLoud : kQuiet; });
      const Signal out = Limit(in);
      CAPTURE(channels, loud);
      CHECK(Peak(out) <= kCeiling + kRounding);
      CHECK(std::fabs(out.At(kFrames + loud) - kCeiling) < 1e-5f);
      // The chunk before is over by the time the loud one arrives.
      CHECK(out.At(kFrames - 1) == kQuiet);
      // The fall is spread over every frame up to the loud one.
      const f32 fall = 1.0f - kCeiling / kLoud;
      const f32 slope = fall / static_cast<f32>(loud + 1);
      f32 before = 1.0f;
      for (size_t frame = 0; frame <= loud; ++frame) {
        const f32 now = out.At(kFrames + frame) / in.At(kFrames + frame);
        CHECK(std::fabs((before - now) - slope) < 1e-5f);
        before = now;
      }
      // Behind it the gain stays down to the end of the chunk.
      if (loud + 1 < kFrames) {
        CHECK(std::fabs(out.At(2 * kFrames - 1) - kQuiet * kCeiling / kLoud) < 1e-5f);
      }
    }
  }
}

REX_TEST_CASE("the limiter keeps every sample of a chunk with two peaks inside the ceiling",
              "[apu][gain]") {
  // The early, lower peak needs a steeper fall than the late, higher one.
  const Signal in = Make(2, 2, [](size_t frame) {
    return frame == kFrames + 3 ? 1.2f : frame == kFrames + 200 ? 1.6f : 0.4f;
  });
  const Signal out = Limit(in);
  CHECK(Peak(out) <= kCeiling + kRounding);
  CHECK(std::fabs(out.At(kFrames + 3) - kCeiling) < 1e-5f);
}

REX_TEST_CASE("the limiter holds the ceiling against samples far out of range", "[apu][gain]") {
  // A line that ends at 1e-7 of the gain is only as exact as the 1 it starts at.
  for (const f32 loud : {30.0f, 1e5f, 1e7f, 3e38f}) {
    for (const size_t at : {size_t{0}, size_t{100}, kFrames - 1}) {
      const Signal in =
          Make(2, 2, [&](size_t frame) { return frame == kFrames + at ? loud : 0.5f; });
      const Signal out = Limit(in);
      CAPTURE(loud, at);
      CHECK(Peak(out) <= kCeiling + kRounding);
    }
  }
}

REX_TEST_CASE("the limiter falls a second time without a step in a second louder chunk",
              "[apu][gain]") {
  for (const u32 channels : {2u, 6u}) {
    const Signal in = Make(channels, 3, [](size_t frame) {
      return frame == kFrames + 200 ? 1.3f : frame == 2 * kFrames + 200 ? 1.9f : 0.5f;
    });
    const Signal out = Limit(in);
    CAPTURE(channels);
    CHECK(Peak(out) <= kCeiling + kRounding);
    CHECK(std::fabs(out.At(kFrames + 200) - kCeiling) < 1e-5f);
    CHECK(std::fabs(out.At(2 * kFrames + 200) - kCeiling) < 1e-5f);
    // One frame of the second fall: (0.754 - 0.516) / 201 on a level of 0.5.
    CHECK(std::fabs(out.At(2 * kFrames) - out.At(2 * kFrames - 1)) < 0.0007f);
  }
}

REX_TEST_CASE("the limiter gives every channel of a frame the same gain", "[apu][gain]") {
  constexpr u32 kChannels = 6;
  Signal in{kChannels, std::vector<f32>(kFrames * kChannels)};
  for (size_t frame = 0; frame < kFrames; ++frame) {
    for (u32 channel = 0; channel < kChannels; ++channel) {
      in.samples[frame * kChannels + channel] = 0.1f * static_cast<f32>(channel + 1);
    }
  }
  in.samples[120 * kChannels + 4] = 1.8f;
  const Signal out = Limit(in);
  CHECK(Peak(out) <= kCeiling + kRounding);
  f32 widest = 0.0f;
  for (size_t frame = 0; frame < kFrames; ++frame) {
    const f32 first = out.At(frame, 0) / in.At(frame, 0);
    for (u32 channel = 1; channel < kChannels; ++channel) {
      widest = std::max(widest, std::fabs(out.At(frame, channel) / in.At(frame, channel) - first));
    }
  }
  CHECK(widest < 1e-5f);
}

REX_TEST_CASE("the limiter leaves sound it does not need to limit bit for bit", "[apu][gain]") {
  for (const f32 volume : {1.0f, 0.37f, 2.5f}) {
    const Signal in =
        Make(2, 8, [&](size_t frame) { return 0.6f * RisingTone(frame, 0) / volume; });
    OutputGain gain;
    const Signal out = Limit(in, gain, volume);
    CAPTURE(volume);
    size_t different = 0;
    for (size_t i = 0; i < in.samples.size(); ++i) {
      different += std::bit_cast<u32>(out.samples[i]) != std::bit_cast<u32>(in.samples[i] * volume);
    }
    CHECK(different == 0);
    CHECK(gain.reduction() == 1.0f);
  }
}

REX_TEST_CASE("the limiter lets go at its old pace after a loud chunk", "[apu][gain]") {
  const Signal in = Make(2, 80, [](size_t frame) { return frame == 10 ? 1.96f : 0.4f; });
  const Signal out = Limit(in);
  // Down to a half in the first chunk, then 0.01 a chunk, ramped across each chunk.
  CHECK(std::fabs(out.At(kFrames - 1) - 0.4f * 0.5f) < 1e-5f);
  CHECK(std::fabs(out.At(2 * kFrames - 1) - 0.4f * 0.51f) < 1e-5f);
  CHECK(std::fabs(out.At(11 * kFrames - 1) - 0.4f * 0.60f) < 1e-5f);
  CHECK(std::fabs(out.At(kFrames + 127) - 0.4f * 0.505f) < 1e-5f);
  CHECK(std::fabs(out.At(50 * kFrames - 1) - 0.4f * 0.99f) < 1e-4f);
  CHECK(out.At(80 * kFrames - 1) == 0.4f);
}

REX_TEST_CASE("the limiter reports a reduced chunk and silences broken samples", "[apu][gain]") {
  OutputGain gain;
  std::vector<f32> chunk(kFrames * 2, 0.5f);
  CHECK_FALSE(gain.Process(chunk.data(), chunk.size(), 2, 1.0f));
  chunk[7] = std::bit_cast<f32>(u32{0x7FC00000});
  chunk[9] = std::bit_cast<f32>(u32{0x7F800000});
  CHECK_FALSE(gain.Process(chunk.data(), chunk.size(), 2, 1.0f));
  CHECK(chunk[7] == 0.0f);
  CHECK(chunk[9] == 0.0f);
  chunk[100] = -3.0f;
  CHECK(gain.Process(chunk.data(), chunk.size(), 2, 1.0f));
  CHECK(std::fabs(chunk[100] + kCeiling) < 1e-5f);
  gain.Reset();
  CHECK(gain.reduction() == 1.0f);
  CHECK_FALSE(gain.Process(chunk.data(), 0, 2, 1.0f));
}
