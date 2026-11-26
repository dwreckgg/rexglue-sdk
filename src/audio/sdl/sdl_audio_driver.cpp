/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <string>

#include <fmt/format.h>
#include <rex/assert.h>
#include <rex/audio/audio_system.h>
#include <rex/audio/conversion.h>
#include <rex/audio/flags.h>
#include <rex/audio/output_gain.h>
#include <rex/audio/output_speed.h>
#include <rex/audio/speaker_mode.h>
#include <rex/audio/sdl/sdl_audio_driver.h>
#include <rex/cvar.h>
#include <rex/dbg.h>
#include <rex/logging.h>
#include <rex/perf/counter.h>
#include <SDL3/SDL.h>

REXCVAR_DEFINE_BOOL(audio_mute, false, "Audio", "Mute audio output");
REXCVAR_DEFINE_STRING(audio_speakers, "auto", "Audio",
                      "Speaker layout: auto (follow the device), stereo, or surround (5.1)")
    .allowed({"auto", "stereo", "surround"});
REXCVAR_DEFINE_INT32(audio_volume, rex::audio::kVolumePercentDefault, "Audio",
                     "Master volume in percent (0-200). Above 100 a limiter keeps loud moments from "
                     "clipping.")
    .range(rex::audio::kVolumePercentMin, rex::audio::kVolumePercentMax);
REXCVAR_DEFINE_BOOL(audio_follow_speed, true, "Audio",
                    "Online: when a match runs below full speed the sound slows with it instead of crackling");

namespace rex::audio {
namespace {
std::atomic<uint32_t> g_output_info{0};  // device_channels | stream_channels << 8

// The output speed follower's counters (AudioSpeedStats, rex_audio_speed_stats): cumulative since start, written by
// the device callback with relaxed atomics; a read may mix two chunks' values (diagnostics only).
struct SpeedCounters {
  std::atomic<uint64_t> pops{0};
  std::atomic<uint64_t> silence{0};
  std::atomic<uint64_t> follow_pops{0};
  std::array<std::atomic<uint64_t>, 65> depth_hist{};
  std::array<std::atomic<uint64_t>, 52> ratio_hist{};
  std::atomic<double> rate_sum{0.0};
  std::atomic<uint64_t> fades_out{0};
  std::atomic<uint64_t> fades_in{0};
  std::atomic<uint32_t> queue_frames{0};
  std::atomic<uint32_t> drivers{0};
};
SpeedCounters g_speed;

// A ratio within 1e-4 of 1 is exactly 1 and counts in bin 51. SDL copies without resampling only at exactly 1:1 with a
// zero resample offset: after the first dip below 1 the offset usually stays fractional, so the stream resamples at 1:1
// for the rest of the stream (inaudible, not bit-exact).
float SnapRatio(float r) {
  return std::fabs(1.0f - r) < 1e-4f ? 1.0f : r;
}

// A ratio_hist bin as the lowest ratio it holds ("0.83"; bin 51 = "1.00").
std::string RatioBinText(uint32_t bin) {
  return bin >= 51 ? std::string("1.00") : fmt::format("{:.2f}", 0.5 + double(bin) / 100.0);
}
}  // namespace
// Netplay diagnostics (rex_audio_out_stats): output chunks the device asked for while no guest frame was
// queued (each became silence), and the queue depth after the last push or pop. Read-only telemetry.
std::atomic<uint64_t> g_out_silence_fills{0};
std::atomic<uint32_t> g_out_queue_depth{0};

void SetOutputInfo(const OutputInfo& info) {
  g_output_info.store(uint32_t(info.device_channels) | (uint32_t(info.stream_channels) << 8),
                      std::memory_order_release);
}

OutputInfo GetOutputInfo() {
  const uint32_t packed = g_output_info.load(std::memory_order_acquire);
  return {uint8_t(packed & 0xFF), uint8_t((packed >> 8) & 0xFF)};
}
}  // namespace rex::audio

namespace rex::audio::sdl {

SDLAudioDriver::SDLAudioDriver(memory::Memory* memory, rex::thread::Semaphore* semaphore,
                               uint32_t queue_frames)
    : AudioDriver(memory),
      semaphore_(semaphore),
      queue_frames_(queue_frames),
      follower_(kSpeedFollowDefaults, queue_frames) {
  g_speed.queue_frames.store(queue_frames, std::memory_order_relaxed);
  g_speed.drivers.fetch_add(1, std::memory_order_relaxed);
}

SDLAudioDriver::~SDLAudioDriver() {
  assert_true(frames_queued_.empty());
  assert_true(frames_unused_.empty());
}

bool SDLAudioDriver::Initialize() {
  // Set audio category for proper OS audio handling
  SDL_SetHint(SDL_HINT_AUDIO_CATEGORY, "playback");

  // Set app name for audio device identification
  SDL_SetAppMetadataProperty(SDL_PROP_APP_METADATA_NAME_STRING, "rexglue");

  if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
    REXAPU_ERROR("SDL_InitSubSystem(SDL_INIT_AUDIO) failed: {}", SDL_GetError());
    return false;
  }
  sdl_initialized_ = true;

  SDL_AudioSpec desired_spec = {};
  SDL_AudioSpec obtained_spec = {};
  desired_spec.freq = frame_frequency_;
  desired_spec.format = SDL_AUDIO_F32LE;
  desired_spec.channels = frame_channels_;
  sdl_device_channels_ = frame_channels_;
  sdl_stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &desired_spec,
                                          SDLCallback, this);
  if (!sdl_stream_) {
    REXAPU_ERROR("SDL_OpenAudioDeviceStream() failed: {}", SDL_GetError());
    return false;
  }

  SDL_AudioDeviceID sdl_device = SDL_GetAudioStreamDevice(sdl_stream_);
  if (!sdl_device) {
    REXAPU_ERROR("SDL_GetAudioStreamDevice() failed: {}", SDL_GetError());
    return false;
  }

  if (!SDL_GetAudioDeviceFormat(sdl_device, &obtained_spec, NULL)) {
    REXAPU_WARN("SDL_GetAudioDeviceFormat() failed: {}", SDL_GetError());
    obtained_spec = desired_spec;
  }

  const SpeakerMode speaker_mode = ParseSpeakerMode(REXCVAR_GET(audio_speakers));
  const uint8_t stream_channels = ChooseStreamChannels(speaker_mode, obtained_spec.channels);
  if (stream_channels == 2) {
    SDL_DestroyAudioStream(sdl_stream_);
    sdl_stream_ = nullptr;
    desired_spec.channels = 2;
    sdl_device_channels_ = 2;
    sdl_stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &desired_spec,
                                            SDLCallback, this);
    if (!sdl_stream_) {
      REXAPU_ERROR("SDL_OpenAudioDeviceStream() stereo fallback failed: {}", SDL_GetError());
      return false;
    }
    sdl_device = SDL_GetAudioStreamDevice(sdl_stream_);
    if (!sdl_device) {
      REXAPU_ERROR("SDL_GetAudioStreamDevice() failed after stereo fallback: {}", SDL_GetError());
      return false;
    }
  }

  SetOutputInfo({uint8_t(obtained_spec.channels), sdl_device_channels_});
  REXAPU_INFO("Audio output: speakers={} device_channels={} stream_channels={}",
              REXCVAR_GET(audio_speakers), int(obtained_spec.channels),
              int(sdl_device_channels_));

  if (!SDL_ResumeAudioDevice(sdl_device)) {
    REXAPU_ERROR("SDL_ResumeAudioDevice() failed: {}", SDL_GetError());
    return false;
  }

  return true;
}

void SDLAudioDriver::SubmitFrame(uint32_t frame_ptr) {
  const auto input_frame = memory_->TranslateVirtual<float*>(frame_ptr);
  float* output_frame;
  {
    std::unique_lock<std::mutex> guard(frames_mutex_);
    if (frames_unused_.empty()) {
      output_frame = new float[frame_samples_];
    } else {
      output_frame = frames_unused_.top();
      frames_unused_.pop();
    }
  }

  std::memcpy(output_frame, input_frame, frame_samples_ * sizeof(float));

  static uint32_t sdl_submit_count = 0;
  if (sdl_submit_count < 10) {
    REXAPU_DEBUG("SDLAudioDriver::SubmitFrame: frame_ptr={:08X} queued_count={}", frame_ptr,
                 frames_queued_.size() + 1);
    sdl_submit_count++;
  }

  {
    std::unique_lock<std::mutex> guard(frames_mutex_);
    frames_queued_.push(output_frame);
    g_out_queue_depth.store(uint32_t(frames_queued_.size()), std::memory_order_relaxed);
    PROFILE_BUFFER_QUEUE_DEPTH(static_cast<int64_t>(frames_queued_.size()));
  }

  // The speed follower's ratio (R-A): the device callback only computes it; it is applied here, after frames_mutex_ is
  // released (SDL_SetAudioStreamFrequencyRatio takes the stream lock, which the device thread holds while it takes
  // frames_mutex_). The callback sizes each request with the ratio read before it runs, so a change set inside the
  // callback would leave that request short. Switch off: the callback stores 1.0, so the stream returns to 1.0 here
  // (a ratio of 1; SDL may still resample at 1:1, see SnapRatio).
  const float want = SnapRatio(desired_ratio_.load(std::memory_order_relaxed));
  if (want != applied_ratio_ && sdl_stream_ && SDL_SetAudioStreamFrequencyRatio(sdl_stream_, want)) {
    applied_ratio_ = want;
  }
}

void SDLAudioDriver::Shutdown() {
  // The output speed follower's totals, BEFORE SDL_DestroyAudioStream: the close path can deadlock there and be killed.
  // The Audio speed line below: only a full Runtime::Shutdown reaches this Shutdown; the game's watchdog close normally
  // ends the process first (0 of 33 window logs have the line), so the game's "aspeed total:" line is the session's
  // record.
  {
    uint64_t below_one = 0;
    int lowest = -1;
    for (uint32_t b = 0; b < 52; ++b) {
      const uint64_t c = g_speed.ratio_hist[b].load(std::memory_order_relaxed);
      if (b < 51) below_one += c;
      if (c && lowest < 0) lowest = int(b);
    }
    REXAPU_INFO(
        "Audio speed: pops {} silence {} follow pops {} ratio below 1 on {} pops, lowest bin {}, fades out {} in {}, "
        "drivers {}",
        g_speed.pops.load(std::memory_order_relaxed), g_speed.silence.load(std::memory_order_relaxed),
        g_speed.follow_pops.load(std::memory_order_relaxed), below_one,
        lowest < 0 ? std::string("none") : RatioBinText(uint32_t(lowest)),
        g_speed.fades_out.load(std::memory_order_relaxed), g_speed.fades_in.load(std::memory_order_relaxed),
        g_speed.drivers.load(std::memory_order_relaxed));
  }
  if (sdl_stream_) {
    SDL_DestroyAudioStream(sdl_stream_);
    sdl_stream_ = nullptr;
  }
  if (sdl_initialized_) {
    SDL_QuitSubSystem(SDL_INIT_AUDIO);
    sdl_initialized_ = false;
  }
  std::unique_lock<std::mutex> guard(frames_mutex_);
  while (!frames_unused_.empty()) {
    delete[] frames_unused_.top();
    frames_unused_.pop();
  }
  while (!frames_queued_.empty()) {
    delete[] frames_queued_.front();
    frames_queued_.pop();
  }
}

void SDLAudioDriver::SDLCallback(void* userdata, SDL_AudioStream* stream, int additional_amount,
                                 [[maybe_unused]] int total_amount) {
  SCOPE_profile_cpu_f("apu");
  if (!userdata || !stream) {
    REXAPU_ERROR("SDLAudioDriver::SDLCallback called with nullptr.");
    return;
  }
  const auto driver = static_cast<SDLAudioDriver*>(userdata);
  const int sample_count =
      static_cast<int>(channel_samples_ * std::max<uint8_t>(driver->sdl_device_channels_, 1));
  const int len = static_cast<int>(sizeof(float) * sample_count);
  float* data = SDL_stack_alloc(float, sample_count);
  if (!data) {
    REXAPU_ERROR("SDLAudioDriver::SDLCallback failed to allocate {} samples", sample_count);
    return;
  }
  const uint32_t fade_channels = std::max<uint32_t>(driver->sdl_device_channels_, 1);
  // One chunk's output speed counters (one pop, silence included): depth after the pop, the ratio stored, the fades.
  const auto count_chunk = [driver](bool silence, uint32_t depth, uint64_t fades_out0, uint64_t fades_in0) {
    g_speed.pops.fetch_add(1, std::memory_order_relaxed);
    if (silence) g_speed.silence.fetch_add(1, std::memory_order_relaxed);
    g_speed.depth_hist[DepthHistBin(depth)].fetch_add(1, std::memory_order_relaxed);
    g_speed.ratio_hist[RatioHistBin(driver->desired_ratio_.load(std::memory_order_relaxed))].fetch_add(
        1, std::memory_order_relaxed);
    if (const uint64_t d = driver->fade_.fades_out() - fades_out0) {
      g_speed.fades_out.fetch_add(d, std::memory_order_relaxed);
    }
    if (const uint64_t d = driver->fade_.fades_in() - fades_in0) {
      g_speed.fades_in.fetch_add(d, std::memory_order_relaxed);
    }
  };
  while (additional_amount > 0) {
    static uint32_t sdl_callback_count = 0;
    // The output speed follower (audio_follow_speed), read per chunk (no restart). Off: no ratio change, no fades;
    // that is today's output exactly only while the ratio has never moved in this process (after a dip below 1 the
    // stream keeps resampling at 1:1, see SnapRatio). The ratio follows only in the audio lockstep (online, records,
    // replays; R-B); the fades work offline too.
    const bool on = REXCVAR_GET(audio_follow_speed);
    const bool follow = on && AudioLockstepOn();
    if (!on) {
      driver->fade_.Reset();
      driver->follower_.Reset();
      driver->desired_ratio_.store(1.0f, std::memory_order_relaxed);
    }
    const uint64_t fades_out0 = driver->fade_.fades_out();
    const uint64_t fades_in0 = driver->fade_.fades_in();
    std::unique_lock<std::mutex> guard(driver->frames_mutex_);
    if (driver->frames_queued_.empty()) {
      if (sdl_callback_count < 10) {
        REXAPU_DEBUG("SDLCallback: no frames queued (silence)");
        sdl_callback_count++;
      }
      g_out_silence_fills.fetch_add(1, std::memory_order_relaxed);
      if (on) {
        // A 2 ms ramp down from the last played frame at the start of a silence run (R-D). Silence never feeds the
        // follower: the ratio holds through a gap (R-C).
        driver->fade_.OnSilence(data, channel_samples_, fade_channels);
      } else {
        std::memset(data, 0, len);
      }
      count_chunk(true, 0, fades_out0, fades_in0);
      if (!SDL_PutAudioStreamData(stream, data, len)) {
        REXAPU_ERROR("SDL_PutAudioStreamData() failed while filling silence: {}", SDL_GetError());
        break;
      }
      additional_amount -= len;
    } else {
      auto buffer = driver->frames_queued_.front();
      driver->frames_queued_.pop();
      const uint32_t depth = uint32_t(driver->frames_queued_.size());
      g_out_queue_depth.store(depth, std::memory_order_relaxed);
      if (REXCVAR_GET(audio_mute)) {
        std::memset(data, 0, len);
      } else {
        switch (driver->sdl_device_channels_) {
          case 2:
            conversion::sequential_6_BE_to_interleaved_2_LE(data, buffer, channel_samples_);
            break;
          case 6:
            conversion::sequential_6_BE_to_interleaved_6_LE(data, buffer, channel_samples_);
            break;
          default:
            assert_unhandled_case(driver->sdl_device_channels_);
            break;
        }
        // Master volume, the stereo downmix's make-up gain and the limiter (output_gain.h). The cvar is
        // read per chunk, so a change is heard at once.
        const float gain =
            OutputGainFor(REXCVAR_GET(audio_volume), driver->sdl_device_channels_);
        if (driver->output_gain_.Process(data, size_t(sample_count), gain) &&
            driver->limited_chunks_++ == 0) {
          REXAPU_INFO("Audio output: the limiter engaged for the first time (audio_volume={})",
                      REXCVAR_GET(audio_volume));
        }
      }
      if (on) {
        // A 2 ms ramp up after a silence run (R-D); muted chunks go through the same calls.
        driver->fade_.OnSound(data, channel_samples_, fade_channels);
        if (follow) {
          // AudioProductionRate takes the production-rate mutex, a leaf (lock order R-A: stream lock, frames_mutex_,
          // production-rate mutex). The ratio is applied by SubmitFrame, never here.
          const float rate = AudioProductionRate();
          driver->desired_ratio_.store(SnapRatio(driver->follower_.OnPop(depth, rate)), std::memory_order_relaxed);
          g_speed.follow_pops.fetch_add(1, std::memory_order_relaxed);
          g_speed.rate_sum.fetch_add(double(rate), std::memory_order_relaxed);
        } else {
          driver->follower_.Reset();
          driver->desired_ratio_.store(1.0f, std::memory_order_relaxed);
        }
      }
      count_chunk(false, depth, fades_out0, fades_in0);
      if (!SDL_PutAudioStreamData(stream, data, len)) {
        REXAPU_ERROR("SDL_PutAudioStreamData() failed: {}", SDL_GetError());
        driver->frames_unused_.push(buffer);
        break;
      }
      driver->frames_unused_.push(buffer);

      auto ret = driver->semaphore_->Release(1, nullptr);
      assert_true(ret);
      additional_amount -= len;
    }
  }
  SDL_stack_free(data);
}

}  // namespace rex::audio::sdl

// Netplay diagnostics: silence chunks filled because no guest frame was queued (a dropout), and the current
// output queue depth in guest frames of 256 samples.
extern "C" REX_DLL_EXPORT void rex_audio_out_stats(uint64_t* silence_fills, uint32_t* queue_depth) {
  *silence_fills = rex::audio::g_out_silence_fills.load(std::memory_order_relaxed);
  *queue_depth = rex::audio::g_out_queue_depth.load(std::memory_order_relaxed);
}

// Netplay diagnostics: the output speed follower's cumulative counters (AudioSpeedStats, output_speed.h). Relaxed
// atomics written by the device thread: a read may mix two chunks' values (diagnostics only).
extern "C" REX_DLL_EXPORT void rex_audio_speed_stats(rex::audio::AudioSpeedStats* out) {
  if (!out) return;
  const auto& g = rex::audio::g_speed;
  constexpr auto r = std::memory_order_relaxed;
  out->pops = g.pops.load(r);
  out->silence = g.silence.load(r);
  out->follow_pops = g.follow_pops.load(r);
  for (size_t i = 0; i < g.depth_hist.size(); ++i) out->depth_hist[i] = g.depth_hist[i].load(r);
  for (size_t i = 0; i < g.ratio_hist.size(); ++i) out->ratio_hist[i] = g.ratio_hist[i].load(r);
  out->rate_sum = g.rate_sum.load(r);
  out->fades_out = g.fades_out.load(r);
  out->fades_in = g.fades_in.load(r);
  out->queue_frames = g.queue_frames.load(r);
  out->drivers = g.drivers.load(r);
}
