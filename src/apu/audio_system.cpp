#include "apu/audio_system.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <format>
#include <mutex>
#include <string>
#include <thread>

#include <rex/apu/audio_driver.h>
#include <rex/apu/output_gain.h>
#include <rex/apu/output_speed.h>
#include <rex/apu/speaker_mode.h>
#include <rex/logging/log_category.h>
#include <rex/utility.h>

#include "apu/mix.h"

namespace rex::apu {

namespace {

using Clock = std::chrono::steady_clock;

constexpr auto kPeriod = std::chrono::nanoseconds(1'000'000'000LL * rex::apu::kAudioChannelSamples /
                                                  rex::apu::kAudioSampleRate);
constexpr u32 kReopenPeriods = 188;
constexpr auto kDeviceWatch = std::chrono::milliseconds(20);

struct QueuedFrame {
  std::array<f32, rex::apu::kAudioFrameSamples> samples;
  Clock::time_point submitted;
};

struct Slot {
  bool open = false;
  u32 generation = 0;
  std::deque<QueuedFrame> queue;
  MoveOnlyFunction<void()> on_frame_played;
};

struct MixSlot {
  u32 generation = 0;
  StreamGuard guard;
};

struct SpeedCounters {
  std::atomic<u64> pops{0};
  std::atomic<u64> silence{0};
  std::atomic<u64> follow_pops{0};
  std::array<std::atomic<u64>, 65> depth_hist{};
  std::array<std::atomic<u64>, 52> ratio_hist{};
  std::atomic<f64> rate_sum{0.0};
  std::atomic<u64> fades_out{0};
  std::atomic<u64> fades_in{0};
  std::atomic<u32> queue_frames{0};
  std::atomic<u32> drivers{0};
};

void AtomicAddF64(std::atomic<f64>& target, f64 delta) {
  f64 expected = target.load(std::memory_order_relaxed);
  while (!target.compare_exchange_weak(expected, expected + delta, std::memory_order_relaxed)) {}
}

f64 SteadySeconds() {
  return std::chrono::duration<f64>(Clock::now().time_since_epoch()).count();
}

std::string RatioBinText(u32 bin) {
  return bin >= 51 ? std::string("1.00")
                   : std::format("{:.2f}", 0.5 + static_cast<f64>(bin) / 100.0);
}

}  // namespace

struct AudioSystem::State {
  rex::apu::IAudioDriver* driver = nullptr;
  std::atomic<bool> focused{true};

  mutable std::mutex mutex;
  std::array<Slot, kMaxStreams> slots;
  u32 next_generation = 1;

  std::thread thread;
  std::mutex wake_mutex;
  std::condition_variable wake;
  bool stop = false;

  std::atomic<u32> channels{2};
  std::atomic<u32> device_channels{0};
  std::atomic<bool> device_open_atomic{false};
  std::atomic<i32> speaker_mode_override{-1};
  std::atomic<u64> underruns{0};
  std::atomic<u32> latency_us{0};

  // Netplay output telemetry & speed follower state.
  std::atomic<u64> out_silence_fills{0};
  std::atomic<u32> out_queue_depth{0};
  std::atomic<bool> lockstep_active{false};
  mutable std::mutex rate_mutex;  // leaf lock: never take another mutex while held
  ProductionRate production_rate{kSpeedFollowDefaults.rate_window};
  SpeedCounters speed;
  std::atomic<f32> desired_ratio{1.0f};
  std::atomic<f32> applied_ratio_hint{1.0f};
  std::mutex ratio_mutex;  // never taken inside AudioFill / mix_period
  rex::apu::IAudioDriver* ratio_driver = nullptr;
  f32 applied_ratio = 1.0f;

  std::mutex mix_mutex;
  std::mutex host_mix_mutex;  // leaf lock under mix_mutex; callback must not re-enter
  HostMixCallback host_mix_cb;
  std::array<f32, rex::apu::kAudioFrameSamples> planar{};
  std::array<f32, rex::apu::kAudioFrameSamples> out{};
  u32 out_samples = 0;
  u32 out_pos = 0;
  u32 out_channels = 0;
  bool pad = false;
  MoveOnlyFunction<void(u32)> mix_period;

  std::array<MixSlot, kMaxStreams> mix_slots;
  f32 master_applied = 1.0f;
  OutputGain output_gain;
  u64 limited_chunks = 0;
  SpeedFollower speed_follower{kSpeedFollowDefaults, 8};
  GapFade gap_fade;
  u32 last_fade_channels = 0;

  bool device_open = false;
  bool reopen_failed = false;
  u32 reopen_wait = 0;
  SpeakerWatch speaker_watch;
  u64 latency_sum_us = 0;
  u64 latency_count = 0;
  Clock::time_point latency_window = Clock::now();
};

rex::apu::AudioSettings::AudioSettings() : SettingOwner("apu") {}

AudioSystem::AudioSystem() : state_(std::make_unique<State>()) {}

AudioSystem::~AudioSystem() {
  Stop();
}

void AudioSystem::SetFocused(bool focused) {
  state_->focused = focused;
}

void AudioSystem::SetHostMixCallback(rex::apu::IAudioSystem::HostMixCallback cb) {
  rex::apu::IAudioSystem::HostMixCallback old_cb;
  {
    std::lock_guard lock(state_->host_mix_mutex);
    old_cb = std::move(state_->host_mix_cb);
    state_->host_mix_cb = std::move(cb);
  }
}

SpeakerMode AudioSystem::ResolveSpeakerMode() const {
  const i32 override_mode = state_->speaker_mode_override.load(std::memory_order_relaxed);
  if (override_mode >= 0) {
    return static_cast<SpeakerMode>(std::clamp(override_mode, 0, 2));
  }
  if (settings_.force_stereo.Get()) {
    return SpeakerMode::kStereo;
  }
  return ParseSpeakerMode(settings_.speakers.Get());
}

void AudioSystem::ApplyFrequencyRatio(f32 ratio) {
  const f32 want = SnapRatio(ratio);
  std::lock_guard lock(state_->ratio_mutex);
  if (want == state_->applied_ratio || !state_->ratio_driver) {
    return;
  }
  if (state_->ratio_driver->SetFrequencyRatio(want)) {
    state_->applied_ratio = want;
    state_->applied_ratio_hint.store(want, std::memory_order_relaxed);
  }
}

Result<rex::apu::AudioStreamID> AudioSystem::OpenStream(MoveOnlyFunction<void()> on_frame_played) {
  std::lock_guard lock(state_->mutex);
  for (u32 i = 0; i < kMaxStreams; ++i) {
    Slot& slot = state_->slots[i];
    if (slot.open) {
      continue;
    }
    slot.open = true;
    slot.generation = state_->next_generation++;
    slot.queue.clear();
    slot.on_frame_played = std::move(on_frame_played);
    state_->speed.queue_frames.store(settings_.max_queued_frames.Get(), std::memory_order_relaxed);
    state_->speed.drivers.fetch_add(1, std::memory_order_relaxed);
    return rex::apu::AudioStreamID(i + 1);
  }
  return Err<rex::apu::AudioStreamID>(ErrorCategory::kRuntime, "all audio streams are open");
}

void AudioSystem::CloseStream(rex::apu::AudioStreamID stream) {
  const u32 index = static_cast<u32>(stream);
  if (index == 0 || index > kMaxStreams) {
    return;
  }
  std::lock_guard lock(state_->mutex);
  Slot& slot = state_->slots[index - 1];
  slot.open = false;
  slot.queue.clear();
  slot.on_frame_played = nullptr;
  u32 total_depth = 0;
  for (const Slot& st : state_->slots) {
    if (st.open) {
      total_depth += static_cast<u32>(st.queue.size());
    }
  }
  state_->out_queue_depth.store(total_depth, std::memory_order_relaxed);
}

Result<void> AudioSystem::Submit(rex::apu::AudioStreamID stream, rex::apu::AudioFrame frame) {
  const u32 index = static_cast<u32>(stream);
  if (index == 0 || index > kMaxStreams) {
    return Err(ErrorCategory::kNotFound, "unknown audio stream");
  }
  {
    std::lock_guard lock(state_->mutex);
    Slot& slot = state_->slots[index - 1];
    if (!slot.open) {
      return Err(ErrorCategory::kNotFound, "unknown audio stream");
    }
    if (slot.queue.size() >= settings_.max_queued_frames.Get()) {
      return Err(ErrorCategory::kRuntime, "audio stream queue is full");
    }
    QueuedFrame queued;
    std::ranges::copy(frame, queued.samples.begin());
    queued.submitted = Clock::now();
    slot.queue.push_back(queued);
    u32 total_depth = 0;
    for (const Slot& st : state_->slots) {
      if (st.open) {
        total_depth += static_cast<u32>(st.queue.size());
      }
    }
    state_->out_queue_depth.store(total_depth, std::memory_order_relaxed);
  }

  // Apply the speed follower's desired ratio outside state_->mutex and never from AudioFill.
  const f32 want = SnapRatio(state_->desired_ratio.load(std::memory_order_relaxed));
  if (want != state_->applied_ratio_hint.load(std::memory_order_relaxed)) {
    ApplyFrequencyRatio(want);
  }
  return Ok();
}

u32 AudioSystem::GetOutputChannels() const {
  return state_->channels.load(std::memory_order_acquire);
}

rex::apu::AudioStats AudioSystem::GetStats() const {
  rex::apu::AudioStats stats;
  {
    std::lock_guard lock(state_->mutex);
    for (const Slot& slot : state_->slots) {
      if (!slot.open) {
        continue;
      }
      ++stats.open_streams;
      stats.queued_frames += static_cast<u32>(slot.queue.size());
    }
  }
  stats.underruns = state_->underruns.load();
  stats.latency_us = state_->latency_us.load();
  return stats;
}

void AudioSystem::GetOutputStats(u64* silence_fills, u32* queue_depth) const {
  if (silence_fills) {
    *silence_fills = state_->out_silence_fills.load(std::memory_order_relaxed);
  }
  if (queue_depth) {
    *queue_depth = state_->out_queue_depth.load(std::memory_order_relaxed);
  }
}

void AudioSystem::GetSpeedStats(rex::netplay::AudioSpeedStats* out) const {
  if (!out) {
    return;
  }
  const SpeedCounters& g = state_->speed;
  constexpr auto r = std::memory_order_relaxed;
  out->pops = g.pops.load(r);
  out->silence = g.silence.load(r);
  out->follow_pops = g.follow_pops.load(r);
  for (size_t i = 0; i < g.depth_hist.size(); ++i) {
    out->depth_hist[i] = g.depth_hist[i].load(r);
  }
  for (size_t i = 0; i < g.ratio_hist.size(); ++i) {
    out->ratio_hist[i] = g.ratio_hist[i].load(r);
  }
  out->rate_sum = g.rate_sum.load(r);
  out->fades_out = g.fades_out.load(r);
  out->fades_in = g.fades_in.load(r);
  out->queue_frames = g.queue_frames.load(r);
  out->drivers = g.drivers.load(r);
}

f32 AudioSystem::GetProductionRate() const {
  std::unique_lock lock(state_->rate_mutex, std::try_to_lock);
  return lock.owns_lock() ? state_->production_rate.Rate() : 1.0f;
}

void AudioSystem::SetSpeedFollowEnabled(bool enabled) {
  (void)settings_.follow_speed.SetText(SettingLayer::kRuntime, enabled ? "true" : "false");
  if (!enabled) {
    state_->desired_ratio.store(1.0f, std::memory_order_relaxed);
    ApplyFrequencyRatio(1.0f);
  }
}

bool AudioSystem::IsSpeedFollowEnabled() const {
  return settings_.follow_speed.Get();
}

void AudioSystem::SetLockstepActive(bool active) {
  state_->lockstep_active.store(active, std::memory_order_release);
  {
    std::unique_lock lock(state_->rate_mutex, std::try_to_lock);
    if (lock.owns_lock()) {
      state_->production_rate.Reset();
    }
  }
  if (!active) {
    state_->desired_ratio.store(1.0f, std::memory_order_relaxed);
    ApplyFrequencyRatio(1.0f);
  }
}

bool AudioSystem::IsLockstepActive() const {
  return state_->lockstep_active.load(std::memory_order_acquire);
}

void AudioSystem::NotifyAdvanceGrant(u32 chunks) {
  if (chunks == 0) {
    return;
  }
  const f64 now = SteadySeconds();
  std::lock_guard lock(state_->rate_mutex);
  state_->production_rate.OnGrant(chunks, now);
}

void AudioSystem::SetMasterGain(f32 gain) {
  if (!std::isfinite(gain)) {
    return;
  }
  const f64 clamped = std::clamp(static_cast<f64>(gain), 0.0, 4.0);
  (void)settings_.gain.SetText(SettingLayer::kRuntime, std::format("{}", clamped));
}

f32 AudioSystem::GetMasterGain() const {
  return static_cast<f32>(settings_.gain.Get());
}

void AudioSystem::SetLimiterEnabled(bool enabled) {
  (void)settings_.limiter.SetText(SettingLayer::kRuntime, enabled ? "true" : "false");
}

bool AudioSystem::IsLimiterEnabled() const {
  return settings_.limiter.Get();
}

rex::netplay::AudioOutputInfo AudioSystem::GetOutputInfo() const {
  if (!state_->device_open_atomic.load(std::memory_order_acquire)) {
    return {0, 0};
  }
  return {
      static_cast<u8>(state_->device_channels.load(std::memory_order_acquire)),
      static_cast<u8>(state_->channels.load(std::memory_order_acquire)),
  };
}

void AudioSystem::SetSpeakerMode(i32 mode) {
  const i32 clamped = std::clamp(mode, 0, 2);
  state_->speaker_mode_override.store(clamped, std::memory_order_relaxed);
  if (!settings_.speakers.IsFrozen()) {
    (void)settings_.speakers.SetText(SettingLayer::kRuntime,
                                     SpeakerModeName(static_cast<SpeakerMode>(clamped)));
  }
}

i32 AudioSystem::GetSpeakerMode() const {
  return static_cast<i32>(ResolveSpeakerMode());
}

Result<void> AudioSystem::Start(rex::apu::IAudioDriver* device) {
  State& s = *state_;
  if (s.thread.joinable()) {
    return Err(ErrorCategory::kRuntime, "audio system already started");
  }
  s.driver = device;
  s.stop = false;
  s.device_open = false;
  s.device_open_atomic.store(false, std::memory_order_release);
  s.reopen_wait = 0;
  s.reopen_failed = false;
  s.channels.store(2, std::memory_order_release);
  s.device_channels.store(0, std::memory_order_release);
  s.out_samples = 0;
  s.out_pos = 0;
  s.out_channels = 0;
  s.output_gain.Reset();
  s.limited_chunks = 0;
  s.gap_fade.Reset();
  s.last_fade_channels = 0;
  const u32 queue_frames = settings_.max_queued_frames.Get();
  s.speed_follower.Reconfigure(queue_frames);
  s.speed.queue_frames.store(queue_frames, std::memory_order_relaxed);
  s.desired_ratio.store(1.0f, std::memory_order_relaxed);
  {
    std::lock_guard rlock(s.ratio_mutex);
    s.ratio_driver = device;
    s.applied_ratio = 1.0f;
    s.applied_ratio_hint.store(1.0f, std::memory_order_relaxed);
  }

  s.mix_period = [this](u32 out_channels) {
    State& s = *state_;
    std::array<bool, kMaxStreams> have{};
    std::array<QueuedFrame, kMaxStreams> taken;
    std::array<u32, kMaxStreams> generations{};
    bool any_open = false;
    bool any_taken = false;
    u32 queue_depth = 0;
    {
      std::lock_guard lock(s.mutex);
      const auto now = Clock::now();
      for (u32 i = 0; i < kMaxStreams; ++i) {
        Slot& slot = s.slots[i];
        if (!slot.open) {
          continue;
        }
        any_open = true;
        generations[i] = slot.generation;
        if (slot.queue.empty()) {
          s.underruns.fetch_add(1);
          s.pad = true;
          continue;
        }
        taken[i] = slot.queue.front();
        slot.queue.pop_front();
        have[i] = true;
        any_taken = true;
        queue_depth += static_cast<u32>(slot.queue.size());
        s.latency_sum_us += static_cast<u64>(
            std::chrono::duration_cast<std::chrono::microseconds>(now - taken[i].submitted)
                .count());
        ++s.latency_count;
        if (slot.on_frame_played) {
          slot.on_frame_played();
        }
      }
      if (now - s.latency_window >= std::chrono::seconds(1)) {
        s.latency_us = s.latency_count ? static_cast<u32>(s.latency_sum_us / s.latency_count) : 0;
        s.latency_sum_us = 0;
        s.latency_count = 0;
        s.latency_window = now;
      }
    }

    const f64 limit = settings_.peak_limit.Get();
    s.planar.fill(0.0f);
    for (u32 i = 0; i < kMaxStreams; ++i) {
      MixSlot& slot = s.mix_slots[i];
      if (generations[i] == 0) {
        slot = MixSlot{};
        continue;
      }
      if (slot.generation != generations[i]) {
        slot = MixSlot{};
        slot.generation = generations[i];
      }
      if (!have[i]) {
        continue;
      }
      const u64 prev_non_finite = slot.guard.non_finite_frames();
      slot.guard.Apply(taken[i].samples, limit);
      const u64 now_non_finite = slot.guard.non_finite_frames();
      if (now_non_finite != prev_non_finite && (now_non_finite == 1 || now_non_finite % 1875 == 0)) {
        REXAPU_WARN("audio client {} emitted non-finite samples; silenced {} frame(s)", i,
                    now_non_finite);
      }
      for (u32 k = 0; k < rex::apu::kAudioFrameSamples; ++k) {
        s.planar[k] += taken[i].samples[k];
      }
    }

    bool host_mix_active = false;
    {
      std::lock_guard host_lock(s.host_mix_mutex);
      if (s.host_mix_cb) {
        host_mix_active = s.host_mix_cb(std::span<f32, rex::apu::kAudioFrameSamples>(s.planar));
      }
    }

    const bool muted =
        settings_.mute.Get() || (settings_.mute_unfocused.Get() && !s.focused.load());
    const f32 master_target = muted ? 0.0f : static_cast<f32>(settings_.gain.Get());
    f32 constant_gain = master_target;
    if (s.master_applied != master_target) {
      RampGain(s.planar.data(), rex::apu::kAudioChannelSamples, s.master_applied, master_target);
      constant_gain = 1.0f;
    }
    s.master_applied = master_target;

    const u32 out_samples = out_channels * rex::apu::kAudioChannelSamples;
    if (settings_.limiter.Get()) {
      if (out_channels == rex::apu::kAudioFrameChannels) {
        const SurroundWeights weights{static_cast<f32>(settings_.center.Get()),
                                      static_cast<f32>(settings_.surround.Get()),
                                      static_cast<f32>(settings_.lfe.Get())};
        MixSurroundUnclamped(s.out.data(), s.planar.data(), rex::apu::kAudioChannelSamples, weights,
                             1.0f);
      } else {
        MixStereoUnclamped(s.out.data(), s.planar.data(), rex::apu::kAudioChannelSamples,
                           kLegacyStereoWeights, 1.0f);
      }
      const f32 stage_gain =
          out_channels == 2 ? constant_gain * kStereoDownmixMakeup : constant_gain;
      if (s.output_gain.Process(s.out.data(), out_samples, out_channels, stage_gain) &&
          s.limited_chunks++ == 0) {
        REXAPU_INFO("Audio output: the limiter engaged for the first time (gain={:.2f})",
                    settings_.gain.Get());
      }
    } else {
      if (out_channels == rex::apu::kAudioFrameChannels) {
        const SurroundWeights weights{static_cast<f32>(settings_.center.Get()),
                                      static_cast<f32>(settings_.surround.Get()),
                                      static_cast<f32>(settings_.lfe.Get())};
        MixSurround(s.out.data(), s.planar.data(), rex::apu::kAudioChannelSamples, weights,
                    constant_gain);
      } else {
        MixStereo(s.out.data(), s.planar.data(), rex::apu::kAudioChannelSamples, StereoWeights{},
                  constant_gain);
      }
    }

    if (any_open) {
      if (out_channels != s.last_fade_channels) {
        s.gap_fade.Reset();
        s.last_fade_channels = out_channels;
      }
      const bool on = settings_.follow_speed.Get();
      const bool follow = on && s.lockstep_active.load(std::memory_order_relaxed);
      if (!on) {
        s.gap_fade.Reset();
        s.speed_follower.Reset();
        s.desired_ratio.store(1.0f, std::memory_order_relaxed);
      }
      const u64 fades_out0 = s.gap_fade.fades_out();
      const u64 fades_in0 = s.gap_fade.fades_in();
      const auto record_chunk = [&s](bool silence, u32 depth, u64 out0, u64 in0) {
        s.speed.pops.fetch_add(1, std::memory_order_relaxed);
        if (silence) {
          s.speed.silence.fetch_add(1, std::memory_order_relaxed);
        }
        s.speed.depth_hist[DepthHistBin(depth)].fetch_add(1, std::memory_order_relaxed);
        s.speed.ratio_hist[RatioHistBin(s.desired_ratio.load(std::memory_order_relaxed))]
            .fetch_add(1, std::memory_order_relaxed);
        if (const u64 d = s.gap_fade.fades_out() - out0) {
          s.speed.fades_out.fetch_add(d, std::memory_order_relaxed);
        }
        if (const u64 d = s.gap_fade.fades_in() - in0) {
          s.speed.fades_in.fetch_add(d, std::memory_order_relaxed);
        }
      };

      if (!any_taken) {
        s.out_silence_fills.fetch_add(1, std::memory_order_relaxed);
        s.out_queue_depth.store(0, std::memory_order_relaxed);
        if (on) {
          if (host_mix_active) {
            // Host audio is covering guest silence; clear stale guest edge samples.
            s.gap_fade.Reset();
          } else {
            // 2 ms ramp down from the last played frame; silence holds the follower's ratio.
            s.gap_fade.OnSilence(s.out.data(), rex::apu::kAudioChannelSamples, out_channels);
          }
        }
        record_chunk(true, 0, fades_out0, fades_in0);
      } else {
        s.out_queue_depth.store(queue_depth, std::memory_order_relaxed);
        if (on) {
          s.gap_fade.OnSound(s.out.data(), rex::apu::kAudioChannelSamples, out_channels);
          if (follow) {
            f32 rate = 1.0f;
            {
              std::lock_guard rate_lock(s.rate_mutex);
              rate = s.production_rate.Rate();
            }
            s.desired_ratio.store(SnapRatio(s.speed_follower.OnPop(queue_depth, rate)),
                                  std::memory_order_relaxed);
            s.speed.follow_pops.fetch_add(1, std::memory_order_relaxed);
            AtomicAddF64(s.speed.rate_sum, static_cast<f64>(rate));
          } else {
            s.speed_follower.Reset();
            s.desired_ratio.store(1.0f, std::memory_order_relaxed);
          }
        }
        record_chunk(false, queue_depth, fades_out0, fades_in0);
      }
    } else {
      s.gap_fade.Reset();
      s.speed_follower.Reset();
      s.desired_ratio.store(1.0f, std::memory_order_relaxed);
    }

    s.out_channels = out_channels;
    s.out_samples = out_samples;
    s.out_pos = 0;
  };

  auto make_fill = [this] {
    return rex::apu::AudioFill([this](std::span<f32> samples, u32 channels) {
      State& s = *state_;
      std::lock_guard lock(s.mix_mutex);
      s.pad = false;
      size_t done = 0;
      while (done < samples.size()) {
        if (s.out_pos >= s.out_samples || s.out_channels != channels) {
          s.mix_period(channels);
        }
        const size_t count = std::min<size_t>(samples.size() - done, s.out_samples - s.out_pos);
        std::copy_n(s.out.data() + s.out_pos, count, samples.data() + done);
        done += count;
        s.out_pos += static_cast<u32>(count);
      }
    });
  };

  auto open_driver = [this, &make_fill]() -> Result<u32> {
    const SpeakerMode mode = ResolveSpeakerMode();
    const u32 wanted_channels = mode == SpeakerMode::kStereo ? 2u : rex::apu::kAudioFrameChannels;
    const bool allow_stereo_fallback = mode != SpeakerMode::kSurround;
    return state_->driver->OpenDeviceWithMode(wanted_channels, allow_stereo_fallback, make_fill());
  };

  if (s.driver) {
    if (auto opened = open_driver()) {
      s.channels.store(*opened, std::memory_order_release);
      const u32 dev_ch = s.driver->GetDeviceChannels();
      s.device_channels.store(dev_ch ? dev_ch : *opened, std::memory_order_release);
      s.speaker_watch.Opened(ResolveSpeakerMode(), dev_ch ? dev_ch : *opened, *opened);
      s.device_open = true;
      s.device_open_atomic.store(true, std::memory_order_release);
    } else {
      REXAPU_WARN("the audio device did not open, {}", opened.error().message);
      s.reopen_failed = true;
    }
  }
  s.thread = std::thread([this, make_fill] {
    State& s = *state_;
    auto next = Clock::now() + kPeriod;
    // From here the loop itself runs the streams' callbacks until the device opens again.
    const auto close_device = [&](u32 reopen_wait) {
      s.driver->CloseDevice();
      s.device_open = false;
      s.device_open_atomic.store(false, std::memory_order_release);
      s.channels.store(2, std::memory_order_release);
      s.device_channels.store(0, std::memory_order_release);
      {
        std::lock_guard rlock(s.ratio_mutex);
        s.applied_ratio = 1.0f;
        s.applied_ratio_hint.store(1.0f, std::memory_order_relaxed);
      }
      s.reopen_wait = reopen_wait;
      next = Clock::now() + kPeriod;
    };
    for (;;) {
      const bool pulled = s.driver && s.device_open;
      {
        std::unique_lock lock(s.wake_mutex);
        if (s.wake.wait_until(lock, pulled ? Clock::now() + kDeviceWatch : next,
                              [&] { return s.stop; })) {
          break;
        }
      }
      if (pulled) {
        if (s.driver->IsDeviceLost()) {
          REXAPU_WARN("the audio device was lost");
          close_device(kReopenPeriods);
        } else if (const u32 dev_ch = s.driver->GetDeviceChannels();
                   s.speaker_watch.NeedsReopen(ResolveSpeakerMode(), dev_ch)) {
          REXAPU_INFO("Audio output: the device now has {} channels, opening it again", dev_ch);
          close_device(0);
        }
      } else {
        next += kPeriod;
        if (next < Clock::now()) {
          next = Clock::now() + kPeriod;
        }
        {
          std::lock_guard lock(s.mix_mutex);
          s.mix_period(s.channels.load(std::memory_order_acquire));
        }
        if (s.driver) {
          if (s.reopen_wait > 0) {
            --s.reopen_wait;
          } else {
            const SpeakerMode mode = ResolveSpeakerMode();
            const u32 wanted_channels =
                mode == SpeakerMode::kStereo ? 2u : rex::apu::kAudioFrameChannels;
            const bool allow_stereo_fallback = mode != SpeakerMode::kSurround;
            if (auto opened = s.driver->OpenDeviceWithMode(wanted_channels, allow_stereo_fallback,
                                                           make_fill())) {
              s.channels.store(*opened, std::memory_order_release);
              const u32 dev_ch = s.driver->GetDeviceChannels();
              s.device_channels.store(dev_ch ? dev_ch : *opened, std::memory_order_release);
              s.speaker_watch.Opened(ResolveSpeakerMode(), dev_ch ? dev_ch : *opened, *opened);
              s.device_open = true;
              s.device_open_atomic.store(true, std::memory_order_release);
              {
                std::lock_guard rlock(s.ratio_mutex);
                s.applied_ratio = 1.0f;
                s.applied_ratio_hint.store(1.0f, std::memory_order_relaxed);
              }
              if (s.reopen_failed) {
                REXAPU_INFO("the audio device opened");
              }
              s.reopen_failed = false;
            } else {
              if (!s.reopen_failed) {
                REXAPU_WARN("the audio device did not reopen, {}", opened.error().message);
              } else {
                REXAPU_DEBUG("the audio device still did not reopen, {}", opened.error().message);
              }
              s.reopen_failed = true;
              s.reopen_wait = kReopenPeriods;
            }
          }
        }
      }
    }
    if (s.driver && s.device_open) {
      s.driver->CloseDevice();
      s.device_open = false;
      s.device_open_atomic.store(false, std::memory_order_release);
    }
  });
  return Ok();
}

void AudioSystem::Stop() {
  if (!state_->thread.joinable()) {
    return;
  }
  if (state_->speed.pops.load(std::memory_order_relaxed) > 0) {
    u64 below_one = 0;
    int lowest = -1;
    for (u32 b = 0; b < 52; ++b) {
      const u64 c = state_->speed.ratio_hist[b].load(std::memory_order_relaxed);
      if (b < 51) {
        below_one += c;
      }
      if (c && lowest < 0) {
        lowest = static_cast<int>(b);
      }
    }
    REXAPU_INFO(
        "Audio speed: pops {} silence {} follow pops {} ratio below 1 on {} pops, lowest bin {}, "
        "fades out {} in {}, drivers {}",
        state_->speed.pops.load(std::memory_order_relaxed),
        state_->speed.silence.load(std::memory_order_relaxed),
        state_->speed.follow_pops.load(std::memory_order_relaxed), below_one,
        lowest < 0 ? std::string("none") : RatioBinText(static_cast<u32>(lowest)),
        state_->speed.fades_out.load(std::memory_order_relaxed),
        state_->speed.fades_in.load(std::memory_order_relaxed),
        state_->speed.drivers.load(std::memory_order_relaxed));
  }
  {
    std::lock_guard rlock(state_->ratio_mutex);
    state_->ratio_driver = nullptr;
    state_->applied_ratio = 1.0f;
    state_->applied_ratio_hint.store(1.0f, std::memory_order_relaxed);
  }
  {
    std::lock_guard lock(state_->wake_mutex);
    state_->stop = true;
  }
  state_->wake.notify_all();
  state_->thread.join();
  state_->driver = nullptr;
  state_->channels.store(2, std::memory_order_release);
  state_->device_channels.store(0, std::memory_order_release);
  state_->device_open_atomic.store(false, std::memory_order_release);
}

}  // namespace rex::apu
