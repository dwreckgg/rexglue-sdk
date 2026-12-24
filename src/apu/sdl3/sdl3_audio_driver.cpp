#include "apu/sdl3/sdl3_audio_driver.h"

#include <algorithm>
#include <array>
#include <format>

#include <SDL3/SDL.h>

#include <rex/apu/audio_driver.h>
#include <rex/logging/log_category.h>
#include <rex/platform/perf.h>
#include <rex/driver.h>
#include <rex/driver_context.h>
#include <rex/driver_registration.h>

namespace rex::apu::sdl3 {

namespace {

std::unique_ptr<IDriver> CreateDriver() {
  return std::make_unique<SDL3AudioDriver>();
}

void SDLCALL OnPull(void* userdata, SDL_AudioStream* stream, int additional_amount, int) {
  static_cast<SDL3AudioDriver*>(userdata)->Pull(stream, additional_amount);
}

constexpr std::array<DriverRegistration, 1> kDrivers = {
    DriverRegistration{DriverType::kAudio, "sdl3", {}, &CreateDriver}};

}  // namespace

std::string_view SDL3AudioDriver::GetName() const {
  return "sdl3";
}

Result<void> SDL3AudioDriver::Initialize(IDriverContext& context) {
  context_ = &context;
  Result<void> result = Ok();
  const Result<void> ran = context.RunOnUIThread([&result] {
    SDL_SetHint(SDL_HINT_AUDIO_CATEGORY, "playback");
    if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
      result = Err(ErrorCategory::kPlatform,
                   std::format("SDL_InitSubSystem(SDL_INIT_AUDIO) failed: {}", SDL_GetError()));
    }
  });
  if (!ran) {
    return ran;
  }
  return result;
}

void SDL3AudioDriver::Shutdown() {
  CloseDevice();
  if (context_) {
    if (const auto quit = context_->RunOnUIThread([] { SDL_QuitSubSystem(SDL_INIT_AUDIO); });
        !quit) {
      REXAPU_WARN("SDL audio was not stopped, {}", quit.error().message);
    }
    context_ = nullptr;
  }
}

Result<u32> SDL3AudioDriver::OpenDevice(u32 channels, AudioFill fill) {
  return OpenDeviceWithMode(channels, true, std::move(fill));
}

Result<u32> SDL3AudioDriver::OpenDeviceWithMode(u32 channels, bool allow_stereo_fallback,
                                                AudioFill fill) {
  std::lock_guard lock(stream_mutex_);
  CloseDeviceLocked();
  fill_ = std::move(fill);
  SDL_AudioSpec spec = {};
  spec.freq = static_cast<int>(kAudioSampleRate);
  spec.format = SDL_AUDIO_F32;
  spec.channels = static_cast<int>(channels);
  channels_ = channels;
  stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, &OnPull, this);
  if (!stream_) {
    channels_ = 0;
    fill_ = nullptr;
    return Err<u32>(ErrorCategory::kPlatform,
                    std::format("SDL_OpenAudioDeviceStream() failed: {}", SDL_GetError()));
  }
  SDL_AudioSpec device = {};
  const bool have_device_spec =
      SDL_GetAudioDeviceFormat(SDL_GetAudioStreamDevice(stream_), &device, nullptr);
  const u32 reported_device_channels =
      (have_device_spec && device.channels > 0) ? static_cast<u32>(device.channels) : channels;

  if (allow_stereo_fallback && have_device_spec && device.channels > 0 && device.channels <= 2 &&
      channels > 2) {
    SDL_DestroyAudioStream(stream_);
    spec.channels = 2;
    channels_ = 2;
    stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, &OnPull, this);
    if (!stream_) {
      channels_ = 0;
      fill_ = nullptr;
      return Err<u32>(ErrorCategory::kPlatform,
                      std::format("SDL_OpenAudioDeviceStream() stereo failed: {}", SDL_GetError()));
    }
  }
  REXAPU_INFO("Audio output: device_channels={} stream_channels={} fallback={}",
              reported_device_channels, channels_, allow_stereo_fallback ? "auto" : "disabled");
  if (!SDL_ResumeAudioStreamDevice(stream_)) {
    const std::string why = SDL_GetError();
    CloseDeviceLocked();
    return Err<u32>(ErrorCategory::kPlatform,
                    std::format("SDL_ResumeAudioStreamDevice() failed: {}", why));
  }
  return channels_;
}

void SDL3AudioDriver::CloseDeviceLocked() {
  if (stream_) {
    SDL_DestroyAudioStream(stream_);
    stream_ = nullptr;
  }
  channels_ = 0;
  fill_ = nullptr;
}

void SDL3AudioDriver::CloseDevice() {
  std::lock_guard lock(stream_mutex_);
  CloseDeviceLocked();
}

bool SDL3AudioDriver::IsDeviceLost() const {
  std::lock_guard lock(stream_mutex_);
  return stream_ && SDL_GetAudioStreamDevice(stream_) == 0;
}

u32 SDL3AudioDriver::GetDeviceChannels() const {
  SDL_AudioDeviceID id = 0;
  {
    std::lock_guard lock(stream_mutex_);
    id = stream_ ? SDL_GetAudioStreamDevice(stream_) : 0;
  }
  // Asked every time: the id stays when SDL moves the stream to a new default device, and names
  // that device then. Outside the lock, because SDL answers only when such a move is over.
  SDL_AudioSpec device = {};
  if (id == 0 || !SDL_GetAudioDeviceFormat(id, &device, nullptr) || device.channels <= 0) {
    return 0;
  }
  return static_cast<u32>(device.channels);
}

bool SDL3AudioDriver::SetFrequencyRatio(f32 ratio) {
  std::lock_guard lock(stream_mutex_);
  if (!stream_) {
    return false;
  }
  return SDL_SetAudioStreamFrequencyRatio(stream_, ratio);
}

void SDL3AudioDriver::Pull(SDL_AudioStream* stream, int additional_amount) {
  const u32 samples = static_cast<u32>(std::max(additional_amount, 0)) / sizeof(f32);
  const u32 count = samples - samples % channels_;
  if (count == 0 || !fill_) {
    return;
  }
  scratch_.resize(count);
  fill_(std::span<f32>(scratch_.data(), count), channels_);
  SDL_PutAudioStreamData(stream, scratch_.data(), static_cast<int>(count * sizeof(f32)));
}

std::string_view SDL3AudioProvider::GetName() const {
  return "rexapu-sdl3";
}

Result<void> SDL3AudioProvider::Connect(IInterfaceFactory&) {
  rex::memory::SetTagName(rex::apu::kAPU, "APU");
  for (const char* name : {"audio_frame_latency_us", "buffer_queue_depth"}) {
    if (auto counter = rex::platform::RegisterCounter(name); !counter) {
      REXAPU_WARN("{}", counter.error().message);
    }
  }
  return Ok();
}

void SDL3AudioProvider::Disconnect() {}

Result<void> SDL3AudioProvider::Init() {
  return Ok();
}

void SDL3AudioProvider::Shutdown() {}

std::span<const DriverRegistration> SDL3AudioProvider::GetDrivers() const {
  return kDrivers;
}

}  // namespace rex::apu::sdl3

REX_DECLARE_MODULE(rex::apu::sdl3::SDL3AudioProvider)
