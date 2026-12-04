/**
 * @file        tests/unit/kernel/apu_test.cpp
 * @brief       kernel::APU client credits, guest frames, pause and the client limit
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include <rex/apu/audio_driver.h>
#include <rex/apu/audio_system.h>
#include <rex/driver.h>
#include <rex/driver_context.h>
#include <rex/driver_registration.h>
#include <rex/driver_module.h>
#include <rex/kernel/title_runtime.h>
#include <rex/kernel/types/status.h>
#include <rex/kernel/function_dispatcher.h>
#include <rex/kernel/thread_state.h>
#include <rex/netplay/lockstep.h>

#include "../kernel/kernel_fixture.h"
#include "pull_device.h"
#include "kernel/apu.h"
#include "kernel/xma/decoder.h"
#include "kernel/title_state.h"

using rex::kernel::X_STATUS;

namespace {

constexpr rex::u32 kFrameBytes = rex::apu::kAudioFrameSamples * sizeof(rex::f32);

struct CaptureData {
  std::mutex mutex;
  std::vector<std::vector<rex::f32>> blocks;

  std::vector<std::vector<rex::f32>> Take() {
    std::lock_guard lock(mutex);
    return std::exchange(blocks, {});
  }
};

CaptureData g_capture;

class CaptureDriver final : public rex::apu::IAudioDriver {
 public:
  std::string_view GetName() const override { return "capture"; }
  rex::Result<void> Initialize(rex::IDriverContext&) override { return {}; }
  void Shutdown() override {}
  rex::Result<rex::u32> OpenDevice(rex::u32 channels, rex::apu::AudioFill fill) override {
    device_.Open(std::move(fill), channels, [](std::span<const rex::f32> samples) {
      std::lock_guard lock(g_capture.mutex);
      g_capture.blocks.emplace_back(samples.begin(), samples.end());
    });
    return channels;
  }
  void CloseDevice() override { device_.Close(); }
  bool IsDeviceLost() const override { return false; }

 private:
  rex::test::PullDevice device_;
};

std::unique_ptr<rex::IDriver> CreateCapture() {
  return std::make_unique<CaptureDriver>();
}

class CaptureProvider final : public rex::IModule, public rex::IDriverModule {
 public:
  REX_MODULE_SERVES(rex::IDriverModule)

  std::string_view GetName() const override { return "capture"; }
  rex::Result<void> Connect(rex::IInterfaceFactory&) override { return {}; }
  void Disconnect() override {}
  rex::Result<void> Init() override { return {}; }
  void Shutdown() override {}
  rex::IInterface* QueryInterface(std::string_view name, rex::u32 version) override {
    return rex::FindModuleInterface<rex::IDriverModule>(*this, name, version);
  }
  std::span<const rex::DriverRegistration> GetDrivers() const override { return kDrivers; }

 private:
  static constexpr std::array<rex::DriverRegistration, 1> kDrivers = {
      rex::DriverRegistration{rex::DriverType::kAudio, "capture", {}, &CreateCapture}};
};

bool WaitFor(const std::function<bool()>& condition, int milliseconds = 3000) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(milliseconds);
  while (std::chrono::steady_clock::now() < end) {
    if (condition()) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return condition();
}

rex::u32 AllocateFrame(rex::kernel::TitleRuntime& runtime) {
  return StateOf(runtime).GetAddressSpace()->SystemHeapAlloc(kFrameBytes);
}

}  // namespace

REX_TEST_CASE("APU gives a client its queue depth in credits", "[kernel]") {
  rex::test::KernelFixture fixture;
  rex::apu::IAudioSystem* audio = &fixture.GetAudio();
  rex::kernel::APU apu(fixture.GetRuntime(), audio);
  auto client = apu.RegisterClient(0, 0);
  REQUIRE(client);
  CHECK(apu.CountCredits(*client) == audio->GetSettings().max_queued_frames.Get());
  CHECK(audio->GetStats().open_streams == 1);
  apu.UnregisterClient(*client);
  CHECK(audio->GetStats().open_streams == 0);
  CHECK(apu.CountCredits(*client) == 0);
  apu.Shutdown();
}

REX_TEST_CASE("APU gets 1 credit back per played frame", "[kernel]") {
  rex::test::KernelFixture fixture;
  rex::apu::IAudioSystem* audio = &fixture.GetAudio();
  rex::kernel::APU apu(fixture.GetRuntime(), audio);
  auto client = apu.RegisterClient(0, 0);
  REQUIRE(client);
  const rex::u32 full = audio->GetSettings().max_queued_frames.Get();
  REQUIRE(apu.TakeCredit(*client));
  REQUIRE(apu.TakeCredit(*client));
  CHECK(apu.CountCredits(*client) == full - 2);
  const rex::u32 frame = AllocateFrame(fixture.GetRuntime());
  apu.SubmitFrame(*client, frame);
  apu.SubmitFrame(*client, frame);
  CHECK(WaitFor([&] { return apu.CountCredits(*client) == full; }));
  apu.Shutdown();
}

REX_TEST_CASE("guest frame reaches the mix in host order", "[kernel]") {
  CaptureProvider provider;
  g_capture.Take();
  rex::test::KernelFixture fixture({}, {&provider}, "capture");
  rex::apu::IAudioSystem* audio = &fixture.GetAudio();
  rex::kernel::APU apu(fixture.GetRuntime(), audio);
  auto client = apu.RegisterClient(0, 0);
  REQUIRE(client);
  const rex::u32 frame = AllocateFrame(fixture.GetRuntime());
  auto* bytes = StateOf(fixture.GetRuntime()).GetAddressSpace()->TranslateVirtual<rex::u8*>(frame);
  std::memset(bytes, 0, kFrameBytes);
  bytes[0] = 0x3F;
  apu.SubmitFrame(*client, frame);
  bool found = false;
  CHECK(WaitFor([&] {
    for (const auto& block : g_capture.Take()) {
      if (block.size() >= 6 && block[0] > 0.49f && block[0] < 0.51f) {
        found = true;
      }
    }
    return found;
  }));
  apu.Shutdown();
}

REX_TEST_CASE("a silenced client fades its next frame out and then plays silence", "[kernel]") {
  CaptureProvider provider;
  g_capture.Take();
  rex::test::KernelFixture fixture({}, {&provider}, "capture");
  rex::apu::IAudioSystem* audio = &fixture.GetAudio();
  const rex::u32 channels = audio->GetOutputChannels();
  rex::kernel::APU apu(fixture.GetRuntime(), audio);
  auto client = apu.RegisterClient(0, 0);
  REQUIRE(client);
  const rex::u32 full = audio->GetSettings().max_queued_frames.Get();
  const rex::u32 frame = AllocateFrame(fixture.GetRuntime());
  auto* samples =
      StateOf(fixture.GetRuntime()).GetAddressSpace()->TranslateVirtual<rex::be_f32*>(frame);
  for (rex::u32 i = 0; i < rex::apu::kAudioFrameSamples; ++i) {
    samples[i] = i < rex::apu::kAudioChannelSamples ? 0.5f : 0.0f;
  }

  apu.Silence();
  CHECK(apu.IsSilenced());
  constexpr rex::u32 kFrames = 4;
  for (rex::u32 i = 0; i < kFrames; ++i) {
    REQUIRE(apu.TakeCredit(*client));
    apu.SubmitFrame(*client, frame);
  }
  CHECK(WaitFor([&] { return apu.CountCredits(*client) == full; }));

  std::vector<rex::f32> front_left;
  const auto played_after_fade = [&front_left] {
    const auto first =
        std::ranges::find_if(front_left, [](rex::f32 sample) { return sample != 0.0f; });
    return first != front_left.end() && static_cast<size_t>(front_left.end() - first) >=
                                            size_t{kFrames} * rex::apu::kAudioChannelSamples;
  };
  CHECK(WaitFor([&] {
    for (const auto& block : g_capture.Take()) {
      for (size_t i = 0; i < block.size(); i += channels) {
        front_left.push_back(block[i]);
      }
    }
    return played_after_fade();
  }));
  apu.Shutdown();

  const auto first =
      std::ranges::find_if(front_left, [](rex::f32 sample) { return sample != 0.0f; });
  REQUIRE(first != front_left.end());
  const auto last =
      std::ranges::find_if(front_left.rbegin(), front_left.rend(), [](rex::f32 sample) {
        return sample != 0.0f;
      }).base();
  CHECK(*first > 0.49f);
  CHECK(static_cast<size_t>(last - first) <= rex::apu::kAudioChannelSamples);
  CHECK(std::is_sorted(first, last, std::greater<>{}));
}

REX_TEST_CASE("a frame for an unknown client is ignored", "[kernel]") {
  rex::test::KernelFixture fixture;
  rex::apu::IAudioSystem* audio = &fixture.GetAudio();
  rex::kernel::APU apu(fixture.GetRuntime(), audio);
  apu.SubmitFrame(7, AllocateFrame(fixture.GetRuntime()));
  CHECK(audio->GetStats().queued_frames == 0);
  apu.Shutdown();
}

REX_TEST_CASE("APU refuses a 9th client with X_STATUS_NO_MEMORY", "[kernel]") {
  rex::test::KernelFixture fixture;
  rex::apu::IAudioSystem* audio = &fixture.GetAudio();
  rex::kernel::APU apu(fixture.GetRuntime(), audio);
  for (rex::u32 i = 0; i < rex::kernel::APU::kMaxClients; ++i) {
    REQUIRE(apu.RegisterClient(0, 0));
  }
  auto ninth = apu.RegisterClient(0, 0);
  REQUIRE_FALSE(ninth);
  CHECK(rex::kernel::ToXStatus(ninth.error()) == rex::kernel::X_STATUS_NO_MEMORY);
  CHECK(audio->GetStats().open_streams == rex::kernel::APU::kMaxClients);
  apu.Shutdown();
}

REX_TEST_CASE("APU pause is idempotent and resume restores it", "[kernel]") {
  rex::test::KernelFixture fixture;
  rex::apu::IAudioSystem* audio = &fixture.GetAudio();
  rex::kernel::APU apu(fixture.GetRuntime(), audio);
  REQUIRE(apu.Setup());
  apu.SetPaused(true);
  apu.SetPaused(true);
  CHECK(apu.IsPaused());
  CHECK(apu.GetXMADecoder().IsPaused());
  apu.SetPaused(false);
  CHECK_FALSE(apu.IsPaused());
  CHECK_FALSE(apu.GetXMADecoder().IsPaused());
  apu.Shutdown();
}

REX_TEST_CASE("APU shutdown releases a paused worker", "[kernel]") {
  rex::test::KernelFixture fixture;
  rex::apu::IAudioSystem* audio = &fixture.GetAudio();
  rex::kernel::APU apu(fixture.GetRuntime(), audio);
  REQUIRE(apu.Setup());
  apu.SetPaused(true);
  const auto start = std::chrono::steady_clock::now();
  apu.Shutdown();
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(10));
  CHECK_FALSE(apu.IsPaused());
}

namespace {

std::atomic<rex::u32> g_callback_event{0};
std::atomic<bool> g_in_callback{false};

void WaitingClientCallback(PPCContext& ctx, rex::u8* base) {
  g_in_callback.store(true);
  rex::test::Caller caller(ctx, base, *rex::kernel::ThreadState::Get()->GetRuntime());
  caller.Kernel("NtWaitForSingleObjectEx", {g_callback_event.load(), 1, 0, 0});
}

}  // namespace

REX_TEST_CASE("APU shutdown stops a worker blocked in its title callback", "[kernel][shutdown]") {
  rex::test::KernelFixture fixture;
  g_in_callback.store(false);
  fixture.RunOnGuestThread([](rex::test::Caller& c) {
    const rex::u32 handle_ptr = c.Alloc(4);
    CHECKED_ELSE(c.Kernel("NtCreateEvent", {handle_ptr, 0, 0, 0}) == 0) {
      FAIL_CHECK("the check above failed");
      return;
    }
    g_callback_event.store(c.Load32(handle_ptr));
  });
  const rex::u32 callback = StateOf(fixture.GetRuntime())
                                .GetFunctionDispatcher()
                                ->AllocateThunk(&WaitingClientCallback, 0);
  rex::apu::IAudioSystem* audio = &fixture.GetAudio();
  rex::kernel::APU apu(fixture.GetRuntime(), audio);
  REQUIRE(apu.Setup());
  REQUIRE(apu.RegisterClient(callback, 0));
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!g_in_callback.load() && std::chrono::steady_clock::now() < until) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  REQUIRE(g_in_callback.load());
  const auto start = std::chrono::steady_clock::now();
  apu.Shutdown();
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(10));
}

namespace {

using namespace std::chrono_literals;

struct AudioLockstepOff {
  ~AudioLockstepOff() { rex_audio_lockstep(0); }
};

/** What each callback got from rex_audio_worker_callback, the return value and the index. */
struct CallbackLog {
  std::mutex mutex;
  std::vector<std::pair<int, rex::u64>> calls;

  void Clear() {
    std::lock_guard lock(mutex);
    calls.clear();
  }
  std::vector<std::pair<int, rex::u64>> Get() {
    std::lock_guard lock(mutex);
    return calls;
  }
};

CallbackLog g_callback_log;

void LoggingClientCallback(PPCContext&, rex::u8*) {
  rex::u64 index = 99;
  const int answered = rex_audio_worker_callback(&index);
  std::lock_guard lock(g_callback_log.mutex);
  g_callback_log.calls.emplace_back(answered, index);
}

rex::u32 LoggingCallback(rex::kernel::TitleRuntime& runtime) {
  g_callback_log.Clear();
  return StateOf(runtime).GetFunctionDispatcher()->AllocateThunk(&LoggingClientCallback, 0);
}

using CallbackLogCalls = std::vector<std::pair<int, rex::u64>>;

}  // namespace

// Red when the gate holds a callback, or the worker reports a lockstep callback, with it off.
REX_TEST_CASE("APU runs a callback per credit with the audio lockstep off",
              "[kernel][audio][lockstep]") {
  rex::test::KernelFixture fixture;
  rex::apu::IAudioSystem* audio = &fixture.GetAudio();
  rex::kernel::APU apu(fixture.GetRuntime(), audio);
  const rex::u32 callback = LoggingCallback(fixture.GetRuntime());
  const rex::u32 registrations = rex_audio_registrations();
  REQUIRE(apu.Setup());
  REQUIRE(apu.RegisterClient(callback, 0));
  CHECK(rex_audio_registrations() == registrations + 1);
  const size_t credits = audio->GetSettings().max_queued_frames.Get();
  REQUIRE(WaitFor([&] { return g_callback_log.Get().size() == credits; }));
  CHECK(g_callback_log.Get() ==
        CallbackLogCalls(credits, std::pair<int, rex::u64>{0, 99}));
  apu.Shutdown();
}

// Red when a callback runs outside the budget, when a granted one does not run, or when the index
// does not count from the start of the lockstep.
REX_TEST_CASE("APU runs callbacks only within the budget of the audio lockstep",
              "[kernel][audio][lockstep]") {
  rex::test::KernelFixture fixture;
  AudioLockstepOff off;
  rex::apu::IAudioSystem* audio = &fixture.GetAudio();
  rex::kernel::APU apu(fixture.GetRuntime(), audio);
  const rex::u32 callback = LoggingCallback(fixture.GetRuntime());
  rex_audio_lockstep(1);
  REQUIRE(apu.Setup());
  REQUIRE(apu.RegisterClient(callback, 0));
  std::this_thread::sleep_for(300ms);
  CHECK(g_callback_log.Get().empty());
  CHECK(rex_audio_advance(3, 3000) == 1);
  CHECK(g_callback_log.Get() == CallbackLogCalls{{1, 0}, {1, 1}, {1, 2}});
  std::this_thread::sleep_for(200ms);
  CHECK(g_callback_log.Get().size() == 3);
  CHECK(rex_audio_advance(2, 3000) == 1);
  CHECK(g_callback_log.Get() == CallbackLogCalls{{1, 0}, {1, 1}, {1, 2}, {1, 3}, {1, 4}});
  rex::u64 index = 99;
  CHECK(rex_audio_worker_callback(&index) == 0);
  CHECK(index == 99);
  apu.Shutdown();
}

// Red without the gate after the wait: the lockstep starts while the worker is inside it.
REX_TEST_CASE("APU holds a callback when the audio lockstep starts inside its wait",
              "[kernel][audio][lockstep]") {
  rex::test::KernelFixture fixture;
  AudioLockstepOff off;
  rex::apu::IAudioSystem* audio = &fixture.GetAudio();
  rex::kernel::APU apu(fixture.GetRuntime(), audio);
  const rex::u32 callback = LoggingCallback(fixture.GetRuntime());
  REQUIRE(apu.Setup());
  std::this_thread::sleep_for(100ms);
  rex_audio_lockstep(1);
  REQUIRE(apu.RegisterClient(callback, 0));
  std::this_thread::sleep_for(300ms);
  CHECK(g_callback_log.Get().empty());
  CHECK(rex_audio_advance(1, 3000) == 1);
  CHECK(g_callback_log.Get() == CallbackLogCalls{{1, 0}});
  apu.Shutdown();
}

// Red when the pause of an idle worker, from 500 to 1000 ms after its start, is a plain sleep.
REX_TEST_CASE("APU ends its idle pause when the audio lockstep starts",
              "[kernel][audio][lockstep]") {
  rex::test::KernelFixture fixture;
  AudioLockstepOff off;
  rex::apu::IAudioSystem* audio = &fixture.GetAudio();
  rex::kernel::APU apu(fixture.GetRuntime(), audio);
  const rex::u32 callback = LoggingCallback(fixture.GetRuntime());
  REQUIRE(apu.Setup());
  std::this_thread::sleep_for(600ms);
  rex_audio_lockstep(1);
  REQUIRE(apu.RegisterClient(callback, 0));
  CHECK(rex_audio_advance(1, 250) == 1);
  apu.Shutdown();
}

// Red when a worker held by the lockstep does not park.
REX_TEST_CASE("APU pauses and resumes a worker held by the audio lockstep",
              "[kernel][audio][lockstep]") {
  rex::test::KernelFixture fixture;
  AudioLockstepOff off;
  rex::apu::IAudioSystem* audio = &fixture.GetAudio();
  rex::kernel::APU apu(fixture.GetRuntime(), audio);
  const rex::u32 callback = LoggingCallback(fixture.GetRuntime());
  rex_audio_lockstep(1);
  REQUIRE(apu.Setup());
  REQUIRE(apu.RegisterClient(callback, 0));
  REQUIRE(rex_audio_advance(1, 3000) == 1);
  std::future<void> paused = std::async(std::launch::async, [&] { apu.SetPaused(true); });
  const bool parked = paused.wait_for(5s) == std::future_status::ready;
  CHECK(parked);
  if (!parked) {
    rex_audio_lockstep(0);
  }
  paused.get();
  apu.SetPaused(false);
  if (parked) {
    CHECK(rex_audio_advance(2, 3000) == 1);
    CHECK(g_callback_log.Get().size() == 3);
  }
  apu.Shutdown();
}

// Red when a close leaves a wait for callbacks running or allows a new one, when a refused grant is
// lost, or when the next APU still refuses.
REX_TEST_CASE("The audio lockstep refuses waits for callbacks once it closes",
              "[kernel][audio][lockstep][shutdown]") {
  rex::test::KernelFixture fixture;
  AudioLockstepOff off;
  rex::apu::IAudioSystem* audio = &fixture.GetAudio();
  {
    rex::kernel::APU apu(fixture.GetRuntime(), audio);
    rex_audio_lockstep(1);
    REQUIRE(apu.Setup());
    // No client, so the granted callback never runs.
    std::future<int> waiting =
        std::async(std::launch::async, [] { return rex_audio_advance(1, 20000); });
    std::this_thread::sleep_for(100ms);
    REQUIRE(waiting.wait_for(0ms) == std::future_status::timeout);
    const auto start = std::chrono::steady_clock::now();
    rex::kernel::CloseAudioLockstep();
    CHECK(waiting.get() == 0);
    CHECK(rex_audio_advance(1, 20000) == 0);
    rex_audio_lockstep(0);
    CHECK(std::chrono::steady_clock::now() - start < 5s);
    rex_audio_lockstep(1);
    CHECK(rex_audio_advance(2, 20000) == 0);
    // The worker is held at the gate here.
    apu.Shutdown();
    CHECK(std::chrono::steady_clock::now() - start < 10s);
  }
  rex::kernel::APU apu(fixture.GetRuntime(), audio);
  const rex::u32 callback = LoggingCallback(fixture.GetRuntime());
  REQUIRE(apu.Setup());
  REQUIRE(apu.RegisterClient(callback, 0));
  // The 2 refused callbacks were granted.
  CHECK(rex_audio_advance(1, 3000) == 1);
  CHECK(g_callback_log.Get().size() == 3);
  apu.Shutdown();
}

namespace {

std::atomic<bool> g_advance_entered{false};
std::atomic<int> g_advance_result{-1};

}  // namespace

// Red when the stop of the title threads does not close the lockstep: the wait then takes 8 s.
REX_TEST_CASE("Title termination ends a wait for audio callbacks",
              "[kernel][audio][lockstep][shutdown]") {
  rex::test::KernelFixture fixture;
  AudioLockstepOff off;
  g_advance_entered = false;
  g_advance_result = -1;
  rex::apu::IAudioSystem* audio = &fixture.GetAudio();
  rex::kernel::APU apu(fixture.GetRuntime(), audio);
  rex_audio_lockstep(1);
  REQUIRE(apu.Setup());
  fixture.RunOnGuestThread([](rex::test::Caller& c) {
    c.Spawn([](rex::test::Caller&) {
      g_advance_entered = true;
      g_advance_result = rex_audio_advance(1, 8000);
    });
    for (int i = 0; i < 400 && !g_advance_entered; ++i) {
      std::this_thread::sleep_for(5ms);
    }
  });
  REQUIRE(g_advance_entered.load());
  std::this_thread::sleep_for(50ms);
  const auto start = std::chrono::steady_clock::now();
  StateOf(fixture.GetRuntime()).TerminateTitle();
  CHECK(std::chrono::steady_clock::now() - start < 5s);
  CHECK(g_advance_result.load() == 0);
  apu.Shutdown();
}
