/**
 * @file        tests/unit/apu/audio_system_test.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"
#include "object_app.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <rex/app/app.h>
#include <rex/apu/audio_driver.h>
#include <rex/apu/audio_system.h>
#include <rex/netplay/audio_control.h>
#include <rex/driver.h>
#include <rex/driver_context.h>
#include <rex/driver_registration.h>
#include <rex/driver_module.h>

#include "apu/mix.h"
#include "pull_device.h"
#include "temp_folder.h"
#include "ui/ui_harness.h"

namespace {

using Frame = std::array<rex::f32, rex::apu::kAudioFrameSamples>;
using Block = std::vector<rex::f32>;

constexpr rex::u32 kPeriodFrames = rex::apu::kAudioChannelSamples;

struct FakeDevice {
  std::atomic<bool> lost{false};
  std::atomic<bool> stereo_only{false};
  /** What the driver reports for the device under the open stream, 0 for unknown. */
  std::atomic<rex::u32> reported{0};
  /** When not 0, every open sets the report back to this count. */
  std::atomic<rex::u32> reported_at_open{0};
  std::atomic<bool> refuse_open{false};
  std::atomic<rex::u32> opens{0};
  std::atomic<rex::u32> closes{0};
  std::atomic<rex::u32> wanted{0};
  rex::test::PullDevice pull;
  std::mutex mutex;
  std::vector<Block> blocks;

  void Reset() {
    lost = false;
    stereo_only = false;
    reported = 0;
    reported_at_open = 0;
    refuse_open = false;
    opens = 0;
    closes = 0;
    wanted = 0;
    pull.Close();
    pull.SetPaused(false);
    pull.SetRequest(kPeriodFrames);
    std::lock_guard lock(mutex);
    blocks.clear();
  }

  size_t GetBlockCount() {
    std::lock_guard lock(mutex);
    return blocks.size();
  }

  std::vector<Block> Take() {
    std::lock_guard lock(mutex);
    return std::exchange(blocks, {});
  }
};

FakeDevice g_device;

class FakeDriver final : public rex::apu::IAudioDriver {
 public:
  std::string_view GetName() const override { return "fake"; }
  rex::Result<void> Initialize(rex::IDriverContext&) override { return {}; }
  void Shutdown() override {}
  rex::Result<rex::u32> OpenDevice(rex::u32 wanted, rex::apu::AudioFill fill) override {
    ++g_device.opens;
    g_device.wanted = wanted;
    if (g_device.lost || g_device.refuse_open) {
      return rex::Err<rex::u32>(rex::ErrorCategory::kPlatform, "no device");
    }
    const rex::u32 channels = g_device.stereo_only ? 2u : wanted;
    g_device.pull.Open(std::move(fill), channels, [](std::span<const rex::f32> samples) {
      std::lock_guard lock(g_device.mutex);
      g_device.blocks.emplace_back(samples.begin(), samples.end());
    });
    return channels;
  }
  rex::Result<rex::u32> OpenDeviceWithMode(rex::u32 wanted, bool allow_stereo_fallback,
                                           rex::apu::AudioFill fill) override {
    if (g_device.reported_at_open != 0) {
      g_device.reported = g_device.reported_at_open.load();
    }
    const bool stereo = g_device.reported == 1 || g_device.reported == 2;
    return OpenDevice(allow_stereo_fallback && stereo ? 2u : wanted, std::move(fill));
  }
  void CloseDevice() override {
    ++g_device.closes;
    g_device.pull.Close();
  }
  bool IsDeviceLost() const override { return g_device.lost; }
  rex::u32 GetDeviceChannels() const override { return g_device.reported; }
};

std::unique_ptr<rex::IDriver> CreateFake() {
  return std::make_unique<FakeDriver>();
}

class FakeProvider final : public rex::IModule, public rex::IDriverModule {
 public:
  REX_MODULE_SERVES(rex::IDriverModule)

  std::string_view GetName() const override { return "fake"; }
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
      rex::DriverRegistration{rex::DriverType::kAudio, "fake", {}, &CreateFake}};
};

/** Looks the audio system up when the modules after it have disconnected, with the factory still
 * set. */
class RetireProbe final : public rex::IModule {
 public:
  std::string_view GetName() const override { return "retire_probe"; }
  rex::Result<void> Connect(rex::IInterfaceFactory&) override { return {}; }
  void Disconnect() override {
    generation_at_disconnect = rex::detail::GetAppInterfaceGeneration();
    after_retire = REX_INTERFACE(rex::apu::IAudioSystem);
  }
  rex::Result<void> Init() override { return {}; }
  void Shutdown() override {}

  rex::apu::IAudioSystem* after_retire = nullptr;
  rex::u64 generation_at_disconnect = 0;
};

class AudioApp final : public rex::test::ObjectApp<rex::app::App> {
 public:
  explicit AudioApp(std::vector<std::pair<std::string, std::string>> settings)
      : ObjectApp("audio_test"), settings_(std::move(settings)) {}

  std::function<void(rex::apu::IAudioSystem&)> body;
  std::exception_ptr failure;
  bool windowed = false;
  RetireProbe probe;

  rex::Result<void> Start() { return Init(rex::CLIArgList::Parse(std::vector<std::string>{})); }

  bool Pump() { return RunFrame(); }

  int Finish() {
    const int code = Shutdown();
    if (failure) {
      std::rethrow_exception(failure);
    }
    return code;
  }

 protected:
  void OnRegisterModules(std::vector<rex::IModule*>& providers) override {
    ObjectApp::OnRegisterModules(providers);
    providers.insert(providers.begin(), &probe);
    providers.push_back(&provider_);
    providers.push_back(&ui_provider_);
  }

  rex::AppSysRequirements GetRequirements() const override {
    rex::AppSysRequirements needs;
    needs.ui = windowed;
    needs.audio = std::ranges::any_of(settings_, [](const auto& setting) {
      return setting.first == "apu.driver" && setting.second != "none";
    });
    return needs;
  }

  rex::Result<void> OnConfigure(rex::SettingsRegistry& registry) override {
    REX_TRY_VOID(root.SetText(rex::SettingLayer::kTitle, folder_.path.string()));
    if (windowed) {
      REX_TRY_VOID(GetUI().GetSettings().driver.SetText(rex::SettingLayer::kTitle, "fake"));
    }
    for (const auto& [name, value] : settings_) {
      REX_TRY_VOID(registry.SetText(rex::SettingLayer::kTitle, name, value));
    }
    return rex::Ok();
  }

  rex::Result<void> OnInit() override {
    try {
      if (body) {
        body(GetAudio());
      }
    } catch (...) {
      failure = std::current_exception();
      return rex::Err(rex::ErrorCategory::kRuntime, "the test body threw");
    }
    return rex::Ok();
  }

 private:
  std::vector<std::pair<std::string, std::string>> settings_;
  rex::test::TempFolder folder_{"rex_audio_"};
  FakeProvider provider_;
  rex::test_ui::FakeUIProvider ui_provider_;
};

void Run(std::vector<std::pair<std::string, std::string>> settings,
         std::function<void(rex::apu::IAudioSystem&)> body) {
  g_device.Reset();
  AudioApp app(std::move(settings));
  app.body = std::move(body);
  const bool started = static_cast<bool>(app.Start());
  app.Finish();
  REQUIRE(started);
}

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

Frame Constant(rex::f32 value) {
  Frame frame;
  frame.fill(value);
  return frame;
}

class Feeder {
 public:
  Feeder(rex::apu::IAudioSystem& audio, rex::apu::AudioStreamID stream, const Frame& frame)
      : thread_([this, &audio, stream, frame] {
          while (!stop_) {
            if (audio.GetStats().queued_frames < 3) {
              [[maybe_unused]] auto submitted = audio.Submit(stream, frame);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          }
        }) {}

  ~Feeder() {
    stop_ = true;
    thread_.join();
  }

 private:
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

rex::f32 At(const Block& block, rex::u32 channels, rex::u32 channel, rex::u32 n) {
  return block[n * channels + channel];
}

rex::f32 Peak(const Block& block, rex::u32 channels, rex::u32 channel) {
  rex::f32 peak = 0;
  for (rex::u32 n = 0; n < rex::apu::kAudioChannelSamples; ++n) {
    peak = std::max(peak, std::fabs(At(block, channels, channel, n)));
  }
  return peak;
}

bool Near(rex::f32 value, rex::f32 expected, rex::f32 margin) {
  return std::fabs(value - expected) <= margin;
}

}  // namespace

REX_TEST_CASE("a stream is credited with no driver", "[apu]") {
  Run({{"apu.driver", "none"}}, [](rex::apu::IAudioSystem& audio) {
    CHECK(audio.GetOutputChannels() == 2);
    std::atomic<int> played{0};
    auto stream = audio.OpenStream([&played] { ++played; });
    REQUIRE(stream);
    Feeder feeder(audio, *stream, Constant(0.25f));
    CHECK(WaitFor([&] { return played >= 12; }));
    audio.CloseStream(*stream);
  });
}

REX_TEST_CASE("mute silences what reaches the device", "[apu]") {
  Run({{"apu.driver", "fake"}, {"apu.mute", "true"}}, [](rex::apu::IAudioSystem& audio) {
    auto stream = audio.OpenStream([] {});
    REQUIRE(stream);
    Feeder feeder(audio, *stream, Constant(0.25f));
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 12; }));
    const auto blocks = g_device.Take();
    for (size_t i = 2; i < blocks.size(); ++i) {
      for (rex::f32 sample : blocks[i]) {
        CHECK(sample == 0.0f);
      }
    }
    audio.CloseStream(*stream);
  });
}

REX_TEST_CASE("gain and the surround levels scale what reaches the device", "[apu]") {
  Run({{"apu.driver", "fake"},
       {"apu.gain", "0.5"},
       {"apu.center", "0.5"},
       {"apu.lfe", "0"},
       {"apu.surround", "2"}},
      [](rex::apu::IAudioSystem& audio) {
        auto stream = audio.OpenStream([] {});
        REQUIRE(stream);
        Feeder feeder(audio, *stream, Constant(0.2f));
        REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 30; }));
        const auto blocks = g_device.Take();
        bool found = false;
        for (size_t i = blocks.size() / 2; i < blocks.size(); ++i) {
          const Block& block = blocks[i];
          if (Peak(block, 6, 0) < 0.099f) {
            continue;
          }
          CHECK(Near(At(block, 6, 0, 100), 0.1f, 1e-4f));
          CHECK(Near(At(block, 6, 1, 100), 0.1f, 1e-4f));
          CHECK(Near(At(block, 6, 2, 100), 0.05f, 1e-4f));
          CHECK(Near(At(block, 6, 3, 100), 0.0f, 1e-6f));
          CHECK(Near(At(block, 6, 4, 100), 0.2f, 1e-4f));
          CHECK(Near(At(block, 6, 5, 100), 0.2f, 1e-4f));
          found = true;
          break;
        }
        CHECK(found);
        audio.CloseStream(*stream);
      });
}

REX_TEST_CASE("a stereo device gets a folded mix", "[apu]") {
  g_device.Reset();
  AudioApp app({{"apu.driver", "fake"}});
  g_device.stereo_only = true;
  app.body = [](rex::apu::IAudioSystem& audio) {
    CHECK(audio.GetOutputChannels() == 2);
    auto stream = audio.OpenStream([] {});
    REQUIRE(stream);
    Feeder feeder(audio, *stream, Constant(0.2f));
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 30; }));
    const auto blocks = g_device.Take();
    bool found = false;
    for (size_t i = blocks.size() / 2; i < blocks.size(); ++i) {
      if (Peak(blocks[i], 2, 0) < 0.2f) {
        continue;
      }
      const rex::f32 expected = 0.2f * 2.41421356f * 0.58578644f;
      CHECK(Near(At(blocks[i], 2, 0, 100), expected, 1e-3f));
      CHECK(Near(At(blocks[i], 2, 1, 100), expected, 1e-3f));
      found = true;
      break;
    }
    CHECK(found);
    audio.CloseStream(*stream);
  };
  REQUIRE(app.Start());
  app.Finish();
}

REX_TEST_CASE("force_stereo folds the mix for a device that takes six channels", "[apu]") {
  Run({{"apu.driver", "fake"}, {"apu.force_stereo", "true"}}, [](rex::apu::IAudioSystem& audio) {
    CHECK(g_device.wanted == 2);
    CHECK(audio.GetOutputChannels() == 2);
    auto stream = audio.OpenStream([] {});
    REQUIRE(stream);
    Feeder feeder(audio, *stream, Constant(0.2f));
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 30; }));
    const auto blocks = g_device.Take();
    bool found = false;
    for (size_t i = blocks.size() / 2; i < blocks.size(); ++i) {
      REQUIRE(blocks[i].size() == static_cast<size_t>(2) * kPeriodFrames);
      if (Peak(blocks[i], 2, 0) < 0.2f) {
        continue;
      }
      const rex::f32 expected = 0.2f * 2.41421356f * 0.58578644f;
      CHECK(Near(At(blocks[i], 2, 0, 100), expected, 1e-3f));
      CHECK(Near(At(blocks[i], 2, 1, 100), expected, 1e-3f));
      found = true;
      break;
    }
    CHECK(found);
    audio.CloseStream(*stream);
  });
}

REX_TEST_CASE("mute ramps over one period and never steps", "[apu]") {
  Run({{"apu.driver", "fake"}}, [](rex::apu::IAudioSystem& audio) {
    auto stream = audio.OpenStream([] {});
    REQUIRE(stream);
    Feeder feeder(audio, *stream, Constant(0.25f));
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 20; }));
    (void)g_device.Take();

    REQUIRE(audio.GetSettings().mute.Set(true));
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 10; }));
    const auto blocks = g_device.Take();

    size_t ramp = blocks.size();
    for (size_t i = 0; i < blocks.size(); ++i) {
      if (At(blocks[i], 6, 0, 0) < 0.2495f) {
        ramp = i;
        break;
      }
    }
    REQUIRE(ramp < blocks.size());
    const Block& block = blocks[ramp];
    const rex::f32 step = 0.25f / static_cast<rex::f32>(rex::apu::kAudioChannelSamples);
    for (rex::u32 n = 1; n < rex::apu::kAudioChannelSamples; ++n) {
      const rex::f32 delta = At(block, 6, 0, n - 1) - At(block, 6, 0, n);
      CHECK(delta >= -1e-6f);
      CHECK(delta <= step * 1.01f);
    }
    CHECK(Near(At(block, 6, 0, rex::apu::kAudioChannelSamples - 1), 0.0f, 1e-6f));
    for (size_t i = ramp + 1; i < blocks.size(); ++i) {
      CHECK(Peak(blocks[i], 6, 0) == 0.0f);
    }
    audio.CloseStream(*stream);
  });
}

REX_TEST_CASE("an unfocused window mutes only when asked", "[apu]") {
  g_device.Reset();
  AudioApp app({{"apu.driver", "fake"}, {"apu.mute_unfocused", "true"}});
  app.windowed = true;
  static_cast<rex::test_ui::FakeUIData&>(rex::test_ui::g_ui) = rex::test_ui::FakeUIData{};
  REQUIRE(app.Start());
  rex::apu::IAudioSystem& audio = app.GetAudio();
  auto stream = audio.OpenStream([] {});
  REQUIRE(stream);
  {
    Feeder feeder(audio, *stream, Constant(0.25f));
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 20; }));

    rex::test_ui::DeliverFocus(false);
    app.Pump();
    (void)g_device.Take();
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 10; }));
    auto blocks = g_device.Take();
    CHECK(Peak(blocks.back(), 6, 0) == 0.0f);

    rex::test_ui::DeliverFocus(true);
    app.Pump();
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 10; }));
    blocks = g_device.Take();
    CHECK(Near(Peak(blocks.back(), 6, 0), 0.25f, 1e-4f));
  }
  audio.CloseStream(*stream);
  app.Finish();
}

REX_TEST_CASE("lost device keeps crediting", "[apu]") {
  Run({{"apu.driver", "fake"}}, [](rex::apu::IAudioSystem& audio) {
    CHECK(audio.GetOutputChannels() == 6);
    std::atomic<int> played{0};
    auto stream = audio.OpenStream([&played] { ++played; });
    REQUIRE(stream);
    Feeder feeder(audio, *stream, Constant(0.25f));
    REQUIRE(WaitFor([&] { return played >= 10; }));

    g_device.lost = true;
    REQUIRE(WaitFor([&] { return g_device.closes >= 1; }));
    CHECK(WaitFor([&] { return audio.GetOutputChannels() == 2; }));
    const int before = played;
    CHECK(WaitFor([&] { return played >= before + 20; }));

    g_device.lost = false;
    CHECK(WaitFor([&] { return audio.GetOutputChannels() == 6; }, 4000));
    (void)g_device.Take();
    CHECK(WaitFor([&] { return g_device.GetBlockCount() >= 5; }));
    audio.CloseStream(*stream);
  });
}

REX_TEST_CASE("the stream follows a new default device between surround and stereo", "[apu]") {
  Run({{"apu.driver", "fake"}}, [](rex::apu::IAudioSystem& audio) {
    std::atomic<int> played{0};
    auto stream = audio.OpenStream([&played] { ++played; });
    REQUIRE(stream);
    Feeder feeder(audio, *stream, Constant(0.2f));
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 5; }));
    REQUIRE(audio.GetOutputChannels() == 6);
    REQUIRE(g_device.opens == 1);
    g_device.reported = 6;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    REQUIRE(g_device.opens == 1);

    // Well under the second that a lost device waits.
    g_device.reported = 2;
    REQUIRE(WaitFor([&] { return g_device.opens == 2; }, 500));
    CHECK(WaitFor([&] { return audio.GetOutputChannels() == 2; }));
    CHECK(g_device.closes == 1);
    (void)g_device.Take();
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 30; }));
    bool folded = false;
    for (const Block& block : g_device.Take()) {
      REQUIRE(block.size() == static_cast<size_t>(2) * kPeriodFrames);
      folded = folded || Near(At(block, 2, 0, 100), 0.2f * 2.41421356f * 0.58578644f, 1e-3f);
    }
    CHECK(folded);

    g_device.reported = 8;
    REQUIRE(WaitFor([&] { return g_device.opens == 3; }, 500));
    CHECK(WaitFor([&] { return audio.GetOutputChannels() == 6; }));
    const int before = played;
    CHECK(WaitFor([&] { return played >= before + 20; }));
    CHECK(g_device.opens == 3);
    audio.CloseStream(*stream);
  });
}

REX_TEST_CASE("a new default device keeps crediting while it does not open", "[apu]") {
  Run({{"apu.driver", "fake"}}, [](rex::apu::IAudioSystem& audio) {
    g_device.reported = 6;
    std::atomic<int> played{0};
    auto stream = audio.OpenStream([&played] { ++played; });
    REQUIRE(stream);
    Feeder feeder(audio, *stream, Constant(0.2f));
    REQUIRE(WaitFor([&] { return played >= 10; }));

    g_device.refuse_open = true;
    g_device.reported = 2;
    REQUIRE(WaitFor([&] { return g_device.closes == 1; }, 500));
    const int before = played;
    CHECK(WaitFor([&] { return played >= before + 60; }));
    CHECK(audio.GetOutputChannels() == 2);

    g_device.refuse_open = false;
    const rex::u32 opens = g_device.opens;
    CHECK(WaitFor([&] { return g_device.opens > opens; }, 4000));
    (void)g_device.Take();
    CHECK(WaitFor([&] { return g_device.GetBlockCount() >= 5; }));
    audio.CloseStream(*stream);
  });
}

REX_TEST_CASE("a chosen speaker mode keeps its stream on a new default device", "[apu]") {
  for (const char* mode : {"stereo", "surround"}) {
    CAPTURE(mode);
    Run({{"apu.driver", "fake"}, {"apu.speakers", mode}}, [](rex::apu::IAudioSystem&) {
      REQUIRE(g_device.opens == 1);
      for (const rex::u32 reported : {6u, 2u, 8u}) {
        g_device.reported = reported;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        CHECK(g_device.opens == 1);
      }
    });
  }
}

REX_TEST_CASE("a device that opens with other channels than it reports is reopened once", "[apu]") {
  Run({{"apu.driver", "fake"}}, [](rex::apu::IAudioSystem& audio) {
    g_device.reported_at_open = 6;
    for (int i = 0; i < 10; ++i) {
      g_device.reported = 2;
      std::this_thread::sleep_for(std::chrono::milliseconds(60));
    }
    // The second open is the one try, it got 6 channels again.
    CHECK(g_device.opens == 2);
    CHECK(audio.GetOutputChannels() == 6);
  });
}

REX_TEST_CASE("not finite silences at once", "[apu]") {
  Run({{"apu.driver", "fake"}}, [](rex::apu::IAudioSystem& audio) {
    std::atomic<int> played{0};
    auto stream = audio.OpenStream([&played] { ++played; });
    REQUIRE(stream);
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 3; }));
    (void)g_device.Take();

    Frame bad = Constant(0.25f);
    bad[700] = std::nanf("");
    REQUIRE(audio.Submit(*stream, bad));
    REQUIRE(WaitFor([&] { return played >= 1; }));
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 5; }));
    for (const Block& block : g_device.Take()) {
      for (rex::f32 sample : block) {
        REQUIRE(std::isfinite(sample));
        CHECK(sample == 0.0f);
      }
    }

    Frame infinite = Constant(0.25f);
    infinite[3] = INFINITY;
    REQUIRE(audio.Submit(*stream, infinite));
    REQUIRE(WaitFor([&] { return played >= 2; }));
    REQUIRE(audio.Submit(*stream, Constant(0.25f)));
    REQUIRE(WaitFor([&] { return played >= 3; }));
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 6; }));
    bool audible = false;
    for (const Block& block : g_device.Take()) {
      for (rex::f32 sample : block) {
        REQUIRE(std::isfinite(sample));
      }
      audible = audible || Peak(block, 6, 0) > 0.2f;
    }
    CHECK(audible);
    audio.CloseStream(*stream);
  });
}

REX_TEST_CASE("peak guard after two periods", "[apu]") {
  Run({{"apu.driver", "fake"}, {"apu.peak_limit", "0.5"}, {"apu.max_queued_frames", "16"}},
      [](rex::apu::IAudioSystem& audio) {
        std::atomic<int> played{0};
        auto stream = audio.OpenStream([&played] { ++played; });
        REQUIRE(stream);
        REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 3; }));
        (void)g_device.Take();

        for (int i = 0; i < 8; ++i) {
          REQUIRE(audio.Submit(*stream, Constant(1.0f)));
        }
        for (int i = 0; i < 8; ++i) {
          REQUIRE(audio.Submit(*stream, Constant(0.25f)));
        }
        REQUIRE(WaitFor([&] { return played >= 16; }));
        REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 20; }));
        const auto blocks = g_device.Take();

        size_t k = 0;
        while (k < blocks.size() && Peak(blocks[k], 6, 0) < 0.5f) {
          ++k;
        }
        REQUIRE(k + 7 < blocks.size());
        CHECK(Peak(blocks[k], 6, 0) >= 0.99f);
        CHECK(At(blocks[k + 1], 6, 0, 0) > 0.9f);
        CHECK(Near(At(blocks[k + 1], 6, 0, rex::apu::kAudioChannelSamples - 1), 0.0f, 0.01f));
        for (size_t i = k + 2; i < k + 8; ++i) {
          CHECK(Peak(blocks[i], 6, 0) == 0.0f);
        }
        size_t q = k + 8;
        while (q < blocks.size() && Peak(blocks[q], 6, 0) == 0.0f) {
          ++q;
        }
        REQUIRE(q + 1 < blocks.size());
        CHECK(At(blocks[q], 6, 0, 0) < 0.01f);
        CHECK(Near(At(blocks[q], 6, 0, rex::apu::kAudioChannelSamples - 1), 0.25f, 0.01f));
        CHECK(Near(Peak(blocks[q + 1], 6, 0), 0.25f, 1e-4f));
        audio.CloseStream(*stream);
      });
}

REX_TEST_CASE("a single frame over the limit passes the guard", "[apu]") {
  rex::apu::StreamGuard guard;
  Frame loud;
  loud.fill(0.9f);
  guard.Apply(loud, 0.5);
  for (rex::f32 sample : loud) {
    REQUIRE(sample == 0.9f);
  }
}

REX_TEST_CASE("two frames in a row over the limit silence the guard", "[apu]") {
  rex::apu::StreamGuard guard;
  Frame first;
  first.fill(0.9f);
  guard.Apply(first, 0.5);
  Frame second;
  second.fill(0.9f);
  guard.Apply(second, 0.5);
  CHECK(second.front() == 0.9f);
  CHECK(second.back() < 0.01f);
  Frame third;
  third.fill(0.9f);
  guard.Apply(third, 0.5);
  for (rex::f32 sample : third) {
    REQUIRE(sample == 0.0f);
  }
}

REX_TEST_CASE("the guard recovers when a frame comes back under the limit", "[apu]") {
  rex::apu::StreamGuard guard;
  for (int i = 0; i < 3; ++i) {
    Frame loud;
    loud.fill(0.9f);
    guard.Apply(loud, 0.5);
  }
  Frame quiet;
  quiet.fill(0.25f);
  guard.Apply(quiet, 0.5);
  CHECK(quiet.front() == 0.0f);
  CHECK(Near(quiet[rex::apu::kAudioChannelSamples - 1], 0.25f, 0.01f));
  Frame next;
  next.fill(0.25f);
  guard.Apply(next, 0.5);
  for (rex::f32 sample : next) {
    REQUIRE(sample == 0.25f);
  }
}

REX_TEST_CASE("the guard ramps the gain across a frame", "[apu]") {
  rex::apu::StreamGuard guard;
  for (int i = 0; i < 2; ++i) {
    Frame loud;
    loud.fill(0.9f);
    guard.Apply(loud, 0.5);
    if (i == 1) {
      for (rex::u32 n = 1; n < rex::apu::kAudioChannelSamples; ++n) {
        REQUIRE(loud[n] < loud[n - 1]);
      }
    }
  }
}

REX_TEST_CASE("speaker channels known before launch", "[apu]") {
  Run({{"apu.driver", "fake"}},
      [](rex::apu::IAudioSystem& audio) { CHECK(audio.GetOutputChannels() == 6); });
  g_device.Reset();
  g_device.stereo_only = true;
  AudioApp app({{"apu.driver", "fake"}});
  app.body = [](rex::apu::IAudioSystem& audio) { CHECK(audio.GetOutputChannels() == 2); };
  REQUIRE(app.Start());
  app.Finish();
}

REX_TEST_CASE("API serves the audio system only while the app runs", "[apu]") {
  g_device.Reset();
  AudioApp app({{"apu.driver", "none"}});
  CHECK(REX_INTERFACE(rex::apu::IAudioSystem) == nullptr);
  REQUIRE(app.Start());
  CHECK(REX_INTERFACE(rex::apu::IAudioSystem) == &app.GetAudio());
  app.Finish();
  CHECK(REX_INTERFACE(rex::apu::IAudioSystem) == nullptr);
}

REX_TEST_CASE("API serves the new audio system after the module retires", "[apu]") {
  g_device.Reset();
  AudioApp app({{"apu.driver", "none"}});
  REQUIRE(app.Start());
  const rex::u64 generation = rex::detail::GetAppInterfaceGeneration();
  rex::apu::IAudioSystem* first = REX_INTERFACE(rex::apu::IAudioSystem);
  CHECK(first == &app.GetAudio());
  CHECK(REX_INTERFACE(rex::apu::IAudioSystem) == first);
  app.Finish();
  CHECK(app.probe.after_retire != nullptr);
  CHECK(app.probe.generation_at_disconnect > generation);
}

REX_TEST_CASE("the device gets exactly the samples it asks for", "[apu]") {
  Run({{"apu.driver", "fake"}, {"apu.follow_speed", "false"}}, [](rex::apu::IAudioSystem& audio) {
    auto stream = audio.OpenStream([] {});
    REQUIRE(stream);
    g_device.pull.SetPaused(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    (void)g_device.Take();
    g_device.pull.SetRequest(480);
    for (rex::u32 i = 0; i < 6; ++i) {
      REQUIRE(audio.Submit(*stream, Constant(0.1f * static_cast<rex::f32>(i + 1))));
    }
    g_device.pull.SetPaused(false);
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 4; }));
    const auto blocks = g_device.Take();
    std::vector<rex::f32> first;
    for (const Block& block : blocks) {
      CHECK(block.size() == static_cast<size_t>(480) * 6);
      for (rex::u32 n = 0; n < 480; ++n) {
        first.push_back(At(block, 6, 0, n));
      }
    }
    for (rex::u32 i = 0; i < 6; ++i) {
      for (rex::u32 n = 0; n < kPeriodFrames; ++n) {
        CHECK(Near(first[i * kPeriodFrames + n], 0.1f * static_cast<rex::f32>(i + 1), 1e-5f));
      }
    }
    CHECK(first[static_cast<size_t>(6) * kPeriodFrames] == 0.0f);
    audio.CloseStream(*stream);
  });
}

REX_TEST_CASE("streams are limited and queues are bounded", "[apu]") {
  Run({{"apu.driver", "none"}, {"apu.max_queued_frames", "4"}}, [](rex::apu::IAudioSystem& audio) {
    std::vector<rex::apu::AudioStreamID> streams;
    for (rex::u32 i = 0; i < rex::apu::IAudioSystem::kMaxStreams; ++i) {
      auto stream = audio.OpenStream([] {});
      REQUIRE(stream);
      streams.push_back(*stream);
    }
    CHECK_FALSE(audio.OpenStream([] {}));
    CHECK(audio.GetStats().open_streams == rex::apu::IAudioSystem::kMaxStreams);

    int refused = 0;
    for (int i = 0; i < 20; ++i) {
      if (!audio.Submit(streams[0], Constant(0.1f))) {
        ++refused;
      }
    }
    CHECK(refused > 0);

    audio.CloseStream(streams[0]);
    CHECK_FALSE(audio.Submit(streams[0], Constant(0.1f)));
    CHECK(audio.OpenStream([] {}));
    CHECK_FALSE(audio.Submit(rex::apu::AudioStreamID(99), Constant(0.1f)));
  });
}

REX_TEST_CASE("a closed stream gets no further callbacks", "[apu]") {
  Run({{"apu.driver", "none"}}, [](rex::apu::IAudioSystem& audio) {
    std::atomic<int> played{0};
    int after = 0;
    auto stream = audio.OpenStream([&played] { ++played; });
    REQUIRE(stream);
    {
      Feeder feeder(audio, *stream, Constant(0.1f));
      REQUIRE(WaitFor([&] { return played >= 3; }));
      audio.CloseStream(*stream);
      after = played;
    }
    CHECK(played == after);
  });
}

REX_TEST_CASE("the driver setting is frozen and the gain setting is not", "[apu]") {
  Run({{"apu.driver", "none"}}, [](rex::apu::IAudioSystem&) {
    CHECK(REX_SETTINGS().Find("apu.driver").value()->IsFrozen());
    CHECK_FALSE(REX_SETTINGS().Find("apu.gain").value()->IsFrozen());
  });
}

REX_TEST_CASE("host mix callback sums into planar and obeys mute, unfocused, gain, and limiter",
              "[apu]") {
  g_device.Reset();
  AudioApp app({{"apu.driver", "fake"}, {"apu.mute_unfocused", "true"}});
  app.windowed = true;
  static_cast<rex::test_ui::FakeUIData&>(rex::test_ui::g_ui) = rex::test_ui::FakeUIData{};
  REQUIRE(app.Start());
  rex::apu::IAudioSystem& audio = app.GetAudio();

  std::atomic<rex::f32> host_level{0.1f};
  audio.SetHostMixCallback([&host_level](std::span<rex::f32, rex::apu::kAudioFrameSamples> planar) {
    const rex::f32 level = host_level.load(std::memory_order_relaxed);
    for (rex::u32 n = 0; n < rex::apu::kAudioChannelSamples; ++n) {
      planar[n] += level;
      planar[rex::apu::kAudioChannelSamples + n] += level;
    }
    return true;
  });

  // Sums into guest stream planar samples.
  {
    auto stream = audio.OpenStream([] {});
    REQUIRE(stream);
    Feeder feeder(audio, *stream, Constant(0.2f));
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 20; }));
    const auto blocks = g_device.Take();
    bool found = false;
    for (size_t i = blocks.size() / 2; i < blocks.size(); ++i) {
      if (Peak(blocks[i], 6, 0) > 0.25f) {
        CHECK(Near(At(blocks[i], 6, 0, 100), 0.3f, 1e-4f));
        CHECK(Near(At(blocks[i], 6, 1, 100), 0.3f, 1e-4f));
        CHECK(Near(At(blocks[i], 6, 2, 100), 0.2f, 1e-4f));
        found = true;
        break;
      }
    }
    CHECK(found);
    audio.CloseStream(*stream);
  }

  // Host-only gain, mute, unfocused mute, and limiter (no empty guest stream open).
  host_level = 0.4f;
  REQUIRE(audio.GetSettings().gain.Set(0.5));
  (void)g_device.Take();
  REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 10; }));
  {
    const auto blocks = g_device.Take();
    CHECK(Near(At(blocks.back(), 6, 0, 100), 0.2f, 1e-4f));
    CHECK(Near(At(blocks.back(), 6, 1, 100), 0.2f, 1e-4f));
    CHECK(Near(At(blocks.back(), 6, 2, 100), 0.0f, 1e-6f));
  }

  // Obeys mute.
  REQUIRE(audio.GetSettings().mute.Set(true));
  (void)g_device.Take();
  REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 10; }));
  CHECK(Peak(g_device.Take().back(), 6, 0) == 0.0f);
  REQUIRE(audio.GetSettings().mute.Set(false));
  (void)g_device.Take();
  REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 10; }));
  CHECK(Near(Peak(g_device.Take().back(), 6, 0), 0.2f, 1e-4f));

  // Obeys unfocused mute.
  rex::test_ui::DeliverFocus(false);
  app.Pump();
  (void)g_device.Take();
  REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 10; }));
  CHECK(Peak(g_device.Take().back(), 6, 0) == 0.0f);
  rex::test_ui::DeliverFocus(true);
  app.Pump();
  (void)g_device.Take();
  REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 10; }));
  CHECK(Near(Peak(g_device.Take().back(), 6, 0), 0.2f, 1e-4f));

  // Obeys limiter.
  host_level = 0.8f;
  REQUIRE(audio.GetSettings().gain.Set(2.0));
  REQUIRE(audio.GetSettings().limiter.Set(true));
  (void)g_device.Take();
  REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 15; }));
  {
    const auto blocks = g_device.Take();
    bool saw_audible = false;
    for (size_t i = blocks.size() / 2; i < blocks.size(); ++i) {
      for (rex::f32 sample : blocks[i]) {
        REQUIRE(std::isfinite(sample));
      }
      const rex::f32 peak = Peak(blocks[i], 6, 0);
      CHECK(peak <= 0.99f);
      saw_audible = saw_audible || peak > 0.5f;
    }
    CHECK(saw_audible);
  }

  audio.SetHostMixCallback(nullptr);
  app.Finish();
}

REX_TEST_CASE("host mix callback does not alter guest queue_depth or speed_follower", "[apu]") {
  Run({{"apu.driver", "fake"}}, [](rex::apu::IAudioSystem& audio) {
    auto* control = REX_INTERFACE(rex::netplay::IAudioTitleControl);
    REQUIRE(control != nullptr);
    control->SetLockstepActive(true);

    std::atomic<int> host_calls{0};
    audio.SetHostMixCallback(
        [&host_calls](std::span<rex::f32, rex::apu::kAudioFrameSamples> planar) {
          for (rex::u32 n = 0; n < rex::apu::kAudioChannelSamples; ++n) {
            planar[n] += 0.25f;
          }
          host_calls.fetch_add(1, std::memory_order_relaxed);
          return true;
        });

    auto stream = audio.OpenStream([] {});
    REQUIRE(stream);
    REQUIRE(WaitFor([&] { return host_calls.load(std::memory_order_relaxed) >= 15; }));

    rex::u64 silence_fills = 0;
    rex::u32 queue_depth = 99;
    control->GetOutputStats(&silence_fills, &queue_depth);
    CHECK(queue_depth == 0);
    CHECK(silence_fills > 0);

    rex::netplay::AudioSpeedStats speed{};
    control->GetSpeedStats(&speed);
    CHECK(speed.pops > 0);
    CHECK(speed.silence == speed.pops);
    CHECK(speed.depth_hist[0] == speed.pops);
    for (size_t i = 1; i < 65; ++i) {
      CHECK(speed.depth_hist[i] == 0);
    }
    CHECK(speed.follow_pops == 0);

    audio.SetHostMixCallback(nullptr);
    audio.CloseStream(*stream);
  });
}

REX_TEST_CASE("SetHostMixCallback(nullptr) waits for in-flight callback before returning",
              "[apu]") {
  Run({{"apu.driver", "none"}}, [](rex::apu::IAudioSystem& audio) {
    std::atomic<bool> entered{false};
    std::atomic<bool> release{false};
    std::atomic<bool> in_flight{false};
    std::atomic<bool> exited{false};
    std::atomic<int> calls{0};

    audio.SetHostMixCallback([&](std::span<rex::f32, rex::apu::kAudioFrameSamples> planar) {
      (void)planar;
      in_flight.store(true, std::memory_order_release);
      entered.store(true, std::memory_order_release);
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
      while (!release.load(std::memory_order_acquire) &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      calls.fetch_add(1, std::memory_order_relaxed);
      exited.store(true, std::memory_order_release);
      in_flight.store(false, std::memory_order_release);
      return false;
    });

    REQUIRE(WaitFor([&] { return entered.load(std::memory_order_acquire); }));

    std::atomic<bool> clear_returned{false};
    std::thread clearer([&] {
      audio.SetHostMixCallback(nullptr);
      clear_returned.store(true, std::memory_order_release);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    CHECK(in_flight.load(std::memory_order_acquire));
    CHECK_FALSE(clear_returned.load(std::memory_order_acquire));

    release.store(true, std::memory_order_release);
    clearer.join();

    CHECK(clear_returned.load(std::memory_order_acquire));
    CHECK(exited.load(std::memory_order_acquire));
    CHECK_FALSE(in_flight.load(std::memory_order_acquire));

    const int calls_after_clear = calls.load(std::memory_order_relaxed);
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    CHECK(calls.load(std::memory_order_relaxed) == calls_after_clear);
  });
}

REX_TEST_CASE(
    "host mix callback stays audible when guest stream is open and empty with follow_speed",
    "[apu]") {
  Run({{"apu.driver", "fake"}, {"apu.follow_speed", "true"}}, [](rex::apu::IAudioSystem& audio) {
    auto* control = REX_INTERFACE(rex::netplay::IAudioTitleControl);
    REQUIRE(control != nullptr);
    REQUIRE(control->IsSpeedFollowEnabled());

    std::atomic<int> host_calls{0};
    audio.SetHostMixCallback(
        [&host_calls](std::span<rex::f32, rex::apu::kAudioFrameSamples> planar) {
          for (rex::u32 n = 0; n < rex::apu::kAudioChannelSamples; ++n) {
            planar[n] += 0.25f;
            planar[rex::apu::kAudioChannelSamples + n] += 0.25f;
          }
          host_calls.fetch_add(1, std::memory_order_relaxed);
          return true;
        });

    // Open a guest stream, play one frame so gap_fade enters kSound, then let the queue go empty.
    std::atomic<int> played{0};
    auto stream = audio.OpenStream([&played] { played.fetch_add(1, std::memory_order_relaxed); });
    REQUIRE(stream);
    REQUIRE(audio.Submit(*stream, Constant(0.1f)));
    REQUIRE(WaitFor([&] { return played.load(std::memory_order_relaxed) >= 1; }));

    const int calls_at_empty = host_calls.load(std::memory_order_relaxed);
    (void)g_device.Take();
    REQUIRE(WaitFor([&] { return host_calls.load(std::memory_order_relaxed) >= calls_at_empty + 15; }));
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 10; }));

    const auto blocks = g_device.Take();
    bool saw_host_mix = false;
    for (size_t i = blocks.size() / 2; i < blocks.size(); ++i) {
      CHECK(Near(At(blocks[i], 6, 0, 100), 0.25f, 1e-4f));
      CHECK(Near(At(blocks[i], 6, 1, 100), 0.25f, 1e-4f));
      CHECK(Near(At(blocks[i], 6, 2, 100), 0.0f, 1e-6f));
      saw_host_mix = true;
    }
    CHECK(saw_host_mix);

    rex::u64 silence_fills = 0;
    rex::u32 queue_depth = 99;
    control->GetOutputStats(&silence_fills, &queue_depth);
    CHECK(queue_depth == 0);
    CHECK(silence_fills > 0);

    rex::netplay::AudioSpeedStats speed{};
    control->GetSpeedStats(&speed);
    CHECK(speed.pops > 0);
    CHECK(speed.silence == silence_fills);
    CHECK(speed.silence == speed.pops - 1);
    CHECK(speed.depth_hist[0] == speed.pops);
    for (size_t i = 1; i < 65; ++i) {
      CHECK(speed.depth_hist[i] == 0);
    }
    CHECK(speed.follow_pops == 0);

    audio.SetHostMixCallback(nullptr);
    audio.CloseStream(*stream);
  });
}

REX_TEST_CASE(
    "host mix callback returning false keeps GapFade::OnSilence and true resets stale state",
    "[apu]") {
  Run({{"apu.driver", "fake"}, {"apu.follow_speed", "true"}}, [](rex::apu::IAudioSystem& audio) {
    auto* control = REX_INTERFACE(rex::netplay::IAudioTitleControl);
    REQUIRE(control != nullptr);
    REQUIRE(control->IsSpeedFollowEnabled());

    // mode 0: idle (always return false)
    // mode 1: arm on next guest frame, then switch to active host mix (return true) on silence
    // mode 2: stop mixing (return false)
    std::atomic<int> mode{0};
    std::atomic<bool> saw_guest_in_mode1{false};
    std::atomic<bool> switched_to_host{false};
    std::atomic<int> active_calls{0};
    std::atomic<int> idle_calls_after_host{0};
    audio.SetHostMixCallback(
        [&](std::span<rex::f32, rex::apu::kAudioFrameSamples> planar) {
          const int m = mode.load(std::memory_order_acquire);
          if (m == 1) {
            if (planar[0] > 0.0f) {
              saw_guest_in_mode1.store(true, std::memory_order_release);
              return false;
            }
            if (saw_guest_in_mode1.load(std::memory_order_acquire)) {
              switched_to_host.store(true, std::memory_order_release);
              for (rex::u32 n = 0; n < rex::apu::kAudioChannelSamples; ++n) {
                planar[n] += 0.25f;
                planar[rex::apu::kAudioChannelSamples + n] += 0.25f;
              }
              active_calls.fetch_add(1, std::memory_order_relaxed);
              return true;
            }
          } else if (m == 2) {
            idle_calls_after_host.fetch_add(1, std::memory_order_relaxed);
          }
          return false;
        });

    std::atomic<int> played{0};
    auto stream = audio.OpenStream([&played] { played.fetch_add(1, std::memory_order_relaxed); });
    REQUIRE(stream);

    // Phase 1: callback returns false -> GapFade::OnSilence still runs just like no callback.
    REQUIRE(audio.Submit(*stream, Constant(0.4f)));
    REQUIRE(WaitFor([&] { return played.load(std::memory_order_relaxed) >= 1; }));
    rex::u64 silence0 = 0;
    rex::u32 depth0 = 0;
    control->GetOutputStats(&silence0, &depth0);
    REQUIRE(WaitFor([&] {
      rex::u64 s = 0;
      rex::u32 d = 0;
      control->GetOutputStats(&s, &d);
      return s >= silence0 + 5;
    }));
    rex::netplay::AudioSpeedStats speed_phase1{};
    control->GetSpeedStats(&speed_phase1);
    CHECK(speed_phase1.fades_out >= 1);
    const auto phase1_blocks = g_device.Take();
    REQUIRE(!phase1_blocks.empty());
    CHECK(Peak(phase1_blocks.back(), 6, 0) == 0.0f);

    // Phase 2: guest enters kSound (last_ = 0.4f), then callback returns true on the very next
    // silent period -> host audio stays audible and GapFade::Reset() skips OnSilence.
    mode.store(1, std::memory_order_release);
    REQUIRE(audio.Submit(*stream, Constant(0.4f)));
    REQUIRE(WaitFor([&] { return switched_to_host.load(std::memory_order_acquire); }));
    (void)g_device.Take();
    REQUIRE(WaitFor([&] { return active_calls.load(std::memory_order_relaxed) >= 10; }));
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 8; }));
    const auto phase2_blocks = g_device.Take();
    for (size_t i = phase2_blocks.size() / 2; i < phase2_blocks.size(); ++i) {
      CHECK(Near(At(phase2_blocks[i], 6, 0, 100), 0.25f, 1e-4f));
      CHECK(Near(At(phase2_blocks[i], 6, 1, 100), 0.25f, 1e-4f));
    }
    rex::netplay::AudioSpeedStats speed_phase2{};
    control->GetSpeedStats(&speed_phase2);
    CHECK(speed_phase2.fades_out == speed_phase1.fades_out);

    // Phase 3: callback returns false again -> output returns to silence without emitting a stale
    // guest fade-out ramp (confirming GapFade::Reset() cleared kSound and last_).
    mode.store(2, std::memory_order_release);
    (void)g_device.Take();
    REQUIRE(WaitFor([&] { return idle_calls_after_host.load(std::memory_order_relaxed) >= 10; }));
    REQUIRE(WaitFor([&] { return g_device.GetBlockCount() >= 8; }));
    const auto phase3_blocks = g_device.Take();
    CHECK(Peak(phase3_blocks.back(), 6, 0) == 0.0f);
    rex::netplay::AudioSpeedStats speed_phase3{};
    control->GetSpeedStats(&speed_phase3);
    CHECK(speed_phase3.fades_out == speed_phase2.fades_out);

    audio.SetHostMixCallback(nullptr);
    audio.CloseStream(*stream);
  });
}
