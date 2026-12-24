/**
 * @file        tests/unit/hid/input_system_test.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include "input_harness.h"
#include "../ui/ui_harness.h"

#include <chrono>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <rex/input_keys.h>
#include <rex/hid/binding.h>
#include <rex/hid/pad_calibration.h>
#include <rex/logging/logger.h>
#include <rex/netplay/hid_control.h>

using namespace rex::test_input;

namespace {

constexpr rex::hid::KeystrokeSource kAllSources =
    rex::hid::KeystrokeSource::kPad | rex::hid::KeystrokeSource::kKeyboard;

class WarningSink final : public rex::log::ILogSink {
 public:
  void Write(const rex::log::Message& message) override {
    std::lock_guard lock(mutex_);
    lines_.emplace_back(message.text);
  }

  void Flush() override {}

  std::vector<std::string> Take() {
    std::lock_guard lock(mutex_);
    return std::exchange(lines_, {});
  }

 private:
  std::mutex mutex_;
  std::vector<std::string> lines_;
};

using rex::test_ui::DeliverKey;
constexpr auto kKeyDown = rex::InputEvent::Type::kKeyDown;
constexpr auto kKeyUp = rex::InputEvent::Type::kKeyUp;

u16 ReadButtons(rex::hid::IInputSystem& input, u32 user = 0) {
  auto reading = input.GetState(user);
  REQUIRE(reading.has_value());
  return reading->state.buttons;
}

/**
 * The buttons of the read after `between`. A tap only counts for a game that reads often, so a try
 * the PC held up for longer than that is made again.
 */
u16 ReadAfter(rex::hid::IInputSystem& input, const std::function<void()>& between) {
  using Clock = std::chrono::steady_clock;
  for (int attempt = 0; attempt < 20; ++attempt) {
    ReadButtons(input);
    const auto start = Clock::now();
    ReadButtons(input);
    between();
    const u16 buttons = ReadButtons(input);
    if (Clock::now() - start < std::chrono::milliseconds(200)) {
      return buttons;
    }
  }
  FAIL("the reads never came close enough together");
  return 0;
}

}  // namespace

REX_TEST_CASE("missing input driver keeps the others", "[hid]") {
  Run("nosuch,fake_a,fake_b", [](rex::hid::IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(rex::hid::kPadA);
    g_fake[1].devices = {MakePad(7, 1)};
    g_fake[1].states[7] = Buttons(rex::hid::kPadB);
    auto first = input.GetState(0);
    REQUIRE(first.has_value());
    CHECK(first->state.buttons == rex::hid::kPadA);
    auto second = input.GetState(1);
    REQUIRE(second.has_value());
    CHECK(second->state.buttons == rex::hid::kPadB);
  });
}

REX_TEST_CASE("one pad seen by two drivers appears once", "[hid]") {
  Run("fake_a,fake_b", [](rex::hid::IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(rex::hid::kPadA);
    g_fake[1].devices = {MakePad(7, 0)};
    g_fake[1].states[7] = Buttons(rex::hid::kPadB);
    auto first = input.GetState(0);
    REQUIRE(first.has_value());
    CHECK(first->state.buttons == rex::hid::kPadA);
    CHECK_FALSE(input.GetState(1).has_value());
    CHECK(input.GetState(1).error().category == rex::ErrorCategory::kNotFound);
  });
}

REX_TEST_CASE("a pad of the driver listed first wins", "[hid]") {
  Run("fake_b,fake_a", [](rex::hid::IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(rex::hid::kPadA);
    g_fake[1].devices = {MakePad(7, 0)};
    g_fake[1].states[7] = Buttons(rex::hid::kPadB);
    auto reading = input.GetState(0);
    REQUIRE(reading.has_value());
    CHECK(reading->state.buttons == rex::hid::kPadB);
  });
}

REX_TEST_CASE("two pads with ids reversed against the slots keep their users", "[hid]") {
  Run("fake_a,fake_b", [](rex::hid::IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 1), MakePad(2, 0)};
    g_fake[0].states[1] = Buttons(rex::hid::kPadB);
    g_fake[0].states[2] = Buttons(rex::hid::kPadA);
    g_fake[1].devices = {MakePad(5, 0), MakePad(6, 1)};
    g_fake[1].states[5] = Buttons(rex::hid::kPadX);
    g_fake[1].states[6] = Buttons(rex::hid::kPadY);
    auto user0 = input.GetState(0);
    auto user1 = input.GetState(1);
    REQUIRE(user0.has_value());
    REQUIRE(user1.has_value());
    CHECK(user0->state.buttons == rex::hid::kPadA);
    CHECK(user1->state.buttons == rex::hid::kPadB);
    CHECK_FALSE(input.GetState(2).has_value());
  });
}

REX_TEST_CASE("guide masked when off", "[hid]") {
  Run("fake_a", [](rex::hid::IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(rex::hid::kPadGuide | rex::hid::kPadA);
    auto masked = input.GetState(0);
    REQUIRE(masked.has_value());
    CHECK(masked->state.buttons == rex::hid::kPadA);
    auto caps = input.GetCapabilities(0);
    REQUIRE(caps.has_value());
    CHECK((caps->supported.buttons & rex::hid::kPadGuide) == 0);

    REQUIRE(input.GetSettings().guide_button.Set(true));
    auto shown = input.GetState(0);
    REQUIRE(shown.has_value());
    CHECK(shown->state.buttons == (rex::hid::kPadGuide | rex::hid::kPadA));
    CHECK((input.GetCapabilities(0)->supported.buttons & rex::hid::kPadGuide) != 0);
  });
}

REX_TEST_CASE("keystrokes respect the UI block", "[hid]") {
  Run("fake_a", [](rex::hid::IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(0);
    CHECK_FALSE(input.GetKeystroke(0, kAllSources).has_value());

    input.AcquireUIBlock();
    g_fake[0].states[1] = Buttons(rex::hid::kPadA);
    CHECK_FALSE(input.GetKeystroke(0, kAllSources).has_value());
    CHECK(input.GetState(0)->state.buttons == 0);

    input.ReleaseUIBlock();
    CHECK_FALSE(input.GetKeystroke(0, kAllSources).has_value());
    CHECK(input.GetState(0)->state.buttons == 0);

    g_fake[0].states[1] = Buttons(0);
    CHECK_FALSE(input.GetKeystroke(0, kAllSources).has_value());
    g_fake[0].states[1] = Buttons(rex::hid::kPadA);
    auto pressed = input.GetKeystroke(0, kAllSources);
    REQUIRE(pressed.has_value());
    CHECK((pressed->flags & 0x0001) != 0);
    CHECK(pressed->user == 0);
  });
}

REX_TEST_CASE("any user takes a keystroke from the user that has one", "[hid]") {
  Run("fake_a", [](rex::hid::IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0), MakePad(2, 1), MakePad(3, 2)};
    g_fake[0].states[1] = Buttons(0);
    g_fake[0].states[2] = Buttons(0);
    g_fake[0].states[3] = Buttons(rex::hid::kPadStart);
    auto stroke = input.GetKeystroke(rex::hid::IInputSystem::kAnyUser, kAllSources);
    REQUIRE(stroke.has_value());
    CHECK(stroke->user == 2);
  });
}

REX_TEST_CASE("packet never goes back", "[hid]") {
  Run("fake_a,fake_b", [](rex::hid::IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, -1)};
    g_fake[0].states[1] = Buttons(rex::hid::kPadA);
    g_fake[1].devices = {MakePad(7, -1)};
    g_fake[1].states[7] = Buttons(rex::hid::kPadA);
    const u32 first = input.GetState(0)->packet;
    CHECK(input.GetState(0)->packet == first);

    g_fake[0].devices.clear();
    g_fake[0].states.clear();
    g_fake[0].revision++;
    const u32 second = input.GetState(0)->packet;
    CHECK(second > first);

    g_fake[0].devices = {MakePad(1, -1)};
    g_fake[0].states[1] = Buttons(rex::hid::kPadA);
    g_fake[0].revision++;
    g_fake[1].devices.clear();
    g_fake[1].states.clear();
    g_fake[1].revision++;
    CHECK(input.GetState(0)->packet > second);
  });
}

REX_TEST_CASE("unplug sends one disconnect", "[hid]") {
  Run("fake_a", [](rex::hid::IInputSystem& input) {
    std::vector<std::pair<u32, bool>> events;
    auto watch = input.OnConnectionChange(
        [&](u32 user, bool connected) { events.emplace_back(user, connected); });
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(0);
    REQUIRE(input.GetState(0).has_value());
    REQUIRE(events.size() == 1);
    CHECK(events[0] == std::pair<u32, bool>{0, true});

    g_fake[0].devices.clear();
    g_fake[0].states.clear();
    g_fake[0].revision++;
    REQUIRE(input.GetState(0).has_value());
    REQUIRE(input.GetState(0).has_value());
    REQUIRE(events.size() == 2);
    CHECK(events[1] == std::pair<u32, bool>{0, false});
  });
}

REX_TEST_CASE("idle pad answers user 0", "[hid]") {
  Run("none", [](rex::hid::IInputSystem& input) {
    auto reading = input.GetState(0);
    REQUIRE(reading.has_value());
    CHECK(reading->state.buttons == 0);
    CHECK(reading->state.thumb_lx == 0);
    CHECK_FALSE(input.GetState(1).has_value());
    CHECK_FALSE(input.GetPadInfo(0).has_value());
    CHECK(input.GetCapabilities(0).has_value());
    CHECK(input.SetVibration(0, {}).has_value());
  });
}

REX_TEST_CASE("connection callback holds no lock", "[hid]") {
  Run("fake_a", [](rex::hid::IInputSystem& input) {
    bool answered = false;
    auto watch = input.OnConnectionChange([&](u32 user, bool) {
      [[maybe_unused]] auto polled = input.GetState(user);
      answered = true;
    });
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(0);
    REQUIRE(input.GetState(0).has_value());
    CHECK(answered);
  });
}

REX_TEST_CASE("a destroyed watch gets no more calls", "[hid]") {
  Run("fake_a", [](rex::hid::IInputSystem& input) {
    int calls = 0;
    {
      auto watch = input.OnConnectionChange([&](u32, bool) { ++calls; });
    }
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(0);
    REQUIRE(input.GetState(0).has_value());
    CHECK(calls == 0);
  });
}

REX_TEST_CASE("vibration follows the setting", "[hid]") {
  Run("fake_a", [](rex::hid::IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(0);
    rex::hid::PadVibration motors;
    motors.left_motor = 100;
    motors.right_motor = 200;
    REQUIRE(input.SetVibration(0, motors).has_value());
    REQUIRE(g_fake[0].vibrations.size() == 1);
    CHECK(g_fake[0].vibrations[0].left_motor == 100);

    REQUIRE(input.GetSettings().vibration.Set(false));
    REQUIRE(input.SetVibration(0, motors).has_value());
    CHECK(g_fake[0].vibrations.back().left_motor == 0);
  });
}

REX_TEST_CASE("API serves the input system only while the app runs", "[hid]") {
  g_fake = {};
  InputApp app("none");
  CHECK(REX_INTERFACE(rex::hid::IInputSystem) == nullptr);
  REQUIRE(app.Start());
  CHECK(REX_INTERFACE(rex::hid::IInputSystem) == &app.GetInput());
  app.Finish();
  CHECK(REX_INTERFACE(rex::hid::IInputSystem) == nullptr);
}

REX_TEST_CASE("keyboard and mouse feed a pad when enabled", "[hid]") {
  rex::test_ui::UIApp app;
  app.input_drivers = "none";
  REQUIRE(app.Start());
  rex::hid::IInputSystem& input = app.GetInput();
  REQUIRE(input.GetSettings().mnk_mode.Set(true));
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyDown, rex::VirtualKey::kW);
  app.Pump();
  CHECK(input.IsKeyDown(rex::VirtualKey::kW));
  auto reading = input.GetState(0);
  REQUIRE(reading.has_value());
  CHECK(reading->state.thumb_ly == INT16_MAX);

  rex::test_ui::DeliverFocus(false);
  app.Pump();
  CHECK_FALSE(input.IsKeyDown(rex::VirtualKey::kW));
  CHECK(input.GetState(0)->state.thumb_ly == 0);
  app.Shutdown();
}

REX_TEST_CASE("an unfocused window keeps the controller and drops the keyboard", "[hid]") {
  rex::test_ui::UIApp app;
  app.input_drivers = "fake_a";
  REQUIRE(app.Start());
  rex::hid::IInputSystem& input = app.GetInput();
  g_fake[0].devices = {MakePad(1, 0)};
  g_fake[0].states[1] = Buttons(rex::hid::kPadA);
  CHECK(input.GetState(0)->state.buttons == rex::hid::kPadA);
  rex::test_ui::DeliverFocus(false);
  app.Pump();
  CHECK(input.GetState(0)->state.buttons == rex::hid::kPadA);
  app.Shutdown();
}

REX_TEST_CASE("an overlay that asks for exclusive input blocks the pad before any event", "[hid]") {
  rex::test_ui::UIApp app;
  app.input_drivers = "fake_a";
  REQUIRE(app.Start());
  g_fake[0].devices = {MakePad(1, 0)};
  g_fake[0].states[1] = Buttons(rex::hid::kPadA);
  rex::hid::IInputSystem& input = app.GetInput();
  CHECK(input.GetState(0)->state.buttons == rex::hid::kPadA);
  app.GetUI().ShowOverlay("console", true);
  CHECK(input.GetState(0)->state.buttons == 0);
  app.GetUI().ShowOverlay("console", false);
  CHECK(input.GetState(0)->state.buttons == 0);
  g_fake[0].states[1] = Buttons(0);
  CHECK(input.GetState(0)->state.buttons == 0);
  g_fake[0].states[1] = Buttons(rex::hid::kPadA);
  CHECK(input.GetState(0)->state.buttons == rex::hid::kPadA);
  app.Shutdown();
}

REX_TEST_CASE("a passive overlay leaves the pad to the title", "[hid]") {
  rex::test_ui::UIApp app;
  app.input_drivers = "fake_a";
  REQUIRE(app.Start());
  g_fake[0].devices = {MakePad(1, 0)};
  g_fake[0].states[1] = Buttons(rex::hid::kPadA);
  rex::hid::IInputSystem& input = app.GetInput();
  app.GetUI().ShowOverlay("debug", true);
  CHECK(input.GetState(0)->state.buttons == rex::hid::kPadA);
  app.GetUI().ShowOverlay("debug", false);
  app.Shutdown();
}

REX_TEST_CASE("dropping the guard removes the pointer mode listener", "[hid]") {
  rex::test_ui::UIApp app;
  app.input_drivers = "none";
  REQUIRE(app.Start());
  rex::hid::IInputSystem& input = app.GetInput();
  int calls = 0;
  {
    auto listener_guard = input.SetPointerModeListener([&] { ++calls; });
    input.SetPointerMode(rex::PointerMode::kLocked);
    CHECK(calls == 1);
  }
  input.SetPointerMode(rex::PointerMode::kFree);
  CHECK(calls == 1);
  app.Shutdown();
}

REX_TEST_CASE("the pointer mode to apply is free while the UI block is held", "[hid]") {
  rex::test_ui::UIApp app;
  app.input_drivers = "none";
  REQUIRE(app.Start());
  rex::hid::IInputSystem& input = app.GetInput();
  input.SetPointerMode(rex::PointerMode::kLocked);
  REQUIRE(input.GetPointerModeToApply() == rex::PointerMode::kLocked);
  int calls = 0;
  auto listener_guard = input.SetPointerModeListener([&] { ++calls; });
  input.AcquireUIBlock();
  CHECK(calls == 1);
  CHECK(input.GetPointerModeToApply() == rex::PointerMode::kFree);
  input.ReleaseUIBlock();
  CHECK(calls == 2);
  CHECK(input.GetPointerModeToApply() == rex::PointerMode::kLocked);
  listener_guard.Reset();
  app.Shutdown();
}

REX_TEST_CASE("an old guard does not clear a newer pointer mode listener", "[hid]") {
  rex::test_ui::UIApp app;
  app.input_drivers = "none";
  REQUIRE(app.Start());
  rex::hid::IInputSystem& input = app.GetInput();
  int first_calls = 0;
  int second_calls = 0;
  auto first = input.SetPointerModeListener([&] { ++first_calls; });
  auto second = input.SetPointerModeListener([&] { ++second_calls; });
  first.Reset();
  input.SetPointerMode(rex::PointerMode::kLocked);
  CHECK(first_calls == 0);
  CHECK(second_calls == 1);
  second.Reset();
  app.Shutdown();
}

REX_TEST_CASE("a bad key binding warns and keeps the previous keys", "[hid][keybind]") {
  rex::test_ui::UIApp app;
  app.input_drivers = "none";
  REQUIRE(app.Start());
  rex::hid::IInputSystem& input = app.GetInput();
  WarningSink sink;
  auto sink_guard = REX_LOGGER().AddSink(sink);
  REQUIRE(input.GetSettings().mnk_mode.Set(true));
  REQUIRE(REX_SETTINGS().SetText(rex::SettingLayer::kTitle, "hid.keybind_lstick_up",
                                 "Space,NoSuchKey"));
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyDown, rex::VirtualKey::kW);
  app.Pump();
  REX_LOGGER().Flush();
  sink_guard.Reset();

  const std::vector<std::string> lines = sink.Take();
  size_t warned = 0;
  for (const std::string& line : lines) {
    if (line.find("keybind_lstick_up") != std::string::npos &&
        line.find("NoSuchKey") != std::string::npos) {
      ++warned;
    }
  }
  CHECK(warned == 1);
  auto reading = input.GetState(0);
  REQUIRE(reading.has_value());
  CHECK(reading->state.thumb_ly == INT16_MAX);
  app.Shutdown();
}

REX_TEST_CASE("a key binding written at run time moves the pad stick", "[hid][keybind]") {
  rex::test_ui::UIApp app;
  app.input_drivers = "none";
  REQUIRE(app.Start());
  rex::hid::IInputSystem& input = app.GetInput();
  REQUIRE(input.GetSettings().mnk_mode.Set(true));
  REQUIRE(REX_SETTINGS().SetText(rex::SettingLayer::kTitle, "hid.keybind_lstick_up", "Shift+G"));
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyDown, rex::VirtualKey::kW);
  app.Pump();
  CHECK(input.GetState(0)->state.thumb_ly == 0);
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyDown, rex::VirtualKey::kShift);
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyDown, rex::VirtualKey::kG);
  app.Pump();
  CHECK(input.GetState(0)->state.thumb_ly == INT16_MAX);
  app.Shutdown();
}

REX_TEST_CASE("a pad keystroke stays queued while only the keyboard is asked for", "[hid]") {
  Run("fake_a", [](rex::hid::IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0), MakePad(2, 1), MakePad(3, 2)};
    g_fake[0].states[1] = Buttons(0);
    g_fake[0].states[2] = Buttons(0);
    g_fake[0].states[3] = Buttons(rex::hid::kPadStart);
    CHECK_FALSE(
        input.GetKeystroke(rex::hid::IInputSystem::kAnyUser, rex::hid::KeystrokeSource::kKeyboard)
            .has_value());
    auto stroke =
        input.GetKeystroke(rex::hid::IInputSystem::kAnyUser, rex::hid::KeystrokeSource::kPad);
    REQUIRE(stroke.has_value());
    CHECK(stroke->user == 2);
  });
}

REX_TEST_CASE("a keyboard keystroke stays queued while only the pad is asked for", "[hid]") {
  rex::test_ui::UIApp app;
  app.input_drivers = "none";
  REQUIRE(app.Start());
  rex::hid::IInputSystem& input = app.GetInput();
  REQUIRE(input.GetSettings().mnk_passthrough.Set(true));
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyDown, rex::VirtualKey::kW);
  app.Pump();
  CHECK_FALSE(input.GetKeystroke(0, rex::hid::KeystrokeSource::kPad).has_value());
  auto stroke = input.GetKeystroke(0, rex::hid::KeystrokeSource::kKeyboard);
  REQUIRE(stroke.has_value());
  CHECK(stroke->virtual_key != 0);
  CHECK_FALSE(input.GetKeystroke(0, kAllSources).has_value());
  app.Shutdown();
}

REX_TEST_CASE("a pad press between two reads is kept once", "[hid]") {
  Run("fake_a", [](rex::hid::IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(0);
    REQUIRE(input.TakePadPresses(0).has_value());

    g_fake[0].presses[1] = rex::hid::kPadA;
    auto pressed = input.TakePadPresses(0);
    REQUIRE(pressed.has_value());
    CHECK(*pressed == rex::hid::kPadA);
    CHECK(*input.TakePadPresses(0) == 0);
    CHECK_FALSE(input.TakePadPresses(1).has_value());
  });
}

REX_TEST_CASE("a held pad button is one press", "[hid]") {
  Run("fake_a", [](rex::hid::IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(0);
    REQUIRE(input.TakePadPresses(0).has_value());

    g_fake[0].states[1] = Buttons(rex::hid::kPadB);
    CHECK(*input.TakePadPresses(0) == rex::hid::kPadB);
    CHECK(*input.TakePadPresses(0) == 0);
    REQUIRE(input.GetState(0).has_value());
    CHECK(*input.TakePadPresses(0) == 0);

    g_fake[0].states[1] = Buttons(0);
    CHECK(*input.TakePadPresses(0) == 0);
    g_fake[0].states[1] = Buttons(rex::hid::kPadB);
    CHECK(*input.TakePadPresses(0) == rex::hid::kPadB);
  });
}

REX_TEST_CASE("a press seen by a state read is still taken", "[hid]") {
  Run("fake_a", [](rex::hid::IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(0);
    REQUIRE(input.GetState(0).has_value());
    g_fake[0].states[1] = Buttons(rex::hid::kPadX);
    REQUIRE(input.GetState(0).has_value());
    g_fake[0].states[1] = Buttons(0);
    REQUIRE(input.GetState(0).has_value());
    CHECK(*input.TakePadPresses(0) == rex::hid::kPadX);
  });
}

REX_TEST_CASE("pad presses are dropped while a UI block is held", "[hid]") {
  Run("fake_a", [](rex::hid::IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(0);
    REQUIRE(input.TakePadPresses(0).has_value());

    input.AcquireUIBlock();
    g_fake[0].presses[1] = rex::hid::kPadA;
    CHECK(*input.TakePadPresses(0) == 0);
    g_fake[0].states[1] = Buttons(rex::hid::kPadB);
    CHECK(*input.TakePadPresses(0) == 0);

    input.ReleaseUIBlock();
    CHECK(*input.TakePadPresses(0) == 0);
    g_fake[0].presses[1] = rex::hid::kPadY;
    CHECK(*input.TakePadPresses(0) == rex::hid::kPadY);
  });
}

REX_TEST_CASE("pad presses mask guide when off", "[hid]") {
  Run("fake_a", [](rex::hid::IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(0);
    g_fake[0].presses[1] = rex::hid::kPadGuide | rex::hid::kPadA;
    CHECK(*input.TakePadPresses(0) == rex::hid::kPadA);
    REQUIRE(input.GetSettings().guide_button.Set(true));
    g_fake[0].presses[1] = rex::hid::kPadGuide;
    CHECK(*input.TakePadPresses(0) == rex::hid::kPadGuide);
  });
}

REX_TEST_CASE("shared pads send every pad press to user 0", "[hid]") {
  Run(
      "fake_a",
      [](rex::hid::IInputSystem& input) {
        g_fake[0].devices = {MakePad(1, 0), MakePad(2, 1)};
        g_fake[0].states[1] = Buttons(0);
        g_fake[0].states[2] = Buttons(0);
        g_fake[0].presses[2] = rex::hid::kPadStart;
        CHECK(*input.TakePadPresses(0) == rex::hid::kPadStart);
        CHECK_FALSE(input.TakePadPresses(1).has_value());
      },
      true);
}

REX_TEST_CASE("a keyboard tap between two reads is a pad press", "[hid]") {
  rex::test_ui::UIApp app;
  app.input_drivers = "none";
  REQUIRE(app.Start());
  rex::hid::IInputSystem& input = app.GetInput();
  REQUIRE(input.GetSettings().mnk_mode.Set(true));
  REQUIRE(input.TakePadPresses(0).has_value());

  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyDown, rex::VirtualKey::kSpace);
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyUp, rex::VirtualKey::kSpace);
  app.Pump();
  CHECK(*input.TakePadPresses(0) == rex::hid::kPadA);
  CHECK(*input.TakePadPresses(0) == 0);
  app.Shutdown();
}

REX_TEST_CASE("opposite D-pad directions cancel before the title reads them", "[hid]") {
  using namespace rex::hid;
  Run("fake_a", [](IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    const std::vector<std::pair<int, int>> cases = {
        {kPadDPadLeft | kPadDPadRight, 0},
        {kPadDPadUp | kPadDPadDown, 0},
        {kPadDPadLeft | kPadDPadRight | kPadDPadUp, kPadDPadUp},
        {kPadDPadUp | kPadDPadDown | kPadDPadRight, kPadDPadRight},
        {kPadDPadLeft | kPadDPadUp, kPadDPadLeft | kPadDPadUp},
        {kPadDPadRight | kPadDPadDown, kPadDPadRight | kPadDPadDown},
        {0xF3FF, 0xF3F0},
    };
    for (const auto& [held, read] : cases) {
      CAPTURE(held, read);
      g_fake[0].states[1] = Buttons(static_cast<u16>(held));
      g_fake[0].states[1].thumb_lx = 12000;
      g_fake[0].states[1].left_trigger = 200;
      auto reading = input.GetState(0);
      REQUIRE(reading.has_value());
      CHECK(reading->state.buttons == read);
      CHECK(reading->state.thumb_lx == 12000);
      CHECK(reading->state.left_trigger == 200);
    }

    auto* control = REX_INTERFACE(rex::netplay::IHidTitleControl);
    REQUIRE(control != nullptr);
    g_fake[0].states[1] = Buttons(kPadDPadLeft);
    control->SetTestButtons(kPadDPadRight | kPadY);
    CHECK(ReadButtons(input) == kPadY);
    control->SetTestButtons(0);
  });
}

REX_TEST_CASE("opposite D-pad directions from two pads and from a remap cancel", "[hid]") {
  using namespace rex::hid;
  Run(
      "fake_a",
      [](IInputSystem& input) {
        g_fake[0].devices = {MakePad(1, 0), MakePad(2, 1)};
        g_fake[0].states[1] = Buttons(kPadDPadLeft | kPadA);
        g_fake[0].states[2] = Buttons(kPadDPadRight | kPadB);
        CHECK(ReadButtons(input) == (kPadA | kPadB));
        // One side let go: the other is there in the same read.
        g_fake[0].states[1] = Buttons(0);
        CHECK(ReadButtons(input) == (kPadDPadRight | kPadB));
        // Both held on one pad and one of them on the other too: still a pair.
        g_fake[0].states[1] = Buttons(kPadDPadLeft);
        g_fake[0].states[2] = Buttons(kPadDPadLeft | kPadDPadRight);
        CHECK(ReadButtons(input) == 0);

        REQUIRE(input.GetSettings().pad_remap_p1.Set(std::string("DLeft=X")));
        g_fake[0].states[2] = Buttons(kPadDPadRight | kPadX);
        CHECK(ReadButtons(input) == kPadX);
      },
      true);
}

REX_TEST_CASE("opposite D-pad directions on the keyboard cancel for state and keystrokes",
              "[hid]") {
  using namespace rex::hid;
  rex::test_ui::UIApp app;
  app.input_drivers = "none";
  REQUIRE(app.Start());
  IInputSystem& input = app.GetInput();
  REQUIRE(input.GetSettings().mnk_mode.Set(true));
  REQUIRE(REX_SETTINGS().SetText(rex::SettingLayer::kTitle, "hid.keybind_dpad_left", "J"));
  REQUIRE(REX_SETTINGS().SetText(rex::SettingLayer::kTitle, "hid.keybind_dpad_right", "H"));
  DeliverKey(kKeyDown, rex::VirtualKey::kJ);
  app.Pump();
  CHECK(ReadButtons(input) == kPadDPadLeft);
  DeliverKey(kKeyDown, rex::VirtualKey::kH);
  app.Pump();
  CHECK(ReadButtons(input) == 0);
  CHECK_FALSE(input.GetKeystroke(0, KeystrokeSource::kPad).has_value());
  DeliverKey(kKeyUp, rex::VirtualKey::kJ);
  app.Pump();
  CHECK(ReadButtons(input) == kPadDPadRight);
  app.Shutdown();
}

REX_TEST_CASE("a button let go behind an overlay is still held back with its opposite down",
              "[hid]") {
  using namespace rex::hid;
  Run("fake_a", [](IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    input.AcquireUIBlock();
    g_fake[0].states[1] = Buttons(kPadDPadLeft | kPadDPadRight);
    CHECK(ReadButtons(input) == 0);
    input.ReleaseUIBlock();
    // Both were down when the overlay closed, so neither reaches the title before it is let go.
    g_fake[0].states[1] = Buttons(kPadDPadLeft);
    CHECK(ReadButtons(input) == 0);
    g_fake[0].states[1] = Buttons(kPadDPadLeft | kPadDPadRight);
    CHECK(ReadButtons(input) == kPadDPadRight);
  });
}

REX_TEST_CASE("a pad tap between two state reads is pressed for one read", "[hid][tap]") {
  using namespace rex::hid;
  Run("fake_a", [](IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(kPadX);
    CHECK(ReadAfter(input, [] { g_fake[0].presses[1] = kPadA | kPadB; }) ==
          (kPadA | kPadB | kPadX));
    CHECK(ReadButtons(input) == kPadX);
    CHECK(ReadButtons(input) == kPadX);
  });
}

REX_TEST_CASE("a tap of a pad that was unplugged is gone when a pad is plugged in", "[hid][tap]") {
  using namespace rex::hid;
  Run("fake_a", [](IInputSystem& input) {
    const auto plug = [&](std::vector<PadDevice> devices) {
      g_fake[0].devices = std::move(devices);
      g_fake[0].revision++;
      std::ignore = input.PeekState(0);
    };
    g_fake[0].states[1] = Buttons(0);
    plug({MakePad(1, 0)});
    const auto tap = [&] {
      g_fake[0].presses[1] = kPadA;
      std::ignore = input.PeekState(0);
    };
    CHECK(ReadAfter(input, tap) == kPadA);
    CHECK(ReadAfter(input, [&] {
            tap();
            plug({});
            plug({MakePad(1, 0)});
          }) == 0);
  });
}

REX_TEST_CASE("a keyboard tap between two state reads is pressed for one read", "[hid][tap]") {
  using namespace rex::hid;
  rex::test_ui::UIApp app;
  app.input_drivers = "none";
  REQUIRE(app.Start());
  IInputSystem& input = app.GetInput();
  REQUIRE(input.GetSettings().mnk_mode.Set(true));
  CHECK(ReadAfter(input, [&] {
          DeliverKey(kKeyDown, rex::VirtualKey::kSpace);
          DeliverKey(kKeyUp, rex::VirtualKey::kSpace);
          app.Pump();
        }) == kPadA);
  CHECK(ReadButtons(input) == 0);
  app.Shutdown();
}

REX_TEST_CASE("a press held across the read is not a second press", "[hid][tap]") {
  using namespace rex::hid;
  Run("fake_a", [](IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(0);
    CHECK(ReadAfter(input, [] {
            g_fake[0].presses[1] = kPadA;
            g_fake[0].states[1] = Buttons(kPadA);
          }) == kPadA);
    CHECK(ReadButtons(input) == kPadA);
    g_fake[0].states[1] = Buttons(0);
    CHECK(ReadButtons(input) == 0);
    CHECK(ReadButtons(input) == 0);
  });
}

REX_TEST_CASE("another reader does not use up the title's tap", "[hid][tap]") {
  using namespace rex::hid;
  Run("fake_a", [](IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(0);
    // An overlay reads on its own thread, and keystrokes, presses and raw reads are asked for.
    std::vector<u16> seen;
    CHECK(ReadAfter(input, [&] {
            std::thread([&] {
              seen.clear();
              seen.push_back(ReadButtons(input));
              g_fake[0].presses[1] = kPadA;
              seen.push_back(ReadButtons(input));
              seen.push_back(ReadButtons(input));
            }).join();
            (void)input.GetKeystroke(0, KeystrokeSource::kPad);
            CHECK(input.TakePadPresses(0) == kPadA);
            REQUIRE(REX_INTERFACE(rex::netplay::IHidTitleControl) != nullptr);
            (void)REX_INTERFACE(rex::netplay::IHidTitleControl)->GetRawPadState(0);
          }) == kPadA);
    CHECK(seen == std::vector<u16>{0, kPadA, 0});
    CHECK(ReadButtons(input) == 0);
  });
}

REX_TEST_CASE("a peek shows what is down and leaves the tap", "[hid][tap]") {
  using namespace rex::hid;
  Run("fake_a", [](IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(kPadX);
    CHECK(ReadAfter(input, [&] {
            g_fake[0].presses[1] = kPadA;
            auto peek = input.PeekState(0);
            REQUIRE(peek.has_value());
            CHECK(peek->state.buttons == kPadX);
          }) == (kPadA | kPadX));
    CHECK(ReadButtons(input) == kPadX);
  });
}

REX_TEST_CASE("a tap an overlay swallowed never reaches the title", "[hid][tap]") {
  using namespace rex::hid;
  Run("fake_a", [](IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(0);
    // Made behind the overlay, with and without a read by the title before it closes.
    CHECK(ReadAfter(input, [&] {
            input.AcquireUIBlock();
            g_fake[0].presses[1] = kPadA;
            input.ReleaseUIBlock();
          }) == 0);
    CHECK(ReadAfter(input, [&] {
            input.AcquireUIBlock();
            g_fake[0].presses[1] = kPadA;
            CHECK(ReadButtons(input) == 0);
            input.ReleaseUIBlock();
          }) == 0);
    // Made just before the overlay opened.
    CHECK(ReadAfter(input, [&] {
            g_fake[0].presses[1] = kPadA;
            CHECK(input.TakePadPresses(0) == kPadA);
            input.AcquireUIBlock();
            input.ReleaseUIBlock();
          }) == 0);
    // Made while the slot was held neutral.
    auto* control = REX_INTERFACE(rex::netplay::IHidTitleControl);
    REQUIRE(control != nullptr);
    CHECK(ReadAfter(input, [&] {
            control->SetUserNeutralHold(0, true);
            g_fake[0].presses[1] = kPadA;
            control->SetUserNeutralHold(0, false);
          }) == 0);
    // A hold that is said again without a change takes nothing.
    CHECK(ReadAfter(input, [&] {
            g_fake[0].presses[1] = kPadA;
            control->SetUserNeutralHold(0, false);
          }) == kPadA);
  });
}

REX_TEST_CASE("a tap from before the window lost focus never reaches the title", "[hid][tap]") {
  using namespace rex::hid;
  rex::test_ui::UIApp app;
  app.input_drivers = "fake_a";
  REQUIRE(app.Start());
  g_fake[0].devices = {MakePad(1, 0)};
  g_fake[0].states[1] = Buttons(0);
  IInputSystem& input = app.GetInput();
  REQUIRE(input.GetSettings().mnk_mode.Set(true));
  CHECK(ReadAfter(input, [&] {
          DeliverKey(kKeyDown, rex::VirtualKey::kSpace);
          DeliverKey(kKeyUp, rex::VirtualKey::kSpace);
          g_fake[0].presses[1] = kPadB;
          app.Pump();
          // Another reader has already fetched the presses from the devices.
          CHECK(input.TakePadPresses(0) == (kPadA | kPadB));
          rex::test_ui::DeliverFocus(false);
          app.Pump();
        }) == 0);
  rex::test_ui::DeliverFocus(true);
  app.Pump();
  CHECK(ReadButtons(input) == 0);
  app.Shutdown();
}

REX_TEST_CASE("the key that closed a menu is no tap", "[hid][tap]") {
  using namespace rex::hid;
  rex::test_ui::UIApp app;
  app.input_drivers = "none";
  REQUIRE(app.Start());
  IInputSystem& input = app.GetInput();
  REQUIRE(input.GetSettings().mnk_mode.Set(true));
  auto* control = REX_INTERFACE(rex::netplay::IHidTitleControl);
  REQUIRE(control != nullptr);
  CHECK(ReadAfter(input, [&] {
          DeliverKey(kKeyDown, rex::VirtualKey::kSpace);
          app.Pump();
          control->HoldKeysDownNow();
        }) == 0);
  DeliverKey(kKeyUp, rex::VirtualKey::kSpace);
  app.Pump();
  CHECK(ReadButtons(input) == 0);
  app.Shutdown();
}

REX_TEST_CASE("a tap goes through the remap, the guide setting and the held opposite",
              "[hid][tap]") {
  using namespace rex::hid;
  Run("fake_a", [](IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(0);
    CHECK(ReadAfter(input, [] { g_fake[0].presses[1] = kPadGuide | kPadA; }) == kPadA);
    REQUIRE(input.GetSettings().pad_remap_p1.Set(std::string("A=B,B=A")));
    CHECK(ReadAfter(input, [] { g_fake[0].presses[1] = kPadA; }) == kPadB);

    // A direction held now wins over a tap of its opposite that is over.
    g_fake[0].states[1] = Buttons(kPadDPadRight);
    CHECK(ReadAfter(input, [] { g_fake[0].presses[1] = kPadDPadLeft | kPadDPadUp; }) ==
          (kPadDPadRight | kPadDPadUp));
  });
}

REX_TEST_CASE("a tap from a time the title did not read is forgotten", "[hid][tap]") {
  using namespace rex::hid;
  Run("fake_a", [](IInputSystem& input) {
    g_fake[0].devices = {MakePad(1, 0)};
    g_fake[0].states[1] = Buttons(0);
    CHECK(ReadButtons(input) == 0);
    g_fake[0].presses[1] = kPadA;
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    CHECK(ReadButtons(input) == 0);
    CHECK(ReadButtons(input) == 0);
    // The first read of a title that has just started.
    g_fake[0].presses[1] = kPadA;
    u16 first = 0xFFFF;
    std::thread([&] { first = ReadButtons(input); }).join();
    CHECK(first == 0);
  });
}

REX_TEST_CASE("standalone left and right modifier keys bind independently and work with other keys",
              "[hid][keybind]") {
  rex::test_ui::UIApp app;
  app.input_drivers = "none";
  REQUIRE(app.Start());
  rex::hid::IInputSystem& input = app.GetInput();
  REQUIRE(input.GetSettings().mnk_mode.Set(true));
  REQUIRE(REX_SETTINGS().SetText(rex::SettingLayer::kTitle, "hid.keybind_a", "Z"));
  REQUIRE(REX_SETTINGS().SetText(rex::SettingLayer::kTitle, "hid.keybind_b", "LShift"));
  REQUIRE(REX_SETTINGS().SetText(rex::SettingLayer::kTitle, "hid.keybind_back", "RShift"));
  REQUIRE(input.TakePadPresses(0).has_value());

  // Pressing Z triggers A only (Back was rebound from default Z,Tab to RShift).
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyDown, rex::VirtualKey::kZ);
  app.Pump();
  CHECK(input.GetState(0)->state.buttons == rex::hid::kPadA);
  CHECK(*input.TakePadPresses(0) == rex::hid::kPadA);
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyUp, rex::VirtualKey::kZ);
  app.Pump();

  // Pressing RShift triggers Back only; pressing LShift triggers B only.
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyDown, rex::VirtualKey::kRShift);
  app.Pump();
  CHECK(input.GetState(0)->state.buttons == rex::hid::kPadBack);
  CHECK(*input.TakePadPresses(0) == rex::hid::kPadBack);

  // Holding RShift while pressing Z triggers both Back and A simultaneously.
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyDown, rex::VirtualKey::kZ);
  app.Pump();
  CHECK(input.GetState(0)->state.buttons == (rex::hid::kPadBack | rex::hid::kPadA));
  CHECK(*input.TakePadPresses(0) == rex::hid::kPadA);
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyUp, rex::VirtualKey::kZ);
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyUp, rex::VirtualKey::kRShift);
  app.Pump();

  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyDown, rex::VirtualKey::kLShift);
  app.Pump();
  CHECK(input.GetState(0)->state.buttons == rex::hid::kPadB);
  CHECK(*input.TakePadPresses(0) == rex::hid::kPadB);

  // Default Shift+Up (D-pad Up) still overrides Up (R-stick Up) while Shift is held.
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyDown, rex::VirtualKey::kUp);
  app.Pump();
  auto reading = input.GetState(0);
  REQUIRE(reading.has_value());
  CHECK(reading->state.buttons == (rex::hid::kPadB | rex::hid::kPadDPadUp));
  CHECK(reading->state.thumb_ry == 0);
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyUp, rex::VirtualKey::kUp);
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyUp, rex::VirtualKey::kLShift);
  app.Pump();

  // Generic "Shift" binding still matches either LShift or RShift.
  REQUIRE(REX_SETTINGS().SetText(rex::SettingLayer::kTitle, "hid.keybind_back", "Shift"));
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyDown, rex::VirtualKey::kRShift);
  app.Pump();
  CHECK(input.GetState(0)->state.buttons == rex::hid::kPadBack);
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyUp, rex::VirtualKey::kRShift);
  app.Pump();
  app.Shutdown();
}

REX_TEST_CASE("per-slot pad calibration runs before remap while GetRawPadState stays raw",
              "[hid][calibration]") {
  Run("fake_a", [](rex::hid::IInputSystem& input) {
    auto* hid_ctl = REX_INTERFACE(rex::netplay::IHidTitleControl);
    REQUIRE(hid_ctl != nullptr);
    g_fake[0].devices = {MakePad(1, 0)};

    // Remap A=LT and set a hair-trigger threshold lt=10 plus stick center offset.
    REQUIRE(hid_ctl->SetPadRemapText(0, "A=LT"));
    REQUIRE(hid_ctl->SetPadCalibrationText(0, "ldz=10,lt=10,lc=2000:-1000"));
    CHECK(hid_ctl->GetPadCalibration(0).left.deadzone_pct == 10);
    CHECK(hid_ctl->GetPadCalibration(0).left_trigger_threshold == 10);

    rex::hid::PadState raw{};
    raw.thumb_lx = 2000;
    raw.thumb_ly = -1000;
    raw.left_trigger = 12;  // below default 31, above custom 10
    g_fake[0].states[1] = raw;

    // Guest state sees calibrated center (0,0) and hair-trigger A press.
    auto reading = input.GetState(0);
    REQUIRE(reading.has_value());
    CHECK(reading->state.thumb_lx == 0);
    CHECK(reading->state.thumb_ly == 0);
    CHECK((reading->state.buttons & rex::hid::kPadA) != 0);

    // Raw state remains completely uncalibrated and unremapped.
    const auto raw_read = hid_ctl->GetRawPadState(0);
    CHECK(raw_read.status == rex::netplay::RawPadStatus::kOk);
    CHECK(raw_read.state.thumb_lx == 2000);
    CHECK(raw_read.state.thumb_ly == -1000);
    CHECK(raw_read.state.left_trigger == 12);
    CHECK((raw_read.state.buttons & rex::hid::kPadA) == 0);

    // High trigger threshold suppresses mid-pull even when remapped to A.
    REQUIRE(hid_ctl->SetPadCalibrationText(0, "lt=180"));
    g_fake[0].states[1].left_trigger = 100;
    auto suppressed = input.GetState(0);
    REQUIRE(suppressed.has_value());
    CHECK((suppressed->state.buttons & rex::hid::kPadA) == 0);
  });
}

REX_TEST_CASE("per-slot deadzone overrides global deadzone and ApplyRadial works in all quadrants",
              "[hid][calibration]") {
  Run("fake_a", [](rex::hid::IInputSystem& input) {
    auto* hid_ctl = REX_INTERFACE(rex::netplay::IHidTitleControl);
    REQUIRE(hid_ctl != nullptr);
    g_fake[0].devices = {MakePad(1, 0)};

    // Global 25% deadzone must zero a ~20% deflection in all 4 quadrants (Q2/Q3 sign fix).
    REQUIRE(input.GetSettings().left_stick_deadzone.Set(0.25));
    const std::array<std::pair<rex::i16, rex::i16>, 4> q_cases = {{
        {4500, 4500},
        {-4500, 4500},
        {-4500, -4500},
        {4500, -4500},
    }};
    for (const auto& [sx, sy] : q_cases) {
      rex::hid::PadState s{};
      s.thumb_lx = sx;
      s.thumb_ly = sy;
      g_fake[0].states[1] = s;
      auto r = input.GetState(0);
      REQUIRE(r.has_value());
      CHECK(r->state.thumb_lx == 0);
      CHECK(r->state.thumb_ly == 0);
    }

    // Per-slot 10% deadzone overrides the 25% global deadzone on left stick (no double deadzone).
    REQUIRE(hid_ctl->SetPadCalibrationText(0, "ldz=10"));
    rex::hid::PadState mid{};
    mid.thumb_lx = 6554;  // ~20%: above 10% per-slot, below 25% global
    g_fake[0].states[1] = mid;
    auto overridden = input.GetState(0);
    REQUIRE(overridden.has_value());
    CHECK(overridden->state.thumb_lx > 3000);
  });
}

REX_TEST_CASE("pad calibration does not alter keyboard-as-controller sticks",
              "[hid][calibration]") {
  rex::test_ui::UIApp app;
  app.input_drivers = "none";
  REQUIRE(app.Start());
  rex::hid::IInputSystem& input = app.GetInput();
  auto* hid_ctl = REX_INTERFACE(rex::netplay::IHidTitleControl);
  REQUIRE(hid_ctl != nullptr);
  REQUIRE(input.GetSettings().mnk_mode.Set(true));
  REQUIRE(hid_ctl->SetPadCalibrationText(0, "ldz=50,lc=16000:16000"));

  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyDown, rex::VirtualKey::kW);
  app.Pump();
  auto reading = input.GetState(0);
  REQUIRE(reading.has_value());
  CHECK(reading->state.thumb_ly == 32767);
  rex::test_ui::DeliverKey(rex::InputEvent::Type::kKeyUp, rex::VirtualKey::kW);
  app.Pump();
  app.Shutdown();
}
