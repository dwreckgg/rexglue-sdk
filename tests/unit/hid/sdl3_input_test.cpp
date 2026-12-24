/**
 * @file        tests/unit/hid/sdl3_input_test.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_gamepad.h>
#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_joystick.h>

#include <rex/driver.h>
#include <rex/driver_context.h>
#include <rex/driver_registration.h>
#include <rex/hid/input_driver.h>
#include <rex/logging/logger.h>
#include <rex/setting.h>
#include <rex/settings_registry.h>
#include <rex/utility.h>

#include "base/driver_context.h"
#include "base/module_group.h"
#include "base/module_registration.h"

namespace {

class TrackingContext final : public rex::IDriverContext {
 public:
  rex::ISettingsRegistry& GetSettingsRegistry() override { return REX_SETTINGS(); }
  rex::ILogger& GetLogger() override { return REX_LOGGER(); }
  rex::Result<void> RunOnUIThread(rex::MoveOnlyFunction<void()> fn) override {
    fn();
    return rex::Ok();
  }
  void PostToUIThread(rex::MoveOnlyFunction<void()> fn) override {
    if (runs_posts_at_once) {
      fn();
      return;
    }
    posted.push_back(std::move(fn));
  }

  void RunPosted() {
    std::vector<rex::MoveOnlyFunction<void()>> run;
    run.swap(posted);
    for (auto& fn : run) {
      fn();
    }
  }

  std::vector<rex::MoveOnlyFunction<void()>> posted;
  /** As AppDriverContext does it for a caller on the UI thread. */
  bool runs_posts_at_once = false;
};

/**
 * Stops a driver that a failed check leaves running: SDL would go on calling it for every pad event
 * after it is gone.
 */
struct StopDriver {
  void operator()(rex::hid::IInputDriver* driver) const {
    driver->Shutdown();
    delete driver;
  }
};
using DriverPtr = std::unique_ptr<rex::hid::IInputDriver, StopDriver>;

struct Fixture {
  Fixture() {
    // The pads connected to this PC would be counted and rumbled too. SDL leaves out every device
    // but the one named here, and virtual pads are not asked.
    SDL_SetHint(SDL_HINT_GAMECONTROLLER_IGNORE_DEVICES_EXCEPT, "0x0000/0x0001");
    REQUIRE(group.Load("rexhid-sdl3").has_value());
    REQUIRE(group.Connect().has_value());
  }
  ~Fixture() { SDL_ResetHint(SDL_HINT_GAMECONTROLLER_IGNORE_DEVICES_EXCEPT); }

  DriverPtr Create() {
    for (const rex::DriverRegistration* registration :
         rex::test::GetRegistrations(group, rex::DriverType::kInput)) {
      if (registration->name == "sdl3") {
        std::unique_ptr<rex::IDriver> driver = registration->create();
        return DriverPtr(static_cast<rex::hid::IInputDriver*>(driver.release()));
      }
    }
    return nullptr;
  }

  rex::ModuleGroup group;
  TrackingContext context; /**< Here because a driver needs it until it has stopped. */
};

using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;
using RumbleCalls = std::vector<std::pair<u16, u16>>;

/** What a virtual pad does and what was done to it. */
struct PadHooks {
  const char* name = "virtual pad";
  RumbleCalls rumbles;
  milliseconds open_time{0}; /**< How long the pad takes to answer while it is opened. */
  std::atomic<int> updates{0};
  std::thread::id opener;
};

bool SDLCALL OnRumble(void* userdata, Uint16 low, Uint16 high) {
  static_cast<PadHooks*>(userdata)->rumbles.emplace_back(low, high);
  return true;
}

/** SDL updates a pad once at the end of the open, with its joystick lock held as for the rest. */
void SDLCALL OnUpdate(void* userdata) {
  PadHooks& hooks = *static_cast<PadHooks*>(userdata);
  if (hooks.updates++ == 0) {
    hooks.opener = std::this_thread::get_id();
    std::this_thread::sleep_for(hooks.open_time);
  }
}

/** A gamepad SDL knows as attached, gone with the object. */
class VirtualPad {
 public:
  explicit VirtualPad(PadHooks& hooks) {
    SDL_VirtualJoystickDesc desc;
    SDL_INIT_INTERFACE(&desc);
    desc.type = SDL_JOYSTICK_TYPE_GAMEPAD;
    desc.naxes = SDL_GAMEPAD_AXIS_COUNT;
    desc.nbuttons = SDL_GAMEPAD_BUTTON_COUNT;
    desc.button_mask = 0x7FFF;
    desc.axis_mask = 0x3F;
    desc.name = hooks.name;
    desc.userdata = &hooks;
    desc.Rumble = &OnRumble;
    desc.Update = &OnUpdate;
    instance_ = SDL_AttachVirtualJoystick(&desc);
  }
  VirtualPad(const VirtualPad&) = delete;
  VirtualPad& operator=(const VirtualPad&) = delete;
  ~VirtualPad() { Detach(); }

  void Detach() {
    if (instance_) {
      SDL_DetachVirtualJoystick(instance_);
    }
    instance_ = 0;
  }

  SDL_JoystickID instance() const { return instance_; }

 private:
  SDL_JoystickID instance_ = 0;
};

/** One look at the pads. */
std::vector<rex::hid::PadDevice> Look(rex::hid::IInputDriver& driver) {
  std::vector<rex::hid::PadDevice> devices;
  driver.EnumerateDevices(devices);
  return devices;
}

/** The driver's id of the only pad it has. */
rex::hid::PadDeviceID FindOnlyPad(rex::hid::IInputDriver& driver, TrackingContext& context) {
  std::vector<rex::hid::PadDevice> devices;
  const auto start = Clock::now();
  do {
    context.RunPosted();
    driver.EnumerateDevices(devices);
    std::this_thread::sleep_for(milliseconds(1));
  } while (devices.empty() && Clock::now() - start < std::chrono::seconds(10));
  REQUIRE(devices.size() == 1);
  return devices[0].id;
}

/** Asks for the devices when the revision has changed, as the input system does. */
void Refresh(rex::hid::IInputDriver& driver, u64& seen, std::vector<rex::hid::PadDevice>& devices) {
  const u64 revision = driver.GetDeviceRevision();
  if (revision != seen) {
    seen = revision;
    driver.EnumerateDevices(devices);
  }
}

/** Refreshes until there are `count` devices, and returns every number seen on the way. */
std::vector<size_t> WaitForPads(rex::hid::IInputDriver& driver, size_t count,
                                std::vector<rex::hid::PadDevice>& devices) {
  std::vector<size_t> counts;
  u64 seen = 0;
  const auto start = Clock::now();
  do {
    Refresh(driver, seen, devices);
    if (counts.empty() || counts.back() != devices.size()) {
      counts.push_back(devices.size());
    }
    std::this_thread::sleep_for(milliseconds(2));
  } while (devices.size() != count && Clock::now() - start < std::chrono::seconds(10));
  return counts;
}

/** Waits until the driver has closed a pad that is gone. */
bool IsClosed(SDL_JoystickID instance) {
  const auto start = Clock::now();
  while (SDL_GetGamepadFromID(instance) && Clock::now() - start < std::chrono::seconds(10)) {
    std::this_thread::sleep_for(milliseconds(2));
  }
  return SDL_GetGamepadFromID(instance) == nullptr;
}

}  // namespace

REX_TEST_CASE_METHOD(Fixture, "sdl3 devices are live after Initialize", "[hid][sdl3]") {
  auto driver = Create();
  REQUIRE(driver);
  const u64 before = driver->GetDeviceRevision();
  REQUIRE(driver->Initialize(context).has_value());
  CHECK(driver->GetDeviceRevision() > before);

  driver->Shutdown();
  context.RunPosted();
}

REX_TEST_CASE_METHOD(Fixture,
                     "mappings file setting is hid.sdl.mappings_file with alias from "
                     "hid.mappings_file",
                     "[hid][sdl3]") {
  rex::AppDriverContext app_context(REX_SETTINGS(), REX_LOGGER());
  auto driver = Create();
  REQUIRE(driver);
  REQUIRE(driver->Initialize(app_context).has_value());

  auto found = REX_SETTINGS().Find("hid.sdl.mappings_file");
  REQUIRE(found.has_value());
  REQUIRE(REX_SETTINGS()
              .SetText(rex::SettingLayer::kTitle, "hid.mappings_file", "pads.txt")
              .has_value());
  CHECK((*found)->GetText() == "pads.txt");

  driver->Shutdown();
}

REX_TEST_CASE_METHOD(Fixture, "sdl3 a pad read returns the state of the poll it makes",
                     "[hid][sdl3]") {
  SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
  auto driver = Create();
  REQUIRE(driver);
  REQUIRE(driver->Initialize(context).has_value());

  SDL_VirtualJoystickDesc desc;
  SDL_INIT_INTERFACE(&desc);
  desc.type = SDL_JOYSTICK_TYPE_GAMEPAD;
  desc.naxes = SDL_GAMEPAD_AXIS_COUNT;
  desc.nbuttons = SDL_GAMEPAD_BUTTON_COUNT;
  desc.button_mask = 0x7FFF;
  desc.axis_mask = 0x3F;
  desc.name = "virtual pad";
  const SDL_JoystickID instance = SDL_AttachVirtualJoystick(&desc);
  REQUIRE(instance != 0);
  SDL_Joystick* joystick = SDL_OpenJoystick(instance);
  REQUIRE(joystick != nullptr);

  const rex::hid::PadDeviceID id = FindOnlyPad(*driver, context);

  auto before = driver->GetDeviceState(id);
  REQUIRE(before.has_value());
  CHECK((before->buttons & rex::hid::kPadA) == 0);

  REQUIRE(SDL_SetJoystickVirtualButton(joystick, SDL_GAMEPAD_BUTTON_SOUTH, true));
  auto after = driver->GetDeviceState(id);
  REQUIRE(after.has_value());
  CHECK((after->buttons & rex::hid::kPadA) != 0);

  SDL_CloseJoystick(joystick);
  SDL_DetachVirtualJoystick(instance);
  driver->Shutdown();
  context.RunPosted();
}

REX_TEST_CASE_METHOD(Fixture, "sdl3 a press and release between two reads is a press",
                     "[hid][sdl3]") {
  SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
  auto driver = Create();
  REQUIRE(driver);
  REQUIRE(driver->Initialize(context).has_value());

  SDL_VirtualJoystickDesc desc;
  SDL_INIT_INTERFACE(&desc);
  desc.type = SDL_JOYSTICK_TYPE_GAMEPAD;
  desc.naxes = SDL_GAMEPAD_AXIS_COUNT;
  desc.nbuttons = SDL_GAMEPAD_BUTTON_COUNT;
  desc.button_mask = 0x7FFF;
  desc.axis_mask = 0x3F;
  desc.name = "virtual pad";
  const SDL_JoystickID instance = SDL_AttachVirtualJoystick(&desc);
  REQUIRE(instance != 0);
  SDL_Joystick* joystick = SDL_OpenJoystick(instance);
  REQUIRE(joystick != nullptr);

  const rex::hid::PadDeviceID id = FindOnlyPad(*driver, context);
  REQUIRE(driver->GetDeviceState(id).has_value());
  CHECK(driver->TakeDevicePresses(id) == 0);

  REQUIRE(SDL_SetJoystickVirtualButton(joystick, SDL_GAMEPAD_BUTTON_SOUTH, true));
  SDL_UpdateJoysticks();
  REQUIRE(SDL_SetJoystickVirtualButton(joystick, SDL_GAMEPAD_BUTTON_SOUTH, false));
  auto after = driver->GetDeviceState(id);
  REQUIRE(after.has_value());
  CHECK((after->buttons & rex::hid::kPadA) == 0);
  CHECK(driver->TakeDevicePresses(id) == rex::hid::kPadA);
  CHECK(driver->TakeDevicePresses(id) == 0);

  SDL_CloseJoystick(joystick);
  SDL_DetachVirtualJoystick(instance);
  driver->Shutdown();
  context.RunPosted();
}

REX_TEST_CASE_METHOD(Fixture, "sdl3 a vibration ends soon after the game stops sending it",
                     "[hid][sdl3]") {
  SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
  auto driver = Create();
  REQUIRE(driver);
  REQUIRE(driver->Initialize(context).has_value());
  {
    PadHooks hooks;
    const RumbleCalls& rumbles = hooks.rumbles;
    VirtualPad pad(hooks);
    REQUIRE(pad.instance() != 0);
    const rex::hid::PadDeviceID id = FindOnlyPad(*driver, context);

    // The game sends the value again every frame, 20 times a second in its slow motion.
    const rex::hid::PadVibration on{0x4000, 0x8000};
    Clock::time_point sent;
    for (int frame = 0; frame < 16; ++frame) {
      sent = Clock::now();
      REQUIRE(driver->SetDeviceVibration(id, on).has_value());
      while (Clock::now() - sent < milliseconds(50)) {
        SDL_UpdateJoysticks();
        std::this_thread::sleep_for(milliseconds(2));
      }
    }
    CHECK(rumbles == RumbleCalls{{0x4000, 0x8000}});

    // Then it freezes. The window's thread goes on updating the pads.
    while (rumbles.size() == 1 && Clock::now() - sent < milliseconds(1000)) {
      SDL_UpdateJoysticks();
      std::this_thread::sleep_for(milliseconds(2));
    }
    CHECK(rumbles == RumbleCalls{{0x4000, 0x8000}, {0, 0}});
    CHECK(Clock::now() - sent < milliseconds(500));
  }
  driver->Shutdown();
  context.RunPosted();
}

REX_TEST_CASE_METHOD(Fixture, "sdl3 a pad that opens at once is there for the read that found it",
                     "[hid][sdl3][open]") {
  auto driver = Create();
  REQUIRE(driver);
  REQUIRE(driver->Initialize(context).has_value());
  Look(*driver);
  // The read waits 2 ms at most, which a busy PC misses now and then.
  bool there = false;
  for (int attempt = 0; attempt < 50 && !there; ++attempt) {
    PadHooks hooks;
    VirtualPad pad(hooks);
    const SDL_JoystickID instance = pad.instance();
    std::vector<rex::hid::PadDevice> devices;
    driver->EnumerateDevices(devices);
    there = devices.size() == 1;
    pad.Detach();
    WaitForPads(*driver, 0, devices);
    REQUIRE(IsClosed(instance));
  }
  CHECK(there);
  driver->Shutdown();
  context.RunPosted();
}

REX_TEST_CASE_METHOD(Fixture, "sdl3 the reading thread does not wait for a pad that opens slowly",
                     "[hid][sdl3][open]") {
  SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
  auto driver = Create();
  REQUIRE(driver);
  REQUIRE(driver->Initialize(context).has_value());
  {
    PadHooks playing;
    VirtualPad first(playing);
    const rex::hid::PadDeviceID id = FindOnlyPad(*driver, context);
    PadHooks plugged;
    plugged.name = "slow pad";
    plugged.open_time = milliseconds(500);
    VirtualPad second(plugged);
    REQUIRE(second.instance() != 0);

    // All a frame of the game asks for.
    std::vector<rex::hid::PadDevice> devices;
    Clock::duration longest{0};
    u64 seen = 0;
    const auto start = Clock::now();
    while (devices.size() < 2 && Clock::now() - start < std::chrono::seconds(10)) {
      const auto frame = Clock::now();
      Refresh(*driver, seen, devices);
      REQUIRE(driver->GetDeviceState(id).has_value());
      (void)driver->TakeDevicePresses(id);
      REQUIRE(driver->GetDeviceCapabilities(id).has_value());
      REQUIRE(driver->SetDeviceVibration(id, {0x4000, 0x8000}).has_value());
      longest = std::max(longest, Clock::now() - frame);
      std::this_thread::sleep_for(milliseconds(4));
    }
    REQUIRE(devices.size() == 2);
    CHECK(devices[0].id == id);
    CHECK(devices[1].name == "slow pad");
    CHECK(driver->GetDeviceState(devices[1].id).has_value());
    CHECK(plugged.opener != std::this_thread::get_id());
    // Far more than the few milliseconds it waits at most, for a busy PC, and far less than the
    // open.
    CHECK(std::chrono::duration_cast<milliseconds>(longest).count() < 200);
  }
  driver->Shutdown();
  context.RunPosted();
}

REX_TEST_CASE_METHOD(Fixture,
                     "sdl3 a read on the UI thread does not wait for a pad that opens slowly",
                     "[hid][sdl3][open]") {
  // The game's pad tick: the input system is locked around such a read, so the game thread would
  // wait too. A pump asked for on the UI thread runs at once, and SDL's lock is held by the open.
  SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
  auto driver = Create();
  REQUIRE(driver);
  REQUIRE(driver->Initialize(context).has_value());
  {
    PadHooks playing;
    VirtualPad first(playing);
    const rex::hid::PadDeviceID id = FindOnlyPad(*driver, context);
    // A pump that is still queued would keep the read from asking for its own.
    context.RunPosted();
    context.runs_posts_at_once = true;
    PadHooks plugged;
    plugged.open_time = milliseconds(500);
    VirtualPad second(plugged);
    REQUIRE(second.instance() != 0);
    Look(*driver);
    const auto start = Clock::now();
    while (plugged.updates == 0 && Clock::now() - start < std::chrono::seconds(10)) {
      std::this_thread::yield();
    }
    REQUIRE(plugged.updates != 0);

    const auto read = Clock::now();
    const bool there = driver->TryGetDeviceState(id).has_value();
    const auto took = std::chrono::duration_cast<milliseconds>(Clock::now() - read).count();
    context.runs_posts_at_once = false;
    CHECK(there);
    CHECK(took < 200);

    // What another thread asks for is still pumped, by the UI thread later.
    std::vector<rex::hid::PadDevice> devices;
    WaitForPads(*driver, 2, devices);
    context.RunPosted();
    const int updates = playing.updates;
    REQUIRE(driver->TryGetDeviceState(id).has_value());
    CHECK(playing.updates == updates);
    context.RunPosted();
    CHECK(playing.updates > updates);
  }
  driver->Shutdown();
  context.RunPosted();
}

REX_TEST_CASE_METHOD(Fixture,
                     "sdl3 the first look after the start waits for a pad that opens slowly",
                     "[hid][sdl3][open]") {
  // The game picks its button pictures by the pad it finds with one look at the start.
  auto driver = Create();
  REQUIRE(driver);
  REQUIRE(driver->Initialize(context).has_value());
  {
    PadHooks slow;
    slow.name = "switch pad";
    slow.open_time = milliseconds(300);
    VirtualPad pad(slow);
    const std::vector<rex::hid::PadDevice> devices = Look(*driver);
    REQUIRE(devices.size() == 1);
    CHECK(devices[0].name == "switch pad");
  }
  driver->Shutdown();
  context.RunPosted();
}

REX_TEST_CASE_METHOD(Fixture,
                     "sdl3 a pad that cannot be opened does not hide the one found with it",
                     "[hid][sdl3][open]") {
  auto driver = Create();
  REQUIRE(driver);
  REQUIRE(driver->Initialize(context).has_value());
  for (const bool first_look : {true, false}) {
    CAPTURE(first_look);
    SDL_Event unknown{};
    unknown.type = SDL_EVENT_GAMEPAD_ADDED;
    unknown.gdevice.which = 987654;
    REQUIRE(SDL_PushEvent(&unknown));
    PadHooks hooks;
    hooks.name = "good pad";
    VirtualPad pad(hooks);
    std::vector<rex::hid::PadDevice> devices;
    WaitForPads(*driver, 1, devices);
    REQUIRE(devices.size() == 1);
    CHECK(devices[0].name == "good pad");
    pad.Detach();
    WaitForPads(*driver, 0, devices);
  }
  driver->Shutdown();
  context.RunPosted();
}

REX_TEST_CASE_METHOD(Fixture, "sdl3 stopping does not open the pads that still wait for it",
                     "[hid][sdl3][open]") {
  auto driver = Create();
  REQUIRE(driver);
  REQUIRE(driver->Initialize(context).has_value());
  Look(*driver);
  {
    PadHooks opening;
    opening.open_time = milliseconds(300);
    PadHooks waiting;
    waiting.open_time = milliseconds(300);
    VirtualPad first(opening);
    VirtualPad second(waiting);
    Look(*driver);
    const auto start = Clock::now();
    while (opening.updates == 0 && Clock::now() - start < std::chrono::seconds(10)) {
      std::this_thread::yield();
    }
    REQUIRE(opening.updates != 0);
    driver->Shutdown();
    CHECK(waiting.updates == 0);
  }
  context.RunPosted();
}

REX_TEST_CASE_METHOD(Fixture, "sdl3 pads found together appear together and in their order",
                     "[hid][sdl3][open]") {
  auto driver = Create();
  REQUIRE(driver);
  REQUIRE(driver->Initialize(context).has_value());
  Look(*driver);
  {
    PadHooks slow;
    slow.name = "slow pad";
    slow.open_time = milliseconds(150);
    PadHooks fast;
    fast.name = "fast pad";
    VirtualPad first(slow);
    VirtualPad second(fast);
    PadHooks slow_too;
    slow_too.name = "last pad";
    slow_too.open_time = milliseconds(150);
    VirtualPad third(slow_too);

    std::vector<rex::hid::PadDevice> devices;
    for (const size_t count : WaitForPads(*driver, 3, devices)) {
      CHECK((count == 0 || count == 3));
    }
    REQUIRE(devices.size() == 3);
    CHECK(devices[0].name == "slow pad");
    CHECK(devices[1].name == "fast pad");
    CHECK(devices[2].name == "last pad");
    // The players' lights: each pad has the next free index.
    CHECK(SDL_GetGamepadPlayerIndex(SDL_GetGamepadFromID(first.instance())) == 0);
    CHECK(SDL_GetGamepadPlayerIndex(SDL_GetGamepadFromID(second.instance())) == 1);
    CHECK(SDL_GetGamepadPlayerIndex(SDL_GetGamepadFromID(third.instance())) == 2);
  }
  driver->Shutdown();
  context.RunPosted();
}

REX_TEST_CASE_METHOD(Fixture, "sdl3 a pad unplugged while it opens is closed and never listed",
                     "[hid][sdl3][open]") {
  auto driver = Create();
  REQUIRE(driver);
  REQUIRE(driver->Initialize(context).has_value());
  Look(*driver);
  {
    PadHooks slow;
    slow.open_time = milliseconds(200);
    VirtualPad gone(slow);
    const SDL_JoystickID instance = gone.instance();
    REQUIRE(instance != 0);
    std::vector<rex::hid::PadDevice> devices;
    std::thread unplug([&] {
      while (slow.updates == 0) {
        std::this_thread::yield();
      }
      gone.Detach();
    });
    const auto start = Clock::now();
    while (Clock::now() - start < milliseconds(100)) {
      driver->EnumerateDevices(devices);
      CHECK(devices.empty());
      std::this_thread::sleep_for(milliseconds(1));
    }
    unplug.join();
    driver->EnumerateDevices(devices);
    CHECK(devices.empty());
    CHECK(IsClosed(instance));

    // The next pad is not held up by it, and a pad that goes later is closed too.
    PadHooks fast;
    fast.name = "fast pad";
    VirtualPad next(fast);
    const SDL_JoystickID next_instance = next.instance();
    WaitForPads(*driver, 1, devices);
    REQUIRE(devices.size() == 1);
    CHECK(devices[0].name == "fast pad");
    next.Detach();
    WaitForPads(*driver, 0, devices);
    CHECK(devices.empty());
    CHECK(IsClosed(next_instance));
  }
  driver->Shutdown();
  context.RunPosted();
}

REX_TEST_CASE_METHOD(Fixture, "sdl3 without the pad thread a pad still opens, vibrates and closes",
                     "[hid][sdl3][open]") {
  auto driver = Create();
  REQUIRE(driver);
  const auto set_fresh_read = [](const char* text) {
    REQUIRE(REX_SETTINGS()
                .SetText(rex::SettingLayer::kTitle, "hid.sdl.pad_fresh_read", text)
                .has_value());
  };
  // The setting is there once a driver was, and counts from the next start.
  REQUIRE(driver->Initialize(context).has_value());
  set_fresh_read("false");
  driver->Shutdown();
  REQUIRE(driver->Initialize(context).has_value());
  {
    PadHooks hooks;
    VirtualPad pad(hooks);
    const SDL_JoystickID instance = pad.instance();
    const rex::hid::PadDeviceID id = FindOnlyPad(*driver, context);
    CHECK(hooks.opener == std::this_thread::get_id());
    CHECK(driver->GetDeviceState(id).has_value());
    CHECK(driver->SetDeviceVibration(id, {0x4000, 0x8000}).has_value());
    CHECK(hooks.rumbles == RumbleCalls{{0x4000, 0x8000}});
    pad.Detach();
    std::vector<rex::hid::PadDevice> devices;
    driver->EnumerateDevices(devices);
    CHECK(devices.empty());
    CHECK(SDL_GetGamepadFromID(instance) == nullptr);
  }
  set_fresh_read("true");
  driver->Shutdown();
  context.RunPosted();
}

REX_TEST_CASE_METHOD(Fixture, "hid.sdl.background_events sets SDL's background joystick hint",
                     "[hid][sdl3]") {
  auto driver = Create();
  REQUIRE(driver);
  REQUIRE(driver->Initialize(context).has_value());
  CHECK_FALSE(SDL_GetHintBoolean(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, true));

  REQUIRE(REX_SETTINGS()
              .SetText(rex::SettingLayer::kTitle, "hid.sdl.background_events", "true")
              .has_value());
  CHECK(SDL_GetHintBoolean(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, false));

  REQUIRE(REX_SETTINGS()
              .SetText(rex::SettingLayer::kTitle, "hid.sdl.background_events", "false")
              .has_value());
  CHECK_FALSE(SDL_GetHintBoolean(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, true));

  driver->Shutdown();
  context.RunPosted();
}
