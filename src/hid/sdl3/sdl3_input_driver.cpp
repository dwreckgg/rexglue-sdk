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

#include "hid/sdl3/sdl3_input_driver.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <deque>
#include <mutex>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include <SDL3/SDL.h>

#include <rex/driver.h>
#include <rex/driver_context.h>
#include <rex/driver_registration.h>
#include <rex/logging/log_category.h>
#include <rex/hid/input_driver.h>
#include <rex/hid/pad.h>
#include <rex/hid/pad_refresher.h>
#include <rex/platform.h>
#include <rex/platform/file.h>
#include <rex/platform/thread.h>
#include <rex/settings_registry.h>
#include <rex/string/text.h>
#include <rex/utility.h>

namespace rex::hid::sdl3 {

namespace {

constexpr u32 kRumbleDurationMs = 250;
constexpr size_t kMaxEventsBeforeFlush = 64;
/** The longest a read waits for the pad thread. */
constexpr std::chrono::milliseconds kPadThreadWait(2);

constexpr u8 kSubtypeGamepad = 0x01;
constexpr u8 kSubtypeWheel = 0x02;
constexpr u8 kSubtypeArcadeStick = 0x03;
constexpr u8 kSubtypeFlightStick = 0x04;
constexpr u8 kSubtypeDancePad = 0x05;
constexpr u8 kSubtypeGuitar = 0x06;
constexpr u8 kSubtypeDrumKit = 0x08;
constexpr u8 kSubtypeArcadePad = 0x13;
constexpr u16 kCapsWireless = 0x0002;
constexpr u16 kCapsNoNavigation = 0x0010;
constexpr u16 kSupportedButtons = 0xF3FF | kPadGuide;

Error NotConnected() {
  return Error(ErrorCategory::kNotFound, "the pad disconnected");
}

bool NameContainsCI(const char* name, std::string_view needle) {
  if (!name || needle.empty()) {
    return false;
  }
  const std::string_view haystack(name);
  return std::search(
             haystack.begin(), haystack.end(), needle.begin(), needle.end(), [](char a, char b) {
               return std::tolower(static_cast<unsigned char>(a)) == static_cast<unsigned char>(b);
             }) != haystack.end();
}

u8 SDLTypeToSubtype(SDL_JoystickType type, const char* name) {
  switch (type) {
    case SDL_JOYSTICK_TYPE_GAMEPAD:
      if (NameContainsCI(name, "guitar")) {
        return kSubtypeGuitar;
      }
      if (NameContainsCI(name, "drum")) {
        return kSubtypeDrumKit;
      }
      if (NameContainsCI(name, "wheel")) {
        return kSubtypeWheel;
      }
      if (NameContainsCI(name, "dancepad") || NameContainsCI(name, "dance pad")) {
        return kSubtypeDancePad;
      }
      if (NameContainsCI(name, "flightstick") || NameContainsCI(name, "flight stick") ||
          NameContainsCI(name, "hotas")) {
        return kSubtypeFlightStick;
      }
      if (NameContainsCI(name, "arcadepad") || NameContainsCI(name, "arcade pad")) {
        return kSubtypeArcadePad;
      }
      if (NameContainsCI(name, "arcade")) {
        return kSubtypeArcadeStick;
      }
      return kSubtypeGamepad;
    case SDL_JOYSTICK_TYPE_WHEEL:
      return kSubtypeWheel;
    case SDL_JOYSTICK_TYPE_ARCADE_STICK:
      return kSubtypeArcadeStick;
    case SDL_JOYSTICK_TYPE_FLIGHT_STICK:
      return kSubtypeFlightStick;
    case SDL_JOYSTICK_TYPE_DANCE_PAD:
      return kSubtypeDancePad;
    case SDL_JOYSTICK_TYPE_GUITAR:
      return kSubtypeGuitar;
    case SDL_JOYSTICK_TYPE_DRUM_KIT:
      return kSubtypeDrumKit;
    case SDL_JOYSTICK_TYPE_ARCADE_PAD:
      return kSubtypeArcadePad;
    default:
      return kSubtypeGamepad;
  }
}

u8 GamepadSubtype(SDL_Gamepad* gamepad) {
  return SDLTypeToSubtype(SDL_GetJoystickType(SDL_GetGamepadJoystick(gamepad)),
                          SDL_GetGamepadName(gamepad));
}

PadType ToPadType(SDL_GamepadType type) {
  switch (type) {
    case SDL_GAMEPAD_TYPE_STANDARD:
      return PadType::kStandard;
    case SDL_GAMEPAD_TYPE_XBOX360:
      return PadType::kX360;
    case SDL_GAMEPAD_TYPE_XBOXONE:
      return PadType::kXOne;
    case SDL_GAMEPAD_TYPE_PS3:
      return PadType::kPS3;
    case SDL_GAMEPAD_TYPE_PS4:
      return PadType::kPS4;
    case SDL_GAMEPAD_TYPE_PS5:
      return PadType::kPS5;
    case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_PRO:
      return PadType::kSwitchPro;
    case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_LEFT:
    case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_RIGHT:
    case SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_PAIR:
      return PadType::kSwitchJoyCon;
    default:
      return PadType::kUnknown;
  }
}

i32 GetXInputSlot([[maybe_unused]] SDL_Gamepad* gamepad) {
#if REX_PLATFORM_WIN32
  constexpr i32 kXInputSlotCount = 4;
  const char* path = SDL_GetGamepadPath(gamepad);
  if (path && std::string_view(path).starts_with("XInput#")) {
    const int index = SDL_GetGamepadPlayerIndex(gamepad);
    if (index >= 0 && index < kXInputSlotCount) {
      return index;
    }
  }
#endif
  return -1;
}

PadCapabilities ReadCapabilities(SDL_Gamepad* sdl) {
  SDL_Joystick* joystick = SDL_GetGamepadJoystick(sdl);
  u16 flags = 0;
  if (SDL_GetJoystickConnectionState(joystick) == SDL_JOYSTICK_CONNECTION_WIRELESS) {
    flags |= kCapsWireless;
  } else {
    const SDL_PowerState power = SDL_GetJoystickPowerInfo(joystick, nullptr);
    if (power == SDL_POWERSTATE_ON_BATTERY || power == SDL_POWERSTATE_CHARGING ||
        power == SDL_POWERSTATE_CHARGED) {
      flags |= kCapsWireless;
    }
  }
  static constexpr std::array<SDL_GamepadButton, 6> kNavButtons = {
      SDL_GAMEPAD_BUTTON_START,     SDL_GAMEPAD_BUTTON_BACK,      SDL_GAMEPAD_BUTTON_DPAD_UP,
      SDL_GAMEPAD_BUTTON_DPAD_DOWN, SDL_GAMEPAD_BUTTON_DPAD_LEFT, SDL_GAMEPAD_BUTTON_DPAD_RIGHT,
  };
  for (SDL_GamepadButton button : kNavButtons) {
    if (!SDL_GamepadHasButton(sdl, button)) {
      flags |= kCapsNoNavigation;
      break;
    }
  }

  PadCapabilities caps;
  caps.subtype = GamepadSubtype(sdl);
  caps.flags = flags;
  caps.supported.buttons = kSupportedButtons;
  caps.supported.left_trigger = 0xFF;
  caps.supported.right_trigger = 0xFF;
  caps.supported.thumb_lx = static_cast<i16>(0xFFFFu);
  caps.supported.thumb_ly = static_cast<i16>(0xFFFFu);
  caps.supported.thumb_rx = static_cast<i16>(0xFFFFu);
  caps.supported.thumb_ry = static_cast<i16>(0xFFFFu);
  caps.motors.left_motor = 0xFFFF;
  caps.motors.right_motor = 0xFFFF;
  return caps;
}

}  // namespace

/**
 * SDL holds its joystick lock while a pad is opened, and a Switch pad is asked for its calibration
 * then, 30 ms an answer and up to seconds for a pad that does not answer. So with a pad thread only
 * that thread calls SDL for a pad, and the threads that read take `mutex` and never SDL's lock.
 * Without one the calling thread does the same work.
 */
struct SDL3InputDriver::State : public std::enable_shared_from_this<SDL3InputDriver::State> {
  struct Controller {
    SDL_JoystickID instance = 0;
    SDL_Gamepad* sdl = nullptr; /**< Null until the pad is open. */
    PadDevice device;
    PadCapabilities caps;
    u64 batch = 0; /**< Pads found by one look at the events have the same. */
    PadState state;
    u16 presses = 0;
    u64 last_read_round = 0;
    PadVibration vibration;
    bool vibration_waits = false;
    bool vibration_refused = false; /**< SDL's answer to the last vibration. */
  };

  enum class PadWork : u8 { kLog, kOpen, kClose };

  IDriverContext* context = nullptr;
  std::atomic<u64> revision{1};
  std::atomic<bool> running{false};
  std::atomic<size_t> unflushed{0};
  std::atomic<bool> pump_queued{false};

  std::mutex event_mutex;
  std::vector<SDL_Event> pending;

  std::mutex mutex;
  std::vector<Controller> controllers;
  std::deque<std::pair<PadWork, SDL_JoystickID>> work;
  u64 next_id = 1;
  u64 batch = 0;
  std::atomic<bool> work_waits{false};
  std::atomic<u32> opens_waiting{0};
  /** Until the first look at the events, which finds the pads connected at the start. */
  std::atomic<bool> first_look{true};

  /** Held through RunPadWork, taken before `mutex`. */
  std::mutex work_mutex;
  std::vector<std::pair<SDL_JoystickID, SDL_Gamepad*>> open_pads;

  std::atomic<bool> events_up{false};
  std::atomic<bool> gamepad_up{false};
  std::unique_ptr<PadRefresher> pad_refresher;

  static bool EventWatch(void* userdata, SDL_Event* event);
  void HandleEvent(const SDL_Event& event);
  std::unique_lock<std::mutex> DrainAndLock();
  void ProcessPendingLocked();
  void ProcessEventLocked(const SDL_Event& event);
  void QueueWorkLocked(PadWork kind, SDL_JoystickID instance);
  bool HasPadThread() const { return pad_refresher && pad_refresher->running(); }
  void StartPadWork();
  void RunPadWork();
  void SendVibrations();
  void LogJoystick(SDL_JoystickID instance) const;
  void OpenPad(SDL_JoystickID instance);
  void ClosePad(SDL_JoystickID instance);
  void OnGamepadAddedLocked(const SDL_Event& event);
  void OnGamepadRemovedLocked(const SDL_Event& event);
  void OnAxisLocked(const SDL_Event& event);
  void OnButtonLocked(const SDL_Event& event);
  Controller* FindByInstance(SDL_JoystickID instance);
  Controller* FindByID(PadDeviceID id);
  void Pump() const;
  void PumpAsync();
  void WaitForFreshPads(bool allow_recent);
};

bool SDL3InputDriver::State::EventWatch(void* userdata, SDL_Event* event) {
  if (!userdata || !event) {
    return false;
  }
  const auto type = event->type;
  if (type < SDL_EVENT_JOYSTICK_AXIS_MOTION || type >= SDL_EVENT_FINGER_DOWN) {
    return false;
  }
  static_cast<State*>(userdata)->HandleEvent(*event);
  return false;
}

void SDL3InputDriver::State::HandleEvent(const SDL_Event& event) {
  // SDL's queue is never polled and can reach 3.5 MB, so flush it every 64 events.
  if (++unflushed > kMaxEventsBeforeFlush) {
    SDL_FlushEvents(SDL_EVENT_JOYSTICK_AXIS_MOTION, SDL_EVENT_FINGER_DOWN - 1);
    unflushed = 0;
  }
  if (event.type == SDL_EVENT_GAMEPAD_ADDED || event.type == SDL_EVENT_GAMEPAD_REMOVED) {
    ++revision;
  }
  std::lock_guard<std::mutex> guard(event_mutex);
  pending.push_back(event);
}

std::unique_lock<std::mutex> SDL3InputDriver::State::DrainAndLock() {
  std::unique_lock<std::mutex> guard(mutex);
  const u64 batch_before = batch;
  ProcessPendingLocked();
  const bool found_pads = batch != batch_before;
  const bool wait_for_all = first_look.exchange(false);
  // The pad thread takes work_waits back before it opens the first pad.
  if (work_waits || found_pads) {
    guard.unlock();
    StartPadWork();
    if (found_pads) {
      // Most pads open in well under a millisecond and are there for the read that found them.
      // At the start no game runs yet that could stand still, and the title may look only once.
      const auto deadline = std::chrono::steady_clock::now() + kPadThreadWait;
      while (opens_waiting != 0 && running &&
             (wait_for_all || std::chrono::steady_clock::now() < deadline)) {
        std::this_thread::yield();
      }
    }
    guard.lock();
  }
  return guard;
}

void SDL3InputDriver::State::ProcessPendingLocked() {
  std::vector<SDL_Event> events;
  {
    std::lock_guard<std::mutex> guard(event_mutex);
    events.swap(pending);
  }
  if (std::ranges::any_of(
          events, [](const SDL_Event& event) { return event.type == SDL_EVENT_GAMEPAD_ADDED; })) {
    ++batch;
  }
  for (const SDL_Event& event : events) {
    ProcessEventLocked(event);
  }
}

void SDL3InputDriver::State::ProcessEventLocked(const SDL_Event& event) {
  switch (event.type) {
    case SDL_EVENT_JOYSTICK_ADDED:
      QueueWorkLocked(PadWork::kLog, event.jdevice.which);
      break;
    case SDL_EVENT_GAMEPAD_ADDED:
      OnGamepadAddedLocked(event);
      break;
    case SDL_EVENT_GAMEPAD_REMOVED:
      OnGamepadRemovedLocked(event);
      break;
    case SDL_EVENT_GAMEPAD_AXIS_MOTION:
      OnAxisLocked(event);
      break;
    case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
    case SDL_EVENT_GAMEPAD_BUTTON_UP:
      OnButtonLocked(event);
      break;
    default:
      break;
  }
}

void SDL3InputDriver::State::QueueWorkLocked(PadWork kind, SDL_JoystickID instance) {
  work.emplace_back(kind, instance);
  work_waits = true;
}

void SDL3InputDriver::State::StartPadWork() {
  if (HasPadThread()) {
    pad_refresher->Nudge();
  } else {
    RunPadWork();
  }
}

void SDL3InputDriver::State::RunPadWork() {
  if (!work_waits) {
    return;
  }
  std::lock_guard<std::mutex> order(work_mutex);
  work_waits = false;
  std::unique_lock<std::mutex> guard(mutex);
  while (!work.empty()) {
    const auto [kind, instance] = work.front();
    work.pop_front();
    guard.unlock();
    switch (kind) {
      case PadWork::kLog:
        LogJoystick(instance);
        break;
      case PadWork::kOpen:
        if (running) {
          OpenPad(instance);
        }
        --opens_waiting;
        break;
      case PadWork::kClose:
        ClosePad(instance);
        break;
    }
    guard.lock();
  }
  guard.unlock();
  SendVibrations();
}

void SDL3InputDriver::State::SendVibrations() {
  for (const auto& [instance, sdl] : open_pads) {
    PadVibration vibration;
    {
      std::lock_guard<std::mutex> guard(mutex);
      Controller* controller = FindByInstance(instance);
      if (!controller || !std::exchange(controller->vibration_waits, false)) {
        continue;
      }
      vibration = controller->vibration;
    }
    const bool sent =
        SDL_RumbleGamepad(sdl, vibration.left_motor, vibration.right_motor, kRumbleDurationMs);
    std::lock_guard<std::mutex> guard(mutex);
    if (Controller* controller = FindByInstance(instance)) {
      controller->vibration_refused = !sent;
    }
  }
}

void SDL3InputDriver::State::LogJoystick(SDL_JoystickID id) const {
  const char* name = SDL_GetJoystickNameForID(id);
  const bool is_gamepad = SDL_IsGamepad(id);
  REXHID_DEBUG("SDL JoystickAdded: \"{}\", VendorID(0x{:04X}), ProductID(0x{:04X}), mapped({})",
               name ? name : "?", SDL_GetJoystickVendorForID(id), SDL_GetJoystickProductForID(id),
               is_gamepad);
  if (!is_gamepad) {
    REXHID_WARN(
        "SDL JoystickAdded: \"{}\" has no gamepad mapping, so it will not be usable. Add "
        "one to the file named by hid.sdl.mappings_file.",
        name ? name : "?");
  }
}

void SDL3InputDriver::State::OnGamepadAddedLocked(const SDL_Event& event) {
  Controller controller;
  controller.instance = event.gdevice.which;
  controller.device.id = PadDeviceID{next_id++};
  controller.batch = batch;
  controllers.push_back(std::move(controller));
  ++opens_waiting;
  QueueWorkLocked(PadWork::kOpen, event.gdevice.which);
}

void SDL3InputDriver::State::OpenPad(SDL_JoystickID instance) {
  SDL_Gamepad* gamepad = SDL_OpenGamepad(instance);
  if (!gamepad) {
    REXHID_WARN("SDL: cannot open gamepad: {}", SDL_GetError());
    std::lock_guard<std::mutex> guard(mutex);
    std::erase_if(controllers,
                  [instance](const Controller& other) { return other.instance == instance; });
    ++revision;
    return;
  }
  PadDevice device;
  const char* name = SDL_GetGamepadName(gamepad);
  device.name = name ? name : "";
  device.info.type = ToPadType(SDL_GetGamepadType(gamepad));
  device.info.vendor = SDL_GetGamepadVendor(gamepad);
  device.info.product = SDL_GetGamepadProduct(gamepad);
  device.identity.xinput_slot = GetXInputSlot(gamepad);
  device.identity.vendor = device.info.vendor;
  device.identity.product = device.info.product;
  const char* serial = SDL_GetGamepadSerial(gamepad);
  device.identity.serial = serial ? serial : "";
  REXHID_DEBUG("SDL GamepadAdded: \"{}\", VendorID(0x{:04X}), ProductID(0x{:04X}), slot {}",
               device.name, device.info.vendor, device.info.product, device.identity.xinput_slot);
  if (device.identity.xinput_slot < 0 && SDL_GetGamepadPlayerIndex(gamepad) < 0) {
    i32 free_index = 0;
    while (std::ranges::any_of(open_pads, [free_index](const auto& other) {
      return SDL_GetGamepadPlayerIndex(other.second) == free_index;
    })) {
      ++free_index;
    }
    SDL_SetGamepadPlayerIndex(gamepad, free_index);
  }
  open_pads.emplace_back(instance, gamepad);
  const PadCapabilities caps = ReadCapabilities(gamepad);

  std::lock_guard<std::mutex> guard(mutex);
  // One that was unplugged meanwhile has its close in the queue.
  if (Controller* controller = FindByInstance(instance)) {
    device.id = controller->device.id;
    controller->device = std::move(device);
    controller->caps = caps;
    controller->sdl = gamepad;
  }
  ++revision;
}

void SDL3InputDriver::State::ClosePad(SDL_JoystickID instance) {
  const auto pad =
      std::ranges::find(open_pads, instance, &std::pair<SDL_JoystickID, SDL_Gamepad*>::first);
  if (pad != open_pads.end()) {
    SDL_CloseGamepad(pad->second);
    open_pads.erase(pad);
  }
}

void SDL3InputDriver::State::OnGamepadRemovedLocked(const SDL_Event& event) {
  Controller* controller = FindByInstance(event.gdevice.which);
  if (!controller) {
    REXHID_WARN("SDL GamepadRemoved: ignored, instance {} not in use.", event.gdevice.which);
    return;
  }
  controllers.erase(controllers.begin() + (controller - controllers.data()));
  QueueWorkLocked(PadWork::kClose, event.gdevice.which);
}

void SDL3InputDriver::State::OnAxisLocked(const SDL_Event& event) {
  Controller* controller = FindByInstance(event.gaxis.which);
  if (!controller) {
    return;
  }
  PadState& pad = controller->state;
  switch (event.gaxis.axis) {
    case SDL_GAMEPAD_AXIS_LEFTX:
      pad.thumb_lx = event.gaxis.value;
      break;
    case SDL_GAMEPAD_AXIS_LEFTY:
      pad.thumb_ly = static_cast<i16>(~event.gaxis.value);
      break;
    case SDL_GAMEPAD_AXIS_RIGHTX:
      pad.thumb_rx = event.gaxis.value;
      break;
    case SDL_GAMEPAD_AXIS_RIGHTY:
      pad.thumb_ry = static_cast<i16>(~event.gaxis.value);
      break;
    case SDL_GAMEPAD_AXIS_LEFT_TRIGGER:
      pad.left_trigger = static_cast<u8>(event.gaxis.value >> 7);
      break;
    case SDL_GAMEPAD_AXIS_RIGHT_TRIGGER:
      pad.right_trigger = static_cast<u8>(event.gaxis.value >> 7);
      break;
    default:
      break;
  }
}

void SDL3InputDriver::State::OnButtonLocked(const SDL_Event& event) {
  static constexpr std::array<u16, 21> kButtonLookup = {
      kPadA,
      kPadB,
      kPadX,
      kPadY,
      kPadBack,
      kPadGuide,
      kPadStart,
      kPadLeftThumb,
      kPadRightThumb,
      kPadLeftShoulder,
      kPadRightShoulder,
      kPadDPadUp,
      kPadDPadDown,
      kPadDPadLeft,
      kPadDPadRight,
      kPadGuide,
      kPadY,
      kPadB,
      kPadX,
      kPadA,
      kPadGuide,
  };
  static_assert(SDL_GAMEPAD_BUTTON_SOUTH == 0);
  static_assert(SDL_GAMEPAD_BUTTON_DPAD_RIGHT == 14);

  Controller* controller = FindByInstance(event.gbutton.which);
  if (!controller || event.gbutton.button >= kButtonLookup.size()) {
    return;
  }
  const u16 bit = kButtonLookup[event.gbutton.button];
  if (event.gbutton.down) {
    controller->state.buttons = static_cast<u16>(controller->state.buttons | bit);
    controller->presses = static_cast<u16>(controller->presses | bit);
  } else {
    controller->state.buttons = static_cast<u16>(controller->state.buttons & ~bit);
  }
}

SDL3InputDriver::State::Controller* SDL3InputDriver::State::FindByInstance(
    SDL_JoystickID instance) {
  for (Controller& controller : controllers) {
    if (controller.instance == instance) {
      return &controller;
    }
  }
  return nullptr;
}

SDL3InputDriver::State::Controller* SDL3InputDriver::State::FindByID(PadDeviceID id) {
  for (Controller& controller : controllers) {
    if (controller.device.id == id) {
      return &controller;
    }
  }
  return nullptr;
}

void SDL3InputDriver::State::Pump() const {
  if (!running || !events_up) {
    return;
  }
  std::ignore = context->RunOnUIThread([] { SDL_PumpEvents(); });
}

void SDL3InputDriver::State::PumpAsync() {
  if (!running || !events_up) {
    return;
  }
  bool expected = false;
  if (!pump_queued.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    return;
  }
  std::weak_ptr<State> weak = weak_from_this();
  ScopeGuard reset([weak]() {
    if (auto s = weak.lock()) {
      s->pump_queued.store(false, std::memory_order_release);
    }
  });
  // Run at once means that this is the UI thread, whose loop pumps by itself. A pump here could
  // wait for a pad that is found or opened, with the caller's locks held, and the game behind them.
  // An app without a UI has no such loop. Its first thread finds a pad plugged in later only while
  // it reads another one, since the pad thread refreshes SDL for reads alone.
  thread_local bool is_posting = false;
  is_posting = true;
  ScopeGuard posted([]() { is_posting = false; });
  context->PostToUIThread([weak = std::move(weak), reset = std::move(reset)]() {
    if (auto s = weak.lock()) {
      if (is_posting) {
        return;
      }
      if (s->running && s->events_up) {
        SDL_PumpEvents();
      }
    }
  });
}

void SDL3InputDriver::State::WaitForFreshPads(bool allow_recent) {
  // While a pad opens no round can end, SDL holds its lock.
  if (!pad_refresher || opens_waiting != 0) {
    return;
  }
  const PadRefresher::Result result = pad_refresher->RefreshAndWait(kPadThreadWait, allow_recent);
  if (result == PadRefresher::Result::kTimedOut) {
    const u64 timed_out = pad_refresher->counts().timed_out;
    if (timed_out <= 3) {
      REXHID_WARN(
          "SDL pad fresh read: a read waited 2 ms for a refresh round and went on without it ({})",
          timed_out);
    }
  }
}

SDL3InputDriver::SDL3InputDriver() : SettingOwner("hid.sdl") {}

std::string_view SDL3InputDriver::GetName() const {
  return "sdl3";
}

Result<void> SDL3InputDriver::Initialize(IDriverContext& context) {
  REX_TRY_VOID(context.GetSettingsRegistry().Register(*this));
  background_watch_ = background_events.Bind([](const bool& enabled) {
    SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, enabled ? "1" : "0");
  });

  state_ = std::make_shared<State>();
  state_->context = &context;
  state_->running = true;

  std::filesystem::path mappings = mappings_file.Get();
  const bool fresh_read = pad_fresh_read.Get();
  const Result<void> ran =
      context.RunOnUIThread([state = state_, mappings = std::move(mappings), fresh_read]() {
        if (!state->running) {
          return;
        }
        SDL_SetHint(SDL_HINT_NO_SIGNAL_HANDLERS, "1");
        if (!SDL_InitSubSystem(SDL_INIT_EVENTS)) {
          REXHID_ERROR("SDL: failed to init events subsystem: {}", SDL_GetError());
          return;
        }
        state->events_up = true;
        state->pending.reserve(64);
        SDL_AddEventWatch(&State::EventWatch, state.get());

        if (!SDL_InitSubSystem(SDL_INIT_GAMEPAD)) {
          REXHID_ERROR("SDL: failed to init gamepad subsystem: {}", SDL_GetError());
          return;
        }
        state->gamepad_up = true;
        ++state->revision;

        if (fresh_read) {
          PadRefresher::Options options;
          options.refresh = [] { SDL_UpdateGamepads(); };
          options.between_rounds = [state = state.get()] { state->RunPadWork(); };
          options.thread_setup = [] {
            rex::platform::SetCurrentThreadName("Pad refresh");
#if REX_PLATFORM_WIN32
            rex::platform::SetCurrentThreadPriority(rex::platform::ThreadPriority::kAboveNormal);
#endif
          };
          state->pad_refresher = std::make_unique<PadRefresher>(std::move(options));
          if (state->pad_refresher->running()) {
            REXHID_INFO("SDL pad fresh read: on (hid.sdl.pad_fresh_read true)");
          } else {
            REXHID_WARN(
                "SDL pad fresh read: the refresh thread could not start, reads use the background "
                "refresh");
          }
        } else {
          REXHID_INFO("SDL pad fresh read: off (hid.sdl.pad_fresh_read false)");
        }

        if (!mappings.empty()) {
          const std::filesystem::path path =
              mappings.is_relative() ? rex::platform::GetExecutableFolder() / mappings : mappings;
          // SDL reads file names as UTF-8.
          const std::string file_name = rex::string::PathToUTF8(path);
          std::error_code exists_ec;
          if (!std::filesystem::exists(path, exists_ec)) {
            REXHID_WARN("SDL GameControllerDB: file '{}' does not exist{}.", file_name,
                        exists_ec ? ", " + exists_ec.message() : std::string());
          } else {
            const int count = SDL_AddGamepadMappingsFromFile(file_name.c_str());
            if (count < 0) {
              REXHID_ERROR("SDL GameControllerDB: error loading file '{}': {}.", file_name,
                           SDL_GetError());
            } else {
              REXHID_INFO("SDL GameControllerDB: loaded {} mappings.", count);
            }
          }
        }
        REXHID_INFO("SDL input driver initialized");
      });
  if (!ran) {
    state_->running = false;
    state_.reset();
    context.GetSettingsRegistry().Unregister(*this);
    return ran;
  }
  return {};
}

void SDL3InputDriver::Shutdown() {
  if (!state_) {
    return;
  }
  state_->running = false;
  background_watch_.Reset();
  if (state_->pad_refresher) {
    const PadRefresher::Counts counts = state_->pad_refresher->counts();
    const PadRefresher::RoundCost round_cost = PadRefresher::RoundCostOf(counts);
    REXHID_INFO(
        "SDL pad fresh read: {} fresh, {} recent, {} timed out, {} skipped, {} rounds, longest "
        "round {} us, mean {} us, longest start delay {} us",
        counts.fresh, counts.recent, counts.timed_out, counts.skipped, counts.rounds,
        counts.longest_round_us, round_cost.mean_us, counts.longest_start_delay_us);
    if (round_cost.warn) {
      REXHID_WARN(
          "SDL pad fresh read: pad refresh rounds took {} us on average; the game thread waits "
          "that long for the pad every frame",
          round_cost.mean_us);
    }
    state_->pad_refresher->Stop();
    REXHID_INFO("SDL pad fresh read: pad thread stopped");
  }
  state_->context->GetSettingsRegistry().Unregister(*this);
  std::shared_ptr<State> state = std::move(state_);
  const Result<void> ran = state->context->RunOnUIThread([state]() {
    {
      std::lock_guard<std::mutex> order(state->work_mutex);
      for (const auto& [instance, sdl] : state->open_pads) {
        SDL_CloseGamepad(sdl);
      }
      state->open_pads.clear();
      std::lock_guard<std::mutex> guard(state->mutex);
      state->controllers.clear();
      state->work.clear();
    }
    if (state->gamepad_up) {
      SDL_QuitSubSystem(SDL_INIT_GAMEPAD);
      state->gamepad_up = false;
    }
    if (state->events_up) {
      SDL_RemoveEventWatch(&State::EventWatch, state.get());
      SDL_QuitSubSystem(SDL_INIT_EVENTS);
      state->events_up = false;
    }
  });
  if (!ran) {
    REXHID_WARN("SDL input was not stopped, {}", ran.error().message);
  }
}

u64 SDL3InputDriver::GetDeviceRevision() const {
  if (!state_) {
    return 0;
  }
  if (state_->pad_refresher) {
    state_->PumpAsync();
  } else {
    state_->Pump();
  }
  return state_->revision.load();
}

void SDL3InputDriver::EnumerateDevices(std::vector<PadDevice>& out) {
  out.clear();
  if (!state_ || !state_->gamepad_up) {
    return;
  }
  if (state_->pad_refresher) {
    state_->PumpAsync();
  } else {
    state_->Pump();
  }
  auto guard = state_->DrainAndLock();
  for (const State::Controller& controller : state_->controllers) {
    // Pads found together are listed together: which user each one gets depends on it.
    if (std::ranges::none_of(state_->controllers, [&](const State::Controller& other) {
          return other.batch == controller.batch && !other.sdl;
        })) {
      out.push_back(controller.device);
    }
  }
}

Result<PadState> SDL3InputDriver::GetDeviceState(PadDeviceID id) {
  if (!state_ || !state_->gamepad_up) {
    return std::unexpected(NotConnected());
  }
  if (state_->pad_refresher) {
    bool allow_recent = true;
    const u64 rounds_before = state_->pad_refresher->counts().rounds;
    if (rounds_before != 0) {
      std::lock_guard<std::mutex> lock(state_->mutex);
      const State::Controller* controller = state_->FindByID(id);
      if (controller && controller->last_read_round == rounds_before) {
        allow_recent = false;
      }
    }
    state_->WaitForFreshPads(allow_recent);
    state_->PumpAsync();
  } else {
    state_->Pump();
  }
  auto guard = state_->DrainAndLock();
  State::Controller* controller = state_->FindByID(id);
  if (!controller) {
    return std::unexpected(NotConnected());
  }
  if (state_->pad_refresher) {
    controller->last_read_round = state_->pad_refresher->counts().rounds;
  }
  return controller->state;
}

Result<PadState> SDL3InputDriver::TryGetDeviceState(PadDeviceID id) {
  if (!state_ || !state_->gamepad_up) {
    return std::unexpected(NotConnected());
  }
  state_->PumpAsync();
  std::unique_lock<std::mutex> guard(state_->mutex, std::try_to_lock);
  if (!guard.owns_lock()) {
    return Err<PadState>(ErrorCategory::kRuntime, "the pad driver is busy", kBusyErrorCode);
  }
  state_->ProcessPendingLocked();
  if (state_->work_waits) {
    guard.unlock();
    state_->StartPadWork();
    guard.lock();
  }
  const State::Controller* controller = state_->FindByID(id);
  if (!controller) {
    return std::unexpected(NotConnected());
  }
  return controller->state;
}

u16 SDL3InputDriver::TakeDevicePresses(PadDeviceID id) {
  if (!state_ || !state_->gamepad_up) {
    return 0;
  }
  auto guard = state_->DrainAndLock();
  State::Controller* controller = state_->FindByID(id);
  if (!controller) {
    return 0;
  }
  return std::exchange(controller->presses, u16{0});
}

Result<PadCapabilities> SDL3InputDriver::GetDeviceCapabilities(PadDeviceID id) {
  if (!state_ || !state_->gamepad_up) {
    return std::unexpected(NotConnected());
  }
  if (state_->pad_refresher) {
    state_->PumpAsync();
  } else {
    state_->Pump();
  }
  auto guard = state_->DrainAndLock();
  const State::Controller* controller = state_->FindByID(id);
  if (!controller) {
    return std::unexpected(NotConnected());
  }

  return controller->caps;
}

Result<void> SDL3InputDriver::SetDeviceVibration(PadDeviceID id, const PadVibration& vibration) {
  if (!state_ || !state_->gamepad_up) {
    return std::unexpected(NotConnected());
  }
  if (state_->pad_refresher) {
    state_->PumpAsync();
  } else {
    state_->Pump();
  }
  auto guard = state_->DrainAndLock();
  State::Controller* controller = state_->FindByID(id);
  if (!controller) {
    return std::unexpected(NotConnected());
  }
  controller->vibration = vibration;
  controller->vibration_waits = true;
  state_->work_waits = true;
  guard.unlock();
  state_->StartPadWork();
  guard.lock();
  // With a pad thread this is its answer to the vibration before.
  controller = state_->FindByID(id);
  if (controller && controller->vibration_refused) {
    return Err(ErrorCategory::kPlatform, "the pad refused the vibration");
  }
  return {};
}

std::string_view SDL3InputProvider::GetName() const {
  return "rexhid-sdl3";
}

Result<void> SDL3InputProvider::Connect(IInterfaceFactory&) {
  rex::memory::SetTagName(rex::hid::kHID, "HID");
  return {};
}

void SDL3InputProvider::Disconnect() {}

Result<void> SDL3InputProvider::Init() {
  return Ok();
}

void SDL3InputProvider::Shutdown() {}

namespace {

std::unique_ptr<IDriver> CreateSDL3() {
  return std::make_unique<SDL3InputDriver>();
}

constexpr std::array<DriverRegistration, 1> kDrivers = {
    DriverRegistration{DriverType::kInput, "sdl3", {}, &CreateSDL3}};

}  // namespace

std::span<const DriverRegistration> SDL3InputProvider::GetDrivers() const {
  return kDrivers;
}

}  // namespace rex::hid::sdl3

REX_DECLARE_MODULE(rex::hid::sdl3::SDL3InputProvider)
