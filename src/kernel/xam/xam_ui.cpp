/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <rex/logging.h>
#include <rex/runtime.h>
#include <rex/string.h>
#include <rex/string/util.h>
#include <rex/system/flags.h>
#include <rex/system/kernel_state.h>

#include <fmt/format.h>
#include <imgui.h>

#include <array>
#include <string>
#include <vector>

REXCVAR_DEFINE_BOOL(headless, false, "Kernel",
                    "Don't display any UI, using defaults for prompts as needed");
#include <rex/kernel/xam/private.h>
#include <rex/hook.h>
#include <rex/input/box_input.h>
#include <rex/input/input.h>
#include <rex/input/input_system.h>
#include <rex/ui/virtual_key.h>
#include <rex/types.h>
#include <rex/system/xtypes.h>
#include <rex/thread.h>
#include <rex/ui/imgui_dialog.h>
#include <rex/ui/imgui_drawer.h>
#include <rex/ui/window.h>
#include <rex/ui/windowed_app_context.h>
#include <rex/system/xam/live_hooks.h>

namespace rex {
namespace kernel {
namespace xam {
using namespace rex::system;

// TODO(gibbed): This is all one giant WIP that seems to work better than the
// previous immediate synchronous completion of dialogs.
//
// The deferred execution of dialog handling is done in such a way that there is
// a pre-, peri- (completion), and post- callback steps.
//
// pre();
// result = completion();
// CompleteOverlapped(result);
// post();
//
// There are games that are batshit insane enough to wait for the X_OVERLAPPED
// to be completed (ie not X_ERROR_PENDING) before creating a listener to
// receive a notification, which is why we have distinct pre- and post- steps.
//
// We deliberately delay the XN_SYS_UI = false notification to give games time
// to create a listener (if they're insane enough do this).

extern std::atomic<int> xam_dialogs_shown_;

class XamDialog : public rex::ui::ImGuiDialog {
 public:
  // UI thread only (through CallInUIThreadSynchronous), in the one step that registers the
  // waiter: the close callback and the fence are set and the box becomes answerable together
  // (R15). The dialog draws from the frame after its constructor (on the guest's thread) adds it
  // to the drawer, which on the deferred path is 100 ms or more before this step; until it, the
  // box is inert, so an answer can never close and delete it before its waiter exists.
  void Arm(std::function<void()> close_callback, rex::thread::Fence* fence) {
    close_callback_ = std::move(close_callback);
    Then(fence);
    armed_ = true;
  }

 protected:
  XamDialog(rex::ui::ImGuiDrawer* imgui_drawer) : rex::ui::ImGuiDialog(imgui_drawer) {}

  // UI thread only (OnDraw). false: draw, but feed no frame to the box's input, take no button
  // click and no field Enter (R15).
  bool armed() const { return armed_; }

  void OnClose() override {
    if (close_callback_) {
      close_callback_();
    }
  }

 private:
  std::function<void()> close_callback_ = nullptr;
  bool armed_ = false;
};

template <typename T>
X_RESULT xeXamDispatchDialog(T* dialog, std::function<X_RESULT(T*)> close_callback,
                             uint32_t overlapped) {
  auto pre = []() {
    // Broadcast XN_SYS_UI = true
    REX_KERNEL_STATE()->BroadcastNotification(0x9, true);
  };
  auto run = [dialog, close_callback]() -> X_RESULT {
    X_RESULT result;
    rex::thread::Fence fence;
    rex::ui::WindowedAppContext* app_context = REX_KERNEL_STATE()->emulator()->app_context();
    // R15: the guest goes blind and the box becomes answerable in the same UI-thread step that
    // registers the fence; true from CallInUIThreadSynchronous means the step ran.
    if (app_context && app_context->CallInUIThreadSynchronous(
                           [&dialog, &result, &close_callback, &fence]() {
                             ++xam_dialogs_shown_;
                             dialog->Arm([&dialog, &result,
                                          &close_callback]() { result = close_callback(dialog); },
                                         &fence);
                           })) {
      fence.Wait();
      --xam_dialogs_shown_;
    } else {
      delete dialog;
    }
    // dialog should be deleted at this point!
    return result;
  };
  auto post = []() {
    if (!rex::system::overlapped_inline()) {  // (netplay lockstep: no host-time delay)
      rex::thread::Sleep(std::chrono::milliseconds(100));
    }
    // Broadcast XN_SYS_UI = false
    REX_KERNEL_STATE()->BroadcastNotification(0x9, false);
  };
  if (!overlapped) {
    pre();
    auto result = run();
    post();
    return result;
  } else {
    REX_KERNEL_STATE()->CompleteOverlappedDeferred(run, overlapped, pre, post);
    return X_ERROR_IO_PENDING;
  }
}

template <typename T>
X_RESULT xeXamDispatchDialogEx(T* dialog,
                               std::function<X_RESULT(T*, uint32_t&, uint32_t&)> close_callback,
                               uint32_t overlapped) {
  auto pre = []() {
    // Broadcast XN_SYS_UI = true
    REX_KERNEL_STATE()->BroadcastNotification(0x9, true);
  };
  auto run = [dialog, close_callback](uint32_t& extended_error, uint32_t& length) -> X_RESULT {
    rex::ui::WindowedAppContext* app_context = REX_KERNEL_STATE()->emulator()->app_context();
    X_RESULT result;
    rex::thread::Fence fence;
    // R15, as in xeXamDispatchDialog.
    if (app_context &&
        app_context->CallInUIThreadSynchronous(
            [&dialog, &result, &extended_error, &length, &close_callback, &fence]() {
              ++xam_dialogs_shown_;
              dialog->Arm(
                  [&dialog, &result, &extended_error, &length, &close_callback]() {
                    result = close_callback(dialog, extended_error, length);
                  },
                  &fence);
            })) {
      fence.Wait();
      --xam_dialogs_shown_;
    } else {
      delete dialog;
    }
    // dialog should be deleted at this point!
    return result;
  };
  auto post = []() {
    if (!rex::system::overlapped_inline()) {  // (netplay lockstep: no host-time delay)
      rex::thread::Sleep(std::chrono::milliseconds(100));
    }
    // Broadcast XN_SYS_UI = false
    REX_KERNEL_STATE()->BroadcastNotification(0x9, false);
  };
  if (!overlapped) {
    pre();
    uint32_t extended_error, length;
    auto result = run(extended_error, length);
    post();
    // TODO(gibbed): do something with extended_error/length?
    return result;
  } else {
    REX_KERNEL_STATE()->CompleteOverlappedDeferredEx(run, overlapped, pre, post);
    return X_ERROR_IO_PENDING;
  }
}

X_RESULT xeXamDispatchHeadless(std::function<X_RESULT()> run_callback, uint32_t overlapped) {
  auto pre = []() {
    REXKRNL_DEBUG("xeXamDispatchHeadless: Broadcasting XN_SYS_UI = true");
    // Broadcast XN_SYS_UI = true
    REX_KERNEL_STATE()->BroadcastNotification(0x9, true);
  };
  auto post = []() {
    if (!rex::system::overlapped_inline()) {  // (netplay lockstep: no host-time delay)
      rex::thread::Sleep(std::chrono::milliseconds(100));
    }
    REXKRNL_DEBUG("xeXamDispatchHeadless: Broadcasting XN_SYS_UI = false");
    // Broadcast XN_SYS_UI = false
    REX_KERNEL_STATE()->BroadcastNotification(0x9, false);
  };
  if (!overlapped) {
    pre();
    auto result = run_callback();
    post();
    return result;
  } else {
    REX_KERNEL_STATE()->CompleteOverlappedDeferred(run_callback, overlapped, pre, post);
    return X_ERROR_IO_PENDING;
  }
}

X_RESULT xeXamDispatchHeadlessEx(std::function<X_RESULT(uint32_t&, uint32_t&)> run_callback,
                                 uint32_t overlapped) {
  auto pre = []() {
    // Broadcast XN_SYS_UI = true
    REX_KERNEL_STATE()->BroadcastNotification(0x9, true);
  };
  auto post = []() {
    if (!rex::system::overlapped_inline()) {  // (netplay lockstep: no host-time delay)
      rex::thread::Sleep(std::chrono::milliseconds(100));
    }
    // Broadcast XN_SYS_UI = false
    REX_KERNEL_STATE()->BroadcastNotification(0x9, false);
  };
  if (!overlapped) {
    pre();
    uint32_t extended_error, length;
    auto result = run_callback(extended_error, length);
    post();
    // TODO(gibbed): do something with extended_error/length?
    return result;
  } else {
    REX_KERNEL_STATE()->CompleteOverlappedDeferredEx(run_callback, overlapped, pre, post);
    return X_ERROR_IO_PENDING;
  }
}

u32 XamIsUIActive_entry() {
  return xeXamIsUIActive();
}

// --- Pad, Enter and Esc on the boxes (rex::input::box holds the rules) ---

namespace box = rex::input::box;

namespace {

rex::input::InputSystem* BoxInputSystem() {
  const Runtime* emulator = REX_KERNEL_STATE()->emulator();
  return emulator ? static_cast<rex::input::InputSystem*>(emulator->input_system()) : nullptr;
}

std::string RouteText(const box::Step& step) {
  return step.route == box::Route::kPad ? fmt::format("pad slot {}", step.slot) : "key";
}

// The highlighted button's look (PB5): hovered colour and a 2 px white border.
void PushHighlight() {
  const ImVec4 hovered = ImGui::GetStyleColorVec4(ImGuiCol_ButtonHovered);
  ImGui::PushStyleColor(ImGuiCol_Button, hovered);
  ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(1.0f, 1.0f, 1.0f, 1.0f));
  ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 2.0f);
}
void PopHighlight() {
  ImGui::PopStyleVar();
  ImGui::PopStyleColor(2);
}

// One box's pad and key reading, UI thread only (the box's draw): builds a box::Frame each draw
// from GetRawState (physical buttons) and ImGui's key state, applies the test seam and steps
// box::BoxInput.
class BoxSession {
 public:
  BoxSession(uint32_t user_index, int button_count, uint32_t active_button, int back_button,
             bool moves)
      : user_index_(user_index),
        input_(user_index, button_count, active_button, back_button, moves) {}

  // At the top of every OnDraw: counts draws (frame 1 = the first) and, on the first, reads the
  // test presses (set before any box opens, read on the UI thread only: PB14).
  void NextDraw(rex::input::InputSystem* is) {
    if (frame_ == 0 && is) {
      seam_ = is->TestBoxPresses();
    }
    ++frame_;
  }

  // One step. confirm_key: whether Enter counts this frame (the typing box's field takes it while
  // active, PB13). menu_open: AppMenuOpen() this frame.
  box::Step Tick(rex::input::InputSystem* is, rex::ui::ImGuiDrawer* drawer, bool confirm_key,
                 bool menu_open) {
    box::Frame f;
    for (uint32_t slot = 0; slot < 4 && is; ++slot) {
      rex::input::X_INPUT_STATE raw = {};
      const X_RESULT result = is->GetRawState(slot, &raw);
      if (result == X_ERROR_SUCCESS) {
        f.pads[slot].read = box::PadRead::kOk;
        f.pads[slot].buttons = static_cast<uint16_t>(raw.gamepad.buttons);
        f.pads[slot].lx = static_cast<int16_t>(raw.gamepad.thumb_lx);
      } else if (result == X_ERROR_BUSY) {
        f.pads[slot].read = box::PadRead::kBusy;
      } else {
        f.pads[slot].read = box::PadRead::kGone;
      }
    }
    // A key counts as down only when ImGui has it down and its run began while the drawer listened
    // (PB15).
    auto key = [drawer](ImGuiKey imgui_key, rex::ui::VirtualKey vk) {
      return ImGui::IsKeyDown(imgui_key) && !drawer->KeyStale(vk);
    };
    f.keys.confirm = confirm_key && (key(ImGuiKey_Enter, rex::ui::VirtualKey::kReturn) ||
                                     key(ImGuiKey_KeypadEnter, rex::ui::VirtualKey::kReturn));
    f.keys.back = key(ImGuiKey_Escape, rex::ui::VirtualKey::kEscape);
    f.keys.left = key(ImGuiKey_LeftArrow, rex::ui::VirtualKey::kLeft);
    f.keys.right = key(ImGuiKey_RightArrow, rex::ui::VirtualKey::kRight);
    rex::ui::Window* window = drawer->window();
    f.focus = window && window->HasFocus();
    f.app_menu_open = menu_open;
    // The hold is about physical buttons (PB11, R7): keep the raw reads from before the seam.
    raw_seen_ = f.pads;
    box::ApplyTestSeam(seam_, frame_, user_index_ <= 3 ? static_cast<int>(user_index_) : 0, &f);
    return input_.Update(f);
  }

  // The RAW buttons of `slot` in the last Tick (never the test seam's bits; 0 unless that read was
  // OK), for the box hold: with the seam on and no pad the hold gets 0 and holds nothing (R7).
  uint16_t PadButtons(int slot) const {
    return slot >= 0 && slot <= 3 && raw_seen_[slot].read == box::PadRead::kOk
               ? raw_seen_[slot].buttons
               : uint16_t{0};
  }
  int highlight() const { return input_.highlight(); }
  bool seam_on() const { return !seam_.empty(); }
  // The draw count (1 = the first draw), also the test seam's frame number.
  int frame() const { return frame_; }

 private:
  uint32_t user_index_;
  box::BoxInput input_;
  std::vector<box::TestPress> seam_;
  int frame_ = 0;
  std::array<box::PadSample, 4> raw_seen_{};
};

}  // namespace

class MessageBoxDialog : public XamDialog {
 public:
  // user_index: the guest's (0-3 names the pad; anything else = the first pad pressed).
  // back_button: box::ResolveBack's result (-1 = B / Esc does nothing).
  MessageBoxDialog(rex::ui::ImGuiDrawer* imgui_drawer, std::string title, std::string description,
                   std::vector<std::string> buttons, uint32_t default_button, uint32_t user_index,
                   int back_button)
      : XamDialog(imgui_drawer),
        title_(title),
        description_(description),
        buttons_(std::move(buttons)),
        default_button_(default_button),
        chosen_button_(default_button),
        user_index_(user_index),
        back_button_(back_button),
        session_(user_index, static_cast<int>(buttons_.size()), default_button, back_button,
                 /*moves=*/true) {
    if (!title_.size()) {
      title_ = "Message Box";
    }
  }

  uint32_t chosen_button() const { return chosen_button_; }

  void OnDraw(ImGuiIO& io) override {
    rex::input::InputSystem* is = BoxInputSystem();
    session_.NextDraw(is);
    const bool menu_open = is && is->AppMenuOpen();
    if (!logged_open_) {
      logged_open_ = true;
      REXKRNL_INFO("[xam][box] open \"{}\" user {} buttons {} highlight {} back {}{}", title_,
                   user_index_, buttons_.size(), session_.highlight(),
                   back_button_ >= 0 ? fmt::format("button {}", back_button_) : "nothing",
                   session_.seam_on() ? " test seam on" : "");
    }
    // R15: until armed the box draws but is inert; its first armed Tick is BoxInput's first
    // Update, which only records, so a press made before arming needs a release.
    const bool armed_now = armed();
    if (armed_now && !logged_armed_) {
      logged_armed_ = true;
      REXKRNL_INFO("[xam][box] armed \"{}\" at draw {}", title_, session_.frame());
    }
    if (!has_opened_) {
      ImGui::OpenPopup(title_.c_str());
      has_opened_ = true;
    }
    if (ImGui::BeginPopupModal(title_.c_str(), nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
      if (description_.size()) {
        ImGui::Text("%s", description_.c_str());
      }
      // Pad and keys first, so a press closes the box on the frame it goes down.
      const box::Step step =
          armed_now ? session_.Tick(is, imgui_drawer(), /*confirm_key=*/true, menu_open)
                    : box::Step{};
      if (step.back_ignored && !logged_back_ignored_) {
        logged_back_ignored_ = true;
        REXKRNL_INFO("[xam][box] back press ignored on \"{}\"", title_);
      }
      if (step.press >= 0 && !answered_) {
        if (step.route == box::Route::kPad && is) {
          // Before Close(): the hold is in place before the guest's input turns active (PB11).
          is->StartBoxHold(static_cast<uint32_t>(step.slot), session_.PadButtons(step.slot));
        }
        Answer(step.press, RouteText(step));
      }
      // While the app's menu is over the box, its buttons take neither its pad nav nor the mouse
      // (PB18); before the box is armed they take nothing either (R15).
      const bool buttons_off = menu_open || !armed_now;
      if (buttons_off) {
        ImGui::BeginDisabled();
      }
      for (size_t i = 0; i < buttons_.size(); ++i) {
        const bool highlighted = static_cast<int>(i) == session_.highlight();
        if (highlighted) {
          PushHighlight();
        }
        const bool clicked = ImGui::Button(buttons_[i].c_str());
        if (highlighted) {
          PopHighlight();
        }
        if (clicked && !buttons_off && !answered_) {
          Answer(static_cast<int>(i), "mouse");
        }
        ImGui::SameLine();
      }
      if (buttons_off) {
        ImGui::EndDisabled();
      }
      ImGui::Spacing();
      ImGui::Spacing();
      ImGui::EndPopup();
    } else if (!answered_) {
      // Another popup closed this one (the app's menu opened its own at level 0): never answer
      // (PB17). While the menu is open the box waits undrawn, still tracking edges (acting is gated
      // by the menu, PB8); on the first draw with the menu closed it reopens, and that step
      // re-baselines (the menu went from open to closed). Not armed yet: no tick (R15).
      if (menu_open) {
        if (armed_now) {
          session_.Tick(is, imgui_drawer(), /*confirm_key=*/true, menu_open);
        }
      } else {
        has_opened_ = false;
        if (!logged_reopened_) {
          logged_reopened_ = true;
          REXKRNL_INFO("[xam][box] reopened \"{}\" after another popup closed it", title_);
        }
      }
    }
  }

 private:
  // Every close (pad, key or mouse) masks the keys down now (PB12).
  void Answer(int button, const std::string& route) {
    answered_ = true;
    chosen_button_ = static_cast<uint32_t>(button);
    if (rex::input::InputSystem* is = BoxInputSystem()) {
      is->HoldKeysDownNow();
    }
    REXKRNL_INFO("[xam][box] answered button {} by {}", button, route);
    ImGui::CloseCurrentPopup();
    Close();
  }

  bool has_opened_ = false;
  std::string title_;
  std::string description_;
  std::vector<std::string> buttons_;
  uint32_t default_button_ = 0;
  uint32_t chosen_button_ = 0;
  uint32_t user_index_ = 0;
  int back_button_ = -1;
  BoxSession session_;
  bool answered_ = false;
  bool logged_open_ = false;
  bool logged_back_ignored_ = false;
  bool logged_reopened_ = false;
  bool logged_armed_ = false;
};

// https://www.se7ensins.com/forums/threads/working-xshowmessageboxui.844116/
u32 XamShowMessageBoxUI_entry(u32 user_index, mapped_wstring title_ptr, mapped_wstring text_ptr,
                              u32 button_count, mapped_u32 button_ptrs, u32 active_button,
                              u32 flags, mapped_u32 result_ptr, mapped_void overlapped) {
  REXKRNL_DEBUG(
      "XamShowMessageBoxUI({:08X}, {:08X}, {:08X}, {:08X}, {:08X}, {:08X}, {:08X}, {:08X}, {:08X})",
      uint32_t(user_index), title_ptr.guest_address(), text_ptr.guest_address(),
      uint32_t(button_count), button_ptrs.guest_address(), uint32_t(active_button), uint32_t(flags),
      result_ptr.guest_address(), overlapped.guest_address());
  std::string title;
  if (title_ptr) {
    title = rex::string::to_utf8(rex::memory::load_and_swap<std::u16string>(
        REX_KERNEL_MEMORY()->TranslateVirtual(title_ptr.guest_address())));
  } else {
    title = "";  // TODO(gibbed): default title based on flags?
  }

  std::vector<std::string> buttons;
  for (uint32_t i = 0; i < button_count; ++i) {
    uint32_t button_ptr = button_ptrs[i];
    auto button = rex::memory::load_and_swap<std::u16string>(
        REX_KERNEL_MEMORY()->TranslateVirtual(button_ptr));
    buttons.push_back(rex::string::to_utf8(button));
  }

  std::string text = text_ptr ? rex::string::to_utf8(rex::memory::load_and_swap<std::u16string>(
                                    REX_KERNEL_MEMORY()->TranslateVirtual(text_ptr.guest_address())))
                              : "";
  {
    std::string logged_text;
    logged_text.reserve(text.size());
    for (char c : text) {
      if (c == '\n') {
        logged_text += "\\n";
      } else {
        logged_text += c;
      }
    }
    REXKRNL_INFO("XamShowMessageBoxUI title \"{}\" text \"{}\" buttons {}", title, logged_text,
                 buttons.size());
  }

  X_RESULT result;
  if (REXCVAR_GET(headless)) {
    // Auto-pick the focused button.
    auto run = [result_ptr, active_button]() -> X_RESULT {
      *result_ptr = static_cast<uint32_t>(active_button);
      return X_ERROR_SUCCESS;
    };
    result = xeXamDispatchHeadless(run, overlapped.guest_address());
  } else {
    // TODO(benvanik): setup icon states.
    switch (flags & 0xF) {
      case 0:
        // config.pszMainIcon = nullptr;
        break;
      case 1:
        // config.pszMainIcon = TD_ERROR_ICON;
        break;
      case 2:
        // config.pszMainIcon = TD_WARNING_ICON;
        break;
      case 3:
        // config.pszMainIcon = TD_INFORMATION_ICON;
        break;
    }
    auto close = [result_ptr](MessageBoxDialog* dialog) -> X_RESULT {
      *result_ptr = dialog->chosen_button();
      return X_ERROR_SUCCESS;
    };
    const Runtime* emulator = REX_KERNEL_STATE()->emulator();
    ui::ImGuiDrawer* imgui_drawer = emulator->imgui_drawer();
    if (imgui_drawer) {
      // The app's B / Esc rule for this box (ReXApp::OnMessageBoxBack), asked here on the guest's
      // thread while title, text and buttons are alive.
      rex::input::InputSystem* is = BoxInputSystem();
      const box::BoxInfo info{title, text, &buttons, uint32_t(user_index)};
      const int back_button =
          box::ResolveBack(is ? is->MessageBoxBack(info) : box::BackAnswer::Default(),
                           static_cast<int>(buttons.size()));
      result = xeXamDispatchDialog<MessageBoxDialog>(
          new MessageBoxDialog(imgui_drawer, title, text, buttons, active_button,
                               uint32_t(user_index), back_button),
          close, overlapped.guest_address());
    } else {
      // Fallback to headless if no drawer available
      auto run = [result_ptr, active_button]() -> X_RESULT {
        *result_ptr = static_cast<uint32_t>(active_button);
        return X_ERROR_SUCCESS;
      };
      result = xeXamDispatchHeadless(run, overlapped.guest_address());
    }
  }
  return result;
}

class KeyboardInputDialog : public XamDialog {
 public:
  // user_index: the guest's (0-3 names the pad; anything else = the first pad pressed).
  KeyboardInputDialog(rex::ui::ImGuiDrawer* imgui_drawer, std::string title,
                      std::string description, std::string default_text, size_t max_length,
                      uint32_t user_index)
      : XamDialog(imgui_drawer),
        title_(title),
        description_(description),
        default_text_(default_text),
        max_length_(max_length),
        text_buffer_(),
        // OK and Cancel; the highlight stays on OK; B / Esc = Cancel (PB13).
        session_(user_index, 2, 0, 1, /*moves=*/false) {
    if (!title_.size()) {
      if (!description_.size()) {
        title_ = "Keyboard Input";
      } else {
        title_ = description_;
        description_ = "";
      }
    }
    text_ = default_text;
    text_buffer_.resize(max_length);
    rex::string::util_copy_truncating(text_buffer_.data(), default_text_, text_buffer_.size());
  }

  const std::string& text() const { return text_; }
  bool cancelled() const { return cancelled_; }

  void OnDraw(ImGuiIO& io) override {
    rex::input::InputSystem* is = BoxInputSystem();
    session_.NextDraw(is);
    const bool menu_open = is && is->AppMenuOpen();
    // R15: until armed the box draws (the field takes typing) but answers nothing: no tick, no
    // button click, no field Enter.
    const bool armed_now = armed();
    if (armed_now && !logged_armed_) {
      logged_armed_ = true;
      REXKRNL_INFO("[xam][box] typing box armed \"{}\" at draw {}", title_, session_.frame());
    }
    bool first_draw = false;
    if (!has_opened_) {
      ImGui::OpenPopup(title_.c_str());
      has_opened_ = true;
      first_draw = true;
    }
    if (ImGui::BeginPopupModal(title_.c_str(), nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
      if (description_.size()) {
        ImGui::TextWrapped("%s", description_.c_str());
      }
      if (first_draw) {
        ImGui::SetKeyboardFocusHere();
      }
      const bool entered = ImGui::InputText("##body", text_buffer_.data(), text_buffer_.size(),
                                            ImGuiInputTextFlags_EnterReturnsTrue);
      // While the field is active its own Enter is the one confirm (PB13).
      const bool field_active = ImGui::IsItemActive();
      // An Enter held from before the box opened (stale, PB15) never answers through the field.
      if (entered && armed_now && !menu_open && !answered_ &&
          !imgui_drawer()->KeyStale(rex::ui::VirtualKey::kReturn)) {
        AnswerOk("key");
      }
      const box::Step step =
          armed_now ? session_.Tick(is, imgui_drawer(), /*confirm_key=*/!field_active, menu_open)
                    : box::Step{};
      if (step.press >= 0 && !answered_) {
        if (step.route == box::Route::kPad && is) {
          // Before Close(): the hold is in place before the guest's input turns active (PB11).
          is->StartBoxHold(static_cast<uint32_t>(step.slot), session_.PadButtons(step.slot));
        }
        if (step.press == 0) {
          AnswerOk(RouteText(step));
        } else {
          AnswerCancel(RouteText(step));
        }
      }
      // While the app's menu is over the box, its buttons take neither its pad nav nor the mouse
      // (PB18); before the box is armed they take nothing either (R15).
      const bool buttons_off = menu_open || !armed_now;
      if (buttons_off) {
        ImGui::BeginDisabled();
      }
      const int highlight = session_.highlight();
      if (highlight == 0) {
        PushHighlight();
      }
      const bool ok_clicked = ImGui::Button("OK");
      if (highlight == 0) {
        PopHighlight();
      }
      if (ok_clicked && !buttons_off && !answered_) {
        AnswerOk("mouse");
      }
      ImGui::SameLine();
      if (highlight == 1) {
        PushHighlight();
      }
      const bool cancel_clicked = ImGui::Button("Cancel");
      if (highlight == 1) {
        PopHighlight();
      }
      if (cancel_clicked && !buttons_off && !answered_) {
        AnswerCancel("mouse");
      }
      if (buttons_off) {
        ImGui::EndDisabled();
      }
      ImGui::Spacing();
      ImGui::EndPopup();
    } else if (!answered_) {
      // Another popup closed this one: never answer; wait while the app's menu is open, then
      // reopen (PB17), as MessageBoxDialog does. Not armed yet: no tick (R15).
      if (menu_open) {
        if (armed_now) {
          session_.Tick(is, imgui_drawer(), /*confirm_key=*/true, menu_open);
        }
      } else {
        has_opened_ = false;
        if (!logged_reopened_) {
          logged_reopened_ = true;
          REXKRNL_INFO("[xam][box] reopened \"{}\" after another popup closed it", title_);
        }
      }
    }
  }

 private:
  // The OK and Cancel answers, one helper each, for the field's Enter, the pad, the keys and the
  // mouse. Every close masks the keys down now (PB12).
  void AnswerOk(const std::string& route) {
    text_ = std::string(text_buffer_.data(), text_buffer_.size());
    cancelled_ = false;
    Finish("OK", route);
  }
  void AnswerCancel(const std::string& route) {
    text_ = "";
    cancelled_ = true;
    Finish("Cancel", route);
  }
  void Finish(const char* answer, const std::string& route) {
    answered_ = true;
    if (rex::input::InputSystem* is = BoxInputSystem()) {
      is->HoldKeysDownNow();
    }
    REXKRNL_INFO("[xam][box] typing box answered {} by {}", answer, route);
    ImGui::CloseCurrentPopup();
    Close();
  }

  bool has_opened_ = false;
  std::string title_;
  std::string description_;
  std::string default_text_;
  size_t max_length_ = 0;
  std::vector<char> text_buffer_;
  std::string text_ = "";
  bool cancelled_ = true;
  BoxSession session_;
  bool answered_ = false;
  bool logged_reopened_ = false;
  bool logged_armed_ = false;
};

// https://www.se7ensins.com/forums/threads/release-how-to-use-xshowkeyboardui-release.906568/
u32 XamShowKeyboardUI_entry(u32 user_index, u32 flags, mapped_wstring default_text,
                            mapped_wstring title, mapped_wstring description, mapped_wstring buffer,
                            u32 buffer_length, mapped_void overlapped) {
  REXKRNL_DEBUG("XamShowKeyboardUI({:08X}, {:08X}, {:08X}, {:08X}, {:08X}, {:08X}, {:08X}, {:08X})",
                uint32_t(user_index), uint32_t(flags), default_text.guest_address(),
                title.guest_address(), description.guest_address(), buffer.guest_address(),
                uint32_t(buffer_length), overlapped.guest_address());
  if (!buffer) {
    return X_ERROR_INVALID_PARAMETER;
  }

  assert_true(overlapped.guest_address() != 0);

  auto buffer_size = static_cast<size_t>(buffer_length) * 2;

  X_RESULT result;
  if (REXCVAR_GET(headless)) {
    auto run = [default_text, buffer, buffer_length, buffer_size]() -> X_RESULT {
      // Redirect default_text back into the buffer.
      if (!default_text) {
        std::memset(buffer, 0, buffer_size);
      } else {
        rex::string::util_copy_and_swap_truncating(buffer, default_text.value(), buffer_length);
      }
      return X_ERROR_SUCCESS;
    };
    result = xeXamDispatchHeadless(run, overlapped.guest_address());
  } else {
    auto close = [buffer, buffer_length](KeyboardInputDialog* dialog, uint32_t& extended_error,
                                         uint32_t& length) -> X_RESULT {
      if (dialog->cancelled()) {
        extended_error = X_ERROR_CANCELLED;
        length = 0;
        return X_ERROR_SUCCESS;
      } else {
        // Zero the output buffer.
        auto text = rex::string::to_utf16(dialog->text());
        rex::string::util_copy_and_swap_truncating(buffer, text, buffer_length);
        extended_error = X_ERROR_SUCCESS;
        length = 0;
        return X_ERROR_SUCCESS;
      }
    };
    const Runtime* emulator = REX_KERNEL_STATE()->emulator();
    ui::ImGuiDrawer* imgui_drawer = emulator->imgui_drawer();

    // Read and convert title/description/default_text from guest memory as utf16 to utf8 strings
    std::string title_str = title
                                ? rex::string::to_utf8(rex::memory::load_and_swap<std::u16string>(
                                      REX_KERNEL_MEMORY()->TranslateVirtual(title.guest_address())))
                                : "";
    std::string desc_str =
        description ? rex::string::to_utf8(rex::memory::load_and_swap<std::u16string>(
                          REX_KERNEL_MEMORY()->TranslateVirtual(description.guest_address())))
                    : "";
    std::string def_text_str =
        default_text ? rex::string::to_utf8(rex::memory::load_and_swap<std::u16string>(
                           REX_KERNEL_MEMORY()->TranslateVirtual(default_text.guest_address())))
                     : "";

    if (imgui_drawer) {
      uint32_t buffer_length_safe = buffer_length + 1;  // +1 for null terminator, just in case
      result = xeXamDispatchDialogEx<KeyboardInputDialog>(
          new KeyboardInputDialog(imgui_drawer, title_str, desc_str, def_text_str,
                                  buffer_length_safe, uint32_t(user_index)),
          close, overlapped.guest_address());
    } else {
      // Fallback to headless
      auto run = [default_text, buffer, buffer_length, buffer_size]() -> X_RESULT {
        if (!default_text) {
          std::memset(buffer, 0, buffer_size);
        } else {
          rex::string::util_copy_and_swap_truncating(buffer, default_text.value(), buffer_length);
        }
        return X_ERROR_SUCCESS;
      };
      result = xeXamDispatchHeadless(run, overlapped.guest_address());
    }
  }
  return result;
}

u32 XamShowDeviceSelectorUI_entry(u32 user_index, u32 content_type, u32 content_flags,
                                  u64 total_requested, mapped_u32 device_id_ptr,
                                  mapped_void overlapped) {
  REXKRNL_DEBUG("XamShowDeviceSelectorUI({:08X}, {:08X}, {:08X}, {:016X}, {:08X}, {:08X})",
                uint32_t(user_index), uint32_t(content_type), uint32_t(content_flags),
                uint64_t(total_requested), device_id_ptr.guest_address(),
                overlapped.guest_address());
  return xeXamDispatchHeadless(
      [device_id_ptr]() -> X_RESULT {
        // NOTE: 0x00000001 is our dummy device ID from xam_content.cc
        *device_id_ptr = 0x00000001;
        return X_ERROR_SUCCESS;
      },
      overlapped.guest_address());
}

void XamShowDirtyDiscErrorUI_entry(u32 user_index) {
  REXKRNL_ERROR("XamShowDirtyDiscErrorUI called! user_index={}", uint32_t(user_index));
  REXKRNL_ERROR("This indicates a disc/file read error - check that all game files exist");

  const Runtime* emulator = REX_KERNEL_STATE()->emulator();
  ui::ImGuiDrawer* imgui_drawer = emulator->imgui_drawer();
  if (imgui_drawer) {
    xeXamDispatchDialog<MessageBoxDialog>(
        new MessageBoxDialog(imgui_drawer, "Disc Read Error",
                             "There's been an issue reading content from the game disc.\nThis is "
                             "likely caused by bad or unimplemented file IO calls.",
                             {"OK"}, 0, /*user_index=*/0xFF, box::DefaultBackButton(1)),
        [](MessageBoxDialog*) -> X_RESULT { return X_ERROR_SUCCESS; }, 0);
  } else {
    // No UI available - log prominently and pause to let user see the error
    REXKRNL_ERROR("===========================================");
    REXKRNL_ERROR("FATAL: Disc Read Error (no UI to display)");
    REXKRNL_ERROR("Check that all game content files are present");
    REXKRNL_ERROR("Missing files or bad mounts cause this error");
    REXKRNL_ERROR("===========================================");
  }
  // This is death, and should never return.
  // TODO(benvanik): cleaner exit.
  exit(1);
}

u32 XamShowPartyUI_entry(u32 r3, u32 r4) {
  return X_ERROR_FUNCTION_FAILED;
}

u32 XamShowCommunitySessionsUI_entry(u32 r3, u32 r4) {
  return X_ERROR_FUNCTION_FAILED;
}

// r3-r10 are not used; they are declared (unnamed) so the call log shows them raw (retail online
// proof, live_hooks.h): HostToGuestFunction reads them from the registers only.
uint32_t XamShowMessageBoxUIEx_entry(u32 /*r3*/, u32 /*r4*/, u32 /*r5*/, u32 /*r6*/, u32 /*r7*/,
                                     u32 /*r8*/, u32 /*r9*/, u32 /*r10*/) {
  // TODO(tomc): implement properly
  static bool warned = false;
  if (!warned) {
    REXKRNL_WARN("[STUB] XamShowMessageBoxUIEx - not implemented");
    warned = true;
  }
  return 0;
}

}  // namespace xam
}  // namespace kernel
}  // namespace rex

REX_EXPORT(__imp__XamIsUIActive, rex::kernel::xam::XamIsUIActive_entry)
REX_LIVE_EXPORT(__imp__XamShowMessageBoxUI, rex::kernel::xam::XamShowMessageBoxUI_entry, kUi)
REX_LIVE_EXPORT(__imp__XamShowKeyboardUI, rex::kernel::xam::XamShowKeyboardUI_entry, kUi)
REX_LIVE_EXPORT(__imp__XamShowDeviceSelectorUI, rex::kernel::xam::XamShowDeviceSelectorUI_entry,
                kUi)
REX_LIVE_EXPORT(__imp__XamShowDirtyDiscErrorUI, rex::kernel::xam::XamShowDirtyDiscErrorUI_entry,
                kUi)
REX_EXPORT(__imp__XamShowPartyUI, rex::kernel::xam::XamShowPartyUI_entry)
REX_EXPORT(__imp__XamShowCommunitySessionsUI, rex::kernel::xam::XamShowCommunitySessionsUI_entry)
REX_LIVE_EXPORT(__imp__XamShowMessageBoxUIEx, rex::kernel::xam::XamShowMessageBoxUIEx_entry, kUi)

REX_EXPORT_STUB(__imp__XamIsGuideDisabled);
REX_EXPORT_STUB(__imp__XamIsMessageBoxActive);
REX_EXPORT_STUB(__imp__XamIsNuiUIActive);
REX_EXPORT_STUB(__imp__XamIsSysUiInvokedByTitle);
REX_EXPORT_STUB(__imp__XamIsSysUiInvokedByXenonButton);
REX_EXPORT_STUB(__imp__XamIsUIThread);
REX_EXPORT_STUB(__imp__XamNavigate);
REX_EXPORT_STUB(__imp__XamNavigateBack);
REX_EXPORT_STUB(__imp__XamOverrideHudOpenType);
REX_EXPORT_STUB(__imp__XamShowAchievementDetailsUI);
REX_EXPORT_STUB(__imp__XamShowAchievementsUI);
REX_EXPORT_STUB(__imp__XamShowAchievementsUIEx);
REX_EXPORT_STUB(__imp__XamShowAndWaitForMessageBoxEx);
REX_EXPORT_STUB(__imp__XamShowAvatarAwardGamesUI);
REX_EXPORT_STUB(__imp__XamShowAvatarAwardsUI);
REX_EXPORT_STUB(__imp__XamShowAvatarMiniCreatorUI);
REX_EXPORT_STUB(__imp__XamShowBadDiscErrorUI);
REX_EXPORT_STUB(__imp__XamShowBeaconsUI);
REX_EXPORT_STUB(__imp__XamShowBrandedKeyboardUI);
REX_EXPORT_STUB(__imp__XamShowChangeGamerTileUI);
REX_EXPORT_STUB(__imp__XamShowComplaintUI);
REX_EXPORT_STUB(__imp__XamShowCreateProfileUI);
REX_EXPORT_STUB(__imp__XamShowCreateProfileUIEx);
REX_EXPORT_STUB(__imp__XamShowCsvTransitionUI);
REX_EXPORT_STUB(__imp__XamShowCustomMessageComposeUI);
REX_EXPORT_STUB(__imp__XamShowCustomPlayerListUI);
REX_EXPORT_STUB(__imp__XamShowDirectAcquireUI);
REX_EXPORT_STUB(__imp__XamShowEditProfileUI);
REX_EXPORT_STUB(__imp__XamShowFirstRunWelcomeUI);
REX_EXPORT_STUB(__imp__XamShowFitnessBodyProfileUI);
REX_EXPORT_STUB(__imp__XamShowFitnessClearUI);
REX_EXPORT_STUB(__imp__XamShowFitnessWarnAboutPrivacyUI);
REX_EXPORT_STUB(__imp__XamShowFitnessWarnAboutTimeUI);
REX_EXPORT_STUB(__imp__XamShowFofUI);
REX_EXPORT_STUB(__imp__XamShowForcedNameChangeUI);
REX_EXPORT_STUB(__imp__XamShowFriendRequestUI);
REX_EXPORT_STUB(__imp__XamShowFriendsUI);
REX_EXPORT_STUB(__imp__XamShowFriendsUIp);
REX_EXPORT_STUB(__imp__XamShowGameInviteUI);
REX_EXPORT_STUB(__imp__XamShowGameVoiceChannelUI);
REX_EXPORT_STUB(__imp__XamShowGamerCardUI);
REX_LIVE_EXPORT_STUB(__imp__XamShowGamerCardUIForXUID)
REX_EXPORT_STUB(__imp__XamShowGamerCardUIForXUIDp);
REX_EXPORT_STUB(__imp__XamShowGamesUI);
REX_EXPORT_STUB(__imp__XamShowGenericOnlineAppUI);
REX_EXPORT_STUB(__imp__XamShowGoldUpgradeUI);
REX_EXPORT_STUB(__imp__XamShowGraduateUserUI);
REX_EXPORT_STUB(__imp__XamShowGuideUI);
REX_EXPORT_STUB(__imp__XamShowJoinPartyUI);
REX_EXPORT_STUB(__imp__XamShowJoinSessionByIdInProgressUI);
REX_EXPORT_STUB(__imp__XamShowJoinSessionInProgressUI);
REX_EXPORT_STUB(__imp__XamShowKeyboardUIMessenger);
REX_EXPORT_STUB(__imp__XamShowLiveSignupUI);
REX_EXPORT_STUB(__imp__XamShowLiveUpsellUI);
REX_EXPORT_STUB(__imp__XamShowLiveUpsellUIEx);
REX_EXPORT_STUB(__imp__XamShowMarketplaceDownloadItemsUI);
REX_EXPORT_STUB(__imp__XamShowMarketplaceGetOrderReceipts);
REX_EXPORT_STUB(__imp__XamShowMarketplacePurchaseOrderUI);
REX_EXPORT_STUB(__imp__XamShowMarketplacePurchaseOrderUIEx);
REX_EXPORT_STUB(__imp__XamShowMarketplaceUI);
REX_EXPORT_STUB(__imp__XamShowMarketplaceUIEx);
REX_EXPORT_STUB(__imp__XamShowMessageBox);
REX_EXPORT_STUB(__imp__XamShowMessageComposeUI);
REX_EXPORT_STUB(__imp__XamShowMessagesUI);
REX_EXPORT_STUB(__imp__XamShowMessagesUIEx);
REX_EXPORT_STUB(__imp__XamShowMessengerUI);
REX_EXPORT_STUB(__imp__XamShowMultiplayerUpgradeUI);
REX_EXPORT_STUB(__imp__XamShowNetworkStorageSyncUI);
REX_EXPORT_STUB(__imp__XamShowNuiAchievementsUI);
REX_EXPORT_STUB(__imp__XamShowNuiCommunitySessionsUI);
REX_EXPORT_STUB(__imp__XamShowNuiControllerRequiredUI);
REX_EXPORT_STUB(__imp__XamShowNuiDeviceSelectorUI);
REX_EXPORT_STUB(__imp__XamShowNuiDirtyDiscErrorUI);
REX_EXPORT_STUB(__imp__XamShowNuiFriendRequestUI);
REX_EXPORT_STUB(__imp__XamShowNuiFriendsUI);
REX_EXPORT_STUB(__imp__XamShowNuiGameInviteUI);
REX_EXPORT_STUB(__imp__XamShowNuiGamerCardUIForXUID);
REX_EXPORT_STUB(__imp__XamShowNuiGamesUI);
REX_EXPORT_STUB(__imp__XamShowNuiGuideUI);
REX_EXPORT_STUB(__imp__XamShowNuiHardwareRequiredUI);
REX_EXPORT_STUB(__imp__XamShowNuiJoinSessionInProgressUI);
REX_EXPORT_STUB(__imp__XamShowNuiMarketplaceDownloadItemsUI);
REX_EXPORT_STUB(__imp__XamShowNuiMarketplaceUI);
REX_EXPORT_STUB(__imp__XamShowNuiMessageBoxUI);
REX_EXPORT_STUB(__imp__XamShowNuiMessagesUI);
REX_EXPORT_STUB(__imp__XamShowNuiPartyUI);
REX_EXPORT_STUB(__imp__XamShowNuiSigninUI);
REX_EXPORT_STUB(__imp__XamShowNuiVideoRichPresenceUI);
REX_EXPORT_STUB(__imp__XamShowOptionalMediaUpdateRequiredUI);
REX_EXPORT_STUB(__imp__XamShowOptionalMediaUpdateRequiredUIEx);
REX_EXPORT_STUB(__imp__XamShowOptionsUI);
REX_EXPORT_STUB(__imp__XamShowPamUI);
REX_EXPORT_STUB(__imp__XamShowPartyInviteUI);
REX_EXPORT_STUB(__imp__XamShowPartyJoinInProgressUI);
REX_EXPORT_STUB(__imp__XamShowPasscodeVerifyUI);
REX_EXPORT_STUB(__imp__XamShowPasscodeVerifyUIEx);
REX_EXPORT_STUB(__imp__XamShowPaymentOptionsUI);
REX_EXPORT_STUB(__imp__XamShowPersonalizationUI);
REX_EXPORT_STUB(__imp__XamShowPlayerReviewUI);
REX_EXPORT_STUB(__imp__XamShowPlayersUI);
REX_EXPORT_STUB(__imp__XamShowPrivateChatInviteUI);
REX_EXPORT_STUB(__imp__XamShowQuickChatUI);
REX_EXPORT_STUB(__imp__XamShowQuickChatUIp);
REX_EXPORT_STUB(__imp__XamShowQuickLaunchUI);
REX_EXPORT_STUB(__imp__XamShowRecentMessageUI);
REX_EXPORT_STUB(__imp__XamShowRecentMessageUIEx);
REX_EXPORT_STUB(__imp__XamShowReputationUI);
REX_EXPORT_STUB(__imp__XamShowSigninUIEx);
REX_EXPORT_STUB(__imp__XamShowSigninUIp);
REX_EXPORT_STUB(__imp__XamShowSignupCreditCardUI);
REX_EXPORT_STUB(__imp__XamShowSocialPostUI);
REX_EXPORT_STUB(__imp__XamShowStorePickerUI);
REX_EXPORT_STUB(__imp__XamShowTFAUI);
REX_EXPORT_STUB(__imp__XamShowTermsOfUseUI);
REX_EXPORT_STUB(__imp__XamShowUpdaterUI);
REX_EXPORT_STUB(__imp__XamShowVideoChatInviteUI);
REX_EXPORT_STUB(__imp__XamShowVideoRichPresenceUI);
REX_EXPORT_STUB(__imp__XamShowVoiceMailUI);
REX_EXPORT_STUB(__imp__XamShowVoiceSettingsUI);
REX_EXPORT_STUB(__imp__XamShowWhatsOnUI);
REX_EXPORT_STUB(__imp__XamShowWordRegisterUI);
REX_EXPORT_STUB(__imp__XamSysUiDisableAutoClose);
