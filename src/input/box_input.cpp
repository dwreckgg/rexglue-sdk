/**
 * Pad, Enter and Esc on the XAM message boxes: the pure step.
 */

#include <rex/input/box_input.h>

namespace rex::input::box {

namespace {

enum Action { kConfirm = 0, kBack = 1, kMoveLeft = 2, kMoveRight = 3 };

bool Get(bool confirm, bool back, bool left, bool right, int action) {
  switch (action) {
    case kConfirm:
      return confirm;
    case kBack:
      return back;
    case kMoveLeft:
      return left;
    default:
      return right;
  }
}

// Parses decimal digits (no sign, no space) into 1..INT32_MAX; false on anything else.
bool ParseCount(std::string_view text, int* out) {
  if (text.empty()) return false;
  int64_t value = 0;
  for (char c : text) {
    if (c < '0' || c > '9') return false;
    value = value * 10 + (c - '0');
    if (value > INT32_MAX) return false;
  }
  if (value < 1) return false;
  *out = static_cast<int>(value);
  return true;
}

bool ParseHex4(std::string_view text, uint16_t* out) {
  if (text.size() != 4) return false;
  uint16_t value = 0;
  for (char c : text) {
    int digit;
    if (c >= '0' && c <= '9') {
      digit = c - '0';
    } else if (c >= 'A' && c <= 'F') {
      digit = c - 'A' + 10;
    } else if (c >= 'a' && c <= 'f') {
      digit = c - 'a' + 10;
    } else {
      return false;
    }
    value = static_cast<uint16_t>((value << 4) | digit);
  }
  *out = value;
  return true;
}

bool ParseEntry(std::string_view entry, TestPress* out) {
  size_t at = entry.find('@');
  if (at == std::string_view::npos) return false;
  size_t plus = entry.find('+', at + 1);
  if (plus == std::string_view::npos) return false;
  TestPress press{};
  if (!ParseHex4(entry.substr(0, at), &press.bits)) return false;
  if (!ParseCount(entry.substr(at + 1, plus - at - 1), &press.from_frame)) return false;
  if (!ParseCount(entry.substr(plus + 1), &press.frames)) return false;
  *out = press;
  return true;
}

}  // namespace

BackAnswer BackAnswer::Default() {
  return BackAnswer{Kind::kDefault, -1};
}

BackAnswer BackAnswer::Nothing() {
  return BackAnswer{Kind::kNothing, -1};
}

BackAnswer BackAnswer::Press(int button) {
  return BackAnswer{Kind::kPress, button};
}

int DefaultBackButton(int button_count) {
  return button_count >= 1 ? button_count - 1 : -1;
}

int ResolveBack(const BackAnswer& a, int button_count) {
  switch (a.kind) {
    case BackAnswer::Kind::kDefault:
      return DefaultBackButton(button_count);
    case BackAnswer::Kind::kNothing:
      return -1;
    case BackAnswer::Kind::kPress:
      return (a.button >= 0 && a.button < button_count) ? a.button : -1;
  }
  return -1;
}

BoxInput::BoxInput(uint32_t user_index, int button_count, uint32_t active_button, int back_button,
                   bool moves)
    : user_index_(user_index),
      count_(button_count < 0 ? 0 : button_count),
      back_(back_button),
      moves_(moves),
      highlight_(0),
      driving_(user_index < 4 ? static_cast<int>(user_index) : -1) {
  if (count_ > 0) {
    highlight_ = active_button >= static_cast<uint32_t>(count_) ? count_ - 1
                                                                : static_cast<int>(active_button);
  }
}

int BoxInput::highlight() const {
  return highlight_;
}

int BoxInput::driving_slot() const {
  return driving_;
}

Step BoxInput::Update(const Frame& f) {
  // Every control's state this frame. Busy keeps the previous sample (no
  // edge); gone sets every control down until an OK read shows it up.
  std::array<Controls, 4> now{};
  for (size_t s = 0; s < 4; ++s) {
    const PadSample& p = f.pads[s];
    switch (p.read) {
      case PadRead::kOk:
        now[s].confirm = (p.buttons & kA) != 0;
        now[s].back = (p.buttons & kB) != 0;
        now[s].left = (p.buttons & kLeft) != 0 || p.lx < -kStickThreshold;
        now[s].right = (p.buttons & kRight) != 0 || p.lx > kStickThreshold;
        break;
      case PadRead::kBusy:
        now[s] = prev_pads_[s];
        break;
      case PadRead::kGone:
        now[s] = Controls{};
        break;
    }
  }

  // Only an OK read makes an edge (a gone read is "down", never a press).
  std::array<Controls, 4> edge{};
  for (size_t s = 0; s < 4; ++s) {
    if (f.pads[s].read != PadRead::kOk) {
      edge[s] = Controls{false, false, false, false};
      continue;
    }
    edge[s].confirm = now[s].confirm && !prev_pads_[s].confirm;
    edge[s].back = now[s].back && !prev_pads_[s].back;
    edge[s].left = now[s].left && !prev_pads_[s].left;
    edge[s].right = now[s].right && !prev_pads_[s].right;
  }
  const Keys key_edge{f.keys.confirm && !prev_keys_.confirm, f.keys.back && !prev_keys_.back,
                      f.keys.left && !prev_keys_.left, f.keys.right && !prev_keys_.right};

  // Edges are tracked through every gate; only acting is gated. The first
  // frame, and the first after the menu closes or focus returns, records
  // state and acts on none.
  const bool gated = first_ || !f.focus || f.app_menu_open || (f.focus && !prev_focus_) ||
                     (prev_menu_ && !f.app_menu_open);
  prev_pads_ = now;
  prev_keys_ = f.keys;
  prev_focus_ = f.focus;
  prev_menu_ = f.app_menu_open;
  first_ = false;
  if (gated) return Step{};

  // One action per step: confirm, back, Left, Right; within one action the
  // lowest eligible pad slot, then the keys.
  for (int action = kConfirm; action <= kMoveRight; ++action) {
    for (int s = 0; s < 4; ++s) {
      if (driving_ >= 0 && s != driving_) continue;
      const Controls& e = edge[static_cast<size_t>(s)];
      if (Get(e.confirm, e.back, e.left, e.right, action)) {
        driving_ = s;  // a no-player box: the first pad that acts drives it
        return Act(action, Route::kPad, s);
      }
    }
    if (Get(key_edge.confirm, key_edge.back, key_edge.left, key_edge.right, action)) {
      return Act(action, Route::kKey, -1);
    }
  }
  return Step{};
}

Step BoxInput::Act(int action, Route route, int slot) {
  Step step;
  switch (action) {
    case kConfirm:
      if (count_ <= 0) return step;
      step.press = highlight_;
      break;
    case kBack:
      if (back_ >= 0 && back_ < count_) {
        step.press = back_;
      } else {
        step.back_ignored = true;
      }
      break;
    case kMoveLeft:
      if (!moves_ || count_ <= 0 || highlight_ <= 0) return step;
      --highlight_;
      step.moved = true;
      break;
    default:
      if (!moves_ || count_ <= 0 || highlight_ >= count_ - 1) return step;
      ++highlight_;
      step.moved = true;
      break;
  }
  step.route = route;
  step.slot = slot;
  return step;
}

bool HoldEnds(PadRead read, uint16_t raw_buttons, int64_t now_ms, int64_t deadline_ms) {
  if (read == PadRead::kGone) return true;
  if (now_ms > deadline_ms) return true;
  return read == PadRead::kOk && raw_buttons == 0;
}

void HeldKeys::HoldAll(const bool (&down)[256]) {
  for (size_t vk = 0; vk < masked_.size(); ++vk) masked_[vk] = down[vk];
}

void HeldKeys::KeyUp(uint16_t vk) {
  if (vk < masked_.size()) masked_[vk] = false;
}

bool HeldKeys::Masks(uint16_t vk) const {
  return vk < masked_.size() && masked_[vk];
}

std::optional<std::vector<TestPress>> ParseTestPresses(std::string_view text) {
  std::vector<TestPress> presses;
  size_t pos = 0;
  while (true) {
    if (presses.size() == 4) return std::nullopt;  // a fifth entry
    size_t comma = text.find(',', pos);
    std::string_view entry =
        text.substr(pos, comma == std::string_view::npos ? std::string_view::npos : comma - pos);
    TestPress press{};
    if (!ParseEntry(entry, &press)) return std::nullopt;
    presses.push_back(press);
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return presses;
}

uint16_t TestBitsAt(const std::vector<TestPress>& presses, int frame) {
  uint16_t bits = 0;
  for (const TestPress& p : presses) {
    const int64_t from = p.from_frame;
    const int64_t end = from + static_cast<int64_t>(p.frames);
    if (from <= frame && frame < end) bits = static_cast<uint16_t>(bits | p.bits);
  }
  return bits;
}

void ApplyTestSeam(const std::vector<TestPress>& presses, int frame, int read_slot, Frame* f) {
  if (presses.empty() || f == nullptr || read_slot < 0 || read_slot > 3) return;
  PadSample& p = f->pads[static_cast<size_t>(read_slot)];
  if (p.read != PadRead::kOk) {
    p.buttons = 0;
    p.lx = 0;
  }
  p.read = PadRead::kOk;
  p.buttons = static_cast<uint16_t>(p.buttons | TestBitsAt(presses, frame));
  f->focus = true;
}

void KeyRuns::OnKey(uint16_t vk, bool down, bool prev_state) {
  if (vk >= stale_.size()) return;
  if (!down) {
    seen_down_[vk] = false;
    stale_[vk] = false;
  } else if (!prev_state) {
    seen_down_[vk] = true;
    stale_[vk] = false;
  } else if (!seen_down_[vk]) {
    stale_[vk] = true;  // a repeat of a run that began before we listened
  }
}

bool KeyRuns::Stale(uint16_t vk) const {
  return vk < stale_.size() && stale_[vk];
}

void KeyRuns::Reset() {
  seen_down_.fill(false);
  stale_.fill(false);
}

}  // namespace rex::input::box
