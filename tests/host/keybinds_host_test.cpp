// Host test for rex::ui key binds (src/ui/keybinds.cpp): a held key runs its bind once.
// Built and run by run_keybinds_test.bat (clang-cl, no CMake, no Catch2).
//
// keybinds.cpp's one outside call is rex::cvar::RegisterFlag (src/core/cvar.cpp, which needs CLI11
// and toml++). This file defines a stand-in for it, below. Its contract: store the entry and return
// its index (the real one also refuses a duplicate name with nullopt; keybinds.cpp ignores the
// return, and every name here is unique).

#include <rex/cvar.h>
#include <rex/ui/keybinds.h>
#include <rex/ui/ui_event.h>
#include <rex/ui/virtual_key.h>

#include <cstdio>
#include <optional>
#include <vector>

namespace rex::cvar {
static std::vector<FlagEntry>& StandInFlags() {
  static std::vector<FlagEntry> flags;
  return flags;
}
std::optional<size_t> RegisterFlag(FlagEntry entry) {
  StandInFlags().push_back(std::move(entry));
  return StandInFlags().size() - 1;
}
}  // namespace rex::cvar

using rex::ui::KeyEvent;
using rex::ui::VirtualKey;

static int g_failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
      ++g_failures;                                                    \
    }                                                                  \
  } while (0)

// One counter per bind, so a check can also say no other bind ran.
static int g_a = 0, g_b = 0, g_empty = 0, g_unknown = 0;

struct Counts {
  int a, b, empty, unknown;
  bool operator==(const Counts&) const = default;
};
static Counts Now() { return {g_a, g_b, g_empty, g_unknown}; }

struct Sent {
  bool returned;
  bool handled;
};

// A key-down as the window back ends build it: prev_state = the key was already down (window_win.cpp
// lParam bit 30, window_sdl.cpp event.key.repeat).
static Sent Press(VirtualKey vk, bool prev_state) {
  KeyEvent e(nullptr, vk, 1, prev_state, false, false, false, false);
  const bool returned = rex::ui::ProcessKeyEvent(e);
  return {returned, e.is_handled()};
}

static void RegisterAll() {
  rex::ui::RegisterBind("bind_test_a", "A", "test bind A", [] { ++g_a; });
  rex::ui::RegisterBind("bind_test_b", "B", "test bind B", [] { ++g_b; });
  rex::ui::RegisterBind("bind_test_empty", "", "test bind with no key", [] { ++g_empty; });
  rex::ui::RegisterBind("bind_test_unknown", "NotAKeyName", "test bind with an unknown key",
                        [] { ++g_unknown; });
  // The stand-in saw all four (keybinds.cpp registered each as a cvar).
  CHECK(rex::cvar::StandInFlags().size() == 4);
  CHECK(rex::ui::ParseVirtualKey("") == VirtualKey::kNone);
  CHECK(rex::ui::ParseVirtualKey("NotAKeyName") == VirtualKey::kNone);
}

static void TestFirstPressRunsOnce() {
  const Counts before = Now();
  const Sent s = Press(VirtualKey::kA, false);
  CHECK(s.returned);
  CHECK(s.handled);
  CHECK(g_a == before.a + 1);
  CHECK((Now() == Counts{before.a + 1, before.b, before.empty, before.unknown}));
}

static void TestRepeatRunsNothingAndIsConsumed() {
  Press(VirtualKey::kA, false);  // the first press
  const Counts before = Now();
  for (int i = 0; i < 3; ++i) {  // three auto-repeats of the held key
    const Sent s = Press(VirtualKey::kA, true);
    CHECK(s.returned);  // consumed, as a first press is: never falls through to the guest
    CHECK(s.handled);
  }
  CHECK(Now() == before);  // no callback ran, A's included
  // Released and pressed again: a first press again, so it runs.
  const Sent again = Press(VirtualKey::kA, false);
  CHECK(again.returned && again.handled);
  CHECK(g_a == before.a + 1);
}

static void TestNonMatchingKeyUntouched() {
  const Counts before = Now();
  const Sent first = Press(VirtualKey::kC, false);
  CHECK(!first.returned);
  CHECK(!first.handled);
  const Sent repeat = Press(VirtualKey::kC, true);  // a held unbound key is not consumed either
  CHECK(!repeat.returned);
  CHECK(!repeat.handled);
  CHECK(Now() == before);
}

static void TestEmptyAndUnknownNeverMatch() {
  // Both parse to kNone; an event carrying kNone must still match neither (the kNone guard).
  const Counts before = Now();
  const Sent first = Press(VirtualKey::kNone, false);
  CHECK(!first.returned);
  CHECK(!first.handled);
  const Sent repeat = Press(VirtualKey::kNone, true);
  CHECK(!repeat.returned);
  CHECK(!repeat.handled);
  CHECK(g_empty == 0);
  CHECK(g_unknown == 0);
  CHECK(Now() == before);
}

static void TestRepeatIsReadFromTheEventOnly() {
  // A first press of A, then a first press of B, then A arrives marked as a repeat: still a repeat.
  // (A rule that remembers the last key pressed would call this A a new press and run it.)
  Press(VirtualKey::kA, false);
  const Sent b = Press(VirtualKey::kB, false);
  CHECK(b.returned && b.handled);
  const Counts before = Now();
  const Sent a_repeat = Press(VirtualKey::kA, true);
  CHECK(a_repeat.returned);
  CHECK(a_repeat.handled);
  CHECK(Now() == before);
  // And a first press of B right after B's own repeat runs B (nothing is remembered either way).
  Press(VirtualKey::kB, true);
  const Counts before_b = Now();
  Press(VirtualKey::kB, false);
  CHECK(g_b == before_b.b + 1);
}

int main() {
  // Unbuffered, so a crash cannot swallow an earlier FAIL line.
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  RegisterAll();
  TestFirstPressRunsOnce();
  TestRepeatRunsNothingAndIsConsumed();
  TestNonMatchingKeyUntouched();
  TestEmptyAndUnknownNeverMatch();
  TestRepeatIsReadFromTheEventOnly();
  if (g_failures) {
    std::printf("%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("keybinds: all checks passed\n");
  return 0;
}
