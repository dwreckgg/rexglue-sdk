// Unlocked frame rate, Stage 1: the rate choice and the stand-down reasons' names. Pure, header-only; host-tested
// by tests/host/unlocked_host_test.cpp.
#pragma once

#include <cstdint>

namespace rex::graphics::unlocked {

enum class Rate : uint8_t { k60, k120 };

// offered false: the value is not a Stage 1 value (the renderer then runs at 60).
struct RateChoice {
  Rate rate;
  bool offered;
};

// 120 -> {k120, true}; 60 -> {k60, true}; anything else -> {k60, false}.
inline RateChoice ChooseRate(int32_t cvar_value) {
  if (cvar_value == 120) return {Rate::k120, true};
  if (cvar_value == 60) return {Rate::k60, true};
  return {Rate::k60, false};
}

// Why a predicted picture is not shown (the csv's action column names these by StandDownName).
enum class StandDown : uint8_t {
  kNone,
  kOff,
  kScene,
  kNoEarlyPresent,
  kCacheClear,
  kAsyncShaders,
  kPrefetch,
  kPresentVsync,
  kNoHeadroom,
  kNoPrevTick,
  kNoCamera,
  kCut,
  kLate,
  kPassFailed
};

// The number of StandDown enumerators. A new enumerator changes kPassFailed's place or this count, and the
// host test pins both.
inline constexpr uint32_t kStandDownCount = 14;

// What StandDownName returns for a value outside the enumerators.
inline constexpr const char* kStandDownUnknown = "unknown";

// The csv's action text. A switch with no default, compiled with -Wswitch as an error under clang (the product's
// compiler): an enumerator without a case does not build. Out-of-range values get kStandDownUnknown.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic error "-Wswitch"
#endif
inline const char* StandDownName(StandDown reason) {
  switch (reason) {
    case StandDown::kNone:
      return "none";
    case StandDown::kOff:
      return "off";
    case StandDown::kScene:
      return "scene";
    case StandDown::kNoEarlyPresent:
      return "noearly";
    case StandDown::kCacheClear:
      return "cacheclear";
    case StandDown::kAsyncShaders:
      return "async";
    case StandDown::kPrefetch:
      return "prefetch";
    case StandDown::kPresentVsync:
      return "vsync";
    case StandDown::kNoHeadroom:
      return "noheadroom";
    case StandDown::kNoPrevTick:
      return "noprev";
    case StandDown::kNoCamera:
      return "nocamera";
    case StandDown::kCut:
      return "cut";
    case StandDown::kLate:
      return "late";
    case StandDown::kPassFailed:
      return "passfailed";
  }
  return kStandDownUnknown;
}
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

}  // namespace rex::graphics::unlocked
