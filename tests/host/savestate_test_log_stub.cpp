// Minimal logger stub for standalone savestate host tests that compile src/base/memory_win.cpp
// without linking rexbase.dll.
#include <rex/logging/log_category.h>

namespace rex::log::detail {

REX_API SlotLevel g_slot_levels[kMaxCategories]{};

REX_API Level ResolveCategoryLevel(const LogCategory&) {
  return Level::kOff;
}

REX_API void WriteArgs(const LogCategory&, Level, std::string_view, std::format_args) noexcept {}

}  // namespace rex::log::detail
