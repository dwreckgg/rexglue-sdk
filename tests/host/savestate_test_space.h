// The rex::savestate host tests' shared parts: the check and group helpers and the guest space (moved here from
// savestate_map_host_test.cpp by T7, unchanged but for `inline`). Each test is its own exe and includes this once.

#pragma once

#include <rex/memory/virtual_memory.h>
#include <rex/memory/map_table.h>
#include <rex/savestate.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace ss = rex::savestate;
namespace mt = rex::memory::map_table;
namespace rm = rex::memory;

inline int g_checks = 0;
inline int g_failures = 0;
inline int g_group_checks = 0;
inline int g_group_failures = 0;
inline const char* g_group = "-";
inline std::string g_groups_done;

#define CHECK(cond, ...)                                       \
  do {                                                         \
    ++g_checks;                                                \
    ++g_group_checks;                                          \
    if (!(cond)) {                                             \
      ++g_failures;                                            \
      ++g_group_failures;                                      \
      std::printf("FAIL [%s] line %d: ", g_group, __LINE__);   \
      std::printf(__VA_ARGS__);                                \
      std::printf("\n");                                       \
      std::fflush(stdout);                                     \
    }                                                          \
  } while (0)

inline void BeginGroup(const char* name) {
  g_group = name;
  g_group_checks = 0;
  g_group_failures = 0;
  std::printf("GROUP %s start\n", name);
}

inline void EndGroup() {
  std::printf("GROUP %s done: %d checks, %d failures\n", g_group, g_group_checks, g_group_failures);
  g_groups_done += g_groups_done.empty() ? "" : ",";
  g_groups_done += g_group;
}

constexpr size_t kMapSize = 0x100000;

// ---------------------------------------------------------------------------------------------------------------
// The guest space, made as Memory::Initialize and Memory::MapViews make it (xmemory.cpp:140-166, 304-321): one
// mapping of 0x11FFFFFFF bytes, reserved and not committed, the nine views of the table, the base tried at 1 << n.

struct Space {
  rm::FileMappingHandle mapping = rm::kFileMappingHandleInvalid;
  uint8_t* virtual_membase = nullptr;
  uint8_t* physical_membase = nullptr;
};

inline bool MapViewsAt(rm::FileMappingHandle mapping, uint8_t* base) {
  const uint64_t granularity_mask = ~uint64_t(rm::GetAllocationGranularity() - 1);
  void* views[mt::kViewCount] = {};
  for (size_t n = 0; n < mt::kViewCount; n++) {
    const mt::ViewRow& row = mt::kViews[n];
    views[n] = rm::MapFileView(mapping, base + row.virtual_address_start,
                               size_t(row.virtual_address_end - row.virtual_address_start + 1),
                               rm::PageAccess::kReadWrite, size_t(row.target_address & granularity_mask));
    if (!views[n]) {
      for (size_t k = 0; k < n; k++) {
        rm::UnmapFileView(mapping, views[k], 0);
      }
      return false;
    }
  }
  return true;
}

// The tag names the mapping (each test passes its own); the host tick keeps two runs apart.
inline bool MakeSpace(Space& space, const char* tag) {
  const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::string name = std::string("rex_savestate_map_test_") + tag + "_" + std::to_string(tick);
  space.mapping = rm::CreateFileMappingHandle(name, 0x11FFFFFFF, rm::PageAccess::kReadWrite, false);
  if (space.mapping == rm::kFileMappingHandleInvalid) {
    std::printf("STOP: the 4.5 GB reserved mapping could not be made\n");
    return false;
  }
  for (size_t n = 32; n < 64; n++) {
    auto base = reinterpret_cast<uint8_t*>(1ull << n);
    if (MapViewsAt(space.mapping, base)) {
      space.virtual_membase = base;
      space.physical_membase = base + 0x100000000ull;
      return true;
    }
  }
  std::printf("STOP: the nine views could not be placed\n");
  return false;
}

inline ss::Setup SetupOf(const Space& space) {
  return ss::Setup{space.virtual_membase, space.physical_membase, space.mapping};
}

// The host address of a guest byte as the generated code reaches it: REX_RAW_ADDR,
// resources/templates/codegen/init_h.inja:105-111 (on Windows, every address from 0xE0000000 up gets 0x1000 more,
// the allocation granularity having rounded the E view's file offset down to 0x100000000).
inline uint8_t* HostOf(const Space& space, uint32_t guest_address) {
#if defined(_WIN32)
  const uint64_t offset = guest_address >= 0xE0000000u ? 0x1000u : 0u;
#else
  const uint64_t offset = 0;
#endif
  return space.virtual_membase + uint64_t(guest_address) + offset;
}

// Commits one 4 KB page at a host address (the mapping is reserved only, as the product's is).
inline bool CommitPage(uint8_t* host) {
  auto page = reinterpret_cast<uint8_t*>(uintptr_t(host) & ~uintptr_t(0xFFF));
  return rm::AllocFixed(page, 0x1000, rm::AllocationType::kCommit, rm::PageAccess::kReadWrite) == page;
}
