/**
 * @file        tests/unit/core/thread_pause_region_test.cpp
 * @brief       POSIX-only unit tests for thread pausing (Suspend/Resume)
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

// Built on POSIX only (tests/unit/CMakeLists.txt adds it under if(NOT WIN32)):
// these cases drive the test seams of rex/thread/pause_safe_region.h.

#include <cstdint>
#include <memory>

#include <catch2/catch_test_macros.hpp>
#include <rex/thread.h>
#include <rex/thread/pause_safe_region.h>

#include "thread_test_helpers.h"

namespace seam = rex::thread::test_seam;

// A Suspend whose signal cannot be sent must leave nothing behind: the
// suspend count stays 0 (so a Resume has nothing to undo), the thread keeps
// running, and the next Suspend and Resume work as on a fresh thread.
TEST_CASE("a failed suspend signal leaves no trace", "[thread][lt23-R7]") {
  auto s = std::make_shared<State>();
  auto created = CreateCounting(false, s);
  REQUIRE(created);
  Running thread(std::move(created), s, "R7 a failed suspend signal");
  REQUIRE(MovesWithin(s->counter, 2000ms));

  // Declared after the Running guard, so it is destroyed first: the seam is
  // off again before the guard resumes and waits for the thread.
  struct SeamOff {
    ~SeamOff() { seam::SetSuspendSignalFails(false); }
  } seam_off;
  seam::SetSuspendSignalFails(true);
  uint32_t p = kUnwritten;
  REQUIRE(!thread->Suspend(&p));
  seam::SetSuspendSignalFails(false);
  REQUIRE(p == 0);  // the count before the call was 0

  REQUIRE(!thread->Resume());  // the count is 0 again
  REQUIRE(MovesWithin(s->counter, 2000ms));

  REQUIRE(thread->Suspend());
  REQUIRE_STAYS_STILL(s->counter);
  REQUIRE(thread->Resume());
  REQUIRE(MovesWithin(s->counter, 2000ms));
}
