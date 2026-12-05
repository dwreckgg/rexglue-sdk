// Host test for rex::gpu::cp_discard (M1 GPU discard swap-ordinal range tracker).
#include <rex/gpu/cp_discard.h>

#include <cstdint>
#include <cstdio>

namespace {

int g_checks = 0;
int g_failures = 0;

void Check(bool ok, const char* expr, int line) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
  }
}

#define CHECK(expr) Check((expr), #expr, __LINE__)

using rex::gpu::cp_discard::DiscardStats;
using rex::gpu::cp_discard::DiscardTracker;

void TestIdleNeverDiscards() {
  DiscardTracker t;
  DiscardTracker::LocalCache cache;
  CHECK(!t.IsDiscarding(1, &cache));
  CHECK(!t.IsDiscarding(2, &cache));
  CHECK(!t.IsDiscarding(100, &cache));
  CHECK(t.SwapsRecorded() == 0);
}

void TestOpenAndCloseRange() {
  DiscardTracker t;
  DiscardTracker::LocalCache cache;
  t.NoteSwapRecorded();  // 1
  t.NoteSwapRecorded();  // 2
  CHECK(t.SwapsRecorded() == 2);

  t.BeginDiscard(0);     // opens [3, UINT64_MAX]
  t.NoteSwapRecorded();  // 3
  t.NoteSwapRecorded();  // 4
  t.NoteSwapRecorded();  // 5
  t.EndDiscard();        // closes [3, 5]

  CHECK(!t.IsDiscarding(1, &cache));
  CHECK(!t.IsDiscarding(2, &cache));
  CHECK(t.IsDiscarding(3, &cache));
  CHECK(t.IsDiscarding(4, &cache));
  CHECK(t.IsDiscarding(5, &cache));
  CHECK(!t.IsDiscarding(6, &cache));
}

void TestEmptyDiscardPopped() {
  DiscardTracker t;
  DiscardTracker::LocalCache cache;
  t.NoteSwapRecorded();  // 1
  t.NoteSwapRecorded();  // 2
  t.BeginDiscard(0);     // opens [3, UINT64_MAX]
  t.EndDiscard();        // 0 swaps recorded -> must pop empty range
  CHECK(!t.IsDiscarding(2, &cache));
  CHECK(!t.IsDiscarding(3, &cache));
  CHECK(!t.IsDiscarding(4, &cache));
  CHECK(t.RangeCount() == 0);
}

void TestDoubleBeginIdempotent() {
  DiscardTracker t;
  DiscardTracker::LocalCache cache;
  t.NoteSwapRecorded();  // 1
  t.BeginDiscard(0);     // opens [2, UINT64_MAX]
  t.NoteSwapRecorded();  // 2
  t.BeginDiscard(0);     // already open: must not add a second open range
  CHECK(t.RangeCount() == 1);
  t.NoteSwapRecorded();  // 3
  t.EndDiscard();        // closes [2, 3]
  CHECK(t.RangeCount() == 1);
  CHECK(!t.IsDiscarding(1, &cache));
  CHECK(t.IsDiscarding(2, &cache));
  CHECK(t.IsDiscarding(3, &cache));
  CHECK(!t.IsDiscarding(4, &cache));
}

void TestMultipleRangesAndPruning() {
  DiscardTracker t;
  DiscardTracker::LocalCache cache;
  t.NoteSwapRecorded();  // 1
  t.BeginDiscard(0);     // opens [2, inf]
  t.NoteSwapRecorded();  // 2
  t.NoteSwapRecorded();  // 3
  t.NoteSwapRecorded();  // 4
  t.EndDiscard();        // [2, 4]
  t.NoteSwapRecorded();  // 5 (drawn)

  // Before pruning (executed = 1), [2, 4] stays while [6, 8] opens.
  t.BeginDiscard(1);     // opens [6, inf], keeps [2, 4]
  CHECK(t.RangeCount() == 2);
  t.NoteSwapRecorded();  // 6
  t.NoteSwapRecorded();  // 7
  t.NoteSwapRecorded();  // 8
  t.EndDiscard();        // [6, 8]
  CHECK(t.IsDiscarding(2, &cache));
  CHECK(t.IsDiscarding(4, &cache));
  CHECK(!t.IsDiscarding(5, &cache));
  CHECK(t.IsDiscarding(6, &cache));
  CHECK(t.IsDiscarding(8, &cache));
  CHECK(!t.IsDiscarding(9, &cache));

  // Executed reached 4: next BeginDiscard(4) prunes [2, 4] and opens [10, inf].
  t.NoteSwapRecorded();  // 9 (drawn)
  t.BeginDiscard(4);
  CHECK(t.RangeCount() == 2);  // [6, 8] + [10, inf]
  CHECK(!t.IsDiscarding(4, &cache));
  CHECK(t.IsDiscarding(6, &cache));
  CHECK(t.IsDiscarding(10, &cache));
  t.EndDiscard();        // empty [10, 9] popped -> only [6, 8] remains
  CHECK(t.RangeCount() == 1);
  CHECK(!t.IsDiscarding(10, &cache));
}

void TestResetClearsOpenAndClosed() {
  DiscardTracker t;
  DiscardTracker::LocalCache cache;
  t.BeginDiscard(0);
  t.NoteSwapRecorded();  // 1
  CHECK(t.IsDiscarding(1, &cache));
  t.Reset();
  CHECK(t.RangeCount() == 0);
  CHECK(!t.IsDiscarding(1, &cache));
  CHECK(!t.IsDiscarding(2, &cache));
}

void TestStatsCounters() {
  DiscardTracker t;
  t.CountFrame();
  t.CountFrame();
  t.CountDraw();
  t.CountDraw();
  t.CountDraw();
  t.CountWait();
  const DiscardStats s = t.Stats();
  CHECK(s.frames == 2);
  CHECK(s.draws == 3);
  CHECK(s.waits == 1);
}

}  // namespace

int main() {
  TestIdleNeverDiscards();
  TestOpenAndCloseRange();
  TestEmptyDiscardPopped();
  TestDoubleBeginIdempotent();
  TestMultipleRangesAndPruning();
  TestResetClearsOpenAndClosed();
  TestStatsCounters();
  std::printf("%s: %d checks, %d failures\n", g_failures == 0 ? "PASSED" : "FAILED", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
