// Host test for the upload segment tracker (src/gpu/xenos/upload_segment.h). Built and run by
// run_upload_segment_test.bat; no CMake, no Catch2. The last line is
// "upload_segment host test: N checks, F failures" and the exit code is 1 when F > 0.
//
// The main test is a model: random guest writes (some missed by the write watch), page requests, draws and GPU writes
// are recorded twice, once with each copy at its request (today's order) and once with copies hoisted to the segment's
// batch. Both streams then run against a simulated GPU buffer, and every draw must read the same bytes in both. The
// oracle is the immediate stream, which does not use the tracker. The model follows D3D12SharedMemory::UploadRanges and
// IssueDraw: the bytes are captured at request time, and reads are noted when the draw is recorded.
//
// Two wrong recordings are run as controls, and must be caught by the same comparison: no read tracking at all, and
// reads noted at request time instead of when the draw is recorded.

#include <cstdint>
#include <cstdio>
#include <random>
#include <utility>
#include <vector>

#include "gpu/xenos/upload_segment.h"

using rex::gpu::UploadSegment;
using Reason = UploadSegment::CloseReason;

static int g_checks = 0;
static int g_failures = 0;
#define CHECK(cond)                                               \
  do {                                                            \
    ++g_checks;                                                   \
    if (!(cond)) {                                                \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::fflush(stdout);                                        \
      ++g_failures;                                               \
    }                                                             \
  } while (0)

namespace {

constexpr uint32_t kPages = 200;  // not a multiple of 64; ranges cross three word borders

enum class Notes { kAtRecording, kNone, kAtRequest };

struct Copy {
  uint32_t page;
  uint32_t bytes;
};

struct Command {
  enum Kind { kCopies, kDraw, kGpuWrite } kind;
  std::vector<Copy> copies;     // kCopies
  std::vector<uint32_t> pages;  // kDraw: pages read; kGpuWrite: pages written
  uint32_t value = 0;           // kGpuWrite
};

struct Result {
  std::vector<uint32_t> reads;   // every page value every draw saw, in order
  std::vector<uint32_t> memory;  // the buffer at the end
  bool overlapping_batch = false;
};

Result Execute(const std::vector<Command>& stream) {
  Result result;
  result.memory.assign(kPages, 0);
  for (const Command& command : stream) {
    switch (command.kind) {
      case Command::kCopies: {
        std::vector<bool> seen(kPages);
        for (const Copy& copy : command.copies) {
          result.overlapping_batch |= seen[copy.page];
          seen[copy.page] = true;
          result.memory[copy.page] = copy.bytes;
        }
      } break;
      case Command::kDraw:
        for (uint32_t page : command.pages) result.reads.push_back(result.memory[page]);
        break;
      case Command::kGpuWrite:
        for (uint32_t page : command.pages) result.memory[page] = command.value;
        break;
    }
  }
  return result;
}

struct Recorder {
  std::vector<Command> immediate;
  std::vector<Command> hoisted;
  UploadSegment segment;
  size_t batch = 0;
  Notes notes;

  explicit Recorder(Notes notes_in) : notes(notes_in) { segment.Initialize(kPages); }

  void Upload(const std::vector<std::pair<uint32_t, uint32_t>>& runs, const std::vector<uint32_t>& guest) {
    Command now{Command::kCopies, {}, {}, 0};
    for (const auto& [first, count] : runs) {
      for (uint32_t p = first; p < first + count; ++p) now.copies.push_back({p, guest[p]});
    }
    immediate.push_back(now);
    for (const auto& [first, count] : runs) {
      Reason reason;
      if (segment.is_open() && segment.Conflicts(first, count, reason)) {
        segment.Close(reason);
        break;
      }
    }
    if (!segment.is_open()) {
      segment.Open();
      batch = hoisted.size();
      hoisted.push_back({Command::kCopies, {}, {}, 0});
    }
    for (const auto& [first, count] : runs) segment.NoteCopy(first, count);
    hoisted[batch].copies.insert(hoisted[batch].copies.end(), now.copies.begin(), now.copies.end());
  }

  void Draw(const std::vector<std::pair<uint32_t, uint32_t>>& ranges) {
    Command draw{Command::kDraw, {}, {}, 0};
    for (const auto& [first, count] : ranges) {
      for (uint32_t p = first; p < first + count; ++p) draw.pages.push_back(p);
      if (notes == Notes::kAtRecording) segment.NoteRead(first, count);
    }
    immediate.push_back(draw);
    hoisted.push_back(draw);
  }

  void GpuWrite(uint32_t first, uint32_t count, uint32_t value) {
    segment.Close(Reason::kGpuAccess);
    Command write{Command::kGpuWrite, {}, {}, value};
    for (uint32_t p = first; p < first + count; ++p) write.pages.push_back(p);
    immediate.push_back(write);
    hoisted.push_back(write);
  }
};

struct ModelTotals {
  uint64_t mismatching_rounds = 0;
  uint64_t overlapping_rounds = 0;
  uint64_t uploads = 0;
  uint64_t segments = 0;
  uint64_t reads = 0;
  uint64_t closed_by_read = 0;
  uint64_t closed_by_copy = 0;
  uint64_t closed_by_gpu = 0;
};

ModelTotals RunModel(Notes notes, uint32_t rounds) {
  ModelTotals totals;
  for (uint32_t round = 0; round < rounds; ++round) {
    std::mt19937 rng(round + 1);
    auto below = [&rng](uint32_t n) { return static_cast<uint32_t>(rng() % n); };
    auto range = [&]() {
      const uint32_t first = below(kPages);
      const uint32_t count = 1 + below(below(8) ? 6 : 140);
      return std::pair<uint32_t, uint32_t>(first, std::min(count, kPages - first));
    };
    Recorder recorder(notes);
    std::vector<uint32_t> guest(kPages);
    std::vector<bool> valid(kPages);
    uint32_t next_value = 1;
    for (uint32_t& value : guest) value = next_value++;
    for (uint32_t step = 0; step < 120; ++step) {
      const uint32_t op = below(100);
      if (op < 35) {
        // A guest write. One in five is missed by the write watch, so the page stays valid with old bytes.
        const auto [first, count] = range();
        const bool seen = below(5) != 0;
        for (uint32_t p = first; p < first + count; ++p) {
          guest[p] = next_value++;
          if (seen) valid[p] = false;
        }
      } else if (op < 38) {
        // The frame-end refresh.
        valid.assign(kPages, false);
      } else if (op < 42) {
        const auto [first, count] = range();
        recorder.GpuWrite(first, count, next_value++);
        for (uint32_t p = first; p < first + count; ++p) valid[p] = true;
      } else {
        // A draw: up to four ranges, each requested on its own; the guest can write between two requests. One range in
        // four is read without a request, as a vertex buffer whose fetch constant did not change.
        std::vector<std::pair<uint32_t, uint32_t>> ranges;
        const uint32_t range_count = 1 + below(4);
        for (uint32_t i = 0; i < range_count; ++i) {
          ranges.push_back(range());
          const auto [first, count] = ranges.back();
          if (below(4) != 0) {
            std::vector<std::pair<uint32_t, uint32_t>> runs;
            for (uint32_t p = first; p < first + count; ++p) {
              if (valid[p]) continue;
              valid[p] = true;
              if (!runs.empty() && runs.back().first + runs.back().second == p) {
                ++runs.back().second;
              } else {
                runs.emplace_back(p, 1);
              }
            }
            if (!runs.empty()) {
              recorder.Upload(runs, guest);
              ++totals.uploads;
            }
          }
          if (notes == Notes::kAtRequest) recorder.segment.NoteRead(first, count);
          if (below(6) == 0) {
            const uint32_t p = first + below(count);
            guest[p] = next_value++;
            valid[p] = false;
          }
        }
        recorder.Draw(ranges);
      }
    }
    const Result expected = Execute(recorder.immediate);
    const Result actual = Execute(recorder.hoisted);
    totals.mismatching_rounds += expected.reads != actual.reads || expected.memory != actual.memory;
    totals.overlapping_rounds += actual.overlapping_batch;
    totals.reads += expected.reads.size();
    totals.segments += recorder.segment.serial();
    totals.closed_by_read += recorder.segment.close_count(Reason::kReadPage);
    totals.closed_by_copy += recorder.segment.close_count(Reason::kCopiedPage);
    totals.closed_by_gpu += recorder.segment.close_count(Reason::kGpuAccess);
  }
  return totals;
}

void TestBorders() {
  std::printf("case: page borders\n");
  UploadSegment segment;
  segment.Initialize(kPages);
  segment.Open();
  segment.NoteRead(63, 2);     // 63 and 64: both sides of a word border
  segment.NoteCopy(130, 60);   // 130..189: ends inside the last word
  Reason reason = Reason::kCount;
  CHECK(!segment.Conflicts(0, 63, reason));
  CHECK(segment.Conflicts(0, 64, reason) && reason == Reason::kReadPage);
  CHECK(segment.Conflicts(64, 1, reason) && reason == Reason::kReadPage);
  CHECK(!segment.Conflicts(65, 65, reason));
  CHECK(segment.Conflicts(65, 66, reason) && reason == Reason::kCopiedPage);
  CHECK(segment.Conflicts(189, 1, reason) && reason == Reason::kCopiedPage);
  CHECK(!segment.Conflicts(190, 10, reason));
  CHECK(segment.Conflicts(0, kPages, reason) && reason == Reason::kReadPage);
  CHECK(!segment.Conflicts(64, 0, reason));
  segment.NoteRead(0, 0xFFFFFFFFu);  // clamped, no overflow
  CHECK(segment.Conflicts(199, 1, reason) && reason == Reason::kReadPage);
}

void TestCloseForgets() {
  std::printf("case: close and reopen\n");
  UploadSegment segment;
  segment.Initialize(131072);  // the product's size: 512 MB of 4 KB pages
  Reason reason;
  segment.NoteRead(5, 1);  // no segment: not tracked
  segment.Open();
  CHECK(segment.serial() == 1);
  CHECK(!segment.Conflicts(5, 1, reason));
  segment.NoteRead(131071, 1);
  segment.NoteCopy(70000, 5000);
  CHECK(segment.Conflicts(131071, 1, reason));
  segment.Close(Reason::kGpuAccess);
  segment.Close(Reason::kGpuAccess);  // closed already: not counted
  CHECK(!segment.is_open());
  CHECK(segment.close_count(Reason::kGpuAccess) == 1);
  segment.Open();
  CHECK(segment.serial() == 2);
  CHECK(!segment.Conflicts(0, 131072, reason));
}

}  // namespace

int main() {
  TestBorders();
  TestCloseForgets();

  constexpr uint32_t kRounds = 4000;
  std::printf("case: hoisted stream against immediate stream\n");
  const ModelTotals model = RunModel(Notes::kAtRecording, kRounds);
  std::printf("  uploads %llu, segments %llu, page reads %llu, closes read %llu copied %llu gpu %llu\n",
              (unsigned long long)model.uploads, (unsigned long long)model.segments, (unsigned long long)model.reads,
              (unsigned long long)model.closed_by_read, (unsigned long long)model.closed_by_copy,
              (unsigned long long)model.closed_by_gpu);
  CHECK(model.mismatching_rounds == 0);
  CHECK(model.overlapping_rounds == 0);
  CHECK(model.segments < model.uploads);  // some uploads did move
  CHECK(model.closed_by_read > 1000 && model.closed_by_copy > 1000 && model.closed_by_gpu > 1000);

  std::printf("case: controls (wrong recordings must differ)\n");
  const ModelTotals none = RunModel(Notes::kNone, 200);
  const ModelTotals at_request = RunModel(Notes::kAtRequest, kRounds);
  std::printf("  mismatching rounds: no read notes %llu of 200, notes at request %llu of %u\n",
              (unsigned long long)none.mismatching_rounds, (unsigned long long)at_request.mismatching_rounds, kRounds);
  CHECK(none.mismatching_rounds > 0);
  CHECK(at_request.mismatching_rounds > 0);

  std::printf("upload_segment host test: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
