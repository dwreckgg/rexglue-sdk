// Host test for the loop seam sequencer (rex/audio/xma/loop_seam.h): which decoded output blocks a looped XMA voice
// plays around each jump from loop_end back to loop_start. Built and run by run_xma_loop_seam_test.bat.
//
// Expected values come from the loop semantics, not from the code: the guest's loop data names CODED subframes
// (128 samples each, 4 per 512-sample frame). A pass plays the loop end frame's subframes 0..loop_subframe_end, then
// the loop start frame's subframes loop_subframe_skip..3 (a skip of 4 or more continues into the frames after it).
// The model counts in 64-sample units (8 per frame; coded subframe s = units 2s and 2s+1).
//
// Decoder model: the SDK feeds FFmpeg's XMA (wmapro) decoder one frame per packet and never flushes it at a jump, and
// its output runs 192 samples (3 units) behind the coded frames: decoding frame k outputs units 5-7 of the frame
// decoded before it (after a jump: the loop end frame), then units 0-4 of k. The 192 is measured, on DOA4's loop
// voices whose loop start is the stream's first frame (Seaside Market, Kyoto in Bloom): their content ends 64
// samples before a 256-sample lag's end cut and starts 64 samples after the stream's silent first output, so only a
// lag of 184-200 samples splices content to content (ou_runs/amb/asl_lag_sweep_m6_fine.txt), and in that sweep
// Market's other loop dips at a lag above 200. The sweep cut at sample precision; the product cuts in output blocks,
// so every lag 192-255 cuts identically in stereo and every lag 128-255 in mono (the "above 200" is the sweep's
// finding, not something the code can express).
//
// Output blocks: stereo 64 sample pairs (one unit), mono 128 samples (two units). Stereo cuts are exact. Mono cannot
// cut inside a block: both its cuts fall one unit (64 samples) early, so a pass keeps the same length (no DOA4 loop
// voice seen is mono; the rounding is a choice, pinned here).
//
// Mechanism test only: it shows which blocks are kept. Whether the seams then sound right is judged by capture runs
// and the user's listen.

#include <rex/audio/xma/loop_seam.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

static int g_failures = 0;
static int g_checks = 0;

// A coded 64-sample unit, frame * 8 + unit.
static int Label(int frame, int unit) { return frame * 8 + unit; }

static void PrintLabels(const char* name, const std::vector<int>& v) {
  std::printf("  %s:", name);
  for (int x : v) std::printf(" %d.%d", x / 8, x % 8);
  std::printf("\n");
}

static void CheckSeq(const char* row, const std::vector<int>& got, const std::vector<int>& want) {
  ++g_checks;
  if (got != want) {
    std::printf("FAIL %s: played sequence differs\n", row);
    PrintLabels("want", want);
    PrintLabels("got ", got);
    std::fflush(stdout);
    ++g_failures;
  }
}

static void CheckEq(const char* row, const char* what, int got, int want) {
  ++g_checks;
  if (got != want) {
    std::printf("FAIL %s: %s = %d, want %d\n", row, what, got, want);
    std::fflush(stdout);
    ++g_failures;
  }
}

// Drives the sequencer the way XmaContext::Decode and Consume do: one frame decoded at a time; at the loop end
// frame's decode Start() is called (the jump follows it); then Consume is called until the frame's blocks are gone,
// each call taking the product's own PlanXmaConsume step (loop_seam.h): discard `discard` blocks, then write `write`
// blocks (at most `sdc`) from block `read_offset` of the frame, leaving `remaining`.
// fail_at: the index in decode_order of a decode that fails (no output, review2 M2). The decoder model then keeps
// its held tail (the next good decode outputs units 5-7 of the last frame decoded WELL, then its own 0-4: FFmpeg's
// decode_frame returns before its copy-out and copy-back, wmaprodec.c:1494-1511; in content, the tail's last W/2
// samples carry the failed frame's windowed head when the failure follows an already-windowed subframe, :1408 before
// :1413-1416, which moves no count), and a failed loop end frame calls
// StartAfterLostEndFrame instead of Start, as XmaContext::Decode does.
struct Run {
  std::vector<int> played;  // one entry per 64-sample unit written
  int max_write = 0;
};

// prev_frame: the frame decoded before decode_order[0] (-1: none, its units are the empty window, label -1).
static Run Drive(const std::vector<int>& decode_order, int prev_frame, int loop_end_frame, int sfe, int sfs,
                 bool stereo, int sdc, bool loop_active, int fail_at = -1) {
  rex::audio::XmaLoopSeam seam;
  Run run;
  const int units_per_block = stereo ? 1 : 2;
  int prev = prev_frame;
  for (size_t i = 0; i < decode_order.size(); ++i) {
    const int frame = decode_order[i];
    if (static_cast<int>(i) == fail_at) {
      if (loop_active && frame == loop_end_frame) seam.StartAfterLostEndFrame(sfe, sfs, stereo);
      continue;  // no output; prev (the held tail) stays
    }
    std::vector<int> units;  // decoder output of this decode, per 64-sample unit
    for (int u = 5; u < 8; ++u) units.push_back(prev < 0 ? -1 : Label(prev, u));
    for (int u = 0; u < 5; ++u) units.push_back(Label(frame, u));
    if (loop_active && frame == loop_end_frame) seam.Start(sfe, sfs, stereo);
    const int blocks = 8 / units_per_block;
    int remaining = blocks;
    int guard = 0;
    while (remaining > 0 && ++guard < 64) {
      const auto plan = rex::audio::PlanXmaConsume(seam, static_cast<uint8_t>(remaining), static_cast<uint8_t>(sdc),
                                                   static_cast<uint8_t>(blocks));
      // The plan must stay inside the frame: discard then write within what was left, the write at the block the
      // discard leaves (blocks - (remaining - discard)), and remaining shrinking by exactly discard + write.
      if (plan.discard > remaining || plan.write > remaining - plan.discard || plan.write > sdc ||
          plan.read_offset != blocks - (remaining - plan.discard) ||
          plan.remaining != remaining - plan.discard - plan.write) {
        std::printf("FAIL plan out of range: remaining %d discard %d write %d read_offset %d left %d sdc %d\n",
                    remaining, plan.discard, plan.write, plan.read_offset, plan.remaining, sdc);
        ++g_failures;
        return run;
      }
      const int read_at = plan.read_offset;
      for (int b = read_at; b < read_at + plan.write; ++b)
        for (int u = 0; u < units_per_block; ++u) run.played.push_back(units[b * units_per_block + u]);
      if (plan.write > run.max_write) run.max_write = plan.write;
      remaining = plan.remaining;
    }
    if (guard >= 64) {
      std::printf("FAIL no progress on frame %d\n", frame);
      ++g_failures;
      return run;
    }
    prev = frame;
  }
  return run;
}

// Coded units from (f0, u0) through (f1, u1), in order.
static void Seg(std::vector<int>& v, int f0, int u0, int f1, int u1) {
  for (int f = f0; f <= f1; ++f)
    for (int u = (f == f0 ? u0 : 0); u <= (f == f1 ? u1 : 7); ++u) v.push_back(Label(f, u));
}

// What plays for the decode order 'first..le, ls..le, ls, ls+1, ls+2' (two jumps), from the first decode's output
// (unit 5 of the frame before it) to the last decode's output end (unit 4 of ls+2). Stereo: each pass ends at coded
// unit 2*sfe+1 of le and resumes at coded unit 2*sfs of the loop start. Mono: both one unit earlier; a resume one
// unit before the loop start frame is the loop end frame's unit 7 (what the decoder outputs there after a jump).
static std::vector<int> Expected(int first, int ls, int le, int sfe, int sfs, bool stereo) {
  const int early = stereo ? 0 : 1;
  const int end_u = 2 * sfe + 1 - early;
  const int start = 2 * sfs - early;  // in units from the loop start frame's unit 0
  std::vector<int> v;
  auto resume_to = [&](int last_f, int last_u) {
    if (start < 0) {
      v.push_back(Label(le, 7));
      Seg(v, ls, 0, last_f, last_u);
    } else {
      Seg(v, ls + start / 8, start % 8, last_f, last_u);
    }
  };
  Seg(v, first - 1, 5, le, end_u);
  resume_to(le, end_u);
  resume_to(ls + 2, 4);
  return v;
}

// want_sfe: the loop_subframe_end the played sequence must show (differs from sfe only for out-of-frame values).
static void Row(int sfe, int sfs, bool stereo, int sdc, int want_sfe = -1) {
  if (want_sfe < 0) want_sfe = sfe;
  const int ls = 10, le = 15, first = 13;
  std::vector<int> order;
  for (int f = first; f <= le; ++f) order.push_back(f);
  for (int f = ls; f <= le; ++f) order.push_back(f);
  for (int f = ls; f <= ls + 2; ++f) order.push_back(f);
  char row[96];
  std::snprintf(row, sizeof(row), "sfe=%d sfs=%d %s sdc=%d", sfe, sfs, stereo ? "stereo" : "mono", sdc);
  const Run run = Drive(order, first - 1, le, sfe, sfs, stereo, sdc, true);
  CheckSeq(row, run.played, Expected(first, ls, le, want_sfe, sfs, stereo));
  if (run.max_write > sdc) CheckEq(row, "largest write", run.max_write, sdc);
}

// What plays for the decode order 'ls..le, then ls..le passes times' (a loop of le - ls + 1 frames, entered at its
// start): from the first decode's output (unit 5 of frame ls - 1) through each pass's end cut in le. extra: units
// today's code plays at the start of every pass before its resume point (the known limit below), empty when exact.
static std::vector<int> ExpectedPasses(int ls, int le, int sfe, int sfs, bool stereo, int passes,
                                       const std::vector<int>& extra) {
  const int early = stereo ? 0 : 1;
  const int end_u = 2 * sfe + 1 - early;
  const int start = 2 * sfs - early;  // in units from the loop start frame's unit 0
  std::vector<int> v;
  Seg(v, ls - 1, 5, le, end_u);
  for (int p = 0; p < passes; ++p) {
    v.insert(v.end(), extra.begin(), extra.end());
    if (start < 0) {
      v.push_back(Label(le, 7));
      Seg(v, ls, 0, le, end_u);
    } else {
      Seg(v, ls + start / 8, start % 8, le, end_u);
    }
  }
  return v;
}

static void LoopRow(const char* row, int ls, int le, int sfe, int sfs, bool stereo, int sdc,
                    const std::vector<int>& extra) {
  const int passes = 2;
  std::vector<int> order;
  for (int p = 0; p <= passes; ++p)
    for (int f = ls; f <= le; ++f) order.push_back(f);
  const Run run = Drive(order, ls - 1, le, sfe, sfs, stereo, sdc, true);
  CheckSeq(row, run.played, ExpectedPasses(ls, le, sfe, sfs, stereo, passes, extra));
}

// A failed decode of the loop end frame (review2 M2): loop 10-15, decode order 13, 14, 15 (fails: no output), then
// the jump: 10, 11, 12. Expected from the decided rule, not from the code: the pass continues as if frame 15's output
// were missing, counted from the next good decode's output start (the decode of 10, whose output is the held tail
// 14.5 14.6 14.7, then 10.0-10.4): keep what is left of the keep after a missing 512-sample output,
// max(0, 192 + (min(sfe, 3) + 1) * 128 - 512) samples (a loop_subframe_end above 3 plays the whole frame, as in
// Start), then resume at 192 + sfs * 128 samples (stereo exact; mono rounds both cuts down to its 128-sample block:
// the resume falls 64 samples early, the keep's cut too for sfe 2-3, while for sfe 0-1 the keep is 0 anyway).
// In units of that output: keep max(0, 2 * min(sfe, 3) - 3), resume 3 + 2 * sfs.
static void LostEndRow(int sfe, int sfs, bool stereo, int sdc) {
  const std::vector<int> order = {13, 14, 15, 10, 11, 12};
  const Run run = Drive(order, 12, 15, sfe, sfs, stereo, sdc, true, 2);
  int keep_u = std::max(0, 2 * std::min(sfe, 3) - 3);
  int resume_u = 3 + 2 * sfs;
  if (!stereo) {
    keep_u -= keep_u % 2;
    resume_u -= resume_u % 2;
  }
  // Unit i of the output from the decode of 10 on: the held tail, then the loop start's coded units.
  auto out_unit = [](int i) { return i < 3 ? Label(14, 5 + i) : Label(10 + (i - 3) / 8, (i - 3) % 8); };
  std::vector<int> want;
  Seg(want, 12, 5, 14, 4);  // the decodes of 13 and 14
  for (int i = 0; i < keep_u; ++i) want.push_back(out_unit(i));
  for (int i = resume_u; i < 24; ++i) want.push_back(out_unit(i));  // the decodes of 10, 11, 12 (24 units)
  char row[96];
  std::snprintf(row, sizeof(row), "lost_end sfe=%d sfs=%d %s sdc=%d", sfe, sfs, stereo ? "stereo" : "mono", sdc);
  CheckSeq(row, run.played, want);
}

int main() {
  // DOA4's loops: Seaside Market A (sfe 2, sfs 4: a whole frame skipped) and B (0, 3), Kyoto in Bloom (1, 3) and
  // (0, 1), all stereo.
  std::printf("row doa4_loops\n");
  Row(2, 4, true, 2);
  Row(0, 3, true, 2);
  Row(1, 3, true, 2);
  Row(0, 1, true, 2);
  // Every loop_subframe_end of a frame and every skip the 3-bit field allows (0-7: up to one frame and three
  // subframes, resuming in the frame after the loop start), mono and stereo, several decode counts. Row's loop is 6
  // frames (10-15), longer than the largest seam (stereo 25 blocks = 4 frames, see XmaLoopSeam::Start), so no row
  // here reaches the one-seam-at-a-time limit. Skips 5-7 exclude a skip clamped to one frame (min(skip, 4)).
  std::printf("row grid\n");
  for (int sfe = 0; sfe <= 3; ++sfe)
    for (int sfs = 0; sfs <= 7; ++sfs)
      for (int stereo = 0; stereo <= 1; ++stereo)
        for (int sdc : {1, 2, 8}) Row(sfe, sfs, stereo != 0, sdc);

  // The guest field is 3 bits (0..7) but a frame has 4 subframes: a larger loop_subframe_end plays the whole loop
  // end frame (no wrap of the drop count into a seam that never ends).
  std::printf("row sfe_over_3\n");
  Row(7, 1, true, 2, 3);
  Row(4, 0, false, 1, 3);

  // Edge pins of the one-seam-at-a-time limit (XmaLoopSeam::Start; review2 M1): two passes over a loop just short of
  // the seam's span, then over the shortest loop that is exact at the same end and skip.
  // Stereo, sfe 1, sfs 7: span 7 keep + 18 drop = 25 blocks. Known limit, review2 M1: a 3-frame loop (24 blocks) has
  // the next Start one block before the drop ends, so the drop's last block (11.5) plays at every pass. Ideal output:
  // each pass 11.6 .. 12.3 (no 11.5). Today: 11.5 11.6 .. 12.3. Excludes "Start leaves a running seam alone".
  std::printf("row short_loop\n");
  LoopRow("short_loop stereo 3 frames sfs=7 (known limit, review2 M1)", 10, 12, 1, 7, true, 2, {Label(11, 5)});
  // The same end and skip over 4 frames (32 blocks): exact. A boundary pin for a future queue fix (it kills no
  // mutant of today's code): such a fix must leave this row as it is.
  LoopRow("short_loop stereo 4 frames sfs=7 exact", 10, 13, 1, 7, true, 2, {});
  // Mono, sfe 1, sfs 4: span 3 keep + 6 drop = 9 blocks of 128. Known limit, review2 M1: a 2-frame loop (8 blocks)
  // plays the drop's last block (10.5 10.6) at every pass. Ideal output: each pass 10.7 .. 11.2. Today: 10.5 10.6
  // 10.7 .. 11.2.
  LoopRow("short_loop mono 2 frames sfs=4 (known limit, review2 M1)", 10, 11, 1, 4, false, 2,
          {Label(10, 5), Label(10, 6)});
  // The same over 3 frames (12 blocks): exact. A boundary pin for a future queue fix (kills no current mutant).
  LoopRow("short_loop mono 3 frames sfs=4 exact", 10, 12, 1, 4, false, 2, {});

  // A failed decode of the loop end frame keeps the pass's start skip (review2 M2). Exclude: no seam started (today's
  // behaviour before the fix: 14.5-14.7 and the skipped units play), the keep counted without the missing frame's
  // 512 samples (sfe 0 keeps 5 units, sfe 3 a keep longer than the resume point), Start's own drop.
  std::printf("row lost_end\n");
  LostEndRow(0, 1, true, 2);
  LostEndRow(1, 1, true, 2);  // with sfe 0, separates Start's drop (6 blocks here) from the lost path's (5)
  LostEndRow(2, 1, true, 2);
  LostEndRow(3, 3, true, 2);
  LostEndRow(3, 3, false, 2);
  // loop_subframe_end above 3 is clamped to 3 (plays the whole frame). Excludes the unclamped end, whose keep (11
  // stereo / 5 mono blocks) passes the resume point and wraps the drop.
  LostEndRow(7, 1, true, 2);
  LostEndRow(7, 3, false, 2);

  // A voice with no loop: every block is written, in order, at most sdc per call.
  std::printf("row no_loop\n");
  {
    std::vector<int> order = {3, 4};
    const Run run = Drive(order, -1, -1, 0, 0, true, 2, false);
    std::vector<int> want = {-1, -1, -1};
    Seg(want, 3, 0, 3, 7);
    Seg(want, 4, 0, 4, 4);
    CheckSeq("no_loop", run.played, want);
    CheckEq("no_loop", "largest write", run.max_write, 2);
  }

  // Reset() drops a seam in progress (XmaContext::ClearLocked on a context reset).
  std::printf("row reset\n");
  {
    rex::audio::XmaLoopSeam seam;
    seam.Start(0, 3, false);
    seam.Reset();
    const auto step = seam.Next(4, 4);
    CheckEq("reset", "discard", step.discard, 0);
    CheckEq("reset", "write", step.write, 4);
  }

  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
