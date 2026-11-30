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
// lag of 184-200 samples splices content to content (ou_runs/amb/asl_lag_sweep_m6_fine.txt), and Market's other loop
// dips at a lag above 200.
//
// Output blocks: stereo 64 sample pairs (one unit), mono 128 samples (two units). Stereo cuts are exact. Mono cannot
// cut inside a block: both its cuts fall one unit (64 samples) early, so a pass keeps the same length (no DOA4 loop
// voice seen is mono; the rounding is a choice, pinned here).
//
// Mechanism test only: it shows which blocks are kept. Whether the seams then sound right is judged by capture runs
// and the user's listen.

#include <rex/audio/xma/loop_seam.h>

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
// each call taking one Next() step that discards `discard` blocks and writes `write` blocks, at most `sdc` per call.
struct Run {
  std::vector<int> played;  // one entry per 64-sample unit written
  int max_write = 0;
};

// prev_frame: the frame decoded before decode_order[0] (-1: none, its units are the empty window, label -1).
static Run Drive(const std::vector<int>& decode_order, int prev_frame, int loop_end_frame, int sfe, int sfs,
                 bool stereo, int sdc, bool loop_active) {
  rex::audio::XmaLoopSeam seam;
  Run run;
  const int units_per_block = stereo ? 1 : 2;
  int prev = prev_frame;
  for (int frame : decode_order) {
    std::vector<int> units;  // decoder output of this decode, per 64-sample unit
    for (int u = 5; u < 8; ++u) units.push_back(prev < 0 ? -1 : Label(prev, u));
    for (int u = 0; u < 5; ++u) units.push_back(Label(frame, u));
    if (loop_active && frame == loop_end_frame) seam.Start(sfe, sfs, stereo);
    const int blocks = 8 / units_per_block;
    int remaining = blocks;
    int guard = 0;
    while (remaining > 0 && ++guard < 64) {
      const auto step = seam.Next(static_cast<uint8_t>(remaining), static_cast<uint8_t>(sdc));
      if (step.discard > remaining || step.write > remaining - step.discard || step.write > sdc) {
        std::printf("FAIL step out of range: remaining %d discard %d write %d sdc %d\n", remaining, step.discard,
                    step.write, sdc);
        ++g_failures;
        return run;
      }
      remaining -= step.discard;
      const int read_at = blocks - remaining;
      for (int b = read_at; b < read_at + step.write; ++b)
        for (int u = 0; u < units_per_block; ++u) run.played.push_back(units[b * units_per_block + u]);
      if (step.write > run.max_write) run.max_write = step.write;
      remaining -= step.write;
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

int main() {
  // DOA4's loops: Seaside Market A (sfe 2, sfs 4: a whole frame skipped) and B (0, 3), Kyoto in Bloom (1, 3) and
  // (0, 1), all stereo.
  std::printf("row doa4_loops\n");
  Row(2, 4, true, 2);
  Row(0, 3, true, 2);
  Row(1, 3, true, 2);
  Row(0, 1, true, 2);
  // Every loop_subframe_end of a frame and skips up to one whole frame, mono and stereo, several decode counts.
  std::printf("row grid\n");
  for (int sfe = 0; sfe <= 3; ++sfe)
    for (int sfs = 0; sfs <= 4; ++sfs)
      for (int stereo = 0; stereo <= 1; ++stereo)
        for (int sdc : {1, 2, 8}) Row(sfe, sfs, stereo != 0, sdc);

  // The guest field is 3 bits (0..7) but a frame has 4 subframes: a larger loop_subframe_end plays the whole loop
  // end frame (no wrap of the drop count into a seam that never ends).
  std::printf("row sfe_over_3\n");
  Row(7, 1, true, 2, 3);
  Row(4, 0, false, 1, 3);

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
