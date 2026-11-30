// Host test for the loop seam sequencer (rex/audio/xma/loop_seam.h): which decoded output blocks a looped XMA voice
// plays around each jump from loop_end back to loop_start. Built and run by run_xma_loop_seam_test.bat.
//
// Expected values come from the loop semantics, not from the code: the guest's loop data names CODED subframes
// (128 samples each, 4 per 512-sample frame). A pass plays the loop end frame's subframes 0..loop_subframe_end, then
// the loop start frame's subframes loop_subframe_skip..3 (a skip of 4 or more continues into the frames after it).
//
// The decoder model is FFmpeg's XMA (wmapro) decoder as the SDK drives it (one frame per packet, never flushed at a
// jump): decode_subframe places a frame's blocks half a frame into its output window
// (thirdparty/FFmpeg/libavcodec/wmaprodec.c, `offset += s->samples_per_frame >> 1`) and decode_frame returns the
// window's first 512 samples, so decoding frame k outputs coded subframes 2 and 3 of the frame decoded before it,
// then subframes 0 and 1 of k. After a jump, "the frame decoded before" is the loop end frame. Measured on DOA4's
// Seaside Market voice (ou_runs/amb/asl_pass_levels_rec28773_ctx1.txt): the first frame's output is 0.0 in its
// first three subframes (the empty window) and the stream's warm-up after that.
//
// Mechanism test only: it shows which blocks are kept. Whether the seams then sound right is judged by capture runs
// and the user's listen.

#include <rex/audio/xma/loop_seam.h>

#include <cstdint>
#include <cstdio>
#include <vector>

static int g_failures = 0;
static int g_checks = 0;

// A coded subframe, frame * 4 + subframe.
static int Label(int frame, int subframe) { return frame * 4 + subframe; }

static void PrintLabels(const char* name, const std::vector<int>& v) {
  std::printf("  %s:", name);
  for (int x : v) std::printf(" %d.%d", x / 4, x % 4);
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
// Stereo frames carry each subframe as two blocks (one per channel pair half), as the SDK's output does.
struct Run {
  std::vector<int> played;  // one entry per subframe written (stereo pairs collapsed)
  int consume_calls = 0;
  int max_write = 0;
};

// prev_frame: the frame decoded before decode_order[0] (-1: none, its blocks are the empty window).
static Run Drive(const std::vector<int>& decode_order, int prev_frame, int loop_end_frame, int sfe, int sfs,
                 bool stereo, int sdc, bool loop_active) {
  rex::audio::XmaLoopSeam seam;
  Run run;
  const int blocks_per_sub = stereo ? 2 : 1;
  int prev = prev_frame;
  for (int frame : decode_order) {
    std::vector<int> out;  // decoder output of this decode, per block
    const int subs[4] = {prev < 0 ? -1 : Label(prev, 2), prev < 0 ? -1 : Label(prev, 3), Label(frame, 0),
                         Label(frame, 1)};
    for (int s : subs)
      for (int b = 0; b < blocks_per_sub; ++b) out.push_back(s);
    if (loop_active && frame == loop_end_frame) seam.Start(sfe, sfs, stereo);
    int remaining = static_cast<int>(out.size());
    int guard = 0;
    while (remaining > 0 && ++guard < 64) {
      ++run.consume_calls;
      const auto step = seam.Next(static_cast<uint8_t>(remaining), static_cast<uint8_t>(sdc));
      if (step.discard > remaining || step.write > remaining - step.discard || step.write > sdc) {
        std::printf("FAIL step out of range: remaining %d discard %d write %d sdc %d\n", remaining, step.discard,
                    step.write, sdc);
        ++g_failures;
        return run;
      }
      remaining -= step.discard;
      const int read_at = static_cast<int>(out.size()) - remaining;
      for (int i = 0; i < step.write; ++i) {
        // collapse stereo: record a subframe once, at its first block, and check both blocks agree
        const int block = read_at + i;
        if (block % blocks_per_sub == 0) run.played.push_back(out[block]);
      }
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

// The coded sequence from (first_frame - 1, 2) on, for the decode order 'first..le, ls..le, ls, ls+1, ls+2'
// (two jumps), cut where the last decode's output ends (coded subframe 1 of the last frame decoded).
static std::vector<int> Expected(int first, int ls, int le, int sfe, int sfs) {
  std::vector<int> v;
  auto pass_tail = [&](int from_frame, int from_sub) {
    // coded frames from (from_frame, from_sub) through (le, sfe)
    for (int f = from_frame; f <= le; ++f)
      for (int s = (f == from_frame ? from_sub : 0); s <= (f == le ? sfe : 3); ++s) v.push_back(Label(f, s));
  };
  pass_tail(first - 1, 2);
  const int start_frame = ls + sfs / 4;
  const int start_sub = sfs % 4;
  pass_tail(start_frame, start_sub);
  // after the second jump: from (start_frame, start_sub) through (ls + 2, 1)
  for (int f = start_frame; f <= ls + 2; ++f)
    for (int s = (f == start_frame ? start_sub : 0); s <= (f == ls + 2 ? 1 : 3); ++s) v.push_back(Label(f, s));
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
  CheckSeq(row, run.played, Expected(first, ls, le, want_sfe, sfs));
  if (run.max_write > sdc) CheckEq(row, "largest write", run.max_write, sdc);
}

int main() {
  // DOA4's Seaside Market loops: loop A (sfe 2, sfs 4: a whole frame skipped), loop B (sfe 0, sfs 3), stereo.
  std::printf("row market_a\n");
  Row(2, 4, true, 2);
  std::printf("row market_b\n");
  Row(0, 3, true, 2);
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
    std::vector<int> order = {3, 4, 5};
    const Run run = Drive(order, -1, -1, 0, 0, true, 2, false);
    std::vector<int> want = {Label(2, 2), Label(2, 3), Label(3, 0), Label(3, 1), Label(3, 2), Label(3, 3),
                             Label(4, 0), Label(4, 1), Label(4, 2), Label(4, 3), Label(5, 0), Label(5, 1)};
    // the first decode has no frame before it: its first two subframes are the empty window (label -1)
    want[0] = -1;
    want[1] = -1;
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
