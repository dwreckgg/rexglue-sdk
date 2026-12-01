/**
 * Loop seam sequencer for XMA contexts: which decoded output blocks a looped voice plays around each jump from
 * loop_end back to loop_start. Header-only so the host test drives the same code XmaContext::Consume calls.
 */

#pragma once

#include <algorithm>
#include <cstdint>

namespace rex::audio {

// Samples between a coded sample and where FFmpeg's XMA (wmapro) decoder outputs it, as the SDK drives the decoder (one
// frame per packet, never flushed at a loop jump): decoding frame k outputs the last 192 samples of the frame decoded
// before it, then the first 320 of k. Measured, not derived: on DOA4's loop voices whose loop start is the stream's
// first frame (Seaside Market, Kyoto in Bloom) only a lag of 184-200 samples splices the loop end's content to the
// loop start's content (a lag of 256 leaves a 64-sample gap; 0, the old mapping, played a near-silent warm-up
// subframe); in that sweep Market's other loop dips at a lag above 200 (ou_runs/amb/asl_lag_sweep_m6_fine.txt).
// The sweep cut at sample precision; this code cuts in output blocks (XmaLoopSeam::Start), so every lag 192-255 cuts
// identically in stereo (64-sample blocks) and every lag 128-255 in mono (128-sample blocks: mono's effective lag is
// 128). Of the sweep's 184-200 window, 192 is the only value the stereo cut can express, and "a lag above 200" is
// the sweep's finding, not something this constant can express (201-255 here all mean 192). The guest's
// loop_subframe_end and loop_subframe_skip count coded 128-sample subframes.
inline constexpr uint32_t kXmaDecoderLagSamples = 192;
inline constexpr uint32_t kXmaSamplesPerSubframe = 128;
// The cut is quantised to 64-sample stereo blocks: a lag that is not a multiple of 64 (e.g. 200) would silently
// mean the multiple below it (192).
static_assert(kXmaDecoderLagSamples % 64 == 0, "the lag must be a multiple of the 64-sample stereo block");

class XmaLoopSeam {
 public:
  struct Step {
    uint8_t discard;  // blocks to drop from the front of what is left of the frame
    uint8_t write;    // then blocks to write
  };

  // Called when the loop end frame has been decoded (the jump to loop_start follows it). Keeps coded subframes
  // 0..loop_subframe_end of the loop end frame and drops the rest of it plus loop_subframe_skip coded subframes of
  // the loop start frame, counted in output blocks from the start of this frame's output. A block is 64 sample pairs
  // (stereo) or 128 samples (mono): stereo cuts are exact; mono cannot cut inside a block, so both its cuts fall 64
  // samples early (the pass keeps its length).
  //
  // Known limit (review2 M1), not fixed: one seam at a time. A seam spans keep + drop output blocks counted from the
  // loop end frame's output start: stereo 11 + 2 * loop_subframe_skip blocks of 64 (whatever loop_subframe_end),
  // mono 5 + loop_subframe_skip blocks of 128. The next Start comes (loop_end - loop_start + 1) frames of output later
  // (8 stereo / 4 mono blocks a frame). If the span is longer, that Start overwrites the seam still running and its
  // pending drop plays (a pending keep is harmless: the new seam keeps from the same point). So a pass is exact when
  // span <= blocks_per_frame * frames_in_loop: stereo largest span 25 blocks (skip 7) needs loops of 4 frames or more
  // (skip 0-2: 2 frames; 3-6: 3 frames); mono largest 12 blocks (skip 7) needs 3 frames (skip 0-3: 2 frames). A loop
  // with drop 0 (end 3, skip 0) is exact at any length. DOA4's loops run hundreds of frames.
  // Also known, not fixed (review2 M2): the seam counts output blocks, not decodes, so a decode that fails (no
  // output) while a seam is active shifts the rest of the seam one frame later.
  void Start(uint32_t loop_subframe_end, uint32_t loop_subframe_skip, bool is_stereo) {
    const uint32_t end = std::min<uint32_t>(loop_subframe_end, 3);
    const uint32_t block_samples = is_stereo ? 64 : 128;
    keep_ = static_cast<uint8_t>((kXmaDecoderLagSamples + (end + 1) * kXmaSamplesPerSubframe) / block_samples);
    drop_ = static_cast<uint8_t>(((3 - end) + loop_subframe_skip) * kXmaSamplesPerSubframe / block_samples);
    active_ = true;
  }

  // Called instead of Start when the loop end frame's decode failed (no output; the jump to loop_start still
  // follows, review2 M2). The seam is started as if that frame's output were simply missing from the stream, counted
  // from the NEXT successful decode's output start: what is left of the keep after a missing 512-sample output,
  // max(0, lag + (loop_subframe_end + 1) * 128 - 512) samples, then a drop up to the resume point, lag +
  // loop_subframe_skip * 128 samples, in output blocks with Start's rounding (mono: the resume falls 64 samples
  // early; the keep's cut does too for loop_subframe_end 2-3, while for 0-1 the keep clamps to 0). This relies on
  // FFmpeg's XMA frame decoder keeping its held overlap tail across a failed frame (wmaprodec.c decode_frame returns
  // before the copy-out and the copy-back, :1444-1447, :1494-1498, :1502-1511, and xmaframes_decode_packet does not
  // read packet_loss, :2045-2096): the next good decode outputs the last good frame's held tail, then its own head,
  // at the same lag; it is neither dropped nor zeroed. One exception in content, not in counts: when the failure
  // comes after a subframe was already windowed (wmapro_window :1408 runs before the broken-subframe check
  // :1413-1416), the held tail's last W/2 samples (W the window length) carry the failed frame's windowed head.
  void StartAfterLostEndFrame(uint32_t loop_subframe_end, uint32_t loop_subframe_skip, bool is_stereo) {
    constexpr uint32_t kSamplesPerFrame = 4 * kXmaSamplesPerSubframe;
    const uint32_t end = std::min<uint32_t>(loop_subframe_end, 3);
    const uint32_t block_samples = is_stereo ? 64 : 128;
    const uint32_t end_cut = kXmaDecoderLagSamples + (end + 1) * kXmaSamplesPerSubframe;
    const uint32_t keep_samples = end_cut > kSamplesPerFrame ? end_cut - kSamplesPerFrame : 0;
    const uint32_t resume = (kXmaDecoderLagSamples + loop_subframe_skip * kXmaSamplesPerSubframe) / block_samples;
    keep_ = static_cast<uint8_t>(keep_samples / block_samples);
    drop_ = static_cast<uint8_t>(resume - keep_);
    active_ = true;
  }

  void Reset() {
    keep_ = 0;
    drop_ = 0;
    active_ = false;
  }

  // One Consume call on a frame with `remaining` blocks left: what to discard first, then how much to write (at most
  // max_write). The caller does exactly that.
  Step Next(uint8_t remaining, uint8_t max_write) {
    Step step{0, 0};
    if (active_ && keep_ == 0) {
      step.discard = std::min(remaining, drop_);
      drop_ = static_cast<uint8_t>(drop_ - step.discard);
      remaining = static_cast<uint8_t>(remaining - step.discard);
    }
    step.write = std::min(remaining, max_write);
    if (active_ && keep_ > 0) {
      step.write = std::min(step.write, keep_);
      keep_ = static_cast<uint8_t>(keep_ - step.write);
    }
    if (active_ && keep_ == 0 && drop_ == 0) {
      active_ = false;
    }
    return step;
  }

 private:
  uint8_t keep_ = 0;
  uint8_t drop_ = 0;
  bool active_ = false;
};

// One XmaContext::Consume call's block arithmetic, here so the host test runs the product's own lines.
struct XmaConsumePlan {
  uint8_t discard;     // blocks dropped from the front of what was left of the frame
  uint8_t write;       // then blocks written
  int8_t read_offset;  // block index in the frame's decoded output where the write starts (after the discard)
  uint8_t remaining;   // blocks left in the frame after this call
};

// remaining: the frame's blocks not yet consumed; max_write: effective_sdc; frame_blocks: all of the frame's blocks
// ((kBytesPerFrameChannel / kOutputBytesPerBlock) << is_stereo). The caller writes `write` blocks from block
// `read_offset` of the frame and keeps `remaining`.
inline XmaConsumePlan PlanXmaConsume(XmaLoopSeam& seam, uint8_t remaining, uint8_t max_write, uint8_t frame_blocks) {
  const XmaLoopSeam::Step step = seam.Next(remaining, max_write);
  remaining = static_cast<uint8_t>(remaining - step.discard);
  XmaConsumePlan plan;
  plan.discard = step.discard;
  plan.write = step.write;
  plan.read_offset = static_cast<int8_t>(frame_blocks - remaining);
  plan.remaining = static_cast<uint8_t>(remaining - step.write);
  return plan;
}

}  // namespace rex::audio
