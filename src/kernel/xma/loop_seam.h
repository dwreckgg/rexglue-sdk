/**
 * Loop seam sequencer for XMA contexts: which decoded output blocks a looped voice plays around
 * each jump from loop_end back to loop_start. Header-only so unit tests can drive the same code
 * XMAContext::Consume calls.
 */

#pragma once

#include <algorithm>
#include <cstdint>

#include <rex/types.h>

namespace rex::kernel {

/**
 * Samples between a coded sample and where FFmpeg's XMA (wmapro) decoder outputs it when fed one
 * frame per packet without flushing at loop jumps: decoding frame k outputs the last 192 samples
 * of the previous decoded frame, then the first 320 samples of frame k.
 * Cut is quantised to 64-sample stereo blocks (128-sample mono blocks).
 */
inline constexpr u32 kXmaDecoderLagSamples = 192;
inline constexpr u32 kXmaSamplesPerSubframe = 128;
static_assert(kXmaDecoderLagSamples % 64 == 0,
              "the lag must be a multiple of the 64-sample stereo block");

class XmaLoopSeam {
 public:
  struct Step {
    u8 discard; /**< Blocks to drop from the front of what is left of the frame. */
    u8 write;   /**< Blocks to write after discarding. */
  };

  /**
   * Called when the loop end frame has been decoded (the jump to loop_start follows it).
   * Keeps coded subframes 0..loop_subframe_end of the loop end frame and drops the rest of it plus
   * loop_subframe_skip coded subframes of the loop start frame, counted in output blocks from the
   * start of this frame's output (64 sample pairs stereo, 128 samples mono).
   */
  void Start(u32 loop_subframe_end, u32 loop_subframe_skip, bool is_stereo) {
    const u32 end = std::min<u32>(loop_subframe_end, 3);
    const u32 block_samples = is_stereo ? 64 : 128;
    keep_ = static_cast<u8>((kXmaDecoderLagSamples + (end + 1) * kXmaSamplesPerSubframe) /
                            block_samples);
    drop_ =
        static_cast<u8>(((3 - end) + loop_subframe_skip) * kXmaSamplesPerSubframe / block_samples);
    active_ = true;
  }

  /**
   * Called instead of Start when the loop end frame's decode failed (no output, while the jump to
   * loop_start still happens). Counts keep/drop from the next successful decode's output start.
   */
  void StartAfterLostEndFrame(u32 loop_subframe_end, u32 loop_subframe_skip, bool is_stereo) {
    constexpr u32 kSamplesPerFrame = 4 * kXmaSamplesPerSubframe;
    const u32 end = std::min<u32>(loop_subframe_end, 3);
    const u32 block_samples = is_stereo ? 64 : 128;
    const u32 end_cut = kXmaDecoderLagSamples + (end + 1) * kXmaSamplesPerSubframe;
    const u32 keep_samples = end_cut > kSamplesPerFrame ? end_cut - kSamplesPerFrame : 0;
    const u32 resume =
        (kXmaDecoderLagSamples + loop_subframe_skip * kXmaSamplesPerSubframe) / block_samples;
    keep_ = static_cast<u8>(keep_samples / block_samples);
    drop_ = static_cast<u8>(resume - keep_);
    active_ = true;
  }

  void Reset() {
    keep_ = 0;
    drop_ = 0;
    active_ = false;
  }

  /**
   * One Consume step on a frame with `remaining` blocks left: what to discard first, then how much
   * to write (at most max_write).
   */
  Step Next(u8 remaining, u8 max_write) {
    Step step{0, 0};
    if (active_ && keep_ == 0) {
      step.discard = std::min(remaining, drop_);
      drop_ = static_cast<u8>(drop_ - step.discard);
      remaining = static_cast<u8>(remaining - step.discard);
    }
    step.write = std::min(remaining, max_write);
    if (active_ && keep_ > 0) {
      step.write = std::min(step.write, keep_);
      keep_ = static_cast<u8>(keep_ - step.write);
    }
    if (active_ && keep_ == 0 && drop_ == 0) {
      active_ = false;
    }
    return step;
  }

 private:
  u8 keep_ = 0;
  u8 drop_ = 0;
  bool active_ = false;
};

/** One XMAContext::Consume call's block arithmetic. */
struct XmaConsumePlan {
  u8 discard;     /**< Blocks dropped from the front of what was left of the frame. */
  u8 write;       /**< Blocks written after discarding. */
  i8 read_offset; /**< Block index in raw_frame_ where the write starts (after discard). */
  u8 remaining;   /**< Blocks left in the frame after this call. */
};

inline XmaConsumePlan PlanXmaConsume(XmaLoopSeam& seam, u8 remaining, u8 max_write,
                                     u8 frame_blocks) {
  const XmaLoopSeam::Step step = seam.Next(remaining, max_write);
  remaining = static_cast<u8>(remaining - step.discard);
  XmaConsumePlan plan;
  plan.discard = step.discard;
  plan.write = step.write;
  plan.read_offset = static_cast<i8>(frame_blocks - remaining);
  plan.remaining = static_cast<u8>(remaining - step.write);
  return plan;
}

}  // namespace rex::kernel
