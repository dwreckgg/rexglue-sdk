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
// subframe); Market's other loop dips at a lag above 200 (ou_runs/amb/asl_lag_sweep_m6_fine.txt). The guest's
// loop_subframe_end and loop_subframe_skip count coded 128-sample subframes.
inline constexpr uint32_t kXmaDecoderLagSamples = 192;
inline constexpr uint32_t kXmaSamplesPerSubframe = 128;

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
  void Start(uint32_t loop_subframe_end, uint32_t loop_subframe_skip, bool is_stereo) {
    const uint32_t end = std::min<uint32_t>(loop_subframe_end, 3);
    const uint32_t block_samples = is_stereo ? 64 : 128;
    keep_ = static_cast<uint8_t>((kXmaDecoderLagSamples + (end + 1) * kXmaSamplesPerSubframe) / block_samples);
    drop_ = static_cast<uint8_t>(((3 - end) + loop_subframe_skip) * kXmaSamplesPerSubframe / block_samples);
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

}  // namespace rex::audio
