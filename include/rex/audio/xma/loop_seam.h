/**
 * Loop seam sequencer for XMA contexts: which decoded output blocks a looped voice plays around each jump from
 * loop_end back to loop_start. Header-only so the host test drives the same code XmaContext::Consume calls.
 */

#pragma once

#include <algorithm>
#include <cstdint>

namespace rex::audio {

// Output subframes between a coded subframe and where the decoder's output shows it. FFmpeg's XMA (wmapro) decoder
// places a frame's blocks half a frame into its output window (libavcodec/wmaprodec.c decode_subframe:
// `offset += s->samples_per_frame >> 1`) and returns the window's first 512 samples, so decoding frame k outputs coded
// subframes 2-3 of the frame decoded before it, then 0-1 of k. The guest's loop_subframe_end and loop_subframe_skip
// count coded subframes; ignoring the lag cut every seam two subframes early (DOA4 Seaside Market: a near-silent
// warm-up subframe played at each pass of one loop).
inline constexpr uint32_t kXmaDecoderLagSubframes = 2;

class XmaLoopSeam {
 public:
  struct Step {
    uint8_t discard;  // blocks to drop from the front of what is left of the frame
    uint8_t write;    // then blocks to write
  };

  // Called when the loop end frame has been decoded (the jump to loop_start follows it). Keeps coded subframes
  // 0..loop_subframe_end of the loop end frame and drops the rest of it plus loop_subframe_skip coded subframes of
  // the loop start frame, counted in output blocks from the start of this frame's output.
  void Start(uint32_t loop_subframe_end, uint32_t loop_subframe_skip, bool is_stereo) {
    const uint32_t end = std::min<uint32_t>(loop_subframe_end, 3);
    const uint32_t shift = is_stereo ? 1 : 0;
    keep_ = static_cast<uint8_t>((kXmaDecoderLagSubframes + end + 1) << shift);
    drop_ = static_cast<uint8_t>(((3 - end) + loop_subframe_skip) << shift);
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
