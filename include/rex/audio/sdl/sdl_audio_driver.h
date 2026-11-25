/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <queue>
#include <stack>

#include <rex/audio/audio_driver.h>
#include <rex/audio/output_gain.h>
#include <rex/audio/output_speed.h>
#include <rex/thread.h>

#include <SDL3/SDL.h>

namespace rex::audio::sdl {

class SDLAudioDriver : public AudioDriver {
 public:
  // queue_frames: the output queue's size (AudioSystem::queued_frames_), the speed follower's depth scale.
  SDLAudioDriver(memory::Memory* memory, rex::thread::Semaphore* semaphore, uint32_t queue_frames);
  ~SDLAudioDriver() override;

  bool Initialize();
  void SubmitFrame(uint32_t frame_ptr) override;
  void Shutdown();

 protected:
  static void SDLCallback(void* userdata, SDL_AudioStream* stream, int additional_amount,
                          int total_amount);

  rex::thread::Semaphore* semaphore_ = nullptr;

  SDL_AudioStream* sdl_stream_ = nullptr;
  bool sdl_initialized_ = false;
  uint8_t sdl_device_channels_ = 0;
  // Used by SDLCallback only (the audio device's thread).
  OutputGain output_gain_ = {};
  uint64_t limited_chunks_ = 0;
  // The output speed follower (audio_follow_speed, output_speed.h). follower_ and fade_: SDLCallback only (the
  // device thread). desired_ratio_: written by SDLCallback, read by SubmitFrame, which applies it to the stream
  // after frames_mutex_ is released (R-A). applied_ratio_: SubmitFrame only (the guest audio thread).
  uint32_t queue_frames_ = 0;
  SpeedFollower follower_;
  GapFade fade_ = {};
  std::atomic<float> desired_ratio_{1.0f};
  float applied_ratio_ = 1.0f;

  static const uint32_t frame_frequency_ = 48000;
  static const uint32_t frame_channels_ = 6;
  static const uint32_t channel_samples_ = 256;
  static const uint32_t frame_samples_ = frame_channels_ * channel_samples_;
  static const uint32_t frame_size_ = sizeof(float) * frame_samples_;
  std::queue<float*> frames_queued_ = {};
  std::stack<float*> frames_unused_ = {};
  std::mutex frames_mutex_ = {};
};

}  // namespace rex::audio::sdl
