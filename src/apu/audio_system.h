/**
 * @file        apu/audio_system.h
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <memory>

#include <rex/apu/audio_driver.h>
#include <rex/apu/audio_system.h>
#include <rex/apu/speaker_mode.h>
#include <rex/logging/log_category.h>
#include <rex/netplay/audio_control.h>

REXLOG_TABLE(kAudioLog, apu)

namespace rex::apu {

/** Mixes the open streams and feeds the device. The app starts and stops it. */
class AudioSystem final : public rex::apu::IAudioSystem,
                          public rex::netplay::IAudioTitleControl {
 public:
  AudioSystem();
  ~AudioSystem() override;

  // IAudioSystem
  rex::apu::AudioSettings& GetSettings() override { return settings_; }
  [[nodiscard]] Result<rex::apu::AudioStreamID> OpenStream(
      MoveOnlyFunction<void()> on_frame_played) override;
  void CloseStream(rex::apu::AudioStreamID stream) override;
  [[nodiscard]] Result<void> Submit(rex::apu::AudioStreamID stream,
                                    rex::apu::AudioFrame frame) override;
  u32 GetOutputChannels() const override;
  rex::apu::AudioStats GetStats() const override;
  void SetFocused(bool focused) override;
  void SetHostMixCallback(rex::apu::IAudioSystem::HostMixCallback cb) override;

  // IAudioTitleControl
  void GetOutputStats(u64* silence_fills, u32* queue_depth) const override;
  void GetSpeedStats(rex::netplay::AudioSpeedStats* out) const override;
  f32 GetProductionRate() const override;
  void SetSpeedFollowEnabled(bool enabled) override;
  bool IsSpeedFollowEnabled() const override;
  void SetLockstepActive(bool active) override;
  bool IsLockstepActive() const override;
  void NotifyAdvanceGrant(u32 chunks) override;
  void SetMasterGain(f32 gain) override;
  f32 GetMasterGain() const override;
  void SetLimiterEnabled(bool enabled) override;
  bool IsLimiterEnabled() const override;
  rex::netplay::AudioOutputInfo GetOutputInfo() const override;
  void SetSpeakerMode(i32 mode) override;
  i32 GetSpeakerMode() const override;

  /**
   * Starts the mix thread.
   *
   * @param driver The device, or null to run the mix on a timer.
   * @return Success, or the reason the mix cannot start.
   */
  [[nodiscard]] Result<void> Start(rex::apu::IAudioDriver* driver);

  /** Stops the mix and closes the device. */
  void Stop();

 private:
  SpeakerMode ResolveSpeakerMode() const;
  void ApplyFrequencyRatio(f32 ratio);

  rex::apu::AudioSettings settings_;
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace rex::apu
