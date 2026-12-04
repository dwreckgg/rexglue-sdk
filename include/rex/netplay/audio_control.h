/**
 * @file        netplay/audio_control.h
 * @brief       Title-facing audio control, speed follower, and diagnostics interface
 *
 * @copyright   Copyright (c) 2026 Dwreck. All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * @remarks     rexapu is a dynamically loaded module not directly linked by rex::sdk, so titles
 *              reach these controls through REX_INTERFACE(rex::netplay::IAudioTitleControl).
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <rex/module.h>
#include <rex/types.h>

namespace rex::netplay {

/** Master volume percentage bounds and default for title UIs. */
inline constexpr i32 kVolumePercentMin = 0;
inline constexpr i32 kVolumePercentMax = 200;
inline constexpr i32 kVolumePercentDefault = 100;

/**
 * Make-up gain applied on the stereo downmix path when the soft limiter is active, recovering the
 * 1/2.5 downmix attenuation while letting the limiter protect peaks above 0.98.
 */
inline constexpr f32 kStereoDownmixMakeup = 2.5f;

/** Speaker layout selection for the audio output driver. */
enum class SpeakerMode : i32 {
  kAuto = 0,     /**< Follow the OS device: 6 channels unless the device has 2 or fewer. */
  kStereo = 1,   /**< Always fold to 2 channels. */
  kSurround = 2, /**< Always feed 6 channels; backend converts if the device is stereo. */
};

/** Channel counts reported by the active output device and stream. */
struct AudioOutputInfo {
  u8 device_channels = 0; /**< Channels reported by the OS default device (0 = not opened yet). */
  u8 stream_channels = 0; /**< Channels the audio system feeds the driver (2 or 6, 0 = none). */
};

/**
 * Cumulative output-speed follower counters since start (plain C layout across module boundaries).
 *   pops         chunks taken by the output callback, silence included
 *   silence      silence chunks (empty queue while a stream is open)
 *   follow_pops  pops that fed the speed follower (following on, lockstep on, non-silence chunk)
 *   depth_hist   queue depth after each pop, bin min(depth, 64)
 *   ratio_hist   ratio after each pop, bins 0..50 for [0.5, 1.0) in 0.01 steps, bin 51 for 1.0
 *   rate_sum     sum of production rates passed to each follow pop
 *   fades_out, fades_in  2 ms silence edge fade counters
 *   queue_frames configured output queue size; drivers: output streams opened
 */
struct AudioSpeedStats {
  u64 pops = 0;
  u64 silence = 0;
  u64 follow_pops = 0;
  u64 depth_hist[65] = {};
  u64 ratio_hist[52] = {};
  f64 rate_sum = 0.0;
  u64 fades_out = 0;
  u64 fades_in = 0;
  u32 queue_frames = 0;
  u32 drivers = 0;
};
static_assert(sizeof(AudioSpeedStats) == 992, "AudioSpeedStats ABI layout must remain 992 bytes");

/**
 * Title-facing audio controls and netplay audio telemetry served by rexapu.
 * Reachable via REX_INTERFACE(rex::netplay::IAudioTitleControl).
 */
REX_DECLARE_INTERFACE(IAudioTitleControl, 1)
  /**
   * Netplay diagnostics: silence chunks filled because an open stream had no queued frame, and the
   * current output queue depth in guest frames (256 samples). Either pointer may be null.
   */
  virtual void GetOutputStats(u64* silence_fills, u32* queue_depth) const = 0;

  /**
   * Netplay diagnostics: cumulative output speed follower counters.
   */
  virtual void GetSpeedStats(AudioSpeedStats* out) const = 0;

  /**
   * Measured game sound production rate from lockstep advance grants (1.0 = full speed; 1.0 until
   * the measurement window fills).
   */
  virtual f32 GetProductionRate() const = 0;

  /**
   * Enables or disables the output speed follower and 2 ms silence edge fades (apu.follow_speed).
   */
  virtual void SetSpeedFollowEnabled(bool enabled) = 0;
  virtual bool IsSpeedFollowEnabled() const = 0;

  /**
   * Notifies the speed follower when netplay audio lockstep starts or ends, resetting the
   * production-rate measurement window.
   */
  virtual void SetLockstepActive(bool active) = 0;
  virtual bool IsLockstepActive() const = 0;

  /**
   * Records a lockstep advance grant of `chunks` frames (n > 0) with the steady clock for the
   * production-rate window.
   */
  virtual void NotifyAdvanceGrant(u32 chunks) = 0;

  /**
   * Sets or reads the master output gain multiplier (1.0 = 100%, clamped to [0.0, 4.0]).
   */
  virtual void SetMasterGain(f32 gain) = 0;
  virtual f32 GetMasterGain() const = 0;

  /**
   * Enables or disables the soft limiter (0.98 ceiling, 0.01/chunk release) and legacy 5.1->stereo
   * downmix with 2.5x make-up gain.
   */
  virtual void SetLimiterEnabled(bool enabled) = 0;
  virtual bool IsLimiterEnabled() const = 0;

  /**
   * Returns the active output channel count (2 or 6).
   */
  virtual u32 GetOutputChannels() const = 0;

  /**
   * Returns both the OS device channel count and the active stream channel count.
   */
  virtual AudioOutputInfo GetOutputInfo() const = 0;

  /**
   * Sets or gets the speaker mode (0 = auto, 1 = stereo, 2 = surround). Applies when the device
   * opens (before AudioSystem::Start or on reopen).
   */
  virtual void SetSpeakerMode(i32 mode) = 0;
  virtual i32 GetSpeakerMode() const = 0;
};

}  // namespace rex::netplay
