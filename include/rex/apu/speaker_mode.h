/**
 * @file        apu/speaker_mode.h
 * @brief       Speaker layout choice helpers for the audio system
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstdint>
#include <string_view>

#include <rex/netplay/audio_control.h>
#include <rex/types.h>

namespace rex::apu {

using rex::netplay::AudioOutputInfo;
using rex::netplay::SpeakerMode;

/** "auto" | "stereo" | "surround"; anything else is kAuto. */
inline SpeakerMode ParseSpeakerMode(std::string_view text) {
  if (text == "stereo") {
    return SpeakerMode::kStereo;
  }
  if (text == "surround") {
    return SpeakerMode::kSurround;
  }
  return SpeakerMode::kAuto;
}

inline std::string_view SpeakerModeName(SpeakerMode mode) {
  switch (mode) {
    case SpeakerMode::kStereo:
      return "stereo";
    case SpeakerMode::kSurround:
      return "surround";
    case SpeakerMode::kAuto:
    default:
      return "auto";
  }
}

/** Channels of the stream the audio system feeds the driver (2 or 6), given device channels. */
inline u8 ChooseStreamChannels(SpeakerMode mode, u32 device_channels) {
  switch (mode) {
    case SpeakerMode::kStereo:
      return 2;
    case SpeakerMode::kSurround:
      return 6;
    case SpeakerMode::kAuto:
    default:
      return device_channels <= 2 ? 2 : 6;
  }
}

/**
 * Says when an open stream no longer fits the device under it. SDL moves an open stream to the new
 * default device by itself, but the channels of the mix are chosen when the stream opens. Not
 * thread safe.
 */
class SpeakerWatch {
 public:
  /** The stream opened under `mode` with `stream` channels on a device of `device` channels. */
  void Opened(SpeakerMode mode, u32 device, u32 stream) {
    // A reopen that did not give the channels it was for would only be repeated.
    refused_ =
        asked_ != 0 && ChooseStreamChannels(SpeakerMode::kAuto, asked_) != stream ? asked_ : 0;
    asked_ = 0;
    opened_ = device;
    // The device can change while the stream opens, a misfit counts as a change not seen yet.
    seen_ = ChooseStreamChannels(mode, device) == stream ? device : 0;
    stream_ = stream;
  }

  /** True once per change of the device's channel count that needs another stream, 0 is unknown. */
  bool NeedsReopen(SpeakerMode mode, u32 device) {
    if (mode != SpeakerMode::kAuto || device == 0 || device == seen_) {
      return false;
    }
    seen_ = device;
    if (device != refused_ && device != opened_) {
      refused_ = 0;
    }
    if (device == refused_ || ChooseStreamChannels(mode, device) == stream_) {
      return false;
    }
    asked_ = device;
    return true;
  }

 private:
  u32 stream_ = 0;
  u32 opened_ = 0;  /**< The device's count when the stream opened. */
  u32 seen_ = 0;    /**< The device's count at the last look. */
  u32 asked_ = 0;   /**< The count the last reopen was for. */
  u32 refused_ = 0; /**< The count a reopen did not help with. */
};

}  // namespace rex::apu
