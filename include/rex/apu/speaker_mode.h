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

}  // namespace rex::apu
