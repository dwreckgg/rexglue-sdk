/**
 * @file        tests/unit/apu/speaker_watch_test.cpp
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <rex/apu/speaker_mode.h>
#include <rex/types.h>

namespace {

using rex::apu::SpeakerMode;
using rex::apu::SpeakerWatch;

constexpr SpeakerMode kAuto = SpeakerMode::kAuto;

}  // namespace

REX_TEST_CASE("a stream follows the device between surround and stereo", "[apu][speakers]") {
  SpeakerWatch watch;
  watch.Opened(kAuto, 6, 6);
  CHECK_FALSE(watch.NeedsReopen(kAuto, 6));
  CHECK(watch.NeedsReopen(kAuto, 2));
  watch.Opened(kAuto, 2, 2);
  CHECK_FALSE(watch.NeedsReopen(kAuto, 2));
  CHECK(watch.NeedsReopen(kAuto, 8));
  watch.Opened(kAuto, 8, 6);
  CHECK_FALSE(watch.NeedsReopen(kAuto, 8));
  CHECK(watch.NeedsReopen(kAuto, 1));
}

REX_TEST_CASE("a stream stays open when the new device takes the same channels",
              "[apu][speakers]") {
  SpeakerWatch watch;
  watch.Opened(kAuto, 6, 6);
  CHECK_FALSE(watch.NeedsReopen(kAuto, 8));
  CHECK_FALSE(watch.NeedsReopen(kAuto, 4));
  CHECK(watch.NeedsReopen(kAuto, 2));
  watch.Opened(kAuto, 2, 2);
  CHECK_FALSE(watch.NeedsReopen(kAuto, 1));
  CHECK(watch.NeedsReopen(kAuto, 3));
}

REX_TEST_CASE("a chosen speaker mode never follows the device", "[apu][speakers]") {
  for (const SpeakerMode mode : {SpeakerMode::kStereo, SpeakerMode::kSurround}) {
    SpeakerWatch watch;
    watch.Opened(mode, 6, rex::apu::ChooseStreamChannels(mode, 6));
    CHECK_FALSE(watch.NeedsReopen(mode, 2));
    CHECK_FALSE(watch.NeedsReopen(mode, 8));

    // Chosen while the stream is open: it waits for the next open too.
    SpeakerWatch open;
    open.Opened(kAuto, 6, 6);
    CHECK_FALSE(open.NeedsReopen(mode, 2));
    SpeakerWatch stereo;
    stereo.Opened(kAuto, 2, 2);
    CHECK_FALSE(stereo.NeedsReopen(mode, 6));
  }
}

REX_TEST_CASE("a device with an unknown channel count changes nothing", "[apu][speakers]") {
  SpeakerWatch watch;
  watch.Opened(kAuto, 6, 6);
  CHECK_FALSE(watch.NeedsReopen(kAuto, 0));
  // The count from before the unknown one is no change.
  CHECK_FALSE(watch.NeedsReopen(kAuto, 6));
  CHECK(watch.NeedsReopen(kAuto, 2));
  // Nor does it stand for another device after a reopen that did not help.
  watch.Opened(kAuto, 6, 6);
  CHECK_FALSE(watch.NeedsReopen(kAuto, 2));
  CHECK_FALSE(watch.NeedsReopen(kAuto, 0));
  CHECK_FALSE(watch.NeedsReopen(kAuto, 2));
}

REX_TEST_CASE("a device that never matches its stream is reopened once", "[apu][speakers]") {
  // The count at open already disagrees with the stream, and stays.
  SpeakerWatch steady;
  steady.Opened(kAuto, 2, 6);
  CHECK(steady.NeedsReopen(kAuto, 2));
  steady.Opened(kAuto, 2, 6);
  CHECK_FALSE(steady.NeedsReopen(kAuto, 2));
  CHECK_FALSE(steady.NeedsReopen(kAuto, 2));

  // It opens with 6 channels every time and reports 2 a moment later.
  SpeakerWatch watch;
  watch.Opened(kAuto, 6, 6);
  rex::u32 reopens = 0;
  for (int i = 0; i < 20; ++i) {
    if (watch.NeedsReopen(kAuto, 2)) {
      ++reopens;
      watch.Opened(kAuto, 6, 6);
    }
  }
  CHECK(reopens == 1);
  CHECK_FALSE(watch.NeedsReopen(kAuto, 6));
  CHECK_FALSE(watch.NeedsReopen(kAuto, 2));

  // Another device in between is a real change, so a stereo device after it counts again.
  CHECK_FALSE(watch.NeedsReopen(kAuto, 8));
  CHECK(watch.NeedsReopen(kAuto, 2));
  watch.Opened(kAuto, 2, 2);
  CHECK(watch.NeedsReopen(kAuto, 6));
}

REX_TEST_CASE("a device that changes while its stream opens is reopened", "[apu][speakers]") {
  SpeakerWatch watch;
  watch.Opened(kAuto, 2, 6);
  CHECK(watch.NeedsReopen(kAuto, 2));
  watch.Opened(kAuto, 2, 2);
  CHECK_FALSE(watch.NeedsReopen(kAuto, 2));
}

REX_TEST_CASE("a speaker mode changed to auto waits for the next device", "[apu][speakers]") {
  SpeakerWatch watch;
  watch.Opened(SpeakerMode::kStereo, 6, 2);
  CHECK_FALSE(watch.NeedsReopen(kAuto, 6));
  CHECK(watch.NeedsReopen(kAuto, 8));
}

REX_TEST_CASE("a device opened after the last one was lost starts the watch afresh",
              "[apu][speakers]") {
  SpeakerWatch watch;
  watch.Opened(kAuto, 6, 6);
  CHECK(watch.NeedsReopen(kAuto, 2));
  watch.Opened(kAuto, 6, 6);
  CHECK_FALSE(watch.NeedsReopen(kAuto, 2));
  // Lost and opened again with no question in between.
  watch.Opened(kAuto, 6, 6);
  CHECK(watch.NeedsReopen(kAuto, 2));
}
