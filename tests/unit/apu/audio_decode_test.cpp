/**
 * @file        tests/unit/apu/audio_decode_test.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <array>
#include <cmath>
#include <vector>

#include <rex/apu/audio_decode.h>
#include <rex/types.h>

REX_TEST_CASE("DecodeXmaBuffer rejects empty data and invalid channel counts cleanly",
              "[apu][decode]") {
  const std::array<u8, 2048> zeros{};

  CHECK_FALSE(rex::apu::DecodeXmaBuffer({}, rex::apu::XmaFormat{}));

  rex::apu::XmaFormat bad_zero_ch;
  bad_zero_ch.channels = 0;
  CHECK_FALSE(rex::apu::DecodeXmaBuffer(zeros, bad_zero_ch));

  rex::apu::XmaFormat bad_many_ch;
  bad_many_ch.channels = 17;
  CHECK_FALSE(rex::apu::DecodeXmaBuffer(zeros, bad_many_ch));

  rex::apu::XmaFormat bad_rate;
  bad_rate.sample_rate = 0;
  CHECK_FALSE(rex::apu::DecodeXmaBuffer(zeros, bad_rate));

  rex::apu::XmaFormat bad_block;
  bad_block.block_size = 0;
  CHECK_FALSE(rex::apu::DecodeXmaBuffer(zeros, bad_block));
}

REX_TEST_CASE("XmaStreamDecoder::Open succeeds for both kXma1 and kXma2", "[apu][decode]") {
  for (const rex::apu::XmaCodec codec : {rex::apu::XmaCodec::kXma1, rex::apu::XmaCodec::kXma2}) {
    CAPTURE(static_cast<int>(codec));
    for (const u32 channels : {1u, 2u, 6u}) {
      CAPTURE(channels);
      rex::apu::XmaStreamDecoder decoder;
      std::vector<f32> out;
      const std::array<u8, 2048> packet{};
      CHECK_FALSE(decoder.DecodePacket(packet, out));

      rex::apu::XmaFormat fmt;
      fmt.codec = codec;
      fmt.sample_rate = 48000;
      fmt.channels = channels;
      fmt.block_size = 2048;
      REQUIRE(decoder.Open(fmt));

      decoder.Flush();
      decoder.Reset();
    }
  }

  rex::apu::XmaStreamDecoder decoder;
  rex::apu::XmaFormat invalid;
  invalid.channels = 0;
  CHECK_FALSE(decoder.Open(invalid));
}

REX_TEST_CASE("Mp3StreamDecoder::Open succeeds and rejects truncated garbage without crashing",
              "[apu][decode]") {
  rex::apu::Mp3StreamDecoder decoder;
  std::vector<f32> out;
  u32 sample_rate = 0;
  u32 channels = 0;

  const std::array<u8, 4> truncated_sync{0xFF, 0xFB, 0x90, 0x00};
  CHECK_FALSE(decoder.DecodeBytes(truncated_sync, out, sample_rate, channels));

  REQUIRE(decoder.Open());
  CHECK(decoder.DecodeBytes({}, out, sample_rate, channels));
  CHECK(out.empty());

  const std::array<u8, 128> garbage = [] {
    std::array<u8, 128> buf{};
    buf[0] = 0xFF;
    buf[1] = 0xFB;
    buf[2] = 0x90;
    buf[3] = 0x00;
    for (size_t i = 4; i < buf.size(); ++i) {
      buf[i] = static_cast<u8>((i * 73 + 19) & 0xFF);
    }
    return buf;
  }();

  auto res = decoder.DecodeBytes(garbage, out, sample_rate, channels);
  if (res) {
    CHECK(out.empty());
  }
  for (const f32 sample : out) {
    CHECK(std::isfinite(sample));
  }

  decoder.Flush();
  decoder.Reset();
}
