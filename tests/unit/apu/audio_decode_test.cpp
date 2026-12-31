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

REX_TEST_CASE("XmaStreamDecoder::Flush resets kXma1 skip_packets state", "[apu][decode]") {
  rex::apu::XmaStreamDecoder decoder;
  rex::apu::XmaFormat fmt;
  fmt.codec = rex::apu::XmaCodec::kXma1;
  fmt.sample_rate = 48000;
  fmt.channels = 2;
  fmt.block_size = 2048;
  REQUIRE(decoder.Open(fmt));

  // XMA1 packet header: seq=0, nbpf=0, skip_packets=10. Remaining bytes are zero (frame_size=0,
  // so packet_done becomes 1 while skip_packets stays 10).
  std::array<u8, 2048> pkt_skip{};
  pkt_skip[3] = 10;

  // Malformed XMA1 packet with nbpf=0, skip_packets=0, and a non-zero frame_size (0x0100 = 256
  // bits) whose payload is invalid (all 0xFF). When skip_packets is non-zero, FFmpeg returns
  // block_align without calling decode_packet; once Flush() reopens the decoder, this packet is
  // decoded and rejected.
  std::array<u8, 2048> pkt_bad{};
  pkt_bad.fill(0xFF);
  pkt_bad[0] = 0x00;
  pkt_bad[1] = 0x00;
  pkt_bad[2] = 0x00;
  pkt_bad[3] = 0x00;
  pkt_bad[4] = 0x02;
  pkt_bad[5] = 0x00;

  std::vector<f32> out;
  REQUIRE(decoder.DecodePacket(pkt_skip, out));
  // Proves pkt_skip armed skip_packets > 0, so pkt_bad is skipped without error.
  CHECK(decoder.DecodePacket(pkt_bad, out));

  // Without reopening on kXma1, avcodec_flush_buffers leaves skip_packets > 0 and pkt_bad would
  // still be silently skipped.
  decoder.Flush();
  CHECK_FALSE(decoder.DecodePacket(pkt_bad, out));
}

REX_TEST_CASE("XmaStreamDecoder::DrainEof drains safely on unopened and open kXma1 streams",
              "[apu][decode]") {
  rex::apu::XmaStreamDecoder decoder;
  std::vector<f32> out;
  // Unopened decoder is a safe no-op.
  decoder.DrainEof(out);
  CHECK(out.empty());

  rex::apu::XmaFormat fmt;
  fmt.codec = rex::apu::XmaCodec::kXma1;
  fmt.sample_rate = 48000;
  fmt.channels = 2;
  fmt.block_size = 2048;
  REQUIRE(decoder.Open(fmt));

  // FFmpeg xma1 outputs one 512-frame IMDCT tail flush on first EOF drain, then nothing on a
  // repeated drain; Reset() cleanly reopens for subsequent packets.
  decoder.DrainEof(out);
  CHECK(out.size() == 512u * 2u);
  for (const f32 sample : out) {
    CHECK(std::isfinite(sample));
  }

  const size_t after_first = out.size();
  decoder.DrainEof(out);
  CHECK(out.size() == after_first);

  decoder.Reset();
  out.clear();
  decoder.DrainEof(out);
  CHECK(out.size() == 512u * 2u);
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
