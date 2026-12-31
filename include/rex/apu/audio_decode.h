/**
 * @file        apu/audio_decode.h
 * @brief       XMA1/XMA2 and MP3 host-side decoding helpers
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <memory>
#include <span>
#include <vector>

#include <rex/platform.h>
#include <rex/result.h>
#include <rex/types.h>

namespace rex::apu {

struct DecodedPcm {
  std::vector<i16> samples;
  u32 sample_rate = 0;
  u32 channels = 0;
};

enum class XmaCodec : u8 {
  kXma1,
  kXma2,
};

struct XmaFormat {
  XmaCodec codec = XmaCodec::kXma2;
  u32 sample_rate = 48000;
  u32 channels = 2;
  u32 block_size = 2048;
};

/**
 * Decodes a complete XMA1 or XMA2 buffer into interleaved signed 16-bit PCM.
 */
REX_APU_API Result<DecodedPcm> DecodeXmaBuffer(std::span<const u8> data, const XmaFormat& fmt);

/**
 * Streaming XMA1/XMA2 packet decoder emitting interleaved float32 PCM samples.
 * Not thread safe.
 */
class REX_APU_API XmaStreamDecoder {
 public:
  XmaStreamDecoder();
  ~XmaStreamDecoder();
  XmaStreamDecoder(const XmaStreamDecoder&) = delete;
  XmaStreamDecoder& operator=(const XmaStreamDecoder&) = delete;
  XmaStreamDecoder(XmaStreamDecoder&&) noexcept;
  XmaStreamDecoder& operator=(XmaStreamDecoder&&) noexcept;

  [[nodiscard]] Result<void> Open(XmaFormat fmt);

  /** Decodes one XMA packet and appends interleaved f32 samples to out_interleaved. */
  [[nodiscard]] Result<void> DecodePacket(std::span<const u8> packet,
                                          std::vector<f32>& out_interleaved);

  /**
   * Drains delayed tail samples at end-of-stream and appends interleaved f32 samples to
   * out_interleaved. Call Reset() or Open() before feeding new packets afterward.
   */
  void DrainEof(std::vector<f32>& out_interleaved);

  /** Flushes buffered decoder state (for seeking or stream discontinuities). */
  void Flush();

  /** Resets the decoder cleanly back to its initial open state. */
  void Reset();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/**
 * Streaming MP3 byte-stream decoder emitting interleaved float32 PCM samples.
 * Not thread safe.
 */
class REX_APU_API Mp3StreamDecoder {
 public:
  Mp3StreamDecoder();
  ~Mp3StreamDecoder();
  Mp3StreamDecoder(const Mp3StreamDecoder&) = delete;
  Mp3StreamDecoder& operator=(const Mp3StreamDecoder&) = delete;
  Mp3StreamDecoder(Mp3StreamDecoder&&) noexcept;
  Mp3StreamDecoder& operator=(Mp3StreamDecoder&&) noexcept;

  [[nodiscard]] Result<void> Open();

  /**
   * Parses and decodes MP3 bytes and appends interleaved f32 samples to out_interleaved.
   * Updates sample_rate and channels when frame parameters become known.
   */
  [[nodiscard]] Result<void> DecodeBytes(std::span<const u8> bytes,
                                         std::vector<f32>& out_interleaved, u32& sample_rate,
                                         u32& channels);

  /** Flushes buffered parser and decoder state (for seeking or stream discontinuities). */
  void Flush();

  /** Resets the decoder cleanly back to its initial open state. */
  void Reset();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rex::apu
