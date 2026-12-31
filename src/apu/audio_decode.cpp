/**
 * @file        apu/audio_decode.cpp
 * @brief       XMA1/XMA2 and MP3 host-side decoding helpers backed by libavcodec
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <rex/apu/audio_decode.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

extern "C" {
#include "libavcodec/avcodec.h"
#include "libavutil/error.h"
#include "libavutil/mem.h"
}  // extern "C"

namespace rex::apu {

namespace {

constexpr u32 kXmaPacketSize = 2048;
constexpr u32 kXmaMaxChannels = 16;  // Matches FFmpeg wmaprodec XMA_MAX_CHANNELS.

std::string FfmpegErrorString(int errnum) {
  char buf[AV_ERROR_MAX_STRING_SIZE]{};
  av_strerror(errnum, buf, sizeof(buf));
  return std::string(buf);
}

void WriteLe16(std::vector<u8>& buf, size_t offset, u16 value) {
  buf[offset] = static_cast<u8>(value & 0xFFu);
  buf[offset + 1] = static_cast<u8>((value >> 8) & 0xFFu);
}

void WriteLe32(std::vector<u8>& buf, size_t offset, u32 value) {
  buf[offset] = static_cast<u8>(value & 0xFFu);
  buf[offset + 1] = static_cast<u8>((value >> 8) & 0xFFu);
  buf[offset + 2] = static_cast<u8>((value >> 16) & 0xFFu);
  buf[offset + 3] = static_cast<u8>((value >> 24) & 0xFFu);
}

u32 DefaultChannelMask(u32 channels) {
  switch (channels) {
    case 1:
      return 0x04u;  // FC
    case 2:
      return 0x03u;  // FL | FR
    case 6:
      return 0x3Fu;  // FL | FR | FC | LFE | BL | BR
    default:
      return channels >= 32 ? 0xFFFFFFFFu : ((1u << channels) - 1u);
  }
}

Result<void> ValidateXmaFormat(const XmaFormat& fmt) {
  if (fmt.channels == 0 || fmt.channels > kXmaMaxChannels) {
    return Err(ErrorCategory::kValidation, "invalid XMA channel count");
  }
  if (fmt.sample_rate == 0) {
    return Err(ErrorCategory::kValidation, "invalid XMA sample rate");
  }
  if (fmt.block_size == 0) {
    return Err(ErrorCategory::kValidation, "invalid XMA block size");
  }
  return Ok();
}

std::vector<u8> BuildXmaExtradata(const XmaFormat& fmt) {
  const u32 num_streams = (fmt.channels + 1u) / 2u;
  if (fmt.codec == XmaCodec::kXma2) {
    // 34-byte XMA2WAVEFORMATEX layout expected by FFmpeg xma_decode_init.
    std::vector<u8> extra(34, 0);
    WriteLe16(extra, 0, static_cast<u16>(num_streams));
    WriteLe32(extra, 2, DefaultChannelMask(fmt.channels));
    WriteLe32(extra, 10, fmt.block_size);
    extra[31] = 4;  // Encoder version.
    return extra;
  }

  // XMAWAVEFORMAT layout expected by FFmpeg xma_decode_init: 8 + 20 * num_streams bytes.
  // (28 bytes for 1 stream / 1-2 channels.)
  std::vector<u8> extra(8u + 20u * num_streams, 0);
  WriteLe16(extra, 0, 16);
  extra[4] = static_cast<u8>(num_streams);
  for (u32 i = 0; i < num_streams; ++i) {
    const u32 stream_channels = ((i + 1u) * 2u > fmt.channels) ? 1u : 2u;
    const size_t base = 8u + 20u * i;
    WriteLe32(extra, base + 4u, fmt.sample_rate);
    extra[base + 17u] = static_cast<u8>(stream_channels);
  }
  return extra;
}

f32 SanitizeSample(f32 sample) {
  return std::isfinite(sample) ? sample : 0.0f;
}

i16 FloatToI16(f32 sample) {
  if (!std::isfinite(sample)) {
    return 0;
  }
  const f32 clamped = std::clamp(sample, -1.0f, 1.0f);
  const long rounded = std::lrintf(clamped * 32767.0f);
  return static_cast<i16>(std::clamp(rounded, -32768L, 32767L));
}

Result<void> AppendFrameInterleavedF32(const AVFrame* frame, std::vector<f32>& out) {
  const int channels = frame->channels;
  const int nb_samples = frame->nb_samples;
  if (channels <= 0 || nb_samples <= 0) {
    return Ok();
  }

  const size_t base = out.size();
  const size_t count = static_cast<size_t>(channels) * static_cast<size_t>(nb_samples);
  out.resize(base + count);

  const auto fmt = static_cast<AVSampleFormat>(frame->format);
  switch (fmt) {
    case AV_SAMPLE_FMT_FLTP:
      for (int s = 0; s < nb_samples; ++s) {
        const size_t row = base + static_cast<size_t>(s) * static_cast<size_t>(channels);
        for (int c = 0; c < channels; ++c) {
          const auto* plane = reinterpret_cast<const f32*>(frame->extended_data[c]);
          out[row + static_cast<size_t>(c)] = SanitizeSample(plane[s]);
        }
      }
      return Ok();

    case AV_SAMPLE_FMT_FLT: {
      const auto* src = reinterpret_cast<const f32*>(frame->extended_data[0]);
      for (size_t i = 0; i < count; ++i) {
        out[base + i] = SanitizeSample(src[i]);
      }
      return Ok();
    }

    case AV_SAMPLE_FMT_S16P:
      for (int s = 0; s < nb_samples; ++s) {
        const size_t row = base + static_cast<size_t>(s) * static_cast<size_t>(channels);
        for (int c = 0; c < channels; ++c) {
          const auto* plane = reinterpret_cast<const i16*>(frame->extended_data[c]);
          out[row + static_cast<size_t>(c)] = static_cast<f32>(plane[s]) / 32768.0f;
        }
      }
      return Ok();

    case AV_SAMPLE_FMT_S16: {
      const auto* src = reinterpret_cast<const i16*>(frame->extended_data[0]);
      for (size_t i = 0; i < count; ++i) {
        out[base + i] = static_cast<f32>(src[i]) / 32768.0f;
      }
      return Ok();
    }

    default:
      out.resize(base);
      return Err(ErrorCategory::kFormat,
                 "unsupported decoded audio sample format " + std::to_string(frame->format));
  }
}

Result<void> DrainFrames(AVCodecContext* codec_ctx, AVFrame* frame, std::vector<f32>& out,
                         u32* out_sample_rate, u32* out_channels, bool* decoded_any) {
  for (;;) {
    const int ret = avcodec_receive_frame(codec_ctx, frame);
    if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) {
      return Ok();
    }
    if (ret < 0) {
      return Err(ErrorCategory::kFormat, "failed to receive audio frame: " + FfmpegErrorString(ret),
                 ret);
    }
    if (out_sample_rate && frame->sample_rate > 0) {
      *out_sample_rate = static_cast<u32>(frame->sample_rate);
    }
    if (out_channels && frame->channels > 0) {
      *out_channels = static_cast<u32>(frame->channels);
    }
    auto append = AppendFrameInterleavedF32(frame, out);
    av_frame_unref(frame);
    if (!append) {
      return append;
    }
    if (decoded_any) {
      *decoded_any = true;
    }
  }
}

Result<void> SendPacketAndDrain(AVCodecContext* codec_ctx, AVPacket* pkt, AVFrame* frame,
                                std::vector<f32>& out, u32* out_sample_rate, u32* out_channels,
                                bool* decoded_any) {
  int send_ret = avcodec_send_packet(codec_ctx, pkt);
  if (send_ret == AVERROR(EAGAIN)) {
    REX_TRY_VOID(DrainFrames(codec_ctx, frame, out, out_sample_rate, out_channels, decoded_any));
    send_ret = avcodec_send_packet(codec_ctx, pkt);
  }
  if (send_ret < 0 && send_ret != AVERROR_EOF) {
    return Err(ErrorCategory::kFormat,
               "failed to send audio packet: " + FfmpegErrorString(send_ret), send_ret);
  }
  return DrainFrames(codec_ctx, frame, out, out_sample_rate, out_channels, decoded_any);
}

struct XmaContext {
  XmaFormat format{};
  bool has_format = false;
  AVCodecContext* codec_ctx = nullptr;
  AVFrame* frame = nullptr;
  AVPacket* packet = nullptr;

  ~XmaContext() { Close(); }

  void Close() {
    if (packet) {
      av_packet_free(&packet);
    }
    if (frame) {
      av_frame_free(&frame);
    }
    if (codec_ctx) {
      avcodec_free_context(&codec_ctx);
    }
  }

  Result<void> Open(XmaFormat fmt) {
    REX_TRY_VOID(ValidateXmaFormat(fmt));
    Close();

    const AVCodecID codec_id = fmt.codec == XmaCodec::kXma1 ? AV_CODEC_ID_XMA1 : AV_CODEC_ID_XMA2;
    const AVCodec* codec = avcodec_find_decoder(codec_id);
    if (!codec) {
      return Err(ErrorCategory::kNotFound,
                 fmt.codec == XmaCodec::kXma1 ? "XMA1 decoder not found" : "XMA2 decoder not found");
    }

    codec_ctx = avcodec_alloc_context3(codec);
    if (!codec_ctx) {
      return Err(ErrorCategory::kMemory, "failed to allocate XMA AVCodecContext");
    }

    codec_ctx->sample_rate = static_cast<int>(fmt.sample_rate);
    codec_ctx->channels = static_cast<int>(fmt.channels);
    codec_ctx->block_align = static_cast<int>(kXmaPacketSize);
    codec_ctx->channel_layout = DefaultChannelMask(fmt.channels);

    const std::vector<u8> extradata = BuildXmaExtradata(fmt);
    auto* extra_buf = static_cast<u8*>(av_mallocz(extradata.size() + AV_INPUT_BUFFER_PADDING_SIZE));
    if (!extra_buf) {
      Close();
      return Err(ErrorCategory::kMemory, "failed to allocate XMA extradata");
    }
    std::memcpy(extra_buf, extradata.data(), extradata.size());
    codec_ctx->extradata = extra_buf;
    codec_ctx->extradata_size = static_cast<int>(extradata.size());

    const int open_ret = avcodec_open2(codec_ctx, codec, nullptr);
    if (open_ret < 0) {
      Close();
      return Err(ErrorCategory::kRuntime, "failed to open XMA decoder: " + FfmpegErrorString(open_ret),
                 open_ret);
    }

    frame = av_frame_alloc();
    packet = av_packet_alloc();
    if (!frame || !packet) {
      Close();
      return Err(ErrorCategory::kMemory, "failed to allocate XMA frame/packet");
    }

    format = fmt;
    has_format = true;
    return Ok();
  }

  Result<void> DecodePacket(std::span<const u8> data, std::vector<f32>& out_interleaved) {
    if (!codec_ctx || !frame || !packet) {
      return Err(ErrorCategory::kRuntime, "XMA decoder is not open");
    }
    if (data.empty()) {
      return Ok();
    }
    if (data.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
      return Err(ErrorCategory::kValidation, "XMA packet too large");
    }

    av_packet_unref(packet);
    const int alloc_ret = av_new_packet(packet, static_cast<int>(data.size()));
    if (alloc_ret < 0) {
      return Err(ErrorCategory::kMemory, "failed to allocate XMA packet buffer", alloc_ret);
    }
    std::memcpy(packet->data, data.data(), data.size());

    auto res = SendPacketAndDrain(codec_ctx, packet, frame, out_interleaved, nullptr, nullptr,
                                  nullptr);
    av_packet_unref(packet);
    return res;
  }

  void DrainEof(std::vector<f32>& out_interleaved) {
    if (!codec_ctx || !frame) {
      return;
    }
    (void)SendPacketAndDrain(codec_ctx, nullptr, frame, out_interleaved, nullptr, nullptr, nullptr);
  }
};

}  // namespace

struct XmaStreamDecoder::Impl {
  XmaContext ctx;
};

struct Mp3StreamDecoder::Impl {
  AVCodecContext* codec_ctx = nullptr;
  AVCodecParserContext* parser = nullptr;
  AVFrame* frame = nullptr;
  AVPacket* packet = nullptr;

  ~Impl() { Close(); }

  void Close() {
    if (packet) {
      av_packet_free(&packet);
    }
    if (frame) {
      av_frame_free(&frame);
    }
    if (parser) {
      av_parser_close(parser);
      parser = nullptr;
    }
    if (codec_ctx) {
      avcodec_free_context(&codec_ctx);
    }
  }

  Result<void> Open() {
    Close();

    const AVCodec* codec = avcodec_find_decoder_by_name("mp3float");
    if (!codec) {
      codec = avcodec_find_decoder(AV_CODEC_ID_MP3);
    }
    if (!codec) {
      return Err(ErrorCategory::kNotFound, "MP3 decoder not found");
    }

    codec_ctx = avcodec_alloc_context3(codec);
    if (!codec_ctx) {
      return Err(ErrorCategory::kMemory, "failed to allocate MP3 AVCodecContext");
    }

    const int open_ret = avcodec_open2(codec_ctx, codec, nullptr);
    if (open_ret < 0) {
      Close();
      return Err(ErrorCategory::kRuntime, "failed to open MP3 decoder: " + FfmpegErrorString(open_ret),
                 open_ret);
    }

    parser = av_parser_init(AV_CODEC_ID_MP3);
    if (!parser) {
      Close();
      return Err(ErrorCategory::kNotFound, "MP3 parser not found");
    }

    frame = av_frame_alloc();
    packet = av_packet_alloc();
    if (!frame || !packet) {
      Close();
      return Err(ErrorCategory::kMemory, "failed to allocate MP3 frame/packet");
    }
    return Ok();
  }

  void RecreateParser() {
    if (parser) {
      av_parser_close(parser);
    }
    parser = av_parser_init(AV_CODEC_ID_MP3);
  }
};

Result<DecodedPcm> DecodeXmaBuffer(std::span<const u8> data, const XmaFormat& fmt) {
  if (data.empty()) {
    return Err<DecodedPcm>(ErrorCategory::kValidation, "XMA input buffer is empty");
  }
  REX_TRY_VOID(ValidateXmaFormat(fmt));

  XmaContext ctx;
  REX_TRY_VOID(ctx.Open(fmt));

  std::vector<f32> interleaved;
  size_t offset = 0;
  int last_error = 0;
  std::string last_error_msg;
  while (offset < data.size()) {
    const size_t chunk = std::min<size_t>(kXmaPacketSize, data.size() - offset);
    auto res = ctx.DecodePacket(data.subspan(offset, chunk), interleaved);
    if (!res) {
      last_error = res.error().code;
      last_error_msg = res.error().message;
    }
    offset += chunk;
  }
  ctx.DrainEof(interleaved);

  if (interleaved.empty()) {
    if (!last_error_msg.empty()) {
      return Err<DecodedPcm>(ErrorCategory::kFormat, last_error_msg, last_error);
    }
    return Err<DecodedPcm>(ErrorCategory::kFormat, "XMA buffer decoded no audio samples");
  }

  DecodedPcm pcm;
  pcm.sample_rate = fmt.sample_rate;
  pcm.channels = fmt.channels;
  pcm.samples.reserve(interleaved.size());
  for (const f32 sample : interleaved) {
    pcm.samples.push_back(FloatToI16(sample));
  }
  return Ok(std::move(pcm));
}

XmaStreamDecoder::XmaStreamDecoder() = default;
XmaStreamDecoder::~XmaStreamDecoder() = default;
XmaStreamDecoder::XmaStreamDecoder(XmaStreamDecoder&&) noexcept = default;
XmaStreamDecoder& XmaStreamDecoder::operator=(XmaStreamDecoder&&) noexcept = default;

Result<void> XmaStreamDecoder::Open(XmaFormat fmt) {
  if (!impl_) {
    impl_ = std::make_unique<Impl>();
  }
  return impl_->ctx.Open(fmt);
}

Result<void> XmaStreamDecoder::DecodePacket(std::span<const u8> packet,
                                            std::vector<f32>& out_interleaved) {
  if (!impl_) {
    return Err(ErrorCategory::kRuntime, "XMA decoder is not open");
  }
  return impl_->ctx.DecodePacket(packet, out_interleaved);
}

void XmaStreamDecoder::DrainEof(std::vector<f32>& out_interleaved) {
  if (!impl_) {
    return;
  }
  impl_->ctx.DrainEof(out_interleaved);
}

void XmaStreamDecoder::Flush() {
  if (!impl_ || !impl_->ctx.codec_ctx) {
    return;
  }
  if (impl_->ctx.format.codec == XmaCodec::kXma1) {
    // ff_xma1_decoder declares no .flush callback, so reopen to clear internal state.
    Reset();
    return;
  }
  avcodec_flush_buffers(impl_->ctx.codec_ctx);
}

void XmaStreamDecoder::Reset() {
  if (!impl_ || !impl_->ctx.has_format) {
    return;
  }
  const XmaFormat fmt = impl_->ctx.format;
  (void)impl_->ctx.Open(fmt);
}

Mp3StreamDecoder::Mp3StreamDecoder() = default;
Mp3StreamDecoder::~Mp3StreamDecoder() = default;
Mp3StreamDecoder::Mp3StreamDecoder(Mp3StreamDecoder&&) noexcept = default;
Mp3StreamDecoder& Mp3StreamDecoder::operator=(Mp3StreamDecoder&&) noexcept = default;

Result<void> Mp3StreamDecoder::Open() {
  if (!impl_) {
    impl_ = std::make_unique<Impl>();
  }
  return impl_->Open();
}

Result<void> Mp3StreamDecoder::DecodeBytes(std::span<const u8> bytes,
                                           std::vector<f32>& out_interleaved, u32& sample_rate,
                                           u32& channels) {
  if (!impl_ || !impl_->codec_ctx || !impl_->parser || !impl_->frame || !impl_->packet) {
    return Err(ErrorCategory::kRuntime, "MP3 decoder is not open");
  }
  if (bytes.empty()) {
    return Ok();
  }
  if (bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return Err(ErrorCategory::kValidation, "MP3 input buffer too large");
  }

  std::vector<u8> padded(bytes.size() + AV_INPUT_BUFFER_PADDING_SIZE, 0);
  std::memcpy(padded.data(), bytes.data(), bytes.size());

  const u8* ptr = padded.data();
  int remaining = static_cast<int>(bytes.size());
  bool decoded_any = false;
  bool had_error = false;
  int last_error = 0;
  std::string last_error_msg;

  while (remaining > 0) {
    u8* parsed_data = nullptr;
    int parsed_size = 0;
    const int consumed = av_parser_parse2(impl_->parser, impl_->codec_ctx, &parsed_data,
                                          &parsed_size, ptr, remaining, AV_NOPTS_VALUE,
                                          AV_NOPTS_VALUE, 0);
    if (consumed < 0) {
      return Err(ErrorCategory::kFormat, "MP3 parser failed: " + FfmpegErrorString(consumed),
                 consumed);
    }
    ptr += consumed;
    remaining -= consumed;

    if (parsed_size <= 0) {
      continue;
    }

    av_packet_unref(impl_->packet);
    const int alloc_ret = av_new_packet(impl_->packet, parsed_size);
    if (alloc_ret < 0) {
      return Err(ErrorCategory::kMemory, "failed to allocate MP3 packet buffer", alloc_ret);
    }
    std::memcpy(impl_->packet->data, parsed_data, static_cast<size_t>(parsed_size));

    auto res = SendPacketAndDrain(impl_->codec_ctx, impl_->packet, impl_->frame, out_interleaved,
                                  &sample_rate, &channels, &decoded_any);
    av_packet_unref(impl_->packet);
    if (!res) {
      had_error = true;
      last_error = res.error().code;
      last_error_msg = res.error().message;
    }
  }

  if (sample_rate == 0 && impl_->codec_ctx->sample_rate > 0) {
    sample_rate = static_cast<u32>(impl_->codec_ctx->sample_rate);
  }
  if (channels == 0 && impl_->codec_ctx->channels > 0) {
    channels = static_cast<u32>(impl_->codec_ctx->channels);
  }

  if (had_error && !decoded_any) {
    return Err(ErrorCategory::kFormat, last_error_msg, last_error);
  }
  return Ok();
}

void Mp3StreamDecoder::Flush() {
  if (!impl_) {
    return;
  }
  if (impl_->codec_ctx) {
    avcodec_flush_buffers(impl_->codec_ctx);
  }
  impl_->RecreateParser();
}

void Mp3StreamDecoder::Reset() {
  if (!impl_) {
    return;
  }
  (void)impl_->Open();
}

}  // namespace rex::apu
