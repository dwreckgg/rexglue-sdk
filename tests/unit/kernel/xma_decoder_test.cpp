/**
 * @file        tests/unit/kernel/xma_decoder_test.cpp
 * @brief       XMA decoder worker lifetime
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "kernel/xma/context.h"
#include "kernel/xma/decoder.h"
#include <rex/logging/logger.h>
#include <rex/ppc/mmio.h>
#include <rex/kernel/title_runtime.h>
#include <rex/netplay/lockstep.h>

#include "../kernel/kernel_fixture.h"
#include "kernel/title_state.h"

using rex::kernel::X_STATUS;

REX_TEST_CASE("An XMA decoder destroyed without Shutdown stops its worker", "[kernel][xma]") {
  rex::test::KernelFixture fixture;
  auto decoder = std::make_unique<rex::kernel::XMADecoder>(
      StateOf(fixture.GetRuntime()).GetFunctionDispatcher());
  REQUIRE(decoder->Setup() == rex::kernel::X_STATUS_SUCCESS);
  std::promise<void> destroyed;
  std::future<void> done = destroyed.get_future();
  std::thread([owned = std::move(decoder), signal = std::move(destroyed)]() mutable {
    owned.reset();
    signal.set_value();
  }).detach();
  CHECK(done.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
}

REX_TEST_CASE("An XMA decoder serves the APU block until it is destroyed", "[kernel][xma][mmio]") {
  rex::test::KernelFixture fixture;
  auto decoder = std::make_unique<rex::kernel::XMADecoder>(
      StateOf(fixture.GetRuntime()).GetFunctionDispatcher());
  REQUIRE(decoder->Setup() == rex::kernel::X_STATUS_SUCCESS);
  CHECK(rex::ppc::detail::mmio_slots[1].context == decoder.get());
  decoder.reset();
  CHECK(rex::ppc::detail::mmio_slots[1].context == nullptr);
}

namespace {

std::unique_ptr<rex::kernel::XMADecoder> MakeDecoder(rex::test::KernelFixture& fixture) {
  auto decoder = std::make_unique<rex::kernel::XMADecoder>(
      StateOf(fixture.GetRuntime()).GetFunctionDispatcher());
  REQUIRE(decoder->Setup() == rex::kernel::X_STATUS_SUCCESS);
  return decoder;
}

}  // namespace

REX_TEST_CASE("Releasing an XMA context twice leaves the released memory alone", "[kernel][xma]") {
  rex::test::KernelFixture fixture;
  auto decoder = MakeDecoder(fixture);
  const rex::u32 context = decoder->AllocateContext();
  REQUIRE(context != 0);
  auto* memory = StateOf(fixture.GetRuntime()).GetAddressSpace();
  decoder->ReleaseContext(context);
  *memory->TranslateVirtual<rex::u8*>(context) = 0x5A;
  decoder->ReleaseContext(context);
  CHECK(*memory->TranslateVirtual<rex::u8*>(context) == 0x5A);
}

REX_TEST_CASE("An XMA context call with a pointer outside the context array does nothing",
              "[kernel][xma]") {
  rex::test::KernelFixture fixture;
  auto decoder = MakeDecoder(fixture);
  decoder->ReleaseContext(0x1234);
  CHECK(decoder->BlockOnContext(0x1234, true));
  CHECK(decoder->BlockOnContext(0xFFFFFFFF, false));
}

REX_TEST_CASE("Two writes to the same unknown XMA register log one line", "[kernel][xma]") {
  rex::test::KernelFixture fixture;
  auto decoder = MakeDecoder(fixture);
  rex::Logger* logger = &REX_LOGGER();
  REQUIRE(logger);
  rex::log::LogCaptureSink sink;
  auto sink_guard = logger->AddSink(sink);
  constexpr rex::u32 kUnknown = 0x601 * 4;
  decoder->WriteRegister(kUnknown, 3);
  decoder->WriteRegister(kUnknown, 3);
  decoder->WriteRegister(kUnknown + 4, 3);
  sink_guard.Reset();
  std::vector<rex::log::CapturedMessage> out;
  sink.CopySince(0, out);
  std::vector<std::string> unknown;
  for (const auto& message : out) {
    if (message.category == "apu" && message.text.find("unknown register") != std::string::npos) {
      unknown.push_back(message.text);
    }
  }
  REQUIRE(unknown.size() == 2);
  CHECK(unknown[0].find("0601") != std::string::npos);
  CHECK(unknown[1].find("0602") != std::string::npos);
}

REX_TEST_CASE("Signaling an XMA context outside the context array writes no register",
              "[kernel][xma]") {
  rex::test::KernelFixture fixture;
  auto decoder = MakeDecoder(fixture);
  constexpr rex::u32 kEnableBase = 0x1940;
  const rex::u32 array = decoder->GetContextArrayAddress();
  std::array<rex::u32, 10> before{};
  for (rex::u32 i = 0; i < before.size(); ++i) {
    before[i] = decoder->ReadRegister(kEnableBase + i * 4);
  }
  CHECK_FALSE(decoder->SignalContext(kEnableBase, UINT32_MAX));
  CHECK_FALSE(decoder->SignalContext(kEnableBase, array - 64));
  CHECK_FALSE(decoder->SignalContext(kEnableBase, array + 320 * 64));
  for (rex::u32 i = 0; i < before.size(); ++i) {
    CHECK(decoder->ReadRegister(kEnableBase + i * 4) == before[i]);
  }
  CHECK(decoder->SignalContext(0x1A40, array + 5 * 64));
}

REX_TEST_CASE("An XMA loop end inside the packet header is no loop end", "[kernel][xma]") {
  const std::array<rex::u8, sizeof(rex::kernel::XMA_CONTEXT_DATA)> zeros{};
  rex::kernel::XMA_CONTEXT_DATA data(zeros.data());
  data.loop_count = 255;
  data.loop_start = 0;
  data.loop_end = 0;
  data.input_buffer_read_offset = rex::kernel::XMAContext::kBitsPerPacketHeader;
  CHECK_FALSE(rex::kernel::XMAContext::IsAtLoopEnd(data));

  data.loop_end = rex::kernel::XMAContext::kBitsPerPacketHeader;
  CHECK(rex::kernel::XMAContext::IsAtLoopEnd(data));

  data.loop_count = 0;
  CHECK_FALSE(rex::kernel::XMAContext::IsAtLoopEnd(data));
}

namespace {

class SweepDecoder final : public rex::kernel::XMADecoder {
 public:
  using XMADecoder::XMADecoder;

  /** Allocates a context of the title and returns it. */
  rex::kernel::XMAContext& AllocatedContext() {
    const rex::u32 address = AllocateContext();
    REQUIRE(address != 0);
    return contexts_[GetContextID(address)];
  }
  void Wake() { work_event_->Set(); }
};

struct XMALockstepOff {
  ~XMALockstepOff() { rex_audio_lockstep(0); }
};

/** Waits until the decoder took the work of a context. */
bool WaitForDecode(rex::kernel::XMAContext& context) {
  for (int i = 0; i < 1500 && context.IsEnabled(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return !context.IsEnabled();
}

constexpr rex::u32 kKickRegister = 0x1940;

}  // namespace

// Red when the worker sweep is gated with the lockstep off.
REX_TEST_CASE("The XMA worker decodes an enabled context with the audio lockstep off",
              "[kernel][xma][lockstep]") {
  rex::test::KernelFixture fixture;
  // On the heap as in APU: 320 contexts overflow a test thread's stack.
  auto owned = std::make_unique<SweepDecoder>(StateOf(fixture.GetRuntime()).GetFunctionDispatcher());
  SweepDecoder& decoder = *owned;
  REQUIRE(decoder.Setup() == rex::kernel::X_STATUS_SUCCESS);
  rex::kernel::XMAContext& context = decoder.AllocatedContext();
  REQUIRE(context.IsAllocated());
  context.Enable();
  decoder.Wake();
  CHECK(WaitForDecode(context));
}

// Red when the worker sweep runs in the lockstep, when a kick does not decode inline there, or when
// the worker stays off after it.
REX_TEST_CASE("The XMA worker decodes nothing in the audio lockstep and a kick decodes inline",
              "[kernel][xma][lockstep]") {
  rex::test::KernelFixture fixture;
  XMALockstepOff off;
  auto owned = std::make_unique<SweepDecoder>(StateOf(fixture.GetRuntime()).GetFunctionDispatcher());
  SweepDecoder& decoder = *owned;
  REQUIRE(decoder.Setup() == rex::kernel::X_STATUS_SUCCESS);
  rex::kernel::XMAContext& context = decoder.AllocatedContext();
  REQUIRE(context.IsAllocated());
  rex_audio_lockstep(1);
  context.Enable();
  decoder.Wake();
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  CHECK(context.IsEnabled());

  REQUIRE(decoder.SignalContext(
      kKickRegister, decoder.GetContextArrayAddress() + context.GetID() * 64));
  CHECK_FALSE(context.IsEnabled());

  context.Enable();
  rex_audio_lockstep(0);
  decoder.Wake();
  CHECK(WaitForDecode(context));
}

namespace {

struct LoopRequest {
  rex::u32 loop_start;
  rex::u32 loop_end;
  rex::u8 loop_count;
  rex::u8 loop_subframe_end;
  rex::u8 loop_subframe_skip;
};

// Loop points as a title passes them. Each row keeps its fields apart, and the rows cover a loop
// count of 0 and 255, both ends of each subframe field and a loop end at the 26 bit limit.
constexpr std::array<LoopRequest, 3> kLoopRequests = {{
    {111095, 907281, 255, 0, 1},
    {0x0123456, 0x2ABCDEF, 0, 3, 7},
    {32, 0x3FFFFFF, 1, 2, 0},
}};

using GuestBytes = std::array<rex::u8, sizeof(rex::kernel::XMA_CONTEXT_DATA)>;

rex::u32 LoadBigEndian(const GuestBytes& bytes, std::size_t offset) {
  return (rex::u32{bytes[offset]} << 24) | (rex::u32{bytes[offset + 1]} << 16) |
         (rex::u32{bytes[offset + 2]} << 8) | rex::u32{bytes[offset + 3]};
}

void StoreBigEndian(GuestBytes& bytes, std::size_t offset, rex::u32 value) {
  bytes[offset] = static_cast<rex::u8>(value >> 24);
  bytes[offset + 1] = static_cast<rex::u8>(value >> 16);
  bytes[offset + 2] = static_cast<rex::u8>(value >> 8);
  bytes[offset + 3] = static_cast<rex::u8>(value);
}

// The 12 byte request at the start of a buffer whose other bytes are never zero, so a read that
// strays past the request picks up values no row uses.
GuestBytes RequestBytes(const LoopRequest& request) {
  GuestBytes bytes{};
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<rex::u8>(0x80 | (i * 37));
  }
  StoreBigEndian(bytes, 0, request.loop_start);
  StoreBigEndian(bytes, 4, request.loop_end);
  bytes[8] = request.loop_count;
  bytes[9] = request.loop_subframe_end;
  bytes[10] = request.loop_subframe_skip;
  return bytes;
}

// A context whose every field holds a value a store of loop data would not write. The loop subframe
// fields are set to 1 and 5, which no row uses.
GuestBytes ContextBytes() {
  GuestBytes bytes{};
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<rex::u8>(0x11 + i * 53);
  }
  const rex::u32 dword1 = LoadBigEndian(bytes, 4);
  StoreBigEndian(bytes, 4, (dword1 & ~(0x3u << 12) & ~(0x7u << 17)) | (1u << 12) | (5u << 17));
  return bytes;
}

// The context bytes with only the five loop fields replaced, packed by hand from the hardware
// layout: loop_count in bits 12-19 of dword 0, loop_subframe_end in bits 12-13 and
// loop_subframe_skip in bits 17-19 of dword 1, loop_start and loop_end in bits 0-25 of dwords 3
// and 4.
GuestBytes ExpectedContextBytes(const LoopRequest& request) {
  GuestBytes bytes = ContextBytes();
  const rex::u32 dword0 = LoadBigEndian(bytes, 0);
  StoreBigEndian(bytes, 0, (dword0 & ~(0xFFu << 12)) | (rex::u32{request.loop_count} << 12));
  const rex::u32 dword1 = LoadBigEndian(bytes, 4);
  StoreBigEndian(bytes, 4,
                 (dword1 & ~(0x3u << 12) & ~(0x7u << 17)) |
                     (rex::u32{request.loop_subframe_end} << 12) |
                     (rex::u32{request.loop_subframe_skip} << 17));
  const rex::u32 dword3 = LoadBigEndian(bytes, 12);
  StoreBigEndian(bytes, 12, (dword3 & ~0x3FFFFFFu) | request.loop_start);
  const rex::u32 dword4 = LoadBigEndian(bytes, 16);
  StoreBigEndian(bytes, 16, (dword4 & ~0x3FFFFFFu) | request.loop_end);
  return bytes;
}

GuestBytes StoreLoopData(const LoopRequest& request) {
  alignas(16) GuestBytes context = ContextBytes();
  alignas(16) const GuestBytes request_bytes = RequestBytes(request);
  rex::kernel::XMA_CONTEXT_DATA data(context.data());
  data.SetLoopData(*reinterpret_cast<const rex::kernel::XMA_LOOP_DATA*>(request_bytes.data()));
  data.Store(context.data());
  return context;
}

}  // namespace

REX_TEST_CASE("XMA loop data from the title sets the five loop fields of a context",
              "[kernel][xma]") {
  const GuestBytes before_bytes = ContextBytes();
  const rex::kernel::XMA_CONTEXT_DATA before(before_bytes.data());
  for (const LoopRequest& request : kLoopRequests) {
    CAPTURE(request.loop_start, request.loop_end, rex::u32{request.loop_count},
            rex::u32{request.loop_subframe_end}, rex::u32{request.loop_subframe_skip});
    REQUIRE(before.loop_start != request.loop_start);
    REQUIRE(before.loop_end != request.loop_end);
    REQUIRE(before.loop_count != request.loop_count);
    REQUIRE(before.loop_subframe_end != request.loop_subframe_end);
    REQUIRE(before.loop_subframe_skip != request.loop_subframe_skip);

    const GuestBytes context = StoreLoopData(request);
    const rex::kernel::XMA_CONTEXT_DATA after(context.data());
    CHECK(after.loop_start == request.loop_start);
    CHECK(after.loop_end == request.loop_end);
    CHECK(after.loop_count == request.loop_count);
    CHECK(after.loop_subframe_end == request.loop_subframe_end);
    CHECK(after.loop_subframe_skip == request.loop_subframe_skip);
  }
}

REX_TEST_CASE("XMA loop data from the title leaves every other context field alone",
              "[kernel][xma]") {
  for (const LoopRequest& request : kLoopRequests) {
    CAPTURE(request.loop_start, request.loop_end, rex::u32{request.loop_count},
            rex::u32{request.loop_subframe_end}, rex::u32{request.loop_subframe_skip});
    const GuestBytes context = StoreLoopData(request);
    const GuestBytes expected = ExpectedContextBytes(request);
    for (std::size_t i = 0; i < context.size(); ++i) {
      CAPTURE(i);
      CHECK(context[i] == expected[i]);
    }
  }
}

namespace {

class TestXMAContext final : public rex::kernel::XMAContext {
 public:
  void SeedRemainingSubframes(rex::u8 count, rex::u8 fill_byte) {
    raw_frame_.fill(fill_byte);
    current_frame_remaining_subframes_ = count;
  }
  rex::u8 RemainingSubframes() const { return current_frame_remaining_subframes_; }
  void CallStoreContextMerged(const rex::kernel::XMA_CONTEXT_DATA& data,
                              const rex::kernel::XMA_CONTEXT_DATA& initial_data,
                              rex::u8* context_ptr) {
    StoreContextMerged(data, initial_data, context_ptr);
  }
};

rex::u32 AllocPhysicalZero(rex::kernel::GuestAddressSpace* memory, rex::u32 size) {
  auto* heap = memory->LookupHeapByType(true, 4096);
  REQUIRE(heap != nullptr);
  rex::u32 guest_addr = 0;
  REQUIRE(heap->Alloc(size, 4096, rex::kernel::kMemoryAllocationReserve |
                                      rex::kernel::kMemoryAllocationCommit,
                      rex::kernel::kMemoryProtectRead | rex::kernel::kMemoryProtectWrite, false,
                      &guest_addr));
  std::memset(memory->TranslateVirtual(guest_addr), 0, size);
  return guest_addr;
}

}  // namespace

REX_TEST_CASE("XMAInitializeContext preserves non-zero input_buffer_read_offset",
              "[kernel][xma]") {
  rex::test::KernelFixture fixture;
  auto& state = StateOf(fixture.GetRuntime());
  REQUIRE(state.AttachSystems(nullptr, nullptr, nullptr, nullptr, nullptr, rex::VideoMode{}));
  auto* memory = state.GetAddressSpace();
  constexpr rex::u32 kStream2Offset = (2u << 14) + 32u;

  fixture.RunOnGuestThread([&](rex::test::Caller& c) {
    const rex::u32 ctx_out = c.Alloc(4);
    REQUIRE(c.Kernel("XMACreateContext", {ctx_out}) == rex::kernel::X_STATUS_SUCCESS);
    const rex::u32 ctx_addr = c.Load32(ctx_out);
    REQUIRE(ctx_addr != 0);

    const rex::u32 in_buf = AllocPhysicalZero(memory, 2048 * 4);
    const rex::u32 out_buf = AllocPhysicalZero(memory, 2048);

    // XMA_CONTEXT_INIT: 56 bytes big-endian (see xboxkrnl_audio_xma.cpp).
    const rex::u32 init_addr = c.Alloc(56);
    c.Store32(init_addr + 0, in_buf);           // input_buffer_0_ptr
    c.Store32(init_addr + 4, 4);                // input_buffer_0_packet_count
    c.Store32(init_addr + 8, 0);                // input_buffer_1_ptr
    c.Store32(init_addr + 12, 0);               // input_buffer_1_packet_count
    c.Store32(init_addr + 16, kStream2Offset);  // input_buffer_read_offset
    c.Store32(init_addr + 20, out_buf);         // output_buffer_ptr
    c.Store32(init_addr + 24, 8);               // output_buffer_block_count
    c.Store32(init_addr + 28, 0);               // work_buffer_ptr
    c.Store32(init_addr + 32, 1);               // subframe_decode_count
    c.Store32(init_addr + 36, 1);               // channel_count (stereo)
    c.Store32(init_addr + 40, 3);               // sample_rate (48 kHz)

    REQUIRE(c.Kernel("XMAInitializeContext", {ctx_addr, init_addr}) == 0);

    const rex::kernel::XMA_CONTEXT_DATA after(memory->TranslateVirtual(ctx_addr));
    CHECK(after.input_buffer_read_offset == kStream2Offset);
    CHECK(after.output_buffer_block_count == 8);
    CHECK(after.is_stereo == 1);

    c.Kernel("XMAReleaseContext", {ctx_addr});
  });
}

REX_TEST_CASE("XMAContext::Work drains remaining subframes after input buffers become invalid",
              "[kernel][xma]") {
  rex::test::KernelFixture fixture;
  auto* memory = StateOf(fixture.GetRuntime()).GetAddressSpace();
  const rex::u32 ctx_addr = AllocPhysicalZero(memory, 64);
  const rex::u32 out_addr = AllocPhysicalZero(memory, 2048);
  const rex::u32 out_phys = memory->GetPhysicalAddress(out_addr);
  REQUIRE(out_phys != UINT32_MAX);

  auto ctx = std::make_unique<TestXMAContext>();
  REQUIRE(ctx->Setup(0, memory, ctx_addr) == 0);
  ctx->SetAllocated(true);

  rex::kernel::XMA_CONTEXT_DATA init(memory->TranslateVirtual(ctx_addr));
  init.input_buffer_0_packet_count = 1;  // non-consume-only context
  init.input_buffer_0_valid = 0;         // final packet already swapped out
  init.input_buffer_1_valid = 0;
  init.output_buffer_ptr = out_phys;
  init.output_buffer_block_count = 8;
  init.output_buffer_read_offset = 0;
  init.output_buffer_write_offset = 0;
  init.output_buffer_valid = 1;
  init.subframe_decode_count = 1;
  init.is_stereo = 0;
  init.Store(memory->TranslateVirtual(ctx_addr));

  ctx->SeedRemainingSubframes(4, 0x5A);
  ctx->Enable();
  REQUIRE(ctx->Work());

  const rex::kernel::XMA_CONTEXT_DATA after(memory->TranslateVirtual(ctx_addr));
  CHECK(after.output_buffer_write_offset == 4);
  CHECK(ctx->RemainingSubframes() == 0);
  CHECK(after.output_buffer_valid == 1);
}

REX_TEST_CASE("XMAContext::Work keeps output_buffer_valid set when zero blocks are written",
              "[kernel][xma]") {
  rex::test::KernelFixture fixture;
  auto* memory = StateOf(fixture.GetRuntime()).GetAddressSpace();
  const rex::u32 ctx_addr = AllocPhysicalZero(memory, 64);
  const rex::u32 in_addr = AllocPhysicalZero(memory, 2048);
  const rex::u32 out_addr = AllocPhysicalZero(memory, 2048);
  const rex::u32 in_phys = memory->GetPhysicalAddress(in_addr);
  const rex::u32 out_phys = memory->GetPhysicalAddress(out_addr);
  REQUIRE(in_phys != UINT32_MAX);
  REQUIRE(out_phys != UINT32_MAX);

  // Packet with skip_count = 0xFF (no decodable frames -> 0 blocks written).
  auto* pkt = memory->TranslateVirtual<rex::u8*>(in_addr);
  pkt[3] = 0xFF;

  auto ctx = std::make_unique<TestXMAContext>();
  REQUIRE(ctx->Setup(0, memory, ctx_addr) == 0);
  ctx->SetAllocated(true);

  rex::kernel::XMA_CONTEXT_DATA init(memory->TranslateVirtual(ctx_addr));
  init.input_buffer_0_ptr = in_phys;
  init.input_buffer_0_packet_count = 1;
  init.input_buffer_0_valid = 1;
  init.input_buffer_read_offset = rex::kernel::XMAContext::kBitsPerPacketHeader;
  init.output_buffer_ptr = out_phys;
  init.output_buffer_block_count = 8;
  init.output_buffer_read_offset = 0;
  init.output_buffer_write_offset = 0;
  init.output_buffer_valid = 1;
  init.subframe_decode_count = 1;
  init.Store(memory->TranslateVirtual(ctx_addr));

  ctx->Enable();
  REQUIRE(ctx->Work());

  const rex::kernel::XMA_CONTEXT_DATA after(memory->TranslateVirtual(ctx_addr));
  CHECK(after.output_buffer_write_offset == 0);
  CHECK(after.output_buffer_valid == 1);
}

REX_TEST_CASE("XMAContext::Work clears output_buffer_valid when writes fill and wrap the ring",
              "[kernel][xma]") {
  rex::test::KernelFixture fixture;
  auto* memory = StateOf(fixture.GetRuntime()).GetAddressSpace();
  const rex::u32 ctx_addr = AllocPhysicalZero(memory, 64);
  const rex::u32 out_addr = AllocPhysicalZero(memory, 1024);
  const rex::u32 out_phys = memory->GetPhysicalAddress(out_addr);
  REQUIRE(out_phys != UINT32_MAX);

  auto ctx = std::make_unique<TestXMAContext>();
  REQUIRE(ctx->Setup(0, memory, ctx_addr) == 0);
  ctx->SetAllocated(true);

  rex::kernel::XMA_CONTEXT_DATA init(memory->TranslateVirtual(ctx_addr));
  init.input_buffer_0_packet_count = 1;
  init.output_buffer_ptr = out_phys;
  init.output_buffer_block_count = 4;  // exact size of 4 mono subframes -> write wraps back to 0
  init.output_buffer_read_offset = 0;
  init.output_buffer_write_offset = 0;
  init.output_buffer_valid = 1;
  init.subframe_decode_count = 1;
  init.is_stereo = 0;
  init.Store(memory->TranslateVirtual(ctx_addr));

  ctx->SeedRemainingSubframes(4, 0x33);
  ctx->Enable();
  REQUIRE(ctx->Work());

  const rex::kernel::XMA_CONTEXT_DATA after(memory->TranslateVirtual(ctx_addr));
  CHECK(after.output_buffer_write_offset == 0);
  CHECK(after.output_buffer_valid == 0);
}

REX_TEST_CASE("XMAContext::StoreContextMerged preserves concurrent guest output_buffer_read_offset",
              "[kernel][xma]") {
  rex::test::KernelFixture fixture;
  auto* memory = StateOf(fixture.GetRuntime()).GetAddressSpace();
  const rex::u32 ctx_addr = AllocPhysicalZero(memory, 64);
  auto* ctx_ptr = memory->TranslateVirtual<rex::u8*>(ctx_addr);

  auto ctx = std::make_unique<TestXMAContext>();
  REQUIRE(ctx->Setup(0, memory, ctx_addr) == 0);

  rex::kernel::XMA_CONTEXT_DATA initial(ctx_ptr);
  initial.output_buffer_read_offset = 0;
  initial.output_buffer_write_offset = 0;
  initial.Store(ctx_ptr);

  rex::kernel::XMA_CONTEXT_DATA worked = initial;
  worked.output_buffer_write_offset = 4;

  // Simulate guest advancing output_buffer_read_offset while Work() was decoding.
  rex::kernel::XMA_CONTEXT_DATA guest_update(ctx_ptr);
  guest_update.output_buffer_read_offset = 3;
  guest_update.Store(ctx_ptr);

  ctx->CallStoreContextMerged(worked, initial, ctx_ptr);

  const rex::kernel::XMA_CONTEXT_DATA after(ctx_ptr);
  CHECK(after.output_buffer_write_offset == 4);
  CHECK(after.output_buffer_read_offset == 3);
}

REX_TEST_CASE("XAudioGetVoiceCategoryVolumeChangeMask clears mask without sleeping",
              "[kernel][xma]") {
  rex::test::KernelFixture fixture;
  fixture.RunOnGuestThread([&](rex::test::Caller& c) {
    const auto fn = rex::test::Caller::Resolve("XAudioGetVoiceCategoryVolumeChangeMask");
    const rex::u32 out_ptr = c.Alloc(4);
    c.Store32(out_ptr, 0xDEADBEEFu);

    constexpr int kCalls = 5000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kCalls; ++i) {
      REQUIRE(fn(c, {0x41550000u, out_ptr}) == 0);
    }
    const auto elapsed_us =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0)
            .count();

    CHECK(c.Load32(out_ptr) == 0);
    // 5000 calls of SleepFor(1us) mathematically take >= 5000 us; without sleeping this is < 500 us.
    CHECK(elapsed_us < 4000);
  });
}

REX_TEST_CASE("XMAContext::Work advances past an XMA1 frame whose 15-bit header spans two packets",
              "[kernel][xma]") {
  rex::test::KernelFixture fixture;
  auto* memory = StateOf(fixture.GetRuntime()).GetAddressSpace();
  const rex::u32 ctx_addr = AllocPhysicalZero(memory, 64);
  const rex::u32 in_addr = AllocPhysicalZero(memory, 2 * rex::kernel::XMAContext::kBytesPerPacket);
  const rex::u32 out_addr = AllocPhysicalZero(memory, 2048);
  const rex::u32 in_phys = memory->GetPhysicalAddress(in_addr);
  const rex::u32 out_phys = memory->GetPhysicalAddress(out_addr);
  REQUIRE(in_phys != UINT32_MAX);
  REQUIRE(out_phys != UINT32_MAX);

  auto write_bits = [](rex::u8* buf, rex::u32 bit_offset, rex::u32 value, rex::u32 width) {
    for (rex::u32 i = 0; i < width; ++i) {
      const rex::u32 pos = bit_offset + i;
      const rex::u8 bit = static_cast<rex::u8>((value >> (width - 1 - i)) & 1u);
      if (bit) {
        buf[pos >> 3] |= static_cast<rex::u8>(1u << (7u - (pos & 7u)));
      } else {
        buf[pos >> 3] &= static_cast<rex::u8>(~(1u << (7u - (pos & 7u))));
      }
    }
  };

  auto* pkt0 = memory->TranslateVirtual<rex::u8*>(in_addr);
  auto* pkt1 = pkt0 + rex::kernel::XMAContext::kBytesPerPacket;

  // XMA1 packets (metadata == 0, matching DOA4 sound banks):
  // Packet 0: first_frame_offset = 32 (header offset field = 0), skip_count = 0.
  // Place two frames in packet 0 so frame_count == 2 and the 3rd frame starts at bit 16376
  // (8 bits remaining < kBitsPerFrameHeader=15, so its 15-bit header spans into packet 1).
  pkt0[0] = 0x08;  // XMA1 seq=0, offset=0
  pkt0[1] = 0x00;
  pkt0[2] = 0x00;  // metadata = 0 (XMA1)
  pkt0[3] = 0x00;  // skip_count = 0

  // Frame 0: offset 32, size 8172 bits -> ends at 8204, trailing more-frames bit = 1.
  write_bits(pkt0, 32, 8172, 15);
  write_bits(pkt0, 32 + 8172 - 1, 1, 1);

  // Frame 1: offset 8204, size 8172 bits -> ends at 16376 (8 bits left in packet 0), more = 1.
  write_bits(pkt0, 8204, 8172, 15);
  write_bits(pkt0, 8204 + 8172 - 1, 1, 1);

  // Frame 2 (split header): starts at bit 16376 in pkt0, size = 128 bits (8 bits in pkt0, 120 in pkt1).
  // Top 8 bits of 15-bit value 128 (0b0000000_10000000) -> 0b00000001 at pkt0[2047];
  // bottom 7 bits (0b0000000) at pkt1 bits 32..38.
  write_bits(pkt0, 16376, 128 >> 7, 8);

  // Packet 1: first_frame_offset = 32 + 120 = 152 (offset field = 120), metadata = 0 (XMA1).
  const rex::u32 pkt1_off = 120;
  pkt1[0] = static_cast<rex::u8>(0x18 | ((pkt1_off >> 13) & 0x03));
  pkt1[1] = static_cast<rex::u8>((pkt1_off >> 5) & 0xFF);
  pkt1[2] = static_cast<rex::u8>((pkt1_off & 0x1F) << 3);  // metadata = 0 (XMA1)
  pkt1[3] = 0x00;
  write_bits(pkt1, 32, 128 & 0x7F, 7);
  // End-of-stream marker at packet 1's first_frame_offset (152): 0x7FFF.
  write_bits(pkt1, 32 + pkt1_off, 0x7FFF, 15);

  auto ctx = std::make_unique<TestXMAContext>();
  REQUIRE(ctx->Setup(0, memory, ctx_addr) == 0);
  ctx->SetAllocated(true);

  rex::kernel::XMA_CONTEXT_DATA init(memory->TranslateVirtual(ctx_addr));
  init.input_buffer_0_ptr = in_phys;
  init.input_buffer_0_packet_count = 2;
  init.input_buffer_0_valid = 1;
  init.input_buffer_read_offset = 16376;  // right on the split-header frame in packet 0
  init.output_buffer_ptr = out_phys;
  init.output_buffer_block_count = 8;
  init.output_buffer_read_offset = 0;
  init.output_buffer_write_offset = 0;
  init.output_buffer_valid = 1;
  init.subframe_decode_count = 1;
  init.sample_rate = 3;  // 48 kHz
  init.is_stereo = 0;
  init.Store(memory->TranslateVirtual(ctx_addr));

  ctx->Enable();
  REQUIRE(ctx->Work());

  const rex::kernel::XMA_CONTEXT_DATA after(memory->TranslateVirtual(ctx_addr));
  // Must have advanced out of packet 0 into packet 1 and consumed buffer 0 (hitting packet 1's
  // 0x7FFF end marker and swapping input buffers) rather than wrapping back into packet 0.
  CHECK(after.input_buffer_0_valid == 0);
  CHECK(after.current_buffer == 1);
  CHECK(after.error_status == 0);
}

REX_TEST_CASE(
    "XMAContext::Work visits a trailing split-header XMA1 frame from the preceding frame and "
    "recovers from transient buffer-boundary stalls",
    "[kernel][xma]") {
  rex::test::KernelFixture fixture;
  auto* memory = StateOf(fixture.GetRuntime()).GetAddressSpace();
  const rex::u32 ctx_addr = AllocPhysicalZero(memory, 64);
  const rex::u32 buf0_addr = AllocPhysicalZero(memory, rex::kernel::XMAContext::kBytesPerPacket);
  const rex::u32 buf1_addr = AllocPhysicalZero(memory, 2 * rex::kernel::XMAContext::kBytesPerPacket);
  const rex::u32 out_addr = AllocPhysicalZero(memory, 4096);
  const rex::u32 buf0_phys = memory->GetPhysicalAddress(buf0_addr);
  const rex::u32 buf1_phys = memory->GetPhysicalAddress(buf1_addr);
  const rex::u32 out_phys = memory->GetPhysicalAddress(out_addr);
  REQUIRE(buf0_phys != UINT32_MAX);
  REQUIRE(buf1_phys != UINT32_MAX);
  REQUIRE(out_phys != UINT32_MAX);

  auto write_bits = [](rex::u8* buf, rex::u32 bit_offset, rex::u32 value, rex::u32 width) {
    for (rex::u32 i = 0; i < width; ++i) {
      const rex::u32 pos = bit_offset + i;
      const rex::u8 bit = static_cast<rex::u8>((value >> (width - 1 - i)) & 1u);
      if (bit) {
        buf[pos >> 3] |= static_cast<rex::u8>(1u << (7u - (pos & 7u)));
      } else {
        buf[pos >> 3] &= static_cast<rex::u8>(~(1u << (7u - (pos & 7u))));
      }
    }
  };

  auto* pkt0 = memory->TranslateVirtual<rex::u8*>(buf0_addr);
  auto* buf1_pkt0 = memory->TranslateVirtual<rex::u8*>(buf1_addr);
  auto* buf1_pkt1 = buf1_pkt0 + rex::kernel::XMAContext::kBytesPerPacket;

  // Buffer 0 (1 packet): Frame 0 + Frame 1 + trailing split-header Frame 2 at bit 16376.
  pkt0[0] = 0x08;
  pkt0[1] = 0x00;
  pkt0[2] = 0x00;
  pkt0[3] = 0x00;
  write_bits(pkt0, 32, 8172, 15);
  write_bits(pkt0, 32 + 8172 - 1, 1, 1);
  write_bits(pkt0, 8204, 8172, 15);
  write_bits(pkt0, 8204 + 8172 - 1, 1, 1);
  // Frame 2 size = 128 bits (8 bits in buf0 pkt0, 120 bits in buf1 pkt0).
  write_bits(pkt0, 16376, 128 >> 7, 8);

  // Buffer 1 (2 packets):
  // Packet 0 is a continuation packet (offset > kMaxFrameSizeInBits) carrying the tail of Frame 2;
  // Packet 1 starts a normal frame (0x7FFF end marker) to verify continuation-pkt0 swap handling.
  const rex::u32 cont_off = 16384;  // > kMaxFrameSizeInBits (no new frame starts in buf1_pkt0)
  buf1_pkt0[0] = static_cast<rex::u8>(0x18 | ((cont_off >> 13) & 0x03));
  buf1_pkt0[1] = static_cast<rex::u8>((cont_off >> 5) & 0xFF);
  buf1_pkt0[2] = static_cast<rex::u8>((cont_off & 0x1F) << 3);
  buf1_pkt0[3] = 0x00;
  write_bits(buf1_pkt0, 32, 128 & 0x7F, 7);

  buf1_pkt1[0] = 0x28;  // seq=2, offset=0 (first_frame_offset = 32)
  buf1_pkt1[1] = 0x00;
  buf1_pkt1[2] = 0x00;
  buf1_pkt1[3] = 0x00;
  write_bits(buf1_pkt1, 32, 0x7FFF, 15);

  auto ctx = std::make_unique<TestXMAContext>();
  REQUIRE(ctx->Setup(0, memory, ctx_addr) == 0);
  ctx->SetAllocated(true);

  // Step 1: Start on Frame 1 (bit 8204) with ONLY Buffer 0 valid.
  // Decode must advance to Frame 2 at bit 16376 and stall (error_status == 4) with Buffer 0 STILL
  // valid rather than dropping Frame 2.
  {
    rex::kernel::XMA_CONTEXT_DATA init(memory->TranslateVirtual(ctx_addr));
    init.input_buffer_0_ptr = buf0_phys;
    init.input_buffer_0_packet_count = 1;
    init.input_buffer_0_valid = 1;
    init.input_buffer_1_ptr = buf1_phys;
    init.input_buffer_1_packet_count = 2;
    init.input_buffer_1_valid = 0;
    init.input_buffer_read_offset = 8204;
    init.output_buffer_ptr = out_phys;
    init.output_buffer_block_count = 16;
    init.output_buffer_read_offset = 0;
    init.output_buffer_write_offset = 0;
    init.output_buffer_valid = 1;
    init.subframe_decode_count = 1;
    init.sample_rate = 3;
    init.is_stereo = 0;
    init.current_buffer = 0;
    init.error_status = 0;
    init.Store(memory->TranslateVirtual(ctx_addr));
  }

  ctx->Enable();
  REQUIRE(ctx->Work());
  {
    const rex::kernel::XMA_CONTEXT_DATA stalled(memory->TranslateVirtual(ctx_addr));
    CHECK(stalled.input_buffer_read_offset == 16376);
    CHECK(stalled.input_buffer_0_valid == 1);
    CHECK(stalled.current_buffer == 0);
    CHECK(stalled.error_status == 4);
    CHECK(stalled.output_buffer_write_offset == 4);
  }

  // Step 2: Mark Buffer 1 valid and kick again. Decode must clear sticky error_status == 4,
  // decode the split-header Frame 2 across buf0/buf1 (producing 4 more output blocks), swap to
  // Buffer 1, skip continuation packet 0 onto packet 1, hit 0x7FFF, and finish cleanly with
  // error_status == 0.
  {
    rex::kernel::XMA_CONTEXT_DATA resume(memory->TranslateVirtual(ctx_addr));
    resume.input_buffer_1_valid = 1;
    resume.Store(memory->TranslateVirtual(ctx_addr));
  }

  ctx->Enable();
  REQUIRE(ctx->Work());
  {
    const rex::kernel::XMA_CONTEXT_DATA done(memory->TranslateVirtual(ctx_addr));
    CHECK(done.output_buffer_write_offset == 8);
    CHECK(done.input_buffer_0_valid == 0);
    CHECK(done.input_buffer_1_valid == 0);
    CHECK(done.error_status == 0);
  }

  // Step 3: With Frame 1's more-frames bit = 0, trailing bits are padding, not a split-header frame.
  write_bits(pkt0, 8204 + 8172 - 1, 0, 1);
  {
    rex::kernel::XMA_CONTEXT_DATA init(memory->TranslateVirtual(ctx_addr));
    init.input_buffer_0_ptr = buf0_phys;
    init.input_buffer_0_packet_count = 1;
    init.input_buffer_0_valid = 1;
    init.input_buffer_1_valid = 0;
    init.input_buffer_read_offset = 8204;
    init.output_buffer_ptr = out_phys;
    init.output_buffer_block_count = 16;
    init.output_buffer_read_offset = 0;
    init.output_buffer_write_offset = 0;
    init.output_buffer_valid = 1;
    init.subframe_decode_count = 1;
    init.sample_rate = 3;
    init.is_stereo = 0;
    init.current_buffer = 0;
    init.error_status = 0;
    init.Store(memory->TranslateVirtual(ctx_addr));
  }
  ctx->Enable();
  REQUIRE(ctx->Work());
  {
    const rex::kernel::XMA_CONTEXT_DATA padded(memory->TranslateVirtual(ctx_addr));
    CHECK(padded.input_buffer_0_valid == 0);
    CHECK(padded.current_buffer == 1);
    CHECK(padded.error_status == 0);
  }
}

REX_TEST_CASE(
    "XMAContext::Work swaps immediately on impossible trailing split-header prefix and advances "
    "past in-packet end markers in multi-packet buffers",
    "[kernel][xma]") {
  rex::test::KernelFixture fixture;
  auto* memory = StateOf(fixture.GetRuntime()).GetAddressSpace();
  const rex::u32 ctx_addr = AllocPhysicalZero(memory, 64);
  const rex::u32 buf_addr = AllocPhysicalZero(memory, 2 * rex::kernel::XMAContext::kBytesPerPacket);
  const rex::u32 out_addr = AllocPhysicalZero(memory, 4096);
  const rex::u32 buf_phys = memory->GetPhysicalAddress(buf_addr);
  const rex::u32 out_phys = memory->GetPhysicalAddress(out_addr);
  REQUIRE(buf_phys != UINT32_MAX);
  REQUIRE(out_phys != UINT32_MAX);

  auto write_bits = [](rex::u8* buf, rex::u32 bit_offset, rex::u32 value, rex::u32 width) {
    for (rex::u32 i = 0; i < width; ++i) {
      const rex::u32 pos = bit_offset + i;
      const rex::u8 bit = static_cast<rex::u8>((value >> (width - 1 - i)) & 1u);
      if (bit) {
        buf[pos >> 3] |= static_cast<rex::u8>(1u << (7u - (pos & 7u)));
      } else {
        buf[pos >> 3] &= static_cast<rex::u8>(~(1u << (7u - (pos & 7u))));
      }
    }
  };

  auto* pkt0 = memory->TranslateVirtual<rex::u8*>(buf_addr);
  auto* pkt1 = pkt0 + rex::kernel::XMAContext::kBytesPerPacket;

  auto ctx = std::make_unique<TestXMAContext>();
  REQUIRE(ctx->Setup(0, memory, ctx_addr) == 0);
  ctx->SetAllocated(true);

  // Case 1 (L2): 1-packet buffer ending with 8 all-ones bits (partial 0x7FFF marker, no next
  // buffer valid) must swap buffer 0 out immediately instead of stalling with error_status == 4.
  std::memset(pkt0, 0, rex::kernel::XMAContext::kBytesPerPacket);
  pkt0[0] = 0x08;
  write_bits(pkt0, 32, 8172, 15);
  write_bits(pkt0, 32 + 8172 - 1, 1, 1);
  write_bits(pkt0, 8204, 8172, 15);
  write_bits(pkt0, 8204 + 8172 - 1, 1, 1);
  write_bits(pkt0, 16376, 0xFF, 8);
  {
    rex::kernel::XMA_CONTEXT_DATA init(memory->TranslateVirtual(ctx_addr));
    init.input_buffer_0_ptr = buf_phys;
    init.input_buffer_0_packet_count = 1;
    init.input_buffer_0_valid = 1;
    init.input_buffer_1_valid = 0;
    init.input_buffer_read_offset = 16376;
    init.output_buffer_ptr = out_phys;
    init.output_buffer_block_count = 16;
    init.output_buffer_read_offset = 0;
    init.output_buffer_write_offset = 0;
    init.output_buffer_valid = 1;
    init.subframe_decode_count = 1;
    init.sample_rate = 3;
    init.is_stereo = 0;
    init.current_buffer = 0;
    init.error_status = 0;
    init.Store(memory->TranslateVirtual(ctx_addr));
  }
  ctx->Enable();
  REQUIRE(ctx->Work());
  {
    const rex::kernel::XMA_CONTEXT_DATA after(memory->TranslateVirtual(ctx_addr));
    CHECK(after.input_buffer_0_valid == 0);
    CHECK(after.current_buffer == 1);
    CHECK(after.error_status == 0);
  }

  // Case 2 (L3): 2-packet buffer where packet 0 hits an in-packet 0x7FFF marker must advance to
  // packet 1 and decode packet 1's frame instead of swapping buffer 0 out and dropping packet 1.
  std::memset(pkt0, 0, 2 * rex::kernel::XMAContext::kBytesPerPacket);
  pkt0[0] = 0x08;
  write_bits(pkt0, 32, 0x7FFF, 15);
  pkt1[0] = 0x18;  // seq=1, first_frame_offset = 32
  write_bits(pkt1, 32, 512, 15);
  write_bits(pkt1, 32 + 512 - 1, 0, 1);  // last frame in packet 1
  {
    rex::kernel::XMA_CONTEXT_DATA init(memory->TranslateVirtual(ctx_addr));
    init.input_buffer_0_ptr = buf_phys;
    init.input_buffer_0_packet_count = 2;
    init.input_buffer_0_valid = 1;
    init.input_buffer_1_valid = 0;
    init.input_buffer_read_offset = 32;
    init.output_buffer_ptr = out_phys;
    init.output_buffer_block_count = 16;
    init.output_buffer_read_offset = 0;
    init.output_buffer_write_offset = 0;
    init.output_buffer_valid = 1;
    init.subframe_decode_count = 1;
    init.sample_rate = 3;
    init.is_stereo = 0;
    init.current_buffer = 0;
    init.error_status = 0;
    init.Store(memory->TranslateVirtual(ctx_addr));
  }
  ctx->Enable();
  REQUIRE(ctx->Work());
  {
    const rex::kernel::XMA_CONTEXT_DATA after(memory->TranslateVirtual(ctx_addr));
    CHECK(after.output_buffer_write_offset == 4);
    CHECK(after.input_buffer_0_valid == 0);
    CHECK(after.current_buffer == 1);
    CHECK(after.error_status == 0);
  }
}
