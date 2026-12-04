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
