/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <array>
#include <bit>
#include <bitset>
#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <string_view>

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include <format>

#include <rex/bit.h>
#include <rex/platform/perf.h>
#include <rex/logging/log_category.h>
#include <rex/chrono.h>
#include "gpu/xenos/command_processor.h"
#include "gpu/xenos/env_switch.h"
#include "gpu/xenos/msaa_policy.h"
#include "gpu/xenos/register_copy.h"
#include "gpu/xenos/xenos_graphics_driver_base.h"
#include <rex/gpu/cp_drain.h>
#include <rex/gpu/early_swap.h>
#include <rex/gpu/unlocked/scene.h>  // unlocked
#include <rex/savestate.h>
#include "gpu/xenos/physical_memory.h"
#include <rex/xenos/texture.h>
#include "gpu/xenos/sampler_info.h"
#include <rex/xenos/fetch.h>
#include <rex/xenos/format.h>
#include <rex/xenos/packet.h>
#include <rex/xenos/state.h>
#include <rex/assert.h>
#include <rex/math.h>
#include <rex/memory.h>
#include <rex/memory/stream.h>
#include <rex/utility.h>
#include <rex/platform/sync.h>

namespace rex::gpu {

using namespace rex::xenos;

namespace {

ReadbackResolveMode ParseReadbackResolveMode(std::string_view value) {
  if (value == "fast") {
    return ReadbackResolveMode::kFast;
  }
  if (value == "some") {
    return ReadbackResolveMode::kSome;
  }
  if (value == "full") {
    return ReadbackResolveMode::kFull;
  }
  return ReadbackResolveMode::kDisabled;
}

inline void CpuPause() noexcept {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
  asm volatile("yield" ::: "memory");
#endif
}

log::OncePerKey<1> store_failed_once;

void StoreReleaseHost(IPhysicalMemory& memory, u32 address, u32 value) {
  const u32 physical = address & kPhysicalAddressMask;
  if (auto stored = memory.StoreRelease32(physical, value); !stored) {
    REXGPU_WARN_ONCE(store_failed_once, 0, "GPU: Store to physical {:08X} failed, {}", physical,
                     stored.error().message);
  }
}

void StoreRelease(IPhysicalMemory& memory, u32 address, u32 value) {
  StoreReleaseHost(memory, address, rex::byte_swap(value));
}

u32 LoadAcquire(IPhysicalMemory& memory, u32 address) {
  auto value = memory.LoadAcquire32(address & kPhysicalAddressMask);
  return value ? rex::byte_swap(*value) : 0;
}

// GetRegisterInfo is a switch over every register; this is one bit per register.
bool IsKnownRegister(u32 index) {
  static const std::bitset<xenos::RegisterFile::kRegisterCount> kKnown = [] {
    std::bitset<xenos::RegisterFile::kRegisterCount> bits;
    for (u32 i = 0; i < xenos::RegisterFile::kRegisterCount; ++i) {
      bits[i] = xenos::RegisterFile::GetRegisterInfo(i) != nullptr;
    }
    return bits;
  }();
  return kKnown[index];
}

/**
 * For each register, the number of registers from it on, up to 255, that WriteRegister only stores:
 * known ones before the shader constants that no case of WriteRegister names.
 */
const std::array<u8, xenos::RegisterFile::kRegisterCount>& GetPlainRegisterRuns() {
  static const std::array<u8, xenos::RegisterFile::kRegisterCount> kRuns = [] {
    std::array<u8, xenos::RegisterFile::kRegisterCount> runs{};
    u32 run = 0;
    for (u32 i = std::to_underlying(xenos::Register::SHADER_CONSTANT_000_X); i-- > 0;) {
      bool plain = IsKnownRegister(i);
      switch (i) {
        case std::to_underlying(xenos::Register::COHER_STATUS_HOST):
        case std::to_underlying(xenos::Register::DC_LUT_RW_INDEX):
        case std::to_underlying(xenos::Register::DC_LUT_SEQ_COLOR):
        case std::to_underlying(xenos::Register::DC_LUT_PWL_DATA):
        case std::to_underlying(xenos::Register::DC_LUT_30_COLOR):
          plain = false;
          break;
        default:
          if (i >= std::to_underlying(xenos::Register::SCRATCH_REG0) &&
              i <= std::to_underlying(xenos::Register::SCRATCH_REG7)) {
            plain = false;
          }
          break;
      }
      run = plain ? std::min(run + 1, u32{255}) : 0;
      runs[i] = static_cast<u8>(run);
    }
    return runs;
  }();
  return kRuns;
}

}  // namespace

CommandProcessor::CommandProcessor(XenosGraphicsDriverBase* graphics_system, const TitleInfo& info,
                                   IPhysicalMemory& memory, IPhysicalWriteWatch& watch,
                                   IGuestInterrupts& interrupts)
    : title_info_(info),
      physical_memory_(memory),
      write_watch_(watch),
      guest_interrupts_(interrupts),
      graphics_system_(graphics_system),
      register_file_(graphics_system_->GetRegisterFile()),
      worker_running_(true),
      write_ptr_index_event_(rex::platform::Event::CreateAutoResetEvent(false)),
      register_wait_wake_event_(rex::platform::Event::CreateAutoResetEvent(false)),
      write_ptr_index_(0),
      drain_wake_event_(rex::platform::Event::CreateManualResetEvent(false)) {
  plain_register_writes_ = !EnvEquals("DOA4_GX_PLAIN_REGISTERS", "0");
  REX_ASSERT(write_ptr_index_event_ != nullptr);
  REX_ASSERT(register_wait_wake_event_ != nullptr);
  REX_ASSERT(drain_wake_event_ != nullptr);
}

CommandProcessor::~CommandProcessor() {
  UnregisterReadbackSettingWatches();
}

void CommandProcessor::RegisterReadbackSettingWatches() {
  if (!graphics_system_) {
    return;
  }
  readback_resolve_watch_ =
      graphics_system_->readback_resolve.Bind([this](const std::string& value) {
        cached_readback_resolve_mode_.store(ParseReadbackResolveMode(value),
                                            std::memory_order_release);
        cached_readback_resolve_non_default_.store(
            graphics_system_->readback_resolve.GetLayer() != SettingLayer::kDefault,
            std::memory_order_release);
      });
  readback_memexport_watch_ = graphics_system_->readback_memexport.Bind([this](const bool& value) {
    cached_readback_memexport_.store(value, std::memory_order_release);
  });
  if (driver_readback_memexport_ != nullptr) {
    driver_readback_memexport_watch_ =
        const_cast<Setting<bool>*>(driver_readback_memexport_)->Bind([this](const bool& value) {
          cached_driver_readback_memexport_.store(value, std::memory_order_release);
          cached_driver_readback_memexport_non_default_.store(
              driver_readback_memexport_->GetLayer() != SettingLayer::kDefault,
              std::memory_order_release);
        });
  }
}

void CommandProcessor::UnregisterReadbackSettingWatches() {
  driver_readback_memexport_watch_ = ScopeGuard();
  readback_memexport_watch_ = ScopeGuard();
  readback_resolve_watch_ = ScopeGuard();
}

void CommandProcessor::SetReadbackResolveOverride(std::string_view mode) {
  const ReadbackResolveMode parsed = ParseReadbackResolveMode(mode);
  CallInThread([this, parsed]() {
    readback_resolve_override_mode_.store(parsed, std::memory_order_release);
    readback_resolve_override_active_.store(true, std::memory_order_release);
  });
}

void CommandProcessor::NoteGuestWrite() {
  guest_write_progress_.fetch_add(1, std::memory_order_seq_cst);
  if (guest_write_waiters_.load(std::memory_order_seq_cst) > 0) {
    std::lock_guard<std::mutex> lock(guest_write_mutex_);
    guest_write_cv_.notify_all();
  }
}

bool CommandProcessor::WaitForGuestWriteProgress(u32 seen, std::chrono::microseconds limit) {
  guest_write_waiters_.fetch_add(1, std::memory_order_seq_cst);
  bool moved = false;
  {
    std::unique_lock<std::mutex> lock(guest_write_mutex_);
    moved = guest_write_cv_.wait_for(
        lock, limit, [this, seen] { return guest_write_progress_.load() != seen; });
  }
  guest_write_waiters_.fetch_sub(1, std::memory_order_seq_cst);
  return moved;
}

bool CommandProcessor::GetGpuTimingStats(pace_stats::GpuTimingStats* out) const {
  if (!out) {
    return false;
  }
  *out = pace_stats::GpuTimingStats{};
  out->guest_swap_count = GetSwapCount();
  return true;
}

xenos::TextureFetch CommandProcessor::GetSwapTextureFetch() const {
  if (swap_fetch_override_) {
    xenos::TextureFetch fetch;
    std::memcpy(&fetch, swap_fetch_override_, sizeof(fetch));
    return fetch;
  }
  return register_file_->GetTextureFetch(0);
}

bool CommandProcessor::Initialize() {
  for (u32 i = 0; i < 256; ++i) {
    u32 value = i * 0x3FF / 0xFF;
    xenos::reg::DC_LUT_30_COLOR& gamma_ramp_entry = gamma_ramp_256_entry_table_[i];
    gamma_ramp_entry.color_10_blue = value;
    gamma_ramp_entry.color_10_green = value;
    gamma_ramp_entry.color_10_red = value;
  }
  for (u32 i = 0; i < 128; ++i) {
    xenos::reg::DC_LUT_PWL_DATA gamma_ramp_entry = {};
    gamma_ramp_entry.base = (i * 0xFFFF / 0x7F) & ~UINT32_C(0x3F);
    gamma_ramp_entry.delta = i < 0x7F ? 0x200 : 0;
    for (u32 j = 0; j < 3; ++j) {
      gamma_ramp_pwl_rgb_[i][j] = gamma_ramp_entry;
    }
  }

  RegisterReadbackSettingWatches();

  // gpu.xenos.force_1x_msaa: msaa_policy.h operates on raw register bits; verify they match the
  // SDK register bitfields before latching the switch.
  {
    xenos::reg::RB_SURFACE_INFO layout_2x{};
    layout_2x.msaa_samples = xenos::MSAASamples::k2X;
    xenos::reg::RB_SURFACE_INFO layout_4x{};
    layout_4x.msaa_samples = xenos::MSAASamples::k4X;
    xenos::reg::RB_COPY_CONTROL layout_copy{};
    layout_copy.copy_sample_select = xenos::CopySampleSelect::k0123;
    const bool layout_ok =
        layout_2x.value == (UINT32_C(1) << msaa_policy::kMsaaShift) &&
        layout_4x.value == (UINT32_C(2) << msaa_policy::kMsaaShift) &&
        (layout_2x.value | layout_4x.value) == msaa_policy::kMsaaMask &&
        layout_copy.value ==
            (static_cast<u32>(xenos::CopySampleSelect::k0123) << msaa_policy::kSampleSelectShift) &&
        msaa_policy::kSampleSelectMask == (UINT32_C(7) << msaa_policy::kSampleSelectShift);
    const bool requested = graphics_system_ != nullptr && GetXenosSettings().force_1x_msaa.Get();
    if (layout_ok) {
      force_1x_msaa_ = requested;
    } else {
      REXGPU_ERROR("Xenos force 1x MSAA: register layout check failed, switch left off");
      force_1x_msaa_ = false;
    }
    force_1x_msaa_fired_ = false;
    force_1x_msaa_resolve_fired_ = false;
    REXGPU_INFO("Xenos force 1x MSAA: {} (gpu.xenos.force_1x_msaa={})",
                force_1x_msaa_ ? "on" : "off", requested ? "true" : "false");
  }

  worker_running_ = true;
  auto thread = guest_interrupts_.StartHostThread("GPU Commands", [this](const std::stop_token&) {
    worker_thread_id_ = std::this_thread::get_id();
    WorkerThreadMain();
  });
  if (!thread) {
    REXGPU_ERROR("Unable to start the command processor thread, {}", thread.error().message);
    return false;
  }
  worker_thread_ = std::move(*thread);

  return true;
}

void CommandProcessor::Shutdown() {
  worker_running_.store(false, std::memory_order_seq_cst);
  write_ptr_index_event_->Set();
  register_wait_wake_event_->Set();
  NoteGuestWrite();
  worker_thread_ = ScopeGuard();
  UnregisterReadbackSettingWatches();
}

void CommandProcessor::InitializeShaderStorage(
    [[maybe_unused]] const std::filesystem::path& cache_root, [[maybe_unused]] u32 title_id,
    [[maybe_unused]] bool blocking) {}

bool CommandProcessor::AcquireOcclusionQueryIndex(u32& host_index_out) {
  if (occlusion_query_cursor_ >= kMaxOcclusionQueries) {
    occlusion_query_cursor_ = 0;
  }
  host_index_out = occlusion_query_cursor_++;
  return true;
}

void CommandProcessor::InvalidateAllVertexBufferResidency() {
  vertex_buffers_in_sync_[0] = 0;
  vertex_buffers_in_sync_[1] = 0;
}

void CommandProcessor::InvalidateVertexBufferResidency(u32 vfetch_index) {
  if (vfetch_index >= kVertexFetchCount) {
    return;
  }
  vertex_buffers_in_sync_[vfetch_index >> 6] &= ~(static_cast<u64>(1) << (vfetch_index & 63));
}

void CommandProcessor::InvalidateVertexBufferResidencyRange(u32 first_vfetch, u32 last_vfetch) {
  if (first_vfetch > last_vfetch) {
    std::swap(first_vfetch, last_vfetch);
  }
  if (first_vfetch >= kVertexFetchCount) {
    return;
  }
  last_vfetch = std::min(last_vfetch, static_cast<u32>(kVertexFetchCount - 1));
  for (u32 vfetch_index = first_vfetch; vfetch_index <= last_vfetch; ++vfetch_index) {
    InvalidateVertexBufferResidency(vfetch_index);
  }
}

bool CommandProcessor::IsWorkerThread() {
  return worker_thread_id_.load() == std::this_thread::get_id();
}

bool CommandProcessor::HasPendingFns() {
  return !cp_drain::PendingEmpty(pending_count_);
}

void CommandProcessor::RunPendingFns() {
  cp_drain::RunPendingBatch(pending_mutex_, pending_fns_, pending_count_);
}

void CommandProcessor::CallInThread(rex::MoveOnlyFunction<void()> fn) {
  if (cp_drain::PendingEmpty(pending_count_) && IsWorkerThread()) {
    fn();
    return;
  }
  cp_drain::PushPending(pending_mutex_, pending_fns_, pending_count_, std::move(fn));
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (worker_waiting_.load(std::memory_order_seq_cst)) {
    write_ptr_index_event_->Set();
  }
}

void CommandProcessor::QueueForNextPass(rex::MoveOnlyFunction<void()> fn) {
  cp_drain::PushPending(pending_mutex_, pending_fns_, pending_count_, std::move(fn));
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (worker_waiting_.load(std::memory_order_seq_cst)) {
    write_ptr_index_event_->Set();
  }
}

void CommandProcessor::BeginDrainReleaseWait() {
  {
    std::lock_guard<std::mutex> lock(drain_wake_mutex_);
    drain_release_wait_.fetch_add(1, std::memory_order_seq_cst);
    if (drain_wake_event_) {
      drain_wake_event_->Set();
    }
  }
  if (register_wait_wake_event_) {
    register_wait_wake_event_->Set();
  }
  if (write_ptr_index_event_ && worker_waiting_.load(std::memory_order_seq_cst)) {
    write_ptr_index_event_->Set();
  }
}

void CommandProcessor::EndDrainReleaseWait() {
  std::lock_guard<std::mutex> lock(drain_wake_mutex_);
  if (drain_release_wait_.fetch_sub(1, std::memory_order_seq_cst) == 1 && drain_wake_event_) {
    drain_wake_event_->Reset();
  }
}

void CommandProcessor::CallInThreadAndWait(rex::MoveOnlyFunction<void()> fn) {
  if (!worker_running_ || IsWorkerThread()) {
    fn();
    return;
  }
  platform::Fence fence;
  CallInThread([&fn, &fence]() {
    fn();
    fence.Signal();
  });
  fence.Wait();
}

void CommandProcessor::CallInThreadNoWait(rex::MoveOnlyFunction<void()> fn) {
  if (!worker_running_ || IsWorkerThread()) {
    fn();
    return;
  }
  CallInThread(std::move(fn));
}

void CommandProcessor::ClearCaches() {}

void CommandProcessor::InvalidateGPUMemory() {}

ReadbackResolveMode CommandProcessor::GetReadbackResolveMode(
    bool legacy_readback_resolve_enabled) const {
  if (readback_resolve_override_active_.load(std::memory_order_acquire)) {
    return readback_resolve_override_mode_.load(std::memory_order_acquire);
  }
  const ReadbackResolveMode shared_mode =
      cached_readback_resolve_mode_.load(std::memory_order_acquire);
  if (shared_mode != ReadbackResolveMode::kDisabled ||
      cached_readback_resolve_non_default_.load(std::memory_order_acquire)) {
    return shared_mode;
  }
  return legacy_readback_resolve_enabled ? ReadbackResolveMode::kFast
                                         : ReadbackResolveMode::kDisabled;
}

bool CommandProcessor::IsReadbackMemexportEnabled() const {
  if (cached_driver_readback_memexport_non_default_.load(std::memory_order_acquire)) {
    return cached_driver_readback_memexport_.load(std::memory_order_acquire);
  }
  return cached_readback_memexport_.load(std::memory_order_acquire);
}

const XenosSettings& CommandProcessor::GetXenosSettings() const {
  return *graphics_system_;
}

void CommandProcessor::SetDesiredSwapPostEffect(SwapPostEffect swap_post_effect) {
  if (swap_post_effect_desired_ == swap_post_effect) {
    return;
  }
  swap_post_effect_desired_ = swap_post_effect;
  CallInThread([this, swap_post_effect]() { swap_post_effect_actual_ = swap_post_effect; });
}

void CommandProcessor::WorkerThreadMain() {
  rex::savestate::BindHostThreadKind(3, rex::savestate::kNameGpuCommands);
  if (!SetupContext()) {
    REXGPU_FATAL("Unable to setup command processor internal state");
  }

  while (worker_running_.load(std::memory_order_acquire)) {
    RunPendingFns();

    u32 write_ptr_index = write_ptr_index_.load(std::memory_order_acquire);
    if (write_ptr_index == 0xBAADF00D || primary_buffer_size_ == 0 ||
        read_ptr_index_ == write_ptr_index) {
      REX_PROFILE_SCOPE_TEXT("gpu", "rex::gpu::CommandProcessor::Stall");
      // Briefly spin with PAUSE to catch back-to-back kicks without a kernel transition, then park.
      PrepareForWait();
      constexpr u32 kIdlePauseSpins = 128;
      u32 spin_count = 0;
      while (worker_running_.load(std::memory_order_acquire) &&
             cp_drain::PendingEmpty(pending_count_) &&
             (write_ptr_index == 0xBAADF00D || primary_buffer_size_ == 0 ||
              read_ptr_index_ == write_ptr_index)) {
        if (spin_count < kIdlePauseSpins) {
          CpuPause();
          ++spin_count;
          write_ptr_index = write_ptr_index_.load(std::memory_order_acquire);
          continue;
        }
        worker_waiting_.store(true, std::memory_order_seq_cst);
        write_ptr_index = write_ptr_index_.load(std::memory_order_seq_cst);
        if (!worker_running_.load(std::memory_order_seq_cst) ||
            pending_count_.load(std::memory_order_seq_cst) != 0 ||
            (write_ptr_index != 0xBAADF00D && primary_buffer_size_ != 0 &&
             read_ptr_index_ != write_ptr_index)) {
          worker_waiting_.store(false, std::memory_order_release);
          break;
        }
        constexpr int kWaitTimeMs = 5;
        {
          rex::savestate::WaitScope ss_wait(true);
          WaitForWork(std::chrono::milliseconds(kWaitTimeMs));
        }
        worker_waiting_.store(false, std::memory_order_release);
        write_ptr_index = write_ptr_index_.load(std::memory_order_acquire);
      }
      ReturnFromWait();
      if (!worker_running_.load(std::memory_order_acquire) ||
          !cp_drain::PendingEmpty(pending_count_) || primary_buffer_size_ == 0) {
        continue;
      }
    }
    REX_ASSERT(read_ptr_index_ != write_ptr_index);

    read_ptr_index_ = ExecutePrimaryBuffer(read_ptr_index_, write_ptr_index);

    if (read_ptr_writeback_ptr_) {
      StoreReleaseHost(physical_memory_, read_ptr_writeback_ptr_, read_ptr_index_);
      NoteEmulatorWrite(read_ptr_writeback_ptr_, sizeof(u32));
      NoteGuestWrite();
    }
  }

  RunPendingFns();
  ShutdownContext();
}

bool CommandProcessor::SetupContext() {
  return true;
}

void CommandProcessor::ShutdownContext() {}

void CommandProcessor::InitializeRingBuffer(u32 ptr, u32 size_log2) {
  CallInThreadNoWait([this, ptr, size_log2]() {
    read_ptr_index_ = 0;
    primary_buffer_ptr_ = ptr;
    primary_buffer_size_ = static_cast<u32>(1) << (size_log2 + 3);
  });
}

void CommandProcessor::EnableReadPointerWriteBack(u32 ptr, u32 block_size_log2) {
  CallInThreadNoWait([this, ptr, block_size_log2]() {
    read_ptr_writeback_ptr_ = ptr;
    read_ptr_update_freq_ = static_cast<u32>(1) << block_size_log2 >> 2;
    if (read_ptr_writeback_ptr_) {
      StoreReleaseHost(physical_memory_, read_ptr_writeback_ptr_, read_ptr_index_);
      NoteEmulatorWrite(read_ptr_writeback_ptr_, sizeof(u32));
      NoteGuestWrite();
    }
  });
}

void CommandProcessor::UpdateWritePointer(u32 value) {
  write_ptr_index_.store(value, std::memory_order_seq_cst);
  if (worker_waiting_.load(std::memory_order_seq_cst)) {
    write_ptr_index_event_->Set();
  }
}

u32 CommandProcessor::ReadRegisterValue(u32 index) const {
  if (index < xenos::RegisterFile::kRegisterCount) {
    return register_file_->values[index];
  }
  auto it = extended_register_values_.find(index);
  return it != extended_register_values_.end() ? it->second : 0;
}

bool CommandProcessor::ArePlainRegisters(u32 index, u32 count) const {
  static const auto& runs = GetPlainRegisterRuns();
  return plain_register_writes_ && index < runs.size() && count <= runs[index];
}

void CommandProcessor::WriteRegister(u32 index, u32 value) {
  xenos::RegisterFile& regs = *register_file_;
  if (index >= xenos::RegisterFile::kRegisterCount) {
    auto [it, inserted] = extended_register_values_.insert_or_assign(index, value);
    (void)it;
    if (inserted) {
      REXGPU_WARN("register index {} is out of bounds and stored as an extended register", index);
    }
    return;
  }

  // Volatile for the WAIT_REG_MEM loop.
  const_cast<volatile u32&>(regs.values[index]) = value;
  if (!IsKnownRegister(index)) [[unlikely]] {
    REXGPU_WARN_ONCE(unknown_write_once_, index, "GPU: Write to unknown register ({:04X} = {:08X})",
                     index, value);
  }

  if (index >= std::to_underlying(xenos::Register::SCRATCH_REG0) &&
      index <= std::to_underlying(xenos::Register::SCRATCH_REG7)) {
    u32 scratch_reg = index - std::to_underlying(xenos::Register::SCRATCH_REG0);
    if ((1 << scratch_reg) & regs.values[std::to_underlying(xenos::Register::SCRATCH_UMSK)]) {
      u32 scratch_addr = regs.values[std::to_underlying(xenos::Register::SCRATCH_ADDR)];
      u32 mem_addr = scratch_addr + (scratch_reg * 4);
      StoreReleaseHost(physical_memory_, mem_addr, value);
      preswap_scratch_guard_.OnScratchWrite(mem_addr & kPhysicalAddressMask, value);
      NoteEmulatorWrite(mem_addr, sizeof(u32));
      NoteGuestWrite();
    }
  } else {
    switch (index) {
      // A COHER write sets the dirty flag so the next WAIT_REG_MEM blocks until memory syncs.
      case std::to_underlying(xenos::Register::COHER_STATUS_HOST): {
        const_cast<volatile u32&>(regs.values[index]) |= UINT32_C(0x80000000);
      } break;

      case std::to_underlying(xenos::Register::DC_LUT_RW_INDEX): {
        gamma_ramp_rw_component_ = 0;
      } break;

      case std::to_underlying(xenos::Register::DC_LUT_SEQ_COLOR): {
        REX_ASSERT((regs[std::to_underlying(xenos::Register::DC_LUT_RW_MODE)] & 0b1) == 0);
        auto gamma_ramp_rw_index = regs.Get<xenos::reg::DC_LUT_RW_INDEX>();
        // DC_LUT_SEQ_COLOR is ordered red, green, blue but the write enable mask blue, green, red.
        bool write_gamma_ramp_component =
            (regs[std::to_underlying(xenos::Register::DC_LUT_WRITE_EN_MASK)] &
             (UINT32_C(1) << (2 - gamma_ramp_rw_component_))) != 0;
        if (write_gamma_ramp_component) {
          xenos::reg::DC_LUT_30_COLOR& gamma_ramp_entry =
              gamma_ramp_256_entry_table_[gamma_ramp_rw_index.rw_index];
          // Bits 0:5 are hardwired to zero.
          u32 gamma_ramp_seq_color = regs.Get<xenos::reg::DC_LUT_SEQ_COLOR>().seq_color >> 6;
          switch (gamma_ramp_rw_component_) {
            case 0:
              gamma_ramp_entry.color_10_red = gamma_ramp_seq_color;
              break;
            case 1:
              gamma_ramp_entry.color_10_green = gamma_ramp_seq_color;
              break;
            case 2:
              gamma_ramp_entry.color_10_blue = gamma_ramp_seq_color;
              break;
            default:
              REX_UNHANDLED_CASE(gamma_ramp_rw_component_);
              break;
          }
        }
        if (++gamma_ramp_rw_component_ >= 3) {
          gamma_ramp_rw_component_ = 0;
          xenos::reg::DC_LUT_RW_INDEX new_gamma_ramp_rw_index = gamma_ramp_rw_index;
          ++new_gamma_ramp_rw_index.rw_index;
          WriteRegister(std::to_underlying(xenos::Register::DC_LUT_RW_INDEX),
                        std::bit_cast<u32>(new_gamma_ramp_rw_index));
        }
        if (write_gamma_ramp_component) {
          OnGammaRamp256EntryTableValueWritten();
        }
      } break;

      case std::to_underlying(xenos::Register::DC_LUT_PWL_DATA): {
        REX_ASSERT((regs[std::to_underlying(xenos::Register::DC_LUT_RW_MODE)] & 0b1) != 0);
        auto gamma_ramp_rw_index = regs.Get<xenos::reg::DC_LUT_RW_INDEX>();
        // Bit 7 of the index is ignored for PWL.
        u32 gamma_ramp_rw_index_pwl = gamma_ramp_rw_index.rw_index & 0x7F;
        bool write_gamma_ramp_component =
            (regs[std::to_underlying(xenos::Register::DC_LUT_WRITE_EN_MASK)] &
             (UINT32_C(1) << (2 - gamma_ramp_rw_component_))) != 0;
        if (write_gamma_ramp_component) {
          xenos::reg::DC_LUT_PWL_DATA& gamma_ramp_entry =
              gamma_ramp_pwl_rgb_[gamma_ramp_rw_index_pwl][gamma_ramp_rw_component_];
          auto gamma_ramp_value = regs.Get<xenos::reg::DC_LUT_PWL_DATA>();
          // Bits 0:5 are hardwired to zero.
          gamma_ramp_entry.base = gamma_ramp_value.base & ~UINT32_C(0x3F);
          gamma_ramp_entry.delta = gamma_ramp_value.delta & ~UINT32_C(0x3F);
        }
        if (++gamma_ramp_rw_component_ >= 3) {
          gamma_ramp_rw_component_ = 0;
          xenos::reg::DC_LUT_RW_INDEX new_gamma_ramp_rw_index = gamma_ramp_rw_index;
          new_gamma_ramp_rw_index.rw_index = (gamma_ramp_rw_index.rw_index & ~UINT32_C(0x7F)) |
                                             ((gamma_ramp_rw_index_pwl + 1) & 0x7F);
          WriteRegister(std::to_underlying(xenos::Register::DC_LUT_RW_INDEX),
                        std::bit_cast<u32>(new_gamma_ramp_rw_index));
        }
        if (write_gamma_ramp_component) {
          OnGammaRampPWLValueWritten();
        }
      } break;

      case std::to_underlying(xenos::Register::DC_LUT_30_COLOR): {
        REX_ASSERT((regs[std::to_underlying(xenos::Register::DC_LUT_RW_MODE)] & 0b1) == 0);
        auto gamma_ramp_rw_index = regs.Get<xenos::reg::DC_LUT_RW_INDEX>();
        u32 gamma_ramp_write_enable_mask =
            regs[std::to_underlying(xenos::Register::DC_LUT_WRITE_EN_MASK)] & 0b111;
        if (gamma_ramp_write_enable_mask) {
          xenos::reg::DC_LUT_30_COLOR& gamma_ramp_entry =
              gamma_ramp_256_entry_table_[gamma_ramp_rw_index.rw_index];
          auto gamma_ramp_value = regs.Get<xenos::reg::DC_LUT_30_COLOR>();
          if (gamma_ramp_write_enable_mask & 0b001) {
            gamma_ramp_entry.color_10_blue = gamma_ramp_value.color_10_blue;
          }
          if (gamma_ramp_write_enable_mask & 0b010) {
            gamma_ramp_entry.color_10_green = gamma_ramp_value.color_10_green;
          }
          if (gamma_ramp_write_enable_mask & 0b100) {
            gamma_ramp_entry.color_10_red = gamma_ramp_value.color_10_red;
          }
        }
        gamma_ramp_rw_component_ = 0;
        xenos::reg::DC_LUT_RW_INDEX new_gamma_ramp_rw_index = gamma_ramp_rw_index;
        ++new_gamma_ramp_rw_index.rw_index;
        WriteRegister(std::to_underlying(xenos::Register::DC_LUT_RW_INDEX),
                      std::bit_cast<u32>(new_gamma_ramp_rw_index));
        if (gamma_ramp_write_enable_mask) {
          OnGammaRamp256EntryTableValueWritten();
        }
      } break;

      default:
        break;
    }
  }
}

void CommandProcessor::WriteRegistersFromMem(u32 start_index, u32* base, u32 num_registers) {
  if (!num_registers) {
    return;
  }
  if (ArePlainRegisters(start_index, num_registers)) {
    CopyRegistersFromGuest(&register_file_->values[start_index], base, num_registers);
    return;
  }
  for (u32 i = 0; i < num_registers; ++i) {
    u32 data = memory::load<be_u32>(base + i);
    WriteRegister(start_index + i, data);
  }
}

void CommandProcessor::WriteRegisterRangeFromRing(memory::RingBuffer* ring, u32 base,
                                                  u32 num_registers) {
  if (!num_registers) {
    return;
  }
  memory::RingBuffer::ReadRange range =
      ring->BeginRead(static_cast<size_t>(num_registers) * sizeof(u32));
  if (ArePlainRegisters(base, num_registers)) {
    u32* const values = &register_file_->values[base];
    const u32 first_count = static_cast<u32>(range.first_length / sizeof(u32));
    const u32 second_count = static_cast<u32>(range.second_length / sizeof(u32));
    CopyRegistersFromGuest(values, range.first, first_count);
    CopyRegistersFromGuest(values + first_count, range.second, second_count);
    ring->EndRead(range);
    return;
  }
  if (range.first_length != 0) {
    u32 first_count = static_cast<u32>(range.first_length / sizeof(u32));
    WriteRegistersFromMem(base, reinterpret_cast<u32*>(const_cast<u8*>(range.first)), first_count);
    base += first_count;
  }
  if (range.second_length != 0) {
    WriteRegistersFromMem(base, reinterpret_cast<u32*>(const_cast<u8*>(range.second)),
                          static_cast<u32>(range.second_length / sizeof(u32)));
  }
  ring->EndRead(range);
}

void CommandProcessor::WriteALURangeFromRing(memory::RingBuffer* ring, u32 base,
                                             u32 num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x4000, num_registers);
}

void CommandProcessor::WriteFetchRangeFromRing(memory::RingBuffer* ring, u32 base,
                                               u32 num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x4800, num_registers);
}

void CommandProcessor::WriteBoolRangeFromRing(memory::RingBuffer* ring, u32 base,
                                              u32 num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x4900, num_registers);
}

void CommandProcessor::WriteLoopRangeFromRing(memory::RingBuffer* ring, u32 base,
                                              u32 num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x4908, num_registers);
}

void CommandProcessor::WriteRegisterBlockRangeFromRing(memory::RingBuffer* ring, u32 base,
                                                       u32 num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x2000, num_registers);
}

void CommandProcessor::WriteALURangeFromMem(u32 start_index, u32* base, u32 num_registers) {
  WriteRegistersFromMem(start_index + 0x4000, base, num_registers);
}

void CommandProcessor::WriteFetchRangeFromMem(u32 start_index, u32* base, u32 num_registers) {
  WriteRegistersFromMem(start_index + 0x4800, base, num_registers);
}

void CommandProcessor::WriteBoolRangeFromMem(u32 start_index, u32* base, u32 num_registers) {
  WriteRegistersFromMem(start_index + 0x4900, base, num_registers);
}

void CommandProcessor::WriteLoopRangeFromMem(u32 start_index, u32* base, u32 num_registers) {
  WriteRegistersFromMem(start_index + 0x4908, base, num_registers);
}

void CommandProcessor::WriteRegisterBlockRangeFromMem(u32 start_index, u32* base,
                                                      u32 num_registers) {
  WriteRegistersFromMem(start_index + 0x2000, base, num_registers);
}

void CommandProcessor::SyncCoherency() {
  REX_PROFILE_SCOPE("gpu");

  // Volatile because this may be called from the WAIT_REG_MEM loop.
  volatile u32* regs_volatile = register_file_->values;
  auto status_host = std::bit_cast<xenos::reg::COHER_STATUS_HOST>(
      static_cast<u32>(regs_volatile[std::to_underlying(xenos::Register::COHER_STATUS_HOST)]));
  u32 base_host = regs_volatile[std::to_underlying(xenos::Register::COHER_BASE_HOST)];
  u32 size_host = regs_volatile[std::to_underlying(xenos::Register::COHER_SIZE_HOST)];

  if (!status_host.status) {
    return;
  }

  const char* action = "N/A";
  if (status_host.vc_action_ena && status_host.tc_action_ena) {
    action = "VC | TC";
  } else if (status_host.tc_action_ena) {
    action = "TC";
  } else if (status_host.vc_action_ena) {
    action = "VC";
  }

  REXGPU_TRACE("Make {:08X} -> {:08X} ({}b) coherent, action = {}", base_host,
               base_host + size_host, size_host, action);

  regs_volatile[std::to_underlying(xenos::Register::COHER_STATUS_HOST)] = 0;
}

void CommandProcessor::PrepareForWait(bool /*is_memory*/, u32 /*address*/, u32 /*attempt*/) {}

void CommandProcessor::ReturnFromWait(bool /*is_memory*/, u32 /*address*/, u32 /*attempt*/) {}

void CommandProcessor::WaitForRegisterWake(std::chrono::milliseconds timeout) {
  rex::platform::Wait(register_wait_wake_event_.get(), false, timeout);
}

void CommandProcessor::WaitForWork(std::chrono::milliseconds timeout) {
  rex::platform::Wait(write_ptr_index_event_.get(), true, timeout);
}

u32 CommandProcessor::ExecutePrimaryBuffer(u32 read_index, u32 write_index) {
  REX_PROFILE_SCOPE("gpu");

  u8* primary_buffer =
      GetPhysicalForWrite(physical_memory_, primary_buffer_ptr_, primary_buffer_size_);
  if (!primary_buffer) {
    REXGPU_ERROR("primary ring buffer is outside physical memory");
    return write_index;
  }
  memory::RingBuffer reader(primary_buffer, primary_buffer_size_);
  reader.SetReadOffset(read_index * sizeof(u32));
  reader.SetWriteOffset(write_index * sizeof(u32));
  do {
    if (!ExecutePacket(&reader)) {
      REXGPU_ERROR("primary ring buffer failed to execute a packet");
      REX_ASSERT_ALWAYS();
      break;
    }
  } while (reader.GetReadCount());

  OnPrimaryBufferEnd();

  return write_index;
}

void CommandProcessor::ExecuteIndirectBuffer(u32 ptr, u32 count) {
  REX_PROFILE_SCOPE("gpu");

  u8* indirect_buffer = GetPhysicalForWrite(physical_memory_, ptr, count * sizeof(u32));
  if (!indirect_buffer) {
    REXGPU_ERROR("indirect buffer is outside physical memory");
    return;
  }
  memory::RingBuffer reader(indirect_buffer, count * sizeof(u32));
  reader.SetWriteOffset(count * sizeof(u32));
  do {
    if (!ExecutePacket(&reader)) {
      REXGPU_ERROR("indirect buffer failed to execute a packet");
      REX_ASSERT_ALWAYS();
      break;
    }
  } while (reader.GetReadCount());
}

void CommandProcessor::ExecutePacket(u32 ptr, u32 count) {
  u8* packet_buffer = GetPhysicalForWrite(physical_memory_, ptr, count * sizeof(u32));
  if (!packet_buffer) {
    REXGPU_ERROR("ExecutePacket buffer is outside physical memory");
    return;
  }
  memory::RingBuffer reader(packet_buffer, count * sizeof(u32));
  reader.SetWriteOffset(count * sizeof(u32));
  do {
    if (!ExecutePacket(&reader)) {
      REXGPU_ERROR("ExecutePacket failed to execute a packet");
      REX_ASSERT_ALWAYS();
      break;
    }
  } while (reader.GetReadCount());
}

bool CommandProcessor::ExecutePacket(memory::RingBuffer* reader) {
  const u32 packet = reader->ReadAndSwap<u32>();
  const u32 packet_type = packet >> 30;
  if (packet == 0) {
    return true;
  }

  if (packet == 0xCDCDCDCD) {
    REXGPU_WARN("GPU packet is CDCDCDCD, which probably means uninitialized memory was read");
  }

  if (graphics_system_ && graphics_system_->IsLagMarksEnabled()) {
    pace_stats::LagGpuSwap& pending = graphics_system_->LagGpuPending();
    if (pending.waits > 0 && packet_type != 0x02) {
      const bool is_nop3 = packet_type == 0x03 && ((packet >> 8) & 0x7F) == PM4_NOP;
      if (!is_nop3) {
        const u32 sig_byte = packet_type == 0x03   ? ((packet >> 8) & 0x7F)
                             : packet_type == 0x00 ? 0x80u
                                                   : 0x81u;
        if (pending.after_wait_packets < 4) {
          pending.after_wait_sig |= sig_byte << (pending.after_wait_packets * 8);
        }
        ++pending.after_wait_packets;
      }
    }
  }

  const bool keep_last_scratch =
      packet_type == 0x02 ||
      (packet_type == 0x03 &&
       (((packet >> 8) & 0x7F) == PM4_NOP || ((packet >> 8) & 0x7F) == PM4_WAIT_REG_MEM));
  if (!keep_last_scratch) {
    preswap_scratch_guard_.ClearLastScratchWrite();
  }

  switch (packet_type) {
    case 0x00:
      return ExecutePacketType0(reader, packet);
    case 0x01:
      return ExecutePacketType1(reader, packet);
    case 0x02:
      return ExecutePacketType2(reader, packet);
    case 0x03:
      return ExecutePacketType3(reader, packet);
    default:
      REX_UNHANDLED_CASE(packet_type);
      return false;
  }
}

bool CommandProcessor::ExecutePacketType0(memory::RingBuffer* reader, u32 packet) {
  u32 count = ((packet >> 16) & 0x3FFF) + 1;
  if (reader->GetReadCount() < count * sizeof(u32)) {
    REXGPU_FAIL(false, "ExecutePacketType0 overflow (read count {:08X}, packet count {:08X})",
                reader->GetReadCount(), count * sizeof(u32));
  }

  u32 base_index = (packet & 0x7FFF);
  u32 write_one_reg = (packet >> 15) & 0x1;
  if (write_one_reg || count == 1) {
    // One register: a range would cost more than the single write.
    if (count == 1 && ArePlainRegisters(base_index, 1)) {
      register_file_->values[base_index] = reader->ReadAndSwap<u32>();
      return true;
    }
    for (u32 m = 0; m < count; m++) {
      WriteRegister(base_index, reader->ReadAndSwap<u32>());
    }
  } else {
    // As a range, so that a backend can take a block of shader constants at once.
    WriteRegisterRangeFromRing(reader, base_index, count);
  }

  return true;
}

bool CommandProcessor::ExecutePacketType1(memory::RingBuffer* reader, u32 packet) {
  u32 reg_index_1 = packet & 0x7FF;
  u32 reg_index_2 = (packet >> 11) & 0x7FF;
  u32 reg_data_1 = reader->ReadAndSwap<u32>();
  u32 reg_data_2 = reader->ReadAndSwap<u32>();
  WriteRegister(reg_index_1, reg_data_1);
  WriteRegister(reg_index_2, reg_data_2);
  return true;
}

bool CommandProcessor::ExecutePacketType2([[maybe_unused]] memory::RingBuffer* reader,
                                          [[maybe_unused]] u32 packet) {
  return true;
}

bool CommandProcessor::ExecutePacketType3(memory::RingBuffer* reader, u32 packet) {
  u32 opcode = (packet >> 8) & 0x7F;
  u32 count = ((packet >> 16) & 0x3FFF) + 1;
  auto data_start_offset = reader->GetReadOffset();

  if (reader->GetReadCount() < count * sizeof(u32)) {
    REXGPU_FAIL(false, "ExecutePacketType3 overflow (read count {:08X}, packet count {:08X})",
                reader->GetReadCount(), count * sizeof(u32));
  }

  if (packet & 1) {
    bool any_pass = (bin_select_ & bin_mask_) != 0;
    if (!any_pass || opcode == PM4_XE_SWAP) {
      reader->AdvanceRead(count * sizeof(u32));
      return true;
    }
  }

  bool result = false;
  switch (opcode) {
    case PM4_ME_INIT:
      result = ExecutePacketType3_ME_INIT(reader, packet, count);
      break;
    case PM4_NOP:
      result = ExecutePacketType3_NOP(reader, packet, count);
      break;
    case PM4_INTERRUPT:
      result = ExecutePacketType3_INTERRUPT(reader, packet, count);
      break;
    case PM4_XE_SWAP:
      result = ExecutePacketType3_XE_SWAP(reader, packet, count);
      break;
    case PM4_INDIRECT_BUFFER:
    case PM4_INDIRECT_BUFFER_PFD:
      result = ExecutePacketType3_INDIRECT_BUFFER(reader, packet, count);
      break;
    case PM4_WAIT_REG_MEM:
      result = ExecutePacketType3_WAIT_REG_MEM(reader, packet, count);
      break;
    case PM4_REG_RMW:
      result = ExecutePacketType3_REG_RMW(reader, packet, count);
      break;
    case PM4_REG_TO_MEM:
      result = ExecutePacketType3_REG_TO_MEM(reader, packet, count);
      break;
    case PM4_MEM_WRITE:
      result = ExecutePacketType3_MEM_WRITE(reader, packet, count);
      break;
    case PM4_COND_WRITE:
      result = ExecutePacketType3_COND_WRITE(reader, packet, count);
      break;
    case PM4_EVENT_WRITE:
      result = ExecutePacketType3_EVENT_WRITE(reader, packet, count);
      break;
    case PM4_EVENT_WRITE_SHD:
      result = ExecutePacketType3_EVENT_WRITE_SHD(reader, packet, count);
      break;
    case PM4_EVENT_WRITE_EXT:
      result = ExecutePacketType3_EVENT_WRITE_EXT(reader, packet, count);
      break;
    case PM4_EVENT_WRITE_ZPD:
      result = ExecutePacketType3_EVENT_WRITE_ZPD(reader, packet, count);
      break;
    case PM4_DRAW_INDX:
      result = ExecutePacketType3_DRAW_INDX(reader, packet, count);
      break;
    case PM4_DRAW_INDX_2:
      result = ExecutePacketType3_DRAW_INDX_2(reader, packet, count);
      break;
    case PM4_SET_CONSTANT:
      result = ExecutePacketType3_SET_CONSTANT(reader, packet, count);
      break;
    case PM4_SET_CONSTANT2:
      result = ExecutePacketType3_SET_CONSTANT2(reader, packet, count);
      break;
    case PM4_LOAD_ALU_CONSTANT:
      result = ExecutePacketType3_LOAD_ALU_CONSTANT(reader, packet, count);
      break;
    case PM4_SET_SHADER_CONSTANTS:
      result = ExecutePacketType3_SET_SHADER_CONSTANTS(reader, packet, count);
      break;
    case PM4_IM_LOAD:
      result = ExecutePacketType3_IM_LOAD(reader, packet, count);
      break;
    case PM4_IM_LOAD_IMMEDIATE:
      result = ExecutePacketType3_IM_LOAD_IMMEDIATE(reader, packet, count);
      break;
    case PM4_INVALIDATE_STATE:
      result = ExecutePacketType3_INVALIDATE_STATE(reader, packet, count);
      break;
    case PM4_VIZ_QUERY:
      result = ExecutePacketType3_VIZ_QUERY(reader, packet, count);
      break;

    case PM4_SET_BIN_MASK_LO: {
      u32 value = reader->ReadAndSwap<u32>();
      bin_mask_ = (bin_mask_ & 0xFFFFFFFF00000000ull) | value;
      result = true;
    } break;
    case PM4_SET_BIN_MASK_HI: {
      u32 value = reader->ReadAndSwap<u32>();
      bin_mask_ = (bin_mask_ & 0xFFFFFFFFull) | (static_cast<u64>(value) << 32);
      result = true;
    } break;
    case PM4_SET_BIN_SELECT_LO: {
      u32 value = reader->ReadAndSwap<u32>();
      bin_select_ = (bin_select_ & 0xFFFFFFFF00000000ull) | value;
      result = true;
    } break;
    case PM4_SET_BIN_SELECT_HI: {
      u32 value = reader->ReadAndSwap<u32>();
      bin_select_ = (bin_select_ & 0xFFFFFFFFull) | (static_cast<u64>(value) << 32);
      result = true;
    } break;
    case PM4_SET_BIN_MASK: {
      REX_ASSERT(count == 2);
      u64 val_hi = reader->ReadAndSwap<u32>();
      u64 val_lo = reader->ReadAndSwap<u32>();
      bin_mask_ = (val_hi << 32) | val_lo;
      result = true;
    } break;
    case PM4_SET_BIN_SELECT: {
      REX_ASSERT(count == 2);
      u64 val_hi = reader->ReadAndSwap<u32>();
      u64 val_lo = reader->ReadAndSwap<u32>();
      bin_select_ = (val_hi << 32) | val_lo;
      result = true;
    } break;
    case PM4_CONTEXT_UPDATE: {
      REX_ASSERT(count == 1);
      u32 value = reader->ReadAndSwap<u32>();
      REXGPU_TRACE("GPU context update = {:08X}", value);
      REX_ASSERT(value == 0);
      result = true;
      break;
    }
    case PM4_WAIT_FOR_IDLE: {
      REX_ASSERT(count == 1);
      u32 value = reader->ReadAndSwap<u32>();
      REXGPU_TRACE("GPU wait for idle = {:08X}", value);
      result = true;
      break;
    }

    default:
      REXGPU_DEV("Unimplemented GPU opcode 0x{:02X} with count {}\n", opcode, count);
      REX_ASSERT_ALWAYS();
      reader->AdvanceRead(count * sizeof(u32));
      break;
  }

  REX_ASSERT(reader->GetReadOffset() ==
             (data_start_offset + (count * sizeof(u32))) % reader->GetCapacity());
  return result;
}

bool CommandProcessor::ExecutePacketType3_ME_INIT(memory::RingBuffer* reader,
                                                  [[maybe_unused]] u32 packet, u32 count) {
  me_bin_.clear();
  for (u32 i = 0; i < count; i++) {
    me_bin_.push_back(reader->ReadAndSwap<u32>());
  }

  return true;
}

bool CommandProcessor::ExecutePacketType3_NOP(memory::RingBuffer* reader,
                                              [[maybe_unused]] u32 packet, u32 count) {
  reader->AdvanceRead(count * sizeof(u32));
  return true;
}

bool CommandProcessor::ExecutePacketType3_INTERRUPT(memory::RingBuffer* reader,
                                                    [[maybe_unused]] u32 packet,
                                                    [[maybe_unused]] u32 count) {
  REX_PROFILE_SCOPE("gpu");

  u32 cpu_mask = reader->ReadAndSwap<u32>();
  for (int n = 0; n < 6; n++) {
    if (cpu_mask & (1 << n)) {
      if (graphics_system_) {
        graphics_system_->DispatchInterruptCallback(1, n);
      }
    }
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_XE_SWAP(memory::RingBuffer* reader,
                                                  [[maybe_unused]] u32 packet, u32 count) {
  REX_PROFILE_SCOPE("gpu");

#ifdef REXGLUE_ENABLE_PERF_COUNTERS
  {
    static u64 last_frame_tick = 0;
    u64 now = rex::Clock::GetHostTickCount();
    if (last_frame_tick) {
      u64 freq = rex::Clock::GetHostTickFrequency();
      i64 dt_us = static_cast<i64>((now - last_frame_tick) * 1000000 / freq);
      REX_PERF_SET("frame_time_us", dt_us);
      REX_PERF_SET("fps", freq / (now - last_frame_tick));
    }
    last_frame_tick = now;
  }
#endif
  rex::platform::Profiler::EndFrame();

  u32 magic = reader->ReadAndSwap<memory::FourCCT>();
  REX_ASSERT(magic == kSwapSignature);

  u32 frontbuffer_ptr = reader->ReadAndSwap<u32>();
  u32 frontbuffer_width = reader->ReadAndSwap<u32>();
  u32 frontbuffer_height = reader->ReadAndSwap<u32>();
  u32 lag_swap_index = 0;
  submit_snapshot_swap_ordinal_ = 0;
  if (count >= 5) {
    lag_swap_index = reader->ReadAndSwap<u32>();
    submit_snapshot_swap_ordinal_ = lag_swap_index;
    reader->AdvanceRead((count - 5) * sizeof(u32));
  } else {
    reader->AdvanceRead((count - 4) * sizeof(u32));
  }

  if (graphics_system_ && graphics_system_->IsLagMarksEnabled()) {
    graphics_system_->LagGpuSwapIndex() = lag_swap_index;
    pace_stats::LagGpuSwap& pending = graphics_system_->LagGpuPending();
    pending.qpc_swap = static_cast<i64>(Clock::GetHostTickCount());
    graphics_system_->LagGpuLastSwap() = pending;
    pending = {};
  }

  if (IsDiscardingFrame()) {
    const bool already_counted = early_swap_.valid;
    early_swap_.valid = false;
    if (unlocked::Instrumented()) unlocked::ClaimWait(already_counted);
    OnSubmitSnapshotFrameBoundary(submit_snapshot_swap_ordinal_, true);
    ++counter_;
    // Discarded rollback re-simulation frames never refresh guest output, so do not inflate swap_count_ (the
    // presented-swap counter used by the FPS readout); discard_swaps_executed_ tracks discarded swaps separately.
    discard_swaps_executed_.fetch_add(1, std::memory_order_relaxed);
    discard_tracker_.CountFrame();
    return true;
  }

  const bool presented_early = early_swap_.valid;
  bool matches = false;
  if (presented_early) {
    matches = early_swap_.frontbuffer_ptr == frontbuffer_ptr &&
              early_swap_.width == frontbuffer_width && early_swap_.height == frontbuffer_height;
    const u32 fetch_base = std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0);
    for (u32 i = 0; i < 6 && matches; ++i) {
      matches = register_file_->values[fetch_base + i] == early_swap_.fetch[i];
    }
    early_swap_.valid = false;
  }
  if (unlocked::Instrumented()) unlocked::ClaimWait(presented_early);  // unlocked: the waited loop's stamps, this swap's

  const early_swap::PacketAction swap_action = early_swap::AtSwapPacket(presented_early, matches);
  if (swap_action.issue_swap) {
    IssueSwap(frontbuffer_ptr, frontbuffer_width, frontbuffer_height);
    if (graphics_system_) {
      graphics_system_->NotifySwap();
    }
  }
  // Submit snapshot (D2): the frame boundary, at the packet's real execution (never at early
  // peek), before the next frame's first draw and the prefetch.
  OnSubmitSnapshotFrameBoundary(submit_snapshot_swap_ordinal_, false);
  PrefetchFrameUploads();

  ++counter_;
  if (swap_action.count_swap) {
    swap_count_.fetch_add(1, std::memory_order_release);
  }
  if (rex::savestate::Enabled()) {
    discard_swaps_executed_.fetch_add(1, std::memory_order_relaxed);
  }
  return true;
}

bool CommandProcessor::IsDiscardingFrame() {
  if (!rex::savestate::Enabled()) {
    return false;
  }
  return discard_tracker_.IsDiscarding(
      discard_swaps_executed_.load(std::memory_order_relaxed) + 1, &discard_cache_);
}

bool CommandProcessor::PeekFollowingXeSwap(memory::RingBuffer peek, u32* out_fetch,
                                           u32* out_frontbuffer_ptr, u32* out_width,
                                           u32* out_height, u32* out_lag_swap_index) const {
  auto next_packet = [&peek](u32* out_packet) {
    while (peek.GetReadCount() >= sizeof(u32)) {
      const u32 p = peek.ReadAndSwap<u32>();
      if (p == 0 || (p >> 30) == 0x02) {
        continue;
      }
      if ((p >> 30) == 0x03 && !(p & 1)) {
        const u32 op = (p >> 8) & 0x7F;
        if (op == PM4_NOP || op == PM4_MEM_WRITE) {
          const u32 skip_words = ((p >> 16) & 0x3FFF) + 1;
          if (peek.GetReadCount() < skip_words * sizeof(u32)) {
            return false;
          }
          peek.AdvanceRead(skip_words * sizeof(u32));
          continue;
        }
      }
      *out_packet = p;
      return true;
    }
    return false;
  };
  u32 packet = 0;
  const u32 expected_fetch0 = xenos::BuildPacketType0(
      std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0), 6);
  if (!next_packet(&packet) || packet != expected_fetch0 ||
      peek.GetReadCount() < 6 * sizeof(u32)) {
    return false;
  }
  u32 fetch[6];
  for (u32 i = 0; i < 6; ++i) {
    fetch[i] = peek.ReadAndSwap<u32>();
  }
  if (!next_packet(&packet) || (packet >> 30) != 0x03 || ((packet >> 8) & 0x7F) != PM4_XE_SWAP ||
      (packet & 1)) {
    return false;
  }
  const u32 count = ((packet >> 16) & 0x3FFF) + 1;
  if (count < 4 || peek.GetReadCount() < count * sizeof(u32) ||
      peek.ReadAndSwap<memory::FourCCT>() != kSwapSignature) {
    return false;
  }
  const u32 frontbuffer_ptr = peek.ReadAndSwap<u32>();
  const u32 frontbuffer_width = peek.ReadAndSwap<u32>();
  const u32 frontbuffer_height = peek.ReadAndSwap<u32>();
  const u32 lag_swap_index = count >= 5 ? peek.ReadAndSwap<u32>() : 0;
  if (out_fetch) {
    for (u32 i = 0; i < 6; ++i) {
      out_fetch[i] = fetch[i];
    }
  }
  if (out_frontbuffer_ptr) {
    *out_frontbuffer_ptr = frontbuffer_ptr;
  }
  if (out_width) {
    *out_width = frontbuffer_width;
  }
  if (out_height) {
    *out_height = frontbuffer_height;
  }
  if (out_lag_swap_index) {
    *out_lag_swap_index = lag_swap_index;
  }
  return true;
}

bool CommandProcessor::IsWaitBeforeXeSwap(memory::RingBuffer peek) const {
  return PeekFollowingXeSwap(peek, nullptr, nullptr, nullptr, nullptr, nullptr);
}

bool CommandProcessor::PresentBeforeVblankWait(memory::RingBuffer peek, i64 lag_wait_enter,
                                               u32 wait_poll, u32 wait_ref, u32 wait_info) {
  u32 fetch[6] = {};
  u32 frontbuffer_ptr = 0;
  u32 frontbuffer_width = 0;
  u32 frontbuffer_height = 0;
  u32 lag_swap_index = 0;
  if (!PeekFollowingXeSwap(peek, fetch, &frontbuffer_ptr, &frontbuffer_width, &frontbuffer_height,
                           &lag_swap_index)) {
    return false;
  }

  if (graphics_system_ && graphics_system_->IsLagMarksEnabled()) {
    graphics_system_->LagGpuSwapIndex() = lag_swap_index;
    pace_stats::LagGpuSwap record = graphics_system_->LagGpuPending();
    record.qpc_wait_enter = lag_wait_enter;
    record.qpc_wait_wake = 0;
    record.qpc_vblank = 0;
    ++record.waits;
    record.wait_poll = wait_poll;
    record.wait_ref = wait_ref;
    record.wait_info = wait_info;
    record.after_wait_packets = 0;
    record.after_wait_sig = 0;
    record.qpc_swap = static_cast<i64>(Clock::GetHostTickCount());
    record.flags |= pace_stats::kLagGpuSwapEarly;
    graphics_system_->LagGpuLastSwap() = record;
  }

  swap_fetch_override_ = fetch;
  const bool refreshed = IssueSwap(frontbuffer_ptr, frontbuffer_width, frontbuffer_height);
  swap_fetch_override_ = nullptr;
  if (!refreshed) {
    if (graphics_system_ && graphics_system_->IsLagMarksEnabled()) {
      graphics_system_->LagGpuLastSwap().flags &= ~pace_stats::kLagGpuSwapEarly;
    }
    return false;
  }

  if (graphics_system_) {
    graphics_system_->NotifySwap();
  }
  swap_count_.fetch_add(1, std::memory_order_release);
  early_swap_.valid = true;
  early_swap_.frontbuffer_ptr = frontbuffer_ptr;
  early_swap_.width = frontbuffer_width;
  early_swap_.height = frontbuffer_height;
  std::memcpy(early_swap_.fetch, fetch, sizeof(fetch));
  return true;
}

bool CommandProcessor::ExecutePacketType3_INDIRECT_BUFFER(memory::RingBuffer* reader,
                                                          [[maybe_unused]] u32 packet,
                                                          [[maybe_unused]] u32 count) {
  u32 list_ptr = CPUToGPU(reader->ReadAndSwap<u32>());
  u32 list_length = reader->ReadAndSwap<u32>();
  REX_ASSERT((list_length & ~0xFFFFF) == 0);
  list_length &= 0xFFFFF;
  ExecuteIndirectBuffer(GPUToCPU(list_ptr), list_length);
  return true;
}

bool CommandProcessor::ExecutePacketType3_WAIT_REG_MEM(memory::RingBuffer* reader,
                                                       [[maybe_unused]] u32 packet,
                                                       [[maybe_unused]] u32 count) {
  REX_PROFILE_SCOPE("gpu");

  u32 wait_info = reader->ReadAndSwap<u32>();
  u32 poll_reg_addr = reader->ReadAndSwap<u32>();
  u32 ref = reader->ReadAndSwap<u32>();
  u32 mask = reader->ReadAndSwap<u32>();
  u32 wait = reader->ReadAndSwap<u32>();

  bool is_memory = (wait_info & 0x10) != 0;
  const u32 wait_phys_addr = (poll_reg_addr & ~static_cast<u32>(0x3)) & kPhysicalAddressMask;
  const auto wait_endian = static_cast<xenos::Endian>(poll_reg_addr & 0x3);
  bool bypassed_preswap = false;
  bool waited = false;

  i64 lag_wait_enter = 0;
  bool early_tried = false;
  bool uf_early = false;  // unlocked: PresentBeforeVblankWait's return in this loop (design 7 `early`)
  bool matched = false;
  u32 attempts = 0;
  const auto back_off = [&attempts] {
    constexpr u32 kYields = 16;
    constexpr u32 kLongestSleepMicroseconds = 1000;
    if (attempts < kYields) {
      rex::platform::MaybeYield();
    } else {
      const u32 doublings = std::min<u32>(attempts - kYields, 5);
      rex::platform::SleepFor(
          std::chrono::microseconds(std::min<u32>(kLongestSleepMicroseconds, 50u << doublings)));
    }
    ++attempts;
  };
  do {
    u32 value = 0;
    if (is_memory) {
      value = LoadAcquire(physical_memory_, poll_reg_addr & ~static_cast<u32>(0x3));
      value = xenos::GPUSwap(value, static_cast<xenos::Endian>(poll_reg_addr & 0x3));
    } else {
      value = ReadRegisterValue(poll_reg_addr);
      if (poll_reg_addr == std::to_underlying(xenos::Register::COHER_STATUS_HOST)) {
        SyncCoherency();
        value = ReadRegisterValue(poll_reg_addr);
      }
    }
    const u32 wait_function = wait_info & 0x7;
    switch (wait_function) {
      case 0x0:
        matched = false;
        break;
      case 0x1:
        matched = (value & mask) < ref;
        break;
      case 0x2:
        matched = (value & mask) <= ref;
        break;
      case 0x3:
        matched = (value & mask) == ref;
        break;
      case 0x4:
        matched = (value & mask) != ref;
        break;
      case 0x5:
        matched = (value & mask) >= ref;
        break;
      case 0x6:
        matched = (value & mask) > ref;
        break;
      case 0x7:
        matched = true;
        break;
      default:
        REX_UNHANDLED_CASE(wait_function);
        break;
    }
    if (!matched) {
      if (is_memory && rex::savestate::Enabled()) {
        // Recover from a stale vblank ISR clobbering a SCRATCH_REG writeback fence immediately
        // after an earlier cp_discard / DrainGpu pre-swap wait bypass.
        const u32 decoded_written =
            xenos::GPUSwap(rex::byte_swap(preswap_scratch_guard_.last_scratch_host_val_for_decode()),
                           wait_endian);
        u32 restore_host_val = 0;
        if (preswap_scratch_guard_.TryRecoverClobberedScratchFence(
                wait_phys_addr, wait_function, mask, ref, value, decoded_written,
                &restore_host_val)) {
          static bool logged_scratch_recovery = false;
          if (!logged_scratch_recovery) {
            logged_scratch_recovery = true;
            REXGPU_WARN(
                "cp_discard: recovered scratch writeback fence clobbered after bypassed pre-swap "
                "wait (poll_addr={:#x} ref={:#x} observed={:#x})",
                poll_reg_addr, ref, value);
          }
          StoreReleaseHost(physical_memory_, wait_phys_addr, restore_host_val);
          NoteGuestWrite();
          matched = true;
          break;
        }
        const bool discard_wait = IsDiscardingFrame();
        const bool drain_wait =
            !discard_wait &&
            cp_drain::ShouldReleasePreSwapWait(
                true, false, drain_release_wait_.load(std::memory_order_seq_cst));
        if ((discard_wait || drain_wait) && IsWaitBeforeXeSwap(*reader)) {
          if (discard_wait) {
            static bool logged_discard_wait = false;
            if (!logged_discard_wait) {
              logged_discard_wait = true;
              REXGPU_INFO(
                  "cp_discard: pre-swap WAIT_REG_MEM wait_info={:#x} func={} poll_addr={:#x} "
                  "mask={:#x} ref={:#x}",
                  wait_info, wait_info & 0x7, poll_reg_addr, mask, ref);
            }
          }
          if ((wait_info & 0x7) == 0x3) {
            const u32 next_val = (value & ~mask) | (ref & mask);
            if ((next_val & mask) == ref) {
              StoreRelease(physical_memory_, wait_phys_addr, xenos::GPUSwap(next_val, wait_endian));
              preswap_scratch_guard_.OnPreSwapWaitBypassed(wait_phys_addr, next_val);
              NoteGuestWrite();
              if (discard_wait) {
                discard_tracker_.CountWait();
              }
              bypassed_preswap = true;
              matched = true;
              break;
            }
          }
        }
      }
      if (!lag_wait_enter && graphics_system_ && graphics_system_->IsLagMarksEnabled()) {
        lag_wait_enter = static_cast<i64>(Clock::GetHostTickCount());
      }
      if (unlocked::Instrumented()) unlocked::NoteWaitEnter();  // unlocked: the first unmet check's stamp
      waited = true;
      if (wait >= 0x100) {
        if (!early_tried && !IsDiscardingFrame() && graphics_system_ &&
            graphics_system_->IsVSyncEnabled() &&
            GetXenosSettings().present_before_vblank_wait.Get() && !early_swap_.valid) {
          early_tried = true;
          uf_early = PresentBeforeVblankWait(*reader, lag_wait_enter, poll_reg_addr, ref, wait_info);  // unlocked
        }
        PrepareForWait(is_memory, poll_reg_addr, attempts);
        if (!graphics_system_ || !graphics_system_->IsVSyncEnabled()) {
          back_off();
        } else {
          // Woken early by the guest vblank (WakeRegisterWaits) instead of waiting out the poll.
          rex::savestate::WaitScope ss_wait(true);
          WaitForRegisterWake(std::chrono::milliseconds(wait / 0x100));
        }
        rex::platform::SyncMemory();
        ReturnFromWait(is_memory, poll_reg_addr, attempts);
      } else {
        PrepareForWait(is_memory, poll_reg_addr, attempts);
        back_off();
        ReturnFromWait(is_memory, poll_reg_addr, attempts);
      }
      if (!worker_running_.load(std::memory_order_acquire)) {
        return false;
      }
    }
  } while (!matched);
  preswap_scratch_guard_.ClearLastScratchWrite();
  if (is_memory && !bypassed_preswap && waited && preswap_scratch_guard_.bypassed_active() &&
      IsWaitBeforeXeSwap(*reader)) {
    preswap_scratch_guard_.OnPreSwapWaitCompletedNormally(wait_phys_addr);
  }
  if (unlocked::Instrumented()) unlocked::NoteWake(uf_early);  // unlocked: the wake, when this loop waited

  if (lag_wait_enter && graphics_system_) {
    const i64 wake = static_cast<i64>(Clock::GetHostTickCount());
    pace_stats::LagGpuSwap& pending = graphics_system_->LagGpuPending();
    pending.qpc_wait_enter = lag_wait_enter;
    pending.qpc_wait_wake = wake;
    pending.qpc_vblank = graphics_system_->GetLagLastVblankQpc();
    pending.wait_ticks += wake - lag_wait_enter;
    ++pending.waits;
    pending.wait_poll = poll_reg_addr;
    pending.wait_ref = ref;
    pending.wait_info = wait_info;
    pending.after_wait_packets = 0;
    pending.after_wait_sig = 0;
  }

  return true;
}

bool CommandProcessor::ExecutePacketType3_REG_RMW(memory::RingBuffer* reader,
                                                  [[maybe_unused]] u32 packet,
                                                  [[maybe_unused]] u32 count) {
  u32 rmw_info = reader->ReadAndSwap<u32>();
  u32 and_mask = reader->ReadAndSwap<u32>();
  u32 or_mask = reader->ReadAndSwap<u32>();
  u32 value = register_file_->values[rmw_info & 0x1FFF];
  if ((rmw_info >> 31) & 0x1) {
    value &= register_file_->values[and_mask & 0x1FFF];
  } else {
    value &= and_mask;
  }
  if ((rmw_info >> 30) & 0x1) {
    value |= register_file_->values[or_mask & 0x1FFF];
  } else {
    value |= or_mask;
  }
  WriteRegister(rmw_info & 0x1FFF, value);
  return true;
}

bool CommandProcessor::ExecutePacketType3_REG_TO_MEM(memory::RingBuffer* reader,
                                                     [[maybe_unused]] u32 packet,
                                                     [[maybe_unused]] u32 count) {
  u32 reg_addr = reader->ReadAndSwap<u32>();
  u32 mem_addr = reader->ReadAndSwap<u32>();

  u32 reg_val = ReadRegisterValue(reg_addr);

  auto endianness = static_cast<xenos::Endian>(mem_addr & 0x3);
  mem_addr &= ~0x3;
  reg_val = GPUSwap(reg_val, endianness);
  StoreRelease(physical_memory_, mem_addr, reg_val);
  NoteEmulatorWrite(mem_addr, sizeof(u32));
  NoteGuestWrite();

  return true;
}

bool CommandProcessor::ExecutePacketType3_MEM_WRITE(memory::RingBuffer* reader,
                                                    [[maybe_unused]] u32 packet, u32 count) {
  u32 write_addr = reader->ReadAndSwap<u32>();
  for (u32 i = 0; i < count - 1; i++) {
    u32 write_data = reader->ReadAndSwap<u32>();

    auto endianness = static_cast<xenos::Endian>(write_addr & 0x3);
    auto addr = write_addr & ~0x3;
    write_data = GPUSwap(write_data, endianness);
    StoreRelease(physical_memory_, addr, write_data);
    NoteEmulatorWrite(addr, sizeof(u32));
    write_addr += 4;
  }
  NoteGuestWrite();

  return true;
}

bool CommandProcessor::ExecutePacketType3_COND_WRITE(memory::RingBuffer* reader,
                                                     [[maybe_unused]] u32 packet,
                                                     [[maybe_unused]] u32 count) {
  u32 wait_info = reader->ReadAndSwap<u32>();
  u32 poll_reg_addr = reader->ReadAndSwap<u32>();
  u32 ref = reader->ReadAndSwap<u32>();
  u32 mask = reader->ReadAndSwap<u32>();
  u32 write_reg_addr = reader->ReadAndSwap<u32>();
  u32 write_data = reader->ReadAndSwap<u32>();
  u32 value;
  if (wait_info & 0x10) {
    auto endianness = static_cast<xenos::Endian>(poll_reg_addr & 0x3);
    poll_reg_addr &= ~0x3;
    value = LoadAcquire(physical_memory_, poll_reg_addr);
    value = GPUSwap(value, endianness);
  } else {
    value = ReadRegisterValue(poll_reg_addr);
  }
  bool matched = false;
  const u32 wait_function = wait_info & 0x7;
  switch (wait_function) {
    case 0x0:
      matched = false;
      break;
    case 0x1:
      matched = (value & mask) < ref;
      break;
    case 0x2:
      matched = (value & mask) <= ref;
      break;
    case 0x3:
      matched = (value & mask) == ref;
      break;
    case 0x4:
      matched = (value & mask) != ref;
      break;
    case 0x5:
      matched = (value & mask) >= ref;
      break;
    case 0x6:
      matched = (value & mask) > ref;
      break;
    case 0x7:
      matched = true;
      break;
    default:
      REX_UNHANDLED_CASE(wait_function);
      break;
  }
  if (matched) {
    if (wait_info & 0x100) {
      auto endianness = static_cast<xenos::Endian>(write_reg_addr & 0x3);
      write_reg_addr &= ~0x3;
      write_data = GPUSwap(write_data, endianness);
      StoreRelease(physical_memory_, write_reg_addr, write_data);
      NoteEmulatorWrite(write_reg_addr, sizeof(u32));
      NoteGuestWrite();
    } else {
      WriteRegister(write_reg_addr, write_data);
    }
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_EVENT_WRITE(memory::RingBuffer* reader,
                                                      [[maybe_unused]] u32 packet, u32 count) {
  u32 initiator = reader->ReadAndSwap<u32>();
  WriteRegister(std::to_underlying(xenos::Register::VGT_EVENT_INITIATOR), initiator & 0x3F);
  if (count == 1) {
  } else {
    REX_ASSERT_ALWAYS();
    reader->AdvanceRead((count - 1) * sizeof(u32));
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_EVENT_WRITE_SHD(memory::RingBuffer* reader,
                                                          [[maybe_unused]] u32 packet,
                                                          [[maybe_unused]] u32 count) {
  u32 initiator = reader->ReadAndSwap<u32>();
  u32 address = reader->ReadAndSwap<u32>();
  u32 value = reader->ReadAndSwap<u32>();

  WriteRegister(std::to_underlying(xenos::Register::VGT_EVENT_INITIATOR), initiator & 0x3F);
  u32 data_value;
  if ((initiator >> 31) & 0x1) {
    data_value = counter_;
  } else {
    data_value = value;
  }
  auto endianness = static_cast<xenos::Endian>(address & 0x3);
  address &= ~0x3;
  data_value = GPUSwap(data_value, endianness);
  StoreRelease(physical_memory_, address, data_value);
  NoteEmulatorWrite(address, sizeof(u32));
  NoteGuestWrite();
  return true;
}

bool CommandProcessor::ExecutePacketType3_EVENT_WRITE_EXT(memory::RingBuffer* reader,
                                                          [[maybe_unused]] u32 packet,
                                                          [[maybe_unused]] u32 count) {
  u32 initiator = reader->ReadAndSwap<u32>();
  u32 address = reader->ReadAndSwap<u32>();
  WriteRegister(std::to_underlying(xenos::Register::VGT_EVENT_INITIATOR), initiator & 0x3F);
  auto endianness = static_cast<xenos::Endian>(address & 0x3);
  address &= ~0x3;

  u16 extents[] = {
      0 >> 3,                                    // min x
      xenos::kTexture2DCubeMaxWidthHeight >> 3,  // max x
      0 >> 3,                                    // min y
      xenos::kTexture2DCubeMaxWidthHeight >> 3,  // max y
      0,                                         // min z
      1,                                         // max z
  };
  REX_ASSERT(endianness == xenos::Endian::k8in16);
  u8* extents_destination = GetPhysicalForWrite(physical_memory_, address, sizeof(extents));
  if (!extents_destination) {
    return true;
  }
  rex::savestate::DetectorNote(extents_destination, sizeof(extents),
                               rex::savestate::DetectorSite::kCpEventWriteExt);
  memory::copy_and_swap_16_unaligned(extents_destination, extents, rex::CountOf(extents));
  NoteEmulatorWrite(address, sizeof(extents));
  NoteGuestWrite();
  return true;
}

void CommandProcessor::NoteEmulatorWrite(const void* host_address, u32 length) {
  if (!guest_shader_cache_) {
    return;
  }
  if (const u8* physical_base = GetPhysicalForRead(physical_memory_, 0, 1)) {
    NoteEmulatorWrite(static_cast<u32>(static_cast<const u8*>(host_address) - physical_base),
                      length);
  }
}

void CommandProcessor::WriteSampleCounts(xenos::DepthSampleCounts& counts, u32 samples) {
  counts.Total_A = samples;
  counts.Total_B = 0;
  counts.StencilFail_A = 0;
  counts.StencilFail_B = 0;
  counts.ZFail_B.Store(0, std::memory_order_release);
  counts.ZFail_A.Store(0, std::memory_order_release);
  counts.ZPass_B.Store(0, std::memory_order_release);
  counts.ZPass_A.Store(samples, std::memory_order_release);
}

bool CommandProcessor::ExecutePacketType3_EVENT_WRITE_ZPD(memory::RingBuffer* reader,
                                                          [[maybe_unused]] u32 packet, u32 count) {
  REX_ASSERT(count == 1);
  u32 initiator = reader->ReadAndSwap<u32>();
  WriteRegister(std::to_underlying(xenos::Register::VGT_EVENT_INITIATOR), initiator & 0x3F);

  auto fake_sample_count = GetXenosSettings().query_occlusion_fake_sample_count.Get();
  if (fake_sample_count >= 0) {
    auto* sample_counts = GetPhysicalForWrite<DepthSampleCounts>(
        physical_memory_,
        register_file_->values[std::to_underlying(xenos::Register::RB_SAMPLE_COUNT_ADDR)],
        sizeof(DepthSampleCounts));
    if (!sample_counts) {
      return true;
    }
    // D3D writes 0xFFFFFEED to these locations only on D3DISSUE_END to mark a finished query.
    bool is_end_via_z_pass =
        sample_counts->ZPass_A == kQueryFinished || sample_counts->ZPass_B == kQueryFinished;
    // Older D3D versions check ZFail.
    bool is_end_via_z_fail =
        sample_counts->ZFail_A == kQueryFinished || sample_counts->ZFail_B == kQueryFinished;
    rex::savestate::DetectorNote(sample_counts, sizeof(DepthSampleCounts),
                                 rex::savestate::DetectorSite::kCpSampleCountsZpd);
    WriteSampleCounts(*sample_counts, is_end_via_z_pass || is_end_via_z_fail
                                          ? static_cast<u32>(fake_sample_count)
                                          : 0);
    NoteEmulatorWrite(sample_counts, sizeof(*sample_counts));
    NoteGuestWrite();
  }

  return true;
}

bool CommandProcessor::ExecutePacketType3Draw(memory::RingBuffer* reader,
                                              [[maybe_unused]] u32 packet, const char* opcode_name,
                                              [[maybe_unused]] u32 viz_query_condition,
                                              u32 count_remaining) {
  REX_ASSERT(count_remaining != 0);
  if (!count_remaining) {
    REXGPU_FAIL(false, "{} packet is too small to read VGT_DRAW_INITIATOR", opcode_name);
  }
  xenos::reg::VGT_DRAW_INITIATOR vgt_draw_initiator;
  vgt_draw_initiator.value = reader->ReadAndSwap<u32>();
  --count_remaining;
  WriteRegister(std::to_underlying(xenos::Register::VGT_DRAW_INITIATOR), vgt_draw_initiator.value);

  bool draw_succeeded = true;
  bool is_indexed = false;
  IndexBuffer index_buffer_info;
  switch (vgt_draw_initiator.source_select) {
    case xenos::SourceSelect::kDMA: {
      is_indexed = true;

      // Check bounds separately so a single missing value skips 1 word, not 2.
      REX_ASSERT(count_remaining != 0);
      if (!count_remaining) {
        REXGPU_FAIL(false, "{} packet is too small to read VGT_DMA_BASE", opcode_name);
      }
      u32 vgt_dma_base = reader->ReadAndSwap<u32>();
      --count_remaining;
      WriteRegister(std::to_underlying(xenos::Register::VGT_DMA_BASE), vgt_dma_base);
      xenos::reg::VGT_DMA_SIZE vgt_dma_size;
      REX_ASSERT(count_remaining != 0);
      if (!count_remaining) {
        REXGPU_FAIL(false, "{} packet is too small to read VGT_DMA_SIZE", opcode_name);
      }
      vgt_dma_size.value = reader->ReadAndSwap<u32>();
      --count_remaining;
      WriteRegister(std::to_underlying(xenos::Register::VGT_DMA_SIZE), vgt_dma_size.value);

      u32 index_size_bytes =
          vgt_draw_initiator.index_size == xenos::IndexFormat::kInt16 ? sizeof(u16) : sizeof(u32);
      index_buffer_info.guest_base = vgt_dma_base & ~(index_size_bytes - 1);
      index_buffer_info.endianness = vgt_dma_size.swap_mode;
      index_buffer_info.format = vgt_draw_initiator.index_size;
      index_buffer_info.length = static_cast<size_t>(vgt_dma_size.num_words) * index_size_bytes;
      index_buffer_info.count = vgt_draw_initiator.num_indices;
    } break;
    case xenos::SourceSelect::kImmediate: {
      REXGPU_ERROR(
          "{}: Using immediate vertex indices, which are not supported yet. "
          "Report the title to ReXGlue developers!",
          opcode_name, static_cast<u32>(vgt_draw_initiator.source_select));
      draw_succeeded = false;
      REX_ASSERT_ALWAYS();
    } break;
    case xenos::SourceSelect::kAutoIndex: {
      index_buffer_info.guest_base = 0;
      index_buffer_info.length = 0;
    } break;
    default: {
      draw_succeeded = false;
      REX_UNHANDLED_CASE(vgt_draw_initiator.source_select);
    } break;
  }

  reader->AdvanceRead(count_remaining * sizeof(u32));

  if (IsDiscardingFrame()) {
    discard_tracker_.CountDraw();
    return true;
  }

  if (draw_succeeded) {
    auto viz_query = register_file_->Get<xenos::reg::PA_SC_VIZ_QUERY>();
    if (!(viz_query.viz_query_ena && viz_query.kill_pix_post_hi_z)) {
      bool major_mode_explicit =
          xenos::IsMajorModeExplicit(vgt_draw_initiator.major_mode, vgt_draw_initiator.prim_type);
      {
        struct Force1xMsaaScope {
          u32* surface_reg = nullptr;
          u32 orig_surface = 0;
          u32* copy_reg = nullptr;
          u32 orig_copy = 0;
          ~Force1xMsaaScope() {
            if (copy_reg) {
              *copy_reg = orig_copy;
            }
            if (surface_reg) {
              *surface_reg = orig_surface;
            }
          }
        } msaa_scope;
        if (force_1x_msaa_) {
          u32& surface_reg =
              register_file_->values[std::to_underlying(xenos::Register::RB_SURFACE_INFO)];
          if (msaa_policy::Is2xMsaa(surface_reg)) {
            msaa_scope.surface_reg = &surface_reg;
            msaa_scope.orig_surface = surface_reg;
            surface_reg = msaa_policy::SurfaceInfo1x(msaa_scope.orig_surface);
            if (!force_1x_msaa_fired_) {
              force_1x_msaa_fired_ = true;
              REXGPU_INFO("Xenos force 1x MSAA: first 2x MSAA render target drawn as 1x");
            }
            if (register_file_->Get<xenos::reg::RB_MODECONTROL>().edram_mode ==
                xenos::EDRAMMode::kCopy) {
              u32& copy_reg =
                  register_file_->values[std::to_underlying(xenos::Register::RB_COPY_CONTROL)];
              msaa_scope.copy_reg = &copy_reg;
              msaa_scope.orig_copy = copy_reg;
              copy_reg = msaa_policy::CopyControlFor(msaa_scope.orig_surface, msaa_scope.orig_copy);
              if (!force_1x_msaa_resolve_fired_) {
                force_1x_msaa_resolve_fired_ = true;
                REXGPU_INFO(
                    "Xenos force 1x MSAA: first resolve of a 2x render target drawn as 1x "
                    "(sample select {} -> {})",
                    (msaa_scope.orig_copy & msaa_policy::kSampleSelectMask) >>
                        msaa_policy::kSampleSelectShift,
                    (copy_reg & msaa_policy::kSampleSelectMask) >> msaa_policy::kSampleSelectShift);
              }
            }
          }
        }
        draw_succeeded = IssueDraw(vgt_draw_initiator.prim_type, vgt_draw_initiator.num_indices,
                                   is_indexed ? &index_buffer_info : nullptr, major_mode_explicit);
      }
      if (!draw_succeeded) {
        auto vgt_output_path_cntl = register_file_->Get<xenos::reg::VGT_OUTPUT_PATH_CNTL>();
        auto vgt_hos_cntl = register_file_->Get<xenos::reg::VGT_HOS_CNTL>();
        auto rb_modecontrol = register_file_->Get<xenos::reg::RB_MODECONTROL>();
        REXGPU_ERROR(
            "{}({}, {}, {}) failed in the driver "
            "(major_mode={}, explicit_major={}, path_select={}, tess_mode={}, edram_mode={})",
            opcode_name, static_cast<u32>(vgt_draw_initiator.num_indices),
            static_cast<u32>(vgt_draw_initiator.prim_type),
            static_cast<u32>(vgt_draw_initiator.source_select),
            static_cast<u32>(vgt_draw_initiator.major_mode), static_cast<u32>(major_mode_explicit),
            static_cast<u32>(vgt_output_path_cntl.path_select),
            static_cast<u32>(vgt_hos_cntl.tess_mode), static_cast<u32>(rb_modecontrol.edram_mode));
      }
    }
  }

  // Keep processing after a skipped draw, as ending the buffer early breaks the title more often.
  return true;
}

bool CommandProcessor::ExecutePacketType3_DRAW_INDX(memory::RingBuffer* reader, u32 packet,
                                                    u32 count) {
  u32 count_remaining = count;
  REX_ASSERT(count_remaining != 0);
  if (!count_remaining) {
    REXGPU_FAIL(false, "PM4_DRAW_INDX packet is too small to read the viz query token");
  }
  u32 viz_query_condition = reader->ReadAndSwap<u32>();
  --count_remaining;
  return ExecutePacketType3Draw(reader, packet, "PM4_DRAW_INDX", viz_query_condition,
                                count_remaining);
}

bool CommandProcessor::ExecutePacketType3_DRAW_INDX_2(memory::RingBuffer* reader, u32 packet,
                                                      u32 count) {
  return ExecutePacketType3Draw(reader, packet, "PM4_DRAW_INDX_2", 0, count);
}

bool CommandProcessor::ExecutePacketType3_SET_CONSTANT(memory::RingBuffer* reader,
                                                       [[maybe_unused]] u32 packet, u32 count) {
  u32 offset_type = reader->ReadAndSwap<u32>();
  u32 index = offset_type & 0x7FF;
  u32 type = (offset_type >> 16) & 0xFF;
  u32 count_registers = count - 1;
  switch (type) {
    case 0:
      WriteALURangeFromRing(reader, index, count_registers);
      break;
    case 1:
      WriteFetchRangeFromRing(reader, index, count_registers);
      break;
    case 2:
      WriteBoolRangeFromRing(reader, index, count_registers);
      break;
    case 3:
      WriteLoopRangeFromRing(reader, index, count_registers);
      break;
    case 4:
      WriteRegisterBlockRangeFromRing(reader, index, count_registers);
      break;
    default:
      REX_ASSERT_ALWAYS();
      reader->AdvanceRead((count - 1) * sizeof(u32));
      return true;
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_SET_CONSTANT2(memory::RingBuffer* reader,
                                                        [[maybe_unused]] u32 packet, u32 count) {
  u32 offset_type = reader->ReadAndSwap<u32>();
  u32 index = offset_type & 0xFFFF;
  WriteRegisterRangeFromRing(reader, index, count - 1);
  return true;
}

bool CommandProcessor::ExecutePacketType3_LOAD_ALU_CONSTANT(memory::RingBuffer* reader,
                                                            [[maybe_unused]] u32 packet,
                                                            [[maybe_unused]] u32 count) {
  u32 address = reader->ReadAndSwap<u32>();
  address &= 0x3FFFFFFF;
  u32 offset_type = reader->ReadAndSwap<u32>();
  u32 index = offset_type & 0x7FF;
  u32 size_dwords = reader->ReadAndSwap<u32>();
  size_dwords &= 0xFFF;
  u32 type = (offset_type >> 16) & 0xFF;
  u32* xlat_address =
      GetPhysicalForWrite<u32>(physical_memory_, address, size_dwords * sizeof(u32));
  if (!xlat_address) {
    return true;
  }
  switch (type) {
    case 0:
      WriteALURangeFromMem(index, xlat_address, size_dwords);
      break;
    case 1:
      WriteFetchRangeFromMem(index, xlat_address, size_dwords);
      break;
    case 2:
      WriteBoolRangeFromMem(index, xlat_address, size_dwords);
      break;
    case 3:
      WriteLoopRangeFromMem(index, xlat_address, size_dwords);
      break;
    case 4:
      WriteRegisterBlockRangeFromMem(index, xlat_address, size_dwords);
      break;
    default:
      REX_ASSERT_ALWAYS();
      return true;
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_SET_SHADER_CONSTANTS(memory::RingBuffer* reader,
                                                               [[maybe_unused]] u32 packet,
                                                               u32 count) {
  u32 offset_type = reader->ReadAndSwap<u32>();
  u32 index = offset_type & 0xFFFF;
  WriteRegisterRangeFromRing(reader, index, count - 1);
  return true;
}

bool CommandProcessor::ExecutePacketType3_IM_LOAD(memory::RingBuffer* reader,
                                                  [[maybe_unused]] u32 packet,
                                                  [[maybe_unused]] u32 count) {
  REX_PROFILE_SCOPE("gpu");

  u32 addr_type = reader->ReadAndSwap<u32>();
  auto shader_type = static_cast<xenos::ShaderType>(addr_type & 0x3);
  u32 addr = addr_type & ~0x3;
  u32 start_size = reader->ReadAndSwap<u32>();
  u32 start = start_size >> 16;
  u32 size_dwords = start_size & 0xFFFF;
  REX_ASSERT(start == 0);

  bool readable = true;
  const auto load = [&]() -> Shader* {
    const u32* shader_ucode =
        GetPhysicalForRead<u32>(physical_memory_, addr, size_dwords * sizeof(u32));
    readable = shader_ucode != nullptr;
    return readable ? LoadShader(shader_type, addr, shader_ucode, size_dwords) : nullptr;
  };
  Shader* shader = guest_shader_cache_
                       ? guest_shader_cache_->Get(shader_type, addr, size_dwords, load)
                       : load();
  if (!readable) {
    return true;
  }
  switch (shader_type) {
    case xenos::ShaderType::kVertex:
      active_vertex_shader_ = shader;
      break;
    case xenos::ShaderType::kPixel:
      active_pixel_shader_ = shader;
      break;
    default:
      REX_UNHANDLED_CASE(shader_type);
      return false;
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_IM_LOAD_IMMEDIATE(memory::RingBuffer* reader,
                                                            [[maybe_unused]] u32 packet,
                                                            u32 count) {
  REX_PROFILE_SCOPE("gpu");

  u32 dword0 = reader->ReadAndSwap<u32>();
  u32 dword1 = reader->ReadAndSwap<u32>();
  auto shader_type = static_cast<xenos::ShaderType>(dword0);
  u32 start_size = dword1;
  u32 start = start_size >> 16;
  u32 size_dwords = start_size & 0xFFFF;
  REX_ASSERT(start == 0);
  REX_ASSERT(reader->GetReadCount() >= size_dwords * 4);
  REX_ASSERT(count - 2 >= size_dwords);
  auto shader = LoadShader(shader_type, static_cast<u32>(reader->GetReadPtr()),
                           reinterpret_cast<u32*>(reader->GetBuffer() + reader->GetReadOffset()),
                           size_dwords);
  switch (shader_type) {
    case xenos::ShaderType::kVertex:
      active_vertex_shader_ = shader;
      break;
    case xenos::ShaderType::kPixel:
      active_pixel_shader_ = shader;
      break;
    default:
      REX_UNHANDLED_CASE(shader_type);
      return false;
  }
  reader->AdvanceRead(size_dwords * sizeof(u32));
  return true;
}

bool CommandProcessor::ExecutePacketType3_INVALIDATE_STATE(memory::RingBuffer* reader,
                                                           [[maybe_unused]] u32 packet,
                                                           [[maybe_unused]] u32 count) {
  reader->ReadAndSwap<u32>();
  return true;
}

bool CommandProcessor::ExecutePacketType3_VIZ_QUERY(memory::RingBuffer* reader,
                                                    [[maybe_unused]] u32 packet, u32 count) {
  REX_ASSERT(count == 1);

  u32 dword0 = reader->ReadAndSwap<u32>();

  u32 id = dword0 & 0x3F;
  u32 end = dword0 & 0x100;
  if (!end) {
    WriteRegister(std::to_underlying(xenos::Register::VGT_EVENT_INITIATOR), VIZQUERY_START);
    REXGPU_TRACE("Begin viz query ID {:02X}", id);
  } else {
    WriteRegister(std::to_underlying(xenos::Register::VGT_EVENT_INITIATOR), VIZQUERY_END);
    REXGPU_TRACE("End viz query ID {:02X}", id);
    if (id < 32) {
      register_file_->values[std::to_underlying(xenos::Register::PA_SC_VIZ_QUERY_STATUS_0)] |=
          static_cast<u32>(1) << id;
    } else {
      register_file_->values[std::to_underlying(xenos::Register::PA_SC_VIZ_QUERY_STATUS_1)] |=
          static_cast<u32>(1) << (id - 32);
    }
  }

  return true;
}

}  // namespace rex::gpu
