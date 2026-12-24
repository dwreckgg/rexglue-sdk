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

#include "gpu/xenos/xenos_graphics_driver_base.h"

#include <algorithm>
#include <cctype>
#include <format>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>

#include <rex/string/text.h>
#include "gpu/xenos/command_processor.h"
#include "gpu/xenos/vblank_pacing.h"
#include <rex/assert.h>
#include <rex/chrono.h>
#include <rex/logging/log_category.h>
#include <rex/gpu/graphics_driver.h>
#include <rex/gpu/graphics_system.h>
#include <rex/gpu/submit_snapshot.h>
#include <rex/gpu/cp_drain.h>
#include <rex/gpu/unlocked/scene.h>  // unlocked
#include <rex/savestate.h>
#include <rex/path_settings.h>
#include <rex/platform/thread.h>
#include <rex/xenos/register.h>
#include <rex/driver_context.h>
#include "gpu/xenos/host/graphics_provider.h"
#include "gpu/xenos/host/immediate_drawer.h"
#include "gpu/xenos/host/presenter.h"

namespace {

rex::gpu::CommandProcessor::SwapPostEffect ParseSwapPostEffect(std::string_view effect_name) {
  std::string lowered = rex::string::utf8_lower_ascii(std::string(effect_name));
  std::ranges::replace(lowered, '-', '_');
  if (lowered == "fxaa") {
    return rex::gpu::CommandProcessor::SwapPostEffect::kFXAA;
  }
  if (lowered == "fxaa_extreme" || lowered == "extreme") {
    return rex::gpu::CommandProcessor::SwapPostEffect::kFXAAExtreme;
  }
  return rex::gpu::CommandProcessor::SwapPostEffect::kNone;
}

// Submit snapshot: "submit snapshot: on|off" at the first VdSwap, then one line at each change of
// the value seen there (n = the VdSwap call's number, from 1).
void NoteSubmitSnapshotSwitch(bool on) {
  static std::atomic<rex::u64> vdswap_calls{0};
  static std::atomic<int> last_seen{-1};
  const rex::u64 n = vdswap_calls.fetch_add(1, std::memory_order_relaxed) + 1;
  const int previous = last_seen.exchange(on ? 1 : 0, std::memory_order_relaxed);
  if (previous < 0) {
    REXGPU_INFO("submit snapshot: {}", on ? "on" : "off");
  } else if (previous != (on ? 1 : 0)) {
    REXGPU_INFO("submit snapshot: {} from VdSwap {}", on ? "on" : "off", n);
  }
}

rex::pace_stats::LagThreadSwap& LagLastSwapThisThread() {
  thread_local rex::pace_stats::LagThreadSwap last{};
  return last;
}
}  // namespace

namespace rex::gpu {

XenosGraphicsDriverBase::XenosGraphicsDriverBase() : vsync_worker_running_(false) {}

XenosGraphicsDriverBase::~XenosGraphicsDriverBase() {}

void XenosGraphicsDriverBase::SetGraphicsSettings(GraphicsSettings* settings) {
  provided_settings = settings;
}

Result<void> XenosGraphicsDriverBase::Initialize(IDriverContext& context) {
  if (settings_ != nullptr) {
    return Ok();
  }
  if (auto registered = context.GetSettingsRegistry().Register(*this); !registered) {
    return Err(ErrorCategory::kConfig,
               std::format("gpu.xenos settings: {}", registered.error().message));
  }
  settings_ = &context.GetSettingsRegistry();
  graphics_settings_ = provided_settings;
  return Ok();
}

Result<void> XenosGraphicsDriverBase::SetSurface(const NativeWindow& window) {
  CreateProvider(true);
  if (!provider_) {
    return Err(ErrorCategory::kRuntime, "Unable to create graphics provider");
  }
  presentation_ = XenosPresentation::Create(
      window, *provider_, *this,
      [this](bool is_responsible, [[maybe_unused]] bool statically_from_ui_thread) {
        OnHostGPULossFromAnyThread(is_responsible);
      });
  if (!presentation_) {
    provider_.reset();
    return Err(ErrorCategory::kRuntime, "Unable to create presenter");
  }
  return Ok();
}

void XenosGraphicsDriverBase::ResizeSurface(u32 width, u32 height) {
  if (presentation_) {
    presentation_->Resize(width, height);
  }
}

bool XenosGraphicsDriverBase::BeginPresent() {
  return presentation_ && presentation_->ConnectToWindow();
}

void XenosGraphicsDriverBase::RenderOverlays(ImDrawData& draw_data) {
  if (presentation_) {
    presentation_->SetOverlays(draw_data);
  }
}

void XenosGraphicsDriverBase::EndPresent() {
  if (presentation_) {
    presentation_->Present();
  }
}

bool XenosGraphicsDriverBase::IsVSyncEnabled() const {
  return graphics_settings_ != nullptr ? graphics_settings_->vsync.Get() : true;
}

bool XenosGraphicsDriverBase::IsPresentVSyncEnabled() const {
  return graphics_settings_ != nullptr ? graphics_settings_->present_vsync.Get() : false;
}

f64 XenosGraphicsDriverBase::GetFrameLimit() const {
  return graphics_settings_ != nullptr ? graphics_settings_->frame_limit.Get() : 0.0;
}

u32 XenosGraphicsDriverBase::GetResolutionScaleX() const {
  return static_cast<u32>(std::max<i32>(
      1, graphics_settings_ != nullptr ? graphics_settings_->resolution_scale_x.Get() : 1));
}

u32 XenosGraphicsDriverBase::GetResolutionScaleY() const {
  return static_cast<u32>(std::max<i32>(
      1, graphics_settings_ != nullptr ? graphics_settings_->resolution_scale_y.Get() : 1));
}

i32 XenosGraphicsDriverBase::GetAnisotropicOverride() const {
  return graphics_settings_ != nullptr ? graphics_settings_->anisotropic_override.Get() : 3;
}

i32 XenosGraphicsDriverBase::GetUnlockedFrameRate() const {
  return graphics_settings_ != nullptr ? graphics_settings_->unlocked_frame_rate.Get() : 60;
}

f64 XenosGraphicsDriverBase::GetUnlockedDamp() const {
  return graphics_settings_ != nullptr ? graphics_settings_->unlocked_damp.Get() : 1.0;
}

Result<void> XenosGraphicsDriverBase::AttachTitle(const TitleInfo& info, IPhysicalMemory& memory,
                                                  IPhysicalWriteWatch& watch,
                                                  IGuestInterrupts& interrupts) {
  if (settings_ == nullptr) {
    return Err(ErrorCategory::kRuntime, "AttachTitle needs Initialize first");
  }
  title_info_ = info;
  physical_memory_ = &memory;
  write_watch_ = &watch;
  guest_interrupts_ = &interrupts;

  if (!provider_) {
    CreateProvider(false);
  }

  command_processor_ = CreateCommandProcessor();
  if (!command_processor_->Initialize()) {
    REXGPU_ERROR("Unable to initialize command processor");
    return Err(ErrorCategory::kRuntime, "Unable to initialize command processor");
  }
  command_processor_->SetDesiredSwapPostEffect(ParseSwapPostEffect(swap_post_effect.Get()));

  vsync_worker_running_ = true;
  auto thread = guest_interrupts_->StartHostThread("GPU VSync", [this](const std::stop_token&) {
    rex::savestate::BindHostThreadKind(3, rex::savestate::kNameGpuVsync);
    f64 refresh_rate_hz = std::max(1.0, static_cast<f64>(title_info_.video_mode.refresh_rate));
    u64 guest_tick_frequency = Clock::GetGuestTickFrequency();
    u64 no_vsync_interval_ticks = std::max(static_cast<u64>(1), guest_tick_frequency / 1000);
    const f64 nanoseconds_per_tick = 1e9 / static_cast<f64>(guest_tick_frequency);
    constexpr std::chrono::milliseconds kLongestSleep{50};
    u64 last_frame_time = Clock::QueryGuestTickCount();
    u64 scheduled_interval = 0;
    while (vsync_worker_running_) {
      const u64 interval_ticks =
          IsVSyncEnabled()
              ? GetVblankIntervalTicks(
                    graphics_settings_ != nullptr ? graphics_settings_->vblank_rate.Get() : 0.0,
                    refresh_rate_hz, guest_tick_frequency)
              : no_vsync_interval_ticks;
      ApplyVblankInterval(Clock::QueryGuestTickCount(), last_frame_time, scheduled_interval,
                          interval_ticks);
      DeliverVblanks(
          Clock::QueryGuestTickCount(), last_frame_time, interval_ticks, kMaxVblankCatchUp,
          [this] { MarkVblank(); }, [this] { return vsync_worker_running_.load(); });
      const u64 current_time = Clock::QueryGuestTickCount();
      const u64 next_time = last_frame_time + interval_ticks;
      const u64 remaining_ticks = next_time > current_time ? next_time - current_time : 0;
      {
        rex::savestate::WaitScope ss_wait(true);
        rex::platform::SleepFor(std::min<std::chrono::nanoseconds>(
            std::chrono::nanoseconds(
                static_cast<i64>(static_cast<f64>(remaining_ticks) * nanoseconds_per_tick)),
            kLongestSleep));
      }
    }
  });
  if (!thread) {
    vsync_worker_running_ = false;
    return Err(ErrorCategory::kRuntime,
               std::format("Unable to start the vsync thread, {}", thread.error().message));
  }
  vsync_worker_thread_ = std::move(*thread);

  if (const std::filesystem::path cache_root = REX_PATHS().cache_root.Get(); !cache_root.empty()) {
    REX_TRY_VOID(InitializeShaderStorage(cache_root, title_info_.title_id, false));
  }

  return Ok();
}

void XenosGraphicsDriverBase::DetachTitle() {
  vsync_worker_running_ = false;
  vsync_worker_thread_ = ScopeGuard();

  if (command_processor_) {
    command_processor_->Shutdown();
    command_processor_.reset();
  }
  shader_storage_opened_ = false;
  physical_memory_ = nullptr;
  write_watch_ = nullptr;
  guest_interrupts_ = nullptr;
}

void XenosGraphicsDriverBase::Shutdown() {
  DetachTitle();

  presentation_.reset();
  provider_.reset();
  if (settings_ != nullptr) {
    graphics_settings_ = nullptr;
    settings_->Unregister(*this);
    settings_ = nullptr;
  }
}

void XenosGraphicsDriverBase::OnHostGPULossFromAnyThread([[maybe_unused]] bool is_responsible) {
  if (host_gpu_loss_reported_.test_and_set(std::memory_order_relaxed)) {
    return;
  }
  REXGPU_FATAL("Graphics device lost (probably due to an internal error)");
}

u32 XenosGraphicsDriverBase::ReadRegister(u32 r) {
  if (physical_memory_ == nullptr) {
    return 0;
  }

  if (const auto fixed = xenos::ReadFixedRegister(r, title_info_.video_mode)) {
    return *fixed;
  }

  if (!register_file_.GetRegisterInfo(r)) {
    REXGPU_WARN_ONCE(unknown_read_once_, r, "GPU: Read from unknown register ({:04X})", r);
  }

  REX_ASSERT(r < xenos::RegisterFile::kRegisterCount);
  return register_file_.values[r];
}

void XenosGraphicsDriverBase::WriteRegister(u32 r, u32 value) {
  switch (r) {
    case static_cast<u32>(xenos::Register::CP_RB_WPTR):
      if (command_processor_) {
        command_processor_->UpdateWritePointer(value);
      }
      break;
    case static_cast<u32>(xenos::Register::D1GRPH_PRIMARY_SURFACE_ADDRESS):
      break;
    default:
      REXGPU_WARN_ONCE(unknown_write_once_, r, "Unknown GPU register {:04X} write: {:08X}", r,
                       value);
      break;
  }

  REX_ASSERT(r < xenos::RegisterFile::kRegisterCount);
  register_file_.values[r] = value;
}

void XenosGraphicsDriverBase::InitializeRingBuffer(u32 ptr, u32 size_log2) {
  command_processor_->InitializeRingBuffer(ptr, size_log2);
}

void XenosGraphicsDriverBase::EnableReadPointerWriteBack(u32 ptr, u32 block_size_log2) {
  command_processor_->EnableReadPointerWriteBack(ptr, block_size_log2);
}

FrameStatus XenosGraphicsDriverBase::WaitForFrame(u32 timeout_ms) {
  std::unique_lock lock(frame_mutex_);
  frame_signal_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this] {
    return swap_count_ != swap_seen_ || predicted_present_count_ != predicted_present_seen_;
  });
  FrameStatus status;
  status.new_frame = swap_count_ != swap_seen_;
  swap_seen_ = swap_count_;
  predicted_present_seen_ = predicted_present_count_;
  return status;
}

void XenosGraphicsDriverBase::NotifySwap() {
  if (std::exchange(swap_notified_early_, false)) {
    return;
  }
  {
    std::lock_guard lock(frame_mutex_);
    ++swap_count_;
  }
  frame_signal_.notify_all();
}

void XenosGraphicsDriverBase::NotifySwapEarly() {
  NotifySwap();
  swap_notified_early_ = true;
}

void XenosGraphicsDriverBase::NotifyPredictedPresent() {
  {
    std::lock_guard lock(frame_mutex_);
    ++predicted_present_count_;
  }
  frame_signal_.notify_all();
}

void XenosGraphicsDriverBase::DispatchInterruptCallback(u32 source, u32 cpu) {
  if (auto raised = guest_interrupts_->RaiseGraphicsInterrupt(source, cpu); !raised) {
    REXGPU_ERROR("Graphics interrupt refused, {}", raised.error().message);
  }
  if (command_processor_) {
    command_processor_->NoteGuestWrite();
  }
}

void XenosGraphicsDriverBase::MarkVblank() {
  if (unlocked::Instrumented()) unlocked::StoreVblankStamp();  // unlocked: late_ms's guest vblank (design 7)
  if (IsLagMarksEnabled()) {
    lag_last_vblank_qpc_.store(static_cast<i64>(Clock::GetHostTickCount()),
                               std::memory_order_relaxed);
  }
  if (command_processor_) {
    command_processor_->IncrementCounter();
  }

  DispatchInterruptCallback(0, 2);

  if (command_processor_) {
    command_processor_->WakeRegisterWaits();
  }
}

u64 XenosGraphicsDriverBase::GetSwapCount() const {
  return command_processor_ ? command_processor_->GetSwapCount() : 0;
}

u32 XenosGraphicsDriverBase::GetGuestWriteProgress() const {
  return command_processor_ ? command_processor_->GetGuestWriteProgress() : 0;
}

bool XenosGraphicsDriverBase::WaitForGuestWriteProgress(u32 seen, u32 timeout_us) {
  return command_processor_ &&
         command_processor_->WaitForGuestWriteProgress(seen, std::chrono::microseconds(timeout_us));
}

void XenosGraphicsDriverBase::SetSwapPostEffect(std::string_view effect) {
  if (command_processor_) {
    command_processor_->SetDesiredSwapPostEffect(ParseSwapPostEffect(effect));
  }
}

void XenosGraphicsDriverBase::SetReadbackResolve(std::string_view mode) {
  if (command_processor_) {
    command_processor_->SetReadbackResolveOverride(mode);
  }
}

void XenosGraphicsDriverBase::SetLagMarksEnabled(bool on) {
  lag_marks_on_.store(on, std::memory_order_relaxed);
}

void XenosGraphicsDriverBase::OnGuestSwap(GuestSwapReadFn read_fn, void* read_ctx,
                                          GuestSwapWritePacketFn write_packet, void* write_ctx) {
  // Submit snapshot (include/rex/gpu/submit_snapshot.h): the switch, read once per VdSwap.
  // On, the ordinal is minted, learned ranges copied, and the swap packet written under
  // swap_mutex(), so ordinal order is copy order and packet order on every guest thread that
  // swaps. Off, no new lock is taken.
  const bool snapshot_on = gpu_submit_snapshot.Get();
  NoteSubmitSnapshotSwitch(snapshot_on);
  u32 swap_ordinal = 0;
  if (!snapshot_on) {
    if (IsLagMarksEnabled()) {
      swap_ordinal = guest_swap_ordinal_.fetch_add(1, std::memory_order_relaxed) + 1;
      if (swap_ordinal == 0) {
        swap_ordinal = guest_swap_ordinal_.fetch_add(1, std::memory_order_relaxed) + 1;
      }
      pace_stats::LagThreadSwap& last = LagLastSwapThisThread();
      last.index = swap_ordinal;
      last.qpc = static_cast<i64>(Clock::GetHostTickCount());
    }
    if (rex::savestate::Enabled() && command_processor_) {
      command_processor_->NoteGuestSwapRecorded();
    }
    if (write_packet) {
      write_packet(write_ctx, swap_ordinal);
    }
    return;
  }

  submit_snapshot::State& state = submit_snapshot::Global();
  std::unique_lock<std::mutex> snapshot_lock(state.swap_mutex());
  swap_ordinal = guest_swap_ordinal_.fetch_add(1, std::memory_order_relaxed) + 1;
  if (swap_ordinal == 0) {  // a wrap: 0 means "no ordinal" in the packet
    swap_ordinal = guest_swap_ordinal_.fetch_add(1, std::memory_order_relaxed) + 1;
  }
  if (IsLagMarksEnabled()) {
    pace_stats::LagThreadSwap& last = LagLastSwapThisThread();
    last.index = swap_ordinal;
    last.qpc = static_cast<i64>(Clock::GetHostTickCount());
  }
  state.NoteSwapThread(rex::platform::GetCallerThreadID());
  const u64 copy_start = Clock::GetHostTickCount();
  state.GuestSwap(swap_ordinal, read_fn, read_ctx, gpu_submit_snapshot_check.Get());
  const u64 copy_ticks = Clock::GetHostTickCount() - copy_start;
  const u64 tick_frequency = Clock::GetHostTickFrequency();
  const u64 copy_us = tick_frequency ? copy_ticks * 1000000 / tick_frequency : 0;
  state.NoteCopyMicros(static_cast<u32>(std::min<u64>(copy_us, UINT32_MAX)));
  if (rex::savestate::Enabled() && command_processor_) {
    command_processor_->NoteGuestSwapRecorded();
  }
  if (write_packet) {
    write_packet(write_ctx, swap_ordinal);
  }
}

savestate::GpuDrain XenosGraphicsDriverBase::DrainGpu(u32 timeout_ms) {
  if (!rex::savestate::Enabled()) {
    return savestate::GpuDrain::kNoGpu;
  }
  CommandProcessor* const processor = command_processor_.get();
  if (!processor || !processor->IsWorkerRunning()) {
    return savestate::GpuDrain::kNoGpu;
  }
  if (processor->InWorkerThread()) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
      REXGPU_ERROR(
          "savestate DrainGpu: called on the command processor's own thread; answered kNoGpu");
    }
    return savestate::GpuDrain::kNoGpu;
  }
  struct DrainReleaseGuard {
    CommandProcessor* cp;
    explicit DrainReleaseGuard(CommandProcessor* p) : cp(p) { cp->BeginDrainReleaseWait(); }
    ~DrainReleaseGuard() { cp->EndDrainReleaseWait(); }
    DrainReleaseGuard(const DrainReleaseGuard&) = delete;
    DrainReleaseGuard& operator=(const DrainReleaseGuard&) = delete;
  };
  auto fence = std::make_shared<cp_drain::DrainFence>();
  processor->QueueForNextPass([processor, fence]() { cp_drain::DrainStep(*processor, fence); });
  DrainReleaseGuard release_guard(processor);
  return fence->WaitFor(std::chrono::milliseconds(timeout_ms)) ? savestate::GpuDrain::kIdle
                                                               : savestate::GpuDrain::kTimeout;
}

void XenosGraphicsDriverBase::BeginGpuDiscard() {
  if (rex::savestate::Enabled() && command_processor_) {
    command_processor_->BeginDiscard();
  }
}

void XenosGraphicsDriverBase::EndGpuDiscard() {
  if (rex::savestate::Enabled() && command_processor_) {
    command_processor_->EndDiscard();
  }
}

void XenosGraphicsDriverBase::ResetGpuDiscard() {
  if (command_processor_) {
    command_processor_->ResetDiscard();
  }
}

savestate::GpuDiscardStats XenosGraphicsDriverBase::GetGpuDiscardStats() const {
  if (!rex::savestate::Enabled() || !command_processor_) {
    return {};
  }
  const auto stats = command_processor_->GetDiscardStats();
  return savestate::GpuDiscardStats{stats.frames, stats.draws, stats.waits};
}

void XenosGraphicsDriverBase::PushLagMark(const pace_stats::LagPresentMark& mark) const {
  const u32 head = lag_mark_head_.load(std::memory_order_relaxed);
  if (head - lag_mark_tail_.load(std::memory_order_acquire) >= kLagMarkCount) {
    lag_marks_dropped_.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  lag_marks_[head % kLagMarkCount] = mark;
  lag_mark_head_.store(head + 1, std::memory_order_release);
}

u32 XenosGraphicsDriverBase::DrainLagMarks(pace_stats::LagPresentMark* out, u32 max_count) {
  if (!out || max_count == 0) {
    return 0;
  }
  u32 tail = lag_mark_tail_.load(std::memory_order_relaxed);
  const u32 head = lag_mark_head_.load(std::memory_order_acquire);
  u32 n = 0;
  while (n < max_count && tail != head) {
    out[n++] = lag_marks_[tail % kLagMarkCount];
    ++tail;
  }
  lag_mark_tail_.store(tail, std::memory_order_release);
  return n;
}

u64 XenosGraphicsDriverBase::GetLagMarksDropped() const {
  return lag_marks_dropped_.load(std::memory_order_relaxed);
}

u32 XenosGraphicsDriverBase::GetLastGuestSwap(i64* qpc_out) const {
  const pace_stats::LagThreadSwap& last = LagLastSwapThisThread();
  if (last.index != 0) {
    if (qpc_out) {
      *qpc_out = last.qpc;
    }
    return last.index;
  }
  if (qpc_out) {
    *qpc_out = lag_gpu_last_swap_.qpc_swap;
  }
  return static_cast<u32>(GetSwapCount());
}

bool XenosGraphicsDriverBase::GetGpuTimingStats(pace_stats::GpuTimingStats* out) const {
  if (!out || !command_processor_) {
    return false;
  }
  if (!command_processor_->GetGpuTimingStats(out)) {
    return false;
  }
  if (const Presenter* presenter = GetHostPresenter()) {
    out->host_present_count = presenter->GetHostPresentCount();
  }
  return true;
}

bool XenosGraphicsDriverBase::CaptureGuestOutput(CapturedFrame& out) {
  Presenter* presenter = GetHostPresenter();
  return presenter != nullptr && presenter->CaptureGuestOutput(out);
}

void XenosGraphicsDriverBase::ClearCaches() {
  command_processor_->CallInThread([&]() { command_processor_->ClearCaches(); });
}

void XenosGraphicsDriverBase::InvalidateGPUMemory() {
  command_processor_->CallInThread([&]() { command_processor_->InvalidateGPUMemory(); });
}

Result<void> XenosGraphicsDriverBase::InitializeShaderStorage(const std::filesystem::path& root,
                                                              u32 title_id, bool blocking) {
  if (!store_shaders.Get() || shader_storage_opened_ || !command_processor_) {
    return Ok();
  }
  shader_storage_opened_ = true;
  if (blocking) {
    command_processor_->CallInThreadAndWait([this, root = std::filesystem::path(root), title_id]() {
      command_processor_->InitializeShaderStorage(root, title_id, true);
    });
  } else {
    command_processor_->CallInThread([this, root = std::filesystem::path(root), title_id]() {
      command_processor_->InitializeShaderStorage(root, title_id, false);
    });
  }
  return Ok();
}

}  // namespace rex::gpu
