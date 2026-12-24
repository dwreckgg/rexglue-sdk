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

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <rex/gpu/graphics_driver.h>
#include <rex/gpu/xenos_graphics_driver.h>
#include <rex/logging/log_category.h>
#include <rex/memory.h>
#include <rex/pace_stats.h>
#include <rex/guest.h>
#include <rex/title.h>
#include <rex/utility.h>
#include <rex/types.h>
#include <rex/xenos/register.h>
#include <rex/settings_registry.h>
#include "gpu/xenos/host/graphics_provider.h"
#include "gpu/xenos/host/presenter.h"
#include "gpu/xenos/host/xenos_presentation.h"
#include "gpu/xenos/xenos_settings.h"
#include "gpu/xenos/xenos_export.h"

namespace rex::gpu {

class CommandProcessor;
class GraphicsSettings;

/**
 * Shared base of the Xenos drivers. A host API derives from it and supplies the provider, the
 * command processor and the presentation.
 *
 * AttachTitle starts the command processor and the vblank thread. DetachTitle stops them.
 */
class REX_GPU_XENOS_API XenosGraphicsDriverBase : public IXenosGraphicsDriver,
                                                  public XenosSettings {
 public:
  ~XenosGraphicsDriverBase() override;

  /**
   * Hands the graphics settings to the drivers this library creates. A provider module calls it
   * at Connect.
   *
   * @param settings The settings, or null to release them at Disconnect.
   */
  static void SetGraphicsSettings(GraphicsSettings* settings);

  [[nodiscard]] Result<void> Initialize(IDriverContext& context) override;
  void Shutdown() override;
  /**
   * Builds the provider, the presenter and the drawer for the window. A driver without a window
   * creates its provider at AttachTitle.
   *
   * @return Ok, or the failure of the provider or presenter.
   */
  [[nodiscard]] Result<void> SetSurface(const NativeWindow& window) override;
  [[nodiscard]] Result<void> AttachTitle(const TitleInfo& info, IPhysicalMemory& memory,
                                         IPhysicalWriteWatch& watch,
                                         IGuestInterrupts& interrupts) override;
  void DetachTitle() override;

  FrameStatus WaitForFrame(u32 timeout_ms) override;
  void ResizeSurface(u32 width, u32 height) override;
  [[nodiscard]] bool BeginPresent() override;
  void EndPresent() override;
  void RenderOverlays(ImDrawData& draw_data) override;
  void InitializeRingBuffer(u32 address, u32 size_log2) override;
  void EnableReadPointerWriteBack(u32 address, u32 block_size_log2) override;
  u32 ReadRegister(u32 index) override;
  void WriteRegister(u32 index, u32 value) override;
  void OnGuestSwap(GuestSwapReadFn read_fn, void* read_ctx, GuestSwapWritePacketFn write_packet,
                   void* write_ctx) override;

  // IXenosGraphicsDriver title control / telemetry overrides.
  u64 GetSwapCount() const override;
  u32 GetGuestWriteProgress() const override;
  bool WaitForGuestWriteProgress(u32 seen, u32 timeout_us) override;
  void SetSwapPostEffect(std::string_view effect) override;
  void SetReadbackResolve(std::string_view mode) override;
  void SetLagMarksEnabled(bool on) override;
  u32 DrainLagMarks(pace_stats::LagPresentMark* out, u32 max_count) override;
  u64 GetLagMarksDropped() const override;
  u32 GetLastGuestSwap(i64* qpc_out) const override;
  bool GetGpuTimingStats(pace_stats::GpuTimingStats* out) const override;
  bool CaptureGuestOutput(CapturedFrame& out) override;

  // Rollback savestate GPU drain / discard overrides.
  savestate::GpuDrain DrainGpu(u32 timeout_ms) override;
  void BeginGpuDiscard() override;
  void EndGpuDiscard() override;
  void ResetGpuDiscard() override;
  savestate::GpuDiscardStats GetGpuDiscardStats() const override;

  // Lag-mark state shared between CommandProcessor (GPU thread), VSync thread, and Presenter.
  bool IsLagMarksEnabled() const { return lag_marks_on_.load(std::memory_order_relaxed); }
  void PushLagMark(const pace_stats::LagPresentMark& mark) const;
  i64 GetLagLastVblankQpc() const { return lag_last_vblank_qpc_.load(std::memory_order_relaxed); }
  u32& LagGpuSwapIndex() const { return lag_gpu_swap_index_; }
  pace_stats::LagGpuSwap& LagGpuPending() const { return lag_gpu_pending_; }
  pace_stats::LagGpuSwap& LagGpuLastSwap() const { return lag_gpu_last_swap_; }

  ::rex::gpu::Presenter* GetHostPresenter() const {
    return presentation_ ? presentation_->GetPresenter() : nullptr;
  }
  ::rex::gpu::GraphicsProvider* GetProvider() const { return provider_.get(); }

  /**
   * Reports a host GPU loss. Callable from any thread, repeatedly.
   *
   * @param is_responsible True when the caller is responsible for the recovery.
   */
  void OnHostGPULossFromAnyThread(bool is_responsible);

  /** Reports a finished swap to WaitForFrame. Command processor thread only. */
  void NotifySwap();
  /** Wakes WaitForFrame for a predicted intermediate frame without bumping the real swap count. */
  void NotifyPredictedPresent();
  /**
   * NotifySwap for a swap whose picture is ready while its IssueSwap still has work to do, so that
   * the present thread does not wait for that work. The NotifySwap after the IssueSwap then does
   * nothing. GPU command thread, as NotifySwap.
   */
  void NotifySwapEarly();

  xenos::RegisterFile* GetRegisterFile() { return &register_file_; }
  CommandProcessor* GetCommandProcessor() const { return command_processor_.get(); }

  void DispatchInterruptCallback(u32 source, u32 cpu);

  /**
   * Reads gpu.vsync (guest vblank pacing, 60 Hz by default).
   *
   * @return True when the guest vblank clock paces at the title's refresh rate.
   */
  bool IsVSyncEnabled() const;

  /**
   * Reads gpu.present_vsync (host display swap chain VSync).
   *
   * @return True when host presentation waits for the display refresh.
   */
  bool IsPresentVSyncEnabled() const;
  /** Returns gpu.frame_limit, presents per second, 0 for no limit. */
  f64 GetFrameLimit() const;

  /**
   * Reads gpu.resolution_scale_x.
   *
   * @return The draw resolution scale on X, at least one.
   */
  u32 GetResolutionScaleX() const;

  /**
   * Reads gpu.resolution_scale_y.
   *
   * @return The draw resolution scale on Y, at least one.
   */
  u32 GetResolutionScaleY() const;

  /**
   * Reads gpu.anisotropic_override.
   *
   * @return The anisotropic filtering level, or a negative value to follow the title.
   */
  i32 GetAnisotropicOverride() const;

  i32 GetUnlockedFrameRate() const;
  f64 GetUnlockedDamp() const;

  virtual void ClearCaches();
  virtual void InvalidateGPUMemory();

  /**
   * Opens persistent shader and pipeline storage unless it is open.
   *
   * @param root Directory that holds the storage.
   * @param blocking True to load the storage before returning.
   * @return Ok, or the failure to open the storage.
   */
  [[nodiscard]] Result<void> InitializeShaderStorage(const std::filesystem::path& root,
                                                     u32 title_id, bool blocking);

 protected:
  XenosGraphicsDriverBase();

  /**
   * Builds the driver provider.
   *
   * @param with_presentation False only on headless guest GPU paths.
   */
  virtual void CreateProvider(bool with_presentation) = 0;

  virtual std::unique_ptr<CommandProcessor> CreateCommandProcessor() = 0;

  void MarkVblank();

  TitleInfo title_info_;
  IPhysicalMemory* physical_memory_ = nullptr;
  IPhysicalWriteWatch* write_watch_ = nullptr;
  IGuestInterrupts* guest_interrupts_ = nullptr;
  std::unique_ptr<::rex::gpu::GraphicsProvider> provider_;

  ISettingsRegistry* settings_ = nullptr;
  GraphicsSettings* graphics_settings_ = nullptr;
  static inline GraphicsSettings* provided_settings = nullptr;
  std::atomic<bool> vsync_worker_running_;
  ScopeGuard vsync_worker_thread_;

  xenos::RegisterFile register_file_;
  rex::log::OncePerKey<xenos::RegisterFile::kRegisterCount> unknown_read_once_;
  rex::log::OncePerKey<xenos::RegisterFile::kRegisterCount> unknown_write_once_;
  std::unique_ptr<CommandProcessor> command_processor_;

 private:
  std::unique_ptr<XenosPresentation> presentation_;

  std::atomic_flag host_gpu_loss_reported_;
  bool shader_storage_opened_ = false;
  std::mutex frame_mutex_;
  std::condition_variable frame_signal_;
  u64 swap_count_ = 0;
  u64 swap_seen_ = 0;
  u64 predicted_present_count_ = 0;
  u64 predicted_present_seen_ = 0;
  /** NotifySwapEarly told of the swap that the next NotifySwap is for. */
  bool swap_notified_early_ = false;

  // Lag-trace present mark ring and per-driver state (single-producer presenter, single-consumer drainer).
  static constexpr u32 kLagMarkCount = 4096;
  std::atomic<u32> guest_swap_ordinal_{0};
  std::atomic<bool> lag_marks_on_{false};
  std::atomic<i64> lag_last_vblank_qpc_{0};
  mutable std::array<pace_stats::LagPresentMark, kLagMarkCount> lag_marks_{};
  mutable std::atomic<u32> lag_mark_head_{0};
  mutable std::atomic<u32> lag_mark_tail_{0};
  mutable std::atomic<u64> lag_marks_dropped_{0};
  mutable u32 lag_gpu_swap_index_ = 0;
  mutable pace_stats::LagGpuSwap lag_gpu_pending_{};
  mutable pace_stats::LagGpuSwap lag_gpu_last_swap_{};
};

}  // namespace rex::gpu
