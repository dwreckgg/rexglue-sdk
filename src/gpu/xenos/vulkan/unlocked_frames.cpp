// Unlocked frame rate for the Vulkan Xenos backend: Task 3 skeleton (lifecycle, rate latch,
// shutdown writer, and zero-cost 60 FPS hook surface). Replay, prediction, and pacing bodies land
// in Tasks 4-7.

#include "gpu/xenos/vulkan/unlocked_frames.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <format>
#include <utility>

#include <rex/gpu/unlocked/mode.h>
#include <rex/gpu/unlocked/scene.h>
#include <rex/logging/log_category.h>
#include "gpu/xenos/vulkan/command_processor.h"

namespace rex::gpu::vulkan::unlocked {

namespace neutral = ::rex::gpu::unlocked;

struct CpAccess {
  static i32 UnlockedFrameRate(const VulkanCommandProcessor& cp) {
    return cp.graphics_system_ ? cp.graphics_system_->GetUnlockedFrameRate() : 60;
  }
  static f64 UnlockedDamp(const VulkanCommandProcessor& cp) {
    return cp.graphics_system_ ? cp.graphics_system_->GetUnlockedDamp() : 1.0;
  }
};

namespace {

inline void CountHook() { neutral::g_hooks.fetch_add(1, std::memory_order_relaxed); }

struct LatchSeed {
  i32 frame_rate = 60;
  f64 damp = 1.0;
};
LatchSeed g_latch_seed;

struct LatchState {
  i32 cvar_value = 60;
  neutral::Rate rate = neutral::Rate::k60;
  u32 target_extra = 0;
  bool offered = true;
  bool enabled = false;
  f64 damp_value = 1.0;
  f64 damp = 1.0;
  bool damp_refused = false;
  f32 predict_t = 0.5f;
};

f32 ParsePredictT() {
#if defined(_MSC_VER)
  char buf[64] = {};
  size_t required = 0;
  if (getenv_s(&required, buf, sizeof(buf), "DOA4_UF_T") != 0 || required == 0 || !buf[0]) {
    return 0.5f;
  }
  const char* v = buf;
#else
  const char* v = std::getenv("DOA4_UF_T");
  if (!v || !v[0]) return 0.5f;
#endif
  char* end = nullptr;
  const f32 parsed = std::strtof(v, &end);
  if (end == v || !std::isfinite(parsed)) return 0.5f;
  return parsed;
}

// Read once at the first call (Start in SetupContext); thread-safe initialization, allocates nothing.
const LatchState& Latch() {
  static const LatchState latch = [] {
    LatchState l;
    l.cvar_value = g_latch_seed.frame_rate;
    const neutral::RateChoice choice = neutral::ChooseRate(l.cvar_value);
    l.rate = choice.rate;
    l.offered = choice.offered;
    l.enabled = choice.rate != neutral::Rate::k60;
    l.target_extra = neutral::TargetExtraPasses(choice.rate);
    l.damp_value = g_latch_seed.damp;
    l.damp_refused = !(l.damp_value >= 0.0 && l.damp_value <= 1.0);
    l.damp = l.damp_refused ? 1.0 : l.damp_value;
    if (l.enabled) {
      l.predict_t = ParsePredictT();
    }
    return l;
  }();
  return latch;
}

bool g_finished = false;
std::atomic<int> g_line_state{0};  // 0 not written, 1 formatting, 2 published
char g_line[1024] = {};

bool ClaimLine() {
  int expected = 0;
  return g_line_state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel);
}

template <typename... Args>
void PublishLine(std::format_string<Args...> format, Args&&... args) {
  const auto r = std::format_to_n(g_line, sizeof(g_line) - 1, format, std::forward<Args>(args)...);
  *r.out = '\0';
  g_line_state.store(2, std::memory_order_release);
  REXGPU_INFO("{}", g_line);
  ::rex::log::Flush();
}

void WriteRate60Line() {
  if (!ClaimLine()) return;
  PublishLine("unlocked: rate=60 hooks {} allocations {}",
              neutral::g_hooks.load(std::memory_order_relaxed),
              neutral::g_allocations.load(std::memory_order_relaxed));
}

void WriteRateEnabledLine() {
  if (!ClaimLine()) return;
  PublishLine(
      "unlocked: fight_ticks {} before_from {} made {} presented {} late {} dropped {} "
      "longest_gap {} kept {} hold_waits {} wait_failed {} reclaim_deferred {} sampler_reuse {} "
      "hooks {} allocations {} standdown none held_in_tick {}",
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, neutral::g_hooks.load(std::memory_order_relaxed),
      neutral::g_allocations.load(std::memory_order_relaxed), 0);
}

void ShutdownStart() {
  if (!Enabled()) WriteRate60Line();
}

}  // namespace

bool Enabled() {
  static const bool enabled = Latch().enabled;
  return enabled;
}

float PredictT() { return Latch().predict_t; }

void Start(VulkanCommandProcessor& cp) {
  g_latch_seed.frame_rate = CpAccess::UnlockedFrameRate(cp);
  g_latch_seed.damp = CpAccess::UnlockedDamp(cp);
  const LatchState& l = Latch();
  if (!l.offered) {
    REXGPU_WARN("unlocked: value {} not offered, staying at 60", l.cvar_value);
  }
  const i32 rate_num =
      l.rate == neutral::Rate::k240
          ? 240
          : (l.rate == neutral::Rate::kUnlocked ? 0 : (l.enabled ? 120 : 60));
  neutral::SetActiveRate(rate_num);
  neutral::SetStoodDown(l.enabled);
  REXGPU_INFO("unlocked: rate={}", rate_num);
  neutral::SetShutdownWriter(&ShutdownStart);
}

void AtExit(VulkanCommandProcessor& cp) {
  (void)cp;
  if (g_finished) return;
  g_finished = true;
  neutral::SetStoodDown(true);
  neutral::SetShutdownWriter(nullptr);
  if (Enabled()) {
    CountHook();
    WriteRateEnabledLine();
  } else {
    WriteRate60Line();
  }
}

void OnSwapEntry(VulkanCommandProcessor& cp) {
  (void)cp;
  if (!Enabled() && !Instrumented()) return;
  CountHook();
  (void)neutral::NoteSwapEntry();
}

void MarkSwapTail(const DeferredCommandBuffer& list) {
  (void)list;
  if (!Enabled()) return;
  CountHook();
}

void NoteSwapInputs(const SwapInputs& inputs) {
  (void)inputs;
  if (!Enabled()) return;
  CountHook();
}

void NoteCacheClear(bool cache_clear_requested) {
  (void)cache_clear_requested;
  if (!Enabled()) return;
  CountHook();
}

void AfterRefresh(VulkanCommandProcessor& cp, gpu::Presenter* presenter, bool refreshed) {
  (void)cp;
  (void)presenter;
  (void)refreshed;
  if (!Enabled() && !Instrumented()) return;
  CountHook();
}

PassResult MakePredicted(const Context& ctx, float t) {
  (void)ctx;
  (void)t;
  if (!Enabled()) return {StandDown::kOff, 0};
  CountHook();
  return {StandDown::kScene, 0};
}

bool HasPendingPresents() {
  if (!Enabled() || g_finished) return false;
  return false;
}

void WaitForRegisterWake(VulkanCommandProcessor& cp, std::chrono::milliseconds timeout) {
  (void)cp;
  (void)timeout;
  if (!Enabled()) return;
  CountHook();
}

void OnBeginSubmission(VulkanCommandProcessor& cp) {
  (void)cp;
  if (!Enabled()) return;
  CountHook();
}

bool HoldReclaim() {
  if (!Enabled()) return false;
  CountHook();
  return false;
}

bool ForceRelease() {
  if (!Enabled()) return false;
  CountHook();
  return false;
}

u64 ReclaimFrame(u64 frame_completed) {
  if (!Enabled()) return frame_completed;
  CountHook();
  return frame_completed;
}

bool SkipFrameReclaim(u64 frame_completed) {
  (void)frame_completed;
  if (!Enabled()) return false;
  CountHook();
  return false;
}

void OnEndSubmission(const DeferredCommandBuffer& list, bool is_swap) {
  (void)list;
  (void)is_swap;
  if (!Enabled() && !Instrumented()) return;
  CountHook();
}

void BeforeRealExecute(VulkanCommandProcessor& cp, VkCommandBuffer cmd, bool is_swap) {
  (void)cp;
  (void)cmd;
  (void)is_swap;
  if (!Enabled()) return;
  CountHook();
}

void AfterRealExecute(VulkanCommandProcessor& cp, VkCommandBuffer cmd) {
  (void)cp;
  (void)cmd;
  if (!Enabled()) return;
  CountHook();
}

void OnDraw(VulkanCommandProcessor& cp, const VulkanShader* vs, const VulkanShader* ps,
            xenos::PrimitiveType prim, u32 index_count) {
  (void)cp;
  (void)vs;
  (void)ps;
  (void)prim;
  (void)index_count;
  if (!Enabled() && !Instrumented()) return;
  CountHook();
}

void RecordVertexConstants(
    VkBuffer buffer, VkDeviceSize offset, const u8* data, size_t size,
    const std::array<VkBuffer, SPIRVShaderTranslator::kConstantBufferCount>& key_buffers) {
  (void)buffer;
  (void)offset;
  (void)data;
  (void)size;
  (void)key_buffers;
  if (!Enabled()) return;
  CountHook();
}

void NoteRange(u32 address, u32 length, bool scaled) {
  (void)address;
  (void)length;
  (void)scaled;
  if (!Enabled()) return;
  CountHook();
}

void NoteMemexportRanges(const std::vector<draw_state::MemExportRange>& ranges) {
  (void)ranges;
  if (!Enabled()) return;
  CountHook();
}

void NoteRenderTargetUsed(VkImage image, VkFormat format, VkExtent2D extent,
                          VkSampleCountFlagBits samples, VkImageAspectFlags aspect,
                          VkImageLayout start_layout, VkImageLayout end_layout,
                          bool covered_cleared_first, u32 owned_min_row, u32 owned_max_row) {
  (void)image;
  (void)format;
  (void)extent;
  (void)samples;
  (void)aspect;
  (void)start_layout;
  (void)end_layout;
  (void)covered_cleared_first;
  (void)owned_min_row;
  (void)owned_max_row;
  if (!Enabled()) return;
  CountHook();
}

void NoteEDRAMModified() {
  if (!Enabled()) return;
  CountHook();
}

void NoteTextureUploaded(VkImage image, VkFormat format, VkExtent3D extent, u32 mip_level,
                         u32 array_layer, VkImageAspectFlags aspect, VkImageLayout start_layout,
                         VkImageLayout end_layout) {
  (void)image;
  (void)format;
  (void)extent;
  (void)mip_level;
  (void)array_layer;
  (void)aspect;
  (void)start_layout;
  (void)end_layout;
  if (!Enabled()) return;
  CountHook();
}

void NoteReadbackReleased(VkBuffer buffer) {
  (void)buffer;
  if (!Enabled()) return;
  CountHook();
}

void NoteDescriptorPoolReset() {
  if (!Enabled()) return;
  CountHook();
}

void OnDrainGpu(VulkanCommandProcessor& cp) {
  (void)cp;
  if (!Enabled()) return;
  CountHook();
}

}  // namespace rex::gpu::vulkan::unlocked
