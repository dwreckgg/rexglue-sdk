// Unlocked frame rate for the Vulkan Xenos backend: hook surface, lifecycle, and 60 FPS zero-cost
// contract. Hook call sites in the Vulkan backend files are marked `// unlocked`.
//
// Predicates: Enabled() = latched gpu.unlocked_frame_rate is 120/240/0; Instrumented() (scene.h) =
// DOA4_UF_DIR is set. With rate 60 and no DOA4_UF_DIR, both are false, no hook body runs, no unit
// allocation occurs, and the exit line reads `unlocked: rate=60 hooks 0 allocations 0`.
//
// Threads: every function here runs on the GPU command processor thread, except Start (SetupContext,
// also that thread) and the ShutdownWriter registered via neutral::SetShutdownWriter.
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <rex/gpu/unlocked/mode.h>
#include <rex/gpu/unlocked/scene.h>
#include <rex/types.h>
#include <rex/xenos/state.h>
#include "gpu/xenos/draw_state.h"
#include "gpu/xenos/host/vulkan/api.h"
#include "gpu/xenos/pipeline/shader/spirv_translator.h"

namespace rex::gpu {
class Presenter;
}  // namespace rex::gpu

namespace rex::gpu::vulkan {

class DeferredCommandBuffer;
class VulkanCommandProcessor;
class VulkanShader;

namespace unlocked {

using ::rex::gpu::unlocked::Instrumented;
using ::rex::gpu::unlocked::StandDown;

struct CpAccess;
struct RtcAccess;
struct TcAccess;

// True when the latched gpu.unlocked_frame_rate is 120 / 240 / 0 (latched once in Start).
bool Enabled();

// SetupContext's entry, always: latches the rate/damp switches and logs `unlocked: rate=<...>`.
void Start(VulkanCommandProcessor& cp);

// ShutdownContext, right after AwaitAllQueueOperationsCompletion, always: logs the exit line.
void AtExit(VulkanCommandProcessor& cp);

// The prediction amount t (DOA4_UF_T, default 0.5), parsed at the latch when enabled.
float PredictT();

// ---- hooks (each hot-path call site is guarded by Enabled() / Instrumented()) ----

void OnSwapEntry(VulkanCommandProcessor& cp);
void MarkSwapTail(const DeferredCommandBuffer& list);

struct SwapInputs {
  VkImage swap_image = VK_NULL_HANDLE;
  VkImageView swap_view = VK_NULL_HANDLE;
  VkImageLayout swap_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  u32 width = 0;
  u32 height = 0;
  bool use_fxaa = false;
  bool fxaa_extreme = false;
  bool use_pwl_gamma_ramp = false;
  bool swap_source_requires_compute_rb_swap = false;
  u32 gamma_ramp_frame_index = 0;
  VkDescriptorSet gamma_ramp_set = VK_NULL_HANDLE;
  VkDescriptorSet swap_source_set = VK_NULL_HANDLE;
  u32 swap_guest_address = 0;
  u32 swap_guest_size = 0;
  u32 display_aspect_ratio_x = 16;
  u32 display_aspect_ratio_y = 9;
};
void NoteSwapInputs(const SwapInputs& inputs);

void NoteCacheClear(bool cache_clear_requested);
void AfterRefresh(VulkanCommandProcessor& cp, gpu::Presenter* presenter, bool refreshed);

struct Context {
  VulkanCommandProcessor* cp = nullptr;
  gpu::Presenter* presenter = nullptr;
  bool refreshed = false;
};

struct PassResult {
  StandDown reason = StandDown::kScene;
  uint64_t fence_value = 0;
};

PassResult MakePredicted(const Context& ctx, float t);

bool HasPendingPresents();
void WaitForRegisterWake(VulkanCommandProcessor& cp, std::chrono::milliseconds timeout);

void OnBeginSubmission(VulkanCommandProcessor& cp);
bool HoldReclaim();
bool ForceRelease();
u64 ReclaimFrame(u64 frame_completed);
bool SkipFrameReclaim(u64 frame_completed);

void OnEndSubmission(const DeferredCommandBuffer& list, bool is_swap);
void BeforeRealExecute(VulkanCommandProcessor& cp, VkCommandBuffer cmd, bool is_swap);
void AfterRealExecute(VulkanCommandProcessor& cp, VkCommandBuffer cmd);

void OnDraw(VulkanCommandProcessor& cp, const VulkanShader* vs, const VulkanShader* ps,
            xenos::PrimitiveType prim, u32 index_count);

void RecordVertexConstants(
    VkBuffer buffer, VkDeviceSize offset, const u8* data, size_t size,
    const std::array<VkBuffer, SPIRVShaderTranslator::kConstantBufferCount>& key_buffers);

void NoteRange(u32 address, u32 length, bool scaled);
void NoteMemexportRanges(const std::vector<draw_state::MemExportRange>& ranges);

void NoteRenderTargetUsed(VkImage image, VkFormat format, VkExtent2D extent,
                          VkSampleCountFlagBits samples, VkImageAspectFlags aspect,
                          VkImageLayout start_layout, VkImageLayout end_layout,
                          bool covered_cleared_first, u32 owned_min_row, u32 owned_max_row);
void NoteEDRAMModified();
void NoteTextureUploaded(VkImage image, VkFormat format, VkExtent3D extent, u32 mip_level,
                         u32 array_layer, VkImageAspectFlags aspect, VkImageLayout start_layout,
                         VkImageLayout end_layout);

void NoteReadbackReleased(VkBuffer buffer);
void NoteDescriptorPoolReset();
void OnDrainGpu(VulkanCommandProcessor& cp);

}  // namespace unlocked
}  // namespace rex::gpu::vulkan
