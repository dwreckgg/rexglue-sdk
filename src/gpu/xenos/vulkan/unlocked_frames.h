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
#include <cstring>
#include <vector>

#include <rex/gpu/unlocked/mode.h>
#include <rex/gpu/unlocked/pairing.h>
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

// Returns a CPU staging pointer inside the kept tick's vertex constant buffer when keeping, or
// nullptr when not keeping (eliminates stack staging in UpdateBindings on both 60 and unlocked paths).
u8* BeginVertexConstants(VkBuffer buffer, VkDeviceSize offset, size_t size);
void NoteConstantsBind(
    size_t cmd_elem_offset,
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

// ---- Internal replay pipeline types & helpers (used by Tasks 4-7 and unit tests) ----

struct PatchedBind {
  u32 sub_idx = 0;
  size_t cmd_elem_offset = 0;
  VkDescriptorSet patched_set = VK_NULL_HANDLE;
  u32 pred_offset = 0;
};

namespace detail {

// 28 predicted transform registers (7 x 4x4 matrix groups in pairing.h's order):
// c21-24 (rigid MVP / main camera VP), c50-65 (4-bone skinning palette), c29-32 (skinned/world/
// reflection VP), c12-15 (shadow MVP).
inline constexpr u32 kPredRegs[::rex::gpu::unlocked::kPredRegCount] = {
    21, 22, 23, 24,  // group 0: rigid MVP / main camera VP
    50, 51, 52, 53,  // group 1: bone 0
    54, 55, 56, 57,  // group 2: bone 1
    58, 59, 60, 61,  // group 3: bone 2
    62, 63, 64, 65,  // group 4: bone 3
    29, 30, 31, 32,  // group 5: skinned / world-space / reflection camera VP
    12, 13, 14, 15,  // group 6: shadow-map MVP
};

// Maps each of the 28 predicted registers to its packed float4 slot index in the shader's vertex
// float UBO (UINT32_MAX when unused), and sets bit i in `out_used` for every used register.
inline void ResolvePredPackedIndices(const Shader::ConstantRegisterMap& cmap, u32& out_used,
                                     u32 out_raw_packed[::rex::gpu::unlocked::kPredRegCount]) {
  out_used = 0;
  for (u32 i = 0; i < ::rex::gpu::unlocked::kPredRegCount; ++i) {
    const u32 p = cmap.GetPackedFloatConstantIndex(kPredRegs[i]);
    out_raw_packed[i] = p;
    if (p != UINT32_MAX) {
      out_used |= (u32{1} << i);
    }
  }
}

// Patches predicted float4 rows into a tightly packed vertex float constant block.
// Each set bit `r` in `rows_mask` copies 4 float dwords from `pred_bits[r * 4 .. r * 4 + 3]`
// into `block_out + packed_indices[r] * 16` after bounds checking against `block_size`.
inline void ApplyPredRowsToPackedBlock(u8* block_out, size_t block_size, u32 rows_mask,
                                       const u32 packed_indices[::rex::gpu::unlocked::kPredRegCount],
                                       const u32* pred_bits) {
  if (!block_out || !pred_bits || rows_mask == 0) {
    return;
  }
  for (u32 r = 0; r < ::rex::gpu::unlocked::kPredRegCount; ++r) {
    if (!(rows_mask & (u32{1} << r))) {
      continue;
    }
    const u32 packed = packed_indices[r];
    if (packed == UINT32_MAX) {
      continue;
    }
    const size_t byte_off = static_cast<size_t>(packed) * 16;
    if (byte_off + 16 > block_size) {
      continue;
    }
    std::memcpy(block_out + byte_off, pred_bits + r * 4, 16);
  }
}

struct ReplaySubContext {
  const PatchedBind* binds_begin = nullptr;
  size_t binds_count = 0;
  size_t bind_cursor = 0;
  u64 pass_byte_offset = 0;
  const std::vector<VkBuffer>* sub_readback = nullptr;
  const std::vector<VkBuffer>* now_readback = nullptr;
  const std::vector<VkBuffer>* tick_released_readback = nullptr;
  u64* redirected_count = nullptr;
};

inline VkDescriptorSet RewriteConstantsSetForBind(void* user, size_t cmd_elem_offset,
                                                  VkDescriptorSet orig_set, u32* dynamic_offsets,
                                                  u32 dynamic_offset_count) {
  (void)orig_set;
  auto* ctx = static_cast<ReplaySubContext*>(user);
  if (!ctx || !ctx->binds_begin) {
    return VK_NULL_HANDLE;
  }
  while (ctx->bind_cursor < ctx->binds_count &&
         ctx->binds_begin[ctx->bind_cursor].cmd_elem_offset < cmd_elem_offset) {
    ++ctx->bind_cursor;
  }
  if (ctx->bind_cursor >= ctx->binds_count ||
      ctx->binds_begin[ctx->bind_cursor].cmd_elem_offset != cmd_elem_offset) {
    return VK_NULL_HANDLE;
  }
  const PatchedBind& pb = ctx->binds_begin[ctx->bind_cursor++];
  if (pb.patched_set == VK_NULL_HANDLE || !dynamic_offsets ||
      dynamic_offset_count <= SPIRVShaderTranslator::kConstantBufferFloatVertex) {
    return VK_NULL_HANDLE;
  }
  const u64 patched_off = static_cast<u64>(pb.pred_offset) + ctx->pass_byte_offset;
  if (patched_off > UINT32_MAX) {
    return VK_NULL_HANDLE;
  }
  dynamic_offsets[SPIRVShaderTranslator::kConstantBufferFloatVertex] = static_cast<u32>(patched_off);
  if (ctx->redirected_count) {
    ++(*ctx->redirected_count);
  }
  return pb.patched_set;
}

inline bool ShouldSkipCopyBuffer(void* user, VkBuffer dst_buffer) {
  if (dst_buffer == VK_NULL_HANDLE) {
    return false;
  }
  const auto* ctx = static_cast<const ReplaySubContext*>(user);
  if (!ctx) {
    return false;
  }
  if (ctx->sub_readback) {
    for (VkBuffer b : *ctx->sub_readback) {
      if (b == dst_buffer) {
        return true;
      }
    }
  }
  if (ctx->now_readback) {
    for (VkBuffer b : *ctx->now_readback) {
      if (b == dst_buffer) {
        return true;
      }
    }
  }
  if (ctx->tick_released_readback) {
    for (VkBuffer b : *ctx->tick_released_readback) {
      if (b == dst_buffer) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace detail

StandDown PreparePredictedConstantsMultiPass(VulkanCommandProcessor& cp, u32 swap, u32 extra_count,
                                             float single_t, std::vector<PatchedBind>& out_binds,
                                             u64& out_pass_stride);
bool PreparePredictedConstants(VulkanCommandProcessor& cp, float t,
                               std::vector<PatchedBind>& out_binds);
void ReplayTickDrawsForPass(VulkanCommandProcessor& cp, VkCommandBuffer cmd,
                            const std::vector<PatchedBind>& binds, u64 pass_byte_offset);
void ReplayTickDraws(VulkanCommandProcessor& cp, VkCommandBuffer cmd,
                     const std::vector<PatchedBind>& binds);

}  // namespace unlocked
}  // namespace rex::gpu::vulkan
