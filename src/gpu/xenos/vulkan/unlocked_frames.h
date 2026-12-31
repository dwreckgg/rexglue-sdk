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
#include <rex/gpu/unlocked/pacing.h>
#include <rex/gpu/unlocked/pairing.h>
#include <rex/gpu/unlocked/pass_rules.h>
#include <rex/gpu/unlocked/scene.h>
#include <rex/platform/sync.h>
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
  bool draining = false;
};

struct PassResult {
  StandDown reason = StandDown::kScene;
  uint64_t fence_value = 0;
};

PassResult MakePredicted(const Context& ctx, float t);

bool HasPendingPresents();
// Waits for the event or the timeout, in WAIT_REG_MEM and while the ring is empty, and presents each
// slot that comes due meanwhile.
void WaitForRegisterWake(VulkanCommandProcessor& cp, rex::platform::Event* wake_event,
                         std::chrono::milliseconds timeout);

void OnBeginSubmission(VulkanCommandProcessor& cp, bool skip_tick = false);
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
                          bool covered_cleared_first, u32 clear_min_row, u32 clear_max_row);
void NoteRenderTargetDestroyed(VkImage image);
void NoteEDRAMModified();
void NoteTextureUploaded(VkImage image, VkFormat format, VkExtent3D extent, u32 mip_level,
                         u32 array_layer, VkImageAspectFlags aspect, VkImageLayout start_layout,
                         VkImageLayout end_layout, bool start_was_guest_sampled = true);
void NoteTextureDestroyed(VkImage image);
void NoteSamplerDestroyed(VulkanCommandProcessor& cp);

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

inline constexpr u64 kTexBufferOffsetAlignment = 256;

struct FormatBlockInfo {
  u32 block_width = 0;
  u32 block_height = 0;
  u32 bytes_per_block = 0;
  constexpr bool Valid() const { return block_width > 0 && block_height > 0 && bytes_per_block > 0; }
};

// Returns block footprint metadata for single-aspect Vulkan texture formats used by
// VulkanTextureCache, or an invalid {0, 0, 0} entry for unknown/depth-stencil formats.
constexpr FormatBlockInfo GetVkFormatBlockInfo(VkFormat format) {
  switch (format) {
    case VK_FORMAT_R8_UNORM:
    case VK_FORMAT_R8_SNORM:
    case VK_FORMAT_R8_UINT:
    case VK_FORMAT_R8_SINT:
      return {1, 1, 1};
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8_SNORM:
    case VK_FORMAT_R8G8_UINT:
    case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R5G6B5_UNORM_PACK16:
    case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
    case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SNORM:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16_SINT:
      return {1, 1, 2};
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32_SINT:
      return {1, 1, 4};
    case VK_FORMAT_R16G16B16A16_UNORM:
    case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R16G16B16A16_SINT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32_SINT:
      return {1, 1, 8};
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_R32G32B32A32_UINT:
    case VK_FORMAT_R32G32B32A32_SINT:
      return {1, 1, 16};
    case VK_FORMAT_G8B8G8R8_422_UNORM:
    case VK_FORMAT_B8G8R8G8_422_UNORM:
      return {2, 1, 4};
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
    case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
    case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
    case VK_FORMAT_BC4_UNORM_BLOCK:
    case VK_FORMAT_BC4_SNORM_BLOCK:
      return {4, 4, 8};
    case VK_FORMAT_BC2_UNORM_BLOCK:
    case VK_FORMAT_BC2_SRGB_BLOCK:
    case VK_FORMAT_BC3_UNORM_BLOCK:
    case VK_FORMAT_BC3_SRGB_BLOCK:
    case VK_FORMAT_BC5_UNORM_BLOCK:
    case VK_FORMAT_BC5_SNORM_BLOCK:
    case VK_FORMAT_BC6H_UFLOAT_BLOCK:
    case VK_FORMAT_BC6H_SFLOAT_BLOCK:
    case VK_FORMAT_BC7_UNORM_BLOCK:
    case VK_FORMAT_BC7_SRGB_BLOCK:
      return {4, 4, 16};
    default:
      return {};
  }
}

// Computes tightly-packed buffer bytes required for vkCmdCopyImageToBuffer / vkCmdCopyBufferToImage
// with bufferRowLength=0 and bufferImageHeight=0. Returns 0 on unsupported format/aspect or overflow.
constexpr u64 ComputeTexSliceBytes(VkFormat format, VkExtent3D extent, VkImageAspectFlags aspect) {
  if (aspect != VK_IMAGE_ASPECT_COLOR_BIT) {
    return 0;
  }
  if (extent.width == 0 || extent.height == 0 || extent.depth == 0) {
    return 0;
  }
  const FormatBlockInfo info = GetVkFormatBlockInfo(format);
  if (!info.Valid()) {
    return 0;
  }
  const u64 bx = (static_cast<u64>(extent.width) + info.block_width - 1u) / info.block_width;
  const u64 by = (static_cast<u64>(extent.height) + info.block_height - 1u) / info.block_height;
  const u64 d = static_cast<u64>(extent.depth);
  if (bx > UINT64_MAX / by) return 0;
  const u64 blocks_xy = bx * by;
  if (blocks_xy > UINT64_MAX / d) return 0;
  const u64 total_blocks = blocks_xy * d;
  if (total_blocks > UINT64_MAX / info.bytes_per_block) return 0;
  return total_blocks * info.bytes_per_block;
}

// Guarantees VUID-VkImageMemoryBarrier-newLayout-01198: never returns UNDEFINED or PREINITIALIZED.
constexpr VkImageLayout SafeBarrierNewLayout(VkImageLayout current_layout,
                                             VkImageLayout desired_layout) {
  if (desired_layout != VK_IMAGE_LAYOUT_UNDEFINED &&
      desired_layout != VK_IMAGE_LAYOUT_PREINITIALIZED) {
    return desired_layout;
  }
  if (current_layout != VK_IMAGE_LAYOUT_UNDEFINED &&
      current_layout != VK_IMAGE_LAYOUT_PREINITIALIZED) {
    return current_layout;
  }
  return VK_IMAGE_LAYOUT_GENERAL;
}

// Guarantees VUID-vkCmdPipelineBarrier-{src,dst}AccessMask-02815/02816: clears access flags when
// the paired stage mask is empty, TOP_OF_PIPE_BIT, or BOTTOM_OF_PIPE_BIT.
constexpr VkAccessFlags SanitizeStageAccess(VkPipelineStageFlags stage, VkAccessFlags access) {
  if (stage == 0 || stage == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT ||
      stage == VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT) {
    return 0;
  }
  return access;
}

// True iff a retired staging buffer last referenced at real submission `retired_submission` can be
// destroyed safely (both the real submission and all predicted pass fences have completed).
constexpr bool CanReclaimRetiredBuffer(u64 retired_submission, u64 completed_submission,
                                       bool pass_fences_complete) {
  return pass_fences_complete && completed_submission >= retired_submission;
}

// Chooses partial owned row-band copy region for single-sampled host RTs, or full RT height for
// MSAA / full-height / invalid bands. Returns true iff a partial sub-band is selected.
constexpr bool ChooseRtCopyBand(VkSampleCountFlagBits samples, u32 rt_height, bool have_band,
                                u32 owned_top, u32 owned_bottom, u32& out_y, u32& out_height) {
  if (samples == VK_SAMPLE_COUNT_1_BIT && have_band && owned_top < owned_bottom &&
      owned_bottom <= rt_height && (owned_bottom - owned_top) < rt_height) {
    out_y = owned_top;
    out_height = owned_bottom - owned_top;
    return true;
  }
  out_y = 0;
  out_height = rt_height;
  return false;
}

struct VulkanScaledCopy {
  u64 scaled_offset = 0;
  u64 length = 0;
  u64 packed_offset = 0;
  u64 start_packed_offset = 0;
};

// Clips a scaled resolve span [begin, end) against buffer_size and (when sparse) the committed
// sparse allocation bitset in VulkanTextureCache.
inline ::rex::gpu::unlocked::ClippedSpan ClipVulkanScaledSpan(u64 begin, u64 end, u64 buffer_size,
                                                              bool sparse, u32 granularity_log2,
                                                              const u64* allocated_bits,
                                                              size_t allocated_words) {
  ::rex::gpu::unlocked::ClippedSpan c{begin, begin, 0};
  if (begin >= end) {
    return c;
  }
  const u64 clamped_end = std::min(end, buffer_size);
  if (begin >= clamped_end) {
    c.clipped = end - begin;
    return c;
  }
  if (!sparse) {
    c.end = clamped_end;
    c.clipped = end - clamped_end;
    return c;
  }
  if (granularity_log2 == 0 || granularity_log2 >= 63 || !allocated_bits || allocated_words == 0) {
    c.clipped = end - begin;
    return c;
  }
  u64 pos = begin;
  while (pos < clamped_end) {
    const u64 block = pos >> granularity_log2;
    const size_t word = static_cast<size_t>(block >> 6);
    const u64 bit = u64{1} << (block & 63u);
    if (word >= allocated_words || (allocated_bits[word] & bit) == 0) {
      break;
    }
    const u64 block_end = (block + 1u) << granularity_log2;
    pos = std::min(clamped_end, block_end);
  }
  c.end = pos;
  c.clipped = end - pos;
  return c;
}

// Plans Vulkan scaled resolve copies for a set of merged unscaled guest ranges against the single
// Vulkan scaled_resolve_buffer_. When `start_ranges` is non-null, verifies each range is covered
// by `start_ranges` and computes `start_packed_offset`.
inline bool PlanVulkanScaledCopies(const std::vector<::rex::gpu::unlocked::MergedRange>& ranges,
                                   const std::vector<::rex::gpu::unlocked::MergedRange>* start_ranges,
                                   u32 area, u64 buffer_size, bool sparse, u32 granularity_log2,
                                   const u64* allocated_bits, size_t allocated_words,
                                   std::vector<VulkanScaledCopy>& out_copies, u64& out_clipped) {
  out_copies.clear();
  out_clipped = 0;
  if (ranges.empty()) {
    return true;
  }
  if (area <= 1 || buffer_size == 0) {
    return false;
  }
  for (const auto& m : ranges) {
    const auto span = ::rex::gpu::unlocked::ScaledSpan(m.address, m.length, area);
    const auto c = ClipVulkanScaledSpan(span.begin, span.end, buffer_size, sparse, granularity_log2,
                                        allocated_bits, allocated_words);
    out_clipped += c.clipped;
    u64 start_base = 0;
    if (start_ranges) {
      start_base = ::rex::gpu::unlocked::ScaledStartOffsetFor(*start_ranges, m.address, m.length,
                                                              area);
      if (start_base == ::rex::gpu::unlocked::kNotCovered) {
        out_copies.clear();
        return false;
      }
    }
    if (c.end > c.begin) {
      VulkanScaledCopy copy{};
      copy.scaled_offset = c.begin;
      copy.length = c.end - c.begin;
      copy.packed_offset = static_cast<u64>(area) * m.offset;
      copy.start_packed_offset = start_base;
      out_copies.push_back(copy);
    }
  }
  return true;
}

inline constexpr u32 kMilestone1MaxExtraPasses = 1;
inline constexpr u32 kMaxExtraPassesWithTimestamps = ::rex::gpu::unlocked::kMaxExtraPasses;
inline constexpr u32 kMaxExtraPassesWithoutTimestamps = 1;

// Backend cap on extra predicted passes per 60 Hz tick: full multi-pass (3 -> 240 FPS / Unlocked)
// when GPU timestamps drive BudgetGuard, or capped at 1 (120 FPS + LateWindow fallback) when the
// driver does not expose valid GPU timestamps.
constexpr u32 BackendMaxExtraPasses(bool gpu_time_enabled) {
  return gpu_time_enabled ? kMaxExtraPassesWithTimestamps : kMaxExtraPassesWithoutTimestamps;
}

// Prediction fraction t_k for pass `pass_idx` (0 .. extra_count - 1) of `extra_count` passes:
// single pass honors `single_t` (DOA4_UF_T, default 0.5); multi-pass uses (k + 1) / (extra + 1).
constexpr f32 PassFraction(u32 pass_idx, u32 extra_count, f32 single_t) {
  const u32 n = extra_count == 0 ? 1u : extra_count;
  return n == 1u ? single_t : static_cast<f32>(pass_idx + 1u) / static_cast<f32>(n + 1u);
}

// True iff the Vulkan device and graphics+compute queue family support valid GPU timestamps.
constexpr bool HasValidVulkanTimestamps(bool timestamp_compute_and_graphics,
                                        u32 timestamp_valid_bits, f32 timestamp_period_ns) {
  return timestamp_compute_and_graphics && timestamp_valid_bits > 0 &&
         timestamp_period_ns > 0.0f && timestamp_period_ns < 1e12f;
}

// Converts VkPhysicalDeviceLimits::timestampPeriod (ns/tick) to milliseconds per GPU tick.
constexpr f64 VulkanTimestampPeriodMs(f32 timestamp_period_ns) {
  return (timestamp_period_ns > 0.0f && timestamp_period_ns < 1e12f)
             ? static_cast<f64>(timestamp_period_ns) * 1e-6
             : 0.0;
}

// Converts VkPhysicalDeviceLimits::timestampPeriod (ns/tick) to approximate Hz (>= 1 when valid,
// 0 when invalid) for Calibration::gpu_freq (avoiding division by zero in gpu_time.h::ToStamp).
constexpr u64 VulkanTimestampFrequencyHz(f32 timestamp_period_ns) {
  if (!(timestamp_period_ns > 0.0f && timestamp_period_ns < 1e12f)) {
    return 0;
  }
  const f64 hz = 1e9 / static_cast<f64>(timestamp_period_ns);
  if (!(hz >= 1.0)) {
    return 1;
  }
  if (hz >= 1e18) {
    return static_cast<u64>(1000000000000000000ull);
  }
  return static_cast<u64>(hz + 0.5);
}

// Masks raw Vulkan timestamp counter values to `valid_bits` and unwraps a single narrow counter
// wraparound when `valid_bits < 64`. Returns true iff `out_end >= out_begin`.
constexpr bool NormalizeVulkanTimestampPair(u64 raw_begin, u64 raw_end, u32 valid_bits,
                                            u64& out_begin, u64& out_end) {
  if (valid_bits == 0) {
    out_begin = 1;
    out_end = 0;
    return false;
  }
  if (valid_bits >= 64) {
    out_begin = raw_begin;
    out_end = raw_end;
    return out_end >= out_begin;
  }
  const u64 modulus = u64{1} << valid_bits;
  const u64 mask = modulus - 1u;
  const u64 b = raw_begin & mask;
  const u64 e = raw_end & mask;
  if (e >= b) {
    out_begin = b;
    out_end = e;
    return true;
  }
  // Unwrap a single counter wrap when the wrapped forward delta is strictly less than half the
  // counter range.
  const u64 wrapped_delta = (modulus - b) + e;
  if (wrapped_delta < (modulus >> 1)) {
    out_begin = b;
    out_end = b + wrapped_delta;
    return true;
  }
  out_begin = b;
  out_end = e;
  return false;
}

// Selects extra predicted passes for a tick using BudgetGuard (when GPU timestamps are active)
// or LateWindow fallback (when GPU timestamps are unavailable), clamped to `milestone_cap`.
constexpr u32 ChooseAllowedExtraPasses(bool have_gpu_time, u32 target_extra, u32 guard_allowed,
                                       bool late_window_allowed, u32 milestone_cap) {
  if (target_extra == 0 || milestone_cap == 0) {
    return 0;
  }
  const u32 raw = have_gpu_time ? guard_allowed : (late_window_allowed ? target_extra : 0u);
  const u32 within_target = raw < target_extra ? raw : target_extra;
  return ::rex::gpu::unlocked::ClampExtraPasses(within_target, milestone_cap);
}

// Returns true iff a queued predicted present's dimensions still match the allocated predicted
// output images (false drops stale pending presents across resolution/resize changes).
constexpr bool PendingPresentMatchesOutput(u32 pending_w, u32 pending_h, u32 pred_out_w,
                                           u32 pred_out_h) {
  return pending_w > 0 && pending_h > 0 && pending_w == pred_out_w && pending_h == pred_out_h;
}

// Computes the bounded WaitForRegisterWake sleep slice in milliseconds (>= 1 ms while time
// remains before `timeout_end_qpc`, or 0 once `now_qpc >= timeout_end_qpc`).
constexpr i64 ComputeWaitSliceMs(i64 now_qpc, i64 target_qpc, i64 timeout_end_qpc, i64 qpc_freq) {
  if (qpc_freq <= 0 || now_qpc >= timeout_end_qpc) {
    return 0;
  }
  const i64 rem_qpc = timeout_end_qpc - now_qpc;
  const i64 rem_ms = std::max<i64>(1, (rem_qpc * 1000 + qpc_freq - 1) / qpc_freq);
  if (now_qpc >= target_qpc) {
    return 1;
  }
  const i64 wake_at = target_qpc < timeout_end_qpc ? target_qpc : timeout_end_qpc;
  const i64 delta_qpc = wake_at - now_qpc;
  const i64 delta_ms = std::max<i64>(1, (delta_qpc * 1000) / qpc_freq);
  return std::min<i64>(rem_ms, delta_ms);
}

}  // namespace detail

struct PassState {
  u32 swap = UINT32_MAX;
  bool valid = false;
  ::rex::gpu::unlocked::PassBlock block = ::rex::gpu::unlocked::PassBlock::kNone;

  std::vector<::rex::gpu::unlocked::MergedRange> shm_ranges;
  u64 shm_bytes = 0;

  std::vector<detail::VulkanScaledCopy> scaled_copies;
  u64 scaled_bytes = 0;

  struct TexEntry {
    VkImage image = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent3D extent{0, 0, 0};
    u32 mip_level = 0;
    u32 array_layer = 0;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageLayout start_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout end_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkPipelineStageFlags end_stage_mask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkAccessFlags end_access_mask = 0;
    u64 end_buf_offset = 0;
    u64 start_buf_offset = 0;
    u64 bytes = 0;
    bool needs_start_rewind = false;
    bool skip_contents = false;
  };
  std::vector<TexEntry> textures;
  u64 tex_bytes = 0;
  bool any_tex_rewind = false;

  struct RtEntry {
    VkImage image = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{0, 0};
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageLayout start_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout end_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkPipelineStageFlags end_stage_mask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkAccessFlags end_access_mask = 0;
    u32 copy_y = 0;
    u32 copy_height = 0;
    size_t staging_idx = SIZE_MAX;
    VkImageLayout prev_staging_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  };
  std::vector<RtEntry> rts;

  bool save_edram = false;
  VkBuffer edram_buffer = VK_NULL_HANDLE;
  u64 edram_bytes = 0;
  VkPipelineStageFlags edram_end_stage_mask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  VkAccessFlags edram_end_access_mask = 0;

  void Clear() {
    swap = UINT32_MAX;
    valid = false;
    block = ::rex::gpu::unlocked::PassBlock::kNone;
    shm_ranges.clear();
    shm_bytes = 0;
    scaled_copies.clear();
    scaled_bytes = 0;
    textures.clear();
    tex_bytes = 0;
    any_tex_rewind = false;
    rts.clear();
    save_edram = false;
    edram_buffer = VK_NULL_HANDLE;
    edram_bytes = 0;
    edram_end_stage_mask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    edram_end_access_mask = 0;
  }
};

StandDown PreparePredictedConstantsMultiPass(VulkanCommandProcessor& cp, u32 swap, u32 extra_count,
                                             float single_t, std::vector<PatchedBind>& out_binds,
                                             u64& out_pass_stride);
bool PreparePredictedConstants(VulkanCommandProcessor& cp, float t,
                               std::vector<PatchedBind>& out_binds);
void ReplayTickDrawsForPass(VulkanCommandProcessor& cp, VkCommandBuffer cmd,
                            const std::vector<PatchedBind>& binds, u64 pass_byte_offset);
void ReplayTickDraws(VulkanCommandProcessor& cp, VkCommandBuffer cmd,
                     const std::vector<PatchedBind>& binds);

bool TakeStartSave(VulkanCommandProcessor& cp, VkCommandBuffer cmd);
bool RecordPrePassSaveAndRewind(VulkanCommandProcessor& cp, VkCommandBuffer cmd, bool is_first_pass,
                                PassState& ps);
void RecordPostPassRestore(VulkanCommandProcessor& cp, VkCommandBuffer cmd, const PassState& ps);
bool RecordSwapTail(VulkanCommandProcessor& cp, VkCommandBuffer cmd, u32 slot,
                    const SwapInputs& swap_inputs);
void WaitPassFencesAndReset(VulkanCommandProcessor& cp);

}  // namespace unlocked
}  // namespace rex::gpu::vulkan
