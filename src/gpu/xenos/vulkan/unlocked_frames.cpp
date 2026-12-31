// Unlocked frame rate for the Vulkan Xenos backend:
// - Task 3: lifecycle, rate latch, shutdown writer, and zero-cost 60 FPS hook surface.
// - Task 4: per-tick deferred stream capture, draw pairing & transform prediction, persistently
//   mapped predicted vertex UBO buffer (`pred_const_buf_`), cached patched constants descriptor
//   pool, and `ReplayTickDraws` command replay.
// - Task 5: state save/rewind/restore (shared memory, scaled resolve, host RTs via staging
//   VkImages / EDRAM buffer, textures & layouts), HoldMachine reclaim guards, and drain/reset
//   fence safety.
// - Task 6: swap-tail apply-gamma/FXAA into unit-owned pred_output_images_[3], MakePredicted
//   orchestration, cross-platform WaitForRegisterWake pacing & RefreshPredictedGuestOutput copy,
//   and VkQueryPool GPU timing into Ledger + BudgetGuard with LateWindow fallback.
// - Task 7: Milestone 2 full multi-pass parity (120 / 240 / Unlocked; extra = 1..3 when GPU
//   timestamps are available, capped cleanly at 1 with LateWindow fallback when unavailable),
//   per-slot command buffer recording & submission with post-pass recovery on mid-batch failure,
//   and immediate timestamp harvest before fence reuse.

#include "gpu/xenos/vulkan/unlocked_frames.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rex/gpu/unlocked/budget_guard.h>
#include <rex/gpu/unlocked/const_copies.h>
#include <rex/gpu/unlocked/gpu_time.h>
#include <rex/gpu/unlocked/mode.h>
#include <rex/gpu/unlocked/pacing.h>
#include <rex/gpu/unlocked/pairing.h>
#include <rex/gpu/unlocked/pass_rules.h>
#include <rex/gpu/unlocked/predict_math.h>
#include <rex/gpu/unlocked/reclaim.h>
#include <rex/gpu/unlocked/scene.h>
#include <rex/logging/log_category.h>
#include <rex/platform/sync.h>
#include "gpu/xenos/host/vulkan/vulkan_objects.h"
#include "gpu/xenos/host/vulkan/vulkan_presenter.h"
#include "gpu/xenos/vulkan/command_processor.h"
#include "gpu/xenos/vulkan/deferred_command_buffer.h"
#include "gpu/xenos/vulkan/render_target_cache.h"
#include "gpu/xenos/vulkan/shader.h"
#include "gpu/xenos/vulkan/shared_memory.h"
#include "gpu/xenos/vulkan/texture_cache.h"

namespace rex::gpu::vulkan::unlocked {

namespace neutral = ::rex::gpu::unlocked;

namespace {

inline void CountHook() { neutral::g_hooks.fetch_add(1, std::memory_order_relaxed); }
inline void CountAlloc() { neutral::g_allocations.fetch_add(1, std::memory_order_relaxed); }

template <typename V>
inline void Grew(const V& v, size_t capacity_before) {
  if (v.capacity() != capacity_before) {
    CountAlloc();
  }
}

}  // namespace

struct CpAccess {
  static i32 UnlockedFrameRate(const VulkanCommandProcessor& cp) {
    return cp.graphics_system_ ? cp.graphics_system_->GetUnlockedFrameRate() : 60;
  }
  static f64 UnlockedDamp(const VulkanCommandProcessor& cp) {
    return cp.graphics_system_ ? cp.graphics_system_->GetUnlockedDamp() : 1.0;
  }
  static const gpu::vulkan::VulkanDevice* Device(const VulkanCommandProcessor& cp) {
    return cp.GetVulkanDevice();
  }
  static VkDescriptorSetLayout ConstantsDescriptorSetLayout(const VulkanCommandProcessor& cp) {
    return cp.descriptor_set_layout_constants_;
  }
  static u64 FrameCurrent(const VulkanCommandProcessor& cp) { return cp.frame_current_; }
  static const u32* Regs(const VulkanCommandProcessor& cp) {
    return cp.register_file_ ? cp.register_file_->values : nullptr;
  }
  static VkPipelineStageFlags GuestShaderStages(const VulkanCommandProcessor& cp) {
    return cp.guest_shader_pipeline_stages_
               ? cp.guest_shader_pipeline_stages_
               : (VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
  }
  static VulkanSharedMemory* Shm(const VulkanCommandProcessor& cp) {
    return cp.shared_memory_.get();
  }
  static VulkanRenderTargetCache* Rtc(const VulkanCommandProcessor& cp) {
    return cp.render_target_cache_.get();
  }
  static VulkanTextureCache* Tc(const VulkanCommandProcessor& cp) {
    return cp.texture_cache_.get();
  }
  static void Scale(const VulkanCommandProcessor& cp, u32& x, u32& y) {
    x = cp.texture_cache_ ? cp.texture_cache_->GetDrawResolutionScaleX() : 1;
    y = cp.texture_cache_ ? cp.texture_cache_->GetDrawResolutionScaleY() : 1;
  }
  static void ReadbackSet(const VulkanCommandProcessor& cp, std::vector<VkBuffer>& out) {
    out.clear();
    auto add = [&](VkBuffer b) {
      if (b == VK_NULL_HANDLE) return;
      const size_t cap = out.capacity();
      out.push_back(b);
      Grew(out, cap);
    };
    for (const auto& kv : cp.readback_buffers_) {
      add(kv.second.buffers[0]);
      add(kv.second.buffers[1]);
    }
    for (const auto& kv : cp.memexport_readback_buffers_) {
      add(kv.second.buffers[0]);
      add(kv.second.buffers[1]);
    }
    add(cp.occlusion_query_readback_buffer_);
  }
  static void NotifyPredictedPresent(VulkanCommandProcessor& cp) {
    if (cp.graphics_system_) {
      cp.graphics_system_->NotifyPredictedPresent();
    }
  }
  static void OnHostGPULoss(VulkanCommandProcessor& cp) {
    if (!cp.device_lost_) {
      cp.device_lost_ = true;
      if (cp.graphics_system_) {
        cp.graphics_system_->OnHostGPULossFromAnyThread(true);
      }
    }
  }
  static VkDescriptorSetLayout SwapLayoutSampledImage(const VulkanCommandProcessor& cp) {
    return cp.swap_descriptor_set_layout_sampled_image_;
  }
  static VkDescriptorSetLayout SwapLayoutCombinedSampler(const VulkanCommandProcessor& cp) {
    return cp.swap_descriptor_set_layout_combined_image_sampler_;
  }
  static VkDescriptorSetLayout SwapLayoutStorageImage(const VulkanCommandProcessor& cp) {
    return cp.swap_descriptor_set_layout_storage_image_;
  }
  static VkSampler SwapSamplerLinearClamp(const VulkanCommandProcessor& cp) {
    return cp.swap_sampler_linear_clamp_;
  }
  static VkPipelineLayout SwapApplyGammaPipelineLayout(const VulkanCommandProcessor& cp) {
    return cp.swap_apply_gamma_pipeline_layout_;
  }
  static VkPipelineLayout SwapApplyGammaComputePipelineLayout(const VulkanCommandProcessor& cp) {
    return cp.swap_apply_gamma_compute_pipeline_layout_;
  }
  static VkPipelineLayout SwapFxaaPipelineLayout(const VulkanCommandProcessor& cp) {
    return cp.swap_fxaa_pipeline_layout_;
  }
  static VkRenderPass SwapApplyGammaRenderPass(const VulkanCommandProcessor& cp) {
    return cp.swap_apply_gamma_render_pass_;
  }
  static VkPipeline SelectSwapApplyGammaComputePipeline(const VulkanCommandProcessor& cp,
                                                        bool use_pwl, bool use_fxaa_luma,
                                                        bool rb_swap) {
    if (use_pwl) {
      if (use_fxaa_luma) {
        return rb_swap ? cp.swap_apply_gamma_compute_pwl_fxaa_luma_rb_swap_pipeline_
                       : cp.swap_apply_gamma_compute_pwl_fxaa_luma_pipeline_;
      }
      return rb_swap ? cp.swap_apply_gamma_compute_pwl_rb_swap_pipeline_
                     : cp.swap_apply_gamma_compute_pwl_pipeline_;
    }
    if (use_fxaa_luma) {
      return rb_swap ? cp.swap_apply_gamma_compute_256_entry_table_fxaa_luma_rb_swap_pipeline_
                     : cp.swap_apply_gamma_compute_256_entry_table_fxaa_luma_pipeline_;
    }
    return rb_swap ? cp.swap_apply_gamma_compute_256_entry_table_rb_swap_pipeline_
                   : cp.swap_apply_gamma_compute_256_entry_table_pipeline_;
  }
  static VkPipeline SelectSwapApplyGammaGraphicsPipeline(const VulkanCommandProcessor& cp,
                                                         bool use_pwl, bool rb_swap) {
    VkPipeline pipeline = use_pwl ? cp.swap_apply_gamma_pwl_pipeline_
                                  : cp.swap_apply_gamma_256_entry_table_pipeline_;
    if (rb_swap) {
      VkPipeline rb_pipeline = use_pwl ? cp.swap_apply_gamma_pwl_rb_swap_pipeline_
                                       : cp.swap_apply_gamma_256_entry_table_rb_swap_pipeline_;
      if (rb_pipeline != VK_NULL_HANDLE) {
        pipeline = rb_pipeline;
      }
    }
    return pipeline;
  }
  static VkPipeline SwapFxaaPipeline(const VulkanCommandProcessor& cp, bool extreme) {
    return extreme ? cp.swap_fxaa_extreme_pipeline_ : cp.swap_fxaa_pipeline_;
  }
};

struct LiveRtInfo {
  VkImage image = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent2D extent{0, 0};
  VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
  VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
  VkImageLayout current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkPipelineStageFlags current_stage_mask = 0;
  VkAccessFlags current_access_mask = 0;
  bool is_depth = false;
  bool owns_edram = false;
  bool have_band = false;
  u32 owned_top = 0;
  u32 owned_bottom = 0;
};

struct RtcAccess {
  static bool IsHostRenderTargetsPath(const VulkanRenderTargetCache& rtc) {
    return rtc.GetPath() == RenderTargetCache::Path::kHostRenderTargets;
  }

  static void EdramInfo(const VulkanRenderTargetCache& rtc, VkBuffer& buffer_out, u64& bytes_out,
                        VkPipelineStageFlags& stage_out, VkAccessFlags& access_out) {
    buffer_out = rtc.edram_buffer_;
    bytes_out = buffer_out != VK_NULL_HANDLE
                    ? (static_cast<u64>(xenos::kEDRAMSizeBytes) * rtc.GetDrawResolutionScaleX() *
                       rtc.GetDrawResolutionScaleY())
                    : 0;
    VulkanRenderTargetCache::GetEDRAMBufferUsageMasks(rtc.edram_buffer_usage_, stage_out,
                                                      access_out);
  }

  static void LiveRts(const VulkanRenderTargetCache& rtc, std::vector<LiveRtInfo>& out) {
    out.clear();
    const RenderTargetCache& base = rtc;
    const bool check_u24 = rtc.IsHostDepthEncodingDifferent(xenos::DepthRenderTargetFormat::kD24S8);
    const bool check_f24 =
        rtc.IsHostDepthEncodingDifferent(xenos::DepthRenderTargetFormat::kD24FS8);
    for (const auto& entry : base.render_targets_) {
      if (!entry.second) continue;
      const auto& vrt =
          *static_cast<const VulkanRenderTargetCache::VulkanRenderTarget*>(entry.second.get());
      if (vrt.GetImage() == VK_NULL_HANDLE) continue;
      const auto key = vrt.GetKey();
      LiveRtInfo info{};
      info.image = vrt.GetImage();
      info.format = vrt.GetFormat();
      info.extent = vrt.GetExtent();
      info.samples = vrt.GetSamples();
      info.is_depth = key.is_depth != 0;
      info.aspect = info.is_depth ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                                  : VK_IMAGE_ASPECT_COLOR_BIT;
      info.current_layout = vrt.GetCurrentLayout();
      info.current_stage_mask = vrt.GetCurrentStageMask();
      info.current_access_mask = vrt.GetCurrentAccessMask();
      const u32 pitch_tiles = key.GetPitchTiles();
      const u32 tile_height_px =
          xenos::kEDRAMTileHeightSamples >> u32(key.msaa_samples >= xenos::MSAASamples::k2X);
      const u32 scale_y = base.GetKeyScaleY(key);
      for (const auto& ow : base.ownership_ranges_) {
        const auto& range = ow.second;
        if (range.render_target == key ||
            (check_u24 && range.host_depth_render_target_unorm24 == key) ||
            (check_f24 && range.host_depth_render_target_float24 == key)) {
          info.owns_edram = true;
          neutral::AccumulateOwnedRtBand(ow.first, range.end_tiles, key.base_tiles, pitch_tiles,
                                         tile_height_px, scale_y, info.extent.height,
                                         info.have_band, info.owned_top, info.owned_bottom);
        }
      }
      const size_t cap = out.capacity();
      out.push_back(info);
      Grew(out, cap);
    }
  }
};

struct TcAccess {
  static_assert(neutral::kMaxScaleAlongAxis == TextureCache::kMaxDrawResolutionScaleAlongAxis,
                "pass_rules.h kMaxScaleAlongAxis must match TextureCache");
  static_assert(neutral::kMaxOfferedScaleAlongAxis <= neutral::kMaxScaleAlongAxis,
                "offered unlocked scale cannot exceed texture cache max scale");

  static void ScaledResolveInfo(const VulkanTextureCache& tc, VkBuffer& buffer_out, u64& size_out,
                                bool& sparse_out, u32& granularity_log2_out,
                                const u64*& allocated_bits_out, size_t& allocated_words_out) {
    buffer_out = tc.scaled_resolve_buffer_;
    size_out = tc.scaled_resolve_buffer_size_;
    sparse_out = tc.scaled_resolve_buffer_sparse_;
    granularity_log2_out = tc.scaled_resolve_sparse_granularity_log2_;
    allocated_bits_out = tc.scaled_resolve_sparse_allocated_.empty()
                             ? nullptr
                             : tc.scaled_resolve_sparse_allocated_.data();
    allocated_words_out = tc.scaled_resolve_sparse_allocated_.size();
  }

  static bool FindTextureUsage(const VulkanTextureCache& tc, VkImage image,
                               VkImageLayout& layout_out, VkPipelineStageFlags& stage_out,
                               VkAccessFlags& access_out, bool& is_swap_sampled_out,
                               bool& is_guest_sampled_out) {
    if (image == VK_NULL_HANDLE) return false;
    const TextureCache& base = tc;
    auto check_tex = [&](const VulkanTextureCache::VulkanTexture* vt) -> bool {
      if (!vt || vt->GetImage() != image) return false;
      const auto usage = vt->GetUsage();
      tc.GetTextureUsageMasks(usage, stage_out, access_out, layout_out);
      is_swap_sampled_out = usage == VulkanTextureCache::VulkanTexture::Usage::kSwapSampled;
      is_guest_sampled_out = usage == VulkanTextureCache::VulkanTexture::Usage::kGuestShaderSampled;
      return true;
    };
    for (const auto& entry : base.textures_) {
      if (!entry.second) continue;
      const auto* vt = static_cast<const VulkanTextureCache::VulkanTexture*>(entry.second.get());
      if (check_tex(vt)) return true;
      if (check_tex(vt->GetTexture3DAs2D())) return true;
    }
    return false;
  }
};

namespace {

constexpr VkDeviceSize kMaxFloatConstantsSize = sizeof(f32) * 4 * 256;
constexpr VkDeviceSize kBoolLoopConstantsSize = sizeof(u32) * (8 + 32);
constexpr VkDeviceSize kFetchConstantsSize = sizeof(u32) * 6 * 32;
constexpr VkDeviceSize kConstantBufferRanges[SPIRVShaderTranslator::kConstantBufferCount] = {
    sizeof(SPIRVShaderTranslator::SystemConstants),
    kMaxFloatConstantsSize,
    kMaxFloatConstantsSize,
    kBoolLoopConstantsSize,
    kFetchConstantsSize,
};

constexpr u32 kCaptureSlots = 3;
constexpr size_t kCaptureReserve = 4096;
constexpr size_t kShaderCacheSize = 64;
constexpr u32 kPatchedConstPoolChunkSets = 64;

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
  bool force_scene_on = false;
};

bool ParseForceSceneOn() {
  if (!Instrumented()) return false;
#if defined(_MSC_VER)
  char buf[64] = {};
  size_t required = 0;
  if (getenv_s(&required, buf, sizeof(buf), "DOA4_UF_FORCE") != 0 || required == 0 || !buf[0]) {
    return false;
  }
  return std::strcmp(buf, "scene_on") == 0;
#else
  const char* v = std::getenv("DOA4_UF_FORCE");
  return v && std::strcmp(v, "scene_on") == 0;
#endif
}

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
      l.force_scene_on = ParseForceSceneOn();
    }
    return l;
  }();
  return latch;
}

// ---- Per-tick capture & prediction structures (allocated only when Enabled()) ----

struct Counts {
  u64 fight_ticks = 0;
  u64 before_from = 0;
  u64 made = 0;
  u64 presented = 0;
  u64 late = 0;
  u64 dropped = 0;
  u64 longest_gap = 0;
  u64 kept = 0;
  u64 hold_waits = 0;
  u64 wait_failed = 0;
  u64 reclaim_deferred = 0;
  u64 sampler_reuse = 0;
  u64 held_in_tick = 0;
  u64 standdown[neutral::kStandDownCount] = {};
};

struct PredCounts {
  u64 ticks = 0;
  u64 paired = 0;
  u64 redirected = 0;
  u64 conflict = 0;
  u64 unpaired = 0;
  u64 no_block = 0;
  u64 no_rows = 0;
  u64 noprevtick = 0;
};

struct KeptSubmission {
  std::vector<uintmax_t> stream;
  std::vector<DeferredCommandBuffer::SegmentCopy> segment_copies;
  std::vector<VkBuffer> readback;
  bool is_swap = false;
};

struct DrawNote {
  VkBuffer vc_buffer = VK_NULL_HANDLE;
  VkDeviceSize vc_offset = 0;
  size_t vc_size = 0;
  size_t vc_cpu_offset = SIZE_MAX;
  u64 vconst_id = 0;
  bool block = false;
  u32 list = 0;
};

struct ConstantsBindRec {
  u32 sub_idx = 0;
  size_t cmd_elem_offset = 0;
  u64 vconst_id = 0;
  std::array<VkBuffer, SPIRVShaderTranslator::kConstantBufferCount> key_buffers{};
};

struct DrawCap {
  neutral::DrawKey key = {};
  f32 regs[neutral::kPredFloatCount] = {};
  u32 used = 0;
  u32 packed[neutral::kPredRegCount] = {};
};

struct CaptureSlot {
  u32 swap = UINT32_MAX;
  std::vector<DrawCap> draws;
  bool cam_computed = false;
  bool have_cam = false;
  f32 cam[16] = {};
};

struct ShaderCacheEntry {
  const VulkanShader* ptr = nullptr;
  u64 hash = 0;
  u32 used = 0;
  u32 raw_packed[neutral::kPredRegCount] = {};
};

struct RtUseRec {
  VkImage image = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent2D extent{0, 0};
  VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
  VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
  VkImageLayout start_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout end_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  u8 first_use = 0;  // 0 untouched, 1 full-width clear first, 2 used before clear
  u32 clear_min_row = 0;
  u32 clear_max_row = 0;
};

struct TexImageFirstState {
  VkImage image = VK_NULL_HANDLE;
  VkImageLayout start_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  bool start_was_guest_sampled = true;
};

struct TexUploadRec {
  VkImage image = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent3D extent{0, 0, 0};
  u32 mip_level = 0;
  u32 array_layer = 0;
  VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
  VkImageLayout start_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout end_layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct StartTexRec {
  VkImage image = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent3D extent{0, 0, 0};
  u32 mip_level = 0;
  u32 array_layer = 0;
  VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkPipelineStageFlags stage_mask = 0;
  VkAccessFlags access_mask = 0;
  u64 start_offset = 0;
  u64 bytes = 0;
};

struct KeptTick {
  u32 swap = 0;
  u64 first_frame = 0;
  u32 lists = 0;
  std::vector<KeptSubmission> submissions;
  std::vector<DrawNote> draws;
  std::vector<u8> vc_cpu_buf;
  std::vector<ConstantsBindRec> const_binds;
  std::vector<VkBuffer> released_readback;
  std::vector<neutral::GuestRange> ranges;
  std::vector<neutral::GuestRange> scaled_ranges;
  std::vector<RtUseRec> rt_uses;
  std::vector<TexImageFirstState> tex_image_states;
  std::vector<TexUploadRec> tex_uploads;
  bool edram_modified = false;
  bool cache_clear = false;
  bool pool_reset = false;
  bool readback_destroyed = false;
  bool texture_destroyed = false;
  bool rt_destroyed = false;
  bool swap_tail_set = false;
  u32 swap_tail_list = 0;
  size_t swap_tail_elements = 0;
};

struct CopyMapEntry {
  u64 vconst_id = 0;
  u64 dst = 0;
  u32 def_draw = 0;
};

struct PatchedConstSetKey {
  std::array<VkBuffer, SPIRVShaderTranslator::kConstantBufferCount> buffers{};

  bool operator==(const PatchedConstSetKey& other) const { return buffers == other.buffers; }

  struct Hasher {
    size_t operator()(const PatchedConstSetKey& key) const noexcept {
      u64 h = 14695981039346656037ull;
      for (VkBuffer b : key.buffers) {
        u64 raw = 0;
        std::memcpy(&raw, &b, sizeof(b));
        h ^= raw;
        h *= 1099511628211ull;
      }
      return static_cast<size_t>(h);
    }
  };
};

struct PredConstBuffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  u32 memory_type = UINT32_MAX;
  VkDeviceSize memory_size = 0;
  VkDeviceSize size = 0;
  u8* mapped = nullptr;

  void Destroy(const gpu::vulkan::VulkanDevice* vulkan_device) {
    if (!vulkan_device) {
      buffer = VK_NULL_HANDLE;
      memory = VK_NULL_HANDLE;
      memory_type = UINT32_MAX;
      memory_size = 0;
      size = 0;
      mapped = nullptr;
      return;
    }
    const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
    const VkDevice device = vulkan_device->GetDevice();
    if (mapped && memory != VK_NULL_HANDLE) {
      dfn.vkUnmapMemory(device, memory);
    }
    mapped = nullptr;
    gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyBuffer, device, buffer);
    gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkFreeMemory, device, memory);
    memory_type = UINT32_MAX;
    memory_size = 0;
    size = 0;
  }

  bool Ensure(const gpu::vulkan::VulkanDevice* vulkan_device, VkDeviceSize needed_bytes,
              bool& out_reallocated) {
    out_reallocated = false;
    if (needed_bytes == 0 || (buffer != VK_NULL_HANDLE && size >= needed_bytes)) {
      return true;
    }
    if (!vulkan_device) {
      return false;
    }
    const u64 new_size = neutral::GrowBufferBytes(size, needed_bytes);
    Destroy(vulkan_device);
    out_reallocated = true;

    VkBuffer new_buf = VK_NULL_HANDLE;
    VkDeviceMemory new_mem = VK_NULL_HANDLE;
    u32 new_mem_type = UINT32_MAX;
    VkDeviceSize new_mem_size = 0;
    if (!gpu::vulkan::objects::CreateDedicatedAllocationBuffer(
            vulkan_device, new_size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            gpu::vulkan::objects::MemoryPurpose::kUpload, new_buf, new_mem, &new_mem_type,
            &new_mem_size)) {
      return false;
    }
    const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
    const VkDevice device = vulkan_device->GetDevice();
    void* mapped_ptr = nullptr;
    if (dfn.vkMapMemory(device, new_mem, 0, VK_WHOLE_SIZE, 0, &mapped_ptr) != VK_SUCCESS ||
        !mapped_ptr) {
      dfn.vkDestroyBuffer(device, new_buf, nullptr);
      dfn.vkFreeMemory(device, new_mem, nullptr);
      return false;
    }
    CountAlloc();
    buffer = new_buf;
    memory = new_mem;
    memory_type = new_mem_type;
    memory_size = new_mem_size;
    size = new_size;
    mapped = static_cast<u8*>(mapped_ptr);
    return true;
  }
};

struct RetiredBuffer {
  u64 submission = 0;
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
};

struct DeviceBuffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize size = 0;

  void Destroy(const gpu::vulkan::VulkanDevice* vulkan_device) {
    if (!vulkan_device) {
      buffer = VK_NULL_HANDLE;
      memory = VK_NULL_HANDLE;
      size = 0;
      return;
    }
    const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
    const VkDevice device = vulkan_device->GetDevice();
    gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyBuffer, device, buffer);
    gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkFreeMemory, device, memory);
    size = 0;
  }

  // Grows the buffer geometrically; when `retired_out` is non-null, any previously allocated
  // buffer/memory is deferred for retirement at `retire_submission` rather than destroyed
  // synchronously while real or predicted command buffers may still reference it.
  bool Ensure(const gpu::vulkan::VulkanDevice* vulkan_device, VkDeviceSize needed_bytes,
              std::vector<RetiredBuffer>* retired_out = nullptr, u64 retire_submission = 0) {
    if (needed_bytes == 0 || (buffer != VK_NULL_HANDLE && size >= needed_bytes)) {
      return true;
    }
    if (!vulkan_device) {
      return false;
    }
    const u64 new_size = neutral::GrowBufferBytes(size, needed_bytes);
    VkBuffer new_buf = VK_NULL_HANDLE;
    VkDeviceMemory new_mem = VK_NULL_HANDLE;
    if (!gpu::vulkan::objects::CreateDedicatedAllocationBuffer(
            vulkan_device, new_size,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            gpu::vulkan::objects::MemoryPurpose::kDeviceLocal, new_buf, new_mem)) {
      return false;
    }
    if (buffer != VK_NULL_HANDLE || memory != VK_NULL_HANDLE) {
      if (retired_out) {
        const size_t cap = retired_out->capacity();
        retired_out->push_back(RetiredBuffer{retire_submission, buffer, memory});
        Grew(*retired_out, cap);
      } else {
        Destroy(vulkan_device);
      }
    }
    CountAlloc();
    buffer = new_buf;
    memory = new_mem;
    size = new_size;
    return true;
  }
};

struct StagingRtImage {
  VkImage rt_image = VK_NULL_HANDLE;
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent2D extent{0, 0};
  VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
  VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  bool in_use = false;
};

struct PredOutputImage {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkFramebuffer framebuffer = VK_NULL_HANDLE;
  bool ever_written = false;
};

struct PassObjects {
  const gpu::vulkan::VulkanDevice* vulkan_device = nullptr;
  PredConstBuffer pred_const_buf;
  std::vector<VkDescriptorPool> patched_const_pools;
  u32 patched_const_pool_remaining = 0;
  std::unordered_map<PatchedConstSetKey, VkDescriptorSet, PatchedConstSetKey::Hasher>
      patched_const_sets;

  DeviceBuffer start_resolve_buf;
  DeviceBuffer end_resolve_buf;
  DeviceBuffer start_scaled_buf;
  DeviceBuffer end_scaled_buf;
  DeviceBuffer start_tex_buf;
  DeviceBuffer end_tex_buf;
  DeviceBuffer end_edram_buf;
  std::vector<RetiredBuffer> retired_buffers;

  std::vector<StagingRtImage> staging_rt_images;

  std::array<PredOutputImage, neutral::kMaxExtraPasses> pred_output_images{};
  u32 pred_out_width = 0;
  u32 pred_out_height = 0;

  VkImage pred_fxaa_image = VK_NULL_HANDLE;
  VkDeviceMemory pred_fxaa_memory = VK_NULL_HANDLE;
  VkImageView pred_fxaa_view = VK_NULL_HANDLE;
  u32 pred_fxaa_width = 0;
  u32 pred_fxaa_height = 0;
  bool pred_fxaa_ever_written = false;

  VkDescriptorPool pred_swap_desc_pool = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, neutral::kMaxExtraPasses> pred_swap_source_sets{};
  std::array<VkDescriptorSet, neutral::kMaxExtraPasses> pred_gamma_dst_sets{};
  VkDescriptorSet pred_fxaa_dst_storage_set = VK_NULL_HANDLE;
  VkDescriptorSet pred_fxaa_src_set = VK_NULL_HANDLE;

  std::array<VkCommandPool, neutral::kMaxExtraPasses> pass_cmd_pools{};
  std::array<VkCommandBuffer, neutral::kMaxExtraPasses> pass_cmds{};
  std::array<VkFence, neutral::kMaxExtraPasses> pass_fences{};
  std::array<bool, neutral::kMaxExtraPasses> pass_fence_in_flight{};

  VkCommandPool present_cmd_pool = VK_NULL_HANDLE;
  VkCommandBuffer present_cmd = VK_NULL_HANDLE;
  VkFence present_fence = VK_NULL_HANDLE;
  bool present_fence_in_flight = false;

  VkQueryPool gpu_query_pool = VK_NULL_HANDLE;

  bool EnsurePassFences(const gpu::vulkan::VulkanDevice* dev) {
    if (!dev) return false;
    vulkan_device = dev;
    const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
    const VkDevice device = dev->GetDevice();
    for (u32 i = 0; i < neutral::kMaxExtraPasses; ++i) {
      if (pass_fences[i] != VK_NULL_HANDLE) continue;
      VkFenceCreateInfo fci{};
      fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
      if (dfn.vkCreateFence(device, &fci, nullptr, &pass_fences[i]) != VK_SUCCESS) {
        return false;
      }
      CountAlloc();
      pass_fence_in_flight[i] = false;
    }
    return true;
  }

  bool EnsurePassCommands(const gpu::vulkan::VulkanDevice* dev) {
    if (!EnsurePassFences(dev)) return false;
    const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
    const VkDevice device = dev->GetDevice();
    const u32 qf = dev->GetQueueFamilyGraphicsCompute();
    for (u32 i = 0; i < neutral::kMaxExtraPasses; ++i) {
      if (pass_cmd_pools[i] != VK_NULL_HANDLE && pass_cmds[i] != VK_NULL_HANDLE) continue;
      VkCommandPoolCreateInfo pci{};
      pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
      pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
      pci.queueFamilyIndex = qf;
      if (dfn.vkCreateCommandPool(device, &pci, nullptr, &pass_cmd_pools[i]) != VK_SUCCESS) {
        return false;
      }
      CountAlloc();
      VkCommandBufferAllocateInfo ai{};
      ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
      ai.commandPool = pass_cmd_pools[i];
      ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      ai.commandBufferCount = 1;
      if (dfn.vkAllocateCommandBuffers(device, &ai, &pass_cmds[i]) != VK_SUCCESS) {
        gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyCommandPool, device,
                                                   pass_cmd_pools[i]);
        pass_cmds[i] = VK_NULL_HANDLE;
        return false;
      }
    }
    return true;
  }

  bool EnsurePresentObjects(const gpu::vulkan::VulkanDevice* dev) {
    if (!dev) return false;
    vulkan_device = dev;
    const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
    const VkDevice device = dev->GetDevice();
    if (present_fence == VK_NULL_HANDLE) {
      VkFenceCreateInfo fci{};
      fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
      if (dfn.vkCreateFence(device, &fci, nullptr, &present_fence) != VK_SUCCESS) {
        return false;
      }
      CountAlloc();
      present_fence_in_flight = false;
    }
    if (present_cmd_pool == VK_NULL_HANDLE || present_cmd == VK_NULL_HANDLE) {
      VkCommandPoolCreateInfo pci{};
      pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
      pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
      pci.queueFamilyIndex = dev->GetQueueFamilyGraphicsCompute();
      if (dfn.vkCreateCommandPool(device, &pci, nullptr, &present_cmd_pool) != VK_SUCCESS) {
        return false;
      }
      CountAlloc();
      VkCommandBufferAllocateInfo ai{};
      ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
      ai.commandPool = present_cmd_pool;
      ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      ai.commandBufferCount = 1;
      if (dfn.vkAllocateCommandBuffers(device, &ai, &present_cmd) != VK_SUCCESS) {
        gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyCommandPool, device,
                                                   present_cmd_pool);
        present_cmd = VK_NULL_HANDLE;
        return false;
      }
    }
    return true;
  }

  bool EnsurePredSwapDescriptors(const VulkanCommandProcessor& cp,
                                 const gpu::vulkan::VulkanDevice* dev) {
    if (pred_swap_desc_pool != VK_NULL_HANDLE) {
      return true;
    }
    if (!dev) return false;
    const VkDescriptorSetLayout layout_sampled = CpAccess::SwapLayoutSampledImage(cp);
    const VkDescriptorSetLayout layout_storage = CpAccess::SwapLayoutStorageImage(cp);
    const VkDescriptorSetLayout layout_combined = CpAccess::SwapLayoutCombinedSampler(cp);
    if (layout_sampled == VK_NULL_HANDLE || layout_storage == VK_NULL_HANDLE ||
        layout_combined == VK_NULL_HANDLE) {
      return false;
    }
    vulkan_device = dev;
    const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
    const VkDevice device = dev->GetDevice();

    VkDescriptorPoolSize pool_sizes[3]{};
    pool_sizes[0].type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    pool_sizes[0].descriptorCount = neutral::kMaxExtraPasses;
    pool_sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    pool_sizes[1].descriptorCount = neutral::kMaxExtraPasses + 1;
    pool_sizes[2].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    pool_sizes[2].descriptorCount = 1;

    VkDescriptorPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pci.maxSets = neutral::kMaxExtraPasses * 2 + 2;
    pci.poolSizeCount = 3;
    pci.pPoolSizes = pool_sizes;
    if (dfn.vkCreateDescriptorPool(device, &pci, nullptr, &pred_swap_desc_pool) != VK_SUCCESS) {
      return false;
    }
    CountAlloc();

    auto alloc_one = [&](VkDescriptorSetLayout layout, VkDescriptorSet& out_set) -> bool {
      VkDescriptorSetAllocateInfo ai{};
      ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
      ai.descriptorPool = pred_swap_desc_pool;
      ai.descriptorSetCount = 1;
      ai.pSetLayouts = &layout;
      return dfn.vkAllocateDescriptorSets(device, &ai, &out_set) == VK_SUCCESS &&
             out_set != VK_NULL_HANDLE;
    };
    for (u32 i = 0; i < neutral::kMaxExtraPasses; ++i) {
      if (!alloc_one(layout_sampled, pred_swap_source_sets[i]) ||
          !alloc_one(layout_storage, pred_gamma_dst_sets[i])) {
        DestroyPredSwapDescriptors(dev);
        return false;
      }
    }
    if (!alloc_one(layout_storage, pred_fxaa_dst_storage_set) ||
        !alloc_one(layout_combined, pred_fxaa_src_set)) {
      DestroyPredSwapDescriptors(dev);
      return false;
    }
    return true;
  }

  void DestroyPredSwapDescriptors(const gpu::vulkan::VulkanDevice* dev) {
    pred_swap_source_sets.fill(VK_NULL_HANDLE);
    pred_gamma_dst_sets.fill(VK_NULL_HANDLE);
    pred_fxaa_dst_storage_set = VK_NULL_HANDLE;
    pred_fxaa_src_set = VK_NULL_HANDLE;
    if (dev) {
      const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
      gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, dev->GetDevice(),
                                                 pred_swap_desc_pool);
    } else {
      pred_swap_desc_pool = VK_NULL_HANDLE;
    }
  }

  void DestroyPredFxaaImage(const gpu::vulkan::VulkanDevice* dev) {
    if (dev) {
      const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
      const VkDevice device = dev->GetDevice();
      gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyImageView, device, pred_fxaa_view);
      gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyImage, device, pred_fxaa_image);
      gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkFreeMemory, device, pred_fxaa_memory);
    } else {
      pred_fxaa_view = VK_NULL_HANDLE;
      pred_fxaa_image = VK_NULL_HANDLE;
      pred_fxaa_memory = VK_NULL_HANDLE;
    }
    pred_fxaa_width = 0;
    pred_fxaa_height = 0;
    pred_fxaa_ever_written = false;
  }

  void DestroyPredOutputImages(const gpu::vulkan::VulkanDevice* dev) {
    DestroyPredFxaaImage(dev);
    if (dev) {
      const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
      const VkDevice device = dev->GetDevice();
      for (PredOutputImage& out : pred_output_images) {
        gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyFramebuffer, device,
                                                   out.framebuffer);
        gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyImageView, device, out.view);
        gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyImage, device, out.image);
        gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkFreeMemory, device, out.memory);
        out.ever_written = false;
      }
    } else {
      for (PredOutputImage& out : pred_output_images) {
        out = PredOutputImage{};
      }
    }
    pred_out_width = 0;
    pred_out_height = 0;
  }

  // Caller MUST await pass_fences and present_fence and clear pending presents before calling when
  // dimensions change.
  bool EnsurePredOutputImages(const VulkanCommandProcessor& cp,
                              const gpu::vulkan::VulkanDevice* dev, u32 width, u32 height) {
    if (!dev || width == 0 || height == 0) return false;
    if (pred_out_width == width && pred_out_height == height &&
        pred_output_images[0].image != VK_NULL_HANDLE) {
      return true;
    }
    if (!EnsurePredSwapDescriptors(cp, dev)) {
      return false;
    }
    DestroyPredOutputImages(dev);
    vulkan_device = dev;
    const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
    const VkDevice device = dev->GetDevice();
    const VkRenderPass gamma_rp = CpAccess::SwapApplyGammaRenderPass(cp);

    std::array<VkDescriptorImageInfo, neutral::kMaxExtraPasses> dst_infos{};
    std::array<VkWriteDescriptorSet, neutral::kMaxExtraPasses> dst_writes{};

    for (u32 i = 0; i < neutral::kMaxExtraPasses; ++i) {
      PredOutputImage& out = pred_output_images[i];
      VkImageCreateInfo ici{};
      ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
      ici.imageType = VK_IMAGE_TYPE_2D;
      ici.format = gpu::vulkan::VulkanPresenter::kGuestOutputFormat;
      ici.extent = {width, height, 1};
      ici.mipLevels = 1;
      ici.arrayLayers = 1;
      ici.samples = VK_SAMPLE_COUNT_1_BIT;
      ici.tiling = VK_IMAGE_TILING_OPTIMAL;
      ici.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_STORAGE_BIT;
      ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      if (!gpu::vulkan::objects::CreateDedicatedAllocationImage(
              dev, ici, gpu::vulkan::objects::MemoryPurpose::kDeviceLocal, out.image,
              out.memory)) {
        DestroyPredOutputImages(dev);
        return false;
      }
      CountAlloc();

      VkImageViewCreateInfo vci{};
      vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
      vci.image = out.image;
      vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
      vci.format = gpu::vulkan::VulkanPresenter::kGuestOutputFormat;
      vci.components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                        VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
      vci.subresourceRange = gpu::vulkan::objects::BuildSubresourceRange();
      if (dfn.vkCreateImageView(device, &vci, nullptr, &out.view) != VK_SUCCESS) {
        DestroyPredOutputImages(dev);
        return false;
      }

      if (gamma_rp != VK_NULL_HANDLE) {
        VkFramebufferCreateInfo fbci{};
        fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass = gamma_rp;
        fbci.attachmentCount = 1;
        fbci.pAttachments = &out.view;
        fbci.width = width;
        fbci.height = height;
        fbci.layers = 1;
        if (dfn.vkCreateFramebuffer(device, &fbci, nullptr, &out.framebuffer) != VK_SUCCESS) {
          DestroyPredOutputImages(dev);
          return false;
        }
      }
      out.ever_written = false;

      dst_infos[i].sampler = VK_NULL_HANDLE;
      dst_infos[i].imageView = out.view;
      dst_infos[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
      dst_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      dst_writes[i].dstSet = pred_gamma_dst_sets[i];
      dst_writes[i].dstBinding = 0;
      dst_writes[i].dstArrayElement = 0;
      dst_writes[i].descriptorCount = 1;
      dst_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
      dst_writes[i].pImageInfo = &dst_infos[i];
    }

    dfn.vkUpdateDescriptorSets(device, static_cast<u32>(dst_writes.size()), dst_writes.data(), 0,
                               nullptr);
    pred_out_width = width;
    pred_out_height = height;
    return true;
  }

  // Caller MUST ensure no predicted pass is in flight before calling when dimensions change.
  bool EnsurePredFxaaImage(const VulkanCommandProcessor& cp, const gpu::vulkan::VulkanDevice* dev,
                           u32 width, u32 height) {
    if (!dev || width == 0 || height == 0) return false;
    if (pred_fxaa_image != VK_NULL_HANDLE && pred_fxaa_width == width &&
        pred_fxaa_height == height) {
      return true;
    }
    if (!EnsurePredSwapDescriptors(cp, dev)) return false;
    const VkSampler sampler = CpAccess::SwapSamplerLinearClamp(cp);
    if (sampler == VK_NULL_HANDLE) return false;

    DestroyPredFxaaImage(dev);
    vulkan_device = dev;
    const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
    const VkDevice device = dev->GetDevice();

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    ici.extent = {width, height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!gpu::vulkan::objects::CreateDedicatedAllocationImage(
            dev, ici, gpu::vulkan::objects::MemoryPurpose::kDeviceLocal, pred_fxaa_image,
            pred_fxaa_memory)) {
      DestroyPredFxaaImage(dev);
      return false;
    }
    CountAlloc();

    VkImageViewCreateInfo vci{};
    vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vci.image = pred_fxaa_image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    vci.components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                      VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
    vci.subresourceRange = gpu::vulkan::objects::BuildSubresourceRange();
    if (dfn.vkCreateImageView(device, &vci, nullptr, &pred_fxaa_view) != VK_SUCCESS) {
      DestroyPredFxaaImage(dev);
      return false;
    }

    VkDescriptorImageInfo storage_info{};
    storage_info.sampler = VK_NULL_HANDLE;
    storage_info.imageView = pred_fxaa_view;
    storage_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkDescriptorImageInfo combined_info{};
    combined_info.sampler = sampler;
    combined_info.imageView = pred_fxaa_view;
    combined_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = pred_fxaa_dst_storage_set;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[0].pImageInfo = &storage_info;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = pred_fxaa_src_set;
    writes[1].dstBinding = 0;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &combined_info;
    dfn.vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);

    pred_fxaa_width = width;
    pred_fxaa_height = height;
    pred_fxaa_ever_written = false;
    return true;
  }

  void DestroyStagingRtImages(const gpu::vulkan::VulkanDevice* dev) {
    if (!dev) {
      staging_rt_images.clear();
      return;
    }
    const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
    const VkDevice device = dev->GetDevice();
    for (StagingRtImage& st : staging_rt_images) {
      gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyImage, device, st.image);
      gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkFreeMemory, device, st.memory);
    }
    staging_rt_images.clear();
  }

  void DestroyPatchedConstDescriptors(const gpu::vulkan::VulkanDevice* dev) {
    patched_const_sets.clear();
    patched_const_pool_remaining = 0;
    if (!dev) {
      patched_const_pools.clear();
      return;
    }
    const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
    const VkDevice device = dev->GetDevice();
    for (VkDescriptorPool pool : patched_const_pools) {
      if (pool != VK_NULL_HANDLE) {
        dfn.vkDestroyDescriptorPool(device, pool, nullptr);
      }
    }
    patched_const_pools.clear();
  }

  void ReclaimRetiredBuffers(const gpu::vulkan::VulkanDevice* dev, u64 completed_submission,
                             bool pass_fences_complete) {
    if (retired_buffers.empty() || !pass_fences_complete) {
      return;
    }
    const gpu::vulkan::VulkanDevice* target = dev ? dev : vulkan_device;
    if (!target) {
      return;
    }
    const gpu::vulkan::VulkanDevice::Functions& dfn = target->GetFunctions();
    const VkDevice device = target->GetDevice();
    size_t keep = 0;
    for (size_t i = 0; i < retired_buffers.size(); ++i) {
      RetiredBuffer& r = retired_buffers[i];
      if (detail::CanReclaimRetiredBuffer(r.submission, completed_submission,
                                          pass_fences_complete)) {
        gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyBuffer, device, r.buffer);
        gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkFreeMemory, device, r.memory);
      } else {
        if (keep != i) retired_buffers[keep] = r;
        ++keep;
      }
    }
    retired_buffers.resize(keep);
  }

  void DestroyAll(const gpu::vulkan::VulkanDevice* dev) {
    const gpu::vulkan::VulkanDevice* target = dev ? dev : vulkan_device;
    DestroyPredOutputImages(target);
    DestroyPredSwapDescriptors(target);
    DestroyPatchedConstDescriptors(target);
    pred_const_buf.Destroy(target);
    start_resolve_buf.Destroy(target);
    end_resolve_buf.Destroy(target);
    start_scaled_buf.Destroy(target);
    end_scaled_buf.Destroy(target);
    start_tex_buf.Destroy(target);
    end_tex_buf.Destroy(target);
    end_edram_buf.Destroy(target);
    if (target) {
      const gpu::vulkan::VulkanDevice::Functions& dfn = target->GetFunctions();
      const VkDevice device = target->GetDevice();
      for (RetiredBuffer& r : retired_buffers) {
        gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyBuffer, device, r.buffer);
        gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkFreeMemory, device, r.memory);
      }
    }
    retired_buffers.clear();
    DestroyStagingRtImages(target);
    if (target) {
      const gpu::vulkan::VulkanDevice::Functions& dfn = target->GetFunctions();
      const VkDevice device = target->GetDevice();
      for (u32 i = 0; i < neutral::kMaxExtraPasses; ++i) {
        gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyCommandPool, device,
                                                   pass_cmd_pools[i]);
        pass_cmds[i] = VK_NULL_HANDLE;
        gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyFence, device, pass_fences[i]);
        pass_fence_in_flight[i] = false;
      }
      gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyCommandPool, device,
                                                 present_cmd_pool);
      present_cmd = VK_NULL_HANDLE;
      gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyFence, device, present_fence);
      present_fence_in_flight = false;
      gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyQueryPool, device, gpu_query_pool);
    } else {
      pass_cmd_pools.fill(VK_NULL_HANDLE);
      pass_cmds.fill(VK_NULL_HANDLE);
      pass_fences.fill(VK_NULL_HANDLE);
      pass_fence_in_flight.fill(false);
      present_cmd_pool = VK_NULL_HANDLE;
      present_cmd = VK_NULL_HANDLE;
      present_fence = VK_NULL_HANDLE;
      present_fence_in_flight = false;
      gpu_query_pool = VK_NULL_HANDLE;
    }
    vulkan_device = nullptr;
  }
};

struct PassScratch {
  std::vector<LiveRtInfo> live_rts;
  std::vector<neutral::GuestRange> ranges_in;
  std::vector<neutral::GuestRange> scaled_in;
  std::vector<neutral::MergedRange> scaled_merged;
  std::vector<VkBufferMemoryBarrier> buf_barriers;
  std::vector<VkImageMemoryBarrier> img_barriers;
  std::vector<VkImage> barrier_dedup;
};

struct UnitState {
  Counts counts;
  PredCounts pred;
  u64 scene_prev = neutral::kSceneWordDefault;

  VulkanCommandProcessor* cp = nullptr;
  bool tick_started = false;
  bool tick_kept = false;
  u32 closed_through = UINT32_MAX;
  u64 tick_gen = 0;
  KeptTick tick;
  SwapInputs swap_in;
  u32 swap_in_swap = UINT32_MAX;

  // Reclaim hold & frame-opening cap (reclaim.h).
  neutral::HoldMachine hold;
  u64 pass_first_frame = 0;
  neutral::OpeningCounter openings;
  bool pending_presents_active = false;
  bool wait_failed_logged = false;

  std::vector<VkBuffer> readback_now;

  // Currently active vertex float constants block in the recording tick.
  VkBuffer vc_buffer = VK_NULL_HANDLE;
  VkDeviceSize vc_offset = 0;
  size_t vc_size = 0;
  size_t vc_cpu_offset = SIZE_MAX;
  u64 vc_id = 0;
  u64 next_vc_id = 0;
  u64 vc_gen = 0;

  // Capture slots (N, N-1, N-2) and pairing / prediction scratch (reused across ticks).
  CaptureSlot caps[kCaptureSlots];
  std::vector<u32> partners[2];
  u32 partners_swap[2] = {UINT32_MAX, UINT32_MAX};
  std::vector<neutral::DrawConsts> views[3];
  neutral::PairScratch pair_scratch;
  neutral::CameraScratch cam_scratch;
  ShaderCacheEntry shader_cache[kShaderCacheSize];
  std::vector<neutral::CopyDraw> copy_draws;
  std::vector<u32> copy_order;
  std::vector<neutral::CopyDef> copy_defs;
  std::vector<u32> pred_bits;
  std::vector<u8> ring_stage;
  std::vector<CopyMapEntry> copy_map;

  // Steady-state covered-cleared-first RT tracking (elide only after 2 consecutive ticks).
  std::vector<VkImage> prev_cleared_rts;
  u32 prev_cleared_swap = UINT32_MAX;
  std::vector<VkImage> cur_cleared_rts;

  // Carried state from ticks N-2 and N-1 (slot swap & 1) for start-save planning.
  std::vector<neutral::GuestRange> carry_ranges[2];
  std::vector<neutral::GuestRange> carry_scaled[2];
  u32 carry_ranges_swap[2] = {UINT32_MAX, UINT32_MAX};
  std::vector<StartTexRec> carry_tex[2];
  u32 carry_tex_swap[2] = {UINT32_MAX, UINT32_MAX};
  std::vector<neutral::TexKey> keys_newer;
  std::vector<neutral::TexKey> keys_older;
  std::vector<neutral::TexKey> keys_have;
  std::vector<neutral::TexKey> keys_need;
  std::vector<neutral::TexPick> tex_picks;

  // Start save state for the recording tick.
  bool start_save_pending = false;
  u32 start_swap = UINT32_MAX;
  bool start_over_cap = false;
  bool start_scaled_incomplete = false;
  std::vector<neutral::MergedRange> start_ranges;
  std::vector<neutral::MergedRange> start_scaled;
  std::vector<detail::VulkanScaledCopy> start_scaled_copies;
  std::vector<StartTexRec> start_tex;
  u64 start_tex_bytes = 0;

  // Adaptive budget guard (with VkQueryPool GPU timing) and LateWindow fallback.
  neutral::BudgetGuard guard;
  neutral::LateWindow late_window{neutral::kStage1LateWindow, neutral::kStage1LateLimit,
                                  neutral::kStage1LateHold};
  std::array<u32, 16> pass_extra_ring{};
  std::array<u32, 16> pass_extra_swap{
      UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX,
      UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX,
      UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
  std::array<u32, 16> fight_tick_ring{
      UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX,
      UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX,
      UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
  bool in_fight = false;
  u32 fight_enter_swap = 0;
  neutral::SceneSpan scene_span;
  u32 start_skipped_guard_swap = UINT32_MAX;
  u32 last_scale_area = 0;
  bool last_tick_made = false;
  bool last_tick_late_or_dropped = false;
  u64 current_gap = 0;
  bool last_tick_presented_any = false;

  // GPU timestamp ledger state (active only when driver supports valid timestamps).
  bool gpu_time_tried = false;
  bool gpu_time_enabled = false;
  bool gpu_cal_seeded = false;
  u32 gpu_ts_valid_bits = 0;
  f64 gpu_ts_ms_per_tick = 0.0;
  neutral::gpu::Calibration gpu_cal{};
  neutral::gpu::Ledger gpu_ledger;
  u32 gpu_cur_real_pair = neutral::gpu::kNoPair;
  u32 gpu_unit_pair[2] = {neutral::gpu::kNoPair, neutral::gpu::kNoPair};
  u32 guard_drained_to = 0;
  struct PendingUnitStamp {
    u64 seq = 0;
    bool is_real_sub = false;
    u64 real_sub = 0;
    u32 pass_slot = 0;
  };
  static constexpr size_t kUnitStampRingSize = 32;
  std::array<PendingUnitStamp, kUnitStampRingSize> unit_stamp_ring{};
  size_t unit_stamp_head = 0;
  size_t unit_stamp_count = 0;
  u64 unit_seq_next = 0;
  u64 unit_seq_completed = 0;

  // Pacing & pending predicted presents (GPU command thread only).
  i64 last_real_refresh_qpc = 0;
  struct PendingPresents {
    bool active = false;
    u32 swap = 0;
    u32 count = 0;
    u32 next_idx = 0;
    u32 presented = 0;
    u32 late = 0;
    u32 dropped = 0;
    i64 ref_qpc = 0;
    u32 width = 0;
    u32 height = 0;
    bool is_8bpc = false;
    u32 aspect_x = 16;
    u32 aspect_y = 9;
    gpu::Presenter* presenter = nullptr;
  } pending;

  // Reusable per-pass replay state & bindings (allocated once, reused across ticks).
  std::vector<PatchedBind> pass_binds;
  PassState pass_state;

  PassScratch scratch;
  PassObjects obj;
};

UnitState& St() {
  static UnitState s;
  return s;
}

bool g_finished = false;
bool g_destroyed = false;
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
  const Counts& c = St().counts;
  char standdown[512];
  size_t n = 0;
  standdown[0] = '\0';
  for (u32 i = 0; i < neutral::kStandDownCount; ++i) {
    if (!c.standdown[i] || n >= sizeof(standdown)) continue;
    const int w = std::snprintf(standdown + n, sizeof(standdown) - n, " %s=%llu",
                                neutral::StandDownName(StandDown(i)),
                                static_cast<unsigned long long>(c.standdown[i]));
    if (w > 0) n += static_cast<size_t>(w);
  }
  PublishLine(
      "unlocked: fight_ticks {} before_from {} made {} presented {} late {} dropped {} "
      "longest_gap {} kept {} hold_waits {} wait_failed {} reclaim_deferred {} sampler_reuse {} "
      "hooks {} allocations {} standdown{} held_in_tick {}",
      c.fight_ticks, c.before_from, c.made, c.presented, c.late, c.dropped, c.longest_gap, c.kept,
      c.hold_waits, c.wait_failed, c.reclaim_deferred, c.sampler_reuse,
      neutral::g_hooks.load(std::memory_order_relaxed),
      neutral::g_allocations.load(std::memory_order_relaxed), standdown[0] ? standdown : " none",
      c.held_in_tick);
}

void ShutdownStart() {
  if (!Enabled()) WriteRate60Line();
}

// ---- Fence, hold, carry, and barrier helpers ----

inline u64 VkImageToU64(VkImage img) {
  u64 raw = 0;
  std::memcpy(&raw, &img, sizeof(img));
  return raw;
}

inline uintptr_t VkImageToKey(VkImage img) {
  return static_cast<uintptr_t>(VkImageToU64(img));
}

constexpr u32 PackVkTexSub(u32 mip_level, u32 array_layer) {
  return (array_layer << 8) | (mip_level & 0xFFu);
}

inline VkPipelineStageFlags NonZeroStage(VkPipelineStageFlags stage,
                                         VkPipelineStageFlags fallback) {
  return stage != 0 ? stage : fallback;
}

inline void StageAndAccessForLayout(VkImageLayout layout, VkImageAspectFlags aspect,
                                    VkPipelineStageFlags guest_shader_stages,
                                    VkPipelineStageFlags& stage_out, VkAccessFlags& access_out) {
  switch (layout) {
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
      stage_out = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
      access_out =
          VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
      break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
      stage_out = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                  VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
      access_out = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
      break;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
      stage_out = guest_shader_stages | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      access_out = VK_ACCESS_SHADER_READ_BIT;
      break;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
      stage_out = VK_PIPELINE_STAGE_TRANSFER_BIT;
      access_out = VK_ACCESS_TRANSFER_READ_BIT;
      break;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
      stage_out = VK_PIPELINE_STAGE_TRANSFER_BIT;
      access_out = VK_ACCESS_TRANSFER_WRITE_BIT;
      break;
    case VK_IMAGE_LAYOUT_UNDEFINED:
    case VK_IMAGE_LAYOUT_PREINITIALIZED: {
      const bool is_color = (aspect & VK_IMAGE_ASPECT_COLOR_BIT) != 0;
      stage_out = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                  guest_shader_stages |
                  (is_color ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
                            : (VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                               VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT));
      access_out = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                   (is_color ? (VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT)
                             : (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT));
    } break;
    default:
      stage_out = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
      access_out = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
      break;
  }
}

struct BarrierBatch {
  std::vector<VkBufferMemoryBarrier>& bufs;
  std::vector<VkImageMemoryBarrier>& imgs;
  VkPipelineStageFlags src_stages = 0;
  VkPipelineStageFlags dst_stages = 0;

  BarrierBatch(std::vector<VkBufferMemoryBarrier>& b, std::vector<VkImageMemoryBarrier>& i)
      : bufs(b), imgs(i) {
    bufs.clear();
    imgs.clear();
  }

  void PushBuffer(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size,
                  VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                  VkAccessFlags src_access, VkAccessFlags dst_access) {
    if (buffer == VK_NULL_HANDLE) return;
    src_stage = NonZeroStage(src_stage, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    dst_stage = NonZeroStage(dst_stage, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    src_access = detail::SanitizeStageAccess(src_stage, src_access);
    dst_access = detail::SanitizeStageAccess(dst_stage, dst_access);
    VkBufferMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = buffer;
    b.offset = offset;
    b.size = size;
    const size_t cap = bufs.capacity();
    bufs.push_back(b);
    Grew(bufs, cap);
    src_stages |= src_stage;
    dst_stages |= dst_stage;
  }

  void PushImage(VkImage image, VkImageAspectFlags aspect, VkPipelineStageFlags src_stage,
                 VkPipelineStageFlags dst_stage, VkAccessFlags src_access, VkAccessFlags dst_access,
                 VkImageLayout old_layout, VkImageLayout new_layout) {
    if (image == VK_NULL_HANDLE) return;
    const VkImageLayout safe_new = detail::SafeBarrierNewLayout(old_layout, new_layout);
    src_stage = NonZeroStage(src_stage, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    dst_stage = NonZeroStage(dst_stage, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    src_access = detail::SanitizeStageAccess(src_stage, src_access);
    dst_access = detail::SanitizeStageAccess(dst_stage, dst_access);
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.oldLayout = old_layout;
    b.newLayout = safe_new;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = gpu::vulkan::objects::BuildSubresourceRange(aspect);
    const size_t cap = imgs.capacity();
    imgs.push_back(b);
    Grew(imgs, cap);
    src_stages |= src_stage;
    dst_stages |= dst_stage;
  }

  void Flush(const gpu::vulkan::VulkanDevice::Functions& dfn, VkCommandBuffer cmd) {
    if (bufs.empty() && imgs.empty()) return;
    dfn.vkCmdPipelineBarrier(
        cmd, NonZeroStage(src_stages, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT),
        NonZeroStage(dst_stages, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT), 0, 0, nullptr,
        static_cast<u32>(bufs.size()), bufs.empty() ? nullptr : bufs.data(),
        static_cast<u32>(imgs.size()), imgs.empty() ? nullptr : imgs.data());
    bufs.clear();
    imgs.clear();
    src_stages = 0;
    dst_stages = 0;
  }
};

bool AddDedupImage(std::vector<VkImage>& seen, VkImage image) {
  if (image == VK_NULL_HANDLE) return false;
  for (VkImage existing : seen) {
    if (existing == image) return false;
  }
  const size_t cap = seen.capacity();
  seen.push_back(image);
  Grew(seen, cap);
  return true;
}

bool IsPassSlotComplete(const gpu::vulkan::VulkanDevice* dev, u32 slot) {
  if (slot >= neutral::kMaxExtraPasses) return true;
  PassObjects& o = St().obj;
  if (!o.pass_fence_in_flight[slot] || o.pass_fences[slot] == VK_NULL_HANDLE) {
    return true;
  }
  if (!dev) return false;
  const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
  const VkResult res = dfn.vkGetFenceStatus(dev->GetDevice(), o.pass_fences[slot]);
  if (res == VK_SUCCESS) {
    o.pass_fence_in_flight[slot] = false;
    return true;
  }
  return false;
}

bool ArePassSlotsCompleteThrough(const gpu::vulkan::VulkanDevice* dev, u32 max_slot) {
  const u32 limit = std::min(max_slot + 1u, neutral::kMaxExtraPasses);
  for (u32 i = 0; i < limit; ++i) {
    if (!IsPassSlotComplete(dev, i)) return false;
  }
  return true;
}

bool ArePassFencesComplete(const gpu::vulkan::VulkanDevice* dev) {
  return ArePassSlotsCompleteThrough(dev, neutral::kMaxExtraPasses - 1u);
}

bool WaitPresentFence(const gpu::vulkan::VulkanDevice* dev) {
  UnitState& s = St();
  PassObjects& o = s.obj;
  if (!o.present_fence_in_flight || o.present_fence == VK_NULL_HANDLE) {
    return true;
  }
  if (!dev) return false;
  const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
  const VkResult res = dfn.vkWaitForFences(dev->GetDevice(), 1, &o.present_fence, VK_TRUE,
                                           UINT64_MAX);
  if (res == VK_SUCCESS) {
    o.present_fence_in_flight = false;
    return true;
  }
  if (!s.wait_failed_logged) {
    s.wait_failed_logged = true;
    REXGPU_INFO("unlocked: vulkan present fence wait failed ({})", static_cast<i32>(res));
  }
  return false;
}

bool WaitAllPassFences(const gpu::vulkan::VulkanDevice* dev) {
  UnitState& s = St();
  PassObjects& o = s.obj;
  VkFence active[neutral::kMaxExtraPasses]{};
  u32 active_count = 0;
  for (u32 i = 0; i < neutral::kMaxExtraPasses; ++i) {
    if (o.pass_fence_in_flight[i] && o.pass_fences[i] != VK_NULL_HANDLE) {
      active[active_count++] = o.pass_fences[i];
    }
  }
  if (active_count == 0) {
    return true;
  }
  if (!dev) {
    return false;
  }
  const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
  const VkDevice device = dev->GetDevice();
  const VkResult res = dfn.vkWaitForFences(device, active_count, active, VK_TRUE, UINT64_MAX);
  if (res == VK_SUCCESS) {
    o.pass_fence_in_flight.fill(false);
    return true;
  }
  if (!s.wait_failed_logged) {
    s.wait_failed_logged = true;
    REXGPU_INFO("unlocked: vulkan pass fence wait failed ({})", static_cast<i32>(res));
  }
  return false;
}

bool WaitAllPassAndPresentFences(const gpu::vulkan::VulkanDevice* dev) {
  const bool pass_ok = WaitAllPassFences(dev);
  const bool pres_ok = WaitPresentFence(dev);
  return pass_ok && pres_ok;
}

void ClearPendingPresents(bool count_dropped) {
  UnitState& s = St();
  if (s.pending.active) {
    const u32 remaining =
        (s.pending.next_idx < s.pending.count) ? (s.pending.count - s.pending.next_idx) : 0u;
    if (count_dropped && remaining > 0) {
      s.counts.dropped += static_cast<u64>(remaining);
      s.last_tick_late_or_dropped = true;
    }
    if (count_dropped && s.gpu_time_enabled && s.in_fight && s.pending.count > 0) {
      s.guard.NotePassPacing(s.pending.count, s.pending.presented,
                             s.pending.late + s.pending.dropped + remaining);
    }
  }
  s.pending.active = false;
  s.pending.count = 0;
  s.pending.next_idx = 0;
  s.pending.presented = 0;
  s.pending.late = 0;
  s.pending.dropped = 0;
  s.pending.presenter = nullptr;
  s.pending_presents_active = false;
}

f64 StampMs(i64 ticks) {
  const i64 freq = neutral::StampFrequency();
  if (freq <= 0) return 0.0;
  return static_cast<f64>(ticks) * (1000.0 / static_cast<f64>(freq));
}

// ---- VkQueryPool GPU timing helpers ----

void GpuSetup(VulkanCommandProcessor& cp) {
  UnitState& s = St();
  if (s.gpu_time_tried) return;
  s.gpu_time_tried = true;

  const gpu::vulkan::VulkanDevice* dev = CpAccess::Device(cp);
  if (!dev) return;
  const gpu::vulkan::VulkanInstance* inst = dev->GetVulkanInstance();
  if (!inst) return;
  const VkPhysicalDevice phys = dev->GetPhysicalDevice();
  if (phys == VK_NULL_HANDLE) return;

  const auto& ifn = inst->GetFunctions();
  VkPhysicalDeviceProperties props{};
  ifn.vkGetPhysicalDeviceProperties(phys, &props);

  u32 qf_count = 0;
  ifn.vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
  u32 valid_bits = 0;
  const u32 gc_qf = dev->GetQueueFamilyGraphicsCompute();
  if (qf_count > 0 && gc_qf < qf_count) {
    std::vector<VkQueueFamilyProperties> qf_props(qf_count);
    ifn.vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qf_props.data());
    valid_bits = qf_props[gc_qf].timestampValidBits;
  }

  if (!detail::HasValidVulkanTimestamps(props.limits.timestampComputeAndGraphics != VK_FALSE,
                                        valid_bits, props.limits.timestampPeriod)) {
    REXGPU_INFO("unlocked: vulkan GPU timestamps unavailable (ts_cg={} bits={} period={}), using LateWindow fallback",
                props.limits.timestampComputeAndGraphics != VK_FALSE, valid_bits,
                props.limits.timestampPeriod);
    return;
  }

  const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
  const VkDevice device = dev->GetDevice();
  if (!dfn.vkCreateQueryPool || !dfn.vkCmdResetQueryPool || !dfn.vkCmdWriteTimestamp ||
      !dfn.vkGetQueryPoolResults) {
    REXGPU_WARN("unlocked: vulkan timestamp functions unavailable, using LateWindow fallback");
    return;
  }

  VkQueryPoolCreateInfo qpci{};
  qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qpci.queryCount = neutral::gpu::kQueries;
  if (dfn.vkCreateQueryPool(device, &qpci, nullptr, &s.obj.gpu_query_pool) != VK_SUCCESS ||
      s.obj.gpu_query_pool == VK_NULL_HANDLE) {
    REXGPU_WARN("unlocked: failed to create Vulkan timestamp VkQueryPool, using LateWindow fallback");
    return;
  }
  CountAlloc();

  s.obj.vulkan_device = dev;
  s.gpu_ts_valid_bits = valid_bits;
  s.gpu_ts_ms_per_tick = detail::VulkanTimestampPeriodMs(props.limits.timestampPeriod);
  s.gpu_cal.gpu = 0;
  s.gpu_cal.cpu = 0;
  s.gpu_cal.gpu_freq = detail::VulkanTimestampFrequencyHz(props.limits.timestampPeriod);
  // Vulkan only consumes raw tick durations (real_ticks / pass_ticks / start_ticks) via
  // DrainCompletedForGuard, never QPC-converted timestamps. Using qpc_freq = 1 and seeding
  // gpu_cal.gpu on first valid harvest prevents signed int64 overflow in gpu_time.h::ToStamp on
  // Linux where StampFrequency() is 1e9 and GPU counters may start at large 64-bit epochs.
  s.gpu_cal.qpc_freq = 1;
  s.gpu_cal_seeded = false;
  s.gpu_time_enabled = true;
}

void AdvanceUnitStampCompletions(const gpu::vulkan::VulkanDevice* dev, u64 real_completed) {
  UnitState& s = St();
  while (s.unit_stamp_count > 0) {
    const UnitState::PendingUnitStamp& head = s.unit_stamp_ring[s.unit_stamp_head];
    const bool done = head.is_real_sub ? (real_completed >= head.real_sub)
                                       : ArePassSlotsCompleteThrough(dev, head.pass_slot);
    if (!done) break;
    if (head.seq > s.unit_seq_completed) {
      s.unit_seq_completed = head.seq;
    }
    s.unit_stamp_head = (s.unit_stamp_head + 1) % UnitState::kUnitStampRingSize;
    --s.unit_stamp_count;
  }
}

void GpuHarvest(VulkanCommandProcessor& cp) {
  UnitState& s = St();
  if (!s.gpu_time_enabled || s.obj.gpu_query_pool == VK_NULL_HANDLE) return;
  const gpu::vulkan::VulkanDevice* dev = CpAccess::Device(cp);
  if (!dev) return;

  const u64 real_completed = cp.GetCompletedSubmission();
  AdvanceUnitStampCompletions(dev, real_completed);

  const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
  const VkDevice device = dev->GetDevice();
  const VkQueryPool pool = s.obj.gpu_query_pool;
  const u32 valid_bits = s.gpu_ts_valid_bits;

  s.gpu_ledger.Harvest(
      real_completed, s.unit_seq_completed,
      [&](u32 pair_idx, u64& begin_out, u64& end_out) {
        u64 raw[2] = {0, 0};
        const VkResult r = dfn.vkGetQueryPoolResults(
            device, pool, 2u * pair_idx, 2u, sizeof(raw), raw, sizeof(u64), VK_QUERY_RESULT_64_BIT);
        if (r != VK_SUCCESS ||
            !detail::NormalizeVulkanTimestampPair(raw[0], raw[1], valid_bits, begin_out, end_out)) {
          // Force end < begin so Ledger marks the sample untimed without blocking.
          begin_out = 1;
          end_out = 0;
        } else if (!s.gpu_cal_seeded) {
          s.gpu_cal.gpu = end_out;
          s.gpu_cal_seeded = true;
        }
      },
      s.gpu_cal);

  if (s.gpu_ts_ms_per_tick > 0.0) {
    const f64 ms_per_tick = s.gpu_ts_ms_per_tick;
    s.gpu_ledger.DrainCompletedForGuard(
        [&](u32 tick, u64 real_ticks) {
          // Only feed fight-scene real GPU durations from the current fight into BudgetGuard so
          // lightweight menu/loading frames or prior stages never pollute real_est_ms_.
          if (s.in_fight && tick >= s.fight_enter_swap && s.fight_tick_ring[tick & 15u] == tick) {
            s.guard.ObserveReal(static_cast<f64>(real_ticks) * ms_per_tick);
          }
        },
        [&](u32 tick, u64 pass_ticks, u64 start_ticks) {
          if (s.in_fight && tick >= s.fight_enter_swap &&
              s.pass_extra_swap[tick & 15u] == tick && s.pass_extra_ring[tick & 15u] > 0) {
            const u32 extra = s.pass_extra_ring[tick & 15u];
            s.guard.ObservePass(static_cast<f64>(pass_ticks) * ms_per_tick,
                                static_cast<f64>(start_ticks) * ms_per_tick, extra);
          }
        });
  }
}

void GpuUnitBegin(const gpu::vulkan::VulkanDevice* dev, VkCommandBuffer cmd,
                  neutral::gpu::UnitPart part, u32 tick) {
  UnitState& s = St();
  if (!s.gpu_time_enabled || !dev || cmd == VK_NULL_HANDLE ||
      s.obj.gpu_query_pool == VK_NULL_HANDLE) {
    return;
  }
  const u32 p = s.gpu_ledger.ArmUnit(part, tick);
  s.gpu_unit_pair[static_cast<u32>(part)] = p;
  if (p != neutral::gpu::kNoPair) {
    const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
    dfn.vkCmdResetQueryPool(cmd, s.obj.gpu_query_pool, 2u * p, 2u);
    dfn.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s.obj.gpu_query_pool, 2u * p);
  }
}

void GpuUnitEnd(const gpu::vulkan::VulkanDevice* dev, VkCommandBuffer cmd,
                neutral::gpu::UnitPart part) {
  UnitState& s = St();
  if (!s.gpu_time_enabled || !dev || cmd == VK_NULL_HANDLE ||
      s.obj.gpu_query_pool == VK_NULL_HANDLE) {
    return;
  }
  const u32 p = s.gpu_unit_pair[static_cast<u32>(part)];
  if (p == neutral::gpu::kNoPair) return;
  const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
  dfn.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s.obj.gpu_query_pool,
                          2u * p + 1u);
}

void GpuUnitSubmitted(neutral::gpu::UnitPart part, bool is_real_sub, u64 real_sub, u32 pass_slot) {
  UnitState& s = St();
  if (!s.gpu_time_enabled) return;
  const u64 seq = ++s.unit_seq_next;
  if (s.unit_stamp_count < UnitState::kUnitStampRingSize) {
    const size_t tail = (s.unit_stamp_head + s.unit_stamp_count) % UnitState::kUnitStampRingSize;
    s.unit_stamp_ring[tail] = UnitState::PendingUnitStamp{seq, is_real_sub, real_sub, pass_slot};
    ++s.unit_stamp_count;
  }
  s.gpu_ledger.SubmitUnit(part, seq);
  s.gpu_unit_pair[static_cast<u32>(part)] = neutral::gpu::kNoPair;
}

void GpuUnitDisarm(neutral::gpu::UnitPart part) {
  UnitState& s = St();
  if (!s.gpu_time_enabled) return;
  s.gpu_ledger.DisarmUnit(part);
  s.gpu_unit_pair[static_cast<u32>(part)] = neutral::gpu::kNoPair;
}

bool PassInFlight() {
  UnitState& s = St();
  return s.hold.InFlight([&] { return ArePassFencesComplete(s.obj.vulkan_device); });
}

void ClearStartSaveState(UnitState& s) {
  s.start_save_pending = false;
  s.start_swap = UINT32_MAX;
  s.start_over_cap = false;
  s.start_scaled_incomplete = false;
  s.start_ranges.clear();
  s.start_scaled.clear();
  s.start_scaled_copies.clear();
  s.start_tex.clear();
  s.start_tex_bytes = 0;
}

void ClearCarriedState(UnitState& s) {
  s.carry_ranges_swap[0] = UINT32_MAX;
  s.carry_ranges_swap[1] = UINT32_MAX;
  s.carry_ranges[0].clear();
  s.carry_ranges[1].clear();
  s.carry_scaled[0].clear();
  s.carry_scaled[1].clear();
  s.carry_tex_swap[0] = UINT32_MAX;
  s.carry_tex_swap[1] = UINT32_MAX;
  s.carry_tex[0].clear();
  s.carry_tex[1].clear();
  s.prev_cleared_rts.clear();
  s.prev_cleared_swap = UINT32_MAX;
  s.cur_cleared_rts.clear();
  ClearStartSaveState(s);
}

// Zero-stall cross-tick invalidation used on rollback DrainGpu / discarded swap / draining IssueSwap.
// Leaves s.scene_span untouched so BudgetGuard retains its learned stage cost across short rollbacks, and preserves
// s.scene_prev so the first post-rollback live tick T is still kept/captured cleanly (while s.caps invalidation
// guarantees T stands down as kNoPrevTick with zero cross-rollback extrapolation) and T+1 resumes unlocked prediction
// immediately instead of paying a 3-frame scene-gate + no-prev penalty on every rollback.
void InvalidateRollbackState(UnitState& s) {
  ClearCarriedState(s);
  for (CaptureSlot& slot : s.caps) {
    slot.swap = UINT32_MAX;
  }
  s.partners_swap[0] = UINT32_MAX;
  s.partners_swap[1] = UINT32_MAX;
  s.in_fight = false;
  s.current_gap = 0;
  s.last_tick_presented_any = false;
  s.last_tick_made = false;
  s.last_tick_late_or_dropped = false;
  neutral::SetStoodDown(true);
}

// Forward declarations for tick lifecycle helpers.
void ResetTick(KeptTick& t, u32 swap, u64 first_frame);

// Zero-stall rollback drain/abort: cancels pending presents, aborts any open kept tick via AbortKeptTick()
// (clearing release_once), resets the open tick, and invalidates cross-tick state without stalling on fences.
void AbortOnDrain(UnitState& s) {
  ClearPendingPresents(false);
  if (s.tick_kept) {
    if (!s.hold.pass_hold || s.pass_first_frame == 0) {
      s.pass_first_frame = s.tick.first_frame;
    } else if (s.tick.first_frame != 0 && s.tick.first_frame < s.pass_first_frame) {
      s.pass_first_frame = s.tick.first_frame;
    }
    s.hold.AbortKeptTick();
    ResetTick(s.tick, s.closed_through, 0);
  }
  s.tick_started = false;
  s.tick_kept = false;
  InvalidateRollbackState(s);
}

void WaitPassFencesAndResetInternal(VulkanCommandProcessor* cp, bool clear_active_tick,
                                    bool exiting) {
  UnitState& s = St();
  ClearPendingPresents(false);
  const gpu::vulkan::VulkanDevice* dev = cp ? CpAccess::Device(*cp) : s.obj.vulkan_device;
  if (!WaitAllPassAndPresentFences(dev)) {
    ++s.counts.wait_failed;
  } else if (cp) {
    if (s.gpu_time_enabled) {
      AdvanceUnitStampCompletions(dev, cp->GetCompletedSubmission());
    }
    s.obj.ReclaimRetiredBuffers(dev, cp->GetCompletedSubmission(), true);
  }
  if (exiting) {
    s.hold.pass_hold = false;
    s.hold.release_once = false;
  } else {
    s.hold.EndHold(false, 0);
  }
  ClearCarriedState(s);
  if (clear_active_tick) {
    ResetTick(s.tick, s.closed_through, 0);
    s.tick_kept = false;
    s.tick_started = false;
  }
}

bool IsSwapOnlyImage(VulkanTextureCache* tc, const KeptTick& t, VkImage image, const SwapInputs& in,
                     u32 swap_in_swap, u32 swap) {
  if (!tc || image == VK_NULL_HANDLE || swap_in_swap != swap || image != in.swap_image) {
    return false;
  }
  for (const TexImageFirstState& st : t.tex_image_states) {
    if (st.image == image) {
      if (st.start_was_guest_sampled) return false;
      break;
    }
  }
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkPipelineStageFlags stage = 0;
  VkAccessFlags access = 0;
  bool is_swap_sampled = false;
  bool is_guest_sampled = false;
  if (!TcAccess::FindTextureUsage(*tc, image, layout, stage, access, is_swap_sampled,
                                  is_guest_sampled)) {
    return false;
  }
  return is_swap_sampled && !is_guest_sampled;
}

bool IsSwapOnlyScaledRange(VulkanTextureCache* tc, const KeptTick& t,
                           const neutral::GuestRange& r, const SwapInputs& in, u32 swap_in_swap,
                           u32 swap) {
  if (swap_in_swap != swap ||
      !neutral::RangeInsideSpan(r.address, r.length, in.swap_guest_address, in.swap_guest_size)) {
    return false;
  }
  return IsSwapOnlyImage(tc, t, in.swap_image, in, swap_in_swap, swap);
}

void CarryTick(VulkanCommandProcessor* cp, const KeptTick& t, u32 swap) {
  UnitState& s = St();
  VulkanTextureCache* tc = cp ? CpAccess::Tc(*cp) : nullptr;
  const u32 slot = swap & 1u;

  const size_t rcap = s.carry_ranges[slot].capacity();
  s.carry_ranges[slot].assign(t.ranges.begin(), t.ranges.end());
  Grew(s.carry_ranges[slot], rcap);

  const size_t scap = s.carry_scaled[slot].capacity();
  s.carry_scaled[slot].clear();
  for (const neutral::GuestRange& r : t.scaled_ranges) {
    if (IsSwapOnlyScaledRange(tc, t, r, s.swap_in, s.swap_in_swap, swap)) continue;
    s.carry_scaled[slot].push_back(r);
  }
  Grew(s.carry_scaled[slot], scap);
  s.carry_ranges_swap[slot] = swap;

  // Refresh live layout/usage of tick N-1's carried textures if they are still alive.
  std::vector<StartTexRec>& older = s.carry_tex[slot ^ 1u];
  if (tc && s.carry_tex_swap[slot ^ 1u] == swap - 1u) {
    for (StartTexRec& x : older) {
      if (x.image == VK_NULL_HANDLE) continue;
      VkImageLayout cur_layout = VK_IMAGE_LAYOUT_UNDEFINED;
      VkPipelineStageFlags cur_stage = 0;
      VkAccessFlags cur_access = 0;
      bool is_swap_s = false, is_guest_s = false;
      if (TcAccess::FindTextureUsage(*tc, x.image, cur_layout, cur_stage, cur_access, is_swap_s,
                                     is_guest_s)) {
        x.layout = cur_layout;
        x.stage_mask = cur_stage;
        x.access_mask = cur_access;
      } else {
        x.image = VK_NULL_HANDLE;
      }
    }
  }

  std::vector<StartTexRec>& mine = s.carry_tex[slot];
  mine.clear();
  s.carry_tex_swap[slot] = swap;
  if (!tc) return;
  for (const TexUploadRec& u : t.tex_uploads) {
    if (u.image == VK_NULL_HANDLE) continue;
    if (IsSwapOnlyImage(tc, t, u.image, s.swap_in, s.swap_in_swap, swap)) continue;
    if (detail::ComputeTexSliceBytes(u.format, u.extent, u.aspect) == 0) continue;
    VkImageLayout cur_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkPipelineStageFlags cur_stage = 0;
    VkAccessFlags cur_access = 0;
    bool is_swap_s = false, is_guest_s = false;
    if (!TcAccess::FindTextureUsage(*tc, u.image, cur_layout, cur_stage, cur_access, is_swap_s,
                                    is_guest_s)) {
      continue;
    }
    if (cur_layout == VK_IMAGE_LAYOUT_UNDEFINED) continue;
    StartTexRec rec{};
    rec.image = u.image;
    rec.format = u.format;
    rec.extent = u.extent;
    rec.mip_level = u.mip_level;
    rec.array_layer = u.array_layer;
    rec.aspect = u.aspect;
    rec.layout = cur_layout;
    rec.stage_mask = cur_stage;
    rec.access_mask = cur_access;
    const size_t cap = mine.capacity();
    mine.push_back(rec);
    Grew(mine, cap);
  }
}

void PrepareStartSave(VulkanCommandProcessor& cp, u32 swap) {
  UnitState& s = St();
  PassObjects& o = s.obj;
  PassScratch& sc = s.scratch;
  ClearStartSaveState(s);
  if (g_finished || swap == 0 || s.carry_tex_swap[(swap - 1u) & 1u] != swap - 1u) {
    return;
  }

  const gpu::vulkan::VulkanDevice* vulkan_device = CpAccess::Device(cp);
  VulkanSharedMemory* shm = CpAccess::Shm(cp);
  VulkanTextureCache* tc = CpAccess::Tc(cp);
  if (!vulkan_device || !shm || !tc) {
    return;
  }
  o.vulkan_device = vulkan_device;

  // Build union of carried texture destinations from ticks N-1 and N-2.
  {
    const std::vector<StartTexRec>& newer = s.carry_tex[(swap - 1u) & 1u];
    const bool have_older = swap >= 2u && s.carry_tex_swap[(swap - 2u) & 1u] == swap - 2u;
    const std::vector<StartTexRec>& older = s.carry_tex[(swap - 2u) & 1u];
    auto keys_of = [](const std::vector<StartTexRec>& v, std::vector<neutral::TexKey>& out) {
      const size_t cap = out.capacity();
      out.clear();
      for (const StartTexRec& x : v) {
        out.push_back(neutral::TexKey{VkImageToKey(x.image),
                                      PackVkTexSub(x.mip_level, x.array_layer)});
      }
      Grew(out, cap);
    };
    keys_of(newer, s.keys_newer);
    if (have_older) {
      keys_of(older, s.keys_older);
    } else {
      s.keys_older.clear();
    }
    const size_t pcap = s.tex_picks.capacity();
    neutral::UnionTextures(s.keys_newer, s.keys_older, s.tex_picks);
    Grew(s.tex_picks, pcap);

    for (const neutral::TexPick& p : s.tex_picks) {
      StartTexRec rec = p.newer ? newer[p.index] : older[p.index];
      if (rec.image == VK_NULL_HANDLE) continue;
      VkImageLayout cur_layout = VK_IMAGE_LAYOUT_UNDEFINED;
      VkPipelineStageFlags cur_stage = 0;
      VkAccessFlags cur_access = 0;
      bool is_swap_s = false, is_guest_s = false;
      if (!TcAccess::FindTextureUsage(*tc, rec.image, cur_layout, cur_stage, cur_access, is_swap_s,
                                      is_guest_s) ||
          cur_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        continue;
      }
      rec.layout = cur_layout;
      rec.stage_mask = cur_stage;
      rec.access_mask = cur_access;
      const size_t tcap = s.start_tex.capacity();
      s.start_tex.push_back(rec);
      Grew(s.start_tex, tcap);
    }
  }

  // Merge carried shared-memory ranges (N-1 and N-2).
  const size_t rin_cap = sc.ranges_in.capacity();
  neutral::GatherCarried(swap, s.carry_ranges_swap, s.carry_ranges, sc.ranges_in);
  Grew(sc.ranges_in, rin_cap);
  const size_t sr_cap = s.start_ranges.capacity();
  const u64 range_bytes = neutral::MergeRanges(sc.ranges_in, s.start_ranges);
  Grew(s.start_ranges, sr_cap);

  // Merge carried scaled-resolve ranges (N-1 and N-2) and plan copies against scaled_resolve_buffer_.
  u32 sx = 1, sy = 1;
  CpAccess::Scale(cp, sx, sy);
  const u32 area = sx * sy;
  const size_t sin_cap = sc.scaled_in.capacity();
  neutral::GatherCarried(swap, s.carry_ranges_swap, s.carry_scaled, sc.scaled_in);
  Grew(sc.scaled_in, sin_cap);
  const size_t ss_cap = s.start_scaled.capacity();
  const u64 scaled_bytes = neutral::MergeRanges(sc.scaled_in, s.start_scaled) * area;
  Grew(s.start_scaled, ss_cap);

  if (!s.start_scaled.empty()) {
    VkBuffer scaled_buf = VK_NULL_HANDLE;
    u64 scaled_buf_size = 0;
    bool sparse = false;
    u32 gran_log2 = UINT32_MAX;
    const u64* alloc_bits = nullptr;
    size_t alloc_words = 0;
    TcAccess::ScaledResolveInfo(*tc, scaled_buf, scaled_buf_size, sparse, gran_log2, alloc_bits,
                                alloc_words);
    u64 clipped = 0;
    const size_t sc_cap = s.start_scaled_copies.capacity();
    if (scaled_buf == VK_NULL_HANDLE ||
        !detail::PlanVulkanScaledCopies(s.start_scaled, nullptr, area, scaled_buf_size, sparse,
                                        gran_log2, alloc_bits, alloc_words, s.start_scaled_copies,
                                        clipped)) {
      s.start_scaled_incomplete = true;
      s.start_scaled_copies.clear();
    }
    Grew(s.start_scaled_copies, sc_cap);
    if (clipped > 0) {
      s.start_scaled_incomplete = true;
    }
  }

  // Pack 256-byte aligned texture slices in start_tex_buf.
  u64 tex_bytes = 0;
  for (StartTexRec& x : s.start_tex) {
    const u64 slice_bytes = detail::ComputeTexSliceBytes(x.format, x.extent, x.aspect);
    if (slice_bytes == 0) {
      x.image = VK_NULL_HANDLE;
      continue;
    }
    const u64 off = neutral::AlignUpU64(tex_bytes, detail::kTexBufferOffsetAlignment);
    if (off == UINT64_MAX || off > UINT64_MAX - slice_bytes) {
      s.start_over_cap = true;
      return;
    }
    x.start_offset = off;
    x.bytes = slice_bytes;
    tex_bytes = off + slice_bytes;
  }
  s.start_tex_bytes = tex_bytes;

  if (!neutral::RangeBytesAllowed(range_bytes) || !neutral::TextureBytesAllowed(tex_bytes, area) ||
      !neutral::ScaledBytesAllowed(scaled_bytes)) {
    s.start_over_cap = true;
    return;
  }

  const u64 retire_sub =
      std::max(cp.GetCompletedSubmission(),
               cp.GetCurrentSubmission() > 0 ? (cp.GetCurrentSubmission() - 1) : 0);
  const bool have_scaled = !s.start_scaled_copies.empty();
  if (!o.start_resolve_buf.Ensure(vulkan_device, range_bytes, &o.retired_buffers, retire_sub) ||
      !o.start_tex_buf.Ensure(vulkan_device, tex_bytes, &o.retired_buffers, retire_sub) ||
      (have_scaled &&
       !o.start_scaled_buf.Ensure(vulkan_device, scaled_bytes, &o.retired_buffers, retire_sub))) {
    return;
  }

  s.start_save_pending = true;
}

size_t AcquireStagingRtImage(const gpu::vulkan::VulkanDevice* vulkan_device, VkImage rt_image,
                             VkFormat format, VkExtent2D extent, VkSampleCountFlagBits samples,
                             VkImageAspectFlags aspect) {
  if (!vulkan_device || format == VK_FORMAT_UNDEFINED || extent.width == 0 || extent.height == 0) {
    return SIZE_MAX;
  }
  PassObjects& o = St().obj;
  o.vulkan_device = vulkan_device;

  // Prefer matching previous RT affinity, then any unused staging image with identical specs.
  for (size_t i = 0; i < o.staging_rt_images.size(); ++i) {
    StagingRtImage& st = o.staging_rt_images[i];
    if (!st.in_use && st.rt_image == rt_image && st.format == format &&
        st.extent.width == extent.width && st.extent.height == extent.height &&
        st.samples == samples && st.aspect == aspect) {
      st.in_use = true;
      return i;
    }
  }
  for (size_t i = 0; i < o.staging_rt_images.size(); ++i) {
    StagingRtImage& st = o.staging_rt_images[i];
    if (!st.in_use && st.format == format && st.extent.width == extent.width &&
        st.extent.height == extent.height && st.samples == samples && st.aspect == aspect) {
      st.rt_image = rt_image;
      st.in_use = true;
      return i;
    }
  }

  VkImageCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  ici.imageType = VK_IMAGE_TYPE_2D;
  ici.format = format;
  ici.extent = {extent.width, extent.height, 1};
  ici.mipLevels = 1;
  ici.arrayLayers = 1;
  ici.samples = samples;
  ici.tiling = VK_IMAGE_TILING_OPTIMAL;
  ici.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

  VkImage new_img = VK_NULL_HANDLE;
  VkDeviceMemory new_mem = VK_NULL_HANDLE;
  if (!gpu::vulkan::objects::CreateDedicatedAllocationImage(
          vulkan_device, ici, gpu::vulkan::objects::MemoryPurpose::kDeviceLocal, new_img,
          new_mem)) {
    return SIZE_MAX;
  }
  CountAlloc();

  StagingRtImage st{};
  st.rt_image = rt_image;
  st.image = new_img;
  st.memory = new_mem;
  st.format = format;
  st.extent = extent;
  st.samples = samples;
  st.aspect = aspect;
  st.layout = VK_IMAGE_LAYOUT_UNDEFINED;
  st.in_use = true;

  const size_t cap = o.staging_rt_images.capacity();
  const size_t idx = o.staging_rt_images.size();
  o.staging_rt_images.push_back(st);
  Grew(o.staging_rt_images, cap);
  return idx;
}

// ---- Tick capture helpers ----

bool WantKeep() {
  if (!Latch().enabled) return false;
  if (Latch().force_scene_on) return true;
  return neutral::SceneAllows(St().scene_prev);
}

void ResetTick(KeptTick& t, u32 swap, u64 first_frame) {
  t.swap = swap;
  t.first_frame = first_frame;
  t.lists = 0;
  t.draws.clear();
  t.vc_cpu_buf.clear();
  t.const_binds.clear();
  t.released_readback.clear();
  t.ranges.clear();
  t.scaled_ranges.clear();
  t.rt_uses.clear();
  t.tex_image_states.clear();
  t.tex_uploads.clear();
  t.edram_modified = false;
  t.cache_clear = false;
  t.pool_reset = false;
  t.readback_destroyed = false;
  t.texture_destroyed = false;
  t.rt_destroyed = false;
  t.swap_tail_set = false;
  t.swap_tail_list = 0;
  t.swap_tail_elements = 0;
}

// The first fight tick after the gate was shut. Timings of earlier ticks still on the GPU stay dropped
// (fight_enter_swap); the guard, or the late window that stands in for it, starts over only in a new scene.
void EnterFight(UnitState& s, u32 swap) {
  if (s.in_fight) return;
  s.in_fight = true;
  s.fight_enter_swap = swap;
  if (s.scene_span.IsNewScene(swap)) {
    s.guard.OnSceneEnter();
    s.late_window.Reset();
  }
}

void StartTick(VulkanCommandProcessor& cp) {
  UnitState& s = St();
  s.tick_started = true;
  ++s.tick_gen;
  const u32 swap = s.closed_through + 1;
  s.tick_kept = WantKeep();
  if (!s.tick_kept) return;
  u32 sx = 1, sy = 1;
  CpAccess::Scale(cp, sx, sy);
  if (!neutral::ScaleOffered(sx, sy)) {
    s.tick_kept = false;
    return;
  }
  const u32 area = sx * sy;
  if (s.last_scale_area != area) {
    s.last_scale_area = area;
    s.guard.Reset();
    s.late_window.Reset();
  }
  EnterFight(s, swap);
  s.fight_tick_ring[swap & 15u] = swap;

  const gpu::vulkan::VulkanDevice* dev = CpAccess::Device(cp);
  s.obj.vulkan_device = dev;
  const neutral::HoldStart held = s.hold.StartKeptTick(
      [&] { return ArePassFencesComplete(dev); },
      [&] {
        const i64 wait_start = neutral::StampNow();
        const bool reached = WaitAllPassFences(dev);
        const i64 wait_ticks = neutral::StampNow() - wait_start;
        ++s.counts.hold_waits;
        if (reached && s.gpu_time_enabled) {
          AdvanceUnitStampCompletions(dev, cp.GetCompletedSubmission());
          s.guard.NoteHoldWait(StampMs(wait_ticks));
        }
        return reached;
      },
      s.tick.lists);
  if (held == neutral::HoldStart::kWaitFailed) {
    ++s.counts.wait_failed;
    s.tick_kept = false;
    return;
  }
  ResetTick(s.tick, swap, CpAccess::FrameCurrent(cp));
  CaptureSlot& slot = s.caps[swap % kCaptureSlots];
  slot.swap = swap;
  slot.cam_computed = false;
  slot.have_cam = false;
  slot.draws.clear();
  if (slot.draws.capacity() < kCaptureReserve) {
    CountAlloc();
    slot.draws.reserve(kCaptureReserve);
  }
  if (s.tick.draws.capacity() < kCaptureReserve) {
    CountAlloc();
    s.tick.draws.reserve(kCaptureReserve);
  }
  const bool want_start =
      s.gpu_time_enabled ? s.guard.WantStartSave(Latch().target_extra) : s.late_window.Allowed();
  if (want_start) {
    s.start_skipped_guard_swap = UINT32_MAX;
    PrepareStartSave(cp, swap);
  } else {
    s.start_skipped_guard_swap = s.gpu_time_enabled ? swap : UINT32_MAX;
    ClearStartSaveState(s);
  }
}

void KeepSubmission(const VulkanCommandProcessor& cp, const DeferredCommandBuffer& list,
                    bool is_swap) {
  UnitState& s = St();
  KeptTick& t = s.tick;
  if (t.lists == t.submissions.size()) {
    const size_t cap = t.submissions.capacity();
    t.submissions.emplace_back();
    Grew(t.submissions, cap);
  }
  KeptSubmission& k = t.submissions[t.lists];
  size_t end_elem = list.StreamSize();
  if (is_swap && t.swap_tail_set && t.swap_tail_list == t.lists &&
      t.swap_tail_elements <= end_elem) {
    end_elem = t.swap_tail_elements;
  }
  const uintmax_t* data = list.StreamData();
  const size_t stream_cap = k.stream.capacity();
  if (end_elem > 0 && data) {
    k.stream.assign(data, data + end_elem);
  } else {
    k.stream.clear();
  }
  Grew(k.stream, stream_cap);

  const auto& segs = list.SegmentCopies();
  const size_t seg_cap = k.segment_copies.capacity();
  k.segment_copies.assign(segs.begin(), segs.end());
  Grew(k.segment_copies, seg_cap);

  k.is_swap = is_swap;
  CpAccess::ReadbackSet(cp, k.readback);
  ++t.lists;
}

void CloseTick(VulkanCommandProcessor* cp, u32 swap) {
  UnitState& s = St();
  if (s.tick_kept) {
    KeptTick& t = s.tick;
    if (t.lists > 0) ++s.counts.kept;
    if (t.swap != swap) {
      s.caps[t.swap % kCaptureSlots].swap = UINT32_MAX;
    } else if (neutral::CarryAllowed(false, false, t.cache_clear) && !t.pool_reset &&
               !t.texture_destroyed && !t.rt_destroyed) {
      CarryTick(cp, t, swap);
    }
    s.hold.BeginHold();
    s.pass_first_frame = t.first_frame;
    ResetTick(t, swap, 0);
  }
  s.tick_started = false;
  s.tick_kept = false;
  s.start_save_pending = false;
  s.closed_through = swap;
}

// ---- Patched constants descriptor cache ----

VkDescriptorSet GetOrCreatePatchedConstantsSet(const gpu::vulkan::VulkanDevice* vulkan_device,
                                               VkDescriptorSetLayout constants_layout,
                                               const PatchedConstSetKey& key) {
  if (!vulkan_device || constants_layout == VK_NULL_HANDLE) {
    return VK_NULL_HANDLE;
  }
  PassObjects& o = St().obj;
  o.vulkan_device = vulkan_device;
  auto it = o.patched_const_sets.find(key);
  if (it != o.patched_const_sets.end()) {
    return it->second;
  }

  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();

  if (o.patched_const_pool_remaining == 0) {
    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    pool_size.descriptorCount =
        kPatchedConstPoolChunkSets * SPIRVShaderTranslator::kConstantBufferCount;
    VkDescriptorPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_ci.maxSets = kPatchedConstPoolChunkSets;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    VkDescriptorPool new_pool = VK_NULL_HANDLE;
    if (dfn.vkCreateDescriptorPool(device, &pool_ci, nullptr, &new_pool) != VK_SUCCESS ||
        new_pool == VK_NULL_HANDLE) {
      return VK_NULL_HANDLE;
    }
    CountAlloc();
    const size_t pcap = o.patched_const_pools.capacity();
    o.patched_const_pools.push_back(new_pool);
    Grew(o.patched_const_pools, pcap);
    o.patched_const_pool_remaining = kPatchedConstPoolChunkSets;
  }

  VkDescriptorSetAllocateInfo alloc_info{};
  alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  alloc_info.descriptorPool = o.patched_const_pools.back();
  alloc_info.descriptorSetCount = 1;
  alloc_info.pSetLayouts = &constants_layout;
  VkDescriptorSet new_set = VK_NULL_HANDLE;
  if (dfn.vkAllocateDescriptorSets(device, &alloc_info, &new_set) != VK_SUCCESS ||
      new_set == VK_NULL_HANDLE) {
    return VK_NULL_HANDLE;
  }
  --o.patched_const_pool_remaining;

  std::array<VkDescriptorBufferInfo, SPIRVShaderTranslator::kConstantBufferCount> buffer_infos{};
  std::array<VkWriteDescriptorSet, SPIRVShaderTranslator::kConstantBufferCount> writes{};
  for (u32 i = 0; i < SPIRVShaderTranslator::kConstantBufferCount; ++i) {
    buffer_infos[i].buffer = key.buffers[i];
    buffer_infos[i].offset = 0;
    buffer_infos[i].range = kConstantBufferRanges[i];
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = new_set;
    writes[i].dstBinding = i;
    writes[i].dstArrayElement = 0;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    writes[i].pBufferInfo = &buffer_infos[i];
  }
  dfn.vkUpdateDescriptorSets(device, static_cast<u32>(writes.size()), writes.data(), 0, nullptr);

  o.patched_const_sets.emplace(key, new_set);
  return new_set;
}

void BuildViews(std::vector<neutral::DrawConsts>& views, const CaptureSlot& slot) {
  const size_t cap = views.capacity();
  views.clear();
  for (const DrawCap& c : slot.draws) {
    views.push_back(neutral::DrawConsts{c.key, c.regs, c.used});
  }
  Grew(views, cap);
}

inline u32 RegBits(const f32* regs, size_t i) {
  u32 b;
  std::memcpy(&b, regs + i, sizeof(b));
  return b;
}

}  // namespace

// ---- Task 4 internal prediction & replay entry points ----

StandDown PreparePredictedConstantsMultiPass(VulkanCommandProcessor& cp, u32 swap, u32 extra_count,
                                             float single_t, std::vector<PatchedBind>& out_binds,
                                             u64& out_pass_stride) {
  out_binds.clear();
  out_pass_stride = 0;
  if (!Enabled() || g_finished) {
    return StandDown::kOff;
  }
  if (extra_count == 0) extra_count = 1;
  if (extra_count > neutral::kMaxExtraPasses) extra_count = neutral::kMaxExtraPasses;

  UnitState& s = St();
  KeptTick& tk = s.tick;
  if (tk.cache_clear) {
    return StandDown::kCacheClear;
  }
  if (tk.pool_reset || tk.readback_destroyed) {
    return StandDown::kPassFailed;
  }
  CaptureSlot& cn = s.caps[swap % kCaptureSlots];
  if (!neutral::SlotValidFor(cn.swap, swap, 0) || cn.draws.size() != tk.draws.size()) {
    return StandDown::kPassFailed;
  }
  CaptureSlot& cp1 = s.caps[(swap + 2) % kCaptureSlots];
  if (!neutral::SlotValidFor(cp1.swap, swap, 1)) {
    ++s.pred.noprevtick;
    return StandDown::kNoPrevTick;
  }
  const CaptureSlot& cp2 = s.caps[(swap + 1) % kCaptureSlots];
  const u32 prev_parity = (swap + 1) & 1;
  const f64 damp = Latch().damp;
  const bool have_pp = damp < 1.0 && neutral::SlotValidFor(cp2.swap, swap, 2) &&
                       neutral::SlotValidFor(s.partners_swap[prev_parity], swap, 1);

  BuildViews(s.views[0], cn);
  BuildViews(s.views[1], cp1);
  if (have_pp) BuildViews(s.views[2], cp2);
  const std::vector<neutral::DrawConsts>& vn = s.views[0];
  const std::vector<neutral::DrawConsts>& vp = s.views[1];

  std::vector<u32>& partner = s.partners[swap & 1];
  const size_t partner_cap = partner.capacity();
  const size_t cs_cap = s.pair_scratch.cur_sorted.capacity();
  const size_t ps_cap = s.pair_scratch.prev_sorted.capacity();
  const size_t cd_s_cap = s.pair_scratch.cands.capacity();
  neutral::PairByConstants(vn, vp, partner, s.pair_scratch);
  Grew(partner, partner_cap);
  Grew(s.pair_scratch.cur_sorted, cs_cap);
  Grew(s.pair_scratch.prev_sorted, ps_cap);
  Grew(s.pair_scratch.cands, cd_s_cap);
  s.partners_swap[swap & 1] = swap;

  if (!cn.cam_computed) {
    const size_t tcap = s.cam_scratch.table.capacity();
    const size_t ucap = s.cam_scratch.used_slots.capacity();
    cn.have_cam = neutral::SelectCamera(vn, cn.cam, s.cam_scratch);
    Grew(s.cam_scratch.table, tcap);
    Grew(s.cam_scratch.used_slots, ucap);
    cn.cam_computed = true;
  }
  if (!cp1.cam_computed) {
    const size_t tcap = s.cam_scratch.table.capacity();
    const size_t ucap = s.cam_scratch.used_slots.capacity();
    cp1.have_cam = neutral::SelectCamera(vp, cp1.cam, s.cam_scratch);
    Grew(s.cam_scratch.table, tcap);
    Grew(s.cam_scratch.used_slots, ucap);
    cp1.cam_computed = true;
  }
  if (!cn.have_cam || !cp1.have_cam) {
    return StandDown::kNoCamera;
  }
  constexpr f32 kCameraCutThreshold = 3.0f;
  constexpr f32 kDrawStepThreshold = 2.0f;
  const f32 camera_step = neutral::CameraStep(cn.cam, cp1.cam);
  if (neutral::IsCut(camera_step, kCameraCutThreshold)) {
    return StandDown::kCut;
  }

  const f32 t0 = detail::PassFraction(0, extra_count, single_t);
  const bool use_damp = damp < 1.0 && have_pp;
  const std::vector<u32>& prev_partner = s.partners[prev_parity];
  auto group_damp_for = [&](size_t i, u32 j, f64 out_gd[neutral::kPredGroupCount]) {
    for (u32 g = 0; g < neutral::kPredGroupCount; ++g) out_gd[g] = 1.0;
    if (!use_damp || j >= prev_partner.size()) return;
    const u32 k = prev_partner[j];
    if (k == neutral::kNoPartner || k >= cp2.draws.size()) return;
    const DrawCap& c = cn.draws[i];
    const DrawCap& pc = cp1.draws[j];
    const DrawCap& ppc = cp2.draws[k];
    for (u32 g = 0; g < neutral::kPredGroupCount; ++g) {
      const u32 whole = ((c.used >> (4 * g)) & 0xFu) & ((pc.used >> (4 * g)) & 0xFu) &
                        ((ppc.used >> (4 * g)) & 0xFu);
      if (whole == 0xFu) {
        out_gd[g] = neutral::DampFor(&c.regs[g * 16], &pc.regs[g * 16], &ppc.regs[g * 16], 16, damp);
      }
    }
  };

  const f64 cam_damp = (use_damp && cp2.cam_computed && cp2.have_cam)
                           ? neutral::DampFor(cn.cam, cp1.cam, cp2.cam, 16, damp)
                           : 1.0;

  const size_t n = vn.size();
  const size_t bits_cap = s.pred_bits.capacity();
  const size_t cd_cap = s.copy_draws.capacity();
  s.pred_bits.resize(n * neutral::kPredFloatCount);
  s.copy_draws.clear();
  u32 tick_paired = 0;
  for (size_t i = 0; i < n; ++i) {
    const DrawNote& dn = tk.draws[i];
    const DrawCap& c = cn.draws[i];
    neutral::CopyDraw cd{dn.vconst_id, dn.block, partner[i] != neutral::kNoPartner, 0, nullptr};
    if (cd.paired) {
      const u32 j = partner[i];
      const DrawCap& pc = cp1.draws[j];
      ++tick_paired;
      const f32 step = neutral::DrawStep(vn[i], vp[j]);
      u32 rows = 0;
      if (step <= kDrawStepThreshold) {
        for (u32 r = 0; r < neutral::kPredRegCount; ++r) {
          if ((c.used & pc.used & (u32{1} << r)) && c.packed[r] != UINT32_MAX) {
            rows |= (u32{1} << r);
          }
        }
      }
      if (rows) {
        f64 gd[neutral::kPredGroupCount];
        group_damp_for(i, j, gd);
        u32* out = &s.pred_bits[i * neutral::kPredFloatCount];
        for (u32 r = 0; r < neutral::kPredRegCount; ++r) {
          if (!(rows & (u32{1} << r))) continue;
          const f32 tr = t0 * static_cast<f32>(gd[r >> 2]);
          for (u32 k = 0; k < 4; ++k) {
            out[r * 4 + k] =
                neutral::PredictBits(RegBits(c.regs, r * 4 + k), RegBits(pc.regs, r * 4 + k), tr);
          }
        }
        cd.rows = rows;
        cd.pred = out;
      }
    } else {
      const u32 fb_rows = neutral::CameraFallbackRows(c.regs, c.used, c.packed, cn.cam);
      if (fb_rows) {
        u32* out = &s.pred_bits[i * neutral::kPredFloatCount];
        neutral::PredictCameraFallbackRows(cn.cam, cp1.cam, fb_rows,
                                           t0 * static_cast<f32>(cam_damp), out);
        cd.paired = true;
        cd.rows = fb_rows;
        cd.pred = out;
      }
    }
    s.copy_draws.push_back(cd);
  }
  Grew(s.pred_bits, bits_cap);
  Grew(s.copy_draws, cd_cap);

  neutral::CopyCounts counts;
  const size_t order_cap = s.copy_order.capacity();
  const size_t defs_cap = s.copy_defs.capacity();
  neutral::PlanCopies(s.copy_draws, s.copy_order, s.copy_defs, counts);
  Grew(s.copy_order, order_cap);
  Grew(s.copy_defs, defs_cap);
  ++s.pred.ticks;
  s.pred.paired += tick_paired;
  s.pred.conflict += counts.conflict;
  s.pred.unpaired += counts.unpaired;
  s.pred.no_block += counts.no_block;
  s.pred.no_rows += counts.no_rows;

  const gpu::vulkan::VulkanDevice* vulkan_device = CpAccess::Device(cp);
  const VkDescriptorSetLayout constants_layout = CpAccess::ConstantsDescriptorSetLayout(cp);
  if (!vulkan_device || constants_layout == VK_NULL_HANDLE) {
    return StandDown::kPassFailed;
  }

  const u64 min_align = std::max<u64>(
      16, static_cast<u64>(vulkan_device->GetProperties().minUniformBufferOffsetAlignment));
  const size_t map_cap = s.copy_map.capacity();
  s.copy_map.clear();
  u64 copy_bytes = 0;
  for (const neutral::CopyDef& def : s.copy_defs) {
    const DrawNote& dn = tk.draws[def.draw];
    if (dn.vc_cpu_offset == SIZE_MAX || dn.vc_size == 0 || dn.vc_size > kMaxFloatConstantsSize ||
        dn.vc_cpu_offset + dn.vc_size > tk.vc_cpu_buf.size()) {
      continue;
    }
    const u64 dst = neutral::AlignUpU64(copy_bytes, min_align);
    if (dst == UINT64_MAX || dst > UINT64_MAX - dn.vc_size) {
      return StandDown::kPassFailed;
    }
    copy_bytes = dst + dn.vc_size;
    s.copy_map.push_back(CopyMapEntry{def.address, dst, def.draw});
  }
  Grew(s.copy_map, map_cap);

  if (s.copy_map.empty()) {
    return StandDown::kNone;
  }

  const u64 pass_stride = neutral::AlignUpU64(copy_bytes, min_align);
  if (pass_stride == UINT64_MAX || pass_stride > UINT64_MAX / extra_count) {
    return StandDown::kPassFailed;
  }
  const u64 written_bytes = pass_stride * extra_count;
  const u64 final_last_dst = static_cast<u64>(extra_count - 1) * pass_stride + s.copy_map.back().dst;
  if (final_last_dst > UINT32_MAX || final_last_dst > UINT64_MAX - kMaxFloatConstantsSize) {
    return StandDown::kPassFailed;
  }
  const u64 needed_bytes = std::max(written_bytes, final_last_dst + kMaxFloatConstantsSize);

  PassObjects& o = s.obj;
  o.vulkan_device = vulkan_device;
  bool buf_reallocated = false;
  const bool buf_ready = o.pred_const_buf.Ensure(vulkan_device, needed_bytes, buf_reallocated);
  if (buf_reallocated) {
    o.DestroyPatchedConstDescriptors(vulkan_device);
  }
  if (!buf_ready) {
    return StandDown::kPassFailed;
  }
  if (!neutral::UboSliceFits(final_last_dst, kMaxFloatConstantsSize, o.pred_const_buf.size)) {
    return StandDown::kPassFailed;
  }

  const size_t stage_cap = s.ring_stage.capacity();
  s.ring_stage.resize(static_cast<size_t>(written_bytes));
  Grew(s.ring_stage, stage_cap);

  for (u32 pass_idx = 0; pass_idx < extra_count; ++pass_idx) {
    const f32 t_p = detail::PassFraction(pass_idx, extra_count, single_t);
    const u64 pass_base = static_cast<u64>(pass_idx) * pass_stride;
    for (const CopyMapEntry& entry : s.copy_map) {
      const DrawNote& dn = tk.draws[entry.def_draw];
      const u64 slice_off = pass_base + entry.dst;
      if (!neutral::UboSliceFits(slice_off, kMaxFloatConstantsSize, o.pred_const_buf.size)) {
        return StandDown::kPassFailed;
      }
      u8* block_out = s.ring_stage.data() + slice_off;
      std::memcpy(block_out, tk.vc_cpu_buf.data() + dn.vc_cpu_offset, dn.vc_size);
      const neutral::CopyDraw& cd = s.copy_draws[entry.def_draw];
      const DrawCap& c = cn.draws[entry.def_draw];
      if (pass_idx == 0) {
        detail::ApplyPredRowsToPackedBlock(block_out, dn.vc_size, cd.rows, c.packed, cd.pred);
      } else {
        const u32 j = partner[entry.def_draw];
        u32 pass_pred[neutral::kPredFloatCount];
        if (j != neutral::kNoPartner) {
          const DrawCap& pc = cp1.draws[j];
          f64 gd[neutral::kPredGroupCount];
          group_damp_for(entry.def_draw, j, gd);
          for (u32 r = 0; r < neutral::kPredRegCount; ++r) {
            if (!(cd.rows & (u32{1} << r))) continue;
            const f32 tr = t_p * static_cast<f32>(gd[r >> 2]);
            for (u32 k = 0; k < 4; ++k) {
              pass_pred[r * 4 + k] =
                  neutral::PredictBits(RegBits(c.regs, r * 4 + k), RegBits(pc.regs, r * 4 + k), tr);
            }
          }
        } else {
          neutral::PredictCameraFallbackRows(cn.cam, cp1.cam, cd.rows,
                                             t_p * static_cast<f32>(cam_damp), pass_pred);
        }
        detail::ApplyPredRowsToPackedBlock(block_out, dn.vc_size, cd.rows, c.packed, pass_pred);
      }
    }
  }

  std::memcpy(o.pred_const_buf.mapped, s.ring_stage.data(), static_cast<size_t>(written_bytes));
  gpu::vulkan::objects::FlushMappedMemoryRange(vulkan_device, o.pred_const_buf.memory,
                                               o.pred_const_buf.memory_type, 0,
                                               o.pred_const_buf.memory_size, written_bytes);

  const size_t binds_cap = out_binds.capacity();
  for (const ConstantsBindRec& bind : tk.const_binds) {
    if (bind.vconst_id == 0) continue;
    const auto it = std::lower_bound(
        s.copy_map.begin(), s.copy_map.end(), bind.vconst_id,
        [](const CopyMapEntry& e, u64 id) { return e.vconst_id < id; });
    if (it == s.copy_map.end() || it->vconst_id != bind.vconst_id) continue;

    PatchedConstSetKey key;
    key.buffers = bind.key_buffers;
    key.buffers[SPIRVShaderTranslator::kConstantBufferFloatVertex] = o.pred_const_buf.buffer;
    bool all_valid = true;
    for (VkBuffer b : key.buffers) {
      if (b == VK_NULL_HANDLE) {
        all_valid = false;
        break;
      }
    }
    if (!all_valid) continue;

    VkDescriptorSet patched_set =
        GetOrCreatePatchedConstantsSet(vulkan_device, constants_layout, key);
    if (patched_set == VK_NULL_HANDLE) {
      out_binds.clear();
      return StandDown::kPassFailed;
    }
    out_binds.push_back(PatchedBind{bind.sub_idx, bind.cmd_elem_offset, patched_set,
                                    static_cast<u32>(it->dst)});
  }
  Grew(out_binds, binds_cap);
  out_pass_stride = pass_stride;
  return StandDown::kNone;
}

bool PreparePredictedConstants(VulkanCommandProcessor& cp, float t,
                               std::vector<PatchedBind>& out_binds) {
  if (!Enabled() || g_finished) {
    out_binds.clear();
    return false;
  }
  u64 unused_stride = 0;
  return PreparePredictedConstantsMultiPass(cp, St().tick.swap, 1, t, out_binds, unused_stride) ==
         StandDown::kNone;
}

void ReplayTickDrawsForPass(VulkanCommandProcessor& cp, VkCommandBuffer cmd,
                            const std::vector<PatchedBind>& binds, u64 pass_byte_offset) {
  if (!Enabled() || g_finished || cmd == VK_NULL_HANDLE) {
    return;
  }
  UnitState& s = St();
  const KeptTick& t = s.tick;
  if (t.cache_clear || t.pool_reset || t.readback_destroyed) {
    return;
  }
  CpAccess::ReadbackSet(cp, s.readback_now);

  size_t bind_cursor = 0;
  for (u32 sub_idx = 0; sub_idx < t.lists; ++sub_idx) {
    const KeptSubmission& k = t.submissions[sub_idx];
    while (bind_cursor < binds.size() && binds[bind_cursor].sub_idx < sub_idx) {
      ++bind_cursor;
    }
    size_t sub_bind_end = bind_cursor;
    while (sub_bind_end < binds.size() && binds[sub_bind_end].sub_idx == sub_idx) {
      ++sub_bind_end;
    }

    detail::ReplaySubContext rctx{};
    rctx.binds_begin = sub_bind_end > bind_cursor ? binds.data() + bind_cursor : nullptr;
    rctx.binds_count = sub_bind_end - bind_cursor;
    rctx.bind_cursor = 0;
    rctx.pass_byte_offset = pass_byte_offset;
    rctx.sub_readback = &k.readback;
    rctx.now_readback = &s.readback_now;
    rctx.tick_released_readback = &t.released_readback;
    rctx.redirected_count = &s.pred.redirected;

    DeferredCommandBuffer::ReplayHooks hooks{};
    hooks.rewrite_constants_set = &detail::RewriteConstantsSetForBind;
    hooks.skip_copy_buffer = &detail::ShouldSkipCopyBuffer;
    hooks.user = &rctx;

    DeferredCommandBuffer::ExecuteSlice(cp, cmd, k.stream.data(), k.stream.size(), k.segment_copies,
                                        &hooks);
    bind_cursor = sub_bind_end;
  }
}

void ReplayTickDraws(VulkanCommandProcessor& cp, VkCommandBuffer cmd,
                     const std::vector<PatchedBind>& binds) {
  ReplayTickDrawsForPass(cp, cmd, binds, 0);
}

// ---- Task 5 state save / rewind / restore & fence drain entry points ----

bool TakeStartSave(VulkanCommandProcessor& cp, VkCommandBuffer cmd) {
  if (!Enabled() || g_finished || cmd == VK_NULL_HANDLE) {
    return false;
  }
  UnitState& s = St();
  if (!s.tick_kept) {
    return false;
  }
  if (!s.start_save_pending) {
    PrepareStartSave(cp, s.tick.swap);
    if (!s.start_save_pending) {
      return false;
    }
  }
  s.start_save_pending = false;

  const gpu::vulkan::VulkanDevice* vulkan_device = CpAccess::Device(cp);
  VulkanSharedMemory* shm_owner = CpAccess::Shm(cp);
  VulkanTextureCache* tc = CpAccess::Tc(cp);
  if (!vulkan_device || !shm_owner) {
    return false;
  }
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkPipelineStageFlags guest_stages = CpAccess::GuestShaderStages(cp);

  PassObjects& o = s.obj;
  PassScratch& sc = s.scratch;
  const VkBuffer shm_buf = shm_owner->GetBuffer();
  const bool have_ranges =
      shm_buf != VK_NULL_HANDLE && !s.start_ranges.empty() &&
      o.start_resolve_buf.buffer != VK_NULL_HANDLE;
  VkBuffer scaled_buf = tc ? tc->GetScaledResolveBuffer() : VK_NULL_HANDLE;
  const bool have_scaled =
      scaled_buf != VK_NULL_HANDLE && !s.start_scaled_copies.empty() &&
      o.start_scaled_buf.buffer != VK_NULL_HANDLE;

  bool have_texs = false;
  if (o.start_tex_buf.buffer != VK_NULL_HANDLE && s.start_tex_bytes > 0) {
    for (const StartTexRec& x : s.start_tex) {
      if (x.image != VK_NULL_HANDLE && x.layout != VK_IMAGE_LAYOUT_UNDEFINED && x.bytes > 0) {
        have_texs = true;
        break;
      }
    }
  }

  const VkPipelineStageFlags shm_rw_stages = VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | guest_stages |
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                             VK_PIPELINE_STAGE_TRANSFER_BIT;
  const VkAccessFlags shm_write_access =
      VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  const VkPipelineStageFlags scaled_rw_stages =
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;

  BarrierBatch barriers(sc.buf_barriers, sc.img_barriers);

  // Pre-copy barriers: make prior writes visible to transfer reads and protect staging buffers
  // against both WAR (previous rewind read) and WAW (previous stood-down TakeStartSave write).
  constexpr VkAccessFlags kStagingPreSrcAccess =
      VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  if (have_ranges) {
    barriers.PushBuffer(shm_buf, 0, VK_WHOLE_SIZE, shm_rw_stages, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        shm_write_access, VK_ACCESS_TRANSFER_READ_BIT);
    barriers.PushBuffer(o.start_resolve_buf.buffer, 0, VK_WHOLE_SIZE,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        kStagingPreSrcAccess, VK_ACCESS_TRANSFER_WRITE_BIT);
  }
  if (have_scaled) {
    barriers.PushBuffer(scaled_buf, 0, VK_WHOLE_SIZE, scaled_rw_stages,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, shm_write_access,
                        VK_ACCESS_TRANSFER_READ_BIT);
    barriers.PushBuffer(o.start_scaled_buf.buffer, 0, VK_WHOLE_SIZE,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        kStagingPreSrcAccess, VK_ACCESS_TRANSFER_WRITE_BIT);
  }
  if (have_texs) {
    barriers.PushBuffer(o.start_tex_buf.buffer, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, kStagingPreSrcAccess,
                        VK_ACCESS_TRANSFER_WRITE_BIT);
    sc.barrier_dedup.clear();
    for (const StartTexRec& x : s.start_tex) {
      if (x.image == VK_NULL_HANDLE || x.layout == VK_IMAGE_LAYOUT_UNDEFINED || x.bytes == 0) {
        continue;
      }
      if (!AddDedupImage(sc.barrier_dedup, x.image)) continue;
      VkPipelineStageFlags src_stage = x.stage_mask;
      VkAccessFlags src_access = x.access_mask;
      if (src_stage == 0) {
        StageAndAccessForLayout(x.layout, x.aspect, guest_stages, src_stage, src_access);
      }
      barriers.PushImage(x.image, x.aspect, src_stage, VK_PIPELINE_STAGE_TRANSFER_BIT, src_access,
                         VK_ACCESS_TRANSFER_READ_BIT, x.layout,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    }
  }
  barriers.Flush(dfn, cmd);

  // Copies into start staging buffers.
  if (have_ranges) {
    for (const neutral::MergedRange& m : s.start_ranges) {
      VkBufferCopy region{};
      region.srcOffset = m.address;
      region.dstOffset = m.offset;
      region.size = m.length;
      dfn.vkCmdCopyBuffer(cmd, shm_buf, o.start_resolve_buf.buffer, 1, &region);
    }
  }
  if (have_scaled) {
    for (const detail::VulkanScaledCopy& c : s.start_scaled_copies) {
      VkBufferCopy region{};
      region.srcOffset = c.scaled_offset;
      region.dstOffset = c.packed_offset;
      region.size = c.length;
      dfn.vkCmdCopyBuffer(cmd, scaled_buf, o.start_scaled_buf.buffer, 1, &region);
    }
  }
  if (have_texs) {
    for (const StartTexRec& x : s.start_tex) {
      if (x.image == VK_NULL_HANDLE || x.layout == VK_IMAGE_LAYOUT_UNDEFINED || x.bytes == 0) {
        continue;
      }
      VkBufferImageCopy region{};
      region.bufferOffset = x.start_offset;
      region.bufferRowLength = 0;
      region.bufferImageHeight = 0;
      region.imageSubresource.aspectMask = x.aspect;
      region.imageSubresource.mipLevel = x.mip_level;
      region.imageSubresource.baseArrayLayer = x.array_layer;
      region.imageSubresource.layerCount = 1;
      region.imageOffset = {0, 0, 0};
      region.imageExtent = x.extent;
      dfn.vkCmdCopyImageToBuffer(cmd, x.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 o.start_tex_buf.buffer, 1, &region);
    }
  }

  // Post-copy barriers: restore source layouts and make start buffers visible for pass rewind.
  if (have_ranges) {
    barriers.PushBuffer(shm_buf, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_TRANSFER_BIT, shm_rw_stages,
                        VK_ACCESS_TRANSFER_READ_BIT, shm_write_access);
    barriers.PushBuffer(o.start_resolve_buf.buffer, 0, VK_WHOLE_SIZE,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
  }
  if (have_scaled) {
    barriers.PushBuffer(scaled_buf, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        scaled_rw_stages, VK_ACCESS_TRANSFER_READ_BIT, shm_write_access);
    barriers.PushBuffer(o.start_scaled_buf.buffer, 0, VK_WHOLE_SIZE,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
  }
  if (have_texs) {
    barriers.PushBuffer(o.start_tex_buf.buffer, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT);
    sc.barrier_dedup.clear();
    for (const StartTexRec& x : s.start_tex) {
      if (x.image == VK_NULL_HANDLE || x.layout == VK_IMAGE_LAYOUT_UNDEFINED || x.bytes == 0) {
        continue;
      }
      if (!AddDedupImage(sc.barrier_dedup, x.image)) continue;
      VkPipelineStageFlags dst_stage = x.stage_mask;
      VkAccessFlags dst_access = x.access_mask;
      if (dst_stage == 0) {
        StageAndAccessForLayout(x.layout, x.aspect, guest_stages, dst_stage, dst_access);
      }
      barriers.PushImage(x.image, x.aspect, VK_PIPELINE_STAGE_TRANSFER_BIT, dst_stage,
                         VK_ACCESS_TRANSFER_READ_BIT, dst_access,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, x.layout);
    }
  }
  barriers.Flush(dfn, cmd);

  s.start_swap = s.tick.swap;
  return true;
}

bool RecordPrePassSaveAndRewind(VulkanCommandProcessor& cp, VkCommandBuffer cmd, bool is_first_pass,
                                PassState& ps) {
  using neutral::PassBlock;
  if (!Enabled() || g_finished || cmd == VK_NULL_HANDLE) {
    if (is_first_pass) {
      ps.Clear();
      ps.block = PassBlock::kStopped;
    }
    return false;
  }

  UnitState& s = St();
  KeptTick& tk = s.tick;
  PassObjects& o = s.obj;
  PassScratch& sc = s.scratch;

  const gpu::vulkan::VulkanDevice* vulkan_device = CpAccess::Device(cp);
  VulkanSharedMemory* shm_owner = CpAccess::Shm(cp);
  VulkanRenderTargetCache* rtc = CpAccess::Rtc(cp);
  VulkanTextureCache* tc = CpAccess::Tc(cp);
  if (!vulkan_device || !shm_owner || !rtc || !tc) {
    if (is_first_pass) {
      ps.Clear();
      ps.block = PassBlock::kObjects;
    }
    return false;
  }
  o.vulkan_device = vulkan_device;
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkPipelineStageFlags guest_stages = CpAccess::GuestShaderStages(cp);
  const VkBuffer shm_buf = shm_owner->GetBuffer();
  const VkBuffer scaled_buf = tc->GetScaledResolveBuffer();

  if (is_first_pass) {
    ps.Clear();
    const u32 swap = tk.swap;
    ps.swap = swap;

    if (tk.cache_clear) {
      ps.block = PassBlock::kCacheClear;
      return false;
    }
    if (tk.pool_reset || tk.readback_destroyed || tk.texture_destroyed || tk.rt_destroyed) {
      ps.block = PassBlock::kObjects;
      return false;
    }

    u32 sx = 1, sy = 1;
    CpAccess::Scale(cp, sx, sy);
    if (!neutral::ScaleOffered(sx, sy)) {
      ps.block = PassBlock::kScale;
      return false;
    }
    const u32 area = sx * sy;

    // 1) Shared memory ranges.
    const size_t rin_cap = sc.ranges_in.capacity();
    sc.ranges_in.assign(tk.ranges.begin(), tk.ranges.end());
    Grew(sc.ranges_in, rin_cap);
    const size_t sr_cap = ps.shm_ranges.capacity();
    ps.shm_bytes = neutral::MergeRanges(sc.ranges_in, ps.shm_ranges);
    Grew(ps.shm_ranges, sr_cap);

    // 2) Scaled resolve ranges (eliding swap-only frontbuffer ranges).
    const size_t sin_cap = sc.scaled_in.capacity();
    sc.scaled_in.clear();
    for (const neutral::GuestRange& r : tk.scaled_ranges) {
      if (IsSwapOnlyScaledRange(tc, tk, r, s.swap_in, s.swap_in_swap, swap)) continue;
      sc.scaled_in.push_back(r);
    }
    Grew(sc.scaled_in, sin_cap);
    const size_t sm_cap = sc.scaled_merged.capacity();
    ps.scaled_bytes = neutral::MergeRanges(sc.scaled_in, sc.scaled_merged) * area;
    Grew(sc.scaled_merged, sm_cap);

    // 3) Uploaded texture subresources.
    u32 not_copyable = 0;
    u64 tex_bytes = 0;
    for (const TexUploadRec& u : tk.tex_uploads) {
      if (u.image == VK_NULL_HANDLE) continue;
      VkImageLayout cur_layout = VK_IMAGE_LAYOUT_UNDEFINED;
      VkPipelineStageFlags cur_stage = 0;
      VkAccessFlags cur_access = 0;
      bool is_swap_s = false, is_guest_s = false;
      if (!TcAccess::FindTextureUsage(*tc, u.image, cur_layout, cur_stage, cur_access, is_swap_s,
                                      is_guest_s) ||
          cur_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        ++not_copyable;
        continue;
      }

      VkImageLayout first_start_layout = u.start_layout;
      for (const TexImageFirstState& st : tk.tex_image_states) {
        if (st.image == u.image) {
          first_start_layout = st.start_layout;
          break;
        }
      }

      PassState::TexEntry te{};
      te.image = u.image;
      te.format = u.format;
      te.extent = u.extent;
      te.mip_level = u.mip_level;
      te.array_layer = u.array_layer;
      te.aspect = u.aspect;
      te.start_layout = first_start_layout;
      te.end_layout = cur_layout;
      te.end_stage_mask = NonZeroStage(cur_stage, guest_stages);
      te.end_access_mask = cur_access;
      te.skip_contents = IsSwapOnlyImage(tc, tk, u.image, s.swap_in, s.swap_in_swap, swap);
      if (!te.skip_contents) {
        const u64 slice_bytes = detail::ComputeTexSliceBytes(u.format, u.extent, u.aspect);
        if (slice_bytes == 0) {
          ++not_copyable;
          continue;
        }
        const u64 off = neutral::AlignUpU64(tex_bytes, detail::kTexBufferOffsetAlignment);
        if (off == UINT64_MAX || off > UINT64_MAX - slice_bytes) {
          ps.block = PassBlock::kRangeCap;
          return false;
        }
        te.end_buf_offset = off;
        te.bytes = slice_bytes;
        tex_bytes = off + slice_bytes;
        te.needs_start_rewind = neutral::VkTexNeedsStartRewind(
            first_start_layout == VK_IMAGE_LAYOUT_UNDEFINED,
            first_start_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
      }
      const size_t tcap = ps.textures.capacity();
      ps.textures.push_back(te);
      Grew(ps.textures, tcap);
    }
    ps.tex_bytes = tex_bytes;

    // 4) Start-save coverage checks (matching D3D12 Batch 4 rules).
    const bool have_start = s.start_swap == swap;
    u32 missing_ranges = 0;
    u32 missing_scaled = 0;
    u32 missing_texs = 0;
    if (have_start) {
      missing_ranges = neutral::CountUncoveredRanges(s.start_ranges, ps.shm_ranges);
      missing_scaled = neutral::CountUncoveredRanges(s.start_scaled, sc.scaled_merged);
      if (!sc.scaled_merged.empty() && s.start_scaled_incomplete && missing_scaled == 0) {
        missing_scaled = 1;
      }

      const size_t hcap = s.keys_have.capacity();
      const size_t ncap = s.keys_need.capacity();
      s.keys_have.clear();
      for (const StartTexRec& st : s.start_tex) {
        if (st.image == VK_NULL_HANDLE || st.bytes == 0) continue;
        s.keys_have.push_back(
            neutral::TexKey{VkImageToKey(st.image), PackVkTexSub(st.mip_level, st.array_layer)});
      }
      s.keys_need.clear();
      for (const PassState::TexEntry& te : ps.textures) {
        if (!te.skip_contents && te.needs_start_rewind) {
          s.keys_need.push_back(
              neutral::TexKey{VkImageToKey(te.image), PackVkTexSub(te.mip_level, te.array_layer)});
        }
      }
      Grew(s.keys_have, hcap);
      Grew(s.keys_need, ncap);
      ps.any_tex_rewind = !s.keys_need.empty();
      missing_texs = neutral::CountMissingTextures(s.keys_have, s.keys_need);

      if (missing_texs == 0 && ps.any_tex_rewind) {
        for (PassState::TexEntry& te : ps.textures) {
          if (te.skip_contents || !te.needs_start_rewind) continue;
          const neutral::TexKey need_key{VkImageToKey(te.image),
                                         PackVkTexSub(te.mip_level, te.array_layer)};
          // Map key index back to the exact s.start_tex entry (skipping nulled entries).
          size_t compact_idx = 0;
          const size_t target_idx = neutral::FindTexture(s.keys_have, need_key);
          for (const StartTexRec& st : s.start_tex) {
            if (st.image == VK_NULL_HANDLE || st.bytes == 0) continue;
            if (compact_idx == target_idx) {
              te.start_buf_offset = st.start_offset;
              break;
            }
            ++compact_idx;
          }
        }
      }
    }

    neutral::PassFacts facts;
    facts.no_start_save = !have_start && !s.start_over_cap;
    facts.start_save_missing = missing_ranges != 0 || missing_scaled != 0 || missing_texs != 0;
    facts.range_cap = s.start_over_cap || !neutral::RangeBytesAllowed(ps.shm_bytes) ||
                      !neutral::TextureBytesAllowed(ps.tex_bytes, area) ||
                      !neutral::ScaledBytesAllowed(ps.scaled_bytes);
    facts.not_copyable = not_copyable != 0;
    const PassBlock first_block = neutral::FirstBlock(facts);
    if (first_block != PassBlock::kNone) {
      ps.block = first_block;
      return false;
    }

    // 5) Plan scaled resolve copies against Vulkan's single scaled_resolve_buffer_.
    if (!sc.scaled_merged.empty()) {
      VkBuffer sbuf = VK_NULL_HANDLE;
      u64 sbuf_size = 0;
      bool sparse = false;
      u32 gran_log2 = UINT32_MAX;
      const u64* alloc_bits = nullptr;
      size_t alloc_words = 0;
      TcAccess::ScaledResolveInfo(*tc, sbuf, sbuf_size, sparse, gran_log2, alloc_bits, alloc_words);
      u64 pass_clipped = 0;
      const size_t sccap = ps.scaled_copies.capacity();
      if (sbuf == VK_NULL_HANDLE ||
          !detail::PlanVulkanScaledCopies(sc.scaled_merged, &s.start_scaled, area, sbuf_size,
                                          sparse, gran_log2, alloc_bits, alloc_words,
                                          ps.scaled_copies, pass_clipped) ||
          pass_clipped > 0) {
        ps.block = PassBlock::kStartSaveMissing;
        return false;
      }
      Grew(ps.scaled_copies, sccap);
    }

    if ((!ps.shm_ranges.empty() && o.start_resolve_buf.buffer == VK_NULL_HANDLE) ||
        (!ps.scaled_copies.empty() && o.start_scaled_buf.buffer == VK_NULL_HANDLE) ||
        (ps.any_tex_rewind && o.start_tex_buf.buffer == VK_NULL_HANDLE)) {
      ps.block = PassBlock::kNoStartSave;
      return false;
    }

    // 6) Host RTs (kHostRenderTargets) or EDRAM buffer (kPixelShaderInterlock).
    for (StagingRtImage& st : o.staging_rt_images) {
      st.in_use = false;
    }
    if (RtcAccess::IsHostRenderTargetsPath(*rtc)) {
      RtcAccess::LiveRts(*rtc, sc.live_rts);
      s.cur_cleared_rts.clear();
      const bool have_prev_cleared = swap > 0 && s.prev_cleared_swap == swap - 1u;
      auto was_prev_cleared = [&](VkImage img) -> bool {
        if (!have_prev_cleared) return false;
        for (VkImage p : s.prev_cleared_rts) {
          if (p == img) return true;
        }
        return false;
      };

      for (const RtUseRec& use : tk.rt_uses) {
        if (use.image == VK_NULL_HANDLE) {
          ps.block = PassBlock::kObjects;
          return false;
        }
        const LiveRtInfo* live = nullptr;
        for (const LiveRtInfo& lr : sc.live_rts) {
          if (lr.image == use.image) {
            live = &lr;
            break;
          }
        }
        if (!live || live->current_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
          ps.block = PassBlock::kObjects;
          return false;
        }

        PassState::RtEntry re{};
        re.image = live->image;
        re.format = live->format;
        re.extent = live->extent;
        re.samples = live->samples;
        re.aspect = live->aspect;
        re.start_layout = use.start_layout;
        re.end_layout = live->current_layout;
        re.end_stage_mask = live->current_stage_mask;
        re.end_access_mask = live->current_access_mask;
        if (re.end_stage_mask == 0) {
          StageAndAccessForLayout(re.end_layout, re.aspect, guest_stages, re.end_stage_mask,
                                  re.end_access_mask);
        }

        bool elide_contents = !live->owns_edram;
        if (!elide_contents && use.first_use == 1u) {
          const u32 band_top = live->have_band ? live->owned_top : 0u;
          const u32 band_bottom = live->have_band ? live->owned_bottom : live->extent.height;
          const bool covers_owned =
              band_top < band_bottom && use.clear_min_row <= band_top &&
              use.clear_max_row >= band_bottom;
          if (covers_owned) {
            const size_t ccap = s.cur_cleared_rts.capacity();
            s.cur_cleared_rts.push_back(live->image);
            Grew(s.cur_cleared_rts, ccap);
            if (was_prev_cleared(live->image)) {
              elide_contents = true;
            }
          }
        }

        if (!elide_contents) {
          (void)detail::ChooseRtCopyBand(live->samples, live->extent.height, live->have_band,
                                         live->owned_top, live->owned_bottom, re.copy_y,
                                         re.copy_height);
          re.staging_idx = AcquireStagingRtImage(vulkan_device, live->image, live->format,
                                                 live->extent, live->samples, live->aspect);
          if (re.staging_idx == SIZE_MAX) {
            ps.block = PassBlock::kObjects;
            return false;
          }
        }

        const size_t rcap = ps.rts.capacity();
        ps.rts.push_back(re);
        Grew(ps.rts, rcap);
      }
      s.prev_cleared_rts.swap(s.cur_cleared_rts);
      s.prev_cleared_swap = swap;
    } else {
      VkBuffer edram_buf = VK_NULL_HANDLE;
      u64 edram_bytes = 0;
      VkPipelineStageFlags edram_stage = 0;
      VkAccessFlags edram_access = 0;
      RtcAccess::EdramInfo(*rtc, edram_buf, edram_bytes, edram_stage, edram_access);
      if (edram_buf != VK_NULL_HANDLE && edram_bytes > 0) {
        ps.save_edram = true;
        ps.edram_buffer = edram_buf;
        ps.edram_bytes = edram_bytes;
        ps.edram_end_stage_mask =
            NonZeroStage(edram_stage, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        ps.edram_end_access_mask = edram_access;
      }
    }

    // 7) Ensure end-save staging buffers (deferring any replaced allocations safely).
    const u64 retire_sub =
        std::max(cp.GetCompletedSubmission(),
                 cp.GetCurrentSubmission() > 0 ? (cp.GetCurrentSubmission() - 1) : 0);
    if (!o.end_resolve_buf.Ensure(vulkan_device, ps.shm_bytes, &o.retired_buffers, retire_sub) ||
        (!ps.scaled_copies.empty() &&
         !o.end_scaled_buf.Ensure(vulkan_device, ps.scaled_bytes, &o.retired_buffers,
                                  retire_sub)) ||
        !o.end_tex_buf.Ensure(vulkan_device, ps.tex_bytes, &o.retired_buffers, retire_sub) ||
        (ps.save_edram &&
         !o.end_edram_buf.Ensure(vulkan_device, ps.edram_bytes, &o.retired_buffers, retire_sub))) {
      ps.block = PassBlock::kObjects;
      return false;
    }

    ps.valid = true;
  }

  if (!ps.valid) {
    return false;
  }

  const bool have_ranges = shm_buf != VK_NULL_HANDLE && !ps.shm_ranges.empty();
  const bool have_scaled = scaled_buf != VK_NULL_HANDLE && !ps.scaled_copies.empty();
  const bool have_tex_save = ps.tex_bytes > 0 && o.end_tex_buf.buffer != VK_NULL_HANDLE;

  const VkPipelineStageFlags shm_rw_stages = VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | guest_stages |
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                             VK_PIPELINE_STAGE_TRANSFER_BIT;
  const VkAccessFlags shm_all_access = VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                                       VK_ACCESS_TRANSFER_WRITE_BIT;
  const VkPipelineStageFlags scaled_rw_stages =
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
  const VkAccessFlags scaled_all_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                          VK_ACCESS_TRANSFER_READ_BIT |
                                          VK_ACCESS_TRANSFER_WRITE_BIT;

  BarrierBatch barriers(sc.buf_barriers, sc.img_barriers);

  // ---- Phase A (first pass only): End-of-tick save ----
  if (is_first_pass) {
    constexpr VkAccessFlags kStagingPreSrcAccess =
        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    if (have_ranges) {
      barriers.PushBuffer(shm_buf, 0, VK_WHOLE_SIZE, shm_rw_stages, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_ACCESS_TRANSFER_READ_BIT);
      barriers.PushBuffer(o.end_resolve_buf.buffer, 0, VK_WHOLE_SIZE,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          kStagingPreSrcAccess, VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    if (have_scaled) {
      barriers.PushBuffer(scaled_buf, 0, VK_WHOLE_SIZE, scaled_rw_stages,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_ACCESS_TRANSFER_READ_BIT);
      barriers.PushBuffer(o.end_scaled_buf.buffer, 0, VK_WHOLE_SIZE,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          kStagingPreSrcAccess, VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    if (ps.save_edram) {
      barriers.PushBuffer(ps.edram_buffer, 0, VK_WHOLE_SIZE,
                          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                              VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_ACCESS_TRANSFER_READ_BIT);
      barriers.PushBuffer(o.end_edram_buf.buffer, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, kStagingPreSrcAccess,
                          VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    if (have_tex_save) {
      barriers.PushBuffer(o.end_tex_buf.buffer, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, kStagingPreSrcAccess,
                          VK_ACCESS_TRANSFER_WRITE_BIT);
      sc.barrier_dedup.clear();
      for (const PassState::TexEntry& te : ps.textures) {
        if (te.skip_contents || te.bytes == 0) continue;
        if (!AddDedupImage(sc.barrier_dedup, te.image)) continue;
        barriers.PushImage(te.image, te.aspect, te.end_stage_mask, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           te.end_access_mask, VK_ACCESS_TRANSFER_READ_BIT, te.end_layout,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
      }
    }
    for (PassState::RtEntry& re : ps.rts) {
      if (re.staging_idx == SIZE_MAX) continue;
      StagingRtImage& st = o.staging_rt_images[re.staging_idx];
      re.prev_staging_layout = st.layout;
      barriers.PushImage(re.image, re.aspect, re.end_stage_mask, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         re.end_access_mask, VK_ACCESS_TRANSFER_READ_BIT, re.end_layout,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
      const VkPipelineStageFlags st_src_stage =
          st.layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                                                 : VK_PIPELINE_STAGE_TRANSFER_BIT;
      const VkAccessFlags st_src_access =
          st.layout == VK_IMAGE_LAYOUT_UNDEFINED
              ? 0
              : (st.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL ? VK_ACCESS_TRANSFER_WRITE_BIT
                                                                   : VK_ACCESS_TRANSFER_READ_BIT);
      barriers.PushImage(st.image, st.aspect, st_src_stage, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         st_src_access, VK_ACCESS_TRANSFER_WRITE_BIT, st.layout,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
      st.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    }
    barriers.Flush(dfn, cmd);

    if (have_ranges) {
      for (const neutral::MergedRange& m : ps.shm_ranges) {
        VkBufferCopy region{};
        region.srcOffset = m.address;
        region.dstOffset = m.offset;
        region.size = m.length;
        dfn.vkCmdCopyBuffer(cmd, shm_buf, o.end_resolve_buf.buffer, 1, &region);
      }
    }
    if (have_scaled) {
      for (const detail::VulkanScaledCopy& c : ps.scaled_copies) {
        VkBufferCopy region{};
        region.srcOffset = c.scaled_offset;
        region.dstOffset = c.packed_offset;
        region.size = c.length;
        dfn.vkCmdCopyBuffer(cmd, scaled_buf, o.end_scaled_buf.buffer, 1, &region);
      }
    }
    if (ps.save_edram) {
      VkBufferCopy region{};
      region.srcOffset = 0;
      region.dstOffset = 0;
      region.size = ps.edram_bytes;
      dfn.vkCmdCopyBuffer(cmd, ps.edram_buffer, o.end_edram_buf.buffer, 1, &region);
    }
    if (have_tex_save) {
      for (const PassState::TexEntry& te : ps.textures) {
        if (te.skip_contents || te.bytes == 0) continue;
        VkBufferImageCopy region{};
        region.bufferOffset = te.end_buf_offset;
        region.bufferRowLength = 0;
        region.bufferImageHeight = 0;
        region.imageSubresource.aspectMask = te.aspect;
        region.imageSubresource.mipLevel = te.mip_level;
        region.imageSubresource.baseArrayLayer = te.array_layer;
        region.imageSubresource.layerCount = 1;
        region.imageOffset = {0, 0, 0};
        region.imageExtent = te.extent;
        dfn.vkCmdCopyImageToBuffer(cmd, te.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   o.end_tex_buf.buffer, 1, &region);
      }
    }
    for (const PassState::RtEntry& re : ps.rts) {
      if (re.staging_idx == SIZE_MAX) continue;
      const StagingRtImage& st = o.staging_rt_images[re.staging_idx];
      VkImageCopy region{};
      region.srcSubresource = {re.aspect, 0, 0, 1};
      region.srcOffset = {0, static_cast<i32>(re.copy_y), 0};
      region.dstSubresource = {st.aspect, 0, 0, 1};
      region.dstOffset = {0, static_cast<i32>(re.copy_y), 0};
      region.extent = {re.extent.width, re.copy_height, 1};
      dfn.vkCmdCopyImage(cmd, re.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, st.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }
  }

  // ---- Phase B (every pass): Rewind start state & transition images to tick-start layouts ----
  if (have_ranges) {
    barriers.PushBuffer(shm_buf, 0, VK_WHOLE_SIZE,
                        is_first_pass ? VK_PIPELINE_STAGE_TRANSFER_BIT : shm_rw_stages,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        is_first_pass ? VK_ACCESS_TRANSFER_READ_BIT : shm_all_access,
                        VK_ACCESS_TRANSFER_WRITE_BIT);
  }
  if (have_scaled) {
    barriers.PushBuffer(scaled_buf, 0, VK_WHOLE_SIZE,
                        is_first_pass ? VK_PIPELINE_STAGE_TRANSFER_BIT : scaled_rw_stages,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        is_first_pass ? VK_ACCESS_TRANSFER_READ_BIT : scaled_all_access,
                        VK_ACCESS_TRANSFER_WRITE_BIT);
  }
  if (ps.save_edram) {
    constexpr VkPipelineStageFlags kEdramAllStages =
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
        VK_PIPELINE_STAGE_TRANSFER_BIT;
    constexpr VkAccessFlags kEdramAllAccess =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barriers.PushBuffer(ps.edram_buffer, 0, VK_WHOLE_SIZE,
                        is_first_pass ? VK_PIPELINE_STAGE_TRANSFER_BIT : kEdramAllStages,
                        kEdramAllStages,
                        is_first_pass ? VK_ACCESS_TRANSFER_READ_BIT : kEdramAllAccess,
                        kEdramAllAccess);
  }

  // Textures: rewind those with needs_start_rewind; layout/memory barrier for the rest.
  sc.barrier_dedup.clear();
  for (const PassState::TexEntry& te : ps.textures) {
    if (!AddDedupImage(sc.barrier_dedup, te.image)) continue;
    const bool saved_this_pass = is_first_pass && !te.skip_contents && te.bytes > 0;
    const VkImageLayout cur_layout =
        saved_this_pass ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : te.end_layout;
    VkPipelineStageFlags cur_stage =
        saved_this_pass ? VK_PIPELINE_STAGE_TRANSFER_BIT : te.end_stage_mask;
    VkAccessFlags cur_access =
        saved_this_pass ? VK_ACCESS_TRANSFER_READ_BIT : te.end_access_mask;
    // On pass_idx > 0, RecordSwapTail of the preceding pass read s.swap_in.swap_image in compute
    // or fragment shader; ensure that read completes before pass_idx rewrites or transitions it.
    if (!saved_this_pass && te.image == s.swap_in.swap_image) {
      cur_stage |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
      cur_access |= VK_ACCESS_SHADER_READ_BIT;
    }
    if (!te.skip_contents && te.needs_start_rewind) {
      barriers.PushImage(te.image, te.aspect, cur_stage, VK_PIPELINE_STAGE_TRANSFER_BIT, cur_access,
                         VK_ACCESS_TRANSFER_WRITE_BIT, cur_layout,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    } else {
      VkPipelineStageFlags dst_stage = 0;
      VkAccessFlags dst_access = 0;
      StageAndAccessForLayout(te.start_layout, te.aspect, guest_stages, dst_stage, dst_access);
      barriers.PushImage(te.image, te.aspect, cur_stage, dst_stage, cur_access, dst_access,
                         cur_layout, te.start_layout);
    }
  }

  // Host RTs: transition every touched RT (both saved and elided) back to its tick-start layout.
  for (const PassState::RtEntry& re : ps.rts) {
    const bool saved_this_pass = is_first_pass && re.staging_idx != SIZE_MAX;
    const VkImageLayout cur_layout =
        saved_this_pass ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : re.end_layout;
    const VkPipelineStageFlags cur_stage =
        saved_this_pass ? VK_PIPELINE_STAGE_TRANSFER_BIT : re.end_stage_mask;
    const VkAccessFlags cur_access =
        saved_this_pass ? VK_ACCESS_TRANSFER_READ_BIT : re.end_access_mask;
    VkPipelineStageFlags dst_stage = 0;
    VkAccessFlags dst_access = 0;
    StageAndAccessForLayout(re.start_layout, re.aspect, guest_stages, dst_stage, dst_access);
    barriers.PushImage(re.image, re.aspect, cur_stage, dst_stage, cur_access, dst_access,
                       cur_layout, re.start_layout);
  }
  barriers.Flush(dfn, cmd);

  // Rewind copies from start staging buffers.
  if (have_ranges) {
    for (const neutral::MergedRange& m : ps.shm_ranges) {
      VkBufferCopy region{};
      region.srcOffset = neutral::StartOffsetFor(s.start_ranges, m.address, m.length);
      region.dstOffset = m.address;
      region.size = m.length;
      dfn.vkCmdCopyBuffer(cmd, o.start_resolve_buf.buffer, shm_buf, 1, &region);
    }
  }
  if (have_scaled) {
    for (const detail::VulkanScaledCopy& c : ps.scaled_copies) {
      VkBufferCopy region{};
      region.srcOffset = c.start_packed_offset;
      region.dstOffset = c.scaled_offset;
      region.size = c.length;
      dfn.vkCmdCopyBuffer(cmd, o.start_scaled_buf.buffer, scaled_buf, 1, &region);
    }
  }
  if (ps.any_tex_rewind) {
    for (const PassState::TexEntry& te : ps.textures) {
      if (te.skip_contents || !te.needs_start_rewind || te.bytes == 0) continue;
      VkBufferImageCopy region{};
      region.bufferOffset = te.start_buf_offset;
      region.bufferRowLength = 0;
      region.bufferImageHeight = 0;
      region.imageSubresource.aspectMask = te.aspect;
      region.imageSubresource.mipLevel = te.mip_level;
      region.imageSubresource.baseArrayLayer = te.array_layer;
      region.imageSubresource.layerCount = 1;
      region.imageOffset = {0, 0, 0};
      region.imageExtent = te.extent;
      dfn.vkCmdCopyBufferToImage(cmd, o.start_tex_buf.buffer, te.image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }
  }

  // Post-rewind barriers: flush transfer writes to tick-start usages/layouts.
  if (have_ranges) {
    barriers.PushBuffer(shm_buf, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_TRANSFER_BIT, shm_rw_stages,
                        VK_ACCESS_TRANSFER_WRITE_BIT, shm_all_access);
  }
  if (have_scaled) {
    barriers.PushBuffer(scaled_buf, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        scaled_rw_stages, VK_ACCESS_TRANSFER_WRITE_BIT, scaled_all_access);
  }
  if (ps.any_tex_rewind) {
    sc.barrier_dedup.clear();
    for (const PassState::TexEntry& te : ps.textures) {
      if (te.skip_contents || !te.needs_start_rewind) continue;
      if (!AddDedupImage(sc.barrier_dedup, te.image)) continue;
      VkPipelineStageFlags dst_stage = 0;
      VkAccessFlags dst_access = 0;
      StageAndAccessForLayout(te.start_layout, te.aspect, guest_stages, dst_stage, dst_access);
      barriers.PushImage(te.image, te.aspect, VK_PIPELINE_STAGE_TRANSFER_BIT, dst_stage,
                         VK_ACCESS_TRANSFER_WRITE_BIT, dst_access,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, te.start_layout);
    }
  }
  barriers.Flush(dfn, cmd);
  return true;
}

void RecordPostPassRestore(VulkanCommandProcessor& cp, VkCommandBuffer cmd, const PassState& ps) {
  if (!Enabled() || g_finished || cmd == VK_NULL_HANDLE || !ps.valid) {
    return;
  }
  UnitState& s = St();
  PassObjects& o = s.obj;
  PassScratch& sc = s.scratch;

  const gpu::vulkan::VulkanDevice* vulkan_device = CpAccess::Device(cp);
  VulkanSharedMemory* shm_owner = CpAccess::Shm(cp);
  VulkanTextureCache* tc = CpAccess::Tc(cp);
  if (!vulkan_device || !shm_owner) {
    return;
  }
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkPipelineStageFlags guest_stages = CpAccess::GuestShaderStages(cp);

  const VkBuffer shm_buf = shm_owner->GetBuffer();
  const VkBuffer scaled_buf = tc ? tc->GetScaledResolveBuffer() : VK_NULL_HANDLE;
  const bool have_ranges =
      shm_buf != VK_NULL_HANDLE && !ps.shm_ranges.empty() &&
      o.end_resolve_buf.buffer != VK_NULL_HANDLE;
  const bool have_scaled =
      scaled_buf != VK_NULL_HANDLE && !ps.scaled_copies.empty() &&
      o.end_scaled_buf.buffer != VK_NULL_HANDLE;
  const bool have_tex_restore = ps.tex_bytes > 0 && o.end_tex_buf.buffer != VK_NULL_HANDLE;
  const bool have_edram =
      ps.save_edram && ps.edram_buffer != VK_NULL_HANDLE && o.end_edram_buf.buffer != VK_NULL_HANDLE;

  const VkPipelineStageFlags shm_rw_stages = VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | guest_stages |
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                             VK_PIPELINE_STAGE_TRANSFER_BIT;
  const VkAccessFlags shm_all_access = VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                                       VK_ACCESS_TRANSFER_WRITE_BIT;
  const VkPipelineStageFlags scaled_rw_stages =
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
  const VkAccessFlags scaled_all_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                          VK_ACCESS_TRANSFER_READ_BIT |
                                          VK_ACCESS_TRANSFER_WRITE_BIT;

  BarrierBatch barriers(sc.buf_barriers, sc.img_barriers);

  // Pre-restore barriers: wait for replay work and prepare end staging sources.
  if (have_ranges) {
    barriers.PushBuffer(shm_buf, 0, VK_WHOLE_SIZE, shm_rw_stages, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        shm_all_access, VK_ACCESS_TRANSFER_WRITE_BIT);
    barriers.PushBuffer(o.end_resolve_buf.buffer, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT);
  }
  if (have_scaled) {
    barriers.PushBuffer(scaled_buf, 0, VK_WHOLE_SIZE, scaled_rw_stages,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, scaled_all_access,
                        VK_ACCESS_TRANSFER_WRITE_BIT);
    barriers.PushBuffer(o.end_scaled_buf.buffer, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT);
  }
  if (have_edram) {
    barriers.PushBuffer(ps.edram_buffer, 0, VK_WHOLE_SIZE,
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_TRANSFER_WRITE_BIT);
    barriers.PushBuffer(o.end_edram_buf.buffer, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT);
  }
  if (have_tex_restore) {
    barriers.PushBuffer(o.end_tex_buf.buffer, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT);
    sc.barrier_dedup.clear();
    for (const PassState::TexEntry& te : ps.textures) {
      if (te.skip_contents || te.bytes == 0) continue;
      if (!AddDedupImage(sc.barrier_dedup, te.image)) continue;
      VkPipelineStageFlags src_stage = te.end_stage_mask;
      VkAccessFlags src_access = te.end_access_mask;
      if (te.image == s.swap_in.swap_image) {
        src_stage |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        src_access |= VK_ACCESS_SHADER_READ_BIT;
      }
      barriers.PushImage(te.image, te.aspect, src_stage, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         src_access, VK_ACCESS_TRANSFER_WRITE_BIT, te.end_layout,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    }
  }
  for (const PassState::RtEntry& re : ps.rts) {
    if (re.staging_idx == SIZE_MAX) continue;
    StagingRtImage& st = o.staging_rt_images[re.staging_idx];
    barriers.PushImage(re.image, re.aspect, re.end_stage_mask, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       re.end_access_mask, VK_ACCESS_TRANSFER_WRITE_BIT, re.end_layout,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    barriers.PushImage(st.image, st.aspect, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT, st.layout,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    st.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  }
  barriers.Flush(dfn, cmd);

  // Restore copies from end staging buffers/images.
  if (have_ranges) {
    for (const neutral::MergedRange& m : ps.shm_ranges) {
      VkBufferCopy region{};
      region.srcOffset = m.offset;
      region.dstOffset = m.address;
      region.size = m.length;
      dfn.vkCmdCopyBuffer(cmd, o.end_resolve_buf.buffer, shm_buf, 1, &region);
    }
  }
  if (have_scaled) {
    for (const detail::VulkanScaledCopy& c : ps.scaled_copies) {
      VkBufferCopy region{};
      region.srcOffset = c.packed_offset;
      region.dstOffset = c.scaled_offset;
      region.size = c.length;
      dfn.vkCmdCopyBuffer(cmd, o.end_scaled_buf.buffer, scaled_buf, 1, &region);
    }
  }
  if (have_edram) {
    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = 0;
    region.size = ps.edram_bytes;
    dfn.vkCmdCopyBuffer(cmd, o.end_edram_buf.buffer, ps.edram_buffer, 1, &region);
  }
  if (have_tex_restore) {
    for (const PassState::TexEntry& te : ps.textures) {
      if (te.skip_contents || te.bytes == 0) continue;
      VkBufferImageCopy region{};
      region.bufferOffset = te.end_buf_offset;
      region.bufferRowLength = 0;
      region.bufferImageHeight = 0;
      region.imageSubresource.aspectMask = te.aspect;
      region.imageSubresource.mipLevel = te.mip_level;
      region.imageSubresource.baseArrayLayer = te.array_layer;
      region.imageSubresource.layerCount = 1;
      region.imageOffset = {0, 0, 0};
      region.imageExtent = te.extent;
      dfn.vkCmdCopyBufferToImage(cmd, o.end_tex_buf.buffer, te.image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }
  }
  for (const PassState::RtEntry& re : ps.rts) {
    if (re.staging_idx == SIZE_MAX) continue;
    const StagingRtImage& st = o.staging_rt_images[re.staging_idx];
    VkImageCopy region{};
    region.srcSubresource = {st.aspect, 0, 0, 1};
    region.srcOffset = {0, static_cast<i32>(re.copy_y), 0};
    region.dstSubresource = {re.aspect, 0, 0, 1};
    region.dstOffset = {0, static_cast<i32>(re.copy_y), 0};
    region.extent = {re.extent.width, re.copy_height, 1};
    dfn.vkCmdCopyImage(cmd, st.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, re.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
  }

  // Post-restore barriers: return every touched resource to its exact tracked end-of-tick state.
  if (have_ranges) {
    barriers.PushBuffer(shm_buf, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_TRANSFER_BIT, shm_rw_stages,
                        VK_ACCESS_TRANSFER_WRITE_BIT, shm_all_access);
  }
  if (have_scaled) {
    barriers.PushBuffer(scaled_buf, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        scaled_rw_stages, VK_ACCESS_TRANSFER_WRITE_BIT, scaled_all_access);
  }
  if (have_edram) {
    barriers.PushBuffer(ps.edram_buffer, 0, VK_WHOLE_SIZE, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        ps.edram_end_stage_mask, VK_ACCESS_TRANSFER_WRITE_BIT,
                        ps.edram_end_access_mask);
  }
  if (have_tex_restore) {
    sc.barrier_dedup.clear();
    for (const PassState::TexEntry& te : ps.textures) {
      if (te.skip_contents || te.bytes == 0) continue;
      if (!AddDedupImage(sc.barrier_dedup, te.image)) continue;
      barriers.PushImage(te.image, te.aspect, VK_PIPELINE_STAGE_TRANSFER_BIT, te.end_stage_mask,
                         VK_ACCESS_TRANSFER_WRITE_BIT, te.end_access_mask,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, te.end_layout);
    }
  }
  for (const PassState::RtEntry& re : ps.rts) {
    if (re.staging_idx == SIZE_MAX) continue;
    barriers.PushImage(re.image, re.aspect, VK_PIPELINE_STAGE_TRANSFER_BIT, re.end_stage_mask,
                       VK_ACCESS_TRANSFER_WRITE_BIT, re.end_access_mask,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, re.end_layout);
  }
  barriers.Flush(dfn, cmd);
}

bool RecordSwapTail(VulkanCommandProcessor& cp, VkCommandBuffer cmd, u32 slot,
                    const SwapInputs& in) {
  if (!Enabled() || g_finished || cmd == VK_NULL_HANDLE || slot >= neutral::kMaxExtraPasses) {
    return false;
  }
  if (in.swap_image == VK_NULL_HANDLE || in.swap_view == VK_NULL_HANDLE ||
      in.gamma_ramp_set == VK_NULL_HANDLE || in.width == 0 || in.height == 0) {
    return false;
  }
  const gpu::vulkan::VulkanDevice* vulkan_device = CpAccess::Device(cp);
  if (!vulkan_device) {
    return false;
  }
  UnitState& s = St();
  PassObjects& o = s.obj;
  PassScratch& sc = s.scratch;
  o.vulkan_device = vulkan_device;

  if (o.pred_out_width != in.width || o.pred_out_height != in.height ||
      o.pred_output_images[slot].image == VK_NULL_HANDLE ||
      o.pred_swap_source_sets[slot] == VK_NULL_HANDLE) {
    return false;
  }

  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();

  // Select compute vs graphics apply-gamma & optional FXAA (mirroring VulkanCommandProcessor::IssueSwap).
  bool use_fxaa = in.use_fxaa;
  VkPipeline compute_pipeline = CpAccess::SelectSwapApplyGammaComputePipeline(
      cp, in.use_pwl_gamma_ramp, use_fxaa, in.swap_source_requires_compute_rb_swap);
  VkPipeline fxaa_pipeline = CpAccess::SwapFxaaPipeline(cp, in.fxaa_extreme);
  if (use_fxaa) {
    if (compute_pipeline == VK_NULL_HANDLE || fxaa_pipeline == VK_NULL_HANDLE ||
        CpAccess::SwapFxaaPipelineLayout(cp) == VK_NULL_HANDLE ||
        !o.EnsurePredFxaaImage(cp, vulkan_device, in.width, in.height)) {
      use_fxaa = false;
      compute_pipeline = CpAccess::SelectSwapApplyGammaComputePipeline(
          cp, in.use_pwl_gamma_ramp, false, in.swap_source_requires_compute_rb_swap);
    }
  }
  const bool use_compute_gamma =
      compute_pipeline != VK_NULL_HANDLE &&
      CpAccess::SwapApplyGammaComputePipelineLayout(cp) != VK_NULL_HANDLE;

  // Update this slot's dedicated swap-source descriptor set (safe: pass fence for `slot` is idle).
  VkDescriptorImageInfo src_info{};
  src_info.sampler = VK_NULL_HANDLE;
  src_info.imageView = in.swap_view;
  src_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  VkWriteDescriptorSet src_write{};
  src_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  src_write.dstSet = o.pred_swap_source_sets[slot];
  src_write.dstBinding = 0;
  src_write.dstArrayElement = 0;
  src_write.descriptorCount = 1;
  src_write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  src_write.pImageInfo = &src_info;
  dfn.vkUpdateDescriptorSets(device, 1, &src_write, 0, nullptr);

  PredOutputImage& dst_out = o.pred_output_images[slot];
  const VkPipelineStageFlags guest_stages = CpAccess::GuestShaderStages(cp);
  BarrierBatch barriers(sc.buf_barriers, sc.img_barriers);

  // Explicitly ensure `swap_image` is in SHADER_READ_ONLY_OPTIMAL and visible to apply-gamma.
  const VkImageLayout src_old_layout =
      (in.swap_layout == VK_IMAGE_LAYOUT_UNDEFINED ||
       in.swap_layout == VK_IMAGE_LAYOUT_PREINITIALIZED)
          ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
          : in.swap_layout;
  barriers.PushImage(
      in.swap_image, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_PIPELINE_STAGE_TRANSFER_BIT | guest_stages | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      use_compute_gamma ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                        : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
      VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
      src_old_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

  constexpr VkPipelineStageFlags kDstPriorStages =
      VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  constexpr VkAccessFlags kDstPriorAccess =
      VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
      VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

  if (use_compute_gamma) {
    barriers.PushImage(
        dst_out.image, VK_IMAGE_ASPECT_COLOR_BIT,
        dst_out.ever_written ? kDstPriorStages : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst_out.ever_written ? kDstPriorAccess : 0,
        VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    dst_out.ever_written = true;

    if (use_fxaa) {
      barriers.PushImage(
          o.pred_fxaa_image, VK_IMAGE_ASPECT_COLOR_BIT,
          o.pred_fxaa_ever_written ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                   : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          o.pred_fxaa_ever_written ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT) : 0,
          VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
      o.pred_fxaa_ever_written = true;
    }
    barriers.Flush(dfn, cmd);

    const VkPipelineLayout gamma_layout = CpAccess::SwapApplyGammaComputePipelineLayout(cp);
    const std::array<VkDescriptorSet, 3> gamma_sets = {
        in.gamma_ramp_set,
        o.pred_swap_source_sets[slot],
        use_fxaa ? o.pred_fxaa_dst_storage_set : o.pred_gamma_dst_sets[slot],
    };
    dfn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gamma_layout, 0,
                                static_cast<u32>(gamma_sets.size()), gamma_sets.data(), 0,
                                nullptr);
    const u32 gamma_constants[2] = {in.width, in.height};
    dfn.vkCmdPushConstants(cmd, gamma_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(gamma_constants), gamma_constants);
    dfn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute_pipeline);
    const u32 group_count_x = (in.width + 15u) / 16u;
    const u32 group_count_y = (in.height + 7u) / 8u;
    dfn.vkCmdDispatch(cmd, group_count_x, group_count_y, 1);

    if (use_fxaa) {
      barriers.PushImage(o.pred_fxaa_image, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
      barriers.Flush(dfn, cmd);

      const VkPipelineLayout fxaa_layout = CpAccess::SwapFxaaPipelineLayout(cp);
      const std::array<VkDescriptorSet, 2> fxaa_sets = {
          o.pred_fxaa_src_set,
          o.pred_gamma_dst_sets[slot],
      };
      dfn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fxaa_layout, 0,
                                  static_cast<u32>(fxaa_sets.size()), fxaa_sets.data(), 0, nullptr);
      struct FxaaPushConstants {
        u32 size[2];
        f32 size_inv[2];
      } fxaa_constants = {{in.width, in.height},
                          {1.0f / static_cast<f32>(in.width), 1.0f / static_cast<f32>(in.height)}};
      dfn.vkCmdPushConstants(cmd, fxaa_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             sizeof(fxaa_constants), &fxaa_constants);
      dfn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fxaa_pipeline);
      dfn.vkCmdDispatch(cmd, group_count_x, group_count_y, 1);
    }

    barriers.PushImage(dst_out.image, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                       VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    barriers.Flush(dfn, cmd);
    return true;
  }

  // Graphics apply-gamma fallback path.
  const VkRenderPass gamma_rp = CpAccess::SwapApplyGammaRenderPass(cp);
  const VkPipelineLayout gamma_layout = CpAccess::SwapApplyGammaPipelineLayout(cp);
  const VkPipeline graphics_pipeline = CpAccess::SelectSwapApplyGammaGraphicsPipeline(
      cp, in.use_pwl_gamma_ramp, in.swap_source_requires_compute_rb_swap);
  if (gamma_rp == VK_NULL_HANDLE || gamma_layout == VK_NULL_HANDLE ||
      graphics_pipeline == VK_NULL_HANDLE || dst_out.framebuffer == VK_NULL_HANDLE) {
    return false;
  }

  if (dst_out.ever_written) {
    barriers.PushImage(dst_out.image, VK_IMAGE_ASPECT_COLOR_BIT, kDstPriorStages,
                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, kDstPriorAccess,
                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
  }
  dst_out.ever_written = true;
  barriers.Flush(dfn, cmd);

  VkRenderPassBeginInfo rpbi{};
  rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
  rpbi.renderPass = gamma_rp;
  rpbi.framebuffer = dst_out.framebuffer;
  rpbi.renderArea.offset = {0, 0};
  rpbi.renderArea.extent = {in.width, in.height};
  dfn.vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

  VkViewport viewport{};
  viewport.x = 0.0f;
  viewport.y = 0.0f;
  viewport.width = static_cast<f32>(in.width);
  viewport.height = static_cast<f32>(in.height);
  viewport.minDepth = 0.0f;
  viewport.maxDepth = 1.0f;
  dfn.vkCmdSetViewport(cmd, 0, 1, &viewport);

  VkRect2D scissor{};
  scissor.offset = {0, 0};
  scissor.extent = {in.width, in.height};
  dfn.vkCmdSetScissor(cmd, 0, 1, &scissor);

  dfn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics_pipeline);
  const std::array<VkDescriptorSet, 2> gamma_sets = {
      in.gamma_ramp_set,
      o.pred_swap_source_sets[slot],
  };
  dfn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gamma_layout, 0,
                              static_cast<u32>(gamma_sets.size()), gamma_sets.data(), 0, nullptr);
  dfn.vkCmdDraw(cmd, 3, 1, 0, 0);
  dfn.vkCmdEndRenderPass(cmd);

  barriers.PushImage(dst_out.image, VK_IMAGE_ASPECT_COLOR_BIT,
                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  barriers.Flush(dfn, cmd);
  return true;
}

namespace {

bool PresentPredicted(VulkanCommandProcessor& cp, u32 pass_idx) {
  UnitState& s = St();
  PassObjects& o = s.obj;
  if (pass_idx >= neutral::kMaxExtraPasses || !s.pending.presenter) {
    return false;
  }
  const gpu::vulkan::VulkanDevice* vulkan_device = CpAccess::Device(cp);
  if (!vulkan_device) {
    return false;
  }
  if (!detail::PendingPresentMatchesOutput(s.pending.width, s.pending.height, o.pred_out_width,
                                           o.pred_out_height)) {
    return false;
  }
  const VkImage src_image = o.pred_output_images[pass_idx].image;
  if (src_image == VK_NULL_HANDLE) {
    return false;
  }
  if (!o.EnsurePresentObjects(vulkan_device)) {
    return false;
  }

  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();
  const u32 width = s.pending.width;
  const u32 height = s.pending.height;
  const bool is_8bpc = s.pending.is_8bpc;

  const bool ok = s.pending.presenter->RefreshPredictedGuestOutput(
      width, height, s.pending.aspect_x, s.pending.aspect_y,
      [&](gpu::Presenter::GuestOutputRefreshContext& context) -> bool {
        auto& vk_ctx =
            static_cast<gpu::vulkan::VulkanPresenter::VulkanGuestOutputRefreshContext&>(context);
        const VkImage dst_image = vk_ctx.GetImage();
        if (dst_image == VK_NULL_HANDLE) {
          return false;
        }
        context.SetIs8bpc(is_8bpc);

        if (o.present_fence_in_flight) {
          if (dfn.vkWaitForFences(device, 1, &o.present_fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            return false;
          }
          o.present_fence_in_flight = false;
        }
        if (dfn.vkResetFences(device, 1, &o.present_fence) != VK_SUCCESS) {
          return false;
        }
        if (dfn.vkResetCommandPool(device, o.present_cmd_pool, 0) != VK_SUCCESS) {
          return false;
        }

        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (dfn.vkBeginCommandBuffer(o.present_cmd, &cbbi) != VK_SUCCESS) {
          return false;
        }

        VkImageMemoryBarrier pre_b{};
        pre_b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        pre_b.srcAccessMask = vk_ctx.HasImageBeenWritten()
                                  ? gpu::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask
                                  : 0;
        pre_b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        pre_b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        pre_b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        pre_b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_b.image = dst_image;
        pre_b.subresourceRange = gpu::vulkan::objects::BuildSubresourceRange();
        dfn.vkCmdPipelineBarrier(
            o.present_cmd,
            vk_ctx.HasImageBeenWritten()
                ? gpu::vulkan::VulkanPresenter::kGuestOutputInternalStageMask
                : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &pre_b);

        VkImageCopy region{};
        region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.srcOffset = {0, 0, 0};
        region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.dstOffset = {0, 0, 0};
        region.extent = {width, height, 1};
        dfn.vkCmdCopyImage(o.present_cmd, src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           dst_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        VkImageMemoryBarrier post_b{};
        post_b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        post_b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        post_b.dstAccessMask = gpu::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask;
        post_b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        post_b.newLayout = gpu::vulkan::VulkanPresenter::kGuestOutputInternalLayout;
        post_b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_b.image = dst_image;
        post_b.subresourceRange = gpu::vulkan::objects::BuildSubresourceRange();
        dfn.vkCmdPipelineBarrier(
            o.present_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
            gpu::vulkan::VulkanPresenter::kGuestOutputInternalStageMask, 0, 0, nullptr, 0, nullptr,
            1, &post_b);

        if (dfn.vkEndCommandBuffer(o.present_cmd) != VK_SUCCESS) {
          return false;
        }

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &o.present_cmd;
        VkResult submit_res;
        {
          gpu::vulkan::VulkanDevice::Queue::Acquisition queue_acq =
              vulkan_device->AcquireQueue(vulkan_device->GetQueueFamilyGraphicsCompute(), 0);
          submit_res = dfn.vkQueueSubmit(queue_acq.GetQueue(), 1, &si, o.present_fence);
        }
        if (submit_res != VK_SUCCESS) {
          if (submit_res == VK_ERROR_DEVICE_LOST) {
            CpAccess::OnHostGPULoss(cp);
          }
          return false;
        }
        o.present_fence_in_flight = true;
        return true;
      });
  if (ok) {
    CpAccess::NotifyPredictedPresent(cp);
  }
  return ok;
}

void DrainDuePresents(VulkanCommandProcessor& cp) {
  UnitState& s = St();
  if (!s.pending.active || s.pending.next_idx >= s.pending.count || g_finished || cp.IsDraining()) return;
  const gpu::vulkan::VulkanDevice* dev = CpAccess::Device(cp);
  const neutral::PaceLimits limits{neutral::StampFrequency()};
  while (s.pending.active && s.pending.next_idx < s.pending.count && !g_finished && !cp.IsDraining()) {
    const u32 idx = s.pending.next_idx;
    const i64 now = neutral::StampNow();
    if (now < neutral::SlotTarget(s.pending.ref_qpc, idx, s.pending.count, limits)) break;
    const bool ready = IsPassSlotComplete(dev, idx);
    const neutral::PaceAction act =
        neutral::AtCheckSlot(now, s.pending.ref_qpc, idx, s.pending.count, ready, false, limits);
    if (act == neutral::PaceAction::kPresent) {
      if (PresentPredicted(cp, idx)) {
        ++s.counts.presented;
        ++s.pending.presented;
        neutral::AddPresentedCount(1);
        s.last_tick_presented_any = true;
      } else {
        ++s.counts.dropped;
        ++s.pending.dropped;
        s.last_tick_late_or_dropped = true;
      }
      ++s.pending.next_idx;
      continue;
    }
    if (act == neutral::PaceAction::kLate) {
      ++s.counts.late;
      ++s.pending.late;
      s.last_tick_late_or_dropped = true;
      ++s.pending.next_idx;
      continue;
    }
    break;
  }
  if (s.pending.active && s.pending.next_idx >= s.pending.count) {
    ClearPendingPresents(true);
  }
}

StandDown RunPredictedPass(const Context& ctx, u32 swap, float t) {
  if (!ctx.cp) {
    return StandDown::kPassFailed;
  }
  VulkanCommandProcessor& cp = *ctx.cp;
  if (cp.IsDraining()) {
    return StandDown::kScene;
  }
  UnitState& s = St();
  PassObjects& o = s.obj;
  ClearPendingPresents(false);

  const gpu::vulkan::VulkanDevice* vulkan_device = CpAccess::Device(cp);
  if (!vulkan_device) {
    return StandDown::kPassFailed;
  }
  o.vulkan_device = vulkan_device;

  u32 sx = 1, sy = 1;
  CpAccess::Scale(cp, sx, sy);
  if (!neutral::ScaleOffered(sx, sy)) {
    return StandDown::kPassFailed;
  }

  // Harvest any completed pass timestamps non-blockingly before querying BudgetGuard so the
  // extra-pass decision uses the freshest GPU timings without a 1-tick lag.
  bool pass_fences_harvested = false;
  if (ArePassFencesComplete(vulkan_device)) {
    if (s.gpu_time_enabled) {
      GpuHarvest(cp);
    }
    pass_fences_harvested = true;
  }

  const u32 target_extra = Latch().target_extra;
  const bool start_skipped_for_guard = s.start_skipped_guard_swap == swap;
  const u32 guard_allowed =
      s.gpu_time_enabled ? s.guard.AllowedExtraPassesForTick(target_extra, start_skipped_for_guard)
                         : target_extra;
  const u32 extra = detail::ChooseAllowedExtraPasses(
      s.gpu_time_enabled, target_extra, guard_allowed, s.late_window.Allowed(),
      detail::BackendMaxExtraPasses(s.gpu_time_enabled));
  if (extra == 0) {
    if (s.gpu_time_enabled) {
      s.guard.NoteSkipped();
      return StandDown::kNoHeadroom;
    }
    return StandDown::kLate;
  }

  neutral::PassFacts facts{};
  facts.stopped = g_finished;
  facts.not_kept = !s.tick_kept || s.tick.lists == 0;
  facts.not_closed = s.tick_kept && s.tick.swap != swap;
  facts.cache_clear = s.tick_kept && s.tick.cache_clear;
  facts.no_swap_tail =
      s.tick_kept && (!s.tick.swap_tail_set || s.tick.swap_tail_list + 1u != s.tick.lists);
  facts.no_swap_inputs = s.swap_in_swap != swap || s.swap_in.swap_image == VK_NULL_HANDLE ||
                         s.swap_in.swap_view == VK_NULL_HANDLE ||
                         s.swap_in.gamma_ramp_set == VK_NULL_HANDLE || s.swap_in.width == 0 ||
                         s.swap_in.height == 0;
  facts.objects = s.tick.pool_reset || s.tick.readback_destroyed || s.tick.texture_destroyed ||
                  s.tick.rt_destroyed;
  const neutral::PassBlock basic_block = neutral::FirstBlock(facts);
  if (basic_block != neutral::PassBlock::kNone) {
    return neutral::StandDownFor(basic_block);
  }

  if (cp.IsDraining()) {
    return StandDown::kScene;
  }
  // Ensure previous pass work is complete before overwriting pred_const_buf, descriptors, or
  // resetting pass fences, and harvest completed timestamps immediately before fence reuse.
  if (!pass_fences_harvested) {
    if (!ArePassFencesComplete(vulkan_device)) {
      if (!WaitAllPassFences(vulkan_device)) {
        ++s.counts.wait_failed;
        return StandDown::kPassFailed;
      }
    }
    if (s.gpu_time_enabled) {
      GpuHarvest(cp);
    }
  }
  const i64 pass_cpu_start = neutral::StampNow();

  // Resize predicted output images safely: await BOTH pass_fences and present_fence first.
  const bool need_output_recreate = o.pred_out_width != s.swap_in.width ||
                                    o.pred_out_height != s.swap_in.height ||
                                    o.pred_output_images[0].image == VK_NULL_HANDLE;
  if (need_output_recreate) {
    ClearPendingPresents(false);
    if (!WaitAllPassAndPresentFences(vulkan_device)) {
      ++s.counts.wait_failed;
      return StandDown::kPassFailed;
    }
    if (!o.EnsurePredOutputImages(cp, vulkan_device, s.swap_in.width, s.swap_in.height)) {
      return StandDown::kPassFailed;
    }
  }

  if (!o.EnsurePassCommands(vulkan_device) || !o.EnsurePresentObjects(vulkan_device)) {
    return StandDown::kPassFailed;
  }

  u64 pass_stride = 0;
  const StandDown pred_res =
      PreparePredictedConstantsMultiPass(cp, swap, extra, t, s.pass_binds, pass_stride);
  if (pred_res != StandDown::kNone) {
    return pred_res;
  }
  if (cp.IsDraining()) {
    return StandDown::kScene;
  }

  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();

  auto revert_staging_layouts = [&]() {
    for (const PassState::RtEntry& re : s.pass_state.rts) {
      if (re.staging_idx < o.staging_rt_images.size()) {
        o.staging_rt_images[re.staging_idx].layout = re.prev_staging_layout;
      }
    }
  };

  // Phase 1: Record all `extra` pass command buffers before any submission so any recording
  // failure leaves GPU state completely untouched and can cleanly disarm the pass timestamp.
  bool pass_state_mutated = false;
  for (u32 pass_idx = 0; pass_idx < extra; ++pass_idx) {
    if (cp.IsDraining()) {
      if (pass_state_mutated) revert_staging_layouts();
      GpuUnitDisarm(neutral::gpu::UnitPart::kPass);
      return StandDown::kScene;
    }
    const bool is_first = pass_idx == 0;
    const bool is_last = (pass_idx + 1u) == extra;
    VkCommandPool pool = o.pass_cmd_pools[pass_idx];
    VkCommandBuffer cmd = o.pass_cmds[pass_idx];

    if (dfn.vkResetCommandPool(device, pool, 0) != VK_SUCCESS) {
      if (pass_state_mutated) revert_staging_layouts();
      GpuUnitDisarm(neutral::gpu::UnitPart::kPass);
      return StandDown::kPassFailed;
    }
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (dfn.vkBeginCommandBuffer(cmd, &cbbi) != VK_SUCCESS) {
      if (pass_state_mutated) revert_staging_layouts();
      GpuUnitDisarm(neutral::gpu::UnitPart::kPass);
      return StandDown::kPassFailed;
    }

    if (is_first) {
      GpuUnitBegin(vulkan_device, cmd, neutral::gpu::UnitPart::kPass, swap);
    }

    if (!RecordPrePassSaveAndRewind(cp, cmd, is_first, s.pass_state)) {
      if (pass_state_mutated) revert_staging_layouts();
      GpuUnitDisarm(neutral::gpu::UnitPart::kPass);
      (void)dfn.vkEndCommandBuffer(cmd);
      return neutral::StandDownFor(s.pass_state.block);
    }
    if (is_first) {
      pass_state_mutated = true;
    }

    ReplayTickDrawsForPass(cp, cmd, s.pass_binds, static_cast<u64>(pass_idx) * pass_stride);

    if (!RecordSwapTail(cp, cmd, pass_idx, s.swap_in)) {
      if (pass_state_mutated) revert_staging_layouts();
      GpuUnitDisarm(neutral::gpu::UnitPart::kPass);
      (void)dfn.vkEndCommandBuffer(cmd);
      return StandDown::kPassFailed;
    }

    if (is_last) {
      RecordPostPassRestore(cp, cmd, s.pass_state);
      GpuUnitEnd(vulkan_device, cmd, neutral::gpu::UnitPart::kPass);
    }

    if (dfn.vkEndCommandBuffer(cmd) != VK_SUCCESS) {
      if (pass_state_mutated) revert_staging_layouts();
      GpuUnitDisarm(neutral::gpu::UnitPart::kPass);
      return StandDown::kPassFailed;
    }
  }

  // Reset all `extra` pass fences upfront before submitting pass 0 so a fence reset error cannot
  // strand pass 0 in flight.
  if (cp.IsDraining()) {
    if (pass_state_mutated) revert_staging_layouts();
    GpuUnitDisarm(neutral::gpu::UnitPart::kPass);
    return StandDown::kScene;
  }
  if (dfn.vkResetFences(device, extra, o.pass_fences.data()) != VK_SUCCESS) {
    if (pass_state_mutated) revert_staging_layouts();
    GpuUnitDisarm(neutral::gpu::UnitPart::kPass);
    return StandDown::kPassFailed;
  }

  // Phase 2: Submit each pass independently on QueueFamilyGraphicsCompute queue 0 signaling its
  // own fence, so a picture can be shown once its own pass is complete. All of them are on the queue
  // by then, so pass 0's copy and present still run behind passes 1..2 on the GPU.
  for (u32 pass_idx = 0; pass_idx < extra; ++pass_idx) {
    VkCommandBuffer cmd = o.pass_cmds[pass_idx];
    VkFence fence = o.pass_fences[pass_idx];

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkResult submit_res;
    {
      gpu::vulkan::VulkanDevice::Queue::Acquisition queue_acq =
          vulkan_device->AcquireQueue(vulkan_device->GetQueueFamilyGraphicsCompute(), 0);
      submit_res = dfn.vkQueueSubmit(queue_acq.GetQueue(), 1, &si, fence);
    }
    if (submit_res != VK_SUCCESS) {
      if (pass_idx == 0) {
        if (pass_state_mutated) revert_staging_layouts();
        GpuUnitDisarm(neutral::gpu::UnitPart::kPass);
        if (submit_res == VK_ERROR_DEVICE_LOST) {
          CpAccess::OnHostGPULoss(cp);
        }
        return StandDown::kPassFailed;
      }

      // Passes 0 .. pass_idx - 1 are already submitted on the GPU, leaving GPU state rewound and
      // the kPass begin timestamp open. Never return leaving GPU state rewound or disarm kPass
      // while pass 0 is in flight: submit a clean recovery command buffer running
      // RecordPostPassRestore + GpuUnitEnd signaling `fence`.
      if (submit_res == VK_ERROR_DEVICE_LOST) {
        CpAccess::OnHostGPULoss(cp);
        return StandDown::kPassFailed;
      }

      // Pass 0 saved RTs into staging_rt (TRANSFER_DST_OPTIMAL), while pass `extra - 1`'s
      // RecordPostPassRestore was NOT submitted: reset CPU tracking to TRANSFER_DST_OPTIMAL
      // before recording recovery restore (and again if recovery fails to submit).
      auto reset_staging_to_dst = [&]() {
        for (const PassState::RtEntry& re : s.pass_state.rts) {
          if (re.staging_idx < o.staging_rt_images.size()) {
            o.staging_rt_images[re.staging_idx].layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
          }
        }
      };
      reset_staging_to_dst();

      VkCommandPool rec_pool = o.pass_cmd_pools[pass_idx];
      bool recovered = false;
      if (dfn.vkResetCommandPool(device, rec_pool, 0) == VK_SUCCESS) {
        VkCommandBufferBeginInfo rec_bi{};
        rec_bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        rec_bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (dfn.vkBeginCommandBuffer(cmd, &rec_bi) == VK_SUCCESS) {
          RecordPostPassRestore(cp, cmd, s.pass_state);
          GpuUnitEnd(vulkan_device, cmd, neutral::gpu::UnitPart::kPass);
          if (dfn.vkEndCommandBuffer(cmd) == VK_SUCCESS &&
              dfn.vkResetFences(device, 1, &fence) == VK_SUCCESS) {
            VkSubmitInfo rec_si{};
            rec_si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            rec_si.commandBufferCount = 1;
            rec_si.pCommandBuffers = &cmd;
            VkResult rec_res;
            {
              gpu::vulkan::VulkanDevice::Queue::Acquisition queue_acq =
                  vulkan_device->AcquireQueue(vulkan_device->GetQueueFamilyGraphicsCompute(), 0);
              rec_res = dfn.vkQueueSubmit(queue_acq.GetQueue(), 1, &rec_si, fence);
            }
            if (rec_res == VK_SUCCESS) {
              o.pass_fence_in_flight[pass_idx] = true;
              // Close the kPass timestamp pair without recording pass_extra_swap so the partial
              // recovery batch harvests & frees the query slot without polluting BudgetGuard.
              GpuUnitSubmitted(neutral::gpu::UnitPart::kPass, false, 0, pass_idx);
              recovered = true;
            } else if (rec_res == VK_ERROR_DEVICE_LOST) {
              CpAccess::OnHostGPULoss(cp);
            }
          }
        }
      }
      if (!recovered) {
        reset_staging_to_dst();
        (void)WaitAllPassFences(vulkan_device);
        GpuUnitDisarm(neutral::gpu::UnitPart::kPass);
      }
      return StandDown::kPassFailed;
    }
    o.pass_fence_in_flight[pass_idx] = true;
  }

  GpuUnitSubmitted(neutral::gpu::UnitPart::kPass, false, 0, extra - 1u);
  s.pass_extra_ring[swap & 15u] = extra;
  s.pass_extra_swap[swap & 15u] = swap;
  if (s.gpu_time_enabled) {
    s.guard.NoteSubmittedExtra(extra);
    const i64 cpu_ticks = neutral::StampNow() - pass_cpu_start;
    if (cpu_ticks > 0) {
      s.guard.ObservePassCpu(StampMs(cpu_ticks), extra);
    }
  }

  if (ctx.presenter && ctx.refreshed && s.last_real_refresh_qpc != 0) {
    s.pending.active = true;
    s.pending.swap = swap;
    s.pending.count = extra;
    s.pending.next_idx = 0;
    s.pending.presented = 0;
    s.pending.late = 0;
    s.pending.dropped = 0;
    s.pending.ref_qpc = s.last_real_refresh_qpc;
    s.pending.width = s.swap_in.width;
    s.pending.height = s.swap_in.height;
    s.pending.is_8bpc = !s.swap_in.use_pwl_gamma_ramp && !s.swap_in.use_fxaa;
    s.pending.aspect_x = s.swap_in.display_aspect_ratio_x;
    s.pending.aspect_y = s.swap_in.display_aspect_ratio_y;
    s.pending.presenter = ctx.presenter;
    s.pending_presents_active = true;
  }

  return StandDown::kNone;
}

}  // namespace

void WaitPassFencesAndReset(VulkanCommandProcessor& cp) {
  if (!Enabled()) return;
  WaitPassFencesAndResetInternal(&cp, true, false);
}

// ---- Public hook surface ----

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
  if (g_destroyed) return;
  g_destroyed = true;
  g_finished = true;
  neutral::SetStoodDown(true);
  neutral::SetShutdownWriter(nullptr);
  if (Enabled()) {
    CountHook();
    WaitPassFencesAndResetInternal(&cp, true, true);
    St().obj.DestroyAll(CpAccess::Device(cp));
    WriteRateEnabledLine();
  } else {
    WriteRate60Line();
  }
}

void OnSwapEntry(VulkanCommandProcessor& cp) {
  if ((!Enabled() && !Instrumented()) || g_finished) return;
  CountHook();
  const u32 swap = neutral::NoteSwapEntry();
  if (!Enabled()) return;
  ClearPendingPresents(!cp.IsDraining());
  if (neutral::ShutdownRequested()) {
    WaitPassFencesAndResetInternal(&cp, true, false);
    g_finished = true;
    neutral::SetStoodDown(true);
    WriteRateEnabledLine();
    return;
  }
  UnitState& s = St();
  if (!s.gpu_time_tried) {
    GpuSetup(cp);
  }
  if (s.gpu_time_enabled) {
    GpuHarvest(cp);
    s.gpu_ledger.ClearLast();
    const u32 drain_to = neutral::gpu::FlushBound(swap, true);
    while (s.guard_drained_to < drain_to) {
      (void)s.gpu_ledger.Take(s.guard_drained_to++);
    }
  }
}

void MarkSwapTail(const DeferredCommandBuffer& list) {
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  if (!s.tick_kept) return;
  s.tick.swap_tail_set = true;
  s.tick.swap_tail_list = s.tick.lists;
  s.tick.swap_tail_elements = list.StreamSize();
}

void NoteSwapInputs(const SwapInputs& inputs) {
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  s.swap_in = inputs;
  const u32 swaps = neutral::SwapsEntered();
  s.swap_in_swap = swaps > 0 ? (swaps - 1) : 0;
}

void NoteCacheClear(bool cache_clear_requested) {
  if (!Enabled() || g_finished) return;
  CountHook();
  if (!cache_clear_requested) return;
  UnitState& s = St();
  WaitPassFencesAndResetInternal(s.cp, false, false);
  for (ShaderCacheEntry& e : s.shader_cache) e = ShaderCacheEntry{};
  if (s.tick_kept) {
    s.tick.cache_clear = true;
  }
}

void AfterRefresh(VulkanCommandProcessor& cp, gpu::Presenter* presenter, bool refreshed) {
  (void)cp;
  (void)presenter;
  if ((!Enabled() && !Instrumented()) || g_finished) return;
  CountHook();
  if (!Enabled()) return;
  UnitState& s = St();
  if (refreshed) {
    s.last_real_refresh_qpc = neutral::StampNow();
    if (s.gpu_time_enabled) {
      const u32 swaps = neutral::SwapsEntered();
      if (swaps > 0) {
        s.gpu_ledger.MarkRefresh(swaps - 1u);
      }
    }
  }
}

PassResult MakePredicted(const Context& ctx, float t) {
  if (!Enabled() || g_finished) return {StandDown::kOff, 0};
  CountHook();
  UnitState& s = St();
  const u32 swaps = neutral::SwapsEntered();
  const u32 swap = swaps > 0 ? (swaps - 1u) : 0;
  if (Latch().force_scene_on) {
    neutral::SetSceneAllows(true, swap);
  }
  const u64 now = neutral::ReadScene();
  const bool gate =
      !ctx.draining && (Latch().force_scene_on ? (swap >= 2u) : neutral::SceneGate(now, s.scene_prev));
  s.scene_prev = now;

  StandDown reason = StandDown::kScene;
  if (gate) {
    EnterFight(s, swap);
    s.scene_span.NoteFightSwap(swap);
    s.fight_tick_ring[swap & 15u] = swap;
    neutral::SetStoodDown(false);
    if (s.counts.fight_ticks > 0) {
      if (s.last_tick_presented_any) {
        s.current_gap = 0;
      } else {
        ++s.current_gap;
        if (s.current_gap > s.counts.longest_gap) {
          s.counts.longest_gap = s.current_gap;
        }
      }
    }
    s.last_tick_presented_any = false;
    if (!s.gpu_time_enabled) {
      s.late_window.Note(s.last_tick_made, s.last_tick_late_or_dropped);
    }
    s.last_tick_made = false;
    s.last_tick_late_or_dropped = false;
    ++s.counts.fight_ticks;
    reason = RunPredictedPass(ctx, swap, t);
  } else {
    ClearPendingPresents(false);
    s.in_fight = false;
    neutral::SetStoodDown(true);
    s.current_gap = 0;
    s.last_tick_presented_any = false;
    s.last_tick_made = false;
    s.last_tick_late_or_dropped = false;
  }

  const bool made = reason == StandDown::kNone;
  if (made) {
    ++s.counts.made;
    s.last_tick_made = true;
  } else {
    const u32 r = static_cast<u32>(reason);
    if (r < neutral::kStandDownCount) {
      ++s.counts.standdown[r];
    }
  }
  if (ctx.draining || (ctx.cp && ctx.cp->IsDraining())) {
    s.closed_through = swap;
    AbortOnDrain(s);
  } else {
    CloseTick(ctx.cp ? ctx.cp : s.cp, swap);
  }
  return {reason, made ? s.unit_seq_next : 0};
}

bool HasPendingPresents() {
  if (!Enabled() || g_finished) return false;
  const UnitState& s = St();
  return s.pending_presents_active && s.pending.active && s.pending.next_idx < s.pending.count;
}

void WaitForRegisterWake(VulkanCommandProcessor& cp, rex::platform::Event* wake_event,
                         std::chrono::milliseconds timeout) {
  if (!Enabled() || g_finished || cp.IsDraining()) return;
  CountHook();
  UnitState& s = St();
  if (!s.pending.active || !wake_event) {
    if (wake_event) {
      rex::platform::Wait(wake_event, false, timeout);
    }
    return;
  }

  const gpu::vulkan::VulkanDevice* dev = CpAccess::Device(cp);
  const i64 qpc_freq = neutral::StampFrequency();
  const neutral::PaceLimits limits{qpc_freq};
  const i64 enter_qpc = neutral::StampNow();
  const i64 timeout_end_qpc =
      enter_qpc + (static_cast<i64>(std::max<i64>(0, timeout.count())) * qpc_freq) / 1000;

  while (s.pending.active && s.pending.next_idx < s.pending.count && !g_finished && !cp.IsDraining()) {
    const u32 idx = s.pending.next_idx;
    const i64 now = neutral::StampNow();
    if (now >= timeout_end_qpc) break;
    const bool ready = IsPassSlotComplete(dev, idx);
    const neutral::PaceAction act =
        neutral::AtCheckSlot(now, s.pending.ref_qpc, idx, s.pending.count, ready, false, limits);
    if (act == neutral::PaceAction::kPresent) {
      if (PresentPredicted(cp, idx)) {
        ++s.counts.presented;
        ++s.pending.presented;
        neutral::AddPresentedCount(1);
        s.last_tick_presented_any = true;
      } else {
        ++s.counts.dropped;
        ++s.pending.dropped;
        s.last_tick_late_or_dropped = true;
      }
      ++s.pending.next_idx;
      continue;
    }
    if (act == neutral::PaceAction::kLate) {
      ++s.counts.late;
      ++s.pending.late;
      s.last_tick_late_or_dropped = true;
      ++s.pending.next_idx;
      continue;
    }

    const i64 target = neutral::SlotTarget(s.pending.ref_qpc, idx, s.pending.count, limits);
    const i64 slice_ms = detail::ComputeWaitSliceMs(now, target, timeout_end_qpc, qpc_freq);
    if (slice_ms <= 0) break;
    const rex::platform::WaitResult wr =
        rex::platform::Wait(wake_event, false, std::chrono::milliseconds(slice_ms));
    if (wr == rex::platform::WaitResult::kSuccess) {
      // The guest vblank or a kick woke the GPU thread: drain any due slots non-blockingly and
      // return immediately.
      if (!cp.IsDraining()) {
        DrainDuePresents(cp);
      }
      return;
    }
  }

  if (cp.IsDraining()) return;
  if (s.pending.active && s.pending.next_idx >= s.pending.count) {
    ClearPendingPresents(true);
  }

  const i64 now = neutral::StampNow();
  if (now < timeout_end_qpc && qpc_freq > 0 && !cp.IsDraining()) {
    const i64 rem_ms = ((timeout_end_qpc - now) * 1000 + qpc_freq - 1) / qpc_freq;
    if (rem_ms > 0) {
      rex::platform::Wait(wake_event, false, std::chrono::milliseconds(rem_ms));
    }
  }
}

void OnBeginSubmission(VulkanCommandProcessor& cp, bool skip_tick) {
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  s.cp = &cp;
  if (!skip_tick && s.pending.active) {
    DrainDuePresents(cp);
  }
  const gpu::vulkan::VulkanDevice* dev = CpAccess::Device(cp);
  s.obj.vulkan_device = dev;
  s.openings.BeginOpening();
  (void)s.hold.EndIfComplete([&] { return ArePassFencesComplete(dev); }, s.tick_kept, s.tick.lists);
  if (!s.obj.retired_buffers.empty()) {
    s.obj.ReclaimRetiredBuffers(dev, cp.GetCompletedSubmission(), ArePassFencesComplete(dev));
  }
  if (!skip_tick && !s.tick_started) {
    StartTick(cp);
  }
}

bool HoldReclaim() {
  if (!Enabled() || g_finished) return false;
  CountHook();
  UnitState& s = St();
  const bool held = s.hold.HoldReclaim(s.tick_kept, s.tick.lists);
  s.counts.held_in_tick = s.hold.held_in_tick;
  return held;
}

bool ForceRelease() {
  if (!Enabled() || g_finished) return false;
  CountHook();
  return St().hold.ForceRelease();
}

u64 ReclaimFrame(u64 frame_completed) {
  if (!Enabled() || g_finished) return frame_completed;
  CountHook();
  UnitState& s = St();
  const u64 f_safe = neutral::SafeFrame(PassInFlight(), s.pass_first_frame);
  s.openings.Note(neutral::ReclaimCapped(frame_completed, f_safe));
  s.counts.reclaim_deferred = s.openings.deferred;
  return neutral::CappedReclaimFrame(frame_completed, f_safe);
}

bool SkipFrameReclaim(u64 frame_completed) {
  if (!Enabled() || g_finished) return false;
  CountHook();
  UnitState& s = St();
  const u64 f_safe = neutral::SafeFrame(PassInFlight(), s.pass_first_frame);
  const bool capped = neutral::ReclaimCapped(frame_completed, f_safe);
  s.openings.Note(capped);
  s.counts.reclaim_deferred = s.openings.deferred;
  return capped;
}

void OnEndSubmission(const DeferredCommandBuffer& list, bool is_swap) {
  if ((!Enabled() && !Instrumented()) || g_finished) return;
  CountHook();
  if (!Enabled()) return;
  UnitState& s = St();
  s.hold.ListSubmitted();
  if (s.tick_started && s.tick_kept && s.cp) {
    KeepSubmission(*s.cp, list, is_swap);
  }
}

void BeforeRealExecute(VulkanCommandProcessor& cp, VkCommandBuffer cmd, bool is_swap) {
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  const gpu::vulkan::VulkanDevice* dev = CpAccess::Device(cp);
  if (s.start_save_pending && s.tick_kept && cmd != VK_NULL_HANDLE) {
    GpuUnitBegin(dev, cmd, neutral::gpu::UnitPart::kStartSave, s.tick.swap);
    if (TakeStartSave(cp, cmd)) {
      GpuUnitEnd(dev, cmd, neutral::gpu::UnitPart::kStartSave);
      GpuUnitSubmitted(neutral::gpu::UnitPart::kStartSave, true, cp.GetCurrentSubmission(), 0);
    } else {
      GpuUnitDisarm(neutral::gpu::UnitPart::kStartSave);
    }
  }
  if (s.gpu_time_enabled && dev && cmd != VK_NULL_HANDLE && s.obj.gpu_query_pool != VK_NULL_HANDLE) {
    const u32 tick = neutral::gpu::SubmissionTick(is_swap, neutral::SwapsEntered());
    const u32 pair = s.gpu_ledger.BeginReal(cp.GetCurrentSubmission(), tick, is_swap);
    s.gpu_cur_real_pair = pair;
    if (pair != neutral::gpu::kNoPair) {
      const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
      dfn.vkCmdResetQueryPool(cmd, s.obj.gpu_query_pool, 2u * pair, 2u);
      dfn.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s.obj.gpu_query_pool,
                              2u * pair);
    }
  }
}

void AfterRealExecute(VulkanCommandProcessor& cp, VkCommandBuffer cmd) {
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  if (!s.gpu_time_enabled || cmd == VK_NULL_HANDLE || s.obj.gpu_query_pool == VK_NULL_HANDLE) {
    s.gpu_cur_real_pair = neutral::gpu::kNoPair;
    return;
  }
  const u32 pair = s.gpu_cur_real_pair;
  s.gpu_cur_real_pair = neutral::gpu::kNoPair;
  if (pair == neutral::gpu::kNoPair) return;
  const gpu::vulkan::VulkanDevice* dev = CpAccess::Device(cp);
  if (!dev) return;
  const gpu::vulkan::VulkanDevice::Functions& dfn = dev->GetFunctions();
  dfn.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s.obj.gpu_query_pool,
                          2u * pair + 1u);
}

void OnDraw(VulkanCommandProcessor& cp, const VulkanShader* vs, const VulkanShader* ps,
            xenos::PrimitiveType prim, u32 index_count) {
  if ((!Enabled() && !Instrumented()) || g_finished) return;
  CountHook();
  if (!Enabled()) return;
  UnitState& s = St();
  if (!s.tick_kept) return;

  KeptTick& t = s.tick;
  CaptureSlot& slot = s.caps[t.swap % kCaptureSlots];

  DrawNote d;
  d.block = s.vc_buffer != VK_NULL_HANDLE && s.vc_gen == s.tick_gen;
  if (d.block) {
    d.vc_buffer = s.vc_buffer;
    d.vc_offset = s.vc_offset;
    d.vc_size = s.vc_size;
    d.vc_cpu_offset = s.vc_cpu_offset;
    d.vconst_id = s.vc_id;
  }
  d.list = t.lists;

  DrawCap c;
  const u64 vs_hash = vs ? vs->GetUcodeDataHash() : 0;
  c.key.vs = vs_hash;
  c.key.ps = ps ? ps->GetUcodeDataHash() : 0;
  c.key.primitive = static_cast<u32>(prim);
  c.key.index_count = index_count;

  const u32 float4s = d.block ? static_cast<u32>(d.vc_size / 16) : 0;
  if (vs) {
    ShaderCacheEntry& ce = s.shader_cache[(uintptr_t(vs) >> 4) & (kShaderCacheSize - 1)];
    if (ce.ptr != vs || ce.hash != vs_hash) {
      ce.ptr = vs;
      ce.hash = vs_hash;
      detail::ResolvePredPackedIndices(vs->GetConstantRegisterMap(), ce.used, ce.raw_packed);
    }
    c.used = ce.used;
    for (u32 i = 0; i < neutral::kPredRegCount; ++i) {
      c.packed[i] = ce.raw_packed[i] < float4s ? ce.raw_packed[i] : UINT32_MAX;
    }
    if (c.used != 0) {
      if (const u32* regs = CpAccess::Regs(cp)) {
        auto copy_group = [&](u32 slot_base, u32 reg_base) {
          const u32 mask = (c.used >> slot_base) & 0xFu;
          if (mask == 0xFu) {
            std::memcpy(
                &c.regs[slot_base * 4],
                &regs[std::to_underlying(xenos::Register::SHADER_CONSTANT_000_X) + 4 * reg_base],
                16 * sizeof(u32));
          } else if (mask != 0) {
            for (u32 k = 0; k < 4; ++k) {
              if (mask & (u32{1} << k)) {
                std::memcpy(&c.regs[(slot_base + k) * 4],
                            &regs[std::to_underlying(xenos::Register::SHADER_CONSTANT_000_X) +
                                  4 * (reg_base + k)],
                            4 * sizeof(u32));
              }
            }
          }
        };
        copy_group(0, 21);   // c21-c24: rigid MVP / main camera VP
        copy_group(4, 50);   // c50-c53: bone 0
        copy_group(8, 54);   // c54-c57: bone 1
        copy_group(12, 58);  // c58-c61: bone 2
        copy_group(16, 62);  // c62-c65: bone 3
        copy_group(20, 29);  // c29-c32: skinned / world-space / reflection camera VP
        copy_group(24, 12);  // c12-c15: shadow-map MVP
      }
    }
  } else {
    for (u32 i = 0; i < neutral::kPredRegCount; ++i) {
      c.packed[i] = UINT32_MAX;
    }
  }

  const size_t cap = t.draws.capacity();
  t.draws.push_back(d);
  Grew(t.draws, cap);
  const size_t slot_cap = slot.draws.capacity();
  slot.draws.push_back(c);
  Grew(slot.draws, slot_cap);
}

u8* BeginVertexConstants(VkBuffer buffer, VkDeviceSize offset, size_t size) {
  if (!Enabled() || g_finished) return nullptr;
  CountHook();
  UnitState& s = St();
  s.vc_buffer = buffer;
  s.vc_offset = offset;
  s.vc_size = size;
  s.vc_gen = s.tick_gen;
  s.vc_id = ++s.next_vc_id;
  if (!s.tick_kept || size == 0) {
    s.vc_cpu_offset = SIZE_MAX;
    return nullptr;
  }
  KeptTick& t = s.tick;
  const size_t cap = t.vc_cpu_buf.capacity();
  const size_t cpu_off = t.vc_cpu_buf.size();
  t.vc_cpu_buf.resize(cpu_off + size);
  Grew(t.vc_cpu_buf, cap);
  if (size == 16) {
    std::memset(t.vc_cpu_buf.data() + cpu_off, 0, 16);
  }
  s.vc_cpu_offset = cpu_off;
  return t.vc_cpu_buf.data() + cpu_off;
}

void NoteConstantsBind(
    size_t cmd_elem_offset,
    const std::array<VkBuffer, SPIRVShaderTranslator::kConstantBufferCount>& key_buffers) {
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  if (!s.tick_kept) return;
  KeptTick& t = s.tick;
  ConstantsBindRec rec;
  rec.sub_idx = t.lists;
  rec.cmd_elem_offset = cmd_elem_offset;
  rec.vconst_id = (s.vc_buffer != VK_NULL_HANDLE && s.vc_gen == s.tick_gen) ? s.vc_id : 0;
  rec.key_buffers = key_buffers;
  const size_t cap = t.const_binds.capacity();
  t.const_binds.push_back(rec);
  Grew(t.const_binds, cap);
}

void NoteRange(u32 address, u32 length, bool scaled) {
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  if (!s.tick_kept || length == 0) return;
  std::vector<neutral::GuestRange>& v = scaled ? s.tick.scaled_ranges : s.tick.ranges;
  const size_t cap = v.capacity();
  v.push_back(neutral::GuestRange{address, length});
  Grew(v, cap);
}

void NoteMemexportRanges(const std::vector<draw_state::MemExportRange>& ranges) {
  if (!Enabled() || g_finished) return;
  CountHook();
  for (const draw_state::MemExportRange& range : ranges) {
    NoteRange(range.base_address_dwords << 2, range.size_bytes, false);
  }
}

void NoteRenderTargetUsed(VkImage image, VkFormat format, VkExtent2D extent,
                          VkSampleCountFlagBits samples, VkImageAspectFlags aspect,
                          VkImageLayout start_layout, VkImageLayout end_layout,
                          bool covered_cleared_first, u32 clear_min_row, u32 clear_max_row) {
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  if (!s.tick_kept || image == VK_NULL_HANDLE) return;
  KeptTick& t = s.tick;
  for (RtUseRec& rec : t.rt_uses) {
    if (rec.image == image) {
      rec.end_layout = end_layout;
      return;
    }
  }
  RtUseRec rec{};
  rec.image = image;
  rec.format = format;
  rec.extent = extent;
  rec.samples = samples;
  rec.aspect = aspect;
  rec.start_layout = start_layout;
  rec.end_layout = end_layout;
  rec.first_use = covered_cleared_first ? 1u : 2u;
  rec.clear_min_row = clear_min_row;
  rec.clear_max_row = clear_max_row;
  const size_t cap = t.rt_uses.capacity();
  t.rt_uses.push_back(rec);
  Grew(t.rt_uses, cap);
}

void NoteRenderTargetDestroyed(VkImage image) {
  if (!Enabled() || g_finished || image == VK_NULL_HANDLE) return;
  CountHook();
  UnitState& s = St();
  for (StagingRtImage& st : s.obj.staging_rt_images) {
    if (st.rt_image == image) {
      st.rt_image = VK_NULL_HANDLE;
    }
  }
  for (VkImage& prev : s.prev_cleared_rts) {
    if (prev == image) prev = VK_NULL_HANDLE;
  }
  if (s.tick_kept) {
    for (RtUseRec& rec : s.tick.rt_uses) {
      if (rec.image == image) {
        rec.image = VK_NULL_HANDLE;
        s.tick.rt_destroyed = true;
      }
    }
  }
}

void NoteEDRAMModified() {
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  if (s.tick_kept) {
    s.tick.edram_modified = true;
  }
}

void NoteTextureUploaded(VkImage image, VkFormat format, VkExtent3D extent, u32 mip_level,
                         u32 array_layer, VkImageAspectFlags aspect, VkImageLayout start_layout,
                         VkImageLayout end_layout, bool start_was_guest_sampled) {
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  if (!s.tick_kept || image == VK_NULL_HANDLE) return;
  KeptTick& t = s.tick;

  bool have_img = false;
  for (TexImageFirstState& st : t.tex_image_states) {
    if (st.image == image) {
      have_img = true;
      break;
    }
  }
  if (!have_img) {
    TexImageFirstState st{};
    st.image = image;
    st.start_layout = start_layout;
    st.start_was_guest_sampled = start_was_guest_sampled;
    const size_t icap = t.tex_image_states.capacity();
    t.tex_image_states.push_back(st);
    Grew(t.tex_image_states, icap);
  }

  for (TexUploadRec& u : t.tex_uploads) {
    if (u.image == image && u.mip_level == mip_level && u.array_layer == array_layer) {
      u.format = format;
      u.extent = extent;
      u.aspect = aspect;
      u.end_layout = end_layout;
      return;
    }
  }

  TexUploadRec rec{};
  rec.image = image;
  rec.format = format;
  rec.extent = extent;
  rec.mip_level = mip_level;
  rec.array_layer = array_layer;
  rec.aspect = aspect;
  rec.start_layout = start_layout;
  rec.end_layout = end_layout;
  const size_t cap = t.tex_uploads.capacity();
  t.tex_uploads.push_back(rec);
  Grew(t.tex_uploads, cap);
}

void NoteTextureDestroyed(VkImage image) {
  if (!Enabled() || g_finished || image == VK_NULL_HANDLE) return;
  CountHook();
  UnitState& s = St();
  for (u32 slot = 0; slot < 2; ++slot) {
    for (StartTexRec& x : s.carry_tex[slot]) {
      if (x.image == image) x.image = VK_NULL_HANDLE;
    }
  }
  for (StartTexRec& x : s.start_tex) {
    if (x.image == image) x.image = VK_NULL_HANDLE;
  }
  if (s.tick_kept) {
    for (TexUploadRec& u : s.tick.tex_uploads) {
      if (u.image == image) {
        u.image = VK_NULL_HANDLE;
        s.tick.texture_destroyed = true;
      }
    }
  }
}

void NoteSamplerDestroyed(VulkanCommandProcessor& cp) {
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  const gpu::vulkan::VulkanDevice* dev = CpAccess::Device(cp);
  if (PassInFlight() || !ArePassFencesComplete(dev)) {
    ++s.counts.sampler_reuse;
    WaitPassFencesAndResetInternal(&cp, false, false);
  }
  if (s.tick_kept) {
    s.tick.pool_reset = true;
  }
}

void NoteReadbackReleased(VkBuffer buffer) {
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  if (buffer == VK_NULL_HANDLE || !s.tick_kept) return;
  KeptTick& t = s.tick;
  t.readback_destroyed = true;
  for (VkBuffer existing : t.released_readback) {
    if (existing == buffer) return;
  }
  const size_t cap = t.released_readback.capacity();
  t.released_readback.push_back(buffer);
  Grew(t.released_readback, cap);
}

void NoteDescriptorPoolReset() {
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  WaitPassFencesAndResetInternal(s.cp, false, false);
  const gpu::vulkan::VulkanDevice* dev = s.cp ? CpAccess::Device(*s.cp) : s.obj.vulkan_device;
  s.obj.DestroyPatchedConstDescriptors(dev);
  if (s.tick_kept) {
    s.tick.pool_reset = true;
  }
}

void OnDrainGpu(VulkanCommandProcessor& cp) {
  (void)cp;
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  if (s.gpu_time_enabled && (s.in_fight || s.tick_kept || s.pending.active)) {
    s.guard.NoteRollbackDrain(neutral::SwapsEntered(), Latch().target_extra);
  }
  AbortOnDrain(s);
}

}  // namespace rex::gpu::vulkan::unlocked
