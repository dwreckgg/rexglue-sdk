// Unlocked frame rate for the Vulkan Xenos backend:
// - Task 3: lifecycle, rate latch, shutdown writer, and zero-cost 60 FPS hook surface.
// - Task 4: per-tick deferred stream capture, draw pairing & transform prediction, persistently
//   mapped predicted vertex UBO buffer (`pred_const_buf_`), cached patched constants descriptor
//   pool, and `ReplayTickDraws` command replay.
// State save/restore, swap tail, pacing, and multi-pass orchestration land in Tasks 5-7.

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

#include <rex/gpu/unlocked/const_copies.h>
#include <rex/gpu/unlocked/mode.h>
#include <rex/gpu/unlocked/pacing.h>
#include <rex/gpu/unlocked/pairing.h>
#include <rex/gpu/unlocked/pass_rules.h>
#include <rex/gpu/unlocked/predict_math.h>
#include <rex/gpu/unlocked/scene.h>
#include <rex/logging/log_category.h>
#include "gpu/xenos/host/vulkan/vulkan_objects.h"
#include "gpu/xenos/vulkan/command_processor.h"
#include "gpu/xenos/vulkan/deferred_command_buffer.h"
#include "gpu/xenos/vulkan/shader.h"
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

struct KeptTick {
  u32 swap = 0;
  u64 first_frame = 0;
  u32 lists = 0;
  std::vector<KeptSubmission> submissions;
  std::vector<DrawNote> draws;
  std::vector<u8> vc_cpu_buf;
  std::vector<ConstantsBindRec> const_binds;
  bool cache_clear = false;
  bool pool_reset = false;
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

struct PassObjects {
  const gpu::vulkan::VulkanDevice* vulkan_device = nullptr;
  PredConstBuffer pred_const_buf;
  std::vector<VkDescriptorPool> patched_const_pools;
  u32 patched_const_pool_remaining = 0;
  std::unordered_map<PatchedConstSetKey, VkDescriptorSet, PatchedConstSetKey::Hasher>
      patched_const_sets;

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

  void DestroyAll(const gpu::vulkan::VulkanDevice* dev) {
    const gpu::vulkan::VulkanDevice* target = dev ? dev : vulkan_device;
    DestroyPatchedConstDescriptors(target);
    pred_const_buf.Destroy(target);
    vulkan_device = nullptr;
  }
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

  std::vector<VkBuffer> released_pending;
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

  PassObjects obj;
};

UnitState& St() {
  static UnitState s;
  return s;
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

// ---- Tick capture helpers ----

bool WantKeep() {
  if (!Latch().enabled) return false;
  return neutral::SceneAllows(St().scene_prev);
}

void ResetTick(KeptTick& t, u32 swap, u64 first_frame) {
  t.swap = swap;
  t.first_frame = first_frame;
  t.lists = 0;
  t.draws.clear();
  t.vc_cpu_buf.clear();
  t.const_binds.clear();
  t.cache_clear = false;
  t.pool_reset = false;
  t.swap_tail_set = false;
  t.swap_tail_list = 0;
  t.swap_tail_elements = 0;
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
  s.released_pending.clear();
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
  for (VkBuffer released : s.released_pending) {
    if (released == VK_NULL_HANDLE) continue;
    bool present = false;
    for (VkBuffer existing : k.readback) {
      if (existing == released) {
        present = true;
        break;
      }
    }
    if (!present) {
      const size_t rcap = k.readback.capacity();
      k.readback.push_back(released);
      Grew(k.readback, rcap);
    }
  }
  s.released_pending.clear();
  ++t.lists;
}

void CloseTick(u32 swap) {
  UnitState& s = St();
  if (s.tick_kept) {
    KeptTick& t = s.tick;
    if (t.lists > 0) ++s.counts.kept;
    if (t.swap != swap) {
      s.caps[t.swap % kCaptureSlots].swap = UINT32_MAX;
    }
    ResetTick(t, swap, 0);
  }
  s.tick_started = false;
  s.tick_kept = false;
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
  if (tk.pool_reset) {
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

  const f32 t0 = extra_count == 1 ? single_t : (1.0f / static_cast<f32>(extra_count + 1));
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
  if (!o.pred_const_buf.Ensure(vulkan_device, needed_bytes, buf_reallocated)) {
    return StandDown::kPassFailed;
  }
  if (buf_reallocated) {
    o.DestroyPatchedConstDescriptors(vulkan_device);
  }
  if (!neutral::UboSliceFits(final_last_dst, kMaxFloatConstantsSize, o.pred_const_buf.size)) {
    return StandDown::kPassFailed;
  }

  const size_t stage_cap = s.ring_stage.capacity();
  s.ring_stage.resize(static_cast<size_t>(written_bytes));
  Grew(s.ring_stage, stage_cap);

  for (u32 pass_idx = 0; pass_idx < extra_count; ++pass_idx) {
    const f32 t_p = extra_count == 1
                        ? single_t
                        : static_cast<f32>(pass_idx + 1) / static_cast<f32>(extra_count + 1);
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
        const DrawCap& pc = cp1.draws[j];
        f64 gd[neutral::kPredGroupCount];
        group_damp_for(entry.def_draw, j, gd);
        u32 pass_pred[neutral::kPredFloatCount];
        for (u32 r = 0; r < neutral::kPredRegCount; ++r) {
          if (!(cd.rows & (u32{1} << r))) continue;
          const f32 tr = t_p * static_cast<f32>(gd[r >> 2]);
          for (u32 k = 0; k < 4; ++k) {
            pass_pred[r * 4 + k] =
                neutral::PredictBits(RegBits(c.regs, r * 4 + k), RegBits(pc.regs, r * 4 + k), tr);
          }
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
  if (g_finished) return;
  g_finished = true;
  neutral::SetStoodDown(true);
  neutral::SetShutdownWriter(nullptr);
  if (Enabled()) {
    CountHook();
    St().obj.DestroyAll(CpAccess::Device(cp));
    WriteRateEnabledLine();
  } else {
    WriteRate60Line();
  }
}

void OnSwapEntry(VulkanCommandProcessor& cp) {
  (void)cp;
  if ((!Enabled() && !Instrumented()) || g_finished) return;
  CountHook();
  (void)neutral::NoteSwapEntry();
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
  for (ShaderCacheEntry& e : s.shader_cache) e = ShaderCacheEntry{};
  if (s.obj.vulkan_device) {
    s.obj.DestroyPatchedConstDescriptors(s.obj.vulkan_device);
  }
  if (s.tick_kept) {
    s.tick.cache_clear = true;
  }
}

void AfterRefresh(VulkanCommandProcessor& cp, gpu::Presenter* presenter, bool refreshed) {
  (void)cp;
  (void)presenter;
  (void)refreshed;
  if ((!Enabled() && !Instrumented()) || g_finished) return;
  CountHook();
}

PassResult MakePredicted(const Context& ctx, float t) {
  (void)ctx;
  (void)t;
  if (!Enabled() || g_finished) return {StandDown::kOff, 0};
  CountHook();
  UnitState& s = St();
  const u32 swaps = neutral::SwapsEntered();
  const u32 swap = swaps > 0 ? (swaps - 1) : 0;
  const u64 now = neutral::ReadScene();
  const bool gate = neutral::SceneGate(now, s.scene_prev);
  s.scene_prev = now;

  StandDown reason = StandDown::kScene;
  if (gate) {
    ++s.counts.fight_ticks;
    // Task 5 & 6 wire state save/restore, swap-tail execution, and pacing before replay submits.
    reason = StandDown::kPassFailed;
  }
  const u32 r = static_cast<u32>(reason);
  if (r < neutral::kStandDownCount) {
    ++s.counts.standdown[r];
  }
  CloseTick(swap);
  return {reason, 0};
}

bool HasPendingPresents() {
  if (!Enabled() || g_finished) return false;
  return false;
}

void WaitForRegisterWake(VulkanCommandProcessor& cp, std::chrono::milliseconds timeout) {
  (void)cp;
  (void)timeout;
  if (!Enabled() || g_finished) return;
  CountHook();
}

void OnBeginSubmission(VulkanCommandProcessor& cp) {
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  s.cp = &cp;
  if (!s.tick_started) {
    StartTick(cp);
  }
}

bool HoldReclaim() {
  if (!Enabled() || g_finished) return false;
  CountHook();
  return false;
}

bool ForceRelease() {
  if (!Enabled() || g_finished) return false;
  CountHook();
  return false;
}

u64 ReclaimFrame(u64 frame_completed) {
  if (!Enabled() || g_finished) return frame_completed;
  CountHook();
  return frame_completed;
}

bool SkipFrameReclaim(u64 frame_completed) {
  (void)frame_completed;
  if (!Enabled() || g_finished) return false;
  CountHook();
  return false;
}

void OnEndSubmission(const DeferredCommandBuffer& list, bool is_swap) {
  if ((!Enabled() && !Instrumented()) || g_finished) return;
  CountHook();
  if (!Enabled()) return;
  UnitState& s = St();
  if (s.tick_started && s.tick_kept && s.cp) {
    KeepSubmission(*s.cp, list, is_swap);
  }
}

void BeforeRealExecute(VulkanCommandProcessor& cp, VkCommandBuffer cmd, bool is_swap) {
  (void)cp;
  (void)cmd;
  (void)is_swap;
  if (!Enabled() || g_finished) return;
  CountHook();
}

void AfterRealExecute(VulkanCommandProcessor& cp, VkCommandBuffer cmd) {
  (void)cp;
  (void)cmd;
  if (!Enabled() || g_finished) return;
  CountHook();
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
  (void)address;
  (void)length;
  (void)scaled;
  if (!Enabled() || g_finished) return;
  CountHook();
}

void NoteMemexportRanges(const std::vector<draw_state::MemExportRange>& ranges) {
  (void)ranges;
  if (!Enabled() || g_finished) return;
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
  if (!Enabled() || g_finished) return;
  CountHook();
}

void NoteEDRAMModified() {
  if (!Enabled() || g_finished) return;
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
  if (!Enabled() || g_finished) return;
  CountHook();
}

void NoteReadbackReleased(VkBuffer buffer) {
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  if (buffer == VK_NULL_HANDLE || !s.tick_kept) return;
  const size_t cap = s.released_pending.capacity();
  s.released_pending.push_back(buffer);
  Grew(s.released_pending, cap);
}

void NoteDescriptorPoolReset() {
  if (!Enabled() || g_finished) return;
  CountHook();
  UnitState& s = St();
  if (s.obj.vulkan_device) {
    s.obj.DestroyPatchedConstDescriptors(s.obj.vulkan_device);
  }
  if (s.tick_kept) {
    s.tick.pool_reset = true;
  }
}

void OnDrainGpu(VulkanCommandProcessor& cp) {
  (void)cp;
  if (!Enabled() || g_finished) return;
  CountHook();
}

}  // namespace rex::gpu::vulkan::unlocked
