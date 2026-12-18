/**
 * @file        tests/unit/gpu/vulkan_unlocked_test.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include <rex/bit.h>
#include <rex/gpu/unlocked/gpu_time.h>
#include <rex/gpu/unlocked/mode.h>
#include <rex/gpu/unlocked/pacing.h>
#include <rex/gpu/unlocked/pairing.h>
#include <rex/gpu/unlocked/pass_rules.h>
#include "gpu/xenos/host/vulkan/vulkan_device.h"
#include "gpu/xenos/host/vulkan/vulkan_presenter.h"
#include "gpu/xenos/pipeline/shader/spirv_translator.h"
#include "gpu/xenos/vulkan/deferred_command_buffer.h"
#include "gpu/xenos/vulkan/unlocked_frames.h"

using rex::gpu::SPIRVShaderTranslator;
using rex::gpu::vulkan::DeferredCommandBuffer;
using rex::gpu::vulkan::VulkanCommandProcessor;
using rex::gpu::vulkan::VulkanDevice;
using rex::gpu::vulkan::VulkanGuestOutputImageUsage;

namespace {

template <typename Handle>
Handle MakeFakeHandle(uint64_t value) {
  if constexpr (std::is_pointer_v<Handle>) {
    return reinterpret_cast<Handle>(static_cast<uintptr_t>(value));
  } else {
    return static_cast<Handle>(value);
  }
}

struct RecordedBindDescriptorSets {
  VkPipelineBindPoint bind_point;
  VkPipelineLayout layout;
  uint32_t first_set;
  std::vector<VkDescriptorSet> sets;
  std::vector<uint32_t> dynamic_offsets;
};

struct RecordedCopyBuffer {
  VkBuffer src;
  VkBuffer dst;
  uint32_t region_count;
};

struct MockCommandLog {
  uint32_t bind_pipeline_calls = 0;
  uint32_t draw_calls = 0;
  uint32_t begin_query_calls = 0;
  uint32_t end_query_calls = 0;
  uint32_t reset_query_pool_calls = 0;
  uint32_t copy_query_pool_results_calls = 0;
  uint32_t pipeline_barrier_calls = 0;
  std::vector<RecordedBindDescriptorSets> descriptor_binds;
  std::vector<RecordedCopyBuffer> copy_buffers;

  void Clear() {
    bind_pipeline_calls = 0;
    draw_calls = 0;
    begin_query_calls = 0;
    end_query_calls = 0;
    reset_query_pool_calls = 0;
    copy_query_pool_results_calls = 0;
    pipeline_barrier_calls = 0;
    descriptor_binds.clear();
    copy_buffers.clear();
  }
};

MockCommandLog* g_mock_log = nullptr;

VKAPI_ATTR void VKAPI_CALL MockCmdBindPipeline(VkCommandBuffer, VkPipelineBindPoint, VkPipeline) {
  ++g_mock_log->bind_pipeline_calls;
}

VKAPI_ATTR void VKAPI_CALL MockCmdBindDescriptorSets(VkCommandBuffer,
                                                     VkPipelineBindPoint bind_point,
                                                     VkPipelineLayout layout, uint32_t first_set,
                                                     uint32_t descriptor_set_count,
                                                     const VkDescriptorSet* descriptor_sets,
                                                     uint32_t dynamic_offset_count,
                                                     const uint32_t* dynamic_offsets) {
  RecordedBindDescriptorSets rec{};
  rec.bind_point = bind_point;
  rec.layout = layout;
  rec.first_set = first_set;
  rec.sets.assign(descriptor_sets, descriptor_sets + descriptor_set_count);
  if (dynamic_offset_count && dynamic_offsets) {
    rec.dynamic_offsets.assign(dynamic_offsets, dynamic_offsets + dynamic_offset_count);
  }
  g_mock_log->descriptor_binds.push_back(std::move(rec));
}

VKAPI_ATTR void VKAPI_CALL MockCmdCopyBuffer(VkCommandBuffer, VkBuffer src, VkBuffer dst,
                                             uint32_t region_count, const VkBufferCopy*) {
  g_mock_log->copy_buffers.push_back({src, dst, region_count});
}

VKAPI_ATTR void VKAPI_CALL MockCmdDraw(VkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t) {
  ++g_mock_log->draw_calls;
}

VKAPI_ATTR void VKAPI_CALL MockCmdBeginQuery(VkCommandBuffer, VkQueryPool, uint32_t,
                                             VkQueryControlFlags) {
  ++g_mock_log->begin_query_calls;
}

VKAPI_ATTR void VKAPI_CALL MockCmdEndQuery(VkCommandBuffer, VkQueryPool, uint32_t) {
  ++g_mock_log->end_query_calls;
}

VKAPI_ATTR void VKAPI_CALL MockCmdResetQueryPool(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t) {
  ++g_mock_log->reset_query_pool_calls;
}

VKAPI_ATTR void VKAPI_CALL MockCmdCopyQueryPoolResults(VkCommandBuffer, VkQueryPool, uint32_t,
                                                       uint32_t, VkBuffer, VkDeviceSize,
                                                       VkDeviceSize, VkQueryResultFlags) {
  ++g_mock_log->copy_query_pool_results_calls;
}

VKAPI_ATTR void VKAPI_CALL MockCmdPipelineBarrier(VkCommandBuffer, VkPipelineStageFlags,
                                                  VkPipelineStageFlags, VkDependencyFlags, uint32_t,
                                                  const VkMemoryBarrier*, uint32_t,
                                                  const VkBufferMemoryBarrier*, uint32_t,
                                                  const VkImageMemoryBarrier*) {
  ++g_mock_log->pipeline_barrier_calls;
}

VulkanDevice::Functions MakeMockFunctions() {
  VulkanDevice::Functions dfn{};
  dfn.vkCmdBindPipeline = &MockCmdBindPipeline;
  dfn.vkCmdBindDescriptorSets = &MockCmdBindDescriptorSets;
  dfn.vkCmdCopyBuffer = &MockCmdCopyBuffer;
  dfn.vkCmdDraw = &MockCmdDraw;
  dfn.vkCmdBeginQuery = &MockCmdBeginQuery;
  dfn.vkCmdEndQuery = &MockCmdEndQuery;
  dfn.vkCmdResetQueryPool = &MockCmdResetQueryPool;
  dfn.vkCmdCopyQueryPoolResults = &MockCmdCopyQueryPoolResults;
  dfn.vkCmdPipelineBarrier = &MockCmdPipelineBarrier;
  return dfn;
}

}  // namespace

REX_TEST_CASE("VulkanGuestOutputImageUsage adds transfer dst only when unlocked",
              "[gpu][vulkan_unlocked]") {
  constexpr VkImageUsageFlags kBaseUsage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT;

  static_assert(VulkanGuestOutputImageUsage(60) == kBaseUsage);
  static_assert((VulkanGuestOutputImageUsage(60) & VK_IMAGE_USAGE_TRANSFER_DST_BIT) == 0);
  static_assert(VulkanGuestOutputImageUsage(120) == (kBaseUsage | VK_IMAGE_USAGE_TRANSFER_DST_BIT));
  static_assert(VulkanGuestOutputImageUsage(240) == (kBaseUsage | VK_IMAGE_USAGE_TRANSFER_DST_BIT));
  static_assert(VulkanGuestOutputImageUsage(0) == (kBaseUsage | VK_IMAGE_USAGE_TRANSFER_DST_BIT));

  CHECK(VulkanGuestOutputImageUsage(60) == kBaseUsage);
  CHECK((VulkanGuestOutputImageUsage(60) & VK_IMAGE_USAGE_TRANSFER_DST_BIT) == 0);
  for (int32_t rate : {120, 240, 0}) {
    INFO("rate=" << rate);
    const VkImageUsageFlags usage = VulkanGuestOutputImageUsage(rate);
    CHECK((usage & kBaseUsage) == kBaseUsage);
    CHECK((usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0);
  }
}

REX_TEST_CASE("DeferredCommandBuffer exposes stream accessors, replay hooks, and empty slice",
              "[gpu][vulkan_unlocked]") {
  alignas(std::max_align_t) std::byte dummy_cp_storage[64]{};
  const auto& dummy_cp = *reinterpret_cast<const VulkanCommandProcessor*>(dummy_cp_storage);

  DeferredCommandBuffer cmd_buf(dummy_cp, 4096);
  CHECK(cmd_buf.StreamSize() == 0);
  CHECK(cmd_buf.SegmentCopies().empty());

  size_t prev_size = cmd_buf.StreamSize();

  cmd_buf.CmdVkBindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, MakeFakeHandle<VkPipeline>(0x1001));
  CHECK(cmd_buf.StreamSize() > prev_size);
  prev_size = cmd_buf.StreamSize();

  const VkDescriptorSet sets[2] = {MakeFakeHandle<VkDescriptorSet>(0x2001),
                                   MakeFakeHandle<VkDescriptorSet>(0x2002)};
  const uint32_t dyn_offsets[2] = {64, 128};
  cmd_buf.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  MakeFakeHandle<VkPipelineLayout>(0x3001), 0, 2, sets, 2,
                                  dyn_offsets);
  CHECK(cmd_buf.StreamSize() > prev_size);
  prev_size = cmd_buf.StreamSize();

  cmd_buf.CmdVkDraw(3, 1, 0, 0);
  CHECK(cmd_buf.StreamSize() > prev_size);
  prev_size = cmd_buf.StreamSize();

  const VkQueryPool query_pool = MakeFakeHandle<VkQueryPool>(0x4001);
  cmd_buf.CmdVkBeginQuery(query_pool, 0, 0);
  CHECK(cmd_buf.StreamSize() > prev_size);
  prev_size = cmd_buf.StreamSize();

  cmd_buf.CmdVkEndQuery(query_pool, 0);
  CHECK(cmd_buf.StreamSize() > prev_size);
  prev_size = cmd_buf.StreamSize();

  cmd_buf.CmdVkResetQueryPool(query_pool, 0, 1);
  CHECK(cmd_buf.StreamSize() > prev_size);
  prev_size = cmd_buf.StreamSize();

  cmd_buf.CmdVkCopyQueryPoolResults(query_pool, 0, 1, MakeFakeHandle<VkBuffer>(0x5001), 0, 8, 0);
  CHECK(cmd_buf.StreamSize() > prev_size);

  CHECK(cmd_buf.StreamSize() > 0);
  CHECK(cmd_buf.StreamData() != nullptr);
  CHECK(cmd_buf.SegmentCopies().empty());

  DeferredCommandBuffer::ReplayHooks hooks{};
  CHECK(hooks.rewrite_constants_set == nullptr);
  CHECK(hooks.skip_copy_buffer == nullptr);
  CHECK(hooks.user == nullptr);

  const std::vector<DeferredCommandBuffer::SegmentCopy> empty_copies;
  // Empty slice must return immediately without dereferencing command_processor or command_buffer.
  DeferredCommandBuffer::ExecuteSlice(dummy_cp, VK_NULL_HANDLE, nullptr, 0, empty_copies, nullptr);
  DeferredCommandBuffer::ExecuteSlice(dummy_cp, VK_NULL_HANDLE, cmd_buf.StreamData(), 0,
                                      empty_copies, &hooks);

  cmd_buf.Reset();
  CHECK(cmd_buf.StreamSize() == 0);
  CHECK(cmd_buf.SegmentCopies().empty());
}

REX_TEST_CASE("DeferredCommandBuffer ExecuteSlice replays hooks and skips queries/copies",
              "[gpu][vulkan_unlocked]") {
  alignas(std::max_align_t) std::byte dummy_cp_storage[64]{};
  const auto& dummy_cp = *reinterpret_cast<const VulkanCommandProcessor*>(dummy_cp_storage);

  DeferredCommandBuffer cmd_buf(dummy_cp, 4096);
  const VkPipeline pipeline = MakeFakeHandle<VkPipeline>(0x1100);
  const VkPipelineLayout layout = MakeFakeHandle<VkPipelineLayout>(0x1200);
  const VkDescriptorSet set_shared = MakeFakeHandle<VkDescriptorSet>(0x2100);
  const VkDescriptorSet set_const_a = MakeFakeHandle<VkDescriptorSet>(0x2101);
  const VkDescriptorSet set_const_b = MakeFakeHandle<VkDescriptorSet>(0x2102);
  const VkDescriptorSet set_rewritten_a = MakeFakeHandle<VkDescriptorSet>(0x9101);
  const VkBuffer buf_src = MakeFakeHandle<VkBuffer>(0x3100);
  const VkBuffer buf_keep = MakeFakeHandle<VkBuffer>(0x3101);
  const VkBuffer buf_skip = MakeFakeHandle<VkBuffer>(0x3102);
  const VkQueryPool qpool = MakeFakeHandle<VkQueryPool>(0x4100);

  cmd_buf.CmdVkBindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

  // Graphics bind covering sets [0, 1] -> constants set is at index 1.
  const size_t offset_bind_0_1 = cmd_buf.StreamSize();
  {
    const VkDescriptorSet sets[2] = {set_shared, set_const_a};
    const uint32_t dyn[2] = {100, 200};
    cmd_buf.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 2, sets, 2, dyn);
  }

  // Graphics bind covering set [1] only -> constants set is at index 0.
  const size_t offset_bind_1 = cmd_buf.StreamSize();
  {
    const VkDescriptorSet sets[1] = {set_const_b};
    const uint32_t dyn[2] = {300, 400};
    cmd_buf.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                                    SPIRVShaderTranslator::kDescriptorSetConstants, 1, sets, 2,
                                    dyn);
  }

  // Graphics bind covering set [0] only -> does NOT bind constants.
  {
    const VkDescriptorSet sets[1] = {set_shared};
    cmd_buf.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, sets, 0,
                                    nullptr);
  }

  // Compute bind covering sets [0, 1] -> compute pipeline, NOT guest graphics constants.
  {
    const VkDescriptorSet sets[2] = {set_shared, set_const_a};
    cmd_buf.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 2, sets, 0, nullptr);
  }

  const VkBufferCopy copy_region{0, 0, 64};
  cmd_buf.CmdVkCopyBuffer(buf_src, buf_keep, 1, &copy_region);
  cmd_buf.CmdVkCopyBuffer(buf_src, buf_skip, 1, &copy_region);

  cmd_buf.CmdVkResetQueryPool(qpool, 0, 1);
  cmd_buf.CmdVkBeginQuery(qpool, 0, 0);
  cmd_buf.CmdVkDraw(6, 1, 0, 0);
  cmd_buf.CmdVkEndQuery(qpool, 0);
  cmd_buf.CmdVkCopyQueryPoolResults(qpool, 0, 1, buf_keep, 0, 8, 0);

  cmd_buf.BeginSegmentCopies(buf_keep, true, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT, 0, 128, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT);
  cmd_buf.AddSegmentCopy(buf_src, 0, 0, 64);
  cmd_buf.EndSegmentCopies();
  CHECK(cmd_buf.SegmentCopies().size() == 1);

  MockCommandLog log;
  g_mock_log = &log;
  const VulkanDevice::Functions dfn = MakeMockFunctions();

  // 1) Normal replay (hooks == nullptr): all commands including queries and copies run unmodified.
  DeferredCommandBuffer::ExecuteSliceWithFunctions(dfn, VK_NULL_HANDLE, cmd_buf.StreamData(),
                                                   cmd_buf.StreamSize(), cmd_buf.SegmentCopies(),
                                                   nullptr);
  CHECK(log.bind_pipeline_calls == 1);
  CHECK(log.draw_calls == 1);
  CHECK(log.begin_query_calls == 1);
  CHECK(log.end_query_calls == 1);
  CHECK(log.reset_query_pool_calls == 1);
  CHECK(log.copy_query_pool_results_calls == 1);
  CHECK(log.pipeline_barrier_calls == 2);  // pre + post barrier for segment copy
  REQUIRE(log.copy_buffers.size() == 3);   // buf_keep, buf_skip, and segment copy
  REQUIRE(log.descriptor_binds.size() == 4);
  CHECK(log.descriptor_binds[0].sets[1] == set_const_a);
  CHECK(log.descriptor_binds[1].sets[0] == set_const_b);

  // 2) Hooked replay: queries skipped, buf_skip dropped, constants set & dynamic offsets rewritten.
  log.Clear();
  struct HookCtx {
    size_t offset_a;
    size_t offset_b;
    VkDescriptorSet rewritten_a;
    VkBuffer skip_buf;
    std::vector<size_t> seen_offsets;
    std::vector<VkDescriptorSet> seen_sets;
  } hook_ctx{offset_bind_0_1, offset_bind_1, set_rewritten_a, buf_skip, {}, {}};

  DeferredCommandBuffer::ReplayHooks hooks{};
  hooks.user = &hook_ctx;
  hooks.rewrite_constants_set = [](void* user, size_t cmd_elem_offset, VkDescriptorSet orig_set,
                                   uint32_t* dynamic_offsets,
                                   uint32_t dynamic_offset_count) -> VkDescriptorSet {
    auto* ctx = static_cast<HookCtx*>(user);
    ctx->seen_offsets.push_back(cmd_elem_offset);
    ctx->seen_sets.push_back(orig_set);
    if (cmd_elem_offset == ctx->offset_a) {
      if (dynamic_offset_count >= 2) {
        dynamic_offsets[1] = 999;
      }
      return ctx->rewritten_a;
    }
    if (cmd_elem_offset == ctx->offset_b) {
      if (dynamic_offset_count >= 1) {
        dynamic_offsets[0] = 777;
      }
      return VK_NULL_HANDLE;  // keep original set, keep rewritten dynamic offset
    }
    return VK_NULL_HANDLE;
  };
  hooks.skip_copy_buffer = [](void* user, VkBuffer dst_buffer) -> bool {
    return dst_buffer == static_cast<HookCtx*>(user)->skip_buf;
  };

  DeferredCommandBuffer::ExecuteSliceWithFunctions(dfn, VK_NULL_HANDLE, cmd_buf.StreamData(),
                                                   cmd_buf.StreamSize(), cmd_buf.SegmentCopies(),
                                                   &hooks);

  CHECK(log.bind_pipeline_calls == 1);
  CHECK(log.draw_calls == 1);
  CHECK(log.begin_query_calls == 0);
  CHECK(log.end_query_calls == 0);
  CHECK(log.reset_query_pool_calls == 0);
  CHECK(log.copy_query_pool_results_calls == 0);

  REQUIRE(log.copy_buffers.size() == 2);  // buf_keep + segment copy (buf_skip skipped)
  CHECK(log.copy_buffers[0].dst == buf_keep);
  CHECK(log.copy_buffers[1].dst == buf_keep);

  // Hook must have fired ONLY for the two graphics binds containing kDescriptorSetConstants.
  REQUIRE(hook_ctx.seen_offsets.size() == 2);
  CHECK(hook_ctx.seen_offsets[0] == offset_bind_0_1);
  CHECK(hook_ctx.seen_sets[0] == set_const_a);
  CHECK(hook_ctx.seen_offsets[1] == offset_bind_1);
  CHECK(hook_ctx.seen_sets[1] == set_const_b);

  REQUIRE(log.descriptor_binds.size() == 4);
  // Bind 0: set 0 untouched, set 1 replaced with rewritten_a, dyn[1] updated to 999.
  CHECK(log.descriptor_binds[0].sets[0] == set_shared);
  CHECK(log.descriptor_binds[0].sets[1] == set_rewritten_a);
  REQUIRE(log.descriptor_binds[0].dynamic_offsets.size() == 2);
  CHECK(log.descriptor_binds[0].dynamic_offsets[0] == 100);
  CHECK(log.descriptor_binds[0].dynamic_offsets[1] == 999);
  // Bind 1: set kept (hook returned VK_NULL_HANDLE), dyn[0] updated to 777.
  CHECK(log.descriptor_binds[1].sets[0] == set_const_b);
  REQUIRE(log.descriptor_binds[1].dynamic_offsets.size() == 2);
  CHECK(log.descriptor_binds[1].dynamic_offsets[0] == 777);
  CHECK(log.descriptor_binds[1].dynamic_offsets[1] == 400);
  // Bind 2 & 3: untouched.
  CHECK(log.descriptor_binds[2].sets[0] == set_shared);
  CHECK(log.descriptor_binds[3].sets[0] == set_shared);
  CHECK(log.descriptor_binds[3].sets[1] == set_const_a);

  g_mock_log = nullptr;
}

REX_TEST_CASE("Vulkan unlocked packed float constant register map unpack and repack",
              "[gpu][vulkan_unlocked]") {
  namespace vk_unlocked = rex::gpu::vulkan::unlocked;
  namespace neutral = rex::gpu::unlocked;

  // Build a synthetic 256-register vertex float constant file where register r holds
  // (r*10 + 0, r*10 + 1, r*10 + 2, r*10 + 3).
  std::array<float, 256 * 4> reg_file{};
  for (uint32_t r = 0; r < 256; ++r) {
    for (uint32_t k = 0; k < 4; ++k) {
      reg_file[r * 4 + k] = static_cast<float>(r * 10 + k);
    }
  }

  auto pack_like_update_bindings = [&](const rex::gpu::Shader::ConstantRegisterMap& cmap) {
    std::vector<uint8_t> packed;
    for (uint32_t i = 0; i < 4; ++i) {
      uint64_t bits = cmap.float_bitmap[i];
      uint32_t bit = 0;
      while (rex::bit_scan_forward(bits, &bit)) {
        bits &= ~(uint64_t{1} << bit);
        const uint32_t reg = i * 64 + bit;
        const size_t off = packed.size();
        packed.resize(off + 16);
        std::memcpy(packed.data() + off, &reg_file[reg * 4], 16);
      }
    }
    return packed;
  };

  // Case 1: Sparse register map mixing non-predicted registers with subsets of all 7 groups
  // (c12-15 shadow, c21-24 camera, c29-32 skinned VP, c50-53 bone0, c58-65 bones 2-3).
  {
    rex::gpu::Shader::ConstantRegisterMap cmap{};
    const uint32_t active_regs[] = {
        0,  5,  12, 13, 14, 15,  // non-pred + shadow MVP (group 6)
        19, 21, 22, 23, 24,      // non-pred + camera VP (group 0)
        25, 29, 30, 31, 32,      // non-pred + skinned VP (group 5)
        40, 50, 51, 52, 53,      // non-pred + bone 0 (group 1)
        58, 59, 60, 61,          // bone 2 (group 3; bone 1 c54-57 intentionally omitted)
        62, 63, 64, 65,          // bone 3 (group 4)
        70, 128, 255             // trailing non-pred registers
    };
    for (uint32_t r : active_regs) {
      cmap.float_bitmap[r / 64] |= (uint64_t{1} << (r % 64));
      ++cmap.float_count;
    }

    std::vector<uint8_t> block = pack_like_update_bindings(cmap);
    REQUIRE(block.size() == cmap.float_count * 16);

    uint32_t used = 0;
    uint32_t packed_idx[neutral::kPredRegCount]{};
    vk_unlocked::detail::ResolvePredPackedIndices(cmap, used, packed_idx);

    // Every predicted register in active_regs must map to the exact packed float4 slot written by
    // UpdateBindings's bit_scan_forward loop.
    for (uint32_t i = 0; i < neutral::kPredRegCount; ++i) {
      const uint32_t reg = vk_unlocked::detail::kPredRegs[i];
      const bool in_map = (cmap.float_bitmap[reg / 64] & (uint64_t{1} << (reg % 64))) != 0;
      if (!in_map) {
        CHECK((used & (1u << i)) == 0);
        CHECK(packed_idx[i] == UINT32_MAX);
      } else {
        REQUIRE((used & (1u << i)) != 0);
        REQUIRE(packed_idx[i] < cmap.float_count);
        float unpacked[4]{};
        std::memcpy(unpacked, block.data() + static_cast<size_t>(packed_idx[i]) * 16, 16);
        for (uint32_t k = 0; k < 4; ++k) {
          CHECK(unpacked[k] == reg_file[reg * 4 + k]);
        }
      }
    }

    // Repack predicted values for camera (group 0: bits 0..3), bone 2 (group 3: bits 12..15),
    // and shadow MVP (group 6: bits 24..27), leaving all other registers bit-for-bit untouched.
    std::array<uint32_t, neutral::kPredFloatCount> pred_bits{};
    for (uint32_t i = 0; i < neutral::kPredRegCount; ++i) {
      for (uint32_t k = 0; k < 4; ++k) {
        const float val = 9000.0f + static_cast<float>(i * 10 + k);
        pred_bits[i * 4 + k] = std::bit_cast<uint32_t>(val);
      }
    }
    const uint32_t rows_mask = 0x0000000Fu | (0xFu << 12) | (0xFu << 24);
    const std::vector<uint8_t> orig_block = block;
    vk_unlocked::detail::ApplyPredRowsToPackedBlock(block.data(), block.size(), rows_mask,
                                                    packed_idx, pred_bits.data());

    // Verify every slot in the packed block.
    for (uint32_t slot = 0; slot < cmap.float_count; ++slot) {
      int patched_pred_idx = -1;
      for (uint32_t i = 0; i < neutral::kPredRegCount; ++i) {
        if ((rows_mask & (1u << i)) && packed_idx[i] == slot) {
          patched_pred_idx = static_cast<int>(i);
          break;
        }
      }
      if (patched_pred_idx >= 0) {
        float got[4]{};
        std::memcpy(got, block.data() + static_cast<size_t>(slot) * 16, 16);
        for (uint32_t k = 0; k < 4; ++k) {
          CHECK(got[k] == 9000.0f + static_cast<float>(patched_pred_idx * 10 + k));
        }
      } else {
        CHECK(std::memcmp(block.data() + static_cast<size_t>(slot) * 16,
                          orig_block.data() + static_cast<size_t>(slot) * 16, 16) == 0);
      }
    }
  }

  // Case 2: Dynamic addressing (all 256 registers present; packed_idx[i] == kPredRegs[i]).
  {
    rex::gpu::Shader::ConstantRegisterMap cmap{};
    cmap.float_dynamic_addressing = true;
    cmap.float_count = 256;
    for (uint32_t i = 0; i < 4; ++i) cmap.float_bitmap[i] = UINT64_MAX;

    std::vector<uint8_t> block = pack_like_update_bindings(cmap);
    REQUIRE(block.size() == 4096);

    uint32_t used = 0;
    uint32_t packed_idx[neutral::kPredRegCount]{};
    vk_unlocked::detail::ResolvePredPackedIndices(cmap, used, packed_idx);
    CHECK(used == ((uint32_t{1} << neutral::kPredRegCount) - 1u));
    for (uint32_t i = 0; i < neutral::kPredRegCount; ++i) {
      CHECK(packed_idx[i] == vk_unlocked::detail::kPredRegs[i]);
    }

    // Truncated block_size must not write out of bounds.
    std::array<uint8_t, 32> tiny{};
    std::array<uint32_t, neutral::kPredFloatCount> pred_bits{};
    pred_bits.fill(0x3F800000u);
    vk_unlocked::detail::ApplyPredRowsToPackedBlock(tiny.data(), tiny.size(), used, packed_idx,
                                                    pred_bits.data());
    // Lowest predicted register is c12 (byte offset 192 >= 32), so tiny must remain all zero.
    for (uint8_t b : tiny) {
      CHECK(b == 0);
    }
  }
}

REX_TEST_CASE("Vulkan unlocked ReplaySubContext hooks patch multi-pass binds and drop readbacks",
              "[gpu][vulkan_unlocked]") {
  namespace vk_unlocked = rex::gpu::vulkan::unlocked;

  alignas(std::max_align_t) std::byte dummy_cp_storage[64]{};
  const auto& dummy_cp = *reinterpret_cast<const VulkanCommandProcessor*>(dummy_cp_storage);

  DeferredCommandBuffer cmd_buf(dummy_cp, 4096);
  const VkPipelineLayout layout = MakeFakeHandle<VkPipelineLayout>(0x5200);
  const VkDescriptorSet set_shared = MakeFakeHandle<VkDescriptorSet>(0x6100);
  const VkDescriptorSet set_const_orig = MakeFakeHandle<VkDescriptorSet>(0x6101);
  const VkDescriptorSet set_const_patched_a = MakeFakeHandle<VkDescriptorSet>(0x7101);
  const VkDescriptorSet set_const_patched_b = MakeFakeHandle<VkDescriptorSet>(0x7102);
  const VkBuffer buf_src = MakeFakeHandle<VkBuffer>(0x8100);
  const VkBuffer buf_keep = MakeFakeHandle<VkBuffer>(0x8101);
  const VkBuffer buf_rb_sub = MakeFakeHandle<VkBuffer>(0x8102);
  const VkBuffer buf_rb_now = MakeFakeHandle<VkBuffer>(0x8103);
  const VkBuffer buf_rb_tick_released = MakeFakeHandle<VkBuffer>(0x8104);

  const uint32_t dyn_init[SPIRVShaderTranslator::kConstantBufferCount] = {16, 32, 48, 64, 80};

  // Bind 0: sets [0, 1], patched -> set_const_patched_a, base pred_offset 256.
  const size_t off_bind_0 = cmd_buf.StreamSize();
  {
    const VkDescriptorSet sets[2] = {set_shared, set_const_orig};
    cmd_buf.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 2, sets,
                                    SPIRVShaderTranslator::kConstantBufferCount, dyn_init);
  }
  cmd_buf.CmdVkDraw(3, 1, 0, 0);

  // Bind 1: set [1] only, unpatched (not in binds list) -> stays set_const_orig & dyn_init[1]=32.
  {
    const VkDescriptorSet sets[1] = {set_const_orig};
    cmd_buf.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                                    SPIRVShaderTranslator::kDescriptorSetConstants, 1, sets,
                                    SPIRVShaderTranslator::kConstantBufferCount, dyn_init);
  }
  cmd_buf.CmdVkDraw(3, 1, 0, 0);

  // Bind 2: set [1] only, patched -> set_const_patched_b, base pred_offset 512.
  const size_t off_bind_2 = cmd_buf.StreamSize();
  {
    const VkDescriptorSet sets[1] = {set_const_orig};
    cmd_buf.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                                    SPIRVShaderTranslator::kDescriptorSetConstants, 1, sets,
                                    SPIRVShaderTranslator::kConstantBufferCount, dyn_init);
  }
  cmd_buf.CmdVkDraw(3, 1, 0, 0);

  const VkBufferCopy copy_region{0, 0, 64};
  cmd_buf.CmdVkCopyBuffer(buf_src, buf_keep, 1, &copy_region);
  cmd_buf.CmdVkCopyBuffer(buf_src, buf_rb_sub, 1, &copy_region);
  cmd_buf.CmdVkCopyBuffer(buf_src, buf_rb_now, 1, &copy_region);
  // Copy targeting an ephemeral readback buffer released AFTER this submission closed.
  cmd_buf.CmdVkCopyBuffer(buf_src, buf_rb_tick_released, 1, &copy_region);

  const std::vector<vk_unlocked::PatchedBind> binds = {
      {0, off_bind_0, set_const_patched_a, 256},
      {0, off_bind_2, set_const_patched_b, 512},
  };
  const std::vector<VkBuffer> sub_rb = {buf_rb_sub};
  const std::vector<VkBuffer> now_rb = {buf_rb_now};
  const std::vector<VkBuffer> tick_rel_rb = {buf_rb_tick_released};
  uint64_t redirected = 0;

  // Replay pass 2 with pass_byte_offset = 4096 (verifying multi-pass offset stride).
  vk_unlocked::detail::ReplaySubContext rctx{};
  rctx.binds_begin = binds.data();
  rctx.binds_count = binds.size();
  rctx.pass_byte_offset = 4096;
  rctx.sub_readback = &sub_rb;
  rctx.now_readback = &now_rb;
  rctx.tick_released_readback = &tick_rel_rb;
  rctx.redirected_count = &redirected;

  DeferredCommandBuffer::ReplayHooks hooks{};
  hooks.rewrite_constants_set = &vk_unlocked::detail::RewriteConstantsSetForBind;
  hooks.skip_copy_buffer = &vk_unlocked::detail::ShouldSkipCopyBuffer;
  hooks.user = &rctx;

  MockCommandLog log;
  g_mock_log = &log;
  const VulkanDevice::Functions dfn = MakeMockFunctions();
  DeferredCommandBuffer::ExecuteSliceWithFunctions(dfn, VK_NULL_HANDLE, cmd_buf.StreamData(),
                                                   cmd_buf.StreamSize(), cmd_buf.SegmentCopies(),
                                                   &hooks);

  CHECK(redirected == 2);
  CHECK(log.draw_calls == 3);
  REQUIRE(log.copy_buffers.size() == 1);
  CHECK(log.copy_buffers[0].dst == buf_keep);

  REQUIRE(log.descriptor_binds.size() == 3);
  // Bind 0: set 1 rewritten, dynamic offset[1] = 256 + 4096 = 4352, other 4 offsets untouched.
  CHECK(log.descriptor_binds[0].sets[0] == set_shared);
  CHECK(log.descriptor_binds[0].sets[1] == set_const_patched_a);
  REQUIRE(log.descriptor_binds[0].dynamic_offsets.size() ==
          SPIRVShaderTranslator::kConstantBufferCount);
  CHECK(log.descriptor_binds[0].dynamic_offsets[0] == 16);
  CHECK(log.descriptor_binds[0].dynamic_offsets[1] == 256 + 4096);
  CHECK(log.descriptor_binds[0].dynamic_offsets[2] == 48);
  CHECK(log.descriptor_binds[0].dynamic_offsets[3] == 64);
  CHECK(log.descriptor_binds[0].dynamic_offsets[4] == 80);

  // Bind 1: untouched.
  CHECK(log.descriptor_binds[1].sets[0] == set_const_orig);
  CHECK(log.descriptor_binds[1].dynamic_offsets[1] == 32);

  // Bind 2: set 1 rewritten, dynamic offset[1] = 512 + 4096 = 4608.
  CHECK(log.descriptor_binds[2].sets[0] == set_const_patched_b);
  CHECK(log.descriptor_binds[2].dynamic_offsets[1] == 512 + 4096);

  g_mock_log = nullptr;
}

REX_TEST_CASE("Vulkan unlocked texture slice byte sizing handles uncompressed, 422, BC, and mips",
              "[gpu][vulkan_unlocked]") {
  namespace vk_detail = rex::gpu::vulkan::unlocked::detail;
  namespace neutral = rex::gpu::unlocked;

  // Uncompressed 2D & 3D slices.
  CHECK(vk_detail::ComputeTexSliceBytes(VK_FORMAT_R8_UNORM, {64, 32, 1},
                                        VK_IMAGE_ASPECT_COLOR_BIT) == 2048);
  CHECK(vk_detail::ComputeTexSliceBytes(VK_FORMAT_R8G8B8A8_UNORM, {128, 64, 1},
                                        VK_IMAGE_ASPECT_COLOR_BIT) == 128u * 64u * 4u);
  CHECK(vk_detail::ComputeTexSliceBytes(VK_FORMAT_R16G16B16A16_SFLOAT, {16, 8, 4},
                                        VK_IMAGE_ASPECT_COLOR_BIT) == 16u * 8u * 4u * 8u);
  CHECK(vk_detail::ComputeTexSliceBytes(VK_FORMAT_R32G32B32A32_SFLOAT, {4, 4, 2},
                                        VK_IMAGE_ASPECT_COLOR_BIT) == 4u * 4u * 2u * 16u);

  // YCbCr 422 packed (2x1 block, 4 bytes per block).
  CHECK(vk_detail::ComputeTexSliceBytes(VK_FORMAT_G8B8G8R8_422_UNORM, {16, 8, 1},
                                        VK_IMAGE_ASPECT_COLOR_BIT) == 8u * 8u * 4u);
  CHECK(vk_detail::ComputeTexSliceBytes(VK_FORMAT_B8G8R8G8_422_UNORM, {1, 1, 1},
                                        VK_IMAGE_ASPECT_COLOR_BIT) == 4u);

  // Block-compressed BC1/BC4 (4x4 -> 8B) and BC2/BC3/BC5 (4x4 -> 16B), including tiny mips.
  CHECK(vk_detail::ComputeTexSliceBytes(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, {16, 16, 1},
                                        VK_IMAGE_ASPECT_COLOR_BIT) == 4u * 4u * 8u);
  CHECK(vk_detail::ComputeTexSliceBytes(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, {1, 1, 1},
                                        VK_IMAGE_ASPECT_COLOR_BIT) == 8u);
  CHECK(vk_detail::ComputeTexSliceBytes(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, {2, 2, 1},
                                        VK_IMAGE_ASPECT_COLOR_BIT) == 8u);
  CHECK(vk_detail::ComputeTexSliceBytes(VK_FORMAT_BC3_UNORM_BLOCK, {5, 5, 1},
                                        VK_IMAGE_ASPECT_COLOR_BIT) == 2u * 2u * 16u);
  CHECK(vk_detail::ComputeTexSliceBytes(VK_FORMAT_BC4_UNORM_BLOCK, {3, 7, 2},
                                        VK_IMAGE_ASPECT_COLOR_BIT) == 1u * 2u * 2u * 8u);
  CHECK(vk_detail::ComputeTexSliceBytes(VK_FORMAT_BC5_UNORM_BLOCK, {8, 4, 1},
                                        VK_IMAGE_ASPECT_COLOR_BIT) == 2u * 1u * 16u);

  // Non-color aspects, depth/stencil formats, empty extents, and unknown formats must return 0.
  CHECK(vk_detail::ComputeTexSliceBytes(VK_FORMAT_D24_UNORM_S8_UINT, {64, 64, 1},
                                        VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) ==
        0);
  CHECK(vk_detail::ComputeTexSliceBytes(VK_FORMAT_R8G8B8A8_UNORM, {64, 64, 1},
                                        VK_IMAGE_ASPECT_DEPTH_BIT) == 0);
  CHECK(vk_detail::ComputeTexSliceBytes(VK_FORMAT_R8G8B8A8_UNORM, {0, 64, 1},
                                        VK_IMAGE_ASPECT_COLOR_BIT) == 0);
  CHECK(vk_detail::ComputeTexSliceBytes(VK_FORMAT_UNDEFINED, {64, 64, 1},
                                        VK_IMAGE_ASPECT_COLOR_BIT) == 0);

  // 256-byte alignment packing satisfies every Vulkan format's texel block alignment.
  uint64_t off = 0;
  const uint64_t s0 = vk_detail::ComputeTexSliceBytes(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, {1, 1, 1},
                                                      VK_IMAGE_ASPECT_COLOR_BIT);
  const uint64_t off0 = neutral::AlignUpU64(off, vk_detail::kTexBufferOffsetAlignment);
  off = off0 + s0;
  const uint64_t s1 = vk_detail::ComputeTexSliceBytes(VK_FORMAT_BC3_UNORM_BLOCK, {8, 8, 1},
                                                      VK_IMAGE_ASPECT_COLOR_BIT);
  const uint64_t off1 = neutral::AlignUpU64(off, vk_detail::kTexBufferOffsetAlignment);
  CHECK(off0 == 0);
  CHECK(off1 == 256);
  CHECK((off1 % 16) == 0);
  CHECK(off1 + s1 == 256 + 64);
}

REX_TEST_CASE("Vulkan unlocked SafeBarrierNewLayout never emits UNDEFINED or PREINITIALIZED",
              "[gpu][vulkan_unlocked]") {
  namespace vk_detail = rex::gpu::vulkan::unlocked::detail;

  static_assert(vk_detail::SafeBarrierNewLayout(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                VK_IMAGE_LAYOUT_UNDEFINED) ==
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  static_assert(vk_detail::SafeBarrierNewLayout(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                                VK_IMAGE_LAYOUT_PREINITIALIZED) ==
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
  static_assert(vk_detail::SafeBarrierNewLayout(VK_IMAGE_LAYOUT_UNDEFINED,
                                                VK_IMAGE_LAYOUT_UNDEFINED) ==
                VK_IMAGE_LAYOUT_GENERAL);
  static_assert(vk_detail::SafeBarrierNewLayout(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) ==
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

  CHECK(vk_detail::SafeBarrierNewLayout(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        VK_IMAGE_LAYOUT_UNDEFINED) ==
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  CHECK(vk_detail::SafeBarrierNewLayout(VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                        VK_IMAGE_LAYOUT_UNDEFINED) ==
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
  CHECK(vk_detail::SafeBarrierNewLayout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_UNDEFINED) ==
        VK_IMAGE_LAYOUT_GENERAL);
  CHECK(vk_detail::SafeBarrierNewLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) ==
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
}

REX_TEST_CASE("Vulkan unlocked ChooseRtCopyBand selects partial owned band for 1x RTs only",
              "[gpu][vulkan_unlocked]") {
  namespace vk_detail = rex::gpu::vulkan::unlocked::detail;

  uint32_t y = 0, h = 0;
  // Single-sampled RT with partial owned band [128, 720) out of 2048 -> partial copy.
  CHECK(vk_detail::ChooseRtCopyBand(VK_SAMPLE_COUNT_1_BIT, 2048, true, 128, 720, y, h));
  CHECK(y == 128);
  CHECK(h == 592);

  // Full-height band -> returns false and full height.
  CHECK_FALSE(vk_detail::ChooseRtCopyBand(VK_SAMPLE_COUNT_1_BIT, 720, true, 0, 720, y, h));
  CHECK(y == 0);
  CHECK(h == 720);

  // MSAA 2x and 4x -> full-height fallback.
  CHECK_FALSE(vk_detail::ChooseRtCopyBand(VK_SAMPLE_COUNT_2_BIT, 2048, true, 0, 720, y, h));
  CHECK(y == 0);
  CHECK(h == 2048);
  CHECK_FALSE(vk_detail::ChooseRtCopyBand(VK_SAMPLE_COUNT_4_BIT, 2048, true, 0, 720, y, h));
  CHECK(y == 0);
  CHECK(h == 2048);

  // Missing/invalid band -> full-height fallback.
  CHECK_FALSE(vk_detail::ChooseRtCopyBand(VK_SAMPLE_COUNT_1_BIT, 1024, false, 0, 512, y, h));
  CHECK(y == 0);
  CHECK(h == 1024);
  CHECK_FALSE(vk_detail::ChooseRtCopyBand(VK_SAMPLE_COUNT_1_BIT, 1024, true, 600, 600, y, h));
  CHECK(y == 0);
  CHECK(h == 1024);
}

REX_TEST_CASE("Vulkan unlocked PlanVulkanScaledCopies clips sparse allocations and maps start offsets",
              "[gpu][vulkan_unlocked]") {
  namespace vk_detail = rex::gpu::vulkan::unlocked::detail;
  namespace neutral = rex::gpu::unlocked;

  // Non-sparse 4x4 (area = 16) with 64-bit offsets exceeding 4 GiB (256 MiB * 16 = 4 GiB).
  {
    const uint32_t area = 16;
    const uint64_t buf_size = neutral::ScaledSpace(area);  // 8 GiB
    std::vector<neutral::MergedRange> start_ranges = {
        {0x10000000u, 0x00400000u, 0},  // [256 MiB, 260 MiB) -> [4 GiB, 4 GiB + 64 MiB)
    };
    std::vector<neutral::MergedRange> need_ranges = {
        {0x10100000u, 0x00200000u, 0},  // sub-span starting 1 MiB into start_ranges[0]
    };
    std::vector<vk_detail::VulkanScaledCopy> copies;
    uint64_t clipped = 0;
    REQUIRE(vk_detail::PlanVulkanScaledCopies(need_ranges, &start_ranges, area, buf_size, false, 0,
                                              nullptr, 0, copies, clipped));
    CHECK(clipped == 0);
    REQUIRE(copies.size() == 1);
    CHECK(copies[0].scaled_offset == uint64_t(0x10100000u) * 16ull);
    CHECK(copies[0].length == uint64_t(0x00200000u) * 16ull);
    CHECK(copies[0].packed_offset == 0);
    CHECK(copies[0].start_packed_offset == uint64_t(0x00100000u) * 16ull);
  }

  // Sparse 2x2 (area = 4) with 4 MiB granularity (log2 = 22) and multi-word bitset (> 64 blocks).
  {
    const uint32_t area = 4;
    const uint32_t gran_log2 = 22;  // 4 MiB per sparse block
    const uint64_t buf_size = neutral::ScaledSpace(area);  // 2 GiB (512 blocks = 8 words)
    std::array<uint64_t, 8> alloc_bits{};
    // Commit blocks 64 and 65 (word 1 bits 0 & 1), leave block 66 uncommitted.
    alloc_bits[1] = (uint64_t{1} << 0) | (uint64_t{1} << 1);

    // Block 64 starts at scaled offset 64 * 4 MiB = 256 MiB -> unscaled 64 MiB (0x04000000).
    // Request 3 MiB unscaled -> 12 MiB scaled (blocks 64, 65, 66) -> clips last 4 MiB (block 66).
    std::vector<neutral::MergedRange> ranges = {
        {0x04000000u, 0x00300000u, 0},
    };
    std::vector<vk_detail::VulkanScaledCopy> copies;
    uint64_t clipped = 0;
    REQUIRE(vk_detail::PlanVulkanScaledCopies(ranges, nullptr, area, buf_size, true, gran_log2,
                                              alloc_bits.data(), alloc_bits.size(), copies,
                                              clipped));
    CHECK(clipped == (4ull << 20));
    REQUIRE(copies.size() == 1);
    CHECK(copies[0].scaled_offset == (256ull << 20));
    CHECK(copies[0].length == (8ull << 20));
    CHECK(copies[0].packed_offset == 0);
  }

  // Uncovered start range must fail cleanly and clear output copies.
  {
    const uint32_t area = 4;
    const uint64_t buf_size = neutral::ScaledSpace(area);
    std::vector<neutral::MergedRange> start_ranges = {{0x01000000u, 0x00100000u, 0}};
    std::vector<neutral::MergedRange> need_ranges = {{0x02000000u, 0x00100000u, 0}};
    std::vector<vk_detail::VulkanScaledCopy> copies;
    uint64_t clipped = 0;
    CHECK_FALSE(vk_detail::PlanVulkanScaledCopies(need_ranges, &start_ranges, area, buf_size, false,
                                                  0, nullptr, 0, copies, clipped));
    CHECK(copies.empty());
  }
}

REX_TEST_CASE("Vulkan unlocked SanitizeStageAccess and retired buffer reclaim gates",
              "[gpu][vulkan_unlocked]") {
  namespace vk_detail = rex::gpu::vulkan::unlocked::detail;

  // VUID-vkCmdPipelineBarrier-{src,dst}AccessMask-02815/02816: TOP/BOTTOM/empty stages clear access.
  static_assert(vk_detail::SanitizeStageAccess(0, VK_ACCESS_MEMORY_WRITE_BIT) == 0);
  static_assert(vk_detail::SanitizeStageAccess(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                               VK_ACCESS_TRANSFER_READ_BIT) == 0);
  static_assert(vk_detail::SanitizeStageAccess(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                               VK_ACCESS_TRANSFER_WRITE_BIT) == 0);
  static_assert(vk_detail::SanitizeStageAccess(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                               VK_ACCESS_TRANSFER_WRITE_BIT) ==
                VK_ACCESS_TRANSFER_WRITE_BIT);

  CHECK(vk_detail::SanitizeStageAccess(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                       VK_ACCESS_SHADER_READ_BIT) == 0);
  CHECK(vk_detail::SanitizeStageAccess(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                       VK_ACCESS_SHADER_WRITE_BIT) == 0);
  CHECK(vk_detail::SanitizeStageAccess(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT) ==
        (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT));

  // Retired staging buffers must wait for BOTH the real submission watermark AND pass fences.
  static_assert(!vk_detail::CanReclaimRetiredBuffer(10, 9, true));
  static_assert(!vk_detail::CanReclaimRetiredBuffer(10, 10, false));
  static_assert(vk_detail::CanReclaimRetiredBuffer(10, 10, true));
  static_assert(vk_detail::CanReclaimRetiredBuffer(10, 12, true));

  CHECK_FALSE(vk_detail::CanReclaimRetiredBuffer(5, 4, true));
  CHECK_FALSE(vk_detail::CanReclaimRetiredBuffer(5, 5, false));
  CHECK(vk_detail::CanReclaimRetiredBuffer(5, 5, true));
  CHECK(vk_detail::CanReclaimRetiredBuffer(5, 8, true));
}

REX_TEST_CASE("Vulkan unlocked timestamp validation, scaling, and wrap normalization",
              "[gpu][vulkan_unlocked]") {
  namespace vk_detail = rex::gpu::vulkan::unlocked::detail;

  // Compile-time check that core 1.0 timestamp query functions are loaded on VulkanDevice::Functions.
  VulkanDevice::Functions dfn{};
  CHECK(dfn.vkCmdWriteTimestamp == nullptr);
  CHECK(dfn.vkGetQueryPoolResults == nullptr);

  static_assert(vk_detail::HasValidVulkanTimestamps(true, 64, 1.0f));
  static_assert(vk_detail::HasValidVulkanTimestamps(true, 36, 41.666668f));
  static_assert(!vk_detail::HasValidVulkanTimestamps(false, 64, 1.0f));
  static_assert(!vk_detail::HasValidVulkanTimestamps(true, 0, 1.0f));
  static_assert(!vk_detail::HasValidVulkanTimestamps(true, 64, 0.0f));
  static_assert(!vk_detail::HasValidVulkanTimestamps(true, 64, -1.0f));

  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const float inf_f = std::numeric_limits<float>::infinity();
  CHECK_FALSE(vk_detail::HasValidVulkanTimestamps(true, 64, nan_f));
  CHECK_FALSE(vk_detail::HasValidVulkanTimestamps(true, 64, inf_f));
  CHECK(vk_detail::VulkanTimestampPeriodMs(nan_f) == 0.0);
  CHECK(vk_detail::VulkanTimestampFrequencyHz(nan_f) == 0u);

  // 1 ns/tick -> 1e-6 ms/tick, 1 GHz.
  CHECK(std::fabs(vk_detail::VulkanTimestampPeriodMs(1.0f) - 1e-6) < 1e-12);
  CHECK(vk_detail::VulkanTimestampFrequencyHz(1.0f) == 1000000000ull);
  // 40 ns/tick (25 MHz AMD/Intel-style counter) -> 4e-5 ms/tick, 25 MHz.
  CHECK(std::fabs(vk_detail::VulkanTimestampPeriodMs(40.0f) - 4e-5) < 1e-12);
  CHECK(vk_detail::VulkanTimestampFrequencyHz(40.0f) == 25000000ull);

  // 64-bit normal and reversed pairs.
  uint64_t b = 0, e = 0;
  CHECK(vk_detail::NormalizeVulkanTimestampPair(1000, 5000, 64, b, e));
  CHECK(b == 1000);
  CHECK(e == 5000);
  CHECK_FALSE(vk_detail::NormalizeVulkanTimestampPair(5000, 1000, 64, b, e));

  // 36-bit counter wraparound (modulus = 2^36): begin near top, end just wrapped past 0.
  const uint64_t mod36 = uint64_t{1} << 36;
  const uint64_t raw_b = (uint64_t{0xABCD} << 36) | (mod36 - 500);
  const uint64_t raw_e = (uint64_t{0x1234} << 36) | 700;
  REQUIRE(vk_detail::NormalizeVulkanTimestampPair(raw_b, raw_e, 36, b, e));
  CHECK(b == mod36 - 500);
  CHECK(e - b == 1200);

  // 36-bit counter where end < begin by more than half the range is treated as invalid/reversed.
  CHECK_FALSE(vk_detail::NormalizeVulkanTimestampPair(10000, 5000, 36, b, e));
  CHECK_FALSE(vk_detail::NormalizeVulkanTimestampPair(100, 200, 0, b, e));
}

REX_TEST_CASE("Vulkan unlocked extra-pass selection, resize drop, and wait slice helpers",
              "[gpu][vulkan_unlocked]") {
  namespace vk_detail = rex::gpu::vulkan::unlocked::detail;

  // Milestone 1 caps extra passes to 1 even when user targets 240 / Unlocked (target_extra=3).
  static_assert(vk_detail::kMilestone1MaxExtraPasses == 1);
  static_assert(vk_detail::ChooseAllowedExtraPasses(true, 3, 3, true, 1) == 1);
  static_assert(vk_detail::ChooseAllowedExtraPasses(true, 1, 1, false, 1) == 1);
  static_assert(vk_detail::ChooseAllowedExtraPasses(true, 3, 0, true, 1) == 0);
  // LateWindow fallback when GPU timestamps are unavailable.
  static_assert(vk_detail::ChooseAllowedExtraPasses(false, 3, 0, true, 1) == 1);
  static_assert(vk_detail::ChooseAllowedExtraPasses(false, 3, 3, false, 1) == 0);
  static_assert(vk_detail::ChooseAllowedExtraPasses(false, 0, 1, true, 1) == 0);
  // Milestone 2 (cap=3) allows full multi-pass when guard allows it.
  static_assert(vk_detail::ChooseAllowedExtraPasses(true, 3, 2, true, 3) == 2);
  static_assert(vk_detail::ChooseAllowedExtraPasses(true, 3, 3, true, 3) == 3);

  CHECK(vk_detail::ChooseAllowedExtraPasses(true, 3, 3, true, 1) == 1);
  CHECK(vk_detail::ChooseAllowedExtraPasses(false, 3, 0, true, 1) == 1);
  CHECK(vk_detail::ChooseAllowedExtraPasses(false, 3, 3, false, 1) == 0);

  // Pending present drops cleanly across resolution/resize changes.
  static_assert(vk_detail::PendingPresentMatchesOutput(1280, 720, 1280, 720));
  static_assert(!vk_detail::PendingPresentMatchesOutput(1280, 720, 3840, 2160));
  static_assert(!vk_detail::PendingPresentMatchesOutput(0, 720, 0, 720));
  CHECK(vk_detail::PendingPresentMatchesOutput(1280, 720, 1280, 720));
  CHECK_FALSE(vk_detail::PendingPresentMatchesOutput(1280, 720, 2560, 1440));

  // Wait slice calculation with 10 MHz QPC clock.
  constexpr int64_t kFreq = 10'000'000;
  constexpr int64_t kMs = kFreq / 1000;
  // 5.5 ms until target, 16 ms until timeout -> 5 ms slice.
  CHECK(vk_detail::ComputeWaitSliceMs(0, 5 * kMs + kMs / 2, 16 * kMs, kFreq) == 5);
  // 0.3 ms until target -> 1 ms minimum slice.
  CHECK(vk_detail::ComputeWaitSliceMs(0, 3 * kMs / 10, 16 * kMs, kFreq) == 1);
  // Already past target (waiting on GPU fence), 4 ms until timeout -> 1 ms poll slice.
  CHECK(vk_detail::ComputeWaitSliceMs(9 * kMs, 8 * kMs, 13 * kMs, kFreq) == 1);
  // Target past timeout -> clamped to remaining timeout (3 ms).
  CHECK(vk_detail::ComputeWaitSliceMs(0, 8 * kMs, 3 * kMs, kFreq) == 3);
  // Expired timeout -> 0.
  CHECK(vk_detail::ComputeWaitSliceMs(10 * kMs, 12 * kMs, 10 * kMs, kFreq) == 0);
}

REX_TEST_CASE("Vulkan unlocked Milestone 2 multi-pass cap, fractions, deadlines, and ToStamp hygiene",
              "[gpu][vulkan_unlocked]") {
  namespace vk_detail = rex::gpu::vulkan::unlocked::detail;
  namespace neutral = rex::gpu::unlocked;

  // Backend cap unlocks full multi-pass (3) when GPU timestamps are enabled, and caps cleanly at 1
  // (120 FPS + LateWindow fallback) when timestamps are unavailable.
  static_assert(vk_detail::BackendMaxExtraPasses(true) == 3u);
  static_assert(vk_detail::BackendMaxExtraPasses(false) == 1u);
  CHECK(vk_detail::BackendMaxExtraPasses(true) == neutral::kMaxExtraPasses);
  CHECK(vk_detail::BackendMaxExtraPasses(false) == 1u);

  // Target rates: 60 -> 0, 120 -> 1, 240 -> 3, Unlocked (0) -> 3.
  const uint32_t target_120 = neutral::TargetExtraPasses(neutral::ChooseRate(120).rate);
  const uint32_t target_240 = neutral::TargetExtraPasses(neutral::ChooseRate(240).rate);
  const uint32_t target_unlocked = neutral::TargetExtraPasses(neutral::ChooseRate(0).rate);
  CHECK(target_120 == 1u);
  CHECK(target_240 == 3u);
  CHECK(target_unlocked == 3u);

  // With GPU timestamps: BudgetGuard drives extra in 0..3 for 240 / Unlocked and 0..1 for 120.
  CHECK(vk_detail::ChooseAllowedExtraPasses(true, target_120, 3u, false,
                                            vk_detail::BackendMaxExtraPasses(true)) == 1u);
  CHECK(vk_detail::ChooseAllowedExtraPasses(true, target_240, 3u, false,
                                            vk_detail::BackendMaxExtraPasses(true)) == 3u);
  CHECK(vk_detail::ChooseAllowedExtraPasses(true, target_unlocked, 2u, false,
                                            vk_detail::BackendMaxExtraPasses(true)) == 2u);
  CHECK(vk_detail::ChooseAllowedExtraPasses(true, target_unlocked, 1u, false,
                                            vk_detail::BackendMaxExtraPasses(true)) == 1u);
  CHECK(vk_detail::ChooseAllowedExtraPasses(true, target_unlocked, 0u, true,
                                            vk_detail::BackendMaxExtraPasses(true)) == 0u);

  // Without GPU timestamps: 240 / Unlocked cap cleanly at 1 when LateWindow allows, 0 when tripped.
  CHECK(vk_detail::ChooseAllowedExtraPasses(false, target_240, 3u, true,
                                            vk_detail::BackendMaxExtraPasses(false)) == 1u);
  CHECK(vk_detail::ChooseAllowedExtraPasses(false, target_unlocked, 3u, true,
                                            vk_detail::BackendMaxExtraPasses(false)) == 1u);
  CHECK(vk_detail::ChooseAllowedExtraPasses(false, target_240, 3u, false,
                                            vk_detail::BackendMaxExtraPasses(false)) == 0u);

  // Per-pass prediction fractions: single pass respects single_t; multi-pass uses (k+1)/(extra+1).
  CHECK(vk_detail::PassFraction(0, 1, 0.5f) == 0.5f);
  CHECK(vk_detail::PassFraction(0, 1, 0.35f) == 0.35f);
  CHECK(std::fabs(vk_detail::PassFraction(0, 2, 0.5f) - (1.0f / 3.0f)) < 1e-6f);
  CHECK(std::fabs(vk_detail::PassFraction(1, 2, 0.5f) - (2.0f / 3.0f)) < 1e-6f);
  CHECK(vk_detail::PassFraction(0, 3, 0.5f) == 0.25f);
  CHECK(vk_detail::PassFraction(1, 3, 0.5f) == 0.50f);
  CHECK(vk_detail::PassFraction(2, 3, 0.5f) == 0.75f);

  // Multi-slot pacing deadlines for extra = 1, 2, 3 on a 1 GHz clock (Linux steady_clock rate).
  constexpr int64_t kFreqNs = 1'000'000'000LL;
  constexpr int64_t kRef = 10'000'000'000LL;
  constexpr int64_t kTickNs = kFreqNs / 60;
  const neutral::PaceLimits limits{kFreqNs};
  for (uint32_t extra = 1; extra <= neutral::kMaxExtraPasses; ++extra) {
    int64_t prev_latest = kRef;
    for (uint32_t slot = 0; slot < extra; ++slot) {
      const int64_t target = neutral::SlotTarget(kRef, slot, extra, limits);
      const int64_t latest = neutral::SlotLatest(kRef, slot, extra, limits);
      CHECK(target > kRef);
      CHECK(target < latest);
      CHECK(latest < kRef + kTickNs);
      if (slot > 0) {
        CHECK(target >= prev_latest);
      }
      CHECK(neutral::AtCheckSlot(target - 1, kRef, slot, extra, true, false, limits) ==
            neutral::PaceAction::kWait);
      CHECK(neutral::AtCheckSlot(target, kRef, slot, extra, false, false, limits) ==
            neutral::PaceAction::kWait);
      CHECK(neutral::AtCheckSlot(target, kRef, slot, extra, true, false, limits) ==
            neutral::PaceAction::kPresent);
      CHECK(neutral::AtCheckSlot(latest, kRef, slot, extra, true, false, limits) ==
            neutral::PaceAction::kPresent);
      CHECK(neutral::AtCheckSlot(latest + 1, kRef, slot, extra, true, false, limits) ==
            neutral::PaceAction::kLate);
      CHECK(neutral::AtCheckSlot(target, kRef, slot, extra, true, true, limits) ==
            neutral::PaceAction::kDrop);
      prev_latest = latest;
    }
  }

  // Linux 64-bit signed-overflow hygiene in gpu_time.h::ToStamp with qpc_freq = 1 + seeded base:
  // large 64-bit GPU counters (e.g. RADV/NV 10^16..UINT64_MAX) never overflow signed int64.
  constexpr uint64_t kLargeGpuBase = uint64_t{1} << 58;
  constexpr uint64_t kGpuFreq = 1'000'000'000ULL;
  CHECK(neutral::gpu::ToStamp(kLargeGpuBase, kLargeGpuBase, 0, kGpuFreq, 1) == 0);
  CHECK(neutral::gpu::ToStamp(kLargeGpuBase + 3 * kGpuFreq, kLargeGpuBase, 0, kGpuFreq, 1) == 3);
  CHECK(neutral::gpu::ToStamp(UINT64_MAX - 500, 0, 0, kGpuFreq, 1) == 0);
}
