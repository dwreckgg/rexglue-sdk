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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include "gpu/xenos/host/vulkan/vulkan_device.h"
#include "gpu/xenos/host/vulkan/vulkan_presenter.h"
#include "gpu/xenos/pipeline/shader/spirv_translator.h"
#include "gpu/xenos/vulkan/deferred_command_buffer.h"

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
