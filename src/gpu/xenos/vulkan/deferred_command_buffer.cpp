/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <vector>

#include <rex/assert.h>
#include <rex/platform/perf.h>
#include "gpu/xenos/pipeline/shader/spirv_translator.h"
#include "gpu/xenos/vulkan/command_processor.h"
#include "gpu/xenos/vulkan/deferred_command_buffer.h"
#include <rex/math.h>

namespace rex::gpu::vulkan {

DeferredCommandBuffer::DeferredCommandBuffer(const VulkanCommandProcessor& command_processor,
                                             size_t initial_size)
    : command_processor_(command_processor) {
  command_stream_.Reserve(initial_size);
}

void DeferredCommandBuffer::Reset() {
  command_stream_.Clear();
  segment_copies_.clear();
  segment_copies_arguments_ = SIZE_MAX;
}

void DeferredCommandBuffer::Execute(VkCommandBuffer command_buffer) {
#if REXGPU_FINE_GRAINED_DRAW_SCOPES
  REX_PROFILE_SCOPE("gpu");
#endif  // REXGPU_FINE_GRAINED_DRAW_SCOPES

  if (command_stream_.Size() == 0) {
    return;
  }
  const gpu::vulkan::VulkanDevice::Functions& dfn =
      command_processor_.GetVulkanDevice()->GetFunctions();
  ExecuteSliceImpl(dfn, command_buffer, command_stream_.Data(), command_stream_.Size(),
                   segment_copies_, &segment_copy_regions_, nullptr);
}

void DeferredCommandBuffer::ExecuteSlice(const VulkanCommandProcessor& command_processor,
                                         VkCommandBuffer command_buffer,
                                         const uintmax_t* stream_data, size_t stream_size,
                                         const std::vector<SegmentCopy>& segment_copies,
                                         const ReplayHooks* hooks) {
  if (stream_size == 0) {
    return;
  }
  const gpu::vulkan::VulkanDevice::Functions& dfn =
      command_processor.GetVulkanDevice()->GetFunctions();
  ExecuteSliceWithFunctions(dfn, command_buffer, stream_data, stream_size, segment_copies, hooks);
}

void DeferredCommandBuffer::ExecuteSliceWithFunctions(
    const VulkanDevice::Functions& dfn, VkCommandBuffer command_buffer,
    const uintmax_t* stream_data, size_t stream_size,
    const std::vector<SegmentCopy>& segment_copies, const ReplayHooks* hooks) {
  if (stream_size == 0) {
    return;
  }
  ExecuteSliceImpl(dfn, command_buffer, stream_data, stream_size, segment_copies, nullptr, hooks);
}

void DeferredCommandBuffer::ExecuteSliceImpl(const VulkanDevice::Functions& dfn,
                                             VkCommandBuffer command_buffer,
                                             const uintmax_t* stream_data, size_t stream_size,
                                             const std::vector<SegmentCopy>& segment_copies,
                                             std::vector<VkBufferCopy>* scratch_regions,
                                             const ReplayHooks* hooks) {
  std::vector<VkBufferCopy> local_segment_copy_regions;
  std::vector<VkBufferCopy>& segment_copy_regions =
      scratch_regions ? *scratch_regions : local_segment_copy_regions;
  const uintmax_t* stream_begin = stream_data;
  const uintmax_t* stream = stream_data;
  size_t stream_remaining = stream_size;
  while (stream_remaining) {
    const size_t cmd_elem_offset = static_cast<size_t>(stream - stream_begin);
    const CommandHeader& header = *reinterpret_cast<const CommandHeader*>(stream);
    stream += kCommandHeaderSizeElements;
    stream_remaining -= kCommandHeaderSizeElements;

    switch (header.command) {
      case Command::kVkBeginRenderPass: {
        auto& args = *reinterpret_cast<const ArgsVkBeginRenderPass*>(stream);
        size_t offset_bytes = sizeof(ArgsVkBeginRenderPass);
        VkRenderPassBeginInfo render_pass_begin_info;
        render_pass_begin_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        render_pass_begin_info.pNext = nullptr;
        render_pass_begin_info.renderPass = args.render_pass;
        render_pass_begin_info.framebuffer = args.framebuffer;
        render_pass_begin_info.renderArea = args.render_area;
        render_pass_begin_info.clearValueCount = args.clear_value_count;
        if (render_pass_begin_info.clearValueCount) {
          offset_bytes = rex::RoundUpPow2(offset_bytes, alignof(VkClearValue));
          render_pass_begin_info.pClearValues = reinterpret_cast<const VkClearValue*>(
              reinterpret_cast<const u8*>(stream) + offset_bytes);
          offset_bytes += sizeof(VkClearValue) * render_pass_begin_info.clearValueCount;
        } else {
          render_pass_begin_info.pClearValues = nullptr;
        }
        dfn.vkCmdBeginRenderPass(command_buffer, &render_pass_begin_info, args.contents);
      } break;

      case Command::kVkBeginQuery: {
        if (!hooks) {
          auto& args = *reinterpret_cast<const ArgsVkBeginQuery*>(stream);
          dfn.vkCmdBeginQuery(command_buffer, args.query_pool, args.query, args.flags);
        }
      } break;

      case Command::kVkBindDescriptorSets: {
        auto& args = *reinterpret_cast<const ArgsVkBindDescriptorSets*>(stream);
        size_t offset_bytes =
            rex::RoundUpPow2(sizeof(ArgsVkBindDescriptorSets), alignof(VkDescriptorSet));
        const VkDescriptorSet* descriptor_sets = reinterpret_cast<const VkDescriptorSet*>(
            reinterpret_cast<const u8*>(stream) + offset_bytes);
        offset_bytes += sizeof(VkDescriptorSet) * args.descriptor_set_count;
        const u32* dynamic_offsets = nullptr;
        if (args.dynamic_offset_count) {
          offset_bytes = rex::RoundUpPow2(offset_bytes, alignof(u32));
          dynamic_offsets =
              reinterpret_cast<const u32*>(reinterpret_cast<const u8*>(stream) + offset_bytes);
          offset_bytes += sizeof(u32) * args.dynamic_offset_count;
        }
        constexpr u32 kConstantsSet =
            static_cast<u32>(SPIRVShaderTranslator::kDescriptorSetConstants);
        if (hooks && hooks->rewrite_constants_set &&
            args.pipeline_bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS &&
            args.first_set <= kConstantsSet &&
            (kConstantsSet - args.first_set) < args.descriptor_set_count) {
          const u32 constants_idx = kConstantsSet - args.first_set;
          VkDescriptorSet sets_stack[8];
          std::vector<VkDescriptorSet> sets_heap;
          VkDescriptorSet* mutable_sets = sets_stack;
          if (args.descriptor_set_count > std::size(sets_stack)) {
            sets_heap.resize(args.descriptor_set_count);
            mutable_sets = sets_heap.data();
          }
          std::memcpy(mutable_sets, descriptor_sets,
                      sizeof(VkDescriptorSet) * args.descriptor_set_count);

          u32 offsets_stack[16];
          std::vector<u32> offsets_heap;
          u32* mutable_offsets = nullptr;
          if (args.dynamic_offset_count) {
            mutable_offsets = offsets_stack;
            if (args.dynamic_offset_count > std::size(offsets_stack)) {
              offsets_heap.resize(args.dynamic_offset_count);
              mutable_offsets = offsets_heap.data();
            }
            std::memcpy(mutable_offsets, dynamic_offsets, sizeof(u32) * args.dynamic_offset_count);
          }

          const VkDescriptorSet rewritten = hooks->rewrite_constants_set(
              hooks->user, cmd_elem_offset, mutable_sets[constants_idx], mutable_offsets,
              args.dynamic_offset_count);
          if (rewritten != VK_NULL_HANDLE) {
            mutable_sets[constants_idx] = rewritten;
          }
          dfn.vkCmdBindDescriptorSets(command_buffer, args.pipeline_bind_point, args.layout,
                                      args.first_set, args.descriptor_set_count, mutable_sets,
                                      args.dynamic_offset_count, mutable_offsets);
        } else {
          dfn.vkCmdBindDescriptorSets(command_buffer, args.pipeline_bind_point, args.layout,
                                      args.first_set, args.descriptor_set_count, descriptor_sets,
                                      args.dynamic_offset_count, dynamic_offsets);
        }
      } break;

      case Command::kVkBindIndexBuffer: {
        auto& args = *reinterpret_cast<const ArgsVkBindIndexBuffer*>(stream);
        dfn.vkCmdBindIndexBuffer(command_buffer, args.buffer, args.offset, args.index_type);
      } break;

      case Command::kVkBindPipeline: {
        auto& args = *reinterpret_cast<const ArgsVkBindPipeline*>(stream);
        dfn.vkCmdBindPipeline(command_buffer, args.pipeline_bind_point, args.pipeline);
      } break;

      case Command::kVkBindVertexBuffers: {
        auto& args = *reinterpret_cast<const ArgsVkBindVertexBuffers*>(stream);
        size_t offset_bytes = rex::RoundUpPow2(sizeof(ArgsVkBindVertexBuffers), alignof(VkBuffer));
        const VkBuffer* buffers =
            reinterpret_cast<const VkBuffer*>(reinterpret_cast<const u8*>(stream) + offset_bytes);
        offset_bytes = rex::RoundUpPow2(offset_bytes + sizeof(VkBuffer) * args.binding_count,
                                        alignof(VkDeviceSize));
        const VkDeviceSize* offsets = reinterpret_cast<const VkDeviceSize*>(
            reinterpret_cast<const u8*>(stream) + offset_bytes);
        dfn.vkCmdBindVertexBuffers(command_buffer, args.first_binding, args.binding_count, buffers,
                                   offsets);
      } break;

      case Command::kVkClearAttachments: {
        auto& args = *reinterpret_cast<const ArgsVkClearAttachments*>(stream);
        size_t offset_bytes =
            rex::RoundUpPow2(sizeof(ArgsVkClearAttachments), alignof(VkClearAttachment));
        const VkClearAttachment* attachments = reinterpret_cast<const VkClearAttachment*>(
            reinterpret_cast<const u8*>(stream) + offset_bytes);
        offset_bytes = rex::RoundUpPow2(
            offset_bytes + sizeof(VkClearAttachment) * args.attachment_count, alignof(VkClearRect));
        const VkClearRect* rects = reinterpret_cast<const VkClearRect*>(
            reinterpret_cast<const u8*>(stream) + offset_bytes);
        dfn.vkCmdClearAttachments(command_buffer, args.attachment_count, attachments,
                                  args.rect_count, rects);
      } break;

      case Command::kVkClearColorImage: {
        auto& args = *reinterpret_cast<const ArgsVkClearColorImage*>(stream);
        dfn.vkCmdClearColorImage(
            command_buffer, args.image, args.image_layout, &args.color, args.range_count,
            reinterpret_cast<const VkImageSubresourceRange*>(
                reinterpret_cast<const u8*>(stream) +
                rex::RoundUpPow2(sizeof(ArgsVkClearColorImage), alignof(VkImageSubresourceRange))));
      } break;

      case Command::kVkCopyBuffer: {
        auto& args = *reinterpret_cast<const ArgsVkCopyBuffer*>(stream);
        if (hooks && hooks->skip_copy_buffer &&
            hooks->skip_copy_buffer(hooks->user, args.dst_buffer)) {
          break;
        }
        dfn.vkCmdCopyBuffer(command_buffer, args.src_buffer, args.dst_buffer, args.region_count,
                            reinterpret_cast<const VkBufferCopy*>(
                                reinterpret_cast<const u8*>(stream) +
                                rex::RoundUpPow2(sizeof(ArgsVkCopyBuffer), alignof(VkBufferCopy))));
      } break;

      case Command::kVkCopyBufferToImage: {
        auto& args = *reinterpret_cast<const ArgsVkCopyBufferToImage*>(stream);
        dfn.vkCmdCopyBufferToImage(
            command_buffer, args.src_buffer, args.dst_image, args.dst_image_layout,
            args.region_count,
            reinterpret_cast<const VkBufferImageCopy*>(
                reinterpret_cast<const u8*>(stream) +
                rex::RoundUpPow2(sizeof(ArgsVkCopyBufferToImage), alignof(VkBufferImageCopy))));
      } break;

      case Command::kVkCopyQueryPoolResults: {
        if (!hooks) {
          auto& args = *reinterpret_cast<const ArgsVkCopyQueryPoolResults*>(stream);
          dfn.vkCmdCopyQueryPoolResults(command_buffer, args.query_pool, args.first_query,
                                        args.query_count, args.dst_buffer, args.dst_offset,
                                        args.stride, args.flags);
        }
      } break;

      case Command::kVkDispatch: {
        auto& args = *reinterpret_cast<const ArgsVkDispatch*>(stream);
        dfn.vkCmdDispatch(command_buffer, args.group_count_x, args.group_count_y,
                          args.group_count_z);
      } break;

      case Command::kVkDraw: {
        auto& args = *reinterpret_cast<const ArgsVkDraw*>(stream);
        dfn.vkCmdDraw(command_buffer, args.vertex_count, args.instance_count, args.first_vertex,
                      args.first_instance);
      } break;

      case Command::kVkDrawIndexed: {
        auto& args = *reinterpret_cast<const ArgsVkDrawIndexed*>(stream);
        dfn.vkCmdDrawIndexed(command_buffer, args.index_count, args.instance_count,
                             args.first_index, args.vertex_offset, args.first_instance);
      } break;

      case Command::kVkEndQuery: {
        if (!hooks) {
          auto& args = *reinterpret_cast<const ArgsVkEndQuery*>(stream);
          dfn.vkCmdEndQuery(command_buffer, args.query_pool, args.query);
        }
      } break;

      case Command::kVkEndRenderPass:
        dfn.vkCmdEndRenderPass(command_buffer);
        break;

      case Command::kVkBeginRendering: {
        auto& args = *reinterpret_cast<const ArgsVkBeginRendering*>(stream);
        size_t offset_bytes =
            rex::RoundUpPow2(sizeof(ArgsVkBeginRendering), alignof(VkRenderingAttachmentInfo));
        const VkRenderingAttachmentInfo* color_attachments =
            args.color_attachment_count ? reinterpret_cast<const VkRenderingAttachmentInfo*>(
                                              reinterpret_cast<const u8*>(stream) + offset_bytes)
                                        : nullptr;
        offset_bytes += sizeof(VkRenderingAttachmentInfo) * args.color_attachment_count;
        const VkRenderingAttachmentInfo* depth_attachment =
            args.has_depth_attachment ? reinterpret_cast<const VkRenderingAttachmentInfo*>(
                                            reinterpret_cast<const u8*>(stream) + offset_bytes)
                                      : nullptr;
        if (args.has_depth_attachment) {
          offset_bytes += sizeof(VkRenderingAttachmentInfo);
        }
        const VkRenderingAttachmentInfo* stencil_attachment =
            args.has_stencil_attachment ? reinterpret_cast<const VkRenderingAttachmentInfo*>(
                                              reinterpret_cast<const u8*>(stream) + offset_bytes)
                                        : nullptr;
        VkRenderingInfo rendering_info = {};
        rendering_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        rendering_info.flags = args.flags;
        rendering_info.renderArea = args.render_area;
        rendering_info.layerCount = args.layer_count;
        rendering_info.viewMask = args.view_mask;
        rendering_info.colorAttachmentCount = args.color_attachment_count;
        rendering_info.pColorAttachments = color_attachments;
        rendering_info.pDepthAttachment = depth_attachment;
        rendering_info.pStencilAttachment = stencil_attachment;
        dfn.vkCmdBeginRendering(command_buffer, &rendering_info);
      } break;

      case Command::kVkEndRendering:
        dfn.vkCmdEndRendering(command_buffer);
        break;

      case Command::kVkPipelineBarrier: {
        auto& args = *reinterpret_cast<const ArgsVkPipelineBarrier*>(stream);
        size_t barrier_offset_bytes = sizeof(ArgsVkPipelineBarrier);
        const VkMemoryBarrier* memory_barriers = nullptr;
        if (args.memory_barrier_count) {
          barrier_offset_bytes = rex::RoundUpPow2(barrier_offset_bytes, alignof(VkMemoryBarrier));
          memory_barriers = reinterpret_cast<const VkMemoryBarrier*>(
              reinterpret_cast<const u8*>(stream) + barrier_offset_bytes);
          barrier_offset_bytes += sizeof(VkMemoryBarrier) * args.memory_barrier_count;
        }
        const VkBufferMemoryBarrier* buffer_memory_barriers = nullptr;
        if (args.buffer_memory_barrier_count) {
          barrier_offset_bytes =
              rex::RoundUpPow2(barrier_offset_bytes, alignof(VkBufferMemoryBarrier));
          buffer_memory_barriers = reinterpret_cast<const VkBufferMemoryBarrier*>(
              reinterpret_cast<const u8*>(stream) + barrier_offset_bytes);
          barrier_offset_bytes += sizeof(VkBufferMemoryBarrier) * args.buffer_memory_barrier_count;
        }
        const VkImageMemoryBarrier* image_memory_barriers = nullptr;
        if (args.image_memory_barrier_count) {
          barrier_offset_bytes =
              rex::RoundUpPow2(barrier_offset_bytes, alignof(VkImageMemoryBarrier));
          image_memory_barriers = reinterpret_cast<const VkImageMemoryBarrier*>(
              reinterpret_cast<const u8*>(stream) + barrier_offset_bytes);
          barrier_offset_bytes += sizeof(VkImageMemoryBarrier) * args.image_memory_barrier_count;
        }
        dfn.vkCmdPipelineBarrier(command_buffer, args.src_stage_mask, args.dst_stage_mask,
                                 args.dependency_flags, args.memory_barrier_count, memory_barriers,
                                 args.buffer_memory_barrier_count, buffer_memory_barriers,
                                 args.image_memory_barrier_count, image_memory_barriers);
      } break;

      case Command::kVkPushConstants: {
        auto& args = *reinterpret_cast<const ArgsVkPushConstants*>(stream);
        dfn.vkCmdPushConstants(command_buffer, args.layout, args.stage_flags, args.offset,
                               args.size,
                               reinterpret_cast<const u8*>(stream) + sizeof(ArgsVkPushConstants));
      } break;

      case Command::kVkResetQueryPool: {
        if (!hooks) {
          auto& args = *reinterpret_cast<const ArgsVkResetQueryPool*>(stream);
          dfn.vkCmdResetQueryPool(command_buffer, args.query_pool, args.first_query,
                                  args.query_count);
        }
      } break;

      case Command::kVkSetBlendConstants: {
        auto& args = *reinterpret_cast<const ArgsVkSetBlendConstants*>(stream);
        dfn.vkCmdSetBlendConstants(command_buffer, args.blend_constants);
      } break;

      case Command::kVkSetDepthBias: {
        auto& args = *reinterpret_cast<const ArgsVkSetDepthBias*>(stream);
        dfn.vkCmdSetDepthBias(command_buffer, args.depth_bias_constant_factor,
                              args.depth_bias_clamp, args.depth_bias_slope_factor);
      } break;

      case Command::kVkSetScissor: {
        auto& args = *reinterpret_cast<const ArgsVkSetScissor*>(stream);
        dfn.vkCmdSetScissor(command_buffer, args.first_scissor, args.scissor_count,
                            reinterpret_cast<const VkRect2D*>(
                                reinterpret_cast<const u8*>(stream) +
                                rex::RoundUpPow2(sizeof(ArgsVkSetScissor), alignof(VkRect2D))));
      } break;

      case Command::kVkSetStencilCompareMask: {
        auto& args = *reinterpret_cast<const ArgsVkSetStencilMaskReference*>(stream);
        dfn.vkCmdSetStencilCompareMask(command_buffer, args.face_mask, args.mask_reference);
      } break;

      case Command::kVkSetStencilReference: {
        auto& args = *reinterpret_cast<const ArgsVkSetStencilMaskReference*>(stream);
        dfn.vkCmdSetStencilReference(command_buffer, args.face_mask, args.mask_reference);
      } break;

      case Command::kVkSetStencilWriteMask: {
        auto& args = *reinterpret_cast<const ArgsVkSetStencilMaskReference*>(stream);
        dfn.vkCmdSetStencilWriteMask(command_buffer, args.face_mask, args.mask_reference);
      } break;

      case Command::kVkSetViewport: {
        auto& args = *reinterpret_cast<const ArgsVkSetViewport*>(stream);
        dfn.vkCmdSetViewport(command_buffer, args.first_viewport, args.viewport_count,
                             reinterpret_cast<const VkViewport*>(
                                 reinterpret_cast<const u8*>(stream) +
                                 rex::RoundUpPow2(sizeof(ArgsVkSetViewport), alignof(VkViewport))));
      } break;

      case Command::kSegmentCopies: {
        auto& args = *reinterpret_cast<const ArgsSegmentCopies*>(stream);
        if (!args.copy_count) {
          break;
        }
        if (args.need_pre_barrier) {
          VkBufferMemoryBarrier pre_barrier = {};
          pre_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
          pre_barrier.srcAccessMask = args.pre_src_access_mask;
          pre_barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
          pre_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          pre_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          pre_barrier.buffer = args.dst_buffer;
          pre_barrier.offset = args.pre_offset;
          pre_barrier.size = args.pre_size;
          dfn.vkCmdPipelineBarrier(
              command_buffer,
              args.pre_src_stage_mask ? args.pre_src_stage_mask : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
              VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &pre_barrier, 0, nullptr);
        }
        segment_copy_regions.clear();
        VkBuffer src_buffer_prev = VK_NULL_HANDLE;
        for (size_t i = 0; i < args.copy_count; ++i) {
          const SegmentCopy& copy = segment_copies[args.first_copy + i];
          if (src_buffer_prev != copy.src_buffer && !segment_copy_regions.empty()) {
            dfn.vkCmdCopyBuffer(command_buffer, src_buffer_prev, args.dst_buffer,
                                static_cast<u32>(segment_copy_regions.size()),
                                segment_copy_regions.data());
            segment_copy_regions.clear();
          }
          src_buffer_prev = copy.src_buffer;
          VkBufferCopy& region = segment_copy_regions.emplace_back();
          region.srcOffset = copy.src_offset;
          region.dstOffset = copy.dst_offset;
          region.size = copy.size;
        }
        if (!segment_copy_regions.empty()) {
          dfn.vkCmdCopyBuffer(command_buffer, src_buffer_prev, args.dst_buffer,
                              static_cast<u32>(segment_copy_regions.size()),
                              segment_copy_regions.data());
          segment_copy_regions.clear();
        }
        VkBufferMemoryBarrier post_barrier = {};
        post_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        post_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        post_barrier.dstAccessMask = args.post_dst_access_mask;
        post_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_barrier.buffer = args.dst_buffer;
        post_barrier.offset = 0;
        post_barrier.size = VK_WHOLE_SIZE;
        dfn.vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 args.post_dst_stage_mask ? args.post_dst_stage_mask
                                                          : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                 0, 0, nullptr, 1, &post_barrier, 0, nullptr);
      } break;

      default:
        REX_UNHANDLED_CASE(header.command);
        break;
    }

    stream += header.arguments_size_elements;
    stream_remaining -= header.arguments_size_elements;
  }
}

void DeferredCommandBuffer::CmdVkPipelineBarrier(
    VkPipelineStageFlags src_stage_mask, VkPipelineStageFlags dst_stage_mask,
    VkDependencyFlags dependency_flags, u32 memory_barrier_count,
    const VkMemoryBarrier* memory_barriers, u32 buffer_memory_barrier_count,
    const VkBufferMemoryBarrier* buffer_memory_barriers, u32 image_memory_barrier_count,
    const VkImageMemoryBarrier* image_memory_barriers) {
  size_t arguments_size = sizeof(ArgsVkPipelineBarrier);
  size_t memory_barriers_offset = 0;
  if (memory_barrier_count) {
    arguments_size = rex::RoundUpPow2(arguments_size, alignof(VkMemoryBarrier));
    memory_barriers_offset = arguments_size;
    arguments_size += sizeof(VkMemoryBarrier) * memory_barrier_count;
  }
  size_t buffer_memory_barriers_offset = 0;
  if (buffer_memory_barrier_count) {
    arguments_size = rex::RoundUpPow2(arguments_size, alignof(VkBufferMemoryBarrier));
    buffer_memory_barriers_offset = arguments_size;
    arguments_size += sizeof(VkBufferMemoryBarrier) * buffer_memory_barrier_count;
  }
  size_t image_memory_barriers_offset = 0;
  if (image_memory_barrier_count) {
    arguments_size = rex::RoundUpPow2(arguments_size, alignof(VkImageMemoryBarrier));
    image_memory_barriers_offset = arguments_size;
    arguments_size += sizeof(VkImageMemoryBarrier) * image_memory_barrier_count;
  }
  u8* args_ptr = reinterpret_cast<u8*>(WriteCommand(Command::kVkPipelineBarrier, arguments_size));
  auto& args = *reinterpret_cast<ArgsVkPipelineBarrier*>(args_ptr);
  args.src_stage_mask = src_stage_mask;
  args.dst_stage_mask = dst_stage_mask;
  args.dependency_flags = dependency_flags;
  args.memory_barrier_count = memory_barrier_count;
  args.buffer_memory_barrier_count = buffer_memory_barrier_count;
  args.image_memory_barrier_count = image_memory_barrier_count;
  if (memory_barrier_count) {
    std::memcpy(args_ptr + memory_barriers_offset, memory_barriers,
                sizeof(VkMemoryBarrier) * memory_barrier_count);
  }
  if (buffer_memory_barrier_count) {
    std::memcpy(args_ptr + buffer_memory_barriers_offset, buffer_memory_barriers,
                sizeof(VkBufferMemoryBarrier) * buffer_memory_barrier_count);
  }
  if (image_memory_barrier_count) {
    std::memcpy(args_ptr + image_memory_barriers_offset, image_memory_barriers,
                sizeof(VkImageMemoryBarrier) * image_memory_barrier_count);
  }
}

void DeferredCommandBuffer::CmdVkBeginRendering(const VkRenderingInfo* rendering_info) {
  REX_ASSERT(rendering_info->pNext == nullptr);

  size_t arguments_size =
      rex::RoundUpPow2(sizeof(ArgsVkBeginRendering), alignof(VkRenderingAttachmentInfo));
  size_t color_attachments_offset = arguments_size;
  arguments_size += sizeof(VkRenderingAttachmentInfo) * rendering_info->colorAttachmentCount;
  size_t depth_attachment_offset = arguments_size;
  if (rendering_info->pDepthAttachment) {
    arguments_size += sizeof(VkRenderingAttachmentInfo);
  }
  size_t stencil_attachment_offset = arguments_size;
  if (rendering_info->pStencilAttachment) {
    arguments_size += sizeof(VkRenderingAttachmentInfo);
  }

  u8* args_ptr = reinterpret_cast<u8*>(WriteCommand(Command::kVkBeginRendering, arguments_size));
  auto& args = *reinterpret_cast<ArgsVkBeginRendering*>(args_ptr);
  args.flags = rendering_info->flags;
  args.render_area = rendering_info->renderArea;
  args.layer_count = rendering_info->layerCount;
  args.view_mask = rendering_info->viewMask;
  args.color_attachment_count = rendering_info->colorAttachmentCount;
  args.has_depth_attachment = rendering_info->pDepthAttachment != nullptr;
  args.has_stencil_attachment = rendering_info->pStencilAttachment != nullptr;

  if (rendering_info->colorAttachmentCount) {
    std::memcpy(args_ptr + color_attachments_offset, rendering_info->pColorAttachments,
                sizeof(VkRenderingAttachmentInfo) * rendering_info->colorAttachmentCount);
  }
  if (rendering_info->pDepthAttachment) {
    std::memcpy(args_ptr + depth_attachment_offset, rendering_info->pDepthAttachment,
                sizeof(VkRenderingAttachmentInfo));
  }
  if (rendering_info->pStencilAttachment) {
    std::memcpy(args_ptr + stencil_attachment_offset, rendering_info->pStencilAttachment,
                sizeof(VkRenderingAttachmentInfo));
  }
}

void* DeferredCommandBuffer::WriteCommand(Command command, size_t arguments_size_bytes) {
  return command_stream_.Write(command, arguments_size_bytes);
}

}  // namespace rex::gpu::vulkan
