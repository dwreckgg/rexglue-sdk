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

#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

#include <rex/assert.h>
#include "gpu/xenos/env_switch.h"
#include "gpu/xenos/vulkan/command_processor.h"
#include "gpu/xenos/vulkan/deferred_command_buffer.h"
#include "gpu/xenos/vulkan/shared_memory.h"
#include "gpu/xenos/vulkan/unlocked_frames.h"
#include "gpu/xenos/physical_memory.h"
#include <rex/logging/log_category.h>
#include <rex/math.h>
#include <rex/bit.h>
#include "gpu/xenos/host/vulkan/vulkan_objects.h"

namespace rex::gpu::vulkan {

VulkanSharedMemory::VulkanSharedMemory(VulkanCommandProcessor& command_processor,
                                       IPhysicalMemory& memory, IPhysicalWriteWatch& watch,
                                       VkPipelineStageFlags guest_shader_pipeline_stages)
    : SharedMemory(memory, watch),
      command_processor_(command_processor),
      guest_shader_pipeline_stages_(guest_shader_pipeline_stages) {}

VulkanSharedMemory::~VulkanSharedMemory() {
  Shutdown(true);
}

bool VulkanSharedMemory::Initialize() {
  InitializeCommon();

  upload_segment_.Initialize(kBufferSize >> GetPageSizeLog2());
  // The unlocked frame rate replays kept command streams, which must hold plain copies. Both of its
  // switches are latched before the shared memory is created.
  upload_hoisting_ = !EnvEquals("DOA4_GX_HOIST", "0") && !unlocked::Enabled() &&  // unlocked
                     !unlocked::Instrumented();                                    // unlocked
  upload_hoisting_stats_ = EnvEquals("DOA4_GX_HOIST_STATS", "1");
  REXGPU_INFO("gx hoist: {}", upload_hoisting_ ? "on" : "off");
  const bool watch_ahead = !EnvEquals("DOA4_GX_WATCH_AHEAD", "0");
  SetWatchAhead(watch_ahead);
  REXGPU_INFO("gx watch ahead: {}", watch_ahead ? "on" : "off");
  const bool soft_watch = !EnvEquals("DOA4_SOFT_WATCH", "0");
  SetSoftWatch(soft_watch);
  REXGPU_INFO("gx soft watch: {}", soft_watch ? "on" : "off");

  const gpu::vulkan::VulkanDevice* const vulkan_device = command_processor_.GetVulkanDevice();
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();

  const VkBufferCreateFlags sparse_flags =
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;

  VkBufferCreateInfo buffer_create_info;
  buffer_create_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  buffer_create_info.pNext = nullptr;
  buffer_create_info.flags = sparse_flags;
  buffer_create_info.size = kBufferSize;
  buffer_create_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
  buffer_create_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  buffer_create_info.queueFamilyIndexCount = 0;
  buffer_create_info.pQueueFamilyIndices = nullptr;
  if (command_processor_.GetVulkanSettings().sparse_shared_memory.Get() &&
      vulkan_device->GetProperties().sparseResidencyBuffer) {
    if (dfn.vkCreateBuffer(device, &buffer_create_info, nullptr, &buffer_) == VK_SUCCESS) {
      VkMemoryRequirements buffer_memory_requirements;
      dfn.vkGetBufferMemoryRequirements(device, buffer_, &buffer_memory_requirements);
      if (rex::bit_scan_forward(buffer_memory_requirements.memoryTypeBits &
                                    vulkan_device->GetMemoryTypes().device_local,
                                &buffer_memory_type_)) {
        u32 allocation_size_log2;
        rex::bit_scan_forward(
            std::max(static_cast<u64>(buffer_memory_requirements.alignment), static_cast<u64>(1)),
            &allocation_size_log2);
        if (allocation_size_log2 < kBufferSizeLog2) {
          // Windows drivers cap allocations at 4096 in total, so use at most 1024 here.
          InitializeSparseHostGPUMemory(
              std::max(allocation_size_log2, std::max(kHostGPUMemoryOptimalSparseAllocationLog2,
                                                      kBufferSizeLog2 - static_cast<u32>(10))));
        } else {
          dfn.vkDestroyBuffer(device, buffer_, nullptr);
          buffer_ = VK_NULL_HANDLE;
        }
      } else {
        REXGPU_ERROR(
            "Shared memory: Failed to get a device-local Vulkan memory type "
            "for the sparse buffer");
        dfn.vkDestroyBuffer(device, buffer_, nullptr);
        buffer_ = VK_NULL_HANDLE;
      }
    } else {
      REXGPU_ERROR("Shared memory: Failed to create the {} MB Vulkan sparse buffer",
                   kBufferSize >> 20);
    }
  }

  if (buffer_ == VK_NULL_HANDLE) {
    REXGPU_INFO(
        "Vulkan sparse binding is not used for shared memory emulation. Video "
        "memory usage may increase significantly because a full {} MB buffer "
        "will be created",
        kBufferSize >> 20);
    buffer_create_info.flags &= ~sparse_flags;
    if (dfn.vkCreateBuffer(device, &buffer_create_info, nullptr, &buffer_) != VK_SUCCESS) {
      REXGPU_ERROR("Shared memory: Failed to create the {} MB Vulkan buffer", kBufferSize >> 20);
      Shutdown();
      return false;
    }
    VkMemoryRequirements buffer_memory_requirements;
    dfn.vkGetBufferMemoryRequirements(device, buffer_, &buffer_memory_requirements);
    if (!rex::bit_scan_forward(buffer_memory_requirements.memoryTypeBits &
                                   vulkan_device->GetMemoryTypes().device_local,
                               &buffer_memory_type_)) {
      REXGPU_ERROR(
          "Shared memory: Failed to get a device-local Vulkan memory type for "
          "the buffer");
      Shutdown();
      return false;
    }
    VkMemoryAllocateInfo buffer_memory_allocate_info;
    VkMemoryAllocateInfo* buffer_memory_allocate_info_last = &buffer_memory_allocate_info;
    buffer_memory_allocate_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    buffer_memory_allocate_info.pNext = nullptr;
    buffer_memory_allocate_info.allocationSize = buffer_memory_requirements.size;
    buffer_memory_allocate_info.memoryTypeIndex = buffer_memory_type_;
    VkMemoryDedicatedAllocateInfo buffer_memory_dedicated_allocate_info;
    if (vulkan_device->GetExtensions().ext_1_1_KHR_dedicated_allocation) {
      buffer_memory_allocate_info_last->pNext = &buffer_memory_dedicated_allocate_info;
      buffer_memory_allocate_info_last =
          reinterpret_cast<VkMemoryAllocateInfo*>(&buffer_memory_dedicated_allocate_info);
      buffer_memory_dedicated_allocate_info.sType =
          VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
      buffer_memory_dedicated_allocate_info.pNext = nullptr;
      buffer_memory_dedicated_allocate_info.image = VK_NULL_HANDLE;
      buffer_memory_dedicated_allocate_info.buffer = buffer_;
    }
    VkDeviceMemory buffer_memory;
    if (dfn.vkAllocateMemory(device, &buffer_memory_allocate_info, nullptr, &buffer_memory) !=
        VK_SUCCESS) {
      REXGPU_ERROR(
          "Shared memory: Failed to allocate {} MB of memory for the Vulkan "
          "buffer",
          kBufferSize >> 20);
      Shutdown();
      return false;
    }
    buffer_memory_.push_back(buffer_memory);
    if (dfn.vkBindBufferMemory(device, buffer_, buffer_memory, 0) != VK_SUCCESS) {
      REXGPU_ERROR("Shared memory: Failed to bind memory to the Vulkan buffer");
      Shutdown();
      return false;
    }
  }

  last_usage_ = Usage::kTransferDestination;
  last_written_range_ = std::make_pair<u32, u32>(0, 0);

  upload_buffer_pool_ = std::make_unique<gpu::vulkan::VulkanUploadBufferPool>(
      vulkan_device, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      rex::RoundUpPow2(gpu::vulkan::VulkanUploadBufferPool::kDefaultPageSize,
                       static_cast<size_t>(1) << GetPageSizeLog2()));

  return true;
}

void VulkanSharedMemory::Shutdown(bool from_destructor) {
  if (upload_hoisting_stats_) {
    LogUploadHoisting(UploadHoistingCounts{}, " (at shutdown)");
    upload_hoisting_stats_ = false;
  }

  upload_buffer_pool_.reset();

  const gpu::vulkan::VulkanDevice* const vulkan_device = command_processor_.GetVulkanDevice();
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();

  gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyBuffer, device, buffer_);
  for (VkDeviceMemory memory : buffer_memory_) {
    dfn.vkFreeMemory(device, memory, nullptr);
  }
  buffer_memory_.clear();

  if (!from_destructor) {
    ShutdownCommon();
  }
}

void VulkanSharedMemory::CompletedSubmissionUpdated() {
  upload_buffer_pool_->Reclaim(command_processor_.GetCompletedSubmission());
}

void VulkanSharedMemory::EndSubmission() {
  CloseUploadSegment(UploadSegment::CloseReason::kSubmissionEnd);
  upload_buffer_pool_->FlushWrites();
}

void VulkanSharedMemory::EnsureOpenUploadSegmentOutsideRenderPass() {
  if (!upload_hoisting_ || last_usage_ != Usage::kRead || last_written_range_.second != 0) {
    return;
  }
  DeferredCommandBuffer& command_buffer = command_processor_.GetDeferredCommandBuffer();
  if (upload_segment_.is_open()) {
    if (command_buffer.HasOpenSegmentCopies()) {
      return;
    }
    CloseUploadSegment(UploadSegment::CloseReason::kSubmissionEnd);
  }
  VkPipelineStageFlags read_stage_mask = 0;
  VkAccessFlags read_access_mask = 0;
  GetUsageMasks(Usage::kRead, read_stage_mask, read_access_mask);
  command_buffer.BeginSegmentCopies(buffer_, true, read_stage_mask, read_access_mask, 0,
                                    VK_WHOLE_SIZE, read_stage_mask, read_access_mask);
  upload_segment_.Open();
}

void VulkanSharedMemory::PrepareUploadSegment(
    const std::vector<std::pair<u32, u32>>& upload_page_ranges) {
  DeferredCommandBuffer& command_buffer = command_processor_.GetDeferredCommandBuffer();
  if (upload_segment_.is_open() && !command_buffer.HasOpenSegmentCopies()) {
    // The command buffer was reset without EndSubmission.
    CloseUploadSegment(UploadSegment::CloseReason::kSubmissionEnd);
  }
  for (const auto& [page_first, page_count] : upload_page_ranges) {
    UploadSegment::CloseReason reason;
    if (upload_segment_.is_open() && upload_segment_.Conflicts(page_first, page_count, reason)) {
      CloseUploadSegment(reason);
      break;
    }
  }
  if (!upload_segment_.is_open()) {
    // Flushes any pending barriers and guarantees we are outside any render pass.
    command_processor_.SubmitBarriers(true);
    const bool need_pre_barrier =
        last_usage_ != Usage::kTransferDestination || last_written_range_.second != 0;
    VkPipelineStageFlags pre_src_stage_mask = 0;
    VkAccessFlags pre_src_access_mask = 0;
    VkDeviceSize pre_offset = 0;
    VkDeviceSize pre_size = VK_WHOLE_SIZE;
    if (need_pre_barrier) {
      GetUsageMasks(last_usage_, pre_src_stage_mask, pre_src_access_mask);
      if (last_usage_ == Usage::kTransferDestination) {
        pre_offset = static_cast<VkDeviceSize>(last_written_range_.first);
        pre_size = static_cast<VkDeviceSize>(last_written_range_.second);
      }
    }
    VkPipelineStageFlags post_dst_stage_mask = 0;
    VkAccessFlags post_dst_access_mask = 0;
    GetUsageMasks(Usage::kRead, post_dst_stage_mask, post_dst_access_mask);
    command_buffer.BeginSegmentCopies(buffer_, need_pre_barrier, pre_src_stage_mask,
                                      pre_src_access_mask, pre_offset, pre_size,
                                      post_dst_stage_mask, post_dst_access_mask);
    last_usage_ = Usage::kRead;
    last_written_range_ = {0, 0};
    upload_segment_.Open();
  }
  for (const auto& [page_first, page_count] : upload_page_ranges) {
    upload_segment_.NoteCopy(page_first, page_count);
  }
}

void VulkanSharedMemory::CloseUploadSegment(UploadSegment::CloseReason reason) {
  if (!upload_segment_.is_open()) {
    return;
  }
  upload_segment_.Close(reason);
  command_processor_.GetDeferredCommandBuffer().EndSegmentCopies();
}

void VulkanSharedMemory::EndFrame() {
  EndWatchAheadFrame();
  EndSoftWatchFrame();
  ++upload_hoisting_counts_.frames;
  if (upload_hoisting_stats_ &&
      upload_hoisting_counts_.frames - upload_hoisting_counts_logged_.frames >= 600) {
    LogUploadHoisting(upload_hoisting_counts_logged_, "");
  }
}

void VulkanSharedMemory::LogUploadHoisting(const UploadHoistingCounts& since, const char* suffix) {
  UploadHoistingCounts now = upload_hoisting_counts_;
  now.segments = upload_segment_.serial();
  for (size_t i = 0; i < std::size(now.closes); ++i) {
    now.closes[i] = upload_segment_.close_count(static_cast<UploadSegment::CloseReason>(i));
  }
  const u64 frames = now.frames - since.frames;
  const f64 per_frame = frames ? 1.0 / static_cast<f64>(frames) : 0.0;
  const u64 segments = now.segments - since.segments;
  const u64 copies = now.copies - since.copies;
  auto closes = [&](UploadSegment::CloseReason reason) {
    const size_t i = static_cast<size_t>(reason);
    return static_cast<f64>(now.closes[i] - since.closes[i]) * per_frame;
  };
  REXGPU_INFO(
      "gx hoist: frames={} uploads={:.1f} copies={:.1f} segments={:.1f} per frame, "
      "copies_per_segment={:.2f} | closes per frame: read_page={:.1f} copied_page={:.1f} "
      "gpu_access={:.1f} untracked_read={:.1f} submission_end={:.1f}{}",
      frames, static_cast<f64>(now.uploads - since.uploads) * per_frame,
      static_cast<f64>(copies) * per_frame, static_cast<f64>(segments) * per_frame,
      segments ? static_cast<f64>(copies) / static_cast<f64>(segments) : 0.0,
      closes(UploadSegment::CloseReason::kReadPage), closes(UploadSegment::CloseReason::kCopiedPage),
      closes(UploadSegment::CloseReason::kGpuAccess),
      closes(UploadSegment::CloseReason::kUntrackedRead),
      closes(UploadSegment::CloseReason::kSubmissionEnd), suffix);
  upload_hoisting_counts_logged_ = now;
}

void VulkanSharedMemory::Use(Usage usage, std::pair<u32, u32> written_range) {
  if (usage != Usage::kRead) {
    // The GPU writes the buffer next, or transitions to transfer destination: later uploads stay
    // behind that.
    CloseUploadSegment(UploadSegment::CloseReason::kGpuAccess);
  }
  written_range.first = std::min(written_range.first, kBufferSize);
  written_range.second = std::min(written_range.second, kBufferSize - written_range.first);
  REX_ASSERT(usage != Usage::kRead || !written_range.second);
  if (last_usage_ != usage || last_written_range_.second) {
    VkPipelineStageFlags src_stage_mask, dst_stage_mask;
    VkAccessFlags src_access_mask, dst_access_mask;
    GetUsageMasks(last_usage_, src_stage_mask, src_access_mask);
    GetUsageMasks(usage, dst_stage_mask, dst_access_mask);
    VkDeviceSize offset, size;
    if (last_usage_ == usage) {
      offset = static_cast<VkDeviceSize>(last_written_range_.first);
      size = static_cast<VkDeviceSize>(last_written_range_.second);
    } else {
      // A usage change covers all earlier writes.
      offset = 0;
      size = VK_WHOLE_SIZE;
      last_usage_ = usage;
    }
    command_processor_.PushBufferMemoryBarrier(
        buffer_, offset, size, src_stage_mask, dst_stage_mask, src_access_mask, dst_access_mask,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false);
  }
  last_written_range_ = written_range;
}

bool VulkanSharedMemory::AllocateSparseHostGPUMemoryRange(u32 offset_allocations,
                                                          u32 length_allocations) {
  if (!length_allocations) {
    return true;
  }

  const gpu::vulkan::VulkanDevice* const vulkan_device = command_processor_.GetVulkanDevice();
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();

  VkMemoryAllocateInfo memory_allocate_info;
  memory_allocate_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  memory_allocate_info.pNext = nullptr;
  memory_allocate_info.allocationSize = length_allocations
                                        << GetHostGPUMemorySparseGranularityLog2();
  memory_allocate_info.memoryTypeIndex = buffer_memory_type_;
  VkDeviceMemory memory;
  if (dfn.vkAllocateMemory(device, &memory_allocate_info, nullptr, &memory) != VK_SUCCESS) {
    REXGPU_FAIL(false, "Shared memory failed to allocate sparse buffer memory");
  }
  buffer_memory_.push_back(memory);

  VkSparseMemoryBind bind;
  bind.resourceOffset = offset_allocations << GetHostGPUMemorySparseGranularityLog2();
  bind.size = memory_allocate_info.allocationSize;
  bind.memory = memory;
  bind.memoryOffset = 0;
  bind.flags = 0;
  VkPipelineStageFlags bind_wait_stage_mask =
      VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
      VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
      VK_PIPELINE_STAGE_TRANSFER_BIT;
  if (vulkan_device->GetProperties().tessellationShader) {
    bind_wait_stage_mask |= VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT;
  }
  command_processor_.SparseBindBuffer(buffer_, 1, &bind, bind_wait_stage_mask);

  return true;
}

bool VulkanSharedMemory::UploadRanges(const std::vector<std::pair<u32, u32>>& upload_page_ranges) {
  if (upload_page_ranges.empty()) {
    return true;
  }
  ++upload_hoisting_counts_.uploads;
  if (upload_hoisting_) {
    PrepareUploadSegment(upload_page_ranges);
  } else {
    // The ranges are sorted, so front and back bound the barrier.
    Use(Usage::kTransferDestination,
        std::make_pair(upload_page_ranges.front().first << GetPageSizeLog2(),
                       (upload_page_ranges.back().first + upload_page_ranges.back().second -
                        upload_page_ranges.front().first)
                           << GetPageSizeLog2()));
    command_processor_.SubmitBarriers(true);
  }
  DeferredCommandBuffer& command_buffer = command_processor_.GetDeferredCommandBuffer();
  u64 submission_current = command_processor_.GetCurrentSubmission();
  bool successful = true;
  upload_regions_.clear();
  VkBuffer upload_buffer_previous = VK_NULL_HANDLE;
  for (auto upload_range : upload_page_ranges) {
    u32 upload_range_start = upload_range.first;
    u32 upload_range_length = upload_range.second;
    while (upload_range_length) {
      VkBuffer upload_buffer;
      VkDeviceSize upload_buffer_offset, upload_buffer_size;
      u8* upload_buffer_mapping = upload_buffer_pool_->RequestPartial(
          submission_current, upload_range_length << GetPageSizeLog2(),
          static_cast<size_t>(1) << GetPageSizeLog2(), upload_buffer, upload_buffer_offset,
          upload_buffer_size);
      if (upload_buffer_mapping == nullptr) {
        REXGPU_ERROR("Shared memory: Failed to get a Vulkan upload buffer");
        successful = false;
        break;
      }
      MarkRangeValid(upload_range_start << GetPageSizeLog2(), static_cast<u32>(upload_buffer_size),
                     false);
      const u8* upload_source =
          GetPhysicalForRead(GetMemory(), upload_range_start << GetPageSizeLog2(),
                             static_cast<u32>(upload_buffer_size));
      if (!upload_source) {
        successful = false;
        break;
      }
      std::memcpy(upload_buffer_mapping, upload_source, upload_buffer_size);
      // Submit snapshot: learned ranges from the frame's VdSwap copy instead of live memory
      // (compared with upload_source: the mapping is non-cached memory, never read back).
      SpliceSubmitSnapshot(upload_range_start << GetPageSizeLog2(),
                           static_cast<u32>(upload_buffer_size), upload_buffer_mapping,
                           upload_source);
      ++upload_hoisting_counts_.copies;
      if (upload_hoisting_) {
        command_buffer.AddSegmentCopy(upload_buffer, upload_buffer_offset,
                                      static_cast<VkDeviceSize>(upload_range_start)
                                          << GetPageSizeLog2(),
                                      upload_buffer_size);
      } else {
        if (upload_buffer_previous != upload_buffer && !upload_regions_.empty()) {
          REX_ASSERT(upload_buffer_previous != VK_NULL_HANDLE);
          command_buffer.CmdVkCopyBuffer(upload_buffer_previous, buffer_,
                                         static_cast<u32>(upload_regions_.size()),
                                         upload_regions_.data());
          upload_regions_.clear();
        }
        upload_buffer_previous = upload_buffer;
        VkBufferCopy& upload_region = upload_regions_.emplace_back();
        upload_region.srcOffset = upload_buffer_offset;
        upload_region.dstOffset = static_cast<VkDeviceSize>(upload_range_start)
                                  << GetPageSizeLog2();
        upload_region.size = upload_buffer_size;
      }
      u32 upload_buffer_pages = static_cast<u32>(upload_buffer_size >> GetPageSizeLog2());
      upload_range_start += upload_buffer_pages;
      upload_range_length -= upload_buffer_pages;
    }
    if (!successful) {
      break;
    }
  }
  if (!upload_hoisting_ && !upload_regions_.empty()) {
    REX_ASSERT(upload_buffer_previous != VK_NULL_HANDLE);
    command_buffer.CmdVkCopyBuffer(upload_buffer_previous, buffer_,
                                   static_cast<u32>(upload_regions_.size()),
                                   upload_regions_.data());
    upload_regions_.clear();
  }
  return successful;
}

void VulkanSharedMemory::GetUsageMasks(Usage usage, VkPipelineStageFlags& stage_mask,
                                       VkAccessFlags& access_mask) const {
  switch (usage) {
    case Usage::kComputeWrite:
      stage_mask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      access_mask = VK_ACCESS_SHADER_READ_BIT;
      return;
    case Usage::kTransferDestination:
      stage_mask = VK_PIPELINE_STAGE_TRANSFER_BIT;
      access_mask = VK_ACCESS_TRANSFER_WRITE_BIT;
      return;
    default:
      break;
  }
  stage_mask = VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | guest_shader_pipeline_stages_;
  access_mask = VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
  switch (usage) {
    case Usage::kRead:
      stage_mask |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
      access_mask |= VK_ACCESS_TRANSFER_READ_BIT;
      break;
    case Usage::kGuestDrawReadWrite:
      access_mask |= VK_ACCESS_SHADER_WRITE_BIT;
      break;
    default:
      REX_UNHANDLED_CASE(usage);
  }
}

}  // namespace rex::gpu::vulkan
