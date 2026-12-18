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

#pragma once

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include "gpu/xenos/shared_memory.h"
#include "gpu/xenos/upload_segment.h"
#include <rex/memory.h>
#include "gpu/xenos/host/vulkan/vulkan_upload_buffer_pool.h"

namespace rex::gpu::vulkan {

namespace unlocked {  // unlocked
struct CpAccess;      // unlocked
}  // namespace unlocked

class VulkanCommandProcessor;

class VulkanSharedMemory : public SharedMemory {
  friend struct unlocked::CpAccess;  // unlocked
 public:
  VulkanSharedMemory(VulkanCommandProcessor& command_processor, IPhysicalMemory& memory,
                     IPhysicalWriteWatch& watch, VkPipelineStageFlags guest_shader_pipeline_stages);
  ~VulkanSharedMemory() override;

  bool Initialize();
  void Shutdown(bool from_destructor = false);

  void CompletedSubmissionUpdated();
  void EndSubmission();
  void EndFrame();
  /**
   * Opens an empty upload segment when the buffer is already in kRead state and outside a render
   * pass, so later disjoint uploads during a render pass hoist ahead of it without splitting it.
   */
  void EnsureOpenUploadSegmentOutsideRenderPass();

  /**
   * Notes a range that a command recorded next will read, so a later upload touching it starts a
   * new segment instead of hoisting ahead of the read.
   */
  void NoteRead(u32 address, u32 length) {
    if (!upload_segment_.is_open() || !length) {
      return;
    }
    const u32 page_first = address >> GetPageSizeLog2();
    const u32 page_last = (std::min(address + length, kBufferSize) - 1) >> GetPageSizeLog2();
    if (page_first <= page_last) {
      upload_segment_.NoteRead(page_first, page_last - page_first + 1);
    }
  }
  /** Ends the upload segment after a read whose range was not noted. */
  void NoteUntrackedRead() { CloseUploadSegment(UploadSegment::CloseReason::kUntrackedRead); }
  /** Nonzero serial of the open upload segment, or 0 when none is open. */
  u64 GetOpenUploadSegment() const { return upload_segment_.is_open() ? upload_segment_.serial() : 0; }

  enum class Usage : u8 {
    /** Index buffer, vfetch, compute read, transfer source. */
    kRead,
    /** Index buffer, vfetch, memexport. */
    kGuestDrawReadWrite,
    kComputeWrite,
    kTransferDestination,
  };
  /**
   * Inserts the barrier for a usage change.
   *
   * @param written_range Byte offset and length the usage writes.
   */
  void Use(Usage usage, std::pair<u32, u32> written_range = {});
  /** Ends any open upload segment before copying out of shared memory, then ensures kRead usage. */
  void UseAsCopySource() {
    CloseUploadSegment(UploadSegment::CloseReason::kGpuAccess);
    Use(Usage::kRead);
  }

  VkBuffer GetBuffer() const { return buffer_; }

 protected:
  bool AllocateSparseHostGPUMemoryRange(u32 offset_allocations, u32 length_allocations) override;

  bool UploadRanges(const std::vector<std::pair<u32, u32>>& upload_page_ranges) override;

 private:
  struct UploadHoistingCounts {
    u64 frames = 0;
    u64 uploads = 0;
    u64 copies = 0;
    u64 segments = 0;
    u64 closes[5] = {};
  };

  void PrepareUploadSegment(const std::vector<std::pair<u32, u32>>& upload_page_ranges);
  void CloseUploadSegment(UploadSegment::CloseReason reason);
  void LogUploadHoisting(const UploadHoistingCounts& since, const char* suffix);

  void GetUsageMasks(Usage usage, VkPipelineStageFlags& stage_mask,
                     VkAccessFlags& access_mask) const;

  VulkanCommandProcessor& command_processor_;
  VkPipelineStageFlags guest_shader_pipeline_stages_;

  VkBuffer buffer_ = VK_NULL_HANDLE;
  u32 buffer_memory_type_;
  /** One allocation, or every allocation so far when sparse. */
  std::vector<VkDeviceMemory> buffer_memory_;

  Usage last_usage_;
  std::pair<u32, u32> last_written_range_;

  std::unique_ptr<gpu::vulkan::VulkanUploadBufferPool> upload_buffer_pool_;
  std::vector<VkBufferCopy> upload_regions_;

  bool upload_hoisting_ = false;
  bool upload_hoisting_stats_ = false;
  UploadSegment upload_segment_;
  UploadHoistingCounts upload_hoisting_counts_;
  UploadHoistingCounts upload_hoisting_counts_logged_;
};

}  // namespace rex::gpu::vulkan
