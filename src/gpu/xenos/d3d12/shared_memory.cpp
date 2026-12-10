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

#include <cstdlib>
#include <cstring>
#include <string_view>
#include <utility>
#include <vector>

#include <rex/assert.h>
#include "gpu/xenos/d3d12/command_processor.h"
#include "gpu/xenos/d3d12/shared_memory.h"
#include "gpu/xenos/d3d12/unlocked_frames.h"
#include "gpu/xenos/physical_memory.h"
#include <rex/logging/log_category.h>
#include <rex/math.h>
#include "gpu/xenos/host/d3d12/d3d12_objects.h"

namespace rex::gpu::d3d12 {

namespace {

bool EnvEquals(const char* name, std::string_view value) {
  char* text = nullptr;
  size_t length = 0;
  const bool equal = _dupenv_s(&text, &length, name) == 0 && text && value == text;
  std::free(text);
  return equal;
}

}  // namespace

D3D12SharedMemory::D3D12SharedMemory(D3D12CommandProcessor& command_processor,
                                     IPhysicalMemory& memory, IPhysicalWriteWatch& watch)
    : SharedMemory(memory, watch), command_processor_(command_processor) {}

D3D12SharedMemory::~D3D12SharedMemory() {
  Shutdown(true);
}

bool D3D12SharedMemory::Initialize() {
  InitializeCommon();

  upload_segment_.Initialize(kBufferSize >> GetPageSizeLog2());
  // The unlocked frame rate replays kept command streams, which must hold plain copies. Both of its
  // switches are latched before the shared memory is created.
  upload_hoisting_ = !EnvEquals("DOA4_GX_HOIST", "0") && !unlocked::Enabled() &&
                     !unlocked::Instrumented();
  upload_hoisting_stats_ = EnvEquals("DOA4_GX_HOIST_STATS", "1");
  REXGPU_INFO("gx hoist: {}", upload_hoisting_ ? "on" : "off");
  const bool watch_ahead = !EnvEquals("DOA4_GX_WATCH_AHEAD", "0");
  SetWatchAhead(watch_ahead);
  REXGPU_INFO("gx watch ahead: {}", watch_ahead ? "on" : "off");

  const gpu::d3d12::D3D12Provider& provider = command_processor_.GetD3D12Provider();
  ID3D12Device* device = provider.GetDevice();

  D3D12_RESOURCE_DESC buffer_desc;
  gpu::d3d12::objects::FillBufferResourceDesc(buffer_desc, kBufferSize,
                                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  buffer_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
  if (command_processor_.GetD3D12Settings().tiled_shared_memory.Get() &&
      provider.GetTiledResourcesTier() != D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED &&
      !provider.GetGraphicsAnalysis()) {
    if (FAILED(device->CreateReservedResource(&buffer_desc, buffer_state_, nullptr,
                                              IID_PPV_ARGS(&buffer_)))) {
      REXGPU_ERROR("Shared memory: Failed to create the {} MB tiled buffer", kBufferSize >> 20);
      Shutdown();
      return false;
    }
    static_assert(D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES == (1 << 16));
    InitializeSparseHostGPUMemory(
        std::max(kHostGPUMemoryOptimalSparseAllocationLog2, static_cast<u32>(16)));
  } else {
    REXGPU_INFO(
        "Direct3D 12 tiled resources are not used for shared memory "
        "emulation. Video memory usage may increase significantly "
        "because a full {} MB buffer will be created",
        kBufferSize >> 20);
    if (provider.GetGraphicsAnalysis()) {
      REXGPU_INFO(
          "This is caused by PIX being attached, which doesn't support tiled "
          "resources yet.");
    }
    if (FAILED(device->CreateCommittedResource(&gpu::d3d12::objects::kHeapPropertiesDefault,
                                               provider.GetHeapFlagCreateNotZeroed(), &buffer_desc,
                                               buffer_state_, nullptr, IID_PPV_ARGS(&buffer_)))) {
      REXGPU_ERROR("Shared memory: Failed to create the {} MB buffer", kBufferSize >> 20);
      Shutdown();
      return false;
    }
  }
  buffer_gpu_address_ = buffer_->GetGPUVirtualAddress();
  buffer_uav_writes_commit_needed_ = false;

  D3D12_DESCRIPTOR_HEAP_DESC buffer_descriptor_heap_desc;
  buffer_descriptor_heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  buffer_descriptor_heap_desc.NumDescriptors = std::to_underlying(BufferDescriptorIndex::kCount);
  buffer_descriptor_heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
  buffer_descriptor_heap_desc.NodeMask = 0;
  if (FAILED(device->CreateDescriptorHeap(&buffer_descriptor_heap_desc,
                                          IID_PPV_ARGS(&buffer_descriptor_heap_)))) {
    REXGPU_ERROR("Shared memory: Failed to create the descriptor heap for buffer views");
    Shutdown();
    return false;
  }
  buffer_descriptor_heap_start_ = buffer_descriptor_heap_->GetCPUDescriptorHandleForHeapStart();
  gpu::d3d12::objects::CreateBufferRawSRV(
      device,
      provider.OffsetViewDescriptor(buffer_descriptor_heap_start_,
                                    std::to_underlying(BufferDescriptorIndex::kRawSRV)),
      buffer_, kBufferSize);
  gpu::d3d12::objects::CreateBufferTypedSRV(
      device,
      provider.OffsetViewDescriptor(buffer_descriptor_heap_start_,
                                    std::to_underlying(BufferDescriptorIndex::kR32UintSRV)),
      buffer_, DXGI_FORMAT_R32_UINT, kBufferSize >> 2);
  gpu::d3d12::objects::CreateBufferTypedSRV(
      device,
      provider.OffsetViewDescriptor(buffer_descriptor_heap_start_,
                                    std::to_underlying(BufferDescriptorIndex::kR32G32UintSRV)),
      buffer_, DXGI_FORMAT_R32G32_UINT, kBufferSize >> 3);
  gpu::d3d12::objects::CreateBufferTypedSRV(
      device,
      provider.OffsetViewDescriptor(
          buffer_descriptor_heap_start_,
          std::to_underlying(BufferDescriptorIndex::kR32G32B32A32UintSRV)),
      buffer_, DXGI_FORMAT_R32G32B32A32_UINT, kBufferSize >> 4);
  gpu::d3d12::objects::CreateBufferRawUAV(
      device,
      provider.OffsetViewDescriptor(buffer_descriptor_heap_start_,
                                    std::to_underlying(BufferDescriptorIndex::kRawUAV)),
      buffer_, kBufferSize);
  gpu::d3d12::objects::CreateBufferTypedUAV(
      device,
      provider.OffsetViewDescriptor(buffer_descriptor_heap_start_,
                                    std::to_underlying(BufferDescriptorIndex::kR32UintUAV)),
      buffer_, DXGI_FORMAT_R32_UINT, kBufferSize >> 2);
  gpu::d3d12::objects::CreateBufferTypedUAV(
      device,
      provider.OffsetViewDescriptor(buffer_descriptor_heap_start_,
                                    std::to_underlying(BufferDescriptorIndex::kR32G32UintUAV)),
      buffer_, DXGI_FORMAT_R32G32_UINT, kBufferSize >> 3);
  gpu::d3d12::objects::CreateBufferTypedUAV(
      device,
      provider.OffsetViewDescriptor(
          buffer_descriptor_heap_start_,
          std::to_underlying(BufferDescriptorIndex::kR32G32B32A32UintUAV)),
      buffer_, DXGI_FORMAT_R32G32B32A32_UINT, kBufferSize >> 4);

  upload_buffer_pool_ = std::make_unique<gpu::d3d12::D3D12UploadBufferPool>(
      provider, rex::RoundUpPow2(gpu::d3d12::D3D12UploadBufferPool::kDefaultPageSize,
                                 static_cast<size_t>(1) << GetPageSizeLog2()));

  return true;
}

void D3D12SharedMemory::Shutdown(bool from_destructor) {
  if (upload_hoisting_stats_) {
    LogUploadHoisting(UploadHoistingCounts{}, " (at shutdown)");
    upload_hoisting_stats_ = false;
  }

  upload_buffer_pool_.reset();

  gpu::d3d12::objects::ReleaseAndNull(buffer_descriptor_heap_);

  // First free the buffer to detach it from the heaps.
  gpu::d3d12::objects::ReleaseAndNull(buffer_);

  for (ID3D12Heap* heap : buffer_tiled_heaps_) {
    heap->Release();
  }
  buffer_tiled_heaps_.clear();

  // The SharedMemory destructor calls ShutdownCommon.
  if (!from_destructor) {
    ShutdownCommon();
  }
}

void D3D12SharedMemory::ClearCache() {
  SharedMemory::ClearCache();

  upload_buffer_pool_->ClearCache();
}

void D3D12SharedMemory::CompletedSubmissionUpdated() {
  upload_buffer_pool_->Reclaim(command_processor_.GetCompletedSubmission());
}

void D3D12SharedMemory::BeginSubmission() {
  // ExecuteCommandLists is a full UAV barrier.
  buffer_uav_writes_commit_needed_ = false;
}

void D3D12SharedMemory::PrepareUploadSegment(
    const std::vector<std::pair<u32, u32>>& upload_page_ranges) {
  DeferredCommandList& command_list = command_processor_.GetDeferredCommandList();
  if (upload_segment_.is_open() && !command_list.HasOpenSegmentCopies()) {
    // The command list was reset without EndSubmission.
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
    const D3D12CommandProcessor::GpuZone zone = command_processor_.GetGpuTimingZone();
    command_processor_.GpuTimingZone(D3D12CommandProcessor::GpuZone::kUploads);
    // Puts the buffer in buffer_state_ at this place in the stream.
    command_processor_.SubmitBarriers();
    command_list.BeginSegmentCopies(buffer_, buffer_state_, kReadState);
    buffer_state_ = kReadState;
    buffer_uav_writes_commit_needed_ = false;
    upload_segment_.Open();
    // The commands of the segment are not uploads.
    command_processor_.GpuTimingZone(zone);
  }
  for (const auto& [page_first, page_count] : upload_page_ranges) {
    upload_segment_.NoteCopy(page_first, page_count);
  }
}

void D3D12SharedMemory::CloseUploadSegment(UploadSegment::CloseReason reason) {
  if (!upload_segment_.is_open()) {
    return;
  }
  upload_segment_.Close(reason);
  command_processor_.GetDeferredCommandList().EndSegmentCopies();
}

void D3D12SharedMemory::EndFrame() {
  EndWatchAheadFrame();
  ++upload_hoisting_counts_.frames;
  if (upload_hoisting_stats_ &&
      upload_hoisting_counts_.frames - upload_hoisting_counts_logged_.frames >= 600) {
    LogUploadHoisting(upload_hoisting_counts_logged_, "");
  }
}

void D3D12SharedMemory::LogUploadHoisting(const UploadHoistingCounts& since, const char* suffix) {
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

void D3D12SharedMemory::CommitUAVWritesAndTransitionBuffer(D3D12_RESOURCE_STATES new_state) {
  if (new_state != kReadState) {
    // The GPU writes the buffer next, or copies from it: later uploads stay behind that.
    CloseUploadSegment(UploadSegment::CloseReason::kGpuAccess);
  }
  if (buffer_state_ == new_state) {
    if (new_state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS && buffer_uav_writes_commit_needed_) {
      command_processor_.PushUAVBarrier(buffer_);
      buffer_uav_writes_commit_needed_ = false;
    }
    return;
  }
  command_processor_.PushTransitionBarrier(buffer_, buffer_state_, new_state);
  buffer_state_ = new_state;
  // A transition from UAV to any state commits the writes implicitly.
  buffer_uav_writes_commit_needed_ = false;
}

void D3D12SharedMemory::WriteRawSRVDescriptor(D3D12_CPU_DESCRIPTOR_HANDLE handle) {
  const gpu::d3d12::D3D12Provider& provider = command_processor_.GetD3D12Provider();
  ID3D12Device* device = provider.GetDevice();
  device->CopyDescriptorsSimple(
      1, handle,
      provider.OffsetViewDescriptor(buffer_descriptor_heap_start_,
                                    std::to_underlying(BufferDescriptorIndex::kRawSRV)),
      D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
}

void D3D12SharedMemory::WriteRawUAVDescriptor(D3D12_CPU_DESCRIPTOR_HANDLE handle) {
  const gpu::d3d12::D3D12Provider& provider = command_processor_.GetD3D12Provider();
  ID3D12Device* device = provider.GetDevice();
  device->CopyDescriptorsSimple(
      1, handle,
      provider.OffsetViewDescriptor(buffer_descriptor_heap_start_,
                                    std::to_underlying(BufferDescriptorIndex::kRawUAV)),
      D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
}

void D3D12SharedMemory::WriteUintPow2SRVDescriptor(D3D12_CPU_DESCRIPTOR_HANDLE handle,
                                                   u32 element_size_bytes_pow2) {
  BufferDescriptorIndex descriptor_index;
  switch (element_size_bytes_pow2) {
    case 2:
      descriptor_index = BufferDescriptorIndex::kR32UintSRV;
      break;
    case 3:
      descriptor_index = BufferDescriptorIndex::kR32G32UintSRV;
      break;
    case 4:
      descriptor_index = BufferDescriptorIndex::kR32G32B32A32UintSRV;
      break;
    default:
      REX_UNHANDLED_CASE(element_size_bytes_pow2);
      return;
  }
  const gpu::d3d12::D3D12Provider& provider = command_processor_.GetD3D12Provider();
  ID3D12Device* device = provider.GetDevice();
  device->CopyDescriptorsSimple(1, handle,
                                provider.OffsetViewDescriptor(buffer_descriptor_heap_start_,
                                                              static_cast<u32>(descriptor_index)),
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
}

void D3D12SharedMemory::WriteUintPow2UAVDescriptor(D3D12_CPU_DESCRIPTOR_HANDLE handle,
                                                   u32 element_size_bytes_pow2) {
  BufferDescriptorIndex descriptor_index;
  switch (element_size_bytes_pow2) {
    case 2:
      descriptor_index = BufferDescriptorIndex::kR32UintUAV;
      break;
    case 3:
      descriptor_index = BufferDescriptorIndex::kR32G32UintUAV;
      break;
    case 4:
      descriptor_index = BufferDescriptorIndex::kR32G32B32A32UintUAV;
      break;
    default:
      REX_UNHANDLED_CASE(element_size_bytes_pow2);
      return;
  }
  const gpu::d3d12::D3D12Provider& provider = command_processor_.GetD3D12Provider();
  ID3D12Device* device = provider.GetDevice();
  device->CopyDescriptorsSimple(1, handle,
                                provider.OffsetViewDescriptor(buffer_descriptor_heap_start_,
                                                              static_cast<u32>(descriptor_index)),
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
}

bool D3D12SharedMemory::AllocateSparseHostGPUMemoryRange(u32 offset_allocations,
                                                         u32 length_allocations) {
  if (!length_allocations) {
    return true;
  }

  u32 offset_bytes = offset_allocations << GetHostGPUMemorySparseGranularityLog2();
  u32 length_bytes = length_allocations << GetHostGPUMemorySparseGranularityLog2();

  const gpu::d3d12::D3D12Provider& provider = command_processor_.GetD3D12Provider();
  ID3D12Device* device = provider.GetDevice();
  ID3D12CommandQueue* direct_queue = provider.GetDirectQueue();

  const D3D12_HEAP_DESC heap_desc = objects::BuildDefaultHeapDesc(
      length_bytes, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | provider.GetHeapFlagCreateNotZeroed());
  ID3D12Heap* heap;
  if (FAILED(device->CreateHeap(&heap_desc, IID_PPV_ARGS(&heap)))) {
    REXGPU_FAIL(false, "Failed to create a shared memory tile heap");
  }
  buffer_tiled_heaps_.push_back(heap);

  D3D12_TILED_RESOURCE_COORDINATE region_start_coordinates;
  region_start_coordinates.X = offset_bytes / D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES;
  region_start_coordinates.Y = 0;
  region_start_coordinates.Z = 0;
  region_start_coordinates.Subresource = 0;
  D3D12_TILE_REGION_SIZE region_size;
  region_size.NumTiles = length_bytes / D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES;
  region_size.UseBox = FALSE;
  D3D12_TILE_RANGE_FLAGS range_flags = D3D12_TILE_RANGE_FLAG_NONE;
  UINT heap_range_start_offset = 0;
  direct_queue->UpdateTileMappings(buffer_, 1, &region_start_coordinates, &region_size, heap, 1,
                                   &range_flags, &heap_range_start_offset, &region_size.NumTiles,
                                   D3D12_TILE_MAPPING_FLAG_NONE);
  command_processor_.NotifyQueueOperationsDoneDirectly();
  return true;
}

bool D3D12SharedMemory::UploadRanges(const std::vector<std::pair<u32, u32>>& upload_page_ranges) {
  if (upload_page_ranges.empty()) {
    return true;
  }
  ++upload_hoisting_counts_.uploads;
  if (upload_hoisting_) {
    PrepareUploadSegment(upload_page_ranges);
  } else {
    command_processor_.GpuTimingZone(D3D12CommandProcessor::GpuZone::kUploads);
    CommitUAVWritesAndTransitionBuffer(D3D12_RESOURCE_STATE_COPY_DEST);
    command_processor_.SubmitBarriers();
  }
  auto& command_list = command_processor_.GetDeferredCommandList();
  for (auto upload_range : upload_page_ranges) {
    u32 upload_range_start = upload_range.first;
    u32 upload_range_length = upload_range.second;
    while (upload_range_length != 0) {
      ID3D12Resource* upload_buffer;
      size_t upload_buffer_offset, upload_buffer_size;
      u8* upload_buffer_mapping = upload_buffer_pool_->RequestPartial(
          command_processor_.GetCurrentSubmission(), upload_range_length << GetPageSizeLog2(),
          static_cast<size_t>(1) << GetPageSizeLog2(), &upload_buffer, &upload_buffer_offset,
          &upload_buffer_size, nullptr);
      if (upload_buffer_mapping == nullptr) {
        REXGPU_FAIL(false, "Failed to get a shared memory upload buffer");
      }
      MarkRangeValid(upload_range_start << GetPageSizeLog2(), static_cast<u32>(upload_buffer_size),
                     false);
      const u8* upload_source =
          GetPhysicalForRead(GetMemory(), upload_range_start << GetPageSizeLog2(),
                             static_cast<u32>(upload_buffer_size));
      if (!upload_source) {
        return false;
      }
      std::memcpy(upload_buffer_mapping, upload_source, upload_buffer_size);
      // Submit snapshot: learned ranges from the frame's VdSwap copy instead of live memory
      // (compared with upload_source: the mapping is write-combined, never read back).
      SpliceSubmitSnapshot(upload_range_start << GetPageSizeLog2(),
                           static_cast<u32>(upload_buffer_size), upload_buffer_mapping,
                           upload_source);
      ++upload_hoisting_counts_.copies;
      if (upload_hoisting_) {
        command_list.AddSegmentCopy(upload_range_start << GetPageSizeLog2(), upload_buffer,
                                    static_cast<UINT64>(upload_buffer_offset),
                                    static_cast<UINT64>(upload_buffer_size));
      } else {
        command_list.D3DCopyBufferRegion(buffer_, upload_range_start << GetPageSizeLog2(),
                                         upload_buffer, static_cast<UINT64>(upload_buffer_offset),
                                         static_cast<UINT64>(upload_buffer_size));
      }
      u32 upload_buffer_pages = static_cast<u32>(upload_buffer_size >> GetPageSizeLog2());
      upload_range_start += upload_buffer_pages;
      upload_range_length -= upload_buffer_pages;
    }
  }
  return true;
}

}  // namespace rex::gpu::d3d12
