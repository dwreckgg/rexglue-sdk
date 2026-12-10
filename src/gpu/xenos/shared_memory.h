/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include <rex/memory.h>
#include <rex/platform/lock_order.h>
#include <rex/guest.h>
#include <rex/types.h>
#include <rex/utility.h>
#include "gpu/xenos/xenos_export.h"

namespace rex::gpu {

/**
 * Manages memory for unconverted textures, resolve targets, vertex and index buffers that shaders
 * access by guest physical address, tracked per system page.
 */
class REX_GPU_XENOS_API SharedMemory : public rex::NonCopyable, public IPhysicalWriteListener {
 public:
  static constexpr u32 kBufferSizeLog2 = 29;
  static constexpr u32 kBufferSize = 1 << kBufferSizeLog2;

  virtual ~SharedMemory();
  /** Implementations call it from their ClearCache. */
  virtual void ClearCache();
  void SetSystemPageFlagsValidWithGPUDataWritten();
  void InvalidateAllPages();

  using GlobalWatchCallback = void (*)(void* context, u32 address_first, u32 address_last,
                                       bool invalidated_by_gpu);
  using GlobalWatchHandle = void*;
  /**
   * Registers a callback invoked when the GPU memory copy is invalidated by the CPU, or by the GPU
   * when triggered explicitly such as by a resolve. It fires for memory the GPU emulation did not
   * use, such as when the title changes the protection of a range containing the watched range.
   * The callback runs with the memory watch lock held.
   *
   * @param callback_context The context passed to the callback.
   */
  GlobalWatchHandle RegisterGlobalWatch(GlobalWatchCallback callback, void* callback_context);
  void UnregisterGlobalWatch(GlobalWatchHandle handle);
  using WatchCallback = void (*)(void* context, void* data, u64 argument, bool invalidated_by_gpu);
  using WatchHandle = void*;
  /**
   * Registers a callback invoked when the range is invalidated in the GPU memory copy, firing in
   * the same cases as RegisterGlobalWatch. The callback runs with the memory watch lock held and
   * must not watch or unwatch ranges. The watch is cancelled after the callback and the handle
   * becomes invalid.
   *
   * @param lock The lock from AcquireLock, held by the caller.
   * @param callback The callback to invoke.
   * @param callback_context The subsystem pointer, for example the texture cache.
   * @param callback_data The object, for example a texture.
   * @param callback_argument Subsystem or object specific data.
   */
  WatchHandle WatchMemoryRange(const ScopeGuard& lock, u32 start, u32 length,
                               WatchCallback callback, void* callback_context, void* callback_data,
                               u64 callback_argument);

  /**
   * Takes the memory watch lock that guards page validity, watches and the texture state that
   * watch callbacks update.
   */
  ScopeGuard AcquireLock() const { return write_watch_.LockWriteWatches(); }
  /**
   * Removes a watch while the caller holds the lock. A watch fires and is removed under the same
   * lock, so a caller that reads its handle under the lock never removes a fired watch again.
   *
   * @param lock The lock from AcquireLock, held by the caller.
   * @param handle The watch to remove, not yet fired.
   */
  void UnwatchMemoryRange(const ScopeGuard& lock, WatchHandle handle);

  /**
   * Uploads new data for ranges that changed and makes the host GPU memory backing them resident.
   *
   * @param ranges The ranges as start and length pairs.
   * @param uploaded_pages Optional out-param receiving the number of pages handed to UploadRanges
   *                       by this call (0 when every page was valid already, and on early returns).
   */
  bool RequestRanges(const std::pair<u32, u32>* ranges, size_t count,
                     u32* uploaded_pages = nullptr);
  bool RequestRange(u32 start, u32 length, u32* uploaded_pages = nullptr);
  /**
   * RequestRanges for data that is converted once and kept until its watch fires, such as a texture.
   * The frame end refresh of soft watched pages does not reach such a copy, so the pages get hard
   * watches.
   */
  bool RequestRangesForConversion(const std::pair<u32, u32>* ranges, size_t count);

  /**
   * Submit snapshot (include/rex/gpu/submit_snapshot.h, gpu.xenos.gpu_submit_snapshot): the GPU
   * thread's frame boundary, at each executed swap packet (CommandProcessor::
   * OnSubmitSnapshotFrameBoundary). swap_ordinal = the packet's VdSwap ordinal (0: none); on =
   * gpu_submit_snapshot read now (the latch for the frame). Holds the write-watch lock through the
   * whole call; returns before the lock when `on` is off and the latch is off already. GPU thread
   * only.
   */
  void SubmitSnapshotFrameBoundary(u32 swap_ordinal, bool on);

  /**
   * Submit snapshot at a cache clear (after ClearCache, GPU thread): invalidates every page of a
   * learned range (a superset of the pages kept this frame) that is not GPU-written, then calls
   * State::Reset.
   */
  void ResetSubmitSnapshot();

  /**
   * Uploads in one batch the invalid pages that draws requested two frames ago, reducing per-draw
   * upload barriers and copies. Must be called on the command processor thread at frame end.
   *
   * @return Number of pages uploaded.
   */
  u32 PrefetchFrameUploads(bool enabled);

  /** Telemetry counters (safe to read from any thread). */
  u64 GetUploadCalls() const { return upload_calls_.load(std::memory_order_relaxed); }
  u64 GetUploadBytes() const { return upload_bytes_.load(std::memory_order_relaxed); }
  u64 GetPrefetchPages() const { return prefetch_pages_.load(std::memory_order_relaxed); }

  /**
   * Marks the range as modified by the CPU and invalidates GPU written pages inside it. Unless
   * exact_range is true, the range widens to the nearest GPU written pages, at most 256 KB. Called
   * with the memory watch lock held.
   *
   * @param exact_range True to invalidate only the pages in the range.
   * @return The invalidated range as start address and length.
   */
  PhysicalRange OnPhysicalWrite(PhysicalRange range, bool exact_range) override;

  /**
   * Marks the range as containing GPU generated data such as resolves. It triggers modification
   * callbacks, makes the range valid so pages are not copied from main memory until the CPU
   * modifies them, and protects it. RequestRange must run before the GPU writes, so the CPU data is
   * loaded into the parts of touched pages that the writes leave intact.
   */
  void RangeWrittenByGPU(u32 start, u32 length);

  /**
   * Returns true when every page of the range holds the current guest data, uploaded or written by
   * the GPU and not invalidated by the CPU since.
   *
   * @param lock The lock from AcquireLock, held by the caller.
   * @param start The first byte of the range.
   * @param length The range length in bytes.
   * @return True when no page of the range is invalid.
   */
  bool IsRangeValid(const ScopeGuard& lock, u32 start, u32 length) const;

 protected:
  SharedMemory(IPhysicalMemory& memory, IPhysicalWriteWatch& watch);
  /** Implementations call it from their initialization. */
  void InitializeCommon();
  void InitializeSparseHostGPUMemory(u32 granularity_log2);
  /** Runs last in implementation shutdown and in the destructor. */
  void ShutdownCommon();

  /** Sparse allocations are 4 MB. */
  static constexpr u32 kHostGPUMemoryOptimalSparseAllocationLog2 = 22;
  static_assert(kHostGPUMemoryOptimalSparseAllocationLog2 <= kBufferSizeLog2);

  IPhysicalMemory& GetMemory() const { return physical_memory_; }

  u32 GetPageSizeLog2() const { return page_size_log2_; }

  u32 GetHostGPUMemorySparseGranularityLog2() const {
    return host_gpu_memory_sparse_granularity_log2_;
  }

  /**
   * Allocates a range of sparse host GPU memory. Allocations in the host buffer are aligned the
   * same way as in guest physical memory. A 64 KB allocation can represent 0-64 KB, 64-128 KB and
   * 128-192 KB of guest memory, but not 16-80 KB.
   *
   * @param offset_allocations The offset of the range in allocations.
   * @param length_allocations The length of the range in allocations.
   */
  virtual bool AllocateSparseHostGPUMemoryRange(u32 offset_allocations, u32 length_allocations);

  /**
   * Marks the memory range as updated and protects it.
   *
   * @param written_by_gpu True when the range holds GPU written data.
   */
  void MarkRangeValid(u32 start, u32 length, bool written_by_gpu);

  /**
   * Watch ahead: protecting a page is a system call, and a frame uploads many short page runs of
   * the same few blocks. With it on, an upload also watches the pages of the 64-page blocks it
   * touches that were uploaded two frames ago (titles alternate between two buffers) and are not
   * valid yet, so that their own uploads find them watched. A watch set before the upload is always
   * safe: a write in between only clears it. The data is still copied at each page's own request.
   * GPU thread only.
   */
  void SetWatchAhead(bool enabled);
  /** At each frame end, when watch ahead is on. GPU thread only. */
  void EndWatchAheadFrame();

  /**
   * Soft watch: lets uploaded pages that the title itself toggles between read only and writable be
   * watched without a host protection call (IPhysicalWriteWatch::WatchPhysicalWritesSoft). The
   * title's protection change invalidates them as before. For a write without one there is
   * EndSoftWatchFrame. Pages written by the GPU and those of RequestRangesForConversion always have
   * hard watches. GPU thread only.
   */
  void SetSoftWatch(bool enabled);
  /**
   * At each frame end, when soft watch is on: soft watched pages become invalid, so a draw of the
   * next frame copies them again. That is the refresh that every page got before it was limited to
   * the 16 MB blocks with a write, for exactly the pages whose writes may go unseen. A page that the
   * title left alone for kSoftWatchFrames to twice as many frames gets a hard watch. GPU thread
   * only.
   */
  void EndSoftWatchFrame();
  static constexpr u32 kSoftWatchFrames = 8;

  /**
   * Uploads a range of host pages, only when the sparse host GPU memory allocation succeeded. The
   * ranges are page granular and sorted by address.
   *
   * @param upload_page_ranges The page ranges as start and count pairs.
   */
  virtual bool UploadRanges(const std::vector<std::pair<u32, u32>>& upload_page_ranges) = 0;

  /**
   * Submit snapshot: dest holds guest bytes [start_bytes, start_bytes + size_bytes) just copied
   * from guest memory (`live`, the memcpy's source) into an upload buffer; overwrites the bytes of
   * learned ranges with the current frame's VdSwap copy (a no-op unless the frame is latched on
   * and has a copy). dest is only written (an upload mapping is write-combined or uncached); the
   * copy is compared with live. Call in UploadRanges right after each memcpy, without the watch
   * lock held. GPU thread only.
   */
  void SpliceSubmitSnapshot(u32 start_bytes, u32 size_bytes, u8* dest, const u8* live);

 private:
  IPhysicalMemory& physical_memory_;
  IPhysicalWriteWatch& write_watch_;

  /** Log2 of the system page size, the invalidation granularity. */
  u32 page_size_log2_;

  bool AllocateHostGPUMemory(u32 start, u32 length);

  /**
   * Finds the pages of sorted, merged ranges that are not valid, and uploads them.
   *
   * @param merged The ranges as start and length pairs, in bounds, sorted and not overlapping.
   * @param merged_count The number of ranges.
   * @param request_count The number of ranges that were requested, for the profile plot.
   * @return Whether the upload succeeded.
   */
  bool UploadMergedRanges(const std::pair<u32, u32>* merged, size_t merged_count,
                          size_t request_count, u32* uploaded_pages = nullptr);
  u32 host_gpu_memory_sparse_granularity_log2_ = UINT32_MAX;
  std::vector<u64> host_gpu_memory_sparse_allocated_;
  u32 host_gpu_memory_sparse_allocations_ = 0;
  u32 host_gpu_memory_sparse_used_bytes_ = 0;

  ScopeGuard write_listener_;
  bool write_listener_registered_ = false;

  /**
   * Reads the page flags without the lock. Other threads only ever clear them, before the write
   * they announce, so a title write that happens before this call is seen.
   */
  bool AreRangesValidUnlocked(const std::pair<u32, u32>* ranges, size_t count) const;

  bool watch_ahead_ = false;
  /** Pages uploaded for requests in this frame, the frame before and two frames ago. */
  std::array<std::vector<u64>, 3> uploaded_pages_;
  /** Scratch of MarkRangeValid. */
  std::vector<PhysicalRange> watch_ranges_;

  bool soft_watch_ = false;
  bool hard_watch_only_ = false;
  u32 soft_watch_frames_ = 0;
  /** Scratch of MarkRangeValid and EndSoftWatchFrame. */
  std::vector<PhysicalRange> soft_ranges_;
  /** Sets or clears the soft watch bits of soft_ranges_ or watch_ranges_. */
  void NoteSoftWatches();
  void ForgetSoftWatches();

  /** Scratch of RequestRanges. */
  std::vector<std::pair<u32, u32>> merged_ranges_;

  /** Ranges to upload, generated by RequestRanges. */
  std::vector<std::pair<u32, u32>> upload_ranges_;

  /** Rolling 3-frame history of requested pages for PrefetchFrameUploads. GPU thread only. */
  void NoteRequested(u32 start, u32 length);
  std::array<std::vector<u64>, 3> upload_history_;
  bool upload_prefetch_recording_ = false;

  /** Submit snapshot (GPU thread): frames latched on since start, and prefetch minus learned. */
  u64 submit_snapshot_frames_on_ = 0;
  std::vector<std::pair<u32, u32>> submit_snapshot_scratch_;
  /** Call with the write-watch lock held: any page of [start, start + length) is GPU-written. */
  bool AnyPageGpuWrittenLocked(u32 start, u32 length) const;
  /**
   * Call with the write-watch lock held: invalidates (as a CPU write, exact) only the pages of
   * [start, start + length) whose GPU-written bit is clear; GPU-written pages keep their data and
   * are counted via State::NoteKeptGpuWritten.
   */
  void InvalidateSubmitSnapshotPagesLocked(u32 start, u32 length);
  static void SubmitSnapshotInvalidateThunk(void* context, u32 start_bytes, u32 length_bytes);
  static bool SubmitSnapshotGpuWrittenThunk(void* context, u32 address, u32 size);

  std::atomic<u64> upload_calls_{0};
  std::atomic<u64> upload_bytes_{0};
  std::atomic<u64> prefetch_pages_{0};

  // Members below are guarded by the memory watch lock.

  /** Pages whose buffer contents are in sync with guest memory. */
  std::vector<u64> system_page_flags_valid_;
  std::vector<u64> system_page_flags_valid_and_gpu_written_;
  u32 num_system_page_flags_ = 0;
  /** Bitmask of 64-word (16 MB on 4 KB pages) blocks touched by GPU writes or CPU write watches. */
  u32 dirty_blocks_ = 0;
  /**
   * Pages with a soft watch, those set in the last kSoftWatchFrames frames and the older ones. A bit
   * may stay behind when the title writes the page at that moment, which only costs an upload.
   */
  std::array<std::vector<u64>, 2> soft_pages_;

  struct GlobalWatch {
    GlobalWatchCallback callback;
    void* callback_context;
  };
  std::vector<std::unique_ptr<GlobalWatch>> global_watches_;
  struct WatchNode;
  struct WatchRange {
    union {
      struct {
        WatchCallback callback;
        void* callback_context;
        void* callback_data;
        u64 callback_argument;
        WatchNode* node_first;
        u32 page_first;
        u32 page_last;
      };
      WatchRange* next_free;
    };
  };
  /**
   * Node for faster checking of watches when pages are written. All 512 MB are split into equally
   * sized buckets, then ranges are checked linearly.
   */
  struct WatchNode {
    union {
      struct {
        WatchRange* range;
        /** Link to another node of this watched range in the next bucket. */
        WatchNode* range_node_next;
        /** Links to nodes of other watched ranges in the bucket. */
        WatchNode* bucket_node_previous;
        WatchNode* bucket_node_next;
      };
      WatchNode* next_free;
    };
  };
  static constexpr u32 kWatchBucketSizeLog2 = 22;
  static constexpr u32 kWatchBucketCount = 1 << (kBufferSizeLog2 - kWatchBucketSizeLog2);
  WatchNode* watch_buckets_[kWatchBucketCount] = {};
  /** Pool sizes for WatchRanges and WatchNodes. */
  static constexpr u32 kWatchRangePoolSize = 8192;
  static constexpr u32 kWatchNodePoolSize = 8192;
  std::vector<std::unique_ptr<WatchRange[]>> watch_range_pools_;
  std::vector<std::unique_ptr<WatchNode[]>> watch_node_pools_;
  u32 watch_range_current_pool_allocated_ = 0;
  u32 watch_node_current_pool_allocated_ = 0;
  WatchRange* watch_range_first_free_ = nullptr;
  WatchNode* watch_node_first_free_ = nullptr;
  /** Triggers the global and per range watches, removing the triggered range watches. */
  void FireWatches(u32 page_first, u32 page_last, bool invalidated_by_gpu);
  void FireWatchesLocked(u32 page_first, u32 page_last, bool invalidated_by_gpu);
  /** Unlinks and frees the range and its nodes. Requires the lock from AcquireLock. */
  void UnlinkWatchRange(WatchRange* range);
};

}  // namespace rex::gpu
