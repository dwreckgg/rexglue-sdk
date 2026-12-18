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
#include <atomic>
#include <bit>
#include <cstring>
#include <memory>
#include <span>
#include <utility>

#include <rex/assert.h>
#include <rex/bit.h>
#include <rex/platform/perf.h>
#include <rex/gpu/submit_snapshot.h>
#include <rex/logging/log_category.h>
#include "gpu/xenos/shared_memory.h"
#include <rex/math.h>
#include <rex/memory.h>

namespace rex::gpu {

namespace {

void SetPageBits(std::vector<u64>& bits, u32 first, u32 last) {
  for (u32 w = first >> 6; w <= last >> 6; ++w) {
    const u32 lo = (w == (first >> 6)) ? (first & 63) : 0;
    const u32 hi = (w == (last >> 6)) ? (last & 63) : 63;
    bits[w] |= (~static_cast<u64>(0) >> (63 - (hi - lo))) << lo;
  }
}

}  // namespace

SharedMemory::SharedMemory(IPhysicalMemory& memory, IPhysicalWriteWatch& watch)
    : physical_memory_(memory), write_watch_(watch) {
  page_size_log2_ = rex::log2_ceil(static_cast<u32>(rex::memory::GetPageSize()));
}

SharedMemory::~SharedMemory() {
  log::NoThrow(log::gpu, [this] { ShutdownCommon(); });
}

void SharedMemory::InitializeCommon() {
  num_system_page_flags_ = ((kBufferSize >> page_size_log2_) + 63) / 64;
  system_page_flags_valid_.assign(num_system_page_flags_, 0);
  system_page_flags_valid_and_gpu_written_.assign(num_system_page_flags_, 0);
  dirty_blocks_ = 0;

  write_listener_ = write_watch_.AddWriteListener(*this);
  write_listener_registered_ = true;
}

void SharedMemory::InitializeSparseHostGPUMemory(u32 granularity_log2) {
  REX_ASSERT(granularity_log2 <= kBufferSizeLog2);
  REX_ASSERT(host_gpu_memory_sparse_granularity_log2_ == UINT32_MAX);
  host_gpu_memory_sparse_granularity_log2_ = granularity_log2;
  host_gpu_memory_sparse_allocated_.resize(
      static_cast<size_t>(1) << (std::max(kBufferSizeLog2 - granularity_log2, static_cast<u32>(6)) -
                                 6));
}

void SharedMemory::ShutdownCommon() {
  FireWatches(0, (kBufferSize - 1) >> page_size_log2_, false);
  REX_ASSERT(global_watches_.empty());
  // No watches remain, so guest threads cannot reach the pools without the lock.
  watch_node_first_free_ = nullptr;
  watch_node_current_pool_allocated_ = 0;
  watch_node_pools_.clear();
  watch_range_first_free_ = nullptr;
  watch_range_current_pool_allocated_ = 0;
  watch_range_pools_.clear();

  if (write_listener_registered_) {
    write_listener_ = ScopeGuard();
    write_listener_registered_ = false;
  }

  if (host_gpu_memory_sparse_used_bytes_) {
    host_gpu_memory_sparse_used_bytes_ = 0;
    REX_PROFILE_PLOT("gpu/shared_memory/host_gpu_memory_sparse_used_mb", 0);
  }
  if (host_gpu_memory_sparse_allocations_) {
    host_gpu_memory_sparse_allocations_ = 0;
    REX_PROFILE_PLOT("gpu/shared_memory/host_gpu_memory_sparse_allocations", 0);
  }
  host_gpu_memory_sparse_allocated_.clear();
  host_gpu_memory_sparse_allocated_.shrink_to_fit();
  host_gpu_memory_sparse_granularity_log2_ = UINT32_MAX;

  system_page_flags_valid_.clear();
  system_page_flags_valid_.shrink_to_fit();
  system_page_flags_valid_and_gpu_written_.clear();
  system_page_flags_valid_and_gpu_written_.shrink_to_fit();
  for (auto& history : upload_history_) {
    history.clear();
    history.shrink_to_fit();
  }
  upload_prefetch_recording_ = false;
  submit_snapshot_scratch_.clear();
  submit_snapshot_scratch_.shrink_to_fit();
  soft_watch_ = false;
  for (std::vector<u64>& pages : soft_pages_) {
    pages.clear();
  }
  num_system_page_flags_ = 0;
  dirty_blocks_ = 0;
}

void SharedMemory::InvalidateAllPages() {
  auto lock = AcquireLock();

  std::fill(system_page_flags_valid_.begin(), system_page_flags_valid_.end(), static_cast<u64>(0));
  std::fill(system_page_flags_valid_and_gpu_written_.begin(),
            system_page_flags_valid_and_gpu_written_.end(), static_cast<u64>(0));
  dirty_blocks_ = 0;
}

void SharedMemory::SetSystemPageFlagsValidWithGPUDataWritten() {
  auto lock = AcquireLock();

  u32 dirty_mask = dirty_blocks_;
  if (dirty_mask == 0) {
    return;
  }
  dirty_blocks_ = 0;

  if (std::popcount(dirty_mask) > 16 || num_system_page_flags_ > 32 * 64) {
    system_page_flags_valid_ = system_page_flags_valid_and_gpu_written_;
    return;
  }

  while (dirty_mask) {
    const u32 block_index = static_cast<u32>(std::countr_zero(dirty_mask));
    dirty_mask &= ~(u32{1} << block_index);
    const u32 entry_offset = block_index * 64;
    if (entry_offset >= num_system_page_flags_) {
      continue;
    }
    const u32 entry_count = std::min(u32{64}, num_system_page_flags_ - entry_offset);
    std::memcpy(system_page_flags_valid_.data() + entry_offset,
                system_page_flags_valid_and_gpu_written_.data() + entry_offset,
                entry_count * sizeof(u64));
  }
}

void SharedMemory::ClearCache() {
  // GPU written data is kept, so the watches fire as GPU invalidations.
  FireWatches(0, (kBufferSize - 1) >> page_size_log2_, true);
  // No watches remain, so guest threads cannot reach the pools without the lock.
  watch_node_first_free_ = nullptr;
  watch_node_current_pool_allocated_ = 0;
  watch_node_pools_.clear();
  watch_range_first_free_ = nullptr;
  watch_range_current_pool_allocated_ = 0;
  watch_range_pools_.clear();
  {
    auto lock = AcquireLock();
    system_page_flags_valid_ = system_page_flags_valid_and_gpu_written_;
    dirty_blocks_ = 0;
  }
}

SharedMemory::GlobalWatchHandle SharedMemory::RegisterGlobalWatch(GlobalWatchCallback callback,
                                                                  void* callback_context) {
  auto watch = std::make_unique<GlobalWatch>();
  watch->callback = callback;
  watch->callback_context = callback_context;
  GlobalWatch* raw = watch.get();

  auto lock = AcquireLock();
  global_watches_.push_back(std::move(watch));

  return reinterpret_cast<GlobalWatchHandle>(raw);
}

void SharedMemory::UnregisterGlobalWatch(GlobalWatchHandle handle) {
  auto watch = reinterpret_cast<GlobalWatch*>(handle);
  std::unique_ptr<GlobalWatch> removed;
  {
    auto lock = AcquireLock();
    auto it = std::find_if(
        global_watches_.begin(), global_watches_.end(),
        [watch](const std::unique_ptr<GlobalWatch>& entry) { return entry.get() == watch; });
    REX_ASSERT(!(it == global_watches_.end()));
    if (it != global_watches_.end()) {
      removed = std::move(*it);
      global_watches_.erase(it);
    }
  }
}

SharedMemory::WatchHandle SharedMemory::WatchMemoryRange(const ScopeGuard&, u32 start, u32 length,
                                                         WatchCallback callback,
                                                         void* callback_context,
                                                         void* callback_data,
                                                         u64 callback_argument) {
  if (length == 0 || start >= kBufferSize) {
    return nullptr;
  }
  length = std::min(length, kBufferSize - start);
  u32 watch_page_first = start >> page_size_log2_;
  u32 watch_page_last = (start + length - 1) >> page_size_log2_;
  u32 bucket_first = watch_page_first << page_size_log2_ >> kWatchBucketSizeLog2;
  u32 bucket_last = watch_page_last << page_size_log2_ >> kWatchBucketSizeLog2;

  WatchRange* range = watch_range_first_free_;
  if (range != nullptr) {
    watch_range_first_free_ = range->next_free;
  } else {
    if (watch_range_pools_.empty() || watch_range_current_pool_allocated_ >= kWatchRangePoolSize) {
      watch_range_pools_.push_back(
          std::make_unique_for_overwrite<WatchRange[]>(kWatchRangePoolSize));
      watch_range_current_pool_allocated_ = 0;
    }
    range = &(watch_range_pools_.back()[watch_range_current_pool_allocated_++]);
  }
  range->callback = callback;
  range->callback_context = callback_context;
  range->callback_data = callback_data;
  range->callback_argument = callback_argument;
  range->page_first = watch_page_first;
  range->page_last = watch_page_last;

  WatchNode* node_previous = nullptr;
  for (u32 i = bucket_first; i <= bucket_last; ++i) {
    WatchNode* node = watch_node_first_free_;
    if (node != nullptr) {
      watch_node_first_free_ = node->next_free;
    } else {
      if (watch_node_pools_.empty() || watch_node_current_pool_allocated_ >= kWatchNodePoolSize) {
        watch_node_pools_.push_back(
            std::make_unique_for_overwrite<WatchNode[]>(kWatchNodePoolSize));
        watch_node_current_pool_allocated_ = 0;
      }
      node = &(watch_node_pools_.back()[watch_node_current_pool_allocated_++]);
    }
    node->range = range;
    node->range_node_next = nullptr;
    if (node_previous != nullptr) {
      node_previous->range_node_next = node;
    } else {
      range->node_first = node;
    }
    node_previous = node;
    node->bucket_node_previous = nullptr;
    node->bucket_node_next = watch_buckets_[i];
    if (watch_buckets_[i] != nullptr) {
      watch_buckets_[i]->bucket_node_previous = node;
    }
    watch_buckets_[i] = node;
  }

  return reinterpret_cast<WatchHandle>(range);
}

void SharedMemory::UnwatchMemoryRange(const ScopeGuard&, WatchHandle handle) {
  UnlinkWatchRange(reinterpret_cast<WatchRange*>(handle));
}

void SharedMemory::FireWatches(u32 page_first, u32 page_last, bool invalidated_by_gpu) {
  auto lock = AcquireLock();
  FireWatchesLocked(page_first, page_last, invalidated_by_gpu);
}

void SharedMemory::FireWatchesLocked(u32 page_first, u32 page_last, bool invalidated_by_gpu) {
  u32 address_first = page_first << page_size_log2_;
  u32 address_last = (page_last << page_size_log2_) + ((1 << page_size_log2_) - 1);
  u32 bucket_first = address_first >> kWatchBucketSizeLog2;
  u32 bucket_last = address_last >> kWatchBucketSizeLog2;

  for (const auto& global_watch : global_watches_) {
    global_watch->callback(global_watch->callback_context, address_first, address_last,
                           invalidated_by_gpu);
  }

  for (u32 i = bucket_first; i <= bucket_last; ++i) {
    WatchNode* node = watch_buckets_[i];
    while (node != nullptr) {
      WatchRange* range = node->range;
      // Fetch the next node first, since the callback breaks the links.
      node = node->bucket_node_next;
      if (page_first <= range->page_last && page_last >= range->page_first) {
        range->callback(range->callback_context, range->callback_data, range->callback_argument,
                        invalidated_by_gpu);
        UnlinkWatchRange(range);
      }
    }
  }
}

void SharedMemory::RangeWrittenByGPU(u32 start, u32 length) {
  if (length == 0 || start >= kBufferSize) {
    return;
  }
  length = std::min(length, kBufferSize - start);
  u32 end = start + length - 1;
  u32 page_first = start >> page_size_log2_;
  u32 page_last = end >> page_size_log2_;

  FireWatches(page_first, page_last, true);

  MarkRangeValid(start, length, true);
}

bool SharedMemory::IsRangeValid(const ScopeGuard&, u32 start, u32 length) const {
  if (length == 0 || start >= kBufferSize) {
    return true;
  }
  length = std::min(length, kBufferSize - start);
  u32 page_first = start >> page_size_log2_;
  u32 page_last = (start + length - 1) >> page_size_log2_;
  u32 block_first = page_first >> 6;
  u32 block_last = page_last >> 6;
  for (u32 i = block_first; i <= block_last; ++i) {
    u64 range_bits = UINT64_MAX;
    if (i == block_first) {
      range_bits &= ~((static_cast<u64>(1) << (page_first & 63)) - 1);
    }
    if (i == block_last && (page_last & 63) != 63) {
      range_bits &= (static_cast<u64>(1) << ((page_last & 63) + 1)) - 1;
    }
    if ((system_page_flags_valid_[i] & range_bits) != range_bits) {
      return false;
    }
  }
  return true;
}

bool SharedMemory::AllocateSparseHostGPUMemoryRange([[maybe_unused]] u32 offset_allocations,
                                                    [[maybe_unused]] u32 length_allocations) {
  REX_ASSERT_ALWAYS(
      "Sparse host GPU memory allocation has been initialized, but the "
      "implementation doesn't provide AllocateSparseHostGPUMemoryRange");
  return false;
}

void SharedMemory::SetWatchAhead(bool enabled) {
  watch_ahead_ = enabled;
  for (std::vector<u64>& pages : uploaded_pages_) {
    pages.assign(enabled ? num_system_page_flags_ : 0, 0);
  }
}

void SharedMemory::EndWatchAheadFrame() {
  if (!watch_ahead_) {
    return;
  }
  uploaded_pages_[2].swap(uploaded_pages_[1]);
  uploaded_pages_[1].swap(uploaded_pages_[0]);
  std::ranges::fill(uploaded_pages_[0], u64{0});
}

void SharedMemory::SetSoftWatch(bool enabled) {
  soft_watch_ = enabled;
  soft_watch_frames_ = 0;
  auto lock = AcquireLock();
  for (std::vector<u64>& pages : soft_pages_) {
    pages.assign(enabled ? num_system_page_flags_ : 0, 0);
  }
}

void SharedMemory::NoteSoftWatches() {
  if (soft_ranges_.empty()) {
    return;
  }
  auto lock = AcquireLock();
  for (const PhysicalRange& range : soft_ranges_) {
    const u32 page_last = (range.address + range.length - 1) >> page_size_log2_;
    for (u32 page = range.address >> page_size_log2_; page <= page_last; ++page) {
      const u32 word = page >> 6;
      const u64 bit = u64{1} << (page & 63);
      if ((soft_pages_[0][word] | soft_pages_[1][word]) & bit) {
        continue;
      }
      soft_pages_[0][word] |= bit;
      // The block joins the frame end refresh of its other pages, as after a write.
      dirty_blocks_ |= (word >> 6) < 32 ? u32{1} << (word >> 6) : UINT32_MAX;
    }
  }
}

void SharedMemory::ForgetSoftWatches() {
  auto lock = AcquireLock();
  for (const PhysicalRange& range : watch_ranges_) {
    const u32 page_last = (range.address + range.length - 1) >> page_size_log2_;
    for (u32 page = range.address >> page_size_log2_; page <= page_last; ++page) {
      soft_pages_[0][page >> 6] &= ~(u64{1} << (page & 63));
      soft_pages_[1][page >> 6] &= ~(u64{1} << (page & 63));
    }
  }
}

void SharedMemory::EndSoftWatchFrame() {
  if (!soft_watch_) {
    return;
  }
  const bool age = ++soft_watch_frames_ % kSoftWatchFrames == 0;
  watch_ranges_.clear();
  {
    auto lock = AcquireLock();
    for (u32 i = 0; i < num_system_page_flags_; ++i) {
      const u64 soft = soft_pages_[0][i] | soft_pages_[1][i];
      if (!soft) {
        continue;
      }
      // Atomic for AreRangesValidUnlocked, as in OnPhysicalWrite.
      std::atomic_ref(system_page_flags_valid_[i])
          .store(system_page_flags_valid_[i] &
                     ~(soft & ~system_page_flags_valid_and_gpu_written_[i]),
                 std::memory_order_relaxed);
      for (u64 old = age ? soft_pages_[1][i] : 0; old; old &= old - 1) {
        const u32 address =
            ((i << 6) + static_cast<u32>(std::countr_zero(old))) << page_size_log2_;
        if (!watch_ranges_.empty() &&
            watch_ranges_.back().address + watch_ranges_.back().length == address) {
          watch_ranges_.back().length += u32{1} << page_size_log2_;
        } else {
          watch_ranges_.push_back({address, u32{1} << page_size_log2_});
        }
      }
    }
    if (age) {
      soft_pages_[1].swap(soft_pages_[0]);
      std::ranges::fill(soft_pages_[0], u64{0});
    }
  }
  if (!watch_ranges_.empty() && write_listener_registered_) {
    write_watch_.WatchPhysicalWrites(std::span<const PhysicalRange>(watch_ranges_));
  }
}

void SharedMemory::MarkRangeValid(u32 start, u32 length, bool written_by_gpu) {
  if (length == 0 || start >= kBufferSize) {
    return;
  }
  length = std::min(length, kBufferSize - start);
  u32 last = start + length - 1;
  u32 valid_page_first = start >> page_size_log2_;
  u32 valid_page_last = last >> page_size_log2_;
  u32 valid_block_first = valid_page_first >> 6;
  u32 valid_block_last = valid_page_last >> 6;

  const bool watch_ahead = watch_ahead_ && !written_by_gpu;
  bool all_already_hard_watched = written_by_gpu && write_listener_registered_;
  watch_ranges_.clear();
  if (!watch_ahead) {
    watch_ranges_.push_back({valid_page_first << page_size_log2_,
                             (valid_page_last - valid_page_first + 1) << page_size_log2_});
  }

  {
    auto lock = AcquireLock();

    for (u32 i = valid_block_first; i <= valid_block_last; ++i) {
      u64 valid_bits = UINT64_MAX;
      if (i == valid_block_first) {
        valid_bits &= ~((static_cast<u64>(1) << (valid_page_first & 63)) - 1);
      }
      if (i == valid_block_last && (valid_page_last & 63) != 63) {
        valid_bits &= (static_cast<u64>(1) << ((valid_page_last & 63) + 1)) - 1;
      }
      const u64 old_valid = system_page_flags_valid_[i];
      const u64 old_gpu_written = system_page_flags_valid_and_gpu_written_[i];
      if (all_already_hard_watched) {
        const u64 soft_bits =
            soft_pages_[0].empty() ? u64{0} : ((soft_pages_[0][i] | soft_pages_[1][i]) & valid_bits);
        if (((old_valid & valid_bits) != valid_bits) ||
            ((old_gpu_written & valid_bits) != valid_bits) || soft_bits != 0) {
          all_already_hard_watched = false;
        }
      }
      if (written_by_gpu && !soft_pages_[0].empty()) {
        soft_pages_[0][i] &= ~valid_bits;
        soft_pages_[1][i] &= ~valid_bits;
      }
      system_page_flags_valid_[i] = old_valid | valid_bits;
      const u64 new_gpu_written =
          written_by_gpu ? (old_gpu_written | valid_bits) : (old_gpu_written & ~valid_bits);
      if (new_gpu_written != old_gpu_written) {
        system_page_flags_valid_and_gpu_written_[i] = new_gpu_written;
        if ((i >> 6) < 32) {
          dirty_blocks_ |= (u32{1} << (i >> 6));
        } else {
          dirty_blocks_ = UINT32_MAX;
        }
      }
      if (written_by_gpu && !upload_history_[0].empty()) {
        for (auto& history : upload_history_) {
          history[i] &= ~valid_bits;
        }
      }
      if (watch_ahead) {
        u64 watch_bits = valid_bits | (uploaded_pages_[2][i] & ~system_page_flags_valid_[i]);
        while (watch_bits) {
          const u32 bit = static_cast<u32>(std::countr_zero(watch_bits));
          const u32 run = static_cast<u32>(std::countr_one(watch_bits >> bit));
          watch_bits &= ~((UINT64_MAX >> (64 - run)) << bit);
          const u32 address = ((i << 6) + bit) << page_size_log2_;
          if (!watch_ranges_.empty() &&
              watch_ranges_.back().address + watch_ranges_.back().length == address) {
            watch_ranges_.back().length += run << page_size_log2_;
          } else {
            watch_ranges_.push_back({address, run << page_size_log2_});
          }
        }
      }
    }
  }

  if (!write_listener_registered_ || all_already_hard_watched) {
    return;
  }
  const std::span<const PhysicalRange> ranges(watch_ranges_);
  if (!soft_watch_) {
    write_watch_.WatchPhysicalWrites(ranges);
  } else if (written_by_gpu || hard_watch_only_) {
    // The frame end refresh keeps pages written by the GPU and does not reach converted data.
    write_watch_.WatchPhysicalWrites(ranges);
    if (!written_by_gpu) {
      ForgetSoftWatches();
    }
  } else {
    soft_ranges_.clear();
    write_watch_.WatchPhysicalWritesSoft(ranges, soft_ranges_);
    NoteSoftWatches();
  }
}

void SharedMemory::UnlinkWatchRange(WatchRange* range) {
  u32 bucket = range->page_first << page_size_log2_ >> kWatchBucketSizeLog2;
  WatchNode* node = range->node_first;
  while (node != nullptr) {
    WatchNode* node_next = node->range_node_next;
    if (node->bucket_node_previous != nullptr) {
      node->bucket_node_previous->bucket_node_next = node->bucket_node_next;
    } else {
      watch_buckets_[bucket] = node->bucket_node_next;
    }
    if (node->bucket_node_next != nullptr) {
      node->bucket_node_next->bucket_node_previous = node->bucket_node_previous;
    }
    node->next_free = watch_node_first_free_;
    watch_node_first_free_ = node;
    node = node_next;
    ++bucket;
  }
  range->next_free = watch_range_first_free_;
  watch_range_first_free_ = range;
}

bool SharedMemory::RequestRanges(const std::pair<u32, u32>* ranges, size_t count,
                                 u32* uploaded_pages) {
  if (uploaded_pages) {
    *uploaded_pages = 0;
  }
  if (ranges == nullptr || !count) {
    return true;
  }

  std::vector<std::pair<u32, u32>>& merged_ranges = merged_ranges_;
  merged_ranges.clear();
  for (size_t i = 0; i < count; ++i) {
    u32 start = ranges[i].first;
    u32 length = ranges[i].second;
    if (!length) {
      continue;
    }
    if (start > kBufferSize || (kBufferSize - start) < length) {
      return false;
    }
    merged_ranges.emplace_back(start, length);
  }
  if (merged_ranges.empty()) {
    return true;
  }

  REX_PROFILE_SCOPE("gpu");

  std::sort(
      merged_ranges.begin(), merged_ranges.end(),
      [](const std::pair<u32, u32>& a, const std::pair<u32, u32>& b) { return a.first < b.first; });
  size_t merged_write = 0;
  for (size_t i = 1; i < merged_ranges.size(); ++i) {
    std::pair<u32, u32>& range_previous = merged_ranges[merged_write];
    const std::pair<u32, u32>& range_current = merged_ranges[i];
    u64 previous_end =
        static_cast<u64>(range_previous.first) + static_cast<u64>(range_previous.second);
    u64 current_start = static_cast<u64>(range_current.first);
    if (current_start <= previous_end) {
      u64 current_end = current_start + static_cast<u64>(range_current.second);
      if (current_end > previous_end) {
        range_previous.second =
            static_cast<u32>(current_end - static_cast<u64>(range_previous.first));
      }
    } else {
      merged_ranges[++merged_write] = range_current;
    }
  }
  merged_ranges.resize(merged_write + 1);

  for (const std::pair<u32, u32>& range : merged_ranges) {
    if (!AllocateHostGPUMemory(range.first, range.second)) {
      return false;
    }
  }

  return UploadMergedRanges(merged_ranges.data(), merged_ranges.size(), count, uploaded_pages);
}

bool SharedMemory::RequestRangesForConversion(const std::pair<u32, u32>* ranges, size_t count) {
  if (!soft_watch_) {
    return RequestRanges(ranges, count);
  }
  // Pages that are valid already get no new watch below. Their soft watch ends before the request,
  // so that no write is missed between the copy and the hard watch.
  watch_ranges_.clear();
  {
    auto lock = AcquireLock();
    for (size_t i = 0; i < count; ++i) {
      if (!ranges[i].second || ranges[i].first >= kBufferSize) {
        continue;
      }
      const u32 last = std::min(ranges[i].second, kBufferSize - ranges[i].first) - 1;
      const u32 page_last = (ranges[i].first + last) >> page_size_log2_;
      for (u32 page = ranges[i].first >> page_size_log2_; page <= page_last; ++page) {
        if (((soft_pages_[0][page >> 6] | soft_pages_[1][page >> 6]) >> (page & 63)) & 1) {
          watch_ranges_.push_back({page << page_size_log2_, u32{1} << page_size_log2_});
        }
      }
    }
  }
  if (!watch_ranges_.empty() && write_listener_registered_) {
    // One call each: the ranges of a request are in no order.
    for (const PhysicalRange& range : watch_ranges_) {
      write_watch_.WatchPhysicalWrites(range);
    }
    // Clear soft-watch tracking and invalidate non-GPU-written pages now that the hard watch is
    // armed, so any plain CPU writes made while soft-watched are uploaded before conversion.
    auto lock = AcquireLock();
    for (const PhysicalRange& range : watch_ranges_) {
      const u32 page_last = (range.address + range.length - 1) >> page_size_log2_;
      for (u32 page = range.address >> page_size_log2_; page <= page_last; ++page) {
        const u32 word = page >> 6;
        const u64 bit = u64{1} << (page & 63);
        soft_pages_[0][word] &= ~bit;
        soft_pages_[1][word] &= ~bit;
        if (!(system_page_flags_valid_and_gpu_written_[word] & bit)) {
          std::atomic_ref(system_page_flags_valid_[word])
              .store(system_page_flags_valid_[word] & ~bit, std::memory_order_relaxed);
        }
      }
    }
  }
  hard_watch_only_ = true;
  const bool requested = RequestRanges(ranges, count);
  hard_watch_only_ = false;
  return requested;
}

bool SharedMemory::AreRangesValidUnlocked(const std::pair<u32, u32>* ranges, size_t count) const {
  for (size_t i = 0; i < count; ++i) {
    const u32 page_first = ranges[i].first >> page_size_log2_;
    const u32 page_last = (ranges[i].first + ranges[i].second - 1) >> page_size_log2_;
    const u32 block_first = page_first >> 6;
    const u32 block_last = page_last >> 6;
    for (u32 block = block_first; block <= block_last; ++block) {
      u64 inside = UINT64_MAX;
      if (block == block_first) {
        inside &= UINT64_MAX << (page_first & 63);
      }
      if (block == block_last) {
        inside &= UINT64_MAX >> (63 - (page_last & 63));
      }
      const u64 valid = std::atomic_ref(const_cast<u64&>(system_page_flags_valid_[block]))
                            .load(std::memory_order_relaxed);
      if ((valid & inside) != inside) {
        return false;
      }
    }
  }
  return true;
}

bool SharedMemory::UploadMergedRanges(const std::pair<u32, u32>* merged, size_t merged_count,
                                      [[maybe_unused]] size_t request_count, u32* uploaded_pages) {
  // Most requests need nothing, and the lock is shared with the title threads' write faults.
  if (!upload_prefetch_recording_ && AreRangesValidUnlocked(merged, merged_count)) {
    return true;
  }
  upload_ranges_.clear();
  auto append_upload_range = [this](u32 page_start, u32 page_count) {
    if (!page_count) {
      return;
    }
    if (!upload_ranges_.empty()) {
      std::pair<u32, u32>& last_upload_range = upload_ranges_.back();
      if (last_upload_range.first + last_upload_range.second == page_start) {
        last_upload_range.second += page_count;
        return;
      }
    }
    upload_ranges_.emplace_back(page_start, page_count);
  };
  {
    auto lock = AcquireLock();
    for (size_t merged_index = 0; merged_index < merged_count; ++merged_index) {
      const std::pair<u32, u32>& range = merged[merged_index];
      u32 page_first = range.first >> page_size_log2_;
      u32 page_last = (range.first + range.second - 1) >> page_size_log2_;
      u32 block_first = page_first >> 6;
      u32 block_last = page_last >> 6;
      u32 range_start = UINT32_MAX;
      const bool record_prefetch = upload_prefetch_recording_ && !upload_history_[0].empty();
      for (u32 i = block_first; i <= block_last; ++i) {
        u64 range_bits = UINT64_MAX;
        if (i == block_first) {
          range_bits &= ~((static_cast<u64>(1) << (page_first & 63)) - 1);
        }
        if (i == block_last && (page_last & 63) != 63) {
          range_bits &= (static_cast<u64>(1) << ((page_last & 63) + 1)) - 1;
        }
        if (record_prefetch) {
          // Only prefetch CPU-sourced ranges; GPU-written ranges (such as resolved frontbuffers)
          // are never uploaded from guest RAM and must not be prefetched after release.
          upload_history_[0][i] |= range_bits & ~system_page_flags_valid_and_gpu_written_[i];
        }
        u64 block_valid = system_page_flags_valid_[i] | ~range_bits;

        while (true) {
          u32 block_page;
          if (range_start == UINT32_MAX) {
            if (!rex::bit_scan_forward(~block_valid, &block_page)) {
              break;
            }
            range_start = (i << 6) + block_page;
          } else {
            u64 block_valid_from_start = block_valid;
            if (i == (range_start >> 6)) {
              block_valid_from_start &= ~((static_cast<u64>(1) << (range_start & 63)) - 1);
            }
            if (!rex::bit_scan_forward(block_valid_from_start, &block_page)) {
              break;
            }
            append_upload_range(range_start, (i << 6) + block_page - range_start);
            block_valid |= (static_cast<u64>(1) << block_page) - 1;
            range_start = UINT32_MAX;
          }
        }
      }
      if (range_start != UINT32_MAX) {
        append_upload_range(range_start, page_last + 1 - range_start);
      }
    }
  }

  REX_PROFILE_PLOT("gpu/shared_memory/request_ranges_count", static_cast<u32>(request_count));
  REX_PROFILE_PLOT("gpu/shared_memory/request_ranges_merged_count", static_cast<u32>(merged_count));
  REX_PROFILE_PLOT("gpu/shared_memory/request_ranges_upload_count",
                   static_cast<u32>(upload_ranges_.size()));

  if (upload_ranges_.empty()) {
    return true;
  }

  u64 pages = 0;
  for (const auto& range : upload_ranges_) {
    pages += range.second;
  }
  if (watch_ahead_) {
    for (const auto& [page_first, page_count] : upload_ranges_) {
      SetPageBits(uploaded_pages_[0], page_first, page_first + page_count - 1);
    }
  }
  if (uploaded_pages) {
    *uploaded_pages = static_cast<u32>(pages);
  }
  upload_calls_.fetch_add(1, std::memory_order_relaxed);
  upload_bytes_.fetch_add(pages << page_size_log2_, std::memory_order_relaxed);
  return UploadRanges(upload_ranges_);
}

u32 SharedMemory::PrefetchFrameUploads(bool enabled) {
  upload_prefetch_recording_ = enabled;
  if (!enabled) {
    return 0;
  }
  const size_t words = num_system_page_flags_;
  if (!words) {
    return 0;
  }
  if (upload_history_[0].size() != words) {
    for (auto& history : upload_history_) {
      history.assign(words, 0);
    }
    return 0;
  }
  upload_history_[2].swap(upload_history_[1]);
  upload_history_[1].swap(upload_history_[0]);
  std::fill(upload_history_[0].begin(), upload_history_[0].end(), 0);
  upload_ranges_.clear();
  {
    auto lock = AcquireLock();
    for (size_t i = 0; i < words; ++i) {
      u64 bits = upload_history_[2][i] & ~system_page_flags_valid_[i];
      while (bits) {
        const u32 bit = static_cast<u32>(std::countr_zero(bits));
        const u32 run = static_cast<u32>(std::countr_one(bits >> bit));
        const u32 page = static_cast<u32>(i) * 64 + bit;
        if (!upload_ranges_.empty() &&
            upload_ranges_.back().first + upload_ranges_.back().second == page) {
          upload_ranges_.back().second += run;
        } else {
          upload_ranges_.emplace_back(page, run);
        }
        bits &= run == 64 ? 0 : ~(((static_cast<u64>(1) << run) - 1) << bit);
      }
    }
  }
  // Submit snapshot (latched on): no page of a learned range is uploaded here; the next frame's
  // VdSwap copy does not exist yet, so such a page stays invalid and its draw-time upload splices
  // that copy in. Both lists are sorted by page and disjoint.
  submit_snapshot::State& snapshot = submit_snapshot::Global();
  if (snapshot.gpu_on() && !upload_ranges_.empty()) {
    const std::vector<std::pair<u32, u32>>& learned = snapshot.LearnedPageSpans(page_size_log2_);
    if (!learned.empty()) {
      submit_snapshot_scratch_.clear();
      size_t j = 0;
      for (const auto& [first, count] : upload_ranges_) {
        u32 lo = first;
        const u32 hi = first + count;
        while (j < learned.size() && learned[j].first + learned[j].second <= lo) {
          ++j;
        }
        for (size_t k = j; k < learned.size() && learned[k].first < hi && lo < hi; ++k) {
          if (learned[k].first > lo) {
            submit_snapshot_scratch_.emplace_back(lo, learned[k].first - lo);
          }
          lo = std::max(lo, learned[k].first + learned[k].second);
        }
        if (lo < hi) {
          submit_snapshot_scratch_.emplace_back(lo, hi - lo);
        }
      }
      upload_ranges_.swap(submit_snapshot_scratch_);
    }
  }
  if (upload_ranges_.empty()) {
    return 0;
  }
  // Ensure sparse host GPU memory is allocated before uploading.
  for (const auto& [first_page, page_count] : upload_ranges_) {
    if (!AllocateHostGPUMemory(first_page << page_size_log2_, page_count << page_size_log2_)) {
      return 0;
    }
  }
  u32 pages = 0;
  for (const auto& range : upload_ranges_) {
    pages += range.second;
  }
  upload_calls_.fetch_add(1, std::memory_order_relaxed);
  upload_bytes_.fetch_add(static_cast<u64>(pages) << page_size_log2_, std::memory_order_relaxed);
  if (!UploadRanges(upload_ranges_)) {
    return 0;
  }
  prefetch_pages_.fetch_add(pages, std::memory_order_relaxed);
  return pages;
}

bool SharedMemory::RequestRange(u32 start, u32 length, u32* uploaded_pages) {
  if (uploaded_pages) {
    *uploaded_pages = 0;
  }
  if (!length) {
    return true;
  }
  if (start > kBufferSize || (kBufferSize - start) < length) {
    return false;
  }

  REX_PROFILE_SCOPE("gpu");

  if (!AllocateHostGPUMemory(start, length)) {
    return false;
  }
  const std::pair<u32, u32> range(start, length);
  return UploadMergedRanges(&range, 1, 1, uploaded_pages);
}

bool SharedMemory::AnyPageGpuWrittenLocked(u32 start, u32 length) const {
  if (!length || start >= kBufferSize) {
    return false;
  }
  length = std::min(length, kBufferSize - start);
  const u32 page_first = start >> page_size_log2_;
  const u32 page_last = (start + (length - 1)) >> page_size_log2_;
  const size_t words = system_page_flags_valid_and_gpu_written_.size();
  for (u32 w = page_first >> 6; w <= page_last >> 6 && w < words; ++w) {
    const u32 lo = w == (page_first >> 6) ? (page_first & 63) : 0;
    const u32 hi = w == (page_last >> 6) ? (page_last & 63) : 63;
    const u64 mask = (~u64{0} >> (63 - (hi - lo))) << lo;
    if (system_page_flags_valid_and_gpu_written_[w] & mask) {
      return true;
    }
  }
  return false;
}

void SharedMemory::InvalidateSubmitSnapshotPagesLocked(u32 start, u32 length) {
  if (!length || start >= kBufferSize) {
    return;
  }
  length = std::min(length, kBufferSize - start);
  const u32 page_first = start >> page_size_log2_;
  const u32 page_last = (start + (length - 1)) >> page_size_log2_;
  // Review M2/N1: only pages whose GPU-written bit is clear go the way of a CPU write (exact
  // OnPhysicalWrite: clears valid bits, marks dirty_blocks_, fires watches under the already-held
  // write-watch lock); GPU-written pages keep their data and are counted (kept_gpu_written).
  const u32 skipped = submit_snapshot::ForEachClearPageRun(
      system_page_flags_valid_and_gpu_written_, page_first, page_last - page_first + 1,
      [](void* context, u32 run_first, u32 run_count) {
        auto* self = static_cast<SharedMemory*>(context);
        self->OnPhysicalWrite(
            {run_first << self->page_size_log2_, run_count << self->page_size_log2_}, true);
      },
      this);
  if (skipped) {
    submit_snapshot::Global().NoteKeptGpuWritten(skipped);
  }
}

void SharedMemory::SubmitSnapshotInvalidateThunk(void* context, u32 start_bytes, u32 length_bytes) {
  // Called inside GpuFrameBoundary for each kept span, under the write-watch lock held by
  // SubmitSnapshotFrameBoundary.
  static_cast<SharedMemory*>(context)->InvalidateSubmitSnapshotPagesLocked(start_bytes,
                                                                           length_bytes);
}

bool SharedMemory::SubmitSnapshotGpuWrittenThunk(void* context, u32 address, u32 size) {
  // Called inside GpuFrameBoundary, under the write-watch lock held by SubmitSnapshotFrameBoundary.
  return static_cast<const SharedMemory*>(context)->AnyPageGpuWrittenLocked(address, size);
}

void SharedMemory::SubmitSnapshotFrameBoundary(u32 swap_ordinal, bool on, bool discarded) {
  submit_snapshot::State& snapshot = submit_snapshot::Global();
  // Review M1 ("Off: ... no new lock"): off now and latched off already, the boundary changes
  // nothing, so return before acquiring the write-watch lock. The boundary that turns the latch
  // off still runs whole (gpu_on() is still true there).
  if (!on && !snapshot.gpu_on()) {
    return;
  }
  {
    // B2: one hold of the write-watch lock for the whole boundary. Lock order: write-watch lock,
    // then the helper's publish mutex (inside). The GPU thread never takes swap_mutex().
    auto lock = AcquireLock();
    if (discarded) {
      snapshot.GpuDiscardedFrameBoundary(swap_ordinal, on, SubmitSnapshotInvalidateThunk, this);
    } else {
      snapshot.GpuFrameBoundary(swap_ordinal, on, SubmitSnapshotInvalidateThunk, this,
                                SubmitSnapshotGpuWrittenThunk, this, page_size_log2_);
    }
  }
  if (!discarded && snapshot.gpu_on() && ++submit_snapshot_frames_on_ % 3600 == 0) {
    REXGPU_INFO("{}", snapshot.StatsLine());
    snapshot.ClearWindowRefusal();
  }
}

void SharedMemory::ResetSubmitSnapshot() {
  submit_snapshot::State& snapshot = submit_snapshot::Global();
  {
    // State::Reset drops the pages kept this frame without invalidating them, and ClearCache
    // leaves CPU pages valid when its refresh finds nothing dirty: invalidate every non-GPU-written
    // page of a learned range first (review M2, as at the boundary).
    auto lock = AcquireLock();
    for (const auto& [first, count] : snapshot.LearnedPageSpans(page_size_log2_)) {
      InvalidateSubmitSnapshotPagesLocked(first << page_size_log2_, count << page_size_log2_);
    }
  }
  snapshot.Reset();
}

void SharedMemory::SpliceSubmitSnapshot(u32 start_bytes, u32 size_bytes, u8* dest, const u8* live) {
  submit_snapshot::State& snapshot = submit_snapshot::Global();
  if (snapshot.gpu_on()) {
    snapshot.GpuSplice(start_bytes, size_bytes, dest, live, page_size_log2_);
  }
}

PhysicalRange SharedMemory::OnPhysicalWrite(PhysicalRange range, bool exact_range) {
  u32 physical_address_start = range.address;
  u32 length = range.length;
  if (length == 0 || physical_address_start >= kBufferSize) {
    return PhysicalRange{0, UINT32_MAX};
  }
  length = std::min(length, kBufferSize - physical_address_start);
  u32 physical_address_last = physical_address_start + (length - 1);

  u32 page_first = physical_address_start >> page_size_log2_;
  u32 page_last = physical_address_last >> page_size_log2_;
  u32 block_first = page_first >> 6;
  u32 block_last = page_last >> 6;

  if (!exact_range) {
    if (page_first & 63) {
      u64 gpu_written_start = system_page_flags_valid_and_gpu_written_[block_first];
      gpu_written_start &= (static_cast<u64>(1) << (page_first & 63)) - 1;
      page_first = (page_first & ~static_cast<u32>(63)) + (64 - rex::lzcnt(gpu_written_start));
    }
    if ((page_last & 63) != 63) {
      u64 gpu_written_end = system_page_flags_valid_and_gpu_written_[block_last];
      gpu_written_end &= ~((static_cast<u64>(1) << ((page_last & 63) + 1)) - 1);
      page_last = (page_last & ~static_cast<u32>(63)) +
                  (std::max(rex::tzcnt(gpu_written_end), static_cast<u8>(1)) - 1);
    }
  }

  for (u32 i = block_first; i <= block_last; ++i) {
    u64 invalidate_bits = UINT64_MAX;
    if (i == block_first) {
      invalidate_bits &= ~((static_cast<u64>(1) << (page_first & 63)) - 1);
    }
    if (i == block_last && (page_last & 63) != 63) {
      invalidate_bits &= (static_cast<u64>(1) << ((page_last & 63) + 1)) - 1;
    }
    // Atomic for AreRangesValidUnlocked. The lock is held, so only the store matters.
    std::atomic_ref(system_page_flags_valid_[i])
        .store(system_page_flags_valid_[i] & ~invalidate_bits, std::memory_order_relaxed);
    system_page_flags_valid_and_gpu_written_[i] &= ~invalidate_bits;
    if (!soft_pages_[0].empty()) {
      soft_pages_[0][i] &= ~invalidate_bits;
      soft_pages_[1][i] &= ~invalidate_bits;
    }
    if ((i >> 6) < 32) {
      dirty_blocks_ |= (u32{1} << (i >> 6));
    } else {
      dirty_blocks_ = UINT32_MAX;
    }
  }

  FireWatchesLocked(page_first, page_last, false);

  return PhysicalRange{page_first << page_size_log2_, (page_last - page_first + 1)
                                                          << page_size_log2_};
}

bool SharedMemory::AllocateHostGPUMemory(u32 start, u32 length) {
  if (host_gpu_memory_sparse_granularity_log2_ == UINT32_MAX) {
    return true;
  }
  if (!length) {
    return true;
  }
  if (start > kBufferSize || (kBufferSize - start) < length) {
    return false;
  }
  u32 page_first = start >> page_size_log2_;
  u32 page_last = (start + length - 1) >> page_size_log2_;
  u32 allocation_first = page_first << page_size_log2_ >> host_gpu_memory_sparse_granularity_log2_;
  u32 allocation_last = page_last << page_size_log2_ >> host_gpu_memory_sparse_granularity_log2_;
  while (true) {
    std::pair<size_t, size_t> allocation_range =
        rex::GetNextRangeUnset(host_gpu_memory_sparse_allocated_.data(), allocation_first,
                               allocation_last - allocation_first + 1);
    if (!allocation_range.second) {
      break;
    }
    if (!AllocateSparseHostGPUMemoryRange(static_cast<u32>(allocation_range.first),
                                          static_cast<u32>(allocation_range.second))) {
      return false;
    }
    rex::SetRange(host_gpu_memory_sparse_allocated_.data(), allocation_range.first,
                  allocation_range.second);
    ++host_gpu_memory_sparse_allocations_;
    REX_PROFILE_PLOT("gpu/shared_memory/host_gpu_memory_sparse_allocations",
                     host_gpu_memory_sparse_allocations_);
    host_gpu_memory_sparse_used_bytes_ += static_cast<u32>(allocation_range.second)
                                          << host_gpu_memory_sparse_granularity_log2_;
    REX_PROFILE_PLOT("gpu/shared_memory/host_gpu_memory_sparse_used_mb",
                     (host_gpu_memory_sparse_used_bytes_ + ((1 << 20) - 1)) >> 20);
    allocation_first = static_cast<u32>(allocation_range.first + allocation_range.second);
  }
  return true;
}

}  // namespace rex::gpu
