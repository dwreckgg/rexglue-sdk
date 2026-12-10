/**
 * @file        gpu/xenos/guest_shader_cache.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay
 * @license     BSD 3-Clause License - see LICENSE for details.
 */

#include "gpu/xenos/guest_shader_cache.h"

#include <algorithm>
#include <bit>

namespace rex::gpu {

GuestShaderCache::GuestShaderCache(SharedMemory& shared_memory, IPhysicalWriteWatch& write_watch)
    : shared_memory_(shared_memory),
      write_watch_(write_watch),
      page_writes_(std::make_unique<std::atomic<u32>[]>(kPageCount)) {
  watch_handle_ = shared_memory_.RegisterGlobalWatch(&WatchCallback, this);
}

GuestShaderCache::~GuestShaderCache() {
  shared_memory_.UnregisterGlobalWatch(watch_handle_);
}

bool GuestShaderCache::Prepare(Entry& entry, const Key& key) {
  ++stats_.loads;
  if (entry.key != key) {
    entry = {};
    if (!key.dword_count || key.dword_count > kMaxDwordCount ||
        key.address + (key.dword_count << 2) > kAddressMask + 1) {
      return false;
    }
    entry.key = key;
  } else if (entry.shader != nullptr) {
    ++stats_.invalidated;
    entry.shader = nullptr;
    entry.delay = entry.hits < kWorthwhileHits ? std::min(entry.delay * 2 + 1, kMaxDelay) : 0;
    entry.waited = 0;
    entry.hits = 0;
  }
  if (entry.waited < entry.delay) {
    ++entry.waited;
    ++stats_.delayed;
    return false;
  }

  const PhysicalRange range{key.address, key.dword_count << 2};
  const u32 page_last = (range.address + range.length - 1) >> kPageSizeLog2;
  for (u32 page = range.address >> kPageSizeLog2; page <= page_last; ++page) {
    pages_used_[page >> 6].fetch_or(u64{1} << (page & 63), std::memory_order_seq_cst);
  }
  entry.writes = WritesOf(key);
  write_watch_.WatchPhysicalWrites(range);
  if (!write_watch_.ArePhysicalWritesWatched(range)) {
    ++stats_.unwatched;
    entry.delay = std::min(entry.delay * 2 + 1, kMaxDelay);
    entry.waited = 0;
    return false;
  }
  return true;
}

void GuestShaderCache::NoteWrite(u32 address, u32 length) {
  address &= kAddressMask;
  if (!length) {
    return;
  }
  WatchCallback(this, address, address + std::min(length - 1, kAddressMask - address), false);
}

void GuestShaderCache::Clear() {
  entries_.fill({});
}

void GuestShaderCache::WatchCallback(void* context, u32 address_first, u32 address_last, bool) {
  auto& cache = *static_cast<GuestShaderCache*>(context);
  const u32 page_first = address_first >> kPageSizeLog2;
  const u32 page_last = std::min(address_last >> kPageSizeLog2, kPageCount - 1);
  for (u32 block = page_first >> 6; block <= page_last >> 6; ++block) {
    u64 pages = cache.pages_used_[block].load(std::memory_order_seq_cst);
    if (block == page_first >> 6) {
      pages &= UINT64_MAX << (page_first & 63);
    }
    if (block == page_last >> 6) {
      pages &= UINT64_MAX >> (63 - (page_last & 63));
    }
    for (; pages != 0; pages &= pages - 1) {
      cache.page_writes_[(block << 6) + static_cast<u32>(std::countr_zero(pages))].fetch_add(
          1, std::memory_order_release);
    }
  }
}

}  // namespace rex::gpu
