/**
 * @file        gpu/xenos/guest_shader_cache.h
 * @brief       Finds the shader of an IM_LOAD without reading its microcode again.
 *
 * @copyright   Copyright (c) 2026 Tom Clay
 * @license     BSD 3-Clause License - see LICENSE for details.
 */

#pragma once

#include <array>
#include <atomic>
#include <memory>

#include <rex/guest.h>
#include <rex/types.h>
#include <rex/utility.h>
#include <rex/xenos/state.h>

#include "gpu/xenos/shared_memory.h"
#include "gpu/xenos/xenos_export.h"

namespace rex::gpu {

class Shader;

/**
 * Keeps the shader of each guest address, size and type for as long as nothing wrote the pages of
 * its microcode.
 *
 * A title loads about a thousand shaders in a frame from a few hundred places, and hashing the
 * microcode each time reads megabytes. An entry holds the write count of its pages instead. The
 * count goes up before a title's write to a watched page goes on, and with NoteWrite for the writes
 * of the emulator itself, which no watch sees. An entry is only made when the watch is known to
 * cover every way to write the pages, so an unchanged count means unchanged bytes.
 *
 * Every function but the write notification is for the command processor thread.
 */
class REX_GPU_XENOS_API GuestShaderCache : public NonCopyable {
 public:
  struct Stats {
    u64 hits = 0;
    u64 loads = 0;       /**< Loads that read the microcode. */
    u64 invalidated = 0; /**< Entries found with a changed write count. */
    u64 unwatched = 0;   /**< Loads not kept because the watch does not cover the pages. */
    u64 delayed = 0;     /**< Loads not kept because the pages are written often. */
    u64 wrong = 0;       /**< Hits that were not the shader of the bytes, with checks on. */
  };

  GuestShaderCache(SharedMemory& shared_memory, IPhysicalWriteWatch& write_watch);
  ~GuestShaderCache();

  /**
   * Returns the shader of microcode in guest memory.
   *
   * @param address The guest physical address, mirrored every 512 MB.
   * @param load Reads the microcode and returns its shader, or null. Called when no entry is valid.
   */
  template <typename Load>
  Shader* Get(xenos::ShaderType type, u32 address, u32 dword_count, Load&& load) {
    const Key key{address & kAddressMask, dword_count, type};
    Entry& entry = entries_[SlotOf(key)];
    if (entry.key == key && entry.shader != nullptr && entry.writes == WritesOf(key)) [[likely]] {
      ++entry.hits;
      if (checks_) [[unlikely]] {
        ++stats_.hits;
        stats_.wrong += load() != entry.shader;
      }
      return entry.shader;
    }
    // Watched before the bytes are read, so that a write during the read changes the count.
    const bool keep = Prepare(entry, key);
    Shader* const shader = load();
    entry.shader = keep ? shader : nullptr;
    return shader;
  }

  /** Reports that the emulator wrote guest memory itself. */
  void NoteWrite(u32 address, u32 length);

  /** Forgets every entry. Required before a shader is destroyed. */
  void Clear();

  /** Loads on every hit too and counts the differences. For diagnosis. */
  void SetChecks(bool enabled) { checks_ = enabled; }
  const Stats& GetStats() const { return stats_; }

 private:
  static constexpr u32 kAddressMask = 0x1FFFFFFF;
  static constexpr u32 kPageSizeLog2 = 12;
  static constexpr u32 kPageCount = (kAddressMask + 1) >> kPageSizeLog2;
  static constexpr u32 kEntryCountLog2 = 11;
  /** Larger microcode is not kept. Comparing the counts of its pages would not be cheap. */
  static constexpr u32 kMaxDwordCount = 0x2000;
  static constexpr u32 kMaxDelay = 1023;
  /** An entry used less often than this between two writes is not worth the watch. */
  static constexpr u32 kWorthwhileHits = 32;

  struct Key {
    u32 address = UINT32_MAX;
    u32 dword_count = 0;
    xenos::ShaderType type = xenos::ShaderType::kVertex;
    bool operator==(const Key&) const = default;
  };
  struct Entry {
    Key key;
    Shader* shader = nullptr;
    u32 writes = 0; /**< The sum of the write counts of the pages. */
    u32 hits = 0;
    u32 delay = 0; /**< Loads to let pass before the next watch after a write. */
    u32 waited = 0;
  };

  static u32 SlotOf(const Key& key) {
    return ((key.address >> 2) * UINT32_C(0x9E3779B1) + key.dword_count * UINT32_C(0x85EBCA77)) >>
           (32 - kEntryCountLog2);
  }
  /** Counts only go up, so an equal sum means that no page was written. */
  u32 WritesOf(const Key& key) const {
    const u32 page_last = (key.address + (key.dword_count << 2) - 1) >> kPageSizeLog2;
    u32 writes = 0;
    for (u32 page = key.address >> kPageSizeLog2; page <= page_last; ++page) {
      writes += page_writes_[page].load(std::memory_order_acquire);
    }
    return writes;
  }
  bool Prepare(Entry& entry, const Key& key);

  static void WatchCallback(void* context, u32 address_first, u32 address_last,
                            bool invalidated_by_gpu);

  SharedMemory& shared_memory_;
  IPhysicalWriteWatch& write_watch_;
  SharedMemory::GlobalWatchHandle watch_handle_ = nullptr;
  bool checks_ = false;
  Stats stats_;
  std::unique_ptr<std::atomic<u32>[]> page_writes_;
  /** Set for the pages with microcode, so that a write elsewhere costs little. Never cleared. */
  std::array<std::atomic<u64>, kPageCount / 64> pages_used_{};
  std::array<Entry, size_t{1} << kEntryCountLog2> entries_;
};

}  // namespace rex::gpu
