/**
 * Command processor GPU discard range tracker (M1 rollback re-simulation; adapted from swap-ordinal range tracking
 * studied in tarball/doa4-recomp). Pure header-only component so tests/host/cp_discard_host_test.cpp verifies it
 * without the full graphics stack.
 *
 * Swap ordinals are 1-based: the first VdSwap recorded by the guest is ordinal 1. While BeginDiscard is open, every
 * subsequent recorded swap up to EndDiscard belongs to an inclusive range [first, last] (last = UINT64_MAX while
 * open). The command processor checks IsDiscarding(swaps_executed + 1, &cache) using a version counter to avoid
 * taking the mutex on the hot path.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

namespace rex::gpu::cp_discard {

inline constexpr uint64_t kOpenRange = ~uint64_t{0};

struct DiscardStats {
  uint64_t frames = 0;
  uint64_t draws = 0;
  uint64_t waits = 0;
};

class DiscardTracker {
 public:
  struct LocalCache {
    uint64_t version = 0;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
  };

  void NoteSwapRecorded() { swaps_recorded_.fetch_add(1, std::memory_order_release); }

  uint64_t SwapsRecorded() const { return swaps_recorded_.load(std::memory_order_acquire); }

  void BeginDiscard(uint64_t swaps_executed) {
    std::lock_guard<std::mutex> lock(mutex_);
    // Prune closed ranges the command processor has already executed past.
    ranges_.erase(std::remove_if(ranges_.begin(), ranges_.end(),
                                 [swaps_executed](const std::pair<uint64_t, uint64_t>& r) {
                                   return r.second != kOpenRange && r.second <= swaps_executed;
                                 }),
                  ranges_.end());
    if (!ranges_.empty() && ranges_.back().second == kOpenRange) {
      return;  // Already open: idempotent.
    }
    const uint64_t first = swaps_recorded_.load(std::memory_order_acquire) + 1;
    ranges_.emplace_back(first, kOpenRange);
    version_.fetch_add(1, std::memory_order_release);
  }

  void EndDiscard() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (ranges_.empty() || ranges_.back().second != kOpenRange) {
      return;
    }
    const uint64_t last = swaps_recorded_.load(std::memory_order_acquire);
    if (last < ranges_.back().first) {
      ranges_.pop_back();  // Zero swaps recorded while open: discard empty range.
    } else {
      ranges_.back().second = last;
    }
    version_.fetch_add(1, std::memory_order_release);
  }

  void Reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (ranges_.empty()) {
      return;
    }
    ranges_.clear();
    version_.fetch_add(1, std::memory_order_release);
  }

  size_t RangeCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return ranges_.size();
  }

  bool IsDiscarding(uint64_t next_swap_ordinal, LocalCache* cache) const {
    const uint64_t now = version_.load(std::memory_order_acquire);
    if (cache->version != now) {
      std::lock_guard<std::mutex> lock(mutex_);
      cache->version = version_.load(std::memory_order_relaxed);
      cache->ranges = ranges_;
    }
    for (const auto& [first, last] : cache->ranges) {
      if (next_swap_ordinal >= first && next_swap_ordinal <= last) {
        return true;
      }
    }
    return false;
  }

  void CountFrame() { frames_.fetch_add(1, std::memory_order_relaxed); }
  void CountDraw() { draws_.fetch_add(1, std::memory_order_relaxed); }
  void CountWait() { waits_.fetch_add(1, std::memory_order_relaxed); }

  DiscardStats Stats() const {
    return DiscardStats{
        frames_.load(std::memory_order_relaxed),
        draws_.load(std::memory_order_relaxed),
        waits_.load(std::memory_order_relaxed),
    };
  }

 private:
  mutable std::mutex mutex_;
  std::vector<std::pair<uint64_t, uint64_t>> ranges_;
  std::atomic<uint64_t> version_{0};
  std::atomic<uint64_t> swaps_recorded_{0};
  std::atomic<uint64_t> frames_{0};
  std::atomic<uint64_t> draws_{0};
  std::atomic<uint64_t> waits_{0};
};

}  // namespace rex::gpu::cp_discard
