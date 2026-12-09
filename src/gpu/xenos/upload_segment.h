/**
 * @file        gpu/xenos/upload_segment.h
 * @brief       Page hazards of one upload segment: which uploads may share the segment's copy batch
 */

#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <vector>

#include <rex/types.h>

namespace rex::gpu {

/**
 * Tracks the pages that GPU commands read, and that uploads copied, since the copy batch of the
 * open upload segment was placed in the command stream.
 *
 * An upload may join the batch, which moves its copy back to the batch's place in the stream, only
 * when nothing recorded since then touches the same pages. Conflicts answers that question. A
 * segment opens at its first upload, so reads recorded while none is open need no tracking.
 *
 * Reads are noted when the reading command is recorded, not when its ranges are requested: a later
 * request of the same draw can close the segment, and the draw then belongs to the next one.
 */
class UploadSegment {
 public:
  /** Why a segment ended. */
  enum class CloseReason : u8 {
    kReadPage,      /**< An upload of a page that a command of the segment reads. */
    kCopiedPage,    /**< An upload of a page that the segment's batch already copies. */
    kGpuAccess,     /**< The buffer leaves the read state: a resolve, memexport or readback. */
    kUntrackedRead, /**< A command whose reads are not known. */
    kSubmissionEnd,

    kCount,
  };

  /** Closes the segment and sets the number of pages tracked. */
  void Initialize(u32 page_count) {
    words_.assign((static_cast<size_t>(page_count) + 63) / 64, Word{});
    touched_words_.assign((words_.size() + 63) / 64, 0);
    open_ = false;
  }

  bool is_open() const { return open_; }

  /** Number of segments opened so far. Identifies the open segment. */
  u64 serial() const { return serial_; }

  u64 close_count(CloseReason reason) const { return close_counts_[static_cast<size_t>(reason)]; }

  void Open() {
    open_ = true;
    ++serial_;
  }

  /** Ends the open segment and forgets its pages. Does nothing when none is open. */
  void Close(CloseReason reason) {
    if (!open_) {
      return;
    }
    open_ = false;
    ++close_counts_[static_cast<size_t>(reason)];
    for (size_t i = 0; i < touched_words_.size(); ++i) {
      for (u64 bits = touched_words_[i]; bits; bits &= bits - 1) {
        words_[i * 64 + static_cast<size_t>(std::countr_zero(bits))] = Word{};
      }
      touched_words_[i] = 0;
    }
  }

  /** Notes pages that a command recorded now reads. */
  void NoteRead(u32 page_first, u32 page_count) {
    if (!open_) {
      return;
    }
    ForEachWord(page_first, page_count, [this](size_t index, u64 mask) {
      words_[index].read |= mask;
      touched_words_[index >> 6] |= u64{1} << (index & 63);
    });
  }

  /** Notes pages that the segment's batch copies. */
  void NoteCopy(u32 page_first, u32 page_count) {
    ForEachWord(page_first, page_count, [this](size_t index, u64 mask) {
      words_[index].copied |= mask;
      touched_words_[index >> 6] |= u64{1} << (index & 63);
    });
  }

  /**
   * Tells whether a copy of the pages must not move back to the open segment's batch.
   *
   * @param reason_out Receives the reason when the answer is true.
   */
  bool Conflicts(u32 page_first, u32 page_count, CloseReason& reason_out) const {
    u64 read = 0;
    u64 copied = 0;
    ForEachWord(page_first, page_count, [&](size_t index, u64 mask) {
      read |= words_[index].read & mask;
      copied |= words_[index].copied & mask;
    });
    if (!(read | copied)) {
      return false;
    }
    reason_out = read ? CloseReason::kReadPage : CloseReason::kCopiedPage;
    return true;
  }

 private:
  struct Word {
    u64 read = 0;
    u64 copied = 0;
  };

  /** Calls function(word index, page mask) for each word of the range, clamped to the buffer. */
  template <typename Function>
  void ForEachWord(u32 page_first, u32 page_count, Function&& function) const {
    const size_t page_limit = words_.size() * 64;
    if (!page_count || page_first >= page_limit) {
      return;
    }
    const size_t page_last =
        std::min(static_cast<size_t>(page_first) + page_count, page_limit) - 1;
    const size_t word_first = page_first >> 6;
    const size_t word_last = page_last >> 6;
    for (size_t i = word_first; i <= word_last; ++i) {
      u64 mask = ~u64{0};
      if (i == word_first) {
        mask &= ~u64{0} << (page_first & 63);
      }
      if (i == word_last) {
        mask &= ~u64{0} >> (63 - (page_last & 63));
      }
      function(i, mask);
    }
  }

  bool open_ = false;
  u64 serial_ = 0;
  u64 close_counts_[static_cast<size_t>(CloseReason::kCount)] = {};
  std::vector<Word> words_;
  /** One bit per entry of words_ that holds a set bit. */
  std::vector<u64> touched_words_;
};

}  // namespace rex::gpu
