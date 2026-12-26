/**
 * rex::savestate T6: the page log (design 6.3, 6.4; plan T6, G1-I, G1-F; brief t6-brief.md, rulings L1-L15).
 *
 * After tarball/doa4-recomp (GPL-3.0), runtime/netplay/page_log.cpp and page_log.h: one state byte a page in the
 * store map (quiet 0, armed 1, copying 2) claimed by compare-exchange while other threads spin, copies kept in
 * pooled 1 MB chunks, misses under a shared lock and boundaries and loads under the exclusive one, and a load that
 * walks the logs oldest first and skips a page that already holds its copy. Changed from theirs: the claim is made
 * on the page's KEY byte and the other alias bytes are cleared only after the copy (log before clear, ruling L4);
 * a physical page is armed under every alias the view table gives it, E0 included; an overflowed page is armed
 * again at the next boundary (their overflowed page stays quiet for good, census T1); a load writes through the
 * save view and never changes a protection (design 6.9); the listed set is per frame and rewinds with a load
 * (ruling L3), and a load keeps the copies an older kept frame still needs (ruling R64); the GPU's invalidation
 * is a seam called after the lock is released.
 *
 * T11s (plan G2-I; ledger R119, TS2): WatchMasked, a page saved through a 512-byte mask. The log still copies whole
 * pages; Load compares and writes a masked page on its mask's bytes only.
 *
 * This file reaches the OS through rex::memory only and includes no kernel or graphics header, so a host test can
 * compile it (tests/host/run_savestate_log_test.bat). The lock is a std::shared_mutex (an SRW lock in the MSVC
 * runtime). With the switch off nothing here allocates anything and every call returns at its first test.
 */

#include <rex/savestate.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <thread>
#include <vector>

#include <immintrin.h>

#include <rex/memory/virtual_memory.h>

namespace rex::savestate {

namespace {

constexpr uint32_t kPageSize = 4096;
constexpr uint32_t kPageCount = 1u << 20;              // the guest's 4 GB in pages
constexpr uint32_t kWords = kPageCount / 64;           // a page set: one bit a page
constexpr uint32_t kMaxWindow = 64;                    // Start's window: 1 to 64 frames
constexpr uint32_t kMaxLogPages = 1u << 16;            // a frame's log holds at most 65,536 pages (theirs)
constexpr uint32_t kChunkPages = 256;                  // a chunk: 1 MB of copies, then a page of their keys
constexpr uint32_t kMaxChunks = kMaxLogPages / kChunkPages;
constexpr size_t kChunkBytes = size_t(kChunkPages + 1) * kPageSize;
constexpr uint32_t kNoKey = ~0u;
constexpr uint32_t kPhysicalFirst = 0xA0000, kPhysicalLast = 0xBFFFF;  // A0 keys

constexpr uint8_t kQuiet = 0, kArmed = 1, kCopying = 2;

using Bits = uint64_t[];

bool Has(const uint64_t* bits, uint32_t page) {
  return (bits[page >> 6] >> (page & 63)) & 1;
}

struct Frame {
  uint32_t number = 0;
  uint32_t limit = 0;                  // the log limit when it was opened
  std::atomic<uint32_t> taken{0};      // slots taken (copies and refusals by the limit)
  std::atomic<uint32_t> copied{0};     // copies made
  std::atomic<uint32_t> overflow{0};   // pages refused (limit, or no chunk)
  std::atomic<uint32_t> kind3{0};
  // T15f (plan R-22): the first kind-3 miss's page key (0xFFFFFFFF = none) and its thread's kind name (first wins:
  // the compare-exchange from 0xFFFFFFFF; the winner stores the name, release). Reset by Retire.
  std::atomic<uint32_t> kind3_page{0xFFFFFFFFu};
  std::atomic<const char*> kind3_thread{nullptr};
  uint32_t not_loadable = 0;
  std::shared_ptr<const Bits> listed;  // the watched set at Boundary(number)
  std::atomic<uint8_t*> chunks[kMaxChunks] = {};
  // T8's detector: writes counted in the frame and the first kDetectorKept (page, thread, site) triples. Written
  // under the shared log lock and the frame's own spin flag; reset by Retire under the exclusive lock.
  std::atomic_flag detector_busy;
  uint32_t detector_count = 0;
  uint32_t detector_kept = 0;
  DetectorTriple detector[kDetectorKept] = {};
};

// The log lock: shared in the miss, CanLoad, FrameStats, LastLoadCounts; exclusive everywhere else.
// Not constinit: libc++'s std::shared_mutex default constructor is not constexpr (Linux Clang 23 build-linux).
// g_lock is never accessed before main() (every call checks constinit g_on first).
std::shared_mutex g_lock;

// All below: written under the exclusive lock; the miss reads them under the shared one.
constinit bool g_started = false;
constinit uint32_t g_window = 0;
constinit bool g_has_open = false;
constinit uint32_t g_open = 0;   // the open frame's number
constinit uint32_t g_kept = 0;   // kept frames: g_open - g_kept + 1 .. g_open, consecutive
constinit Frame g_ring[kMaxWindow];
constinit std::unique_ptr<uint64_t[]> g_watched;     // the watched set now (null until first needed)
// T11 fix 2 (ledger R155, R157): each key's watch stamp (the largest seq of its Watch calls since its last clear; 0 =
// none), kPageCount entries (8 MiB), made with g_watched; and the pages Unwatch left watched, counted ever.
constinit std::unique_ptr<uint64_t[]> g_watch_seq;
constinit uint64_t g_unwatch_skipped = 0;
constinit std::unique_ptr<uint64_t[]> g_logset;      // the pages armed and logged: watched now or listed by a kept frame
constinit std::unique_ptr<uint64_t[]> g_scratch;     // the next logset, built by Boundary and Load
constinit std::unique_ptr<uint64_t[]> g_seen;        // Load's pages done (kept zeroed between loads)
constinit std::unique_ptr<uint32_t[]> g_seen_words;  // Touched word indices in g_seen during Load
constinit std::shared_ptr<const Bits> g_snapshot;    // a copy of g_watched, null when stale
constinit const uint64_t* g_logset_snapshot = nullptr;   // non-null when g_logset equals this single immutable snapshot
constinit Seams g_seams = {};
// T9 (ruling K5): the two record seams as SetSeams last stored them, for savestate_threads.cpp, which reads them
// without the log lock (a wait enter or leave, the kind reader inside the miss).
constinit std::atomic<ThreadRecord* (*)()> g_current_record_seam{nullptr};
constinit std::atomic<void (*)(uint32_t*, uint32_t*)> g_read_sp_lr_seam{nullptr};
// T9 (ruling K6): the detector's per-frame event counter (FrameCounts.detector), one a page DetectorCount counts.
constinit std::atomic<uint32_t> g_detector_events{0};
constinit uint32_t g_log_limit = kMaxLogPages;
constinit LoadCounts g_last_load = {};
// T15s (R60 F2): LoadCounts::invalidate_none of the last kOk Load, stored after its invalidate calls (made after the
// lock is released); 0 from the moment the load's other counts are stored.
constinit std::atomic<uint32_t> g_last_invalidate_none{0};
// T15s (P4): the log is OFF for good once Disable ran (detail::LogMarkOff; with or without the lock). Every entry
// point that could arm, copy, keep or load tests it under the lock. T15s fix 1 (K1, ledger R204): each of them (and
// Stop) tests it BEFORE its blocking acquire of g_lock too, so a call after a lock-less Disable (a holder that never
// lets go) returns instead of blocking; the test under the lock stays for a mark set while the call waited. The
// stats (FrameStats, DetectorFrameStats, LastLoadCounts, UnwatchSkippedPages), SetSeams and the test calls still take
// the lock after Disable (they work, savestate.h).
constinit std::atomic<bool> g_off{false};
// T15s (P5 (c)): "protect_on_release seen on": set when the seam answers true at Start, Boundary or Load, cleared only
// by Start (which sets it to the seam's answer). Load refuses kProtectOnRelease while it is set.
constinit bool g_protect_seen = false;
// T15s (P3 (c)): SetCarryLimitForTest's limit in bytes for each of Load's reservations; 0 = none.
constinit size_t g_carry_limit = 0;
// T11s (TS2): one masked page (see MaskSlot below).
struct MaskEntry {
  uint32_t key;
  uint8_t mask[512];
};
constinit std::vector<MaskEntry> g_masks;
// T16a (Z9): SetMissDropForTest's switch (0 = off; any other value = drop every armed claim), read relaxed by the miss.
constinit std::atomic<uint32_t> g_miss_drop{0};
// T17a: SetLoggedWriteHookForTest's hook (null = none), called by LogHostWrite after its copy, before the hold ends.
constinit std::atomic<void (*)()> g_logged_write_hook{nullptr};
// T16a (Z9, Z12): the free-running register, a fixed array under its own mutex (never the log lock).
constinit std::mutex g_free_mu;
constinit FreeRunningRange g_free[kFreeRunningMax] = {};
constinit size_t g_free_count = 0;

// The chunk pool: a list threaded through each free chunk's key page. Its own spin flag: the miss takes chunks.
constinit std::atomic_flag g_pool_busy = {};
constinit uint8_t* g_pool = nullptr;

Frame& Ring(uint32_t frame) {
  return g_ring[frame & (kMaxWindow - 1)];
}

uint32_t* KeysOf(uint8_t* chunk) {
  return reinterpret_cast<uint32_t*>(chunk + size_t(kChunkPages) * kPageSize);
}

void PoolLock() {
  while (g_pool_busy.test_and_set(std::memory_order_acquire)) {
    _mm_pause();
  }
}

void PoolUnlock() {
  g_pool_busy.clear(std::memory_order_release);
}

void PoolPut(uint8_t* chunk) {
  PoolLock();
  std::memcpy(KeysOf(chunk), &g_pool, sizeof(g_pool));
  g_pool = chunk;
  PoolUnlock();
}

// A chunk with every key slot kNoKey, from the pool or the OS; null when the OS refuses (an overflow, L13).
uint8_t* TakeChunk() {
  PoolLock();
  uint8_t* chunk = g_pool;
  if (chunk) {
    std::memcpy(&g_pool, KeysOf(chunk), sizeof(g_pool));
  }
  PoolUnlock();
  if (!chunk) {
    chunk = static_cast<uint8_t*>(rex::memory::AllocFixed(nullptr, kChunkBytes, rex::memory::AllocationType::kReserveCommit,
                                                          rex::memory::PageAccess::kReadWrite));
    if (!chunk) {
      return nullptr;
    }
  }
  // rep stosq (8 bytes/iter, 1024-byte key table is 4 KB-aligned), no VEX code (ruling L12) and 8x fewer iterations
  // than rep stosb on CPUs without ERMS (e.g. AMD FX / Zen 1-2).
  static_assert((kChunkPages * sizeof(uint32_t)) % 8 == 0);
  uint64_t* keys = reinterpret_cast<uint64_t*>(KeysOf(chunk));
  size_t count = (kChunkPages * sizeof(uint32_t)) / 8;
  uint64_t fill = ~uint64_t{0};
  __asm__ volatile("rep stosq" : "+D"(keys), "+c"(count) : "a"(fill) : "memory");
  return chunk;
}

// The slot of a log index: its chunk, taken on first use. Null when no chunk can be had.
uint8_t* Slot(Frame& frame, uint32_t index, uint32_t** key_out) {
  std::atomic<uint8_t*>& cell = frame.chunks[index / kChunkPages];
  uint8_t* chunk = cell.load(std::memory_order_acquire);
  if (!chunk) {
    uint8_t* fresh = TakeChunk();
    if (!fresh) {
      chunk = cell.load(std::memory_order_acquire);
      if (!chunk) {
        return nullptr;
      }
    } else {
      uint8_t* expected = nullptr;
      if (cell.compare_exchange_strong(expected, fresh, std::memory_order_acq_rel)) {
        chunk = fresh;
      } else {
        PoolPut(fresh);
        chunk = expected;
      }
    }
  }
  *key_out = KeysOf(chunk) + index % kChunkPages;
  return chunk + size_t(index % kChunkPages) * kPageSize;
}

// Calls fn(key, copy) for every copy in a frame's log, in the order taken. (Exclusive lock held.)
template <typename Fn>
void ForEachCopy(Frame& frame, Fn&& fn) {
  const uint32_t count = std::min(frame.taken.load(std::memory_order_acquire), frame.limit);
  for (uint32_t i = 0; i < count; i++) {
    uint8_t* chunk = frame.chunks[i / kChunkPages].load(std::memory_order_acquire);
    if (!chunk) {
      continue;
    }
    const uint32_t key = KeysOf(chunk)[i % kChunkPages];
    if (key != kNoKey) {
      fn(key, chunk + size_t(i % kChunkPages) * kPageSize);
    }
  }
}

// A frame's chunks back to the pool and its counts zeroed. (Exclusive lock held.)
void Retire(Frame& frame) {
  for (std::atomic<uint8_t*>& cell : frame.chunks) {
    if (uint8_t* chunk = cell.exchange(nullptr, std::memory_order_acq_rel)) {
      PoolPut(chunk);
    }
  }
  frame.taken.store(0, std::memory_order_relaxed);
  frame.copied.store(0, std::memory_order_relaxed);
  frame.overflow.store(0, std::memory_order_relaxed);
  frame.kind3.store(0, std::memory_order_relaxed);
  frame.kind3_page.store(0xFFFFFFFFu, std::memory_order_relaxed);  // T15f (R-22): none
  frame.kind3_thread.store(nullptr, std::memory_order_relaxed);
  frame.not_loadable = 0;
  frame.listed.reset();
  frame.detector_count = 0;  // T8: the detector's counts go with the frame (a Load rewinds them, A6)
  frame.detector_kept = 0;
}

void DetectorLock(Frame& frame) {
  while (frame.detector_busy.test_and_set(std::memory_order_acquire)) {
    _mm_pause();
  }
}

void DetectorUnlock(Frame& frame) {
  frame.detector_busy.clear(std::memory_order_release);
}

std::unique_ptr<uint64_t[]> NewBits() {
  return std::make_unique<uint64_t[]>(kWords);  // zeroed
}

// The bit sets exist once the switch is on. (Exclusive lock held.)
void EnsureBits() {
  if (!g_watched) {
    g_watched = NewBits();
  }
  if (!g_watch_seq) {
    g_watch_seq = std::make_unique<uint64_t[]>(kPageCount);  // zeroed: no key has a stamp (T11 fix 2)
  }
  if (!g_logset) {
    g_logset = NewBits();
  }
  if (!g_scratch) {
    g_scratch = NewBits();
  }
}

std::shared_ptr<const Bits> WatchedSnapshot() {
  if (!g_snapshot) {
    std::shared_ptr<uint64_t[]> copy = std::make_shared<uint64_t[]>(kWords);
    std::memcpy(copy.get(), g_watched.get(), kWords * sizeof(uint64_t));
    g_snapshot = std::move(copy);
  }
  return g_snapshot;
}

// g_scratch = the union of the listed sets of the kept frames `first` .. `last` (consecutive numbers), and of
// `extra` when not null. Frames sharing one listed set are read once. (Exclusive lock held.)
void UnionListed(uint32_t first, uint32_t count, const uint64_t* extra) {
  uint64_t* out = g_scratch.get();
  std::memset(out, 0, kWords * sizeof(uint64_t));
  const uint64_t* previous = nullptr;
  for (uint32_t i = 0; i < count; i++) {
    const uint64_t* listed = Ring(first + i).listed.get();
    if (listed && listed != previous) {
      for (uint32_t w = 0; w < kWords; w++) {
        out[w] |= listed[w];
      }
      previous = listed;
    }
  }
  if (extra && extra != previous) {
    for (uint32_t w = 0; w < kWords; w++) {
      out[w] |= extra[w];
    }
  }
}

// Arming after a boundary or a load. `closing` is the frame whose copies (and refusals) disarmed pages since the
// last arming: each copied page still in the new set is armed again, every page of the new set when it overflowed
// (its refused pages are not listed). Then the pages that join the set are armed and those that leave it cleared.
// g_scratch holds the new set; it becomes g_logset. (Exclusive lock held: no miss runs.)
void Rearm(Frame* closing) {
  const uint64_t* next = g_scratch.get();
  const uint64_t* now = g_logset.get();
  if (closing && closing->overflow.load(std::memory_order_acquire) != 0) {
    for (uint32_t w = 0; w < kWords; w++) {
      for (uint64_t bits = next[w]; bits; bits &= bits - 1) {
        SetPageArmed(w * 64 + uint32_t(__builtin_ctzll(bits)), true);
      }
    }
  } else if (closing) {
    ForEachCopy(*closing, [&](uint32_t key, const uint8_t*) {
      if (Has(next, key)) {
        SetPageArmed(key, true);
      }
    });
  }
  for (uint32_t w = 0; w < kWords; w++) {
    for (uint64_t join = next[w] & ~now[w]; join; join &= join - 1) {
      SetPageArmed(w * 64 + uint32_t(__builtin_ctzll(join)), true);
    }
    for (uint64_t leave = now[w] & ~next[w]; leave; leave &= leave - 1) {
      SetPageArmed(w * 64 + uint32_t(__builtin_ctzll(leave)), false);
    }
  }
  std::swap(g_logset, g_scratch);
}

void OpenFrame(uint32_t number, std::shared_ptr<const Bits> listed) {
  Frame& frame = Ring(number);
  Retire(frame);
  frame.number = number;
  frame.limit = g_log_limit;
  frame.listed = std::move(listed);
}

bool KeptLocked(uint32_t frame) {
  return g_started && g_has_open && g_open - frame < g_kept;
}

bool CanLoadLocked(uint32_t frame) {
  if (!KeptLocked(frame)) {
    return false;
  }
  for (uint32_t f = frame;; f++) {
    const Frame& kept = Ring(f);
    if (kept.overflow.load(std::memory_order_acquire) != 0 || kept.not_loadable != 0) {
      return false;
    }
    if (f == g_open) {
      return true;
    }
  }
}

// Watch's and Unwatch's range rule (L7): a range past 0x100000 pages is refused whole, an empty one does nothing.
bool RangeOk(uint32_t first_page, uint32_t page_count) {
  return page_count != 0 && uint64_t(first_page) + page_count <= kPageCount;
}

// The page copy: rep movsq (512 qwords, both pointers 4 KB-aligned), no VEX code (preserves YMM upper halves under
// -march=x86-64-v2, ruling L12) and ~6-8x faster than rep movsb on CPUs without ERMS (AMD FX / Zen 1-2 / pre-Ivy
// Bridge) while remaining fast-string accelerated on ERMS CPUs.
void CopyPage(uint8_t* to, const uint8_t* from) {
  static_assert(kPageSize % 8 == 0);
  size_t count = kPageSize / 8;
  __asm__ volatile("rep movsq" : "+D"(to), "+S"(from), "+c"(count) : : "memory");
}

// A miss on a page the log keeps: claim on the key byte, copy, clear the other aliases, release the key (L4).
// (Shared lock held, a frame open.)
void ClaimAndCopy(uint8_t* map, uint32_t key) {
  std::atomic_ref<uint8_t> state(map[key]);
  for (;;) {
    uint8_t current = state.load(std::memory_order_acquire);
    if (current == kQuiet) {
      return;  // copied (or refused) in this frame already; its aliases were cleared before the key
    }
    if (current == kArmed) {
      if (!state.compare_exchange_weak(current, kCopying, std::memory_order_acq_rel, std::memory_order_acquire)) {
        continue;
      }
      if (g_miss_drop.load(std::memory_order_relaxed) != 0) {
        // T16a (Z9, SetMissDropForTest): claimed, then dropped: no slot, no copy; aliases cleared, key quiet.
        detail::ClearAliasesButKey(key);
        state.store(kQuiet, std::memory_order_release);
        return;
      }
      Frame& frame = Ring(g_open);
      const uint32_t index = frame.taken.fetch_add(1, std::memory_order_acq_rel);
      uint32_t* key_slot = nullptr;
      uint8_t* slot = index < frame.limit ? Slot(frame, index, &key_slot) : nullptr;
      if (slot) {
        CopyPage(slot, SavePtr(key << 12));
        *key_slot = key;
        frame.copied.fetch_add(1, std::memory_order_relaxed);
      } else {
        frame.overflow.fetch_add(1, std::memory_order_relaxed);  // L8: re-armed at the next Boundary
      }
      detail::ClearAliasesButKey(key);
      state.store(kQuiet, std::memory_order_release);
      return;
    }
    _mm_pause();  // kCopying: another thread copies it
  }
}

// One key of Watch: watched, and armed at once when `arm` (a frame open). (Exclusive lock held, EnsureBits done.)
void WatchKey(uint32_t key, bool arm) {
  if (!Has(g_watched.get(), key)) {
    g_watched[key >> 6] |= uint64_t(1) << (key & 63);
    g_snapshot.reset();
  }
  if (arm && !Has(g_logset.get(), key)) {
    g_logset[key >> 6] |= uint64_t(1) << (key & 63);
    SetPageArmed(key, true);  // armed from this moment (design 6.4)
  }
}

// T11s (TS2): the masks, one entry a masked page, sorted by key; a page with no entry is whole. Written under the
// exclusive lock (WatchMasked, Watch, Boundary, Load, Stop); read under the exclusive lock by those and under the
// shared lock by ListedMask (T16a, Z9); the miss never reads them (the log copies whole pages). Not per frame: a
// page's mask never changes while the page is in the logged set (WatchMasked refuses).
std::vector<MaskEntry>::iterator MaskSlot(uint32_t key) {
  return std::lower_bound(g_masks.begin(), g_masks.end(), key,
                          [](const MaskEntry& entry, uint32_t k) { return entry.key < k; });
}

MaskEntry* FindMask(uint32_t key) {
  const auto it = MaskSlot(key);
  return it != g_masks.end() && it->key == key ? &*it : nullptr;
}

void DropMask(uint32_t key) {
  const auto it = MaskSlot(key);
  if (it != g_masks.end() && it->key == key) {
    g_masks.erase(it);
  }
}

// Drops the mask of every page that is neither in the logged set nor watched: after Boundary and Load recompute the
// logged set (the page left it, the T6(f) rule), and after Stop empties it. (Exclusive lock held.)
void DropMasksOutside() {
  if (g_masks.empty()) {
    return;
  }
  std::erase_if(g_masks, [](const MaskEntry& entry) {
    return !Has(g_logset.get(), entry.key) && !Has(g_watched.get(), entry.key);
  });
}

// Byte i of a page is saved when bit (i & 7) of mask[i >> 3] is set (G2-I).
// Word-stride fast path: 512 mask bytes (each covers 8 bytes): 0x00 skips 8 bytes, 0xFF uses uint64_t.
bool MaskedEqual(const uint8_t* live, const uint8_t* copy, const uint8_t* mask) {
  for (uint32_t b = 0; b < kPageSize / 8; b++) {
    const uint8_t m = mask[b];
    if (m == 0) {
      continue;
    }
    const uint32_t base = b << 3;
    if (m == 0xFFu) {
      uint64_t a = 0, c = 0;
      std::memcpy(&a, live + base, 8);
      std::memcpy(&c, copy + base, 8);
      if (a != c) {
        return false;
      }
      continue;
    }
    for (uint32_t bit = 0; bit < 8; bit++) {
      if ((m & (1u << bit)) && live[base + bit] != copy[base + bit]) {
        return false;
      }
    }
  }
  return true;
}

void MaskedCopy(uint8_t* live, const uint8_t* copy, const uint8_t* mask) {
  for (uint32_t b = 0; b < kPageSize / 8; b++) {
    const uint8_t m = mask[b];
    if (m == 0) {
      continue;
    }
    const uint32_t base = b << 3;
    if (m == 0xFFu) {
      std::memcpy(live + base, copy + base, 8);
      continue;
    }
    for (uint32_t bit = 0; bit < 8; bit++) {
      if (m & (1u << bit)) {
        live[base + bit] = copy[base + bit];
      }
    }
  }
}

bool Off() {
  return g_off.load(std::memory_order_acquire);
}

// The protect_on_release seam's answer now (false when it is null). (Exclusive lock held.)
bool ProtectSeamOn() {
  return g_seams.protect_on_release && g_seams.protect_on_release();
}

// T15s (P3): reserves room for n elements, or throws std::bad_alloc as a failed reservation does; a reservation of
// more bytes than SetCarryLimitForTest's limit throws too (the test limit is checked here, and only here).
template <typename Vector>
void ReserveOrThrow(Vector& vector, size_t n) {
  if (g_carry_limit != 0 && n * sizeof(typename Vector::value_type) > g_carry_limit) {
    throw std::bad_alloc();
  }
  vector.reserve(n);
}

}  // namespace

namespace detail {

void LogMiss(uint32_t guest_address, uint32_t length) {
  uint8_t* const map = Map();
  if (!map) {
    return;
  }
  const uint32_t last_address = guest_address + (length - 1);
  const uint32_t key0 = PageKey(guest_address);
  const bool crosses = ((guest_address ^ last_address) >> 12) != 0;
  const uint32_t key1 = crosses ? PageKey(last_address) : key0;
  if (Off()) {
    // T15s fix 1 (K1): after Disable, before the lock (a holder may never let go): nothing to keep, as below (L5).
    SetPageArmed(key0, false);
    if (key1 != key0) {
      SetPageArmed(key1, false);
    }
    return;
  }
  std::shared_lock lock(g_lock);
  const bool logging = g_started && g_has_open && !Off();  // T15s: after Disable nothing is kept (a mark set meanwhile)
  bool kind_counted = false;
  const int page_count = (key1 != key0) ? 2 : 1;
  const uint32_t keys[2] = {key0, key1};
  for (int i = 0; i < page_count; i++) {
    const uint32_t key = keys[i];
    if (!logging || !Has(g_logset.get(), key)) {
      SetPageArmed(key, false);  // L5: nothing to keep
      continue;
    }
    if (!kind_counted) {
      kind_counted = true;
      if (g_seams.thread_kind && g_seams.thread_kind() == 3) {
        Frame& open = Ring(g_open);
        open.kind3.fetch_add(1, std::memory_order_relaxed);  // L11
        // T15f (plan R-22, ruled F7): the frame's first kind-3 miss keeps its page key and its thread's name. One
        // compare-exchange; the winner calls the name seam (null = not asked: no name), no lock, no allocation.
        uint32_t none = 0xFFFFFFFFu;
        if (open.kind3_page.compare_exchange_strong(none, key, std::memory_order_relaxed, std::memory_order_relaxed) &&
            g_seams.thread_kind_name) {
          open.kind3_thread.store(g_seams.thread_kind_name(), std::memory_order_release);
        }
      }
    }
    ClaimAndCopy(map, key);
  }
}

// T8's detector (ruling A6): a write to a page the log keeps (watched now or listed by a kept frame: g_logset, armed
// or not) while the log is started and a frame is open is counted in the open frame. It never calls the miss and
// never changes a map byte. Shared lock, as the miss.
void DetectorCount(uint32_t key, uint32_t thread, DetectorSite site) {
  if (!Map() || Off()) {
    return;  // T15s fix 1 (K1): OFF tested before the lock too
  }
  std::shared_lock lock(g_lock);
  if (!g_started || !g_has_open || Off() || !Has(g_logset.get(), key & (kPageCount - 1))) {
    return;
  }
  Frame& frame = Ring(g_open);
  DetectorLock(frame);
  frame.detector_count++;
  g_detector_events.fetch_add(1, std::memory_order_relaxed);  // T9 (W8, K6): FrameCounts.detector, one a page
  if (frame.detector_kept < kDetectorKept) {
    frame.detector[frame.detector_kept++] = DetectorTriple{key, thread, site};
  }
  DetectorUnlock(frame);
}

// T17a (ledger R332, R333): LoggedHostWrite's log part (savestate.h), paths 3 and 4; savestate_announce.cpp has
// counted the write and tested the switch and the range ([first, last], host offsets from virtual_membase) first.
// key_of is the announce's own keying (KeyOfHostOffset), passed in so the pages are keyed as BeforeHostWriteSlow
// keys them with no key list built. Path 3 (Off, K1): before the lock, every armed page disarmed, the copy, no lock.
// Path 4: ONE shared hold from before the first claim until after the copy: LogMiss's per-key rule for each page
// whose map byte is not 0 (A8: the rest skipped), the copy, then the test hook (after its copy, before the hold ends:
// ledger R336). Never a kind-3 count (R332). Under the hold: SetPageArmed and ClaimAndCopy (its pool spin flag and,
// for a fresh chunk, the OS allocation), as the miss.
void LogHostWrite(uint64_t first, uint64_t last, uint32_t (*key_of)(uint64_t), void* to, const void* from,
                  size_t length) {
  uint8_t* const map = Map();
  if (Off()) {
    for (uint64_t page = first >> 12; page <= last >> 12; page++) {
      const uint32_t key = key_of(page << 12);
      if (std::atomic_ref<uint8_t>(map[key]).load(std::memory_order_acquire) != 0) {
        SetPageArmed(key, false);  // nothing to keep after Disable (L5)
      }
    }
    std::memcpy(to, from, length);
    return;
  }
  std::shared_lock lock(g_lock);
  const bool logging = g_started && g_has_open && !Off();  // a mark set while the call waited: nothing kept
  for (uint64_t page = first >> 12; page <= last >> 12; page++) {
    const uint32_t key = key_of(page << 12);
    if (std::atomic_ref<uint8_t>(map[key]).load(std::memory_order_acquire) == 0) {
      continue;  // not armed: nothing to copy (A8)
    }
    if (!logging || !Has(g_logset.get(), key)) {
      SetPageArmed(key, false);  // L5: nothing to keep
      continue;
    }
    ClaimAndCopy(map, key);
  }
  std::memcpy(to, from, length);
  if (void (*const hook)() = g_logged_write_hook.load(std::memory_order_acquire)) {
    hook();
  }
}  // the hold ends here, after the copy and the hook

}  // namespace detail

void SetLoggedWriteHookForTest(void (*hook)()) {
  g_logged_write_hook.store(hook, std::memory_order_release);
}

DetectorStats DetectorFrameStats(uint32_t frame) {
  DetectorStats stats = {};
  if (!Map()) {
    return stats;
  }
  std::shared_lock lock(g_lock);
  if (!KeptLocked(frame)) {
    return stats;
  }
  Frame& kept = Ring(frame);
  DetectorLock(kept);
  stats.count = kept.detector_count;
  stats.kept = kept.detector_kept;
  for (uint32_t i = 0; i < kept.detector_kept; i++) {
    stats.triples[i] = kept.detector[i];
  }
  DetectorUnlock(kept);
  return stats;
}

void Watch(uint32_t first_page, uint32_t page_count, uint64_t seq) {
  if (!Map() || !RangeOk(first_page, page_count) || Off()) {
    return;  // T15s fix 1 (K1): OFF before the lock; the test under it stays (a mark set meanwhile)
  }
  std::unique_lock lock(g_lock);
  if (Off()) {
    return;  // T15s: after Disable
  }
  EnsureBits();
  const bool arm = g_started && g_has_open;
  for (uint32_t page = first_page; page < first_page + page_count; page++) {
    const uint32_t key = PageKey(page << 12);
    if (!g_masks.empty()) {
      DropMask(key);  // T11s (TS2): a whole watch makes a masked page whole
    }
    WatchKey(key, arm);
    g_watch_seq[key] = std::max(g_watch_seq[key], seq);  // T11 fix 2: the larger stamp
  }
}

uint64_t UnwatchSkippedPages() {
  if (!Map()) {
    return 0;
  }
  std::shared_lock lock(g_lock);
  return g_unwatch_skipped;
}

void Unwatch(uint32_t first_page, uint32_t page_count, uint64_t seq) {
  if (!Map() || !RangeOk(first_page, page_count) || Off()) {
    return;  // T15s fix 1 (K1): OFF before the lock
  }
  std::unique_lock lock(g_lock);
  if (Off()) {
    return;  // T15s: after Disable
  }
  EnsureBits();
  for (uint32_t page = first_page; page < first_page + page_count; page++) {
    const uint32_t key = PageKey(page << 12);
    if (Has(g_watched.get(), key)) {
      // T11 fix 2: a watch at or above this Unwatch's stamp is newer than the change it reports: it stays.
      if (g_watch_seq[key] >= seq) {
        g_unwatch_skipped++;
        continue;
      }
      g_watched[key >> 6] &= ~(uint64_t(1) << (key & 63));
      g_watch_seq[key] = 0;
      g_snapshot.reset();
    }
    // The map is left alone: the page stays in the logged set until the Boundary that recomputes it (6.4).
  }
}

void Start(uint32_t window) {
  if (!Map() || window < 1 || window > kMaxWindow || Off()) {
    return;  // T15s fix 1 (K1): OFF before the lock
  }
  std::unique_lock lock(g_lock);
  if (g_started || Off()) {
    return;
  }
  EnsureBits();
  g_protect_seen = ProtectSeamOn();  // T15s (P5 (c)): only Start clears the bit
  g_window = window;
  g_has_open = false;
  g_kept = 0;
  g_logset_snapshot = nullptr;
  g_started = true;
}

void Stop() {
  uint8_t* const map = Map();
  // T15s fix 1 (K1; deviation 4 narrowed, ledger R204): after Disable, Stop returns at once, before the lock and under
  // it. Cost: the logs' memory stays until the process exits (Disable is one-way, at shutdown).
  if (!map || Off()) {
    return;
  }
  std::unique_lock lock(g_lock);
  if (Off()) {
    return;
  }
  std::memset(map, 0, kPageCount);  // every byte: the guest threads are parked and no miss holds the lock
  for (Frame& frame : g_ring) {
    Retire(frame);
  }
  // Retain up to kRetainedPoolChunks (~64 MB) warm across Stop() so round-to-round transitions do not release and
  // re-fault ~64-80 MB of fresh OS pages at the start of every fight round. Excess chunks above the cap are released.
  constexpr size_t kRetainedPoolChunks = 64;
  uint8_t* release_list = nullptr;
  PoolLock();
  uint8_t* cur = g_pool;
  uint8_t* prev = nullptr;
  size_t retained = 0;
  while (cur && retained < kRetainedPoolChunks) {
    prev = cur;
    std::memcpy(&cur, KeysOf(cur), sizeof(cur));
    ++retained;
  }
  if (cur) {
    release_list = cur;
    uint8_t* none = nullptr;
    std::memcpy(KeysOf(prev), &none, sizeof(none));
  }
  PoolUnlock();
  while (release_list) {
    uint8_t* next = nullptr;
    std::memcpy(&next, KeysOf(release_list), sizeof(next));
    rex::memory::DeallocFixed(release_list, 0, rex::memory::DeallocationType::kRelease);
    release_list = next;
  }
  if (g_logset) {
    std::memset(g_logset.get(), 0, kWords * sizeof(uint64_t));
  }
  g_logset_snapshot = nullptr;
  DropMasksOutside();  // T11s: the logged set is empty; a watched page keeps its mask, as it keeps its watch
  g_seen.reset();
  g_seen_words.reset();
  g_started = false;
  g_has_open = false;
  g_kept = 0;
  std::atomic_ref<uint8_t>(g_armed_any).store(0, std::memory_order_release);
}

void Boundary(uint32_t frame) {
  if (!Map() || Off()) {
    return;  // T15s fix 1 (K1): OFF before the lock
  }
  std::unique_lock lock(g_lock);
  if (!g_started || Off()) {
    return;
  }
  if (ProtectSeamOn()) {
    g_protect_seen = true;  // T15s (P5 (c)): seen on during a kept frame
  }
  std::shared_ptr<const Bits> listed = WatchedSnapshot();
  Frame* closing = g_has_open ? &Ring(g_open) : nullptr;
  // The kept frames after this call: the old ones, if `frame` follows the open one, up to window - 1 of them.
  uint32_t keep_old = 0;
  if (g_has_open && frame == g_open + 1) {
    keep_old = std::min(g_kept, g_window - 1);
  }
  const uint32_t first_old = frame - keep_old;
  bool all_same_snapshot = listed != nullptr;
  for (uint32_t i = 0; all_same_snapshot && i < keep_old; i++) {
    if (Ring(first_old + i).listed.get() != listed.get()) {
      all_same_snapshot = false;
    }
  }
  if (closing && keep_old > 0 && all_same_snapshot && g_logset_snapshot == listed.get()) {
    // Fast path: g_watched and every kept frame share the exact same immutable snapshot as g_logset,
    // so next == now (0 joins, 0 leaves, 0 masks dropped). Re-arm only pages copied by `closing`.
    const uint64_t* const cur = g_logset.get();
    if (closing->overflow.load(std::memory_order_acquire) != 0) {
      for (uint32_t w = 0; w < kWords; w++) {
        for (uint64_t bits = cur[w]; bits; bits &= bits - 1) {
          SetPageArmed(w * 64 + uint32_t(__builtin_ctzll(bits)), true);
        }
      }
    } else {
      ForEachCopy(*closing, [&](uint32_t key, const uint8_t*) {
        if (Has(cur, key)) {
          SetPageArmed(key, true);
        }
      });
    }
  } else {
    UnionListed(first_old, keep_old, listed.get());
    Rearm(closing);
    g_logset_snapshot = all_same_snapshot ? listed.get() : nullptr;
    DropMasksOutside();  // T11s (TS2): the mask of a page that left the logged set goes with it
  }
  // Drop the frames that are no longer kept, then open the new one (its ring slot may be a dropped frame's).
  if (g_has_open) {
    for (uint32_t i = 0; i < g_kept; i++) {
      const uint32_t old = g_open - i;
      if (frame - old > keep_old || old == frame) {
        Retire(Ring(old));
      }
    }
  }
  OpenFrame(frame, std::move(listed));
  g_open = frame;
  g_kept = keep_old + 1;
  g_has_open = true;
  std::atomic_ref<uint8_t>(g_armed_any).store(1, std::memory_order_release);
}

bool CanLoad(uint32_t frame) {
  if (!Map() || Off()) {
    return false;  // T15s fix 1 (K1): OFF before the lock
  }
  std::shared_lock lock(g_lock);
  return !Off() && CanLoadLocked(frame);
}

LoadResult Load(uint32_t frame) {
  if (!Map() || Off()) {
    return LoadResult::kNotStarted;  // T15s fix 1 (K1): OFF before the lock
  }
  std::vector<uint32_t> physical;  // restored A0 keys
  bool (*invalidate)(uint32_t, uint32_t) = nullptr;
  {
    std::unique_lock lock(g_lock);
    if (!g_started || Off()) {
      return LoadResult::kNotStarted;
    }
    if (ProtectSeamOn()) {
      g_protect_seen = true;
    }
    if (g_protect_seen) {
      return LoadResult::kProtectOnRelease;  // on now, or seen on since the last Start (T15s P5 (c))
    }
    if (!CanLoadLocked(frame)) {
      return LoadResult::kNotLoadable;
    }
    const std::shared_ptr<const Bits> listed = Ring(frame).listed;
    const uint64_t* const wanted = listed.get();
    LoadCounts counts = {};
    const uint32_t keep = g_kept - (g_open - frame);
    bool same_snapshot = (wanted != nullptr && g_snapshot.get() == wanted && g_logset_snapshot == wanted);
    for (uint32_t i = 0; same_snapshot && i < keep; ++i) {
      if (Ring(frame - (keep - 1) + i).listed.get() != wanted) {
        same_snapshot = false;
      }
    }
    // R64: the pages an older kept frame lists (g_scratch, Load's and Boundary's scratch set, until the new logged set
    // is built below). When `same_snapshot` is true, every older kept frame has listed == wanted so no page can be in
    // `older` without also being in `wanted` (carries == 0 guaranteed).
    const uint64_t* older = nullptr;
    if (!same_snapshot) {
      UnionListed(frame - (keep - 1), keep - 1, nullptr);
      older = g_scratch.get();
    }
    std::vector<uint32_t> carry_keys;
    std::vector<uint8_t> carry_pages;
    // T15s (P3, carry R66 N2): every buffer the walk below grows is reserved first, from a first walk of the same
    // copies that writes nothing (it sets and then clears only g_seen, Load's own scratch). A carry needs its key; only
    // the first LogLimit() carries need their page (the reopened frame's log takes at most that many, the rest are
    // counted as overflow as before, without their bytes); a restored physical page needs its key (counted for every
    // listed physical page whose oldest copy is found: an upper bound, a page that already holds its copy is skipped).
    // A failure (std::bad_alloc, or a size above SetCarryLimitForTest's limit) refuses kNoMemory with nothing written:
    // no guest byte, no map byte, no frame, no watched set, no count. After this, nothing in Load allocates.
    size_t carry_buffered = 0;
    size_t seen_word_count = 0;
    try {
      if (!g_seen) {
        g_seen = NewBits();
      }
      if (!g_seen_words) {
        g_seen_words = std::make_unique<uint32_t[]>(kWords);
      }
      uint64_t* const seen = g_seen.get();
      uint32_t* const seen_words = g_seen_words.get();
      auto mark_seen = [&](uint32_t key) {
        const uint32_t w = key >> 6;
        if (seen[w] == 0) {
          seen_words[seen_word_count++] = w;
        }
        seen[w] |= uint64_t(1) << (key & 63);
      };
      size_t carries = 0, physical_found = 0;
      for (uint32_t f = frame;; f++) {
        ForEachCopy(Ring(f), [&](uint32_t key, const uint8_t*) {
          if (!wanted || Has(seen, key)) {
            return;
          }
          if (!Has(wanted, key)) {
            if (older != nullptr && Has(older, key)) {
              mark_seen(key);
              carries++;
            }
            return;
          }
          mark_seen(key);
          physical_found += key >= kPhysicalFirst && key <= kPhysicalLast;
        });
        if (f == g_open) {
          break;
        }
      }
      for (size_t i = 0; i < seen_word_count; ++i) {
        seen[seen_words[i]] = 0;
      }
      seen_word_count = 0;
      carry_buffered = std::min(carries, size_t(g_log_limit));  // the reopened frame's limit (OpenFrame below)
      ReserveOrThrow(carry_keys, carries);
      ReserveOrThrow(carry_pages, carry_buffered * kPageSize);
      ReserveOrThrow(physical, physical_found);
    } catch (const std::bad_alloc&) {
      if (g_seen && g_seen_words) {
        for (size_t i = 0; i < seen_word_count; ++i) {
          g_seen[g_seen_words[i]] = 0;
        }
      }
      return LoadResult::kNoMemory;
    }
    uint64_t* const seen = g_seen.get();
    uint32_t* const seen_words = g_seen_words.get();
    auto mark_seen2 = [&](uint32_t key) {
      const uint32_t w = key >> 6;
      if (seen[w] == 0) {
        seen_words[seen_word_count++] = w;
      }
      seen[w] |= uint64_t(1) << (key & 63);
    };
    // Oldest first: a page's copy in the oldest frame from `frame` on is the page as at Boundary(frame).
    for (uint32_t f = frame;; f++) {
      ForEachCopy(Ring(f), [&](uint32_t key, const uint8_t* copy) {
        if (!wanted || Has(seen, key)) {
          return;  // an older copy was taken
        }
        if (!Has(wanted, key)) {
          if (older != nullptr && Has(older, key)) {  // not listed by `frame` (L3): carried, not written
            mark_seen2(key);
            if (carry_keys.size() < carry_buffered) {  // within the reservation: no allocation
              carry_pages.insert(carry_pages.end(), copy, copy + kPageSize);
            }
            carry_keys.push_back(key);  // within the reservation
          }
          return;
        }
        mark_seen2(key);
        uint8_t* const to = SavePtr(key << 12);
        // T11s (TS2): a masked page is compared and written on its mask's bytes only; a whole page as before.
        const MaskEntry* const masked = g_masks.empty() ? nullptr : FindMask(key);
        if (masked ? MaskedEqual(to, copy, masked->mask) : std::memcmp(to, copy, kPageSize) == 0) {
          counts.skipped_equal++;
          return;
        }
        if (masked) {
          MaskedCopy(to, copy, masked->mask);
        } else {
          std::memcpy(to, copy, kPageSize);
        }
        counts.restored++;
        if (key >= kPhysicalFirst && key <= kPhysicalLast) {
          physical.push_back(key);  // within the reservation
        }
      });
      if (f == g_open) {
        break;
      }
    }
    for (size_t i = 0; i < seen_word_count; ++i) {
      seen[seen_words[i]] = 0;
    }
    // The watched set is the one at Boundary(frame) (L3); the kept frames are those up to `frame`.
    if (same_snapshot) {
      // Fast path: g_watched, g_logset, and every kept frame already share the exact same immutable snapshot
      // (0 joins, 0 leaves, 0 masks dropped). Re-arm only pages copied by Ring(g_open) and preserve
      // g_logset_snapshot so the next Boundary() stays on the fast path too.
      Frame& closing = Ring(g_open);
      const uint64_t* const cur = g_logset.get();
      if (closing.overflow.load(std::memory_order_acquire) != 0) {
        for (uint32_t w = 0; w < kWords; w++) {
          for (uint64_t bits = cur[w]; bits; bits &= bits - 1) {
            SetPageArmed(w * 64 + uint32_t(__builtin_ctzll(bits)), true);
          }
        }
      } else {
        ForEachCopy(closing, [&](uint32_t key, const uint8_t*) {
          if (Has(cur, key)) {
            SetPageArmed(key, true);
          }
        });
      }
    } else {
      if (wanted) {
        std::memcpy(g_watched.get(), wanted, kWords * sizeof(uint64_t));
        g_snapshot = listed;
      }
      UnionListed(frame - (keep - 1), keep, nullptr);
      Rearm(&Ring(g_open));
      g_logset_snapshot = nullptr;
      DropMasksOutside();  // T11s: a page the load took out of the logged set (watched after Boundary(frame))
    }
    for (uint32_t f = frame + 1; f - 1 != g_open; f++) {
      Retire(Ring(f));
    }
    Frame& reopened = Ring(frame);
    std::shared_ptr<const Bits> keep_listed = reopened.listed;
    Retire(reopened);
    OpenFrame(frame, std::move(keep_listed));
    g_open = frame;
    g_kept = keep;
    // R64: the carried copies go into the reopened frame's log, counted and limited as copies (a carry that does
    // not fit is an overflow, L8). Their map bytes stay 0 for the rest of the frame: its log holds their copy. The
    // next Boundary arms them again while a kept frame lists them (Rearm's closing-frame rule, or all on overflow).
    // T15s: the reopened frame's log is empty (taken = 0, no miss runs under the exclusive lock), so carry i takes
    // index i, and a slot exists only for i < reopened.limit = LogLimit() = the buffered count's bound: every carry
    // given a slot has its bytes buffered; the rest are overflow as before. Its chunk comes from the pool: the carried
    // copies sat in chunks of the frames `frame` to the open one, all retired above, at most 256 copies a chunk, so
    // the pool holds at least as many chunks as the carries need and TakeChunk does not call the OS.
    for (size_t i = 0; i < carry_keys.size(); i++) {
      const uint32_t index = reopened.taken.fetch_add(1, std::memory_order_acq_rel);
      uint32_t* key_slot = nullptr;
      uint8_t* slot = index < reopened.limit && i < carry_buffered ? Slot(reopened, index, &key_slot) : nullptr;
      if (slot) {
        std::memcpy(slot, carry_pages.data() + i * kPageSize, kPageSize);
        *key_slot = carry_keys[i];
        reopened.copied.fetch_add(1, std::memory_order_relaxed);
      } else {
        reopened.overflow.fetch_add(1, std::memory_order_relaxed);
      }
      SetPageArmed(carry_keys[i], false);
    }
    std::sort(physical.begin(), physical.end());
    for (size_t i = 0; i < physical.size(); i++) {
      counts.runs += i == 0 || physical[i] != physical[i - 1] + 1;
    }
    g_last_load = counts;
    g_last_invalidate_none.store(0, std::memory_order_relaxed);
    invalidate = g_seams.invalidate;
  }
  // After the lock (G1-F, Locks): one call a run of adjacent physical pages, under their A0 address. T15s (R60 F2):
  // a call that answers false (nothing GPU-watched in the run, wrong heap or out of range) is counted.
  if (invalidate) {
    uint32_t none = 0;
    for (size_t i = 0; i < physical.size();) {
      size_t j = i + 1;
      while (j < physical.size() && physical[j] == physical[j - 1] + 1) {
        j++;
      }
      none += !invalidate(physical[i] << 12, uint32_t(j - i) << 12);
      i = j;
    }
    g_last_invalidate_none.store(none, std::memory_order_relaxed);
  }
  return LoadResult::kOk;
}

void MarkNotLoadable(uint32_t frame, uint32_t reason) {
  if (!Map() || reason == 0 || Off()) {
    return;  // T15s fix 1 (K1): OFF before the lock
  }
  std::unique_lock lock(g_lock);
  if (!Off() && KeptLocked(frame) && Ring(frame).not_loadable == 0) {
    Ring(frame).not_loadable = reason;
  }
}

LogStats FrameStats(uint32_t frame) {
  if (!Map()) {
    return {};
  }
  std::shared_lock lock(g_lock);
  if (!KeptLocked(frame)) {
    return {};
  }
  const Frame& kept = Ring(frame);
  LogStats s{kept.copied.load(std::memory_order_acquire), kept.overflow.load(std::memory_order_acquire),
             kept.kind3.load(std::memory_order_acquire), kept.not_loadable};
  s.kind3_page = kept.kind3_page.load(std::memory_order_acquire);  // T15f (R-22)
  s.kind3_thread = kept.kind3_thread.load(std::memory_order_acquire);
  return s;
}

LoadCounts LastLoadCounts() {
  if (!Map()) {
    return {};
  }
  std::shared_lock lock(g_lock);
  LoadCounts counts = g_last_load;
  counts.invalidate_none = g_last_invalidate_none.load(std::memory_order_relaxed);
  return counts;
}

uint32_t LogLimit() {
  return g_log_limit;
}

void SetLogLimitForTest(uint32_t pages) {
  if (!Map() || pages < 1 || pages > kMaxLogPages) {
    return;
  }
  std::unique_lock lock(g_lock);
  g_log_limit = pages;
}

void SetCarryLimitForTest(size_t bytes) {
  std::unique_lock lock(g_lock);
  g_carry_limit = bytes;
}

namespace detail {
// T15s (P4): DisableCore's log part (savestate_switch.cpp). The exclusive lock by a bounded try: std::shared_mutex has
// no timed try, and a holder TerminateTitle suspended or killed inside the miss never lets go.
bool LogLockForDisable(uint32_t limit_ms) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(limit_ms);
  for (;;) {
    if (g_lock.try_lock()) {
      return true;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
}
void LogMarkOff() {
  g_off.store(true, std::memory_order_seq_cst);
}
void LogUnlockForDisable() {
  g_lock.unlock();
}
}  // namespace detail

// T16a (Z9, savestate.h): the judge's reads. Shared lock, g_watched read directly (WatchedSnapshot writes g_snapshot).
size_t ListedKeys(uint32_t* out, size_t max) {
  std::shared_lock lock(g_lock);
  const uint64_t* const watched = g_watched.get();
  if (!watched) {
    return 0;  // before Enable, or before the first Watch (EnsureBits)
  }
  size_t count = 0;
  for (uint32_t w = 0; w < kWords; w++) {
    for (uint64_t bits = watched[w]; bits; bits &= bits - 1) {
      if (out && count < max) {
        out[count] = w * 64 + uint32_t(__builtin_ctzll(bits));
      }
      count++;
    }
  }
  return count;
}

bool ListedMask(uint32_t key, uint8_t* mask512) {
  if (!mask512 || key >= kPageCount) {
    return false;
  }
  std::shared_lock lock(g_lock);
  if (!g_watched || !Has(g_watched.get(), key)) {
    return false;  // unwatched (an Unwatch leaves the mask until DropMasksOutside: S5 check a1)
  }
  const MaskEntry* const entry = g_masks.empty() ? nullptr : FindMask(key);
  if (!entry) {
    return false;  // whole
  }
  std::memcpy(mask512, entry->mask, sizeof(entry->mask));
  return true;
}

void SetMissDropForTest(uint32_t every) {
  g_miss_drop.store(every, std::memory_order_relaxed);
}

size_t FreeRunning(FreeRunningRange* out, size_t max) {
  std::lock_guard lock(g_free_mu);
  if (out) {
    for (size_t i = 0; i < g_free_count && i < max; i++) {
      out[i] = g_free[i];
    }
  }
  return g_free_count;
}

namespace detail {
bool AddFreeRunning(uint32_t guest_address, uint32_t bytes, const char* name) {
  std::lock_guard lock(g_free_mu);
  if (g_free_count >= kFreeRunningMax) {
    return false;  // the ninth: refused, nothing stored (NoteFreeRunning logs it)
  }
  g_free[g_free_count++] = FreeRunningRange{guest_address, bytes, name};
  return true;
}
}  // namespace detail

bool TryLockLogForTest() {
  if (!g_lock.try_lock()) {
    return false;
  }
  g_lock.unlock();
  return true;
}

bool WatchMasked(uint32_t first_page, const uint8_t (&mask)[512], uint64_t seq) {
  if (!Map() || !RangeOk(first_page, 1) || Off()) {
    return false;  // T15s fix 1 (K1): OFF before the lock
  }
  std::unique_lock lock(g_lock);
  if (Off()) {
    return false;  // T15s: after Disable
  }
  EnsureBits();
  const uint32_t key = PageKey(first_page << 12);
  if (MaskEntry* const entry = FindMask(key)) {
    if (std::memcmp(entry->mask, mask, sizeof(entry->mask)) != 0) {
      if (Has(g_logset.get(), key)) {
        return false;  // TS2: a page's mask never changes while the page is in the logged set
      }
      std::memcpy(entry->mask, mask, sizeof(entry->mask));
    }
  } else if (!Has(g_watched.get(), key)) {
    if (Has(g_logset.get(), key)) {
      return false;  // logged whole by a kept frame: a mask now would change how that frame's copy is put back
    }
    MaskEntry fresh;
    fresh.key = key;
    std::memcpy(fresh.mask, mask, sizeof(fresh.mask));
    g_masks.insert(MaskSlot(key), fresh);
  }  // else watched whole: it stays whole (G2-I), nothing changes
  WatchKey(key, g_started && g_has_open);
  g_watch_seq[key] = std::max(g_watch_seq[key], seq);  // T11 fix 2: the larger stamp
  return true;
}

void SetSeams(const Seams& seams) {
  // Kept whatever Map() is (review F3): they are pointers and need no map, and a seam set before Enable is in force.
  std::unique_lock lock(g_lock);
  g_seams = seams;
  g_current_record_seam.store(seams.current_record, std::memory_order_release);  // T9 (K5)
  g_read_sp_lr_seam.store(seams.read_sp_lr, std::memory_order_release);
}

namespace detail {
// T9 (K5, K6): see savestate.h.
ThreadRecord* (*CurrentRecordSeam())() {
  return g_current_record_seam.load(std::memory_order_acquire);
}
void (*ReadSpLrSeam())(uint32_t* sp, uint32_t* lr) {
  return g_read_sp_lr_seam.load(std::memory_order_acquire);
}
std::atomic<uint32_t>& DetectorEvents() {
  return g_detector_events;
}
}  // namespace detail

}  // namespace rex::savestate
