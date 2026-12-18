// Unlocked frame rate, Stage 1 (plan Task 4, Phase B3b): the predicted pass's pure decisions. Pure and platform-neutral;
// standard headers only (the host test compiles it under /std:c++20), so the host test checks the same code the D3D12
// unit (src/graphics/d3d12/unlocked_frames.cpp) runs.
//
// - the range cap (the spike's kRangeCap, mx@9d961717:1082): at most 256 MiB of saved shared-memory bytes per tick;
// - the merge of a tick's resolve and memexport ranges (as the spike's RangeStartSave, mx@9d961717:3938-3962);
// - the start-save coverage (brief rev 2 M4): every range and texture destination tick N writes must lie in the start
//   save taken at its first BeginSubmission (ranges of ticks N-2 and N-1, texture destinations of tick N-1);
// - the order of the stand-down reasons (brief rev 2 m3's Fix; the shutdown stop first, the D3D12-only checks last);
// - the shot-swap test that real_<n> (AfterRefresh) and pred_<n> share;
// - the replay-time union of R10 (mx@9d961717:5724-5752): a copy is left out when the keep-time drop set holds it or
//   its destination is a readback buffer at replay time.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <rex/gpu/unlocked/mode.h>

namespace rex::gpu::unlocked {

// ---- ranges ----

inline constexpr uint64_t kRangeCap = 256ull << 20;  // bytes per tick (mx@9d961717:1082)

// A tick's saved bytes are allowed up to and including the cap.
constexpr bool RangeBytesAllowed(uint64_t bytes) { return bytes <= kRangeCap; }

// Geometric growth for D3D12 unit save/start/ring buffers (1.5x, rounded up to 1 MiB) so
// expanding working sets at 3x/4x scale do not trigger repeated linear 1 MiB reallocations.
inline constexpr uint64_t kUnitBufferAlign = 1ull << 20;
constexpr uint64_t GrowBufferBytes(uint64_t current, uint64_t needed) {
  if (needed == 0 || current >= needed) return current;
  const uint64_t rounded = (needed + kUnitBufferAlign - 1) & ~(kUnitBufferAlign - 1);
  if (current == 0) return rounded;
  const uint64_t geom = current + (current >> 1);
  const uint64_t geom_rounded = (geom + kUnitBufferAlign - 1) & ~(kUnitBufferAlign - 1);
  return rounded > geom_rounded ? rounded : geom_rounded;
}

struct GuestRange {
  uint32_t address = 0;
  uint32_t length = 0;
};

// One merged range and where its bytes sit in a packed save buffer.
struct MergedRange {
  uint32_t address = 0;
  uint32_t length = 0;
  uint64_t offset = 0;
};

// Sorts `ranges` and merges overlapping, equal or touching ones; empty ranges are left out. `out` gets the merged
// ranges in address order with their offsets in a packed buffer; returns the packed bytes.
inline uint64_t MergeRanges(std::vector<GuestRange>& ranges, std::vector<MergedRange>& out) {
  std::sort(ranges.begin(), ranges.end(), [](const GuestRange& a, const GuestRange& b) {
    return a.address != b.address ? a.address < b.address : a.length < b.length;
  });
  out.clear();
  uint64_t bytes = 0;
  for (const GuestRange& r : ranges) {
    if (r.length == 0) continue;
    const uint64_t begin = r.address, end = uint64_t(r.address) + r.length;
    if (!out.empty()) {
      MergedRange& last = out.back();
      const uint64_t last_end = uint64_t(last.address) + last.length;
      if (begin <= last_end) {  // overlapping, equal or touching
        if (end > last_end) {
          bytes += end - last_end;
          last.length = uint32_t(end - last.address);
        }
        continue;
      }
    }
    MergedRange m;
    m.address = r.address;
    m.length = r.length;
    m.offset = bytes;
    out.push_back(m);
    bytes += r.length;
  }
  return bytes;
}

inline constexpr uint64_t kNotCovered = UINT64_MAX;

// The offset in the start save of the bytes at [address, address + length), or kNotCovered when no merged start range
// holds the whole span.
inline uint64_t StartOffsetFor(const std::vector<MergedRange>& start, uint32_t address, uint32_t length) {
  const uint64_t begin = address, end = uint64_t(address) + length;
  for (const MergedRange& m : start) {
    if (m.address <= begin && end <= uint64_t(m.address) + m.length) return m.offset + (begin - m.address);
  }
  return kNotCovered;
}

// How many of the tick's merged ranges the start save does not cover whole.
inline uint32_t CountUncoveredRanges(const std::vector<MergedRange>& start, const std::vector<MergedRange>& need) {
  uint32_t missing = 0;
  for (const MergedRange& r : need) {
    if (StartOffsetFor(start, r.address, r.length) == kNotCovered) ++missing;
  }
  return missing;
}

// A texture destination: the resource (compared only, as an integer) and the subresource.
struct TexKey {
  uintptr_t resource = 0;
  uint32_t sub = 0;
};

inline constexpr size_t kNoTexture = SIZE_MAX;

// The index in `have` of the start copy of `need` (same resource and subresource), or kNoTexture.
inline size_t FindTexture(const std::vector<TexKey>& have, const TexKey& need) {
  for (size_t i = 0; i < have.size(); ++i) {
    if (have[i].resource == need.resource && have[i].sub == need.sub) return i;
  }
  return kNoTexture;
}

// How many of the tick's texture destinations have no start copy.
inline uint32_t CountMissingTextures(const std::vector<TexKey>& have, const std::vector<TexKey>& need) {
  uint32_t missing = 0;
  for (const TexKey& n : need) {
    if (FindTexture(have, n) == kNoTexture) ++missing;
  }
  return missing;
}

// A texture destination that begins the tick in D3D12_RESOURCE_STATE_COPY_DEST (freshly created in
// D3D12TextureCache during tick N) had no readable content at StartTick(N) and is overwritten in
// full by LoadTextureData before its first transition to a shader-readable state, so it needs no
// start-save rewind before replaying tick N.
constexpr bool TexNeedsStartRewind(bool starts_in_copy_dest) { return !starts_in_copy_dest; }

// Review fix round 1 (I1): tick N's texture start set is every destination of tick N-1 (`newer`), then each one of
// tick N-2 (`older`) not already in it, as the ranges use N-2 and N-1 (a title alternating two frontbuffers loads each
// every other tick). `out` gets (from newer, index) per member, in that order.
struct TexPick {
  bool newer = false;
  uint32_t index = 0;
};
inline void UnionTextures(const std::vector<TexKey>& newer, const std::vector<TexKey>& older,
                          std::vector<TexPick>& out) {
  out.clear();
  for (uint32_t i = 0; i < uint32_t(newer.size()); ++i) out.push_back(TexPick{true, i});
  for (uint32_t i = 0; i < uint32_t(older.size()); ++i) {
    if (FindTexture(newer, older[i]) == kNoTexture) out.push_back(TexPick{false, i});
  }
}

// Review fix round 1 (m2): the unit's fence values. A pass's lists, buffers and image may be reused once the last
// PASS is complete; a later start save (signalled after it) must not hold the next pass back.
struct FenceMarks {
  uint64_t last_signal = 0;  // pass or start save: the hold waits for it
  uint64_t last_pass = 0;    // the last pass only
  uint64_t Signal(bool is_pass) {
    ++last_signal;
    if (is_pass) last_pass = last_signal;
    return last_signal;
  }
};
constexpr bool PassReuseBlocked(const FenceMarks& m, uint64_t completed) { return completed < m.last_pass; }

// ---- the stand-down order ----

// Why MakePredicted makes no pass for a tick whose scene gate is true.
enum class PassBlock : uint32_t {
  kNone,
  kStopped,           // from the unit's end (Finish) on (brief rev 2 M2)
  kNotKept,           // the closing tick's lists were not kept
  kNotClosed,         // the kept tick was not closed by its own swap
  kCacheClear,        // R11 (StandDown::kCacheClear)
  kMalformed,         // a kept stream whose walk failed
  kMixed,             // R12 refuses mixed subresource states
  kSamplerReused,     // Q6: the bindless sampler heap overflow reuse ran while the tick was recorded
  kScale,             // Q4: resolution scale above 1
  kUnmappedRt,        // Q3: an RT write by a handle the RTC accessor cannot map
  kNoStartSave,       // M4: the tick before was not kept, so no start save was taken
  kStartSaveMissing,  // M4: a range or texture destination outside the start save
  kRangeCap,          // the tick's ranges above kRangeCap
  kNoSwapTail,        // the swap-tail mark is not in the tick's last kept list
  kNoSwapInputs,      // the refresher did not hand the swap pass's inputs
  kNotCopyable,       // a texture destination that cannot be saved (multisampled, depth, or no known state)
  kObjects,           // the unit's objects or buffers could not be made
  // Fix round 2 (S2, re-review m2): the sentinel, always last. Not a block: nothing returns or logs it. A new block
  // goes above it, and the static_assert below refuses to compile until PassBlockName names it.
  kCount,
};
// The enumerators below kCount: kNone and the real blocks (counted and named on the dev line from index 1).
inline constexpr uint32_t kPassBlockCount = uint32_t(PassBlock::kCount);

// What PassBlockName returns for kCount or a value outside the enumerators.
inline constexpr const char* kPassBlockUnnamed = "unknown";

// Fix round 1 (B-m1, s5check SDK-m6): the dev exit line's name of each block (the snake case of its enumerator).
// Fix round 2 (S2): no default, and -Wswitch is an error under clang (the product's compiler), as StandDownName.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic error "-Wswitch"
#endif
constexpr const char* PassBlockName(PassBlock b) {
  switch (b) {
    case PassBlock::kCount: break;  // the sentinel: not a block, no name
    case PassBlock::kNone: return "none";
    case PassBlock::kStopped: return "stopped";
    case PassBlock::kNotKept: return "not_kept";
    case PassBlock::kNotClosed: return "not_closed";
    case PassBlock::kCacheClear: return "cache_clear";
    case PassBlock::kMalformed: return "malformed";
    case PassBlock::kMixed: return "mixed";
    case PassBlock::kSamplerReused: return "sampler_reused";
    case PassBlock::kScale: return "scale";
    case PassBlock::kUnmappedRt: return "unmapped_rt";
    case PassBlock::kNoStartSave: return "no_start_save";
    case PassBlock::kStartSaveMissing: return "start_save_missing";
    case PassBlock::kRangeCap: return "range_cap";
    case PassBlock::kNoSwapTail: return "no_swap_tail";
    case PassBlock::kNoSwapInputs: return "no_swap_inputs";
    case PassBlock::kNotCopyable: return "not_copyable";
    case PassBlock::kObjects: return "objects";
  }
  return kPassBlockUnnamed;
}
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

// Fix round 2 (S2): every enumerator below kCount has a non-empty name, not kPassBlockUnnamed, distinct from every
// other one. An enumerator added without a case in PassBlockName does not compile (with any compiler).
namespace detail {
constexpr bool PassBlockNameEq(const char* a, const char* b) {
  if (!a || !b) return a == b;
  for (; *a && *a == *b; ++a, ++b) {
  }
  return *a == *b;
}
constexpr bool PassBlockNamesComplete() {
  for (uint32_t i = 0; i < kPassBlockCount; ++i) {
    const char* a = PassBlockName(PassBlock(i));
    if (!a || !a[0] || PassBlockNameEq(a, kPassBlockUnnamed)) return false;
    for (uint32_t j = i + 1; j < kPassBlockCount; ++j) {
      if (PassBlockNameEq(a, PassBlockName(PassBlock(j)))) return false;
    }
  }
  return true;
}
}  // namespace detail
static_assert(detail::PassBlockNamesComplete(),
              "every PassBlock below kCount needs a distinct, non-empty name in PassBlockName");

struct PassFacts {
  bool stopped = false;
  bool not_kept = false;
  bool not_closed = false;
  bool cache_clear = false;
  bool malformed = false;
  bool mixed = false;
  bool sampler_reused = false;
  bool scaled = false;
  bool unmapped_rt = false;
  bool no_start_save = false;
  bool start_save_missing = false;
  bool range_cap = false;
  bool no_swap_tail = false;
  bool no_swap_inputs = false;
  bool not_copyable = false;
  bool objects = false;
};

// The first true fact names the reason (brief rev 2 m3: not kept, not closed by its own swap, cache clear, malformed,
// mixed, sampler reused, scale > 1, unmapped RT write, uncovered start save, range cap).
constexpr PassBlock FirstBlock(const PassFacts& f) {
  if (f.stopped) return PassBlock::kStopped;
  if (f.not_kept) return PassBlock::kNotKept;
  if (f.not_closed) return PassBlock::kNotClosed;
  if (f.cache_clear) return PassBlock::kCacheClear;
  if (f.malformed) return PassBlock::kMalformed;
  if (f.mixed) return PassBlock::kMixed;
  if (f.sampler_reused) return PassBlock::kSamplerReused;
  if (f.scaled) return PassBlock::kScale;
  if (f.unmapped_rt) return PassBlock::kUnmappedRt;
  if (f.no_start_save) return PassBlock::kNoStartSave;
  if (f.start_save_missing) return PassBlock::kStartSaveMissing;
  if (f.range_cap) return PassBlock::kRangeCap;
  if (f.no_swap_tail) return PassBlock::kNoSwapTail;
  if (f.no_swap_inputs) return PassBlock::kNoSwapInputs;
  if (f.not_copyable) return PassBlock::kNotCopyable;
  if (f.objects) return PassBlock::kObjects;
  return PassBlock::kNone;
}

// The csv's stand-down for a block: R11's cache clear keeps its own enumerator (no new one: kStandDownCount stays 14);
// every other block is kPassFailed; no block (a pass is made) is kNone.
// Fix round 2 (S2): kCount is not a block and no caller passes it (callers pass FirstBlock's or RecordPass's result,
// or a named enumerator); it maps to no picture, like a failed pass, without being counted or named as a block.
constexpr StandDown StandDownFor(PassBlock b) {
  if (b == PassBlock::kNone) return StandDown::kNone;
  if (b == PassBlock::kCacheClear) return StandDown::kCacheClear;
  return StandDown::kPassFailed;
}

// Task 4 Step 10 fix round 1 (B3b m1, V70): CloseTick carries a closed kept tick's ranges and texture destinations to
// the next kept tick's start save only when its stream walked (not malformed), its states are not mixed, and no cache
// clear ran in it (the clear destroys the textures CarryTick would GetDesc and AddRef).
constexpr bool CarryAllowed(bool malformed, bool mixed, bool cache_clear) { return !malformed && !mixed && !cache_clear; }

// ---- shots and the replay-time drops ----

// A picture is saved at swap n when n or n - 1 is listed (as real_<n> has done since B1).
inline bool ShotSwap(const uint32_t* shots, uint32_t count, uint32_t swap) {
  for (uint32_t i = 0; i < count; ++i) {
    if (shots[i] == swap) return true;
    if (swap > 0 && shots[i] == swap - 1) return true;
  }
  return false;
}

// R10 at replay: a copy is left out when the keep-time drop set holds its header, or its destination is a readback
// buffer now (the spike's step-time union: a live readback buffer at a freed address would be written, G3).
constexpr bool DropAtReplay(bool dropped_at_keep, bool readback_now) { return dropped_at_keep || readback_now; }

// ---- Task 5b: the `scaled` store class (sdd/task-5b-design.md sections 2, 3, 7, 8; rulings LEDGER V97) ----
// At resolution scale > 1 a resolve writes the texture cache's scaled resolve buffers, never shared memory (RTC
// 1290-1350). Unscaled guest byte `a` starts at scaled byte `a * A`, A = scale_x * scale_y (TC 1129, 1241).

// The largest scale per axis the texture cache accepts (TextureCache::kMaxDrawResolutionScaleAlongAxis; the D3D12 unit
// static_asserts that the two are equal).
inline constexpr uint32_t kMaxScaleAlongAxis = 7;

// Batch 4+: unlocked frame rate is offered across all texture-cache scales (1x..4x+); BudgetGuard automatically
// steps down or holds 60 fps on any GPU/scale without headroom so the 60 Hz simulation tick never slows down.
inline constexpr uint32_t kMaxOfferedScaleAlongAxis = kMaxScaleAlongAxis;

// Pure heuristic: whether a depth+stencil band copy shader is cheaper than CopyResource.
// Single-pass SV_Depth+SV_StencilRef (AMD) wins for any partial band; 9-pass fallback (NVIDIA/Intel: 1 depth +
// 8 stencil-bit passes, where stencil passes discard zero-stencil pixels) wins when the owned band is <= 1/2 of the
// full RT height (e.g. DOA4's 35% owned depth band at 1x..4x).
constexpr bool DepthBandWorthwhile(uint32_t owned_top, uint32_t owned_bottom, uint32_t height, bool use_stencil_ref) {
  if (owned_top >= owned_bottom || (owned_bottom - owned_top) >= height) return false;
  return use_stencil_ref || (owned_bottom - owned_top) * 2u <= height;
}

// Pure 64-bit-safe containment check: true iff non-empty [address, address + length) lies wholly within non-empty
// [span_address, span_address + span_length). Used to identify scaled resolve ranges belonging to the swap-only
// frontbuffer texture (including multi-tile resolves).
constexpr bool RangeInsideSpan(uint32_t address, uint32_t length, uint32_t span_address, uint32_t span_length) {
  if (length == 0 || span_length == 0) return false;
  const uint64_t r_begin = address;
  const uint64_t r_end = uint64_t(address) + length;
  const uint64_t s_begin = span_address;
  const uint64_t s_end = uint64_t(span_address) + span_length;
  return r_begin >= s_begin && r_end <= s_end;
}

constexpr bool ScaleOffered(uint32_t sx, uint32_t sy) {
  return sx >= 1 && sx <= kMaxOfferedScaleAlongAxis && sy >= 1 && sy <= kMaxOfferedScaleAlongAxis;
}

// V97 O2 per-class caps, each allowing up to and including its cap. Shared memory keeps kRangeCap (RangeBytesAllowed
// above); texture: kRangeCap at A = 1 (today's), kTextureCapScaled at A > 1; scaled: kScaledCap.
inline constexpr uint64_t kTextureCapScaled = 1ull << 30;
inline constexpr uint64_t kScaledCap = 1ull << 30;
constexpr bool TextureBytesAllowed(uint64_t bytes, uint32_t area) {
  return bytes <= (area > 1 ? kTextureCapScaled : kRangeCap);
}
constexpr bool ScaledBytesAllowed(uint64_t bytes) { return bytes <= kScaledCap; }

// The unscaled guest address space (SharedMemory::kBufferSize), the scaled buffers' 1 GiB steps and 2 GiB size, and the
// 16 MiB tile heaps (TCH 410-428, 511-520).
inline constexpr uint64_t kGuestSpace = 1ull << 29;
inline constexpr uint32_t kScaledStepLog2 = 30;
inline constexpr uint64_t kScaledBufferMax = 2ull << 30;
inline constexpr uint32_t kScaledHeapLog2 = 24;

constexpr uint64_t ScaledSpace(uint32_t area) { return kGuestSpace * area; }

// The scaled bytes [begin, end) a write of the unscaled [address, address + length) can reach: [address * A,
// (address + length) * A), in 64 bits (address * A passes 32 bits from 256 MiB at A = 16).
struct ScaledBytes {
  uint64_t begin = 0;
  uint64_t end = 0;
};
constexpr ScaledBytes ScaledSpan(uint32_t address, uint32_t length, uint32_t area) {
  return ScaledBytes{uint64_t(address) * area, (uint64_t(address) + length) * area};
}

// How many scaled buffers the texture cache makes (TCH 410-428): (space - 1) >> 30; 0 at A = 1 (no buffers).
constexpr uint32_t ScaledBufferCount(uint32_t area) {
  return area == 0 ? 0 : uint32_t((ScaledSpace(area) - 1) >> kScaledStepLog2);
}

// The buffers the cache resolves through: none at A = 1; at A = 2 its count is 0 but its max index (count - 1, TCH 435)
// wraps, so every gigabyte maps to buffer 0 (the 1 GiB space), which Ensure creates (TC 1143-1148): one slot; else the
// count.
constexpr uint32_t ScaledBufferSlots(uint32_t area) {
  if (area <= 1) return 0;
  const uint32_t count = ScaledBufferCount(area);
  return count == 0 ? 1 : count;
}

// Buffer b's size: min(2 GiB, space - b GiB) (TC 1156-1158); 0 for a buffer that does not exist.
constexpr uint64_t ScaledBufferSize(uint32_t b, uint32_t area) {
  if (b >= ScaledBufferSlots(area)) return 0;
  const uint64_t base = uint64_t(b) << kScaledStepLog2;
  return std::min(kScaledBufferMax, ScaledSpace(area) - base);
}

// One piece of a scaled span that lies inside one buffer: the buffer, the offset in it, the length.
struct ScaledPiece {
  uint32_t buffer = 0;
  uint64_t offset = 0;
  uint64_t length = 0;
};

// Appends to `out` the pieces of [begin, end): from S, buffer b = min(S >> 30, count - 1), piece end = min(end, b's
// end), repeated from that end (design section 2, V97 O8; count = ScaledBufferSlots). An empty span appends nothing
// and is true. False when no buffer exists (A = 1), or when the span is not placed within count + 1 steps (the
// structural bound: a span past the scaled address space makes no progress there); `out` may then hold the pieces
// placed before.
inline bool SplitScaledSpan(uint64_t begin, uint64_t end, uint32_t area, std::vector<ScaledPiece>& out) {
  if (begin >= end) return true;
  const uint32_t count = ScaledBufferSlots(area);
  if (count == 0) return false;
  uint64_t s = begin;
  for (uint32_t n = 0; s < end; ++n) {
    if (n > count) return false;
    const uint32_t b = uint32_t(std::min<uint64_t>(s >> kScaledStepLog2, count - 1));
    const uint64_t base = uint64_t(b) << kScaledStepLog2;
    const uint64_t piece_end = std::min(end, base + ScaledBufferSize(b, area));
    if (piece_end <= s) continue;
    out.push_back(ScaledPiece{b, s - base, piece_end - s});
    s = piece_end;
  }
  return true;
}

// V97 O7: the committed prefix of [begin, end). `heaps[i]` is non-zero when the 16 MiB heap i of the scaled space is
// committed (TC scaled_resolve_heaps_[i] non-null; the D3D12 unit refills one unit-owned vector in place). The prefix
// ends at the first heap that is not committed or lies past the table; `clipped` counts the bytes left out.
struct ClippedSpan {
  uint64_t begin = 0;
  uint64_t end = 0;
  uint64_t clipped = 0;
};
// The table is `count` entries at `heaps` (fix round 1, review M4: a host case can then view a longer array through a
// shorter count without reading past a vector's size()); the vector form below passes its data and size.
inline ClippedSpan ClipToCommitted(uint64_t begin, uint64_t end, const uint8_t* heaps, size_t count) {
  ClippedSpan c{begin, begin, 0};
  if (begin >= end) return c;
  uint64_t pos = begin;
  while (pos < end) {
    const uint64_t h = pos >> kScaledHeapLog2;
    if (h >= count || heaps[size_t(h)] == 0) break;
    pos = std::min(end, (h + 1) << kScaledHeapLog2);
  }
  c.end = pos;
  c.clipped = end - pos;
  return c;
}
inline ClippedSpan ClipToCommitted(uint64_t begin, uint64_t end, const std::vector<uint8_t>& heaps) {
  return ClipToCommitted(begin, end, heaps.data(), heaps.size());
}

// The offset in the scaled start save of the scaled bytes of the unscaled [address, address + length): A times the
// unscaled packed offset (the scaled save is packed exactly as the unscaled one, A times wider), or kNotCovered.
inline uint64_t ScaledStartOffsetFor(const std::vector<MergedRange>& start, uint32_t address, uint32_t length,
                                     uint32_t area) {
  const uint64_t o = StartOffsetFor(start, address, length);
  return o == kNotCovered ? kNotCovered : o * area;
}

// Fix round 1 (review M5, LEDGER V101): one merged range's scaled copies, as the D3D12 unit places them. The span
// [s*A, (s+L)*A) is clipped to the committed heaps (`clipped` += the bytes left out), split per buffer into `pieces`,
// and each piece placed in `placed`: `packed` = A x the range's packed offset plus the piece's distance from the span
// start (its place in the pass's scaled save); `start_packed` = the range's scaled start-save offset plus the same
// distance (the rewind's source; with no `start`, the distance alone). `pieces` and `placed` are cleared first (the
// unit owns both and refills them in place). kSplit when the span cannot be split, kStartOffset when `start` does not
// hold the whole range; `placed` is then empty.
struct ScaledPlaced {
  ScaledPiece piece;
  uint64_t packed = 0;
  uint64_t start_packed = 0;
};
enum class PlaceFail : uint32_t { kNone, kSplit, kStartOffset };
inline PlaceFail PlaceScaledRange(const MergedRange& m, const std::vector<MergedRange>* start, uint32_t area,
                                  const std::vector<uint8_t>& heaps, std::vector<ScaledPiece>& pieces,
                                  std::vector<ScaledPlaced>& placed, uint64_t& clipped) {
  pieces.clear();
  placed.clear();
  const ScaledBytes span = ScaledSpan(m.address, m.length, area);
  const ClippedSpan c = ClipToCommitted(span.begin, span.end, heaps);
  clipped += c.clipped;
  if (!SplitScaledSpan(c.begin, c.end, area, pieces)) return PlaceFail::kSplit;
  uint64_t start_base = 0;
  if (start) {
    start_base = ScaledStartOffsetFor(*start, m.address, m.length, area);
    if (start_base == kNotCovered) return PlaceFail::kStartOffset;
  }
  for (const ScaledPiece& p : pieces) {
    const uint64_t delta = ((uint64_t(p.buffer) << kScaledStepLog2) + p.offset) - span.begin;
    ScaledPlaced x;
    x.piece = p;
    x.packed = uint64_t(area) * m.offset + delta;
    x.start_packed = start_base + delta;
    placed.push_back(x);
  }
  return PlaceFail::kNone;
}

// Fix round 1 (review M5): the start save's inputs at tick `swap`: ticks N-1's and N-2's carried extents (slot
// (swap - back) & 1, used only when that slot's swap number is swap - back), appended to `out` after clearing it.
inline void GatherCarried(uint32_t swap, const uint32_t (&carry_swap)[2], const std::vector<GuestRange> (&carry)[2],
                          std::vector<GuestRange>& out) {
  out.clear();
  for (uint32_t back = 1; back <= 2; ++back) {
    if (swap < back) continue;
    const uint32_t slot = (swap - back) & 1;
    if (carry_swap[slot] != swap - back) continue;
    out.insert(out.end(), carry[slot].begin(), carry[slot].end());
  }
}

// The `DOA4_UF_BREAK` classes (UD's break list): the table's entry on an exact match, else nullptr.
inline constexpr const char* kBreakClasses[] = {"resolve", "texture", "edram", "rt", "scaled"};
inline const char* BreakClassFor(const char* text) {
  if (!text) return nullptr;
  for (const char* c : kBreakClasses) {
    const char* a = text;
    const char* b = c;
    for (; *a && *a == *b; ++a, ++b) {
    }
    if (*a == 0 && *b == 0) return c;
  }
  return nullptr;
}

// The pass's copied bytes per class (design section 7): the D3D12 unit adds every copy it records, with its step; the
// start save's bytes (recorded at the tick's first BeginSubmission) are added with kStart. `clipped` (O7) is not a copy:
// the sum of the start save's and the pass's clipped bytes. kConst (fix round 1, review M1): the private constant
// copies (B3c), added with kSave. The shot readback (DOA4_UF_SHOTS swaps only) is not counted.
enum class CopyClass : uint32_t { kShm, kScaled, kTexture, kEdram, kRt, kDownscale, kConst, kCount };
enum class CopyStep : uint32_t { kStart, kSave, kRewind, kRestore };
struct CopyTally {
  uint64_t bytes[uint32_t(CopyClass::kCount)] = {};
  uint64_t start = 0;
  uint64_t clipped = 0;
  void Reset() { *this = CopyTally{}; }
  void Add(CopyClass c, CopyStep s, uint64_t b) {
    if (s == CopyStep::kStart) {
      start += b;
      return;
    }
    if (uint32_t(c) < uint32_t(CopyClass::kCount)) bytes[uint32_t(c)] += b;
  }
  void Clip(uint64_t b) { clipped += b; }
  uint64_t Of(CopyClass c) const { return uint32_t(c) < uint32_t(CopyClass::kCount) ? bytes[uint32_t(c)] : 0; }
  // The pass's copies including the private constant copies, excluding the shot readback, plus the tick's start save.
  uint64_t Total() const {
    uint64_t t = start;
    for (uint64_t b : bytes) t += b;
    return t;
  }
  // The csv cell copy_mb: Total() in MiB with 3 decimals.
  int Mib3(char* buf, size_t size) const { return MibText(Total(), buf, size); }
  // Fix round 1 (review M2): the unit's running totals over its passes (printed once at exit).
  void AddTally(const CopyTally& o) {
    for (uint32_t i = 0; i < uint32_t(CopyClass::kCount); ++i) bytes[i] += o.bytes[i];
    start += o.start;
    clipped += o.clipped;
  }
  static int MibText(uint64_t b, char* buf, size_t size) {
    return std::snprintf(buf, size, "%.3f", double(b) / 1048576.0);
  }
};

// At scale 2x2 (area 4), ScaledSpace is 2 GiB so only 1 scaled buffer exists (no heap aliasing between buffers).
// Aliasing barriers between distinct scaled buffers are only needed when > 1 scaled buffer slot exists.
constexpr bool ScaledNeedsAliasing(uint32_t area) { return ScaledBufferSlots(area) > 1; }

// Pure EDRAM-tile-to-pixel-row band for a single ownership range [start_tiles, end_tiles) on an RT with
// (base_tiles, pitch_tiles, tile_height_px, scale_y, rt_height_px). Mirrors RenderTargetCache::Transfer::
// GetRangeRectangles (including EDRAM wrap-around when a range straddles or sits below base_tiles).
// Expands [top_px, bottom_px) in place (`have_band` becomes true when non-empty).
inline constexpr uint32_t kEdramTileCount = 2048;
inline void AccumulateOwnedRtBand(uint32_t start_tiles, uint32_t end_tiles, uint32_t base_tiles, uint32_t pitch_tiles,
                                  uint32_t tile_height_px, uint32_t scale_y, uint32_t rt_height_px, bool& have_band,
                                  uint32_t& top_px, uint32_t& bottom_px) {
  if (start_tiles >= end_tiles || end_tiles > kEdramTileCount || pitch_tiles == 0 || tile_height_px == 0 ||
      scale_y == 0 || rt_height_px == 0) {
    return;
  }
  auto add_sub = [&](uint32_t s, uint32_t e) {
    if (s >= e) return;
    const uint32_t local_offset = s < base_tiles ? kEdramTileCount : 0u;
    const uint32_t local_start = local_offset + s - base_tiles;
    const uint32_t local_end = local_offset + e - base_tiles;
    const uint32_t rows_start = local_start / pitch_tiles;
    const uint32_t rows_end = (local_end + pitch_tiles - 1u) / pitch_tiles;
    const uint64_t row_px = uint64_t(tile_height_px) * scale_y;
    const uint32_t y0 = uint32_t(std::min<uint64_t>(uint64_t(rows_start) * row_px, rt_height_px));
    const uint32_t y1 = uint32_t(std::min<uint64_t>(uint64_t(rows_end) * row_px, rt_height_px));
    if (y0 >= y1) return;
    if (!have_band) {
      top_px = y0;
      bottom_px = y1;
      have_band = true;
    } else {
      top_px = std::min(top_px, y0);
      bottom_px = std::max(bottom_px, y1);
    }
  };
  if (start_tiles < base_tiles && end_tiles > base_tiles) {
    add_sub(start_tiles, base_tiles);
    add_sub(base_tiles, end_tiles);
  } else {
    add_sub(start_tiles, end_tiles);
  }
}

// Batch 4: true iff a D3D12 clear rect (left, top, right, bottom) completely covers an RT's owned EDRAM band
// [0..width, owned_top..owned_bottom). `num_rects == 0` always covers the entire RT.
constexpr bool ClearRectCoversBand(int32_t left, int32_t top, int32_t right, int32_t bottom, uint32_t width,
                                   uint32_t owned_top, uint32_t owned_bottom) {
  return width > 0 && owned_top < owned_bottom && left <= 0 && top <= int32_t(owned_top) &&
         right >= int32_t(width) && bottom >= int32_t(owned_bottom);
}

// Fix round 1 (review M2): the dev lines' class fields, in this order (the exit totals line and a shot swap's line).
inline int CopyTallyText(const CopyTally& t, char* buf, size_t size) {
  auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
  return std::snprintf(buf, size,
                       "shm %llu scaled %llu texture %llu edram %llu rt %llu downscale %llu const %llu start %llu "
                       "clipped %llu",
                       u(t.Of(CopyClass::kShm)), u(t.Of(CopyClass::kScaled)), u(t.Of(CopyClass::kTexture)),
                       u(t.Of(CopyClass::kEdram)), u(t.Of(CopyClass::kRt)), u(t.Of(CopyClass::kDownscale)),
                       u(t.Of(CopyClass::kConst)), u(t.start), u(t.clipped));
}

// ---- Vulkan replay helpers ----

// True when a Vulkan texture destination needs a start-save rewind before replaying tick N; textures that
// start the tick in UNDEFINED or TRANSFER_DST_OPTIMAL are freshly initialized/overwritten and need none.
constexpr bool VkTexNeedsStartRewind(bool starts_undefined, bool starts_transfer_dst) {
  return !starts_undefined && !starts_transfer_dst;
}

// Rounds `value` up to a multiple of `alignment` (arbitrary alignment, overflow-safe).
constexpr uint64_t AlignUpU64(uint64_t value, uint64_t alignment) {
  if (alignment <= 1) return value;
  const uint64_t rem = value % alignment;
  if (rem == 0) return value;
  const uint64_t add = alignment - rem;
  return value <= UINT64_MAX - add ? value + add : UINT64_MAX;
}

// Overflow-safe bounds check: true when [offset, offset + fixed_range) fits within `buffer_size`.
constexpr bool UboSliceFits(uint64_t offset, uint64_t fixed_range, uint64_t buffer_size) {
  return offset <= buffer_size && fixed_range <= buffer_size - offset;
}

// Caps the requested extra predicted passes (`allowed`) to the backend limit (`cap`).
constexpr uint32_t ClampExtraPasses(uint32_t allowed, uint32_t cap) { return std::min(allowed, cap); }

}  // namespace rex::gpu::unlocked
