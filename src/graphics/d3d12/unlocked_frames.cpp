// Unlocked frame rate, Stage 1 (plan Task 4): the D3D12 unit. See unlocked_frames.h. Phase B1: switches, latch,
// counters, start and exit lines, counting hook bodies, the dev unit (unlocked_dev.h). Phase B2 stage (3): kept lists,
// the reclaim hold, the capped frame-opening reclaims, the sampler reuse count.

#include "unlocked_frames.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <utility>

#include <fmt/format.h>

#include <rex/cvar.h>
#include <rex/graphics/d3d12/command_processor.h>
#include <rex/graphics/d3d12/deferred_command_list.h>
#include <rex/graphics/d3d12/render_target_cache.h>
#include <rex/graphics/d3d12/shader.h>
#include <rex/graphics/d3d12/shared_memory.h>
#include <rex/graphics/d3d12/texture_cache.h>
#include <rex/graphics/flags.h>
#include <rex/graphics/unlocked/const_copies.h>
#include <rex/graphics/unlocked/pairing.h>
#include <rex/graphics/unlocked/pass_rules.h>
#include <rex/graphics/unlocked/predict_math.h>
#include <rex/graphics/unlocked/reclaim.h>
#include <rex/logging.h>
#include <rex/ui/d3d12/d3d12_presenter.h>

#include "unlocked_dev.h"

// The product switch (plan "Switches"): 60 off, 120 on, any other value off with one log line. Read once, at the
// unit's first use (the latch); kInitOnly only makes the F4 overlay draw it disabled.
REXCVAR_DEFINE_INT32(unlocked_frame_rate, 60, "GPU",
                     "Unlocked frame rate (Stage 1): 60 = off; 120 = one predicted picture between the game's ticks. "
                     "Read once at start.")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);

// Dev only (decision D10): the damping amount, 0..1, latched the same way.
REXCVAR_DEFINE_DOUBLE(unlocked_damp, 1.0, "GPU",
                      "Unlocked frame rate, dev only: damping of reversing draws, 0..1. Read once at start.")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);

// Read for the echo line only, as the renderer reads them.
// present_vsync (src/ui/d3d12/d3d12_presenter.cpp) is read through the presenter (WantsUIThreadPresentation).
REXCVAR_DECLARE(bool, present_before_vblank_wait);          // src/graphics/command_processor.cpp
REXCVAR_DECLARE(bool, d3d12_readback_resolve);             // src/graphics/d3d12/command_processor.cpp
REXCVAR_DECLARE(bool, d3d12_submit_on_primary_buffer_end);  // src/graphics/d3d12/command_processor.cpp

namespace rex::graphics::d3d12::unlocked {

namespace neutral = ::rex::graphics::unlocked;

namespace {

inline void CountHook() { neutral::g_hooks.fetch_add(1, std::memory_order_relaxed); }

struct LatchState {
  int32_t cvar_value = 60;
  bool offered = true;
  bool enabled = false;
  double damp_value = 1.0;
  double damp = 1.0;
  bool damp_refused = false;
  dev::Switches sw;
  double qpc_cost_ns = -1.0;  // B3c (5c): one StampNow (QueryPerformanceCounter) call, timed at the latch
};

// Read once, at the first call (Start, in SetupContext); thread-safe initialisation. Allocates nothing.
const LatchState& Latch() {
  static const LatchState latch = [] {
    LatchState l;
    l.cvar_value = REXCVAR_GET(unlocked_frame_rate);
    const neutral::RateChoice choice = neutral::ChooseRate(l.cvar_value);
    l.offered = choice.offered;
    l.enabled = choice.rate == neutral::Rate::k120;
    l.damp_value = REXCVAR_GET(unlocked_damp);
    l.damp_refused = !(l.damp_value >= 0.0 && l.damp_value <= 1.0);  // also NaN
    l.damp = l.damp_refused ? 1.0 : l.damp_value;
    l.sw = dev::ParseSwitches();
    if (neutral::Instrumented()) {
      // B3c (5c): the price of the capture stamps: 1,000 back-to-back StampNow calls (QueryPerformanceCounter), once.
      const int64_t a = neutral::StampNow();
      for (int i = 0; i < 1000; ++i) (void)neutral::StampNow();
      const int64_t b = neutral::StampNow();
      l.qpc_cost_ns = double(b - a) * 1e9 / double(neutral::StampFrequency()) / 1000.0;
    }
    return l;
  }();
  return latch;
}

// The pass's counts for the rate-120 exit line (stage (3): fight_ticks, kept, hold_waits, reclaim_deferred,
// sampler_reuse and the stand-downs move).
struct Counts {
  uint64_t fight_ticks = 0;  // swaps from DOA4_UF_FROM on whose scene gate was true
  uint64_t before_from = 0;  // fix round 1 (B-m1, SDK-M2): MakePredicted calls below DOA4_UF_FROM (dev), any gate
  uint64_t made = 0;
  // presented, late, dropped, longest_gap: no writer before Task 7; the exit line prints `-` for them (B-m2).
  uint64_t presented = 0;
  uint64_t late = 0;
  uint64_t dropped = 0;
  uint64_t longest_gap = 0;
  uint64_t kept = 0;              // ticks whose lists were kept (at least one list)
  uint64_t hold_waits = 0;        // waits for a pass at the next kept tick's first BeginSubmission
  uint64_t wait_failed = 0;       // fix round 1 (A-M5): WaitPass false at StartTick or at a shot (not the exit wait)
  uint64_t reclaim_deferred = 0;  // frame openings whose reclaim cap was below frame_completed (once per opening)
  // Bindless sampler heap overflow reuses while a pass was in flight (Q6; NoteSamplerHeapReuse with PassInFlight()).
  // A reuse while a kept tick is recorded is counted as passblock sampler_reused instead (fix round 1, B-m1).
  uint64_t sampler_reuse = 0;
  // Task 5 pre-flight A-M1: release blocks HoldReclaim skipped while the recording tick was kept with a list handed
  // over (HoldMachine::held_in_tick, copied at each HoldReclaim). Last field of the exit line.
  uint64_t held_in_tick = 0;
  uint64_t standdown[neutral::kStandDownCount] = {};
  uint64_t passblock[neutral::kPassBlockCount] = {};  // fix round 1 (B-m1): stand-downs per PassBlock, in LogBlock
};

// ---- stage (3): what a kept tick keeps ----

// One kept list: the stream copied before its real Execute, the readback set at its EndSubmission and the R10 drop set
// (ported from the spike's KeptList and Keep, mx@9d961717:796-805 and 2712-2736; the drop set is taken at keep time
// with the spike's replay-time test, mx@9d961717:5724-5752, less its step-time union, which is stage (4)'s).
struct KeptList {
  std::vector<uintmax_t> stream;
  std::vector<ID3D12Resource*> readback;  // compared only, never dereferenced
  std::vector<size_t> drops;              // header positions (stream elements) of the commands the pass leaves out
  bool is_swap = false;
};

// R12: per (resource, subresource) the first StateBefore (start) and the last StateAfter (end) over the tick's kept
// lists (ported from the spike's StateRec and WalkKept, mx@9d961717:3337-3344 and 3360-3431).
struct StateRec {
  ID3D12Resource* resource = nullptr;  // compared only, never dereferenced
  UINT subresource = 0;
  D3D12_RESOURCE_STATES start = D3D12_RESOURCE_STATE_COMMON;
  D3D12_RESOURCE_STATES end = D3D12_RESOURCE_STATE_COMMON;
};

// A draw of a kept tick: the vertex float constants' buffer it binds (ruling Q2), as last noted; NoteVertexConstants
// runs only when the buffer is re-requested, so later draws keep the last pair (V38 concern 1).
// B3c (brief rev 2 M1): with the block's size and its bound address (resource GPU VA + offset, derived at the note);
// `block` is false when no NoteVertexConstants ran before the draw in this tick (a note of an earlier tick is not
// used: (5b) counts the draw `no_block`).
struct DrawNote {
  ID3D12Resource* cb_resource = nullptr;
  size_t cb_offset = 0;
  size_t cb_size = 0;
  D3D12_GPU_VIRTUAL_ADDRESS cb_address = 0;
  bool block = false;
  uint32_t list = 0;  // the kept list the draw is recorded in (its index in the tick)
};

// B3c (5a): the twelve predicted registers c21-c24, c50-c57 in pairing.h's order (the spike's kPredRegs).
inline constexpr uint32_t kPredRegs[neutral::kPredRegCount] = {21, 22, 23, 24, 50, 51, 52, 53, 54, 55, 56, 57};

// B3c (5a): one draw's capture (design 5 and 6): the key, the twelve registers' bits as copied from the register file
// (mx@9d961717:1528-1532), the used mask (GetPackedFloatConstantIndex != UINT32_MAX) and each register's packed index
// in the draw's block (UINT32_MAX when unused or at or past the block's float4 count, mx@9d961717:2664-2668). Index i
// of a slot's `draws` is index i of the tick's `KeptTick::draws`.
struct DrawCap {
  neutral::DrawKey key = {};
  float regs[neutral::kPredRegCount * 4] = {};
  uint16_t used = 0;
  uint32_t packed[neutral::kPredRegCount] = {};
};

// B3c (5a): the captures of ticks N, N-1 and N-2 (slot swap % 3), kept across CloseTick. A slot is valid only for the
// swap number it was filled for (UINT32_MAX: none).
struct CaptureSlot {
  uint32_t swap = UINT32_MAX;
  std::vector<DrawCap> draws;
};
inline constexpr uint32_t kCaptureSlots = 3;
inline constexpr size_t kCaptureReserve = 4096;  // reserved once per slot (design 6: about 4,000 draws a tick)

struct KeptTick {
  uint32_t swap = 0;          // the tick's number (the IssueSwap that closes it)
  uint64_t first_frame = 0;   // frame_current_ at its first BeginSubmission (the frame its pages are tagged with)
  uint32_t lists = 0;         // entries of `kept` in use (the rest keep their capacity)
  std::vector<KeptList> kept;
  std::vector<StateRec> states;
  std::vector<DrawNote> draws;
  bool malformed = false;     // a stream whose walk failed
  bool mixed = false;         // a resource whose barriers mix ALL_SUBRESOURCES with single subresources (R12 refuses)
  bool cache_clear = false;   // R11: a cache clear at this tick's frame close; no pass
  bool swap_tail_set = false;  // Q5: where the swap pass starts (list index, stream elements)
  uint32_t swap_tail_list = 0;
  size_t swap_tail_elements = 0;
  bool sampler_reused = false;  // Q6: the overflow reuse ran while this tick was recorded
  std::vector<neutral::GuestRange> ranges;  // B3b: the tick's resolve and memexport ranges (NoteRange)
  // Task 5b (V97 O1): the tick's resolve extents at scale > 1 (NoteRange scaled = true), unscaled addresses; their
  // bytes live in the texture cache's scaled resolve buffers (the `scaled` class). Empty at scale 1.
  std::vector<neutral::GuestRange> scaled_ranges;
};

// Task 5b: one copy of the scaled class between scaled buffer `buffer` (at `offset`) and a unit buffer (at `packed`
// for the end save and its restore, `start_packed` for the rewind from the start save); `slot` indexes ScaledBuf.
struct ScaledCopy {
  uint32_t buffer = 0;
  uint32_t slot = 0;
  uint64_t offset = 0;
  uint64_t length = 0;
  uint64_t packed = 0;
  uint64_t start_packed = 0;
};

// Task 5b: a scaled buffer the class copies through, with its states after S_end -> S_start and after the replay.
struct ScaledBuf {
  uint32_t buffer = 0;
  ID3D12Resource* resource = nullptr;
  D3D12_RESOURCE_STATES start = D3D12_RESOURCE_STATE_COMMON;
  D3D12_RESOURCE_STATES end = D3D12_RESOURCE_STATE_COMMON;
};

// B3b (Q3): an RT of the RTC, as RtcAccess reads it.
struct RtInfo {
  ID3D12Resource* resource = nullptr;
  SIZE_T draw = 0;  // descriptor_draw's CPU handle (RTV or DSV); 0 when absent
  SIZE_T load = 0;  // descriptor_load_separate's (transfers and drawn clears use it when present)
  D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;  // the RTC's tracked state now
};

// B3b: one texture subresource the pass saves (and, from (4b-ii), rewinds), at footprint.Offset of a unit buffer.
struct TexItem {
  ID3D12Resource* resource = nullptr;  // alive under the hold
  UINT sub = 0;
  UINT state_sub = 0;  // the subresource of its R12 record (ALL_SUBRESOURCES or sub)
  D3D12_RESOURCE_STATES start = D3D12_RESOURCE_STATE_COMMON;
  D3D12_RESOURCE_STATES end = D3D12_RESOURCE_STATE_COMMON;
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint = {};
  uint64_t start_offset = 0;  // (4b-ii) its start copy's footprint offset in the start buffer
  uint64_t bytes = 0;         // Task 5b: GetCopyableFootprints' total (the copy_mb tally)
};

// B3b: an RT (or the EDRAM buffer) the pass saves whole.
struct WholeItem {
  ID3D12Resource* resource = nullptr;
  ID3D12Resource* copy = nullptr;  // the unit's copy (an RtCopy's, or save_edram)
  D3D12_RESOURCE_STATES start = D3D12_RESOURCE_STATE_COMMON;
  D3D12_RESOURCE_STATES end = D3D12_RESOURCE_STATE_COMMON;
  bool buffer = false;  // the EDRAM buffer: CopyBufferRegion of `bytes`
  uint64_t bytes = 0;
  uint64_t tally = 0;  // Task 5b: the bytes one copy moves (the copy_mb tally; RTs: their copyable total, Dev only)
};

// B3b (brief rev 2 B1): a resource whose barriers come after the swap-tail mark: the state the replay up to the mark
// leaves it in (the StateBefore of its first barrier after the mark) and its S_end.
struct TailItem {
  ID3D12Resource* resource = nullptr;
  UINT sub = 0;
  D3D12_RESOURCE_STATES at_mark = D3D12_RESOURCE_STATE_COMMON;
  D3D12_RESOURCE_STATES end = D3D12_RESOURCE_STATE_COMMON;
};

// B3b (4b-ii, M4): a texture destination of tick N-1 held (a reference) from its close until tick N's start save and
// pass are complete, so a pointer match with tick N's destinations is an identity match (as the spike's TexNote).
struct StartTex {
  Microsoft::WRL::ComPtr<ID3D12Resource> resource;
  UINT sub = 0;
  UINT state_sub = 0;
  D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;  // its last StateAfter in tick N-1 (its state now)
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint = {};          // in the start buffer
};

// B3b: the pass's working sets, reused every pass (capacity kept).
struct PassScratch {
  std::vector<RtInfo> rts;
  std::vector<WholeItem> wholes;
  std::vector<TexItem> texs;
  std::vector<TailItem> tail;
  std::vector<D3D12_RESOURCE_BARRIER> to, back;
  std::vector<neutral::GuestRange> ranges_in;
  std::vector<neutral::MergedRange> ranges;
  std::vector<ID3D12Resource*> readback_now;
  // Task 5b: the scaled class's merged extents, their copies, the buffers they use, the committed-heap table (refilled
  // in place, O7) and SplitScaledSpan's pieces of one span.
  std::vector<neutral::GuestRange> scaled_in;
  std::vector<neutral::MergedRange> scaled;
  std::vector<ScaledCopy> scaled_copies;
  std::vector<ScaledBuf> scaled_bufs;
  std::vector<uint8_t> heaps;
  std::vector<neutral::ScaledPiece> pieces;
  std::vector<neutral::ScaledPlaced> placed;  // fix round 1 (review M5): PlaceScaledRange's output, refilled in place
};

// ---- B3b (4a): the pass's own objects (design 2, I4: never the base's allocators or lists) ----
// Created on first need, only from Enabled() hooks (MakePredicted, StartTick); each creation counted in g_allocations.
// Released in AtExit only, after one wait on the unit's fence (brief rev 2 M2). Every buffer and the image is grown or
// recreated only when the last pass that used it is complete: the pass of a kept tick is recorded only after the
// previous one is complete (StartTick's hold wait), and MakePredicted checks it again before recording.
using Microsoft::WRL::ComPtr;

struct UnitBuffer {
  ComPtr<ID3D12Resource> resource;
  uint64_t size = 0;
};

struct RtCopy {
  ID3D12Resource* rt = nullptr;  // compared only; the RT lives as long as the RTC (no reclaim outside R11)
  ComPtr<ID3D12Resource> copy;   // same description; rests in COPY_DEST
  uint64_t bytes = 0;  // fix round 1 (review M2): the copyable total, read once at creation under Dev() (copy_mb tally)
};

struct PassObjects {
  ID3D12Device* device = nullptr;
  ComPtr<ID3D12Fence> fence;
  neutral::FenceMarks marks;  // last_signal (pass or start save: the hold waits for it), last_pass (reuse, m2)
  ComPtr<ID3D12CommandAllocator> allocator;        // the pass's lists
  ComPtr<ID3D12CommandAllocator> start_allocator;  // the start save's list (M4)
  std::vector<ComPtr<ID3D12GraphicsCommandList>> lists;
  ComPtr<ID3D12GraphicsCommandList> start_list;
  ComPtr<ID3D12DescriptorHeap> heap;  // shader-visible CBV/SRV/UAV: the swap pass's own descriptors (Q5)
  UINT heap_increment = 0;
  ComPtr<ID3D12Resource> image;  // the unit's image: R10G10B10A2_UNORM at the guest output's size, rests in UAV
  uint32_t image_width = 0;
  uint32_t image_height = 0;
  UnitBuffer save_resolve, start_resolve, save_texture, start_texture, save_edram, readback;
  UnitBuffer save_scaled, start_scaled, save_downscale;  // Task 5b: the scaled class (i) and (ii)
  std::vector<RtCopy> rt_copies;
  // B3c (5b): the private constant copies (default heap, created COMMON) and the ring of predicted rows (upload heap,
  // mapped once per size; the CPU only writes it, one memcpy per tick, never reads it back: design 5, m7).
  UnitBuffer const_copy, const_ring;
  uint8_t* ring_map = nullptr;
  uint64_t ring_mapped_size = 0;
};

// B3c (5b): one CopyBufferRegion into the private copies: from the kept pool page (`src`, a pool span of SplitBlock)
// or from the ring (a ring run of SplitBlock).
struct CopyCmd {
  bool ring = false;
  ID3D12Resource* src = nullptr;  // the pool page (alive under the hold); null for a ring run
  uint64_t dst = 0;               // offset in const_copy
  uint64_t src_offset = 0;        // offset in the pool page or in the ring
  uint64_t bytes = 0;
};

// B3c (5b): a kept address with a private copy (sorted by `kept`); `dst` is its offset in const_copy, `copy` its GPU
// address once the buffer exists.
struct CopyMapEntry {
  D3D12_GPU_VIRTUAL_ADDRESS kept = 0;
  uint64_t dst = 0;
  D3D12_GPU_VIRTUAL_ADDRESS copy = 0;
};

// B3c: the prediction's counts for the exit dev line.
struct PredCounts {
  uint64_t ticks = 0;  // ticks where pairing ran
  uint64_t paired = 0;
  uint64_t redirected = 0;  // binds of the vertex float root bound to a copy
  uint64_t conflict = 0;
  uint64_t unpaired = 0;
  uint64_t no_block = 0;
  uint64_t no_rows = 0;
  uint64_t noprevtick = 0;
  uint64_t copies = 0;  // CopyBufferRegion calls into the copies, total
  uint64_t split_refused = 0;
  uint64_t pass_done_waited = 0;
  uint64_t pass_done_late = 0;
};

inline constexpr UINT kHeapSize = 8;  // apply-gamma: destination, source, ramp; FXAA: destination, source

// GPU command thread state.
struct UnitState {
  Counts counts;
  uint64_t scene_prev = neutral::kSceneWordDefault;
  bool first_swap_done = false;
  bool pass_not_built_logged = false;
  // Stage (3). A tick runs from its first BeginSubmission to the MakePredicted of the IssueSwap that closes it.
  D3D12CommandProcessor* cp = nullptr;  // the processor (set at every OnBeginSubmission; one per run)
  bool tick_started = false;            // the tick being recorded has had its first BeginSubmission
  bool tick_kept = false;               // ... and is kept: its lists are copied and the hold covers it
  uint32_t closed_through = UINT32_MAX;  // the last tick MakePredicted closed (none yet: the next is 0)
  KeptTick tick;
  bool unclosed_logged = false;
  // The hold (R2, design 2) of a closed kept tick: until its pass is seen complete at a BeginSubmission. Its decisions
  // (pass_hold, release_once, held_in_tick) are reclaim.h's HoldMachine (Task 5 pre-flight A-M1); the fence is here.
  neutral::HoldMachine hold;
  uint64_t pass_fence = 0;        // the pass's fence value; 0 = no pass made (complete)
  uint64_t pass_first_frame = 0;  // the closed tick's first frame (ruling M6's F_safe)
  ID3D12Fence* pass_fence_object = nullptr;  // the unit's fence (stage (4) creates it; none in stage (3))
  neutral::OpeningCounter openings;
  // Readback buffers released while a kept tick is recorded, with the open list's length then (R10, review I1).
  std::vector<std::pair<ID3D12Resource*, size_t>> released_pending;
  // Q2: the vertex float constants' buffer as last noted.
  ID3D12Resource* vc_resource = nullptr;
  size_t vc_offset = 0;
  // B3c (5a, M1): its size and bound address, and the tick it was noted in (tick_gen at the note).
  size_t vc_size = 0;
  D3D12_GPU_VIRTUAL_ADDRESS vc_address = 0;
  uint64_t vc_gen = 0;
  uint64_t tick_gen = 0;  // advanced at every tick's StartTick (kept or not); 0 = before the first tick
  CaptureSlot caps[kCaptureSlots];
  // B3c (5b): the N -> N-1 partner arrays (slot swap & 1) with the swap each was computed at (brief rev 2 M3).
  std::vector<uint32_t> partners[2];
  uint32_t partners_swap[2] = {UINT32_MAX, UINT32_MAX};
  std::vector<neutral::DrawConsts> views[3];  // N, N-1, N-2: built at (5b), after the tick's last OnDraw (m3)
  std::vector<neutral::CopyDraw> copy_draws;
  std::vector<uint32_t> copy_order;
  std::vector<neutral::CopyDef> copy_defs;
  std::vector<neutral::CopyPiece> pieces;
  std::vector<uint32_t> pred_bits;  // 48 per draw of N
  std::vector<float> draw_steps;    // DrawStep per draw of N (paired draws only are read)
  std::vector<uint8_t> ring_stage;  // the tick's predicted rows, 16 bytes each, in the ring's order (m7)
  std::vector<CopyCmd> copy_cmds;
  std::vector<CopyMapEntry> copy_map;
  UINT vc_root = UINT_MAX;  // the vertex float constants' root parameter of this pass
  PredCounts pred;
  bool noprev_logged = false;
  // B3c: this tick's csv cells from (5b) (m4: empty when pairing did not run).
  struct TickPred {
    bool ran = false;
    uint32_t paired = 0, held = 0;
    bool have_camera = false;
    float camera_step = 0.0f;
    bool have_max_step = false;
    float max_draw_step = 0.0f;
    bool have_reversing = false;
    uint32_t reversing = 0;
  } tick_pred;
  // B3c (5c): StampNow ticks inside the capture bodies of the recording tick (capture_cpu_ms), the shot-swap wait of
  // this MakePredicted (excluded from pass_cpu_ms), and the pass whose completion pass_done_ms waits for.
  int64_t capture_ticks = 0;
  int64_t shot_wait_ticks = 0;
  bool done_pending = false;
  uint64_t done_fence = 0;
  uint32_t done_swap = 0;
  int64_t done_ref = 0;  // StampNow of swap done_swap's real refresh (AfterRefresh)
  // B3b.
  PassObjects obj;
  uint32_t block_logged = 0;  // PassBlock bits whose game-log line was written (once each)
  bool wait_failed_logged = false;  // fix round 1 (A-M5): the `pass wait failed` game-log line was written
  SwapInputs swap_in;               // as handed over by this swap's refresher
  uint32_t swap_in_swap = UINT32_MAX;  // the swap they belong to
  PassScratch scratch;
  bool break_logged = false;
  // (4b-ii, brief rev 2 M4): carried across CloseTick for the next kept tick's start save.
  std::vector<neutral::GuestRange> carry_ranges[2];  // ticks N-2 and N-1 (slot swap & 1)
  uint32_t carry_ranges_swap[2] = {UINT32_MAX, UINT32_MAX};
  // Ticks N-2 and N-1's texture destinations (slot swap & 1), held from their close (fix round 1, I1).
  std::vector<StartTex> carry_tex[2];
  uint32_t carry_tex_swap[2] = {UINT32_MAX, UINT32_MAX};
  std::vector<neutral::TexKey> keys_newer, keys_older, keys_have, keys_need;
  std::vector<neutral::TexPick> picks;
  // The start save taken at the recording tick's first BeginSubmission.
  uint32_t start_swap = UINT32_MAX;  // the tick it belongs to (UINT32_MAX: none)
  bool start_over_cap = false;
  std::vector<neutral::MergedRange> start_ranges;
  std::vector<StartTex> start_tex;  // held until the next StartTick (after its hold wait)
  // Task 5b: ticks N-2 and N-1's scaled extents (slot swap & 1, carried with carry_ranges and its swap numbers), the
  // start save's merged scaled extents, whether it left any of their bytes out (a clip or a refusal: a pass with scaled
  // extents then stands down, start save missing), and the start list's copied and clipped bytes (the dev line).
  std::vector<neutral::GuestRange> carry_scaled[2];
  std::vector<neutral::MergedRange> start_scaled;
  bool start_scaled_incomplete = false;
  uint64_t start_copied = 0;
  uint64_t start_clipped = 0;
  neutral::CopyTally tally;  // the pass's copied bytes per class (pass_rules.h; the dev line and copy_mb)
  // Fix round 1 (review M2): every made pass's tally summed (Dev only, after pass_cpu_ms is read), one line at exit.
  neutral::CopyTally copied;
  uint64_t copied_passes = 0;
};

UnitState& St() {
  static UnitState s;
  return s;
}

bool Dev() { return Instrumented(); }

// B3c (5c): StampNow time inside a capture body past its predicates, with Instrumented() only (two stamps a body; the
// price is logged as qpc_cost_ns). Rate 60 never reaches one (the bodies return at Enabled()).
struct CaptureStamp {
  bool on = Dev();
  int64_t start = on ? neutral::StampNow() : 0;
  ~CaptureStamp() {
    if (on) St().capture_ticks += neutral::StampNow() - start;
  }
};

inline double StampMs(int64_t ticks) { return double(ticks) * 1000.0 / double(neutral::StampFrequency()); }

// B3c (5c, brief rev 2 M4): the first moment the unit knows the pass of swap done_swap is complete: pass_done_ms =
// now minus that swap's real refresh, into its row while the row is not written; else counted late. Fix round 1
// (V68, V70): this is the first poll after completion, an upper bound that equals the vblank wait with early present
// (no poll runs inside the wait loop); never a C input. The pass's own completion is pass_end_ms (GPU time on).
void NotePassDone(bool waited) {
  UnitState& s = St();
  if (!s.done_pending) return;
  s.done_pending = false;
  const int64_t now = neutral::StampNow();
  if (waited) ++s.pred.pass_done_waited;
  if (dev::Row* r = dev::OpenRow(s.done_swap)) {
    r->have_pass_done = true;
    r->pass_done_ms = StampMs(now - s.done_ref);
  } else {
    ++s.pred.pass_done_late;
  }
}

// B3a: the unit's end, once (defined before AtExit).
bool g_finished = false;  // GPU command thread only
void Finish(D3D12CommandProcessor& cp);
void ShutdownStart();

// g_allocations at every growth of a unit vector (an allocation happened when the capacity moved).
template <typename V>
void Grew(const V& v, size_t capacity_before) {
  if (v.capacity() != capacity_before) dev::CountAlloc();
}

}  // namespace

// A kept stream's commands, read with DeferredCommandList's private kinds and argument structs (a friend of it,
// deferred_command_list.h `// unlocked`). Ported from the spike's MxListAccess (Walk, Scan and ExecuteFiltered's R10
// filter, mx@9d961717:347-404, 411-452, 511-575).
struct ListAccess {
  using L = DeferredCommandList;
  using C = L::Command;
  static constexpr uint32_t kKinds = uint32_t(C::kInsertDebugMarker) + 1;

  // One walk at keep time. is_readback(resource, at): R10's test for a copy destination whose command header sits at
  // element `at`; is_builtin(resource): the built-in index buffer (K5, D3DCopyResource only). on_drop(at) for each
  // command the pass leaves out (those copies, and every query command); on_barrier(transition) for each transition
  // barrier in stream order. False when the stream is malformed (a header past the end, or an unknown kind).
  template <typename IsReadback, typename IsBuiltin, typename OnDrop, typename OnBarrier>
  static bool Classify(const std::vector<uintmax_t>& stream, IsReadback&& is_readback, IsBuiltin&& is_builtin,
                       OnDrop&& on_drop, OnBarrier&& on_barrier) {
    const uintmax_t* p = stream.data();
    size_t left = stream.size();
    while (left != 0) {
      if (left < L::kCommandHeaderSizeElements) return false;
      const size_t at = size_t(p - stream.data());
      const L::CommandHeader& header = *reinterpret_cast<const L::CommandHeader*>(p);
      p += L::kCommandHeaderSizeElements;
      left -= L::kCommandHeaderSizeElements;
      if (header.arguments_size_elements > left || uint32_t(header.command) >= kKinds) return false;
      switch (header.command) {
        case C::kD3DCopyBufferRegion:
          if (is_readback(reinterpret_cast<const L::D3DCopyBufferRegionArguments*>(p)->dst_buffer, at)) on_drop(at);
          break;
        case C::kD3DCopyResource: {
          ID3D12Resource* dst = reinterpret_cast<const L::D3DCopyResourceArguments*>(p)->dst_resource;
          if (is_readback(dst, at) || is_builtin(dst)) on_drop(at);
        } break;
        case C::kCopyTexture:
          if (is_readback(reinterpret_cast<const L::CopyTextureArguments*>(p)->dst.pResource, at)) on_drop(at);
          break;
        case C::kD3DCopyTextureRegion:
          if (is_readback(reinterpret_cast<const L::D3DCopyTextureRegionArguments*>(p)->dst.pResource, at)) {
            on_drop(at);
          }
          break;
        case C::kD3DBeginQuery:
        case C::kD3DEndQuery:
        case C::kD3DResolveQueryData:
          on_drop(at);  // R10: query data
          break;
        case C::kD3DResourceBarrier: {
          if (header.arguments_size_elements == 0) return false;
          const UINT n = *reinterpret_cast<const UINT*>(p);
          const size_t barriers_at = ::rex::align(sizeof(UINT), alignof(D3D12_RESOURCE_BARRIER));
          if (barriers_at + size_t(n) * sizeof(D3D12_RESOURCE_BARRIER) >
              size_t(header.arguments_size_elements) * sizeof(uintmax_t)) {
            return false;
          }
          const D3D12_RESOURCE_BARRIER* b =
              reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(reinterpret_cast<const uint8_t*>(p) + barriers_at);
          for (UINT i = 0; i < n; ++i) {
            if (b[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) on_barrier(b[i].Transition);
          }
        } break;
        default:
          break;
      }
      p += header.arguments_size_elements;
      left -= header.arguments_size_elements;
    }
    return true;
  }

  // B3b: one walk of a kept stream up to `limit` elements (commands whose header sits at or past it are left out) for
  // the pass's plan: on_rt_handle(SIZE_T) for every RTV/DSV handle bound or cleared; on_write(resource) for every copy
  // destination and UAV clear target; on_tex_dest(location) for every D3DCopyTextureRegion destination;
  // on_barrier(at, transition) for every transition barrier. False when malformed.
  template <typename OnRtHandle, typename OnWrite, typename OnTexDest, typename OnBarrier>
  static bool Scan(const std::vector<uintmax_t>& stream, size_t limit, OnRtHandle&& on_rt_handle, OnWrite&& on_write,
                   OnTexDest&& on_tex_dest, OnBarrier&& on_barrier) {
    const uintmax_t* p = stream.data();
    size_t left = stream.size();
    while (left != 0) {
      if (left < L::kCommandHeaderSizeElements) return false;
      const size_t at = size_t(p - stream.data());
      if (at >= limit) break;
      const L::CommandHeader& header = *reinterpret_cast<const L::CommandHeader*>(p);
      p += L::kCommandHeaderSizeElements;
      left -= L::kCommandHeaderSizeElements;
      if (header.arguments_size_elements > left || uint32_t(header.command) >= kKinds) return false;
      switch (header.command) {
        case C::kD3DClearDepthStencilView:
          on_rt_handle(reinterpret_cast<const L::ClearDepthStencilViewHeader*>(p)->depth_stencil_view.ptr);
          break;
        case C::kD3DClearRenderTargetView:
          on_rt_handle(reinterpret_cast<const L::ClearRenderTargetViewHeader*>(p)->render_target_view.ptr);
          break;
        case C::kD3DClearUnorderedAccessViewUint:
          on_write(reinterpret_cast<const L::ClearUnorderedAccessViewHeader*>(p)->resource);
          break;
        case C::kD3DCopyBufferRegion:
          on_write(reinterpret_cast<const L::D3DCopyBufferRegionArguments*>(p)->dst_buffer);
          break;
        case C::kD3DCopyResource:
          on_write(reinterpret_cast<const L::D3DCopyResourceArguments*>(p)->dst_resource);
          break;
        case C::kCopyTexture:
          on_write(reinterpret_cast<const L::CopyTextureArguments*>(p)->dst.pResource);
          break;
        case C::kD3DCopyTextureRegion: {
          const D3D12_TEXTURE_COPY_LOCATION& dst = reinterpret_cast<const L::D3DCopyTextureRegionArguments*>(p)->dst;
          on_write(dst.pResource);
          on_tex_dest(dst);
        } break;
        case C::kD3DOMSetRenderTargets: {
          const auto& args = *reinterpret_cast<const L::D3DOMSetRenderTargetsArguments*>(p);
          const UINT n = args.rts_single_handle_to_descriptor_range ? (args.num_render_target_descriptors ? 1 : 0)
                                                                    : args.num_render_target_descriptors;
          for (UINT i = 0; i < n; ++i) on_rt_handle(args.render_target_descriptors[i].ptr);
          if (args.depth_stencil) on_rt_handle(args.depth_stencil_descriptor.ptr);
        } break;
        case C::kD3DResourceBarrier: {
          if (header.arguments_size_elements == 0) return false;
          const UINT n = *reinterpret_cast<const UINT*>(p);
          const size_t barriers_at = ::rex::align(sizeof(UINT), alignof(D3D12_RESOURCE_BARRIER));
          if (barriers_at + size_t(n) * sizeof(D3D12_RESOURCE_BARRIER) >
              size_t(header.arguments_size_elements) * sizeof(uintmax_t)) {
            return false;
          }
          const D3D12_RESOURCE_BARRIER* b =
              reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(reinterpret_cast<const uint8_t*>(p) + barriers_at);
          for (UINT i = 0; i < n; ++i) {
            if (b[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) on_barrier(at, b[i].Transition);
          }
        } break;
        default:
          break;
      }
      p += header.arguments_size_elements;
      left -= header.arguments_size_elements;
    }
    return true;
  }

  // B3b (brief rev 2 M5): DeferredCommandList::Execute on a kept copy, ported from the spike's
  // MxListAccess::ExecuteFiltered (mx@9d961717:469-575), up to `limit` elements. drop(at, destination) decides each
  // copy (R10: the keep-time header set and, from (4b-ii), the replay-time readback set); the three query commands are
  // always left out; debug markers are left out (no picture effect). cbv(draw, root, address) gives the address a
  // graphics root CBV binds, `draw` counting the draws recorded so far (PassConstantsFor). False when malformed.
  template <typename Resolve, typename Drop, typename Cbv>
  static bool Execute(const std::vector<uintmax_t>& stream, size_t limit, ID3D12GraphicsCommandList* l,
                      ID3D12GraphicsCommandList1* l1, Resolve&& resolve, Drop&& drop, Cbv&& cbv, uint32_t& draw) {
    const uintmax_t* p = stream.data();
    size_t left = stream.size();
    ID3D12PipelineState* pipeline = nullptr;
    while (left != 0) {
      if (left < L::kCommandHeaderSizeElements) return false;
      const size_t at = size_t(p - stream.data());
      if (at >= limit) break;
      const L::CommandHeader& header = *reinterpret_cast<const L::CommandHeader*>(p);
      p += L::kCommandHeaderSizeElements;
      left -= L::kCommandHeaderSizeElements;
      if (header.arguments_size_elements > left || uint32_t(header.command) >= kKinds) return false;
      switch (header.command) {
        case C::kD3DClearDepthStencilView: {
          auto& a = *reinterpret_cast<const L::ClearDepthStencilViewHeader*>(p);
          l->ClearDepthStencilView(a.depth_stencil_view, a.clear_flags, a.depth, a.stencil, a.num_rects,
                                   a.num_rects ? reinterpret_cast<const D3D12_RECT*>(&a + 1) : nullptr);
        } break;
        case C::kD3DClearRenderTargetView: {
          auto& a = *reinterpret_cast<const L::ClearRenderTargetViewHeader*>(p);
          l->ClearRenderTargetView(a.render_target_view, a.color_rgba, a.num_rects,
                                   a.num_rects ? reinterpret_cast<const D3D12_RECT*>(&a + 1) : nullptr);
        } break;
        case C::kD3DClearUnorderedAccessViewUint: {
          auto& a = *reinterpret_cast<const L::ClearUnorderedAccessViewHeader*>(p);
          l->ClearUnorderedAccessViewUint(a.view_gpu_handle_in_current_heap, a.view_cpu_handle, a.resource,
                                          a.values_uint, a.num_rects,
                                          a.num_rects ? reinterpret_cast<const D3D12_RECT*>(&a + 1) : nullptr);
        } break;
        case C::kD3DCopyBufferRegion: {
          auto& a = *reinterpret_cast<const L::D3DCopyBufferRegionArguments*>(p);
          if (!drop(at, static_cast<const ID3D12Resource*>(a.dst_buffer))) {
            l->CopyBufferRegion(a.dst_buffer, a.dst_offset, a.src_buffer, a.src_offset, a.num_bytes);
          }
        } break;
        case C::kD3DCopyResource: {
          auto& a = *reinterpret_cast<const L::D3DCopyResourceArguments*>(p);
          if (!drop(at, static_cast<const ID3D12Resource*>(a.dst_resource))) {
            l->CopyResource(a.dst_resource, a.src_resource);
          }
        } break;
        case C::kCopyTexture: {
          auto& a = *reinterpret_cast<const L::CopyTextureArguments*>(p);
          if (!drop(at, static_cast<const ID3D12Resource*>(a.dst.pResource))) {
            l->CopyTextureRegion(&a.dst, 0, 0, 0, &a.src, nullptr);
          }
        } break;
        case C::kD3DCopyTextureRegion: {
          auto& a = *reinterpret_cast<const L::D3DCopyTextureRegionArguments*>(p);
          if (!drop(at, static_cast<const ID3D12Resource*>(a.dst.pResource))) {
            l->CopyTextureRegion(&a.dst, a.dst_x, a.dst_y, a.dst_z, &a.src, a.has_src_box ? &a.src_box : nullptr);
          }
        } break;
        case C::kD3DDispatch:
          if (pipeline) {
            auto& a = *reinterpret_cast<const L::D3DDispatchArguments*>(p);
            l->Dispatch(a.thread_group_count_x, a.thread_group_count_y, a.thread_group_count_z);
          }
          break;
        case C::kD3DDrawIndexedInstanced:
          if (pipeline) {
            auto& a = *reinterpret_cast<const L::D3DDrawIndexedInstancedArguments*>(p);
            l->DrawIndexedInstanced(a.index_count_per_instance, a.instance_count, a.start_index_location,
                                    a.base_vertex_location, a.start_instance_location);
          }
          ++draw;
          break;
        case C::kD3DDrawInstanced:
          if (pipeline) {
            auto& a = *reinterpret_cast<const L::D3DDrawInstancedArguments*>(p);
            l->DrawInstanced(a.vertex_count_per_instance, a.instance_count, a.start_vertex_location,
                             a.start_instance_location);
          }
          ++draw;
          break;
        case C::kD3DBeginQuery:
        case C::kD3DEndQuery:
        case C::kD3DResolveQueryData:
          break;  // R10: query data
        case C::kD3DIASetIndexBuffer: {
          auto view = reinterpret_cast<const D3D12_INDEX_BUFFER_VIEW*>(p);
          l->IASetIndexBuffer(view->Format != DXGI_FORMAT_UNKNOWN ? view : nullptr);
        } break;
        case C::kD3DIASetPrimitiveTopology:
          l->IASetPrimitiveTopology(*reinterpret_cast<const D3D12_PRIMITIVE_TOPOLOGY*>(p));
          break;
        case C::kD3DIASetVertexBuffers: {
          auto& a = *reinterpret_cast<const L::D3DIASetVertexBuffersHeader*>(p);
          l->IASetVertexBuffers(a.start_slot, a.num_views,
                                reinterpret_cast<const D3D12_VERTEX_BUFFER_VIEW*>(
                                    reinterpret_cast<const uint8_t*>(p) +
                                    ::rex::align(sizeof(L::D3DIASetVertexBuffersHeader),
                                                 alignof(D3D12_VERTEX_BUFFER_VIEW))));
        } break;
        case C::kD3DOMSetBlendFactor:
          l->OMSetBlendFactor(reinterpret_cast<const FLOAT*>(p));
          break;
        case C::kD3DOMSetRenderTargets: {
          auto& a = *reinterpret_cast<const L::D3DOMSetRenderTargetsArguments*>(p);
          l->OMSetRenderTargets(a.num_render_target_descriptors, a.render_target_descriptors,
                                a.rts_single_handle_to_descriptor_range ? TRUE : FALSE,
                                a.depth_stencil ? &a.depth_stencil_descriptor : nullptr);
        } break;
        case C::kD3DOMSetStencilRef:
          l->OMSetStencilRef(*reinterpret_cast<const UINT*>(p));
          break;
        case C::kD3DResourceBarrier:
          l->ResourceBarrier(*reinterpret_cast<const UINT*>(p),
                             reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(
                                 reinterpret_cast<const uint8_t*>(p) +
                                 ::rex::align(sizeof(UINT), alignof(D3D12_RESOURCE_BARRIER))));
          break;
        case C::kRSSetScissorRect:
          l->RSSetScissorRects(1, reinterpret_cast<const D3D12_RECT*>(p));
          break;
        case C::kRSSetViewport:
          l->RSSetViewports(1, reinterpret_cast<const D3D12_VIEWPORT*>(p));
          break;
        case C::kD3DSetComputeRoot32BitConstants: {
          auto a = reinterpret_cast<const L::SetRoot32BitConstantsHeader*>(p);
          l->SetComputeRoot32BitConstants(a->root_parameter_index, a->num_32bit_values_to_set, a + 1,
                                          a->dest_offset_in_32bit_values);
        } break;
        case C::kD3DSetGraphicsRoot32BitConstants: {
          auto a = reinterpret_cast<const L::SetRoot32BitConstantsHeader*>(p);
          l->SetGraphicsRoot32BitConstants(a->root_parameter_index, a->num_32bit_values_to_set, a + 1,
                                           a->dest_offset_in_32bit_values);
        } break;
        case C::kD3DSetComputeRootConstantBufferView: {
          auto& a = *reinterpret_cast<const L::SetRootConstantBufferViewArguments*>(p);
          l->SetComputeRootConstantBufferView(a.root_parameter_index, a.buffer_location);
        } break;
        case C::kD3DSetGraphicsRootConstantBufferView: {
          auto& a = *reinterpret_cast<const L::SetRootConstantBufferViewArguments*>(p);
          l->SetGraphicsRootConstantBufferView(a.root_parameter_index,
                                               cbv(draw, a.root_parameter_index, a.buffer_location));
        } break;
        case C::kD3DSetComputeRootDescriptorTable: {
          auto& a = *reinterpret_cast<const L::SetRootDescriptorTableArguments*>(p);
          l->SetComputeRootDescriptorTable(a.root_parameter_index, a.base_descriptor);
        } break;
        case C::kD3DSetGraphicsRootDescriptorTable: {
          auto& a = *reinterpret_cast<const L::SetRootDescriptorTableArguments*>(p);
          l->SetGraphicsRootDescriptorTable(a.root_parameter_index, a.base_descriptor);
        } break;
        case C::kD3DSetComputeRootShaderResourceView: {
          auto& a = *reinterpret_cast<const L::SetRootConstantBufferViewArguments*>(p);
          l->SetComputeRootShaderResourceView(a.root_parameter_index, a.buffer_location);
        } break;
        case C::kD3DSetGraphicsRootShaderResourceView: {
          auto& a = *reinterpret_cast<const L::SetRootConstantBufferViewArguments*>(p);
          l->SetGraphicsRootShaderResourceView(a.root_parameter_index, a.buffer_location);
        } break;
        case C::kD3DSetComputeRootSignature:
          l->SetComputeRootSignature(*reinterpret_cast<ID3D12RootSignature* const*>(p));
          break;
        case C::kD3DSetGraphicsRootSignature:
          l->SetGraphicsRootSignature(*reinterpret_cast<ID3D12RootSignature* const*>(p));
          break;
        case C::kD3DSetComputeRootUnorderedAccessView: {
          auto& a = *reinterpret_cast<const L::SetRootConstantBufferViewArguments*>(p);
          l->SetComputeRootUnorderedAccessView(a.root_parameter_index, a.buffer_location);
        } break;
        case C::kD3DSetGraphicsRootUnorderedAccessView: {
          auto& a = *reinterpret_cast<const L::SetRootConstantBufferViewArguments*>(p);
          l->SetGraphicsRootUnorderedAccessView(a.root_parameter_index, a.buffer_location);
        } break;
        case C::kSetDescriptorHeaps: {
          auto& a = *reinterpret_cast<const L::SetDescriptorHeapsArguments*>(p);
          UINT n = 0;
          ID3D12DescriptorHeap* heaps[2];
          if (a.cbv_srv_uav_descriptor_heap) heaps[n++] = a.cbv_srv_uav_descriptor_heap;
          if (a.sampler_descriptor_heap) heaps[n++] = a.sampler_descriptor_heap;
          l->SetDescriptorHeaps(n, heaps);
        } break;
        case C::kD3DSetPipelineState:
          pipeline = *reinterpret_cast<ID3D12PipelineState* const*>(p);
          if (pipeline) l->SetPipelineState(pipeline);
          break;
        case C::kSetPipelineStateHandle:
          pipeline = resolve(*reinterpret_cast<void* const*>(p));
          if (pipeline) l->SetPipelineState(pipeline);
          break;
        case C::kD3DSetSamplePositions:
          if (l1) {
            auto& a = *reinterpret_cast<const L::D3DSetSamplePositionsArguments*>(p);
            l1->SetSamplePositions(a.num_samples_per_pixel, a.num_pixels,
                                   (a.num_samples_per_pixel && a.num_pixels)
                                       ? const_cast<D3D12_SAMPLE_POSITION*>(a.sample_positions)
                                       : nullptr);
          }
          break;
        case C::kBeginDebugMarker:
        case C::kEndDebugMarker:
        case C::kInsertDebugMarker:
          break;
      }
      p += header.arguments_size_elements;
      left -= header.arguments_size_elements;
    }
    return true;
  }
};

// The processor's state the unit reads (a friend of D3D12CommandProcessor, command_processor.h `// unlocked`).
struct CpAccess {
  static dev::Echo EchoOf(D3D12CommandProcessor& cp) {
    dev::Echo e;
    e.async_shader_compilation = REXCVAR_GET(async_shader_compilation);
    e.upload_prefetch = cp.shared_memory_ && cp.shared_memory_->UploadPrefetchEnabled();
    switch (cp.GetReadbackResolveMode(REXCVAR_GET(d3d12_readback_resolve))) {
      case ReadbackResolveMode::kDisabled:
        e.readback_resolve = "none";
        break;
      case ReadbackResolveMode::kFast:
        e.readback_resolve = "fast";
        break;
      case ReadbackResolveMode::kSome:
        e.readback_resolve = "some";
        break;
      case ReadbackResolveMode::kFull:
        e.readback_resolve = "full";
        break;
    }
    e.scale_x = cp.texture_cache_ ? cp.texture_cache_->draw_resolution_scale_x() : 0;
    e.scale_y = cp.texture_cache_ ? cp.texture_cache_->draw_resolution_scale_y() : 0;
    e.submit_on_primary_buffer_end = REXCVAR_GET(d3d12_submit_on_primary_buffer_end);
    e.rate = Latch().enabled ? 120 : 60;
    e.damp = Latch().damp;
    ui::Presenter* presenter = cp.graphics_system_ ? cp.graphics_system_->presenter() : nullptr;
    e.present_vsync = presenter && presenter->WantsUIThreadPresentation();
    e.present_before_vblank_wait = REXCVAR_GET(present_before_vblank_wait);
    return e;
  }

  static ID3D12Device* Device(D3D12CommandProcessor& cp) {
    return cp.graphics_system_ ? cp.GetD3D12Provider().GetDevice() : nullptr;
  }

  // The frame the processor's pools tag requests with now (incremented at each frame close).
  static uint64_t FrameCurrent(const D3D12CommandProcessor& cp) { return cp.frame_current_; }

  // B3d (m6): the value EndSubmission signals for the open submission (CP `Signal(submission_fence_,
  // submission_current_++)`), and the base fence's completed value (one read, no wait).
  static uint64_t SubmissionCurrent(const D3D12CommandProcessor& cp) { return cp.submission_current_; }
  static uint64_t SubmissionCompleted(const D3D12CommandProcessor& cp) {
    return cp.submission_fence_ ? cp.submission_fence_->GetCompletedValue() : 0;
  }

  // The open list's length in stream elements (0 when no submission is open): where a release lands in it.
  static size_t OpenListElements(const D3D12CommandProcessor& cp) {
    return cp.submission_open_ ? cp.deferred_command_list_.size() : 0;
  }

  // R10: the readback buffers live now, as the spike's keep hook builds the set (sdk-mx CP 3713-3724).
  static void ReadbackSet(const D3D12CommandProcessor& cp, std::vector<ID3D12Resource*>& out) {
    out.clear();
    auto add = [&](ID3D12Resource* r) {
      if (!r) return;
      const size_t cap = out.capacity();
      out.push_back(r);
      Grew(out, cap);
    };
    add(cp.readback_buffer_);
    for (const auto& rb : cp.readback_buffers_) {
      add(rb.second.buffers[0]);
      add(rb.second.buffers[1]);
    }
    for (const auto& rb : cp.memexport_readback_buffers_) {
      add(rb.second.buffers[0]);
      add(rb.second.buffers[1]);
    }
    add(cp.occlusion_query_readback_.Get());
    add(cp.gpu_timing_readback_.Get());
  }

  // K5: the built-in index buffer's GPU address (handle 0 is byte offset 0, primitive_processor.h 265-268); 0 when
  // the primitive processor is absent.
  static D3D12_GPU_VIRTUAL_ADDRESS BuiltinIndexAddress(const D3D12CommandProcessor& cp) {
    return cp.primitive_processor_ ? cp.primitive_processor_->GetBuiltinIndexBufferGpuAddress(0) : 0;
  }

  // B3b: the draw resolution scale (Q4).
  static void Scale(const D3D12CommandProcessor& cp, uint32_t& x, uint32_t& y) {
    x = cp.texture_cache_ ? cp.texture_cache_->draw_resolution_scale_x() : 1;
    y = cp.texture_cache_ ? cp.texture_cache_->draw_resolution_scale_y() : 1;
  }

  static D3D12RenderTargetCache* Rtc(D3D12CommandProcessor& cp) { return cp.render_target_cache_.get(); }
  static D3D12SharedMemory* Shm(D3D12CommandProcessor& cp) { return cp.shared_memory_.get(); }
  // Task 5b: the texture cache (the scaled resolve buffers, TcAccess), and the readback downscale buffer with its size
  // (V97 O6; CP 3110-3131: created in UNORDERED_ACCESS, its resting state; null when no downscale has run).
  static D3D12TextureCache* Tc(D3D12CommandProcessor& cp) { return cp.texture_cache_.get(); }
  static ID3D12Resource* Downscale(D3D12CommandProcessor& cp, uint64_t& bytes) {
    bytes = cp.resolve_downscale_buffer_ ? cp.resolve_downscale_buffer_size_ : 0;
    return cp.resolve_downscale_buffer_.Get();
  }
  static ID3D12CommandQueue* Queue(D3D12CommandProcessor& cp) {
    return cp.graphics_system_ ? cp.GetD3D12Provider().GetDirectQueue() : nullptr;
  }

  // B3c (5a): the register file's values (CPU heap memory; design 5).
  static const uint32_t* Regs(const D3D12CommandProcessor& cp) {
    return cp.register_file_ ? cp.register_file_->values : nullptr;
  }

  // B3c (5b): the root parameter the base binds the vertex float constants at (CP 4305-4307).
  static UINT FloatConstantsVertexRoot(const D3D12CommandProcessor& cp) {
    return cp.bindless_resources_used_ ? D3D12CommandProcessor::kRootParameter_Bindless_FloatConstantsVertex
                                       : D3D12CommandProcessor::kRootParameter_Bindful_FloatConstantsVertex;
  }

  // B3b (Q5, brief rev 2 B1): the swap pass into the unit's image, as IssueSwap's refresher records it (CP 2177-2304)
  // with the unit's own descriptors (heap slots 0-2 apply-gamma, 3-4 FXAA). The frontbuffer, the gamma ramp and the
  // FXAA source are in NON_PIXEL_SHADER_RESOURCE here; the image is in UNORDERED_ACCESS and stays there.
  static void RecordSwapPass(D3D12CommandProcessor& cp, ID3D12GraphicsCommandList* l, const SwapInputs& in,
                             ID3D12DescriptorHeap* heap, UINT increment, ID3D12Resource* image) {
    ID3D12Device* device = Device(cp);
    const D3D12_CPU_DESCRIPTOR_HANDLE cpu0 = heap->GetCPUDescriptorHandleForHeapStart();
    const D3D12_GPU_DESCRIPTOR_HANDLE gpu0 = heap->GetGPUDescriptorHandleForHeapStart();
    auto cpu = [&](UINT i) {
      D3D12_CPU_DESCRIPTOR_HANDLE h = cpu0;
      h.ptr += SIZE_T(i) * increment;
      return h;
    };
    auto gpu = [&](UINT i) {
      D3D12_GPU_DESCRIPTOR_HANDLE h = gpu0;
      h.ptr += UINT64(i) * increment;
      return h;
    };
    const bool use_fxaa = in.use_fxaa && in.fxaa_source;
    ID3D12Resource* dest = use_fxaa ? in.fxaa_source : image;
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav = {};
    uav.Format = use_fxaa ? D3D12CommandProcessor::kFxaaSourceTextureFormat
                          : ui::d3d12::D3D12Presenter::kGuestOutputFormat;
    uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    device->CreateUnorderedAccessView(dest, nullptr, &uav, cpu(0));
    device->CreateShaderResourceView(in.swap_texture, &in.swap_srv, cpu(1));
    cp.WriteGammaRampSRV(in.use_pwl_gamma_ramp, cpu(2));
    l->SetDescriptorHeaps(1, &heap);
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    if (use_fxaa) {
      b.Transition.pResource = in.fxaa_source;
      b.Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
      b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
      l->ResourceBarrier(1, &b);
    }
    l->SetComputeRootSignature(cp.apply_gamma_root_signature_.Get());
    D3D12CommandProcessor::ApplyGammaConstants gamma_constants;
    gamma_constants.size[0] = in.width;
    gamma_constants.size[1] = in.height;
    l->SetComputeRoot32BitConstants(UINT(D3D12CommandProcessor::ApplyGammaRootParameter::kConstants),
                                    sizeof(gamma_constants) / sizeof(uint32_t), &gamma_constants, 0);
    l->SetComputeRootDescriptorTable(UINT(D3D12CommandProcessor::ApplyGammaRootParameter::kDestination), gpu(0));
    l->SetComputeRootDescriptorTable(UINT(D3D12CommandProcessor::ApplyGammaRootParameter::kSource), gpu(1));
    l->SetComputeRootDescriptorTable(UINT(D3D12CommandProcessor::ApplyGammaRootParameter::kRamp), gpu(2));
    ID3D12PipelineState* pipeline;
    if (in.use_pwl_gamma_ramp) {
      pipeline = use_fxaa ? cp.apply_gamma_pwl_fxaa_luma_pipeline_.Get() : cp.apply_gamma_pwl_pipeline_.Get();
    } else {
      pipeline = use_fxaa ? cp.apply_gamma_table_fxaa_luma_pipeline_.Get() : cp.apply_gamma_table_pipeline_.Get();
    }
    l->SetPipelineState(pipeline);
    const UINT groups_x = (in.width + 15) / 16, groups_y = (in.height + 7) / 8;
    l->Dispatch(groups_x, groups_y, 1);
    if (!use_fxaa) return;
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    l->ResourceBarrier(1, &b);
    D3D12_UNORDERED_ACCESS_VIEW_DESC fxaa_uav = {};
    fxaa_uav.Format = ui::d3d12::D3D12Presenter::kGuestOutputFormat;
    fxaa_uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    device->CreateUnorderedAccessView(image, nullptr, &fxaa_uav, cpu(3));
    D3D12_SHADER_RESOURCE_VIEW_DESC fxaa_srv = {};
    fxaa_srv.Format = D3D12CommandProcessor::kFxaaSourceTextureFormat;
    fxaa_srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    fxaa_srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    fxaa_srv.Texture2D.MipLevels = 1;
    device->CreateShaderResourceView(in.fxaa_source, &fxaa_srv, cpu(4));
    l->SetComputeRootSignature(cp.fxaa_root_signature_.Get());
    D3D12CommandProcessor::FxaaConstants fxaa_constants;
    fxaa_constants.size[0] = in.width;
    fxaa_constants.size[1] = in.height;
    fxaa_constants.size_inv[0] = 1.0f / float(fxaa_constants.size[0]);
    fxaa_constants.size_inv[1] = 1.0f / float(fxaa_constants.size[1]);
    l->SetComputeRoot32BitConstants(UINT(D3D12CommandProcessor::FxaaRootParameter::kConstants),
                                    sizeof(fxaa_constants) / sizeof(uint32_t), &fxaa_constants, 0);
    l->SetComputeRootDescriptorTable(UINT(D3D12CommandProcessor::FxaaRootParameter::kDestination), gpu(3));
    l->SetComputeRootDescriptorTable(UINT(D3D12CommandProcessor::FxaaRootParameter::kSource), gpu(4));
    l->SetPipelineState(in.fxaa_extreme ? cp.fxaa_extreme_pipeline_.Get() : cp.fxaa_pipeline_.Get());
    l->Dispatch(groups_x, groups_y, 1);
  }
};

// B3b (Q3): the RTC's render targets, their handles and states, and the EDRAM buffer (a friend of
// D3D12RenderTargetCache and RenderTargetCache, `// unlocked` in their headers).
struct RtcAccess {
  using Rt = RtInfo;

  static ID3D12Resource* Edram(const D3D12RenderTargetCache& rtc, D3D12_RESOURCE_STATES& state) {
    state = rtc.edram_buffer_state_;
    return rtc.edram_buffer_;
  }

  template <typename Grow>
  static void Rts(const D3D12RenderTargetCache& rtc, std::vector<Rt>& out, Grow&& grew) {
    out.clear();
    const RenderTargetCache& base = rtc;
    for (const auto& entry : base.render_targets_) {
      if (!entry.second) continue;
      const auto& rt = *static_cast<const D3D12RenderTargetCache::D3D12RenderTarget*>(entry.second);
      Rt r;
      r.resource = rt.resource();
      if (!r.resource) continue;
      r.draw = rt.descriptor_draw().IsValid() ? rt.descriptor_draw().GetHandle().ptr : 0;
      r.load = rt.descriptor_load_separate().IsValid() ? rt.descriptor_load_separate().GetHandle().ptr : 0;
      r.state = rt.unlocked_resource_state();
      const size_t cap = out.capacity();
      out.push_back(r);
      grew(out, cap);
    }
  }

  // The null RTVs the RTC binds into gaps (no write).
  static bool IsNullRtv(const D3D12RenderTargetCache& rtc, SIZE_T handle) {
    return (rtc.null_rtv_descriptor_ss_.IsValid() && rtc.null_rtv_descriptor_ss_.GetHandle().ptr == handle) ||
           (rtc.null_rtv_descriptor_ms_.IsValid() && rtc.null_rtv_descriptor_ms_.GetHandle().ptr == handle);
  }
};

// Task 5b: the texture cache's scaled resolve buffers, their tracked states and its committed tile heaps (a friend of
// D3D12TextureCache, `// unlocked` in its header). Read on the GPU command thread at recording time only.
struct TcAccess {
  static_assert(neutral::kMaxScaleAlongAxis == D3D12TextureCache::kMaxDrawResolutionScaleAlongAxis,
                "pass_rules.h's ScaleOffered must accept exactly the scales the texture cache accepts");

  // Buffer b (its first byte is scaled address b << 30) and its tracked state; null when it does not exist.
  static ID3D12Resource* ScaledBuffer(const D3D12TextureCache& tc, uint32_t b, D3D12_RESOURCE_STATES& state) {
    if (b >= tc.scaled_resolve_2gb_buffers_.size() || !tc.scaled_resolve_2gb_buffers_[b]) return nullptr;
    const D3D12TextureCache::ScaledResolveVirtualBuffer& buffer = *tc.scaled_resolve_2gb_buffers_[b];
    state = buffer.unlocked_resource_state();
    return buffer.resource();
  }

  // `out[i]` = 1 when 16 MiB heap i of the scaled space is committed (O7), refilled in place (capacity kept).
  template <typename Grow>
  static void Heaps(const D3D12TextureCache& tc, std::vector<uint8_t>& out, Grow&& grew) {
    const size_t cap = out.capacity();
    out.resize(tc.scaled_resolve_heaps_.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = tc.scaled_resolve_heaps_[i] ? 1 : 0;
    grew(out, cap);
  }
};

namespace {

// ---- B3d: GPU time (DOA4_UF_GPU_TIME=1), ported from the spike's timer (mx 2968-3150) ----
// The rules and the ledger are gpu_time.h's (host-tested); this block records the stamps and reads the readback.
// One TIMESTAMP query heap: the real ring's 256 pairs, then the unit ring's 16 (gpu_time.h kQueries); one READBACK
// buffer (CPU-cached), mapped once at setup. Pairs are read only after their fence value has passed (no wait).

using GpuPart = neutral::gpu::UnitPart;
inline constexpr uint32_t kNoPair = neutral::gpu::kNoPair;

bool g_gpu_time = false;  // GPU command thread only (brief rev 2 B1): GpuSetup sets it, Finish clears it

struct GpuObjects {
  ComPtr<ID3D12QueryHeap> heap;
  ComPtr<ID3D12Resource> readback;
  const uint64_t* mapping = nullptr;
  ID3D12CommandQueue* queue = nullptr;  // the direct queue (calibration)
  neutral::gpu::Calibration cal;        // the newest calibration (converts at harvest)
  neutral::gpu::Calibration first;      // the first (drift_ppm)
  uint64_t calibrations = 0;
  uint64_t calibration_failed = 0;
  uint32_t cur_pair = kNoPair;                     // the real pair of the submission between the two CP hooks
  uint32_t unit_pair[2] = {kNoPair, kNoPair};      // the armed unit pair of each part
};

GpuObjects& Go() {
  static GpuObjects g;
  return g;
}

void GpuRelease() {
  GpuObjects& go = Go();
  if (go.readback && go.mapping) go.readback->Unmap(0, nullptr);
  go.mapping = nullptr;
  go.readback.Reset();
  go.heap.Reset();
}

// The first OnSwapEntry with DOA4_UF_GPU_TIME=1: the heap, the readback (mapped once), the frequencies, the price of
// GetClockCalibration (100 calls) and the first calibration. A failure logs `gpu_time failed <what> hr 0x<hr>` and
// leaves GPU time off for the run (the three columns empty).
void GpuSetup(D3D12CommandProcessor& cp, uint32_t swap) {
  GpuObjects& go = Go();
  auto fail = [&](const char* what, HRESULT hr) {
    dev::Log("gpu_time failed %s hr 0x%08x", what, unsigned(hr));
    GpuRelease();
  };
  ID3D12Device* device = CpAccess::Device(cp);
  ID3D12CommandQueue* queue = CpAccess::Queue(cp);
  if (!device || !queue) return fail("no device or queue", E_POINTER);
  D3D12_QUERY_HEAP_DESC heap_desc = {};
  heap_desc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
  heap_desc.Count = neutral::gpu::kQueries;
  dev::CountAlloc();
  HRESULT hr = device->CreateQueryHeap(&heap_desc, IID_PPV_ARGS(&go.heap));
  if (FAILED(hr)) return fail("query heap", hr);
  D3D12_HEAP_PROPERTIES heap = {};
  heap.Type = D3D12_HEAP_TYPE_READBACK;
  D3D12_RESOURCE_DESC desc = {};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = uint64_t(neutral::gpu::kQueries) * sizeof(uint64_t);
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.Format = DXGI_FORMAT_UNKNOWN;
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  dev::CountAlloc();
  hr = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                       IID_PPV_ARGS(&go.readback));
  if (FAILED(hr)) return fail("readback buffer", hr);
  const D3D12_RANGE read_range = {0, SIZE_T(desc.Width)};
  void* mapping = nullptr;
  hr = go.readback->Map(0, &read_range, &mapping);
  if (FAILED(hr) || !mapping) return fail("readback map", FAILED(hr) ? hr : E_POINTER);
  go.mapping = static_cast<const uint64_t*>(mapping);
  UINT64 frequency = 0;
  hr = queue->GetTimestampFrequency(&frequency);
  if (FAILED(hr) || !frequency) return fail("timestamp frequency", FAILED(hr) ? hr : E_FAIL);
  const int64_t qpc_frequency = neutral::StampFrequency();
  if (qpc_frequency <= 0) return fail("performance frequency", E_FAIL);
  UINT64 gpu = 0, cpu = 0;
  const int64_t price_start = neutral::StampNow();
  for (int i = 0; i < 100; ++i) {
    hr = queue->GetClockCalibration(&gpu, &cpu);
    if (FAILED(hr)) return fail("clock calibration", hr);
  }
  const double cost_us = double(neutral::StampNow() - price_start) * 1e6 / double(qpc_frequency) / 100.0;
  go.queue = queue;
  go.cal = neutral::gpu::Calibration{gpu, int64_t(cpu), frequency, qpc_frequency};
  go.first = go.cal;
  go.calibrations = 1;
  dev::GpuCols& g = dev::Gpu();
  g.gpu_freq = frequency;
  g.first_row = swap + 1;  // tick `swap` had submissions before this point; tick swap + 1 is stamped whole
  g.on = true;
  g_gpu_time = true;
  dev::Log("gpu_time on frequency %llu calibration_cost_us %.3f", static_cast<unsigned long long>(frequency), cost_us);
}

// OnSwapEntry (m4): a failure keeps the previous calibration, counted.
void GpuCalibrate() {
  GpuObjects& go = Go();
  UINT64 gpu = 0, cpu = 0;
  if (FAILED(go.queue->GetClockCalibration(&gpu, &cpu))) {
    ++go.calibration_failed;
    return;
  }
  go.cal.gpu = gpu;
  go.cal.cpu = int64_t(cpu);
  ++go.calibrations;
}

// Every pair whose fence value has passed (the base's submission fence, the unit's fence), one read each, no wait.
void GpuHarvest(D3D12CommandProcessor& cp) {
  GpuObjects& go = Go();
  if (!go.mapping) return;
  const uint64_t real_completed = CpAccess::SubmissionCompleted(cp);
  ID3D12Fence* unit_fence = St().pass_fence_object;
  const uint64_t unit_completed = unit_fence ? unit_fence->GetCompletedValue() : 0;
  const uint64_t* m = go.mapping;
  dev::Gpu().ledger.Harvest(
      real_completed, unit_completed,
      [m](uint32_t i, uint64_t& begin, uint64_t& end) {
        begin = m[2 * i];
        end = m[2 * i + 1];
      },
      go.cal);
}

// The unit's begin stamp (first command of its list), end stamp and resolve (last commands before its Close), the
// line after its Signal, and every return in between (brief rev 2 M1).
void UnitBegin(ID3D12GraphicsCommandList* l, GpuPart part, uint32_t tick) {
  if (!g_gpu_time) return;
  GpuObjects& go = Go();
  const uint32_t p = dev::Gpu().ledger.ArmUnit(part, tick);
  go.unit_pair[uint32_t(part)] = p;
  if (p != kNoPair) l->EndQuery(go.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * p);
}

void UnitEnd(ID3D12GraphicsCommandList* l, GpuPart part) {
  if (!g_gpu_time) return;
  GpuObjects& go = Go();
  const uint32_t p = go.unit_pair[uint32_t(part)];
  if (p == kNoPair) return;
  l->EndQuery(go.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * p + 1);
  l->ResolveQueryData(go.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * p, 2, go.readback.Get(),
                      uint64_t(2 * p) * sizeof(uint64_t));
}

void UnitSubmitted(GpuPart part, uint64_t value) {
  if (!g_gpu_time) return;
  dev::Gpu().ledger.SubmitUnit(part, value);
  Go().unit_pair[uint32_t(part)] = kNoPair;
}

void UnitDisarm(GpuPart part) {
  if (!g_gpu_time) return;
  dev::Gpu().ledger.DisarmUnit(part);
  Go().unit_pair[uint32_t(part)] = kNoPair;
}

// Finish: the exit dev line (after the final harvest and the rows).
void GpuExitLine() {
  const GpuObjects& go = Go();
  const neutral::gpu::Totals& t = dev::Gpu().ledger.totals();
  const double gpu_ms = 1000.0 / double(go.cal.gpu_freq);
  double drift_ppm = 0.0;
  if (go.cal.gpu > go.first.gpu) {
    const double cpu_s = double(go.cal.cpu - go.first.cpu) / double(go.cal.qpc_freq);
    const double gpu_s = double(go.cal.gpu - go.first.gpu) / double(go.cal.gpu_freq);
    drift_ppm = (cpu_s / gpu_s - 1.0) * 1e6;
  }
  auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
  dev::Log("gpu_time rows %llu real_lists %llu real_lists_max %llu real_untimed %llu unit_untimed %llu "
           "unit_unexecuted %llu late %llu no_refresh_stamp %llu start_save_ms_total %.3f pass_ms_total %.3f "
           "calibrations %llu calibration_failed %llu drift_ppm %.3f pending_at_finish %llu pass_end_rows %llu",
           u(t.rows), u(t.real_lists), u(t.real_lists_max), u(t.real_untimed), u(t.unit_untimed),
           u(t.unit_unexecuted), u(t.late), u(t.no_refresh_stamp), double(t.start_ticks) * gpu_ms,
           double(t.pass_ticks) * gpu_ms, u(go.calibrations), u(go.calibration_failed), drift_ppm,
           u(dev::Gpu().ledger.PendingCount()),  // fix round 1 (M1): pairs Finish's harvest left unread
           u(dev::Gpu().pass_end_rows));          // Task 4 Step 10 fix round 1 (B-I1): rows with pass_end_ms filled
}

// ---- stage (3): the hold (R2, design 2) and the kept lists ----

// A pass is in flight: a closed kept tick's pass not yet complete (stage (3): never; no pass is made).
bool PassInFlight() {
  const UnitState& s = St();
  return s.hold.InFlight([&] { return PassComplete(s.pass_fence); });
}

// Blocks the GPU command thread until the pass's fence reaches `fence_value` (the one wait of design 2). Fix round 1
// (review A M5, V70): false when SetEventOnCompletion failed, so the value may not have been reached and the caller
// keeps what the pass may still read; the HRESULT goes to the game log once a run. The callers count it. A removed
// device reads as complete at the GetCompletedValue test (it returns UINT64_MAX), so only a failed
// SetEventOnCompletion reaches the false (s5check SDK-m3).
bool WaitPass(uint64_t fence_value) {
  UnitState& s = St();
  ID3D12Fence* fence = s.pass_fence_object;
  if (fence_value == 0 || !fence) return true;
  if (fence->GetCompletedValue() >= fence_value) return true;
  const HRESULT hr = fence->SetEventOnCompletion(fence_value, nullptr);  // a null event blocks until the value
  if (SUCCEEDED(hr)) return true;
  if (!s.wait_failed_logged) {
    s.wait_failed_logged = true;
    REXGPU_INFO("unlocked: pass wait failed hr 0x{:08x}", static_cast<uint32_t>(hr));
  }
  return false;
}

// Whether the tick numbered `swap` is kept: rate 120, from DOA4_UF_FROM on, and the scene word's allows was read true
// at the tick before (a pass at this tick needs allows at this tick and the one before, scene.h SceneGate). The word is
// read as SceneGate reads it (fix round 1, review A I1): SceneAllows, so a read carrying kSceneFalseSeen (a false since
// the read before) counts as allows false. With no scene word nothing is kept.
bool WantKeep(uint32_t swap) {
  const LatchState& l = Latch();
  if (!l.enabled) return false;
  if (Dev() && l.sw.have_from && swap < l.sw.from) return false;
  return neutral::SceneAllows(St().scene_prev);
}

void ResetTick(KeptTick& t, uint32_t swap, uint64_t first_frame) {
  t.swap = swap;
  t.first_frame = first_frame;
  t.lists = 0;
  t.states.clear();
  t.draws.clear();
  t.malformed = false;
  t.mixed = false;
  t.cache_clear = false;
  t.swap_tail_set = false;
  t.swap_tail_list = 0;
  t.swap_tail_elements = 0;
  t.sampler_reused = false;
  t.ranges.clear();
  t.scaled_ranges.clear();
}

// B3b (4b-ii, M4), defined with the pass below.
void TakeStartSave(D3D12CommandProcessor& cp, uint32_t swap);
void CarryTick(KeptTick& t, uint32_t swap);

// A new tick's first BeginSubmission: whether it is kept; a kept tick needs the hold of the one before over (at the
// latest here, waiting once).
void StartTick(D3D12CommandProcessor& cp) {
  UnitState& s = St();
  s.tick_started = true;
  ++s.tick_gen;  // B3c (5a): a vertex-constant note of an earlier tick no longer counts as this tick's block
  const uint32_t swap = s.closed_through + 1;  // UINT32_MAX + 1 = 0: the first tick
  s.tick_kept = WantKeep(swap);
  if (!s.tick_kept) return;
  // The hold's decisions are HoldMachine::StartKeptTick's: the fence is asked only while holding, the wait only when
  // the pass is not complete.
  const neutral::HoldStart held = s.hold.StartKeptTick(
      [&] { return PassComplete(s.pass_fence); },
      [&] {
        const int64_t wait_start = Dev() ? neutral::StampNow() : 0;
        const bool reached = WaitPass(s.pass_fence);
        ++s.counts.hold_waits;  // a wait was attempted, also when it failed
        if (Dev()) s.capture_ticks -= neutral::StampNow() - wait_start;  // B3c (5c): the hold wait is not capture time
        if (reached && Dev() && s.done_pending && s.pass_fence >= s.done_fence) {
          NotePassDone(true);  // M4: WaitPass returned
        }
        return reached;
      },
      s.tick.lists);
  if (held == neutral::HoldStart::kWaitFailed) {
    // Fix round 1 (A-M5, s5check SDK-m4): the hold stays (no end), no pass_done stamp, and this tick is not kept (no
    // pass on top of an unknown GPU state): its MakePredicted stands down not_kept; the next kept tick finds no carried
    // start save, and its StartTick tries the wait again while the hold stays.
    ++s.counts.wait_failed;
    s.tick_kept = false;
    return;
  }
  if (held == neutral::HoldStart::kEnded) s.pass_fence = 0;
  ResetTick(s.tick, swap, CpAccess::FrameCurrent(cp));
  // B3c (5a): this tick's capture slot (N - 3's before), reserved once (design 6).
  CaptureSlot& slot = s.caps[swap % kCaptureSlots];
  slot.swap = swap;
  slot.draws.clear();
  if (slot.draws.capacity() < kCaptureReserve) {
    dev::CountAlloc();
    slot.draws.reserve(kCaptureReserve);
  }
  if (s.tick.draws.capacity() < kCaptureReserve) {
    dev::CountAlloc();
    s.tick.draws.reserve(kCaptureReserve);
  }
  s.released_pending.clear();
  TakeStartSave(cp, swap);  // B3b (M4): after the hold wait, so the start buffers and the start list are free
}

// R12: the first StateBefore and the last StateAfter of each (resource, subresource).
void NoteState(KeptTick& t, const D3D12_RESOURCE_TRANSITION_BARRIER& b) {
  for (StateRec& r : t.states) {
    if (r.resource == b.pResource && r.subresource == b.Subresource) {
      r.end = b.StateAfter;
      return;
    }
  }
  StateRec r;
  r.resource = b.pResource;
  r.subresource = b.Subresource;
  r.start = b.StateBefore;
  r.end = b.StateAfter;
  const size_t cap = t.states.capacity();
  t.states.push_back(r);
  Grew(t.states, cap);
}

// R12 refuses a resource whose barriers mix ALL_SUBRESOURCES with single subresources (no known state), as WalkKept.
bool StatesMixed(const KeptTick& t) {
  for (const StateRec& a : t.states) {
    for (const StateRec& b : t.states) {
      if (a.resource == b.resource && (a.subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES) !=
                                          (b.subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES)) {
        return true;
      }
    }
  }
  return false;
}

// Keep: the stream before it executes, the readback set of this moment, the R10 drop set and the R12 states.
void KeepList(D3D12CommandProcessor& cp, const DeferredCommandList& list, bool is_swap) {
  UnitState& s = St();
  KeptTick& t = s.tick;
  if (t.lists == t.kept.size()) {
    const size_t cap = t.kept.capacity();
    t.kept.emplace_back();
    Grew(t.kept, cap);
  }
  KeptList& k = t.kept[t.lists];
  const std::vector<uintmax_t>& stream = list.unlocked_command_stream();
  const size_t stream_cap = k.stream.capacity();
  k.stream.assign(stream.begin(), stream.end());
  Grew(k.stream, stream_cap);
  k.is_swap = is_swap;
  CpAccess::ReadbackSet(cp, k.readback);
  k.drops.clear();
  const D3D12_GPU_VIRTUAL_ADDRESS builtin = CpAccess::BuiltinIndexAddress(cp);
  const auto& released = s.released_pending;
  // A readback buffer is one this list's keep-time set holds, or one released while the list was recorded and named by
  // a copy recorded before that release (a copy at or after it names a new resource that reused the address).
  auto is_readback = [&](const ID3D12Resource* r, size_t at) -> bool {
    if (!r) return false;
    for (const ID3D12Resource* b : k.readback) {
      if (b == r) return true;
    }
    for (const auto& rel : released) {
      if (rel.first == r && at < rel.second) return true;
    }
    return false;
  };
  // Called only for a destination that is not a readback buffer (live at this EndSubmission).
  auto is_builtin = [&](ID3D12Resource* r) -> bool { return builtin && r && r->GetGPUVirtualAddress() == builtin; };
  auto on_drop = [&](size_t at) {
    const size_t cap = k.drops.capacity();
    k.drops.push_back(at);
    Grew(k.drops, cap);
  };
  auto on_barrier = [&](const D3D12_RESOURCE_TRANSITION_BARRIER& b) { NoteState(t, b); };
  if (!ListAccess::Classify(k.stream, is_readback, is_builtin, on_drop, on_barrier)) t.malformed = true;
  s.released_pending.clear();
  ++t.lists;
}

// MakePredicted: the tick numbered `swap` closes. A kept tick's hold becomes the hold of its pass (stage (3): no pass,
// so it ends at the next BeginSubmission without a wait).
void CloseTick(uint32_t swap, uint64_t pass_fence) {
  UnitState& s = St();
  if (s.tick_kept) {
    KeptTick& t = s.tick;
    if (t.lists > 0) ++s.counts.kept;
    if (t.swap != swap) {
      // An IssueSwap returned before its MakePredicted (CP 1960, 1964, 1970, 1988): the lists span two ticks.
      if (Dev()) dev::Log("kept tick %u not closed by its own swap (closed at swap %u)", t.swap, swap);
      s.caps[t.swap % kCaptureSlots].swap = UINT32_MAX;  // B3c (5a): its capture spans two ticks; never paired
      if (!s.unclosed_logged) {
        s.unclosed_logged = true;
        REXGPU_INFO("unlocked: kept tick {} not closed by its own swap (closed at swap {})", t.swap, swap);
      }
    } else {
      t.mixed = StatesMixed(t);
      if (Dev() && (t.malformed || t.mixed)) {
        dev::Log("kept tick %u %s", swap, t.malformed ? "malformed stream" : "mixed subresource states");
      }
      // B3b (M4): the next kept tick's start save; fix round 1 (B3b m1): never from a cache-clear tick.
      if (neutral::CarryAllowed(t.malformed, t.mixed, t.cache_clear)) CarryTick(t, swap);
    }
    s.hold.BeginHold();
    s.pass_fence = pass_fence;
    s.pass_first_frame = t.first_frame;
    ResetTick(t, swap, 0);  // stage (3): nothing reads the lists after the close; their capacity stays
  }
  s.tick_started = false;
  s.tick_kept = false;
  s.closed_through = swap;
}

// ---- B3b (4a): the objects ----

// The fence, both allocators, the start list and the swap pass's descriptor heap, once.
bool EnsureObjects(ID3D12Device* device) {
  UnitState& s = St();
  PassObjects& o = s.obj;
  if (o.fence) return true;
  if (!device) return false;
  o.device = device;
  dev::CountAlloc();
  if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&o.fence)))) {
    o.fence.Reset();
    return false;
  }
  s.pass_fence_object = o.fence.Get();
  dev::CountAlloc();
  if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&o.allocator)))) return false;
  dev::CountAlloc();
  if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&o.start_allocator)))) {
    return false;
  }
  dev::CountAlloc();
  if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, o.start_allocator.Get(), nullptr,
                                       IID_PPV_ARGS(&o.start_list)))) {
    return false;
  }
  o.start_list->Close();
  D3D12_DESCRIPTOR_HEAP_DESC heap_desc = {};
  heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  heap_desc.NumDescriptors = kHeapSize;
  heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  dev::CountAlloc();
  if (FAILED(device->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&o.heap)))) return false;
  o.heap_increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  return true;
}

bool ObjectsReady() {
  const PassObjects& o = St().obj;
  return o.fence && o.allocator && o.start_allocator && o.start_list && o.heap;
}

// The pass's command list `i` (closed when made), grown on need.
ID3D12GraphicsCommandList* PassList(size_t i) {
  PassObjects& o = St().obj;
  while (o.lists.size() <= i) {
    ComPtr<ID3D12GraphicsCommandList> l;
    dev::CountAlloc();
    if (FAILED(o.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, o.allocator.Get(), nullptr,
                                           IID_PPV_ARGS(&l)))) {
      return nullptr;
    }
    l->Close();
    const size_t cap = o.lists.capacity();
    o.lists.push_back(std::move(l));
    Grew(o.lists, cap);
  }
  return o.lists[i].Get();
}

// A unit buffer of at least `bytes` (rounded up to 1 MiB), grown only when the last user is complete (see PassObjects).
bool EnsureBuffer(UnitBuffer& b, uint64_t bytes, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES initial) {
  if (!bytes || b.size >= bytes) return true;
  b.resource.Reset();
  b.size = 0;
  const uint64_t rounded = (bytes + (1ull << 20) - 1) & ~((1ull << 20) - 1);
  D3D12_HEAP_PROPERTIES heap = {};
  heap.Type = type;
  D3D12_RESOURCE_DESC desc = {};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = rounded;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  dev::CountAlloc();
  if (FAILED(St().obj.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, initial, nullptr,
                                                      IID_PPV_ARGS(&b.resource)))) {
    b.resource.Reset();
    return false;
  }
  b.size = rounded;
  return true;
}

// The unit's image at the guest output's size, recreated on a size change (the old one is released here: the last pass
// that wrote it is complete, see PassObjects; brief rev 2 m9).
bool EnsureImage(uint32_t width, uint32_t height) {
  PassObjects& o = St().obj;
  if (o.image && o.image_width == width && o.image_height == height) return true;
  o.image.Reset();
  o.image_width = o.image_height = 0;
  if (!width || !height) return false;
  D3D12_HEAP_PROPERTIES heap = {};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC desc = {};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  desc.Width = width;
  desc.Height = height;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.Format = ui::d3d12::D3D12Presenter::kGuestOutputFormat;  // R10G10B10A2_UNORM (m2)
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
  desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  dev::CountAlloc();
  if (FAILED(o.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                               IID_PPV_ARGS(&o.image)))) {
    o.image.Reset();
    return false;
  }
  o.image_width = width;
  o.image_height = height;
  return true;
}

// AtExit only (M2): one wait on the unit's fence for the last value it signalled (the exit wait), then every object
// goes. When the process is ended by the app's shutdown watchdog before ShutdownContext runs (B3a's reading of the
// teardown), AtExit never runs and nothing is released: accepted (the process is gone).
// Fix round 2 (S1), narrowed in fix round 3 (S3, re-review m1): what a failed exit wait leaves is the unit's OWN
// objects only: the pass objects (fence included), the start-save texture references, and the GPU-time query heap
// and readback. St() and Go() are function-local statics, so their destructors would release these at static
// destruction; moved here, nothing ever releases them. The base objects the last pass reads by raw pointer (render
// targets, readback buffers, pool pages, swap inputs) are not kept: the base's ShutdownContext releases them, and the
// unit does not delay it (the CP's await before AtExit does not cover the unit's last pass when no later submission
// opened). Accepted: a failed exit wait means the device is already in an error state.
struct LeftAtExit {
  PassObjects pass;
  std::vector<StartTex> start_tex;
  std::vector<StartTex> carry_tex[2];
  GpuObjects gpu;
};

// AtExit only. Returns false when the exit wait failed: then the unit's own objects are not released (LeftAtExit; base
// objects the pass reads are the base's, released by ShutdownContext), and the caller must not call GpuRelease().
bool ReleaseObjects() {
  UnitState& s = St();
  PassObjects& o = s.obj;
  if (!o.fence) return true;
  if (!WaitPass(o.marks.last_signal)) {
    // Fix round 2 (S1, re-review m1): the GPU may still use the unit's own objects. They move into a holder that is
    // deliberately never destroyed (the one heap allocation at exit, allowed here; not counted: the exit line was written
    // before, s5check SDK-m3), so neither this function, GpuRelease() nor a static destructor releases them.
    // pass_fence_object stays valid: the holder owns the fence.
    GpuObjects& go = Go();
    auto* left = new LeftAtExit{std::move(o), std::move(s.start_tex), {std::move(s.carry_tex[0]),
                                std::move(s.carry_tex[1])}, std::move(go)};
    (void)left;  // never deleted
    go.mapping = nullptr;
    REXGPU_INFO(
        "unlocked: exit wait failed (device error state): the unit's own pass, start-save and GPU-time objects left "
        "unreleased; base objects the last pass reads are released by ShutdownContext");
    return false;
  }
  s.pass_fence_object = nullptr;
  s.hold.pass_hold = false;  // the exit wait reached the pass: the hold goes without a release (as before A-M1)
  s.pass_fence = 0;
  o = PassObjects();
  return true;
}

// ---- B3b (4a): the stand-downs ----

// The reason's text: once to the game log (`unlocked: <text>`), every time to uf.log with Instrumented().
void LogBlock(neutral::PassBlock b, uint32_t swap, const char* text) {
  UnitState& s = St();
  const uint32_t bit = uint32_t(b) < 32 ? (1u << uint32_t(b)) : 0;
  if (uint32_t(b) < neutral::kPassBlockCount) ++s.counts.passblock[uint32_t(b)];  // fix round 1 (B-m1, SDK-m6)
  if (bit && !(s.block_logged & bit)) {
    s.block_logged |= bit;
    REXGPU_INFO("unlocked: {}", text);
  }
  if (Dev()) dev::Log("swap %u %s", swap, text);
}

// The facts of brief rev 2 m3 that need no stream walk, in m3's order.
neutral::PassFacts BasicFacts(const Context& ctx, uint32_t swap, uint32_t& scale_x, uint32_t& scale_y) {
  UnitState& s = St();
  KeptTick& t = s.tick;
  neutral::PassFacts f;
  f.stopped = g_finished;
  f.not_kept = !s.tick_kept || t.lists == 0;
  f.not_closed = !f.not_kept && t.swap != swap;
  if (!f.not_kept && !f.not_closed) {
    t.mixed = StatesMixed(t);
    f.cache_clear = t.cache_clear;
    f.malformed = t.malformed;
    f.mixed = t.mixed;
    f.sampler_reused = t.sampler_reused;
  }
  CpAccess::Scale(*ctx.cp, scale_x, scale_y);
  f.scaled = !neutral::ScaleOffered(scale_x, scale_y);  // Task 5b (V97 O5): every scale the texture cache accepts
  return f;
}

void BlockText(neutral::PassBlock b, uint32_t scale_x, uint32_t scale_y, char* out, size_t size) {
  using neutral::PassBlock;
  switch (b) {
    case PassBlock::kStopped:
      std::snprintf(out, size, "pass stopped at shutdown");
      return;
    case PassBlock::kNotKept:
      std::snprintf(out, size, "no pass: tick not kept");
      return;
    case PassBlock::kNotClosed:
      std::snprintf(out, size, "no pass: kept tick not closed by its own swap");
      return;
    case PassBlock::kCacheClear:
      std::snprintf(out, size, "no pass: cache clear");
      return;
    case PassBlock::kMalformed:
      std::snprintf(out, size, "no pass: malformed stream");
      return;
    case PassBlock::kMixed:
      std::snprintf(out, size, "no pass: mixed subresource states");
      return;
    case PassBlock::kSamplerReused:
      std::snprintf(out, size, "no pass: sampler heap reuse");
      return;
    case PassBlock::kScale:
      std::snprintf(out, size, "no pass: scale %ux%u not accepted", scale_x, scale_y);  // Task 5b (V97 O5): outside 1..7
      return;
    default:
      std::snprintf(out, size, "no pass: reason %u", uint32_t(b));
      return;
  }
}

// ---- B3b (4b): the pass, recorded and submitted in design 1's queue order ----

// B3c (5b): a graphics root CBV bind of the replay. The vertex float constants' root parameter (the index the base
// used, CP 4305-4307) at a kept address that has a private copy binds the copy; every other root and address passes
// unchanged.
D3D12_GPU_VIRTUAL_ADDRESS PassConstantsFor(UINT root, D3D12_GPU_VIRTUAL_ADDRESS kept) {
  UnitState& s = St();
  if (root != s.vc_root || s.copy_map.empty()) return kept;
  const auto it = std::lower_bound(s.copy_map.begin(), s.copy_map.end(), kept,
                                   [](const CopyMapEntry& e, D3D12_GPU_VIRTUAL_ADDRESS a) { return e.kept < a; });
  if (it == s.copy_map.end() || it->kept != kept || !it->copy) return kept;
  ++s.pred.redirected;
  return it->copy;
}

void PushTransition(std::vector<D3D12_RESOURCE_BARRIER>& v, ID3D12Resource* r, UINT sub,
                    D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
  if (!r || before == after) return;
  D3D12_RESOURCE_BARRIER b = {};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Transition.pResource = r;
  b.Transition.Subresource = sub;
  b.Transition.StateBefore = before;
  b.Transition.StateAfter = after;
  const size_t cap = v.capacity();
  v.push_back(b);
  Grew(v, cap);
}

void FlushBarriers(ID3D12GraphicsCommandList* l, std::vector<D3D12_RESOURCE_BARRIER>& v) {
  if (!v.empty()) l->ResourceBarrier(UINT(v.size()), v.data());
  v.clear();
}

// The R12 record of (r, sub): the ALL_SUBRESOURCES one, else the subresource's.
const StateRec* FindRec(const KeptTick& t, const ID3D12Resource* r, UINT sub) {
  const StateRec* one = nullptr;
  for (const StateRec& x : t.states) {
    if (x.resource != r) continue;
    if (x.subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES) return &x;
    if (x.subresource == sub) one = &x;
  }
  return one;
}

// A whole resource's state after the S_end -> S_start push (start) and after the replay (end): its R12 record, else the
// tracker's state now (no barrier in the tick: the state never changed).
void WholeStates(const KeptTick& t, ID3D12Resource* r, D3D12_RESOURCE_STATES tracked, D3D12_RESOURCE_STATES& start,
                 D3D12_RESOURCE_STATES& end) {
  const StateRec* rec = FindRec(t, r, 0);
  start = rec ? rec->start : tracked;
  end = rec ? rec->end : tracked;
}

// As the spike's TexDescCopyable (mx@9d961717:2484): not a buffer, single-sampled, not depth-stencil, index in range.
bool TexDescCopyable(const D3D12_RESOURCE_DESC& desc, UINT sub) {
  const UINT count = UINT(desc.MipLevels) *
                     (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1u : UINT(desc.DepthOrArraySize));
  return desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && desc.SampleDesc.Count <= 1 &&
         !(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) && sub < count;
}

// A placed-footprint copy between a texture subresource and a unit buffer (the spike's TexCopy, mx@9d961717:3901).
void TexCopy(ID3D12GraphicsCommandList* l, ID3D12Resource* texture, UINT sub, ID3D12Resource* buffer,
             const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint, bool to_texture) {
  D3D12_TEXTURE_COPY_LOCATION tex = {};
  tex.pResource = texture;
  tex.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  tex.SubresourceIndex = sub;
  D3D12_TEXTURE_COPY_LOCATION buf = {};
  buf.pResource = buffer;
  buf.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  buf.PlacedFootprint = footprint;
  if (to_texture) {
    l->CopyTextureRegion(&tex, 0, 0, 0, &buf, nullptr);
  } else {
    l->CopyTextureRegion(&buf, 0, 0, 0, &tex, nullptr);
  }
}

// The unit's copy of an RT (same description, rests in COPY_DEST), made on first need.
// `bytes`: the copy's copyable total (the copy_mb tally's RT bytes; fix round 1, review M2: read once when the copy is
// created or remade, under Dev() only, never per pass; 0 without Dev()).
ID3D12Resource* RtCopyFor(ID3D12Resource* rt, uint64_t& bytes) {
  PassObjects& o = St().obj;
  const D3D12_RESOURCE_DESC desc = rt->GetDesc();
  bytes = 0;
  for (RtCopy& c : o.rt_copies) {
    if (c.rt != rt) continue;
    const D3D12_RESOURCE_DESC have = c.copy->GetDesc();
    if (have.Width == desc.Width && have.Height == desc.Height && have.Format == desc.Format &&
        have.SampleDesc.Count == desc.SampleDesc.Count && have.MipLevels == desc.MipLevels &&
        have.DepthOrArraySize == desc.DepthOrArraySize && have.Dimension == desc.Dimension) {
      bytes = c.bytes;
      return c.copy.Get();
    }
    c.copy.Reset();  // an RT at a reused address: the last pass that used the copy is complete (PassObjects)
    c.rt = nullptr;
    c.bytes = 0;
  }
  D3D12_HEAP_PROPERTIES heap = {};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  RtCopy c;
  c.rt = rt;
  dev::CountAlloc();
  if (FAILED(o.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                               nullptr, IID_PPV_ARGS(&c.copy)))) {
    return nullptr;
  }
  if (Dev()) {  // Task 5b: CopyResource of every subresource
    const UINT subs = UINT(desc.MipLevels) *
                      (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1u : UINT(desc.DepthOrArraySize));
    UINT64 total = 0;
    o.device->GetCopyableFootprints(&desc, 0, subs, 0, nullptr, nullptr, nullptr, &total);
    c.bytes = total == UINT64_MAX ? 0 : total;
  }
  bytes = c.bytes;
  for (RtCopy& slot : o.rt_copies) {
    if (!slot.copy) {
      slot = std::move(c);
      return slot.copy.Get();
    }
  }
  const size_t cap = o.rt_copies.capacity();
  o.rt_copies.push_back(std::move(c));
  Grew(o.rt_copies, cap);
  return o.rt_copies.back().copy.Get();
}

bool BreakIs(const char* cls) { return std::strcmp(Latch().sw.break_class, cls) == 0; }

// ---- Task 5b: the `scaled` class (sdd/task-5b-design.md 8; rulings LEDGER V97) ----

// Design 5 (U1, V97 O4): a null aliasing barrier and a null UAV barrier (two scaled buffers alias the same heaps, and the
// base recorded each kept list as if it began after an ExecuteCommandLists boundary). Recorded only at scale > 1.
void AliasPair(ID3D12GraphicsCommandList* l) {
  D3D12_RESOURCE_BARRIER b[2] = {};
  b[0].Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
  b[0].Aliasing.pResourceBefore = nullptr;
  b[0].Aliasing.pResourceAfter = nullptr;
  b[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  b[1].UAV.pResource = nullptr;
  l->ResourceBarrier(2, b);
}

// The scaled class's copies of `merged` (unscaled extents with packed offsets) into sc.scaled_copies, and the buffers
// they use into sc.scaled_bufs: each span [s*A, (s+L)*A) clipped to the committed heaps (O7; `clipped` counts the rest),
// split per buffer (O8: b = min(g, count - 1)), placed at A x its packed offset plus its distance from the span start.
// With `start` (the pass) each piece also gets its offset in the start save; with `t` (the pass) each buffer gets its
// R12 states, else (the start list) both are its tracked state now. False, with `why`, when a span cannot be split, a
// buffer does not exist or a start offset is missing.
bool BuildScaledCopies(const std::vector<neutral::MergedRange>& merged, const std::vector<neutral::MergedRange>* start,
                       uint32_t area, const D3D12TextureCache& tc, const KeptTick* t, PassScratch& sc,
                       uint64_t& clipped, char* why, size_t why_size) {
  const size_t ccap = sc.scaled_copies.capacity(), bcap = sc.scaled_bufs.capacity();
  sc.scaled_copies.clear();
  sc.scaled_bufs.clear();
  clipped = 0;
  if (merged.empty()) return true;
  TcAccess::Heaps(tc, sc.heaps, [](const std::vector<uint8_t>& v, size_t cap) { Grew(v, cap); });
  bool ok = true;
  for (const neutral::MergedRange& m : merged) {
    // Fix round 1 (review M5): span -> clip -> pieces -> packed / start_packed in pass_rules.h (host cases there).
    const size_t pcap = sc.pieces.capacity(), lcap = sc.placed.capacity();
    const neutral::PlaceFail fail = neutral::PlaceScaledRange(m, start, area, sc.heaps, sc.pieces, sc.placed, clipped);
    Grew(sc.pieces, pcap);
    Grew(sc.placed, lcap);
    if (fail == neutral::PlaceFail::kSplit) {
      std::snprintf(why, why_size, "no pass: objects (scaled span split)");
      ok = false;
      break;
    }
    if (fail == neutral::PlaceFail::kStartOffset) {
      std::snprintf(why, why_size, "no pass: objects (scaled start offset)");
      ok = false;
      break;
    }
    for (const neutral::ScaledPlaced& q : sc.placed) {
      const neutral::ScaledPiece& p = q.piece;
      uint32_t slot = UINT32_MAX;
      for (uint32_t i = 0; i < uint32_t(sc.scaled_bufs.size()); ++i) {
        if (sc.scaled_bufs[i].buffer == p.buffer) slot = i;
      }
      if (slot == UINT32_MAX) {
        ScaledBuf b;
        b.buffer = p.buffer;
        D3D12_RESOURCE_STATES tracked = D3D12_RESOURCE_STATE_COMMON;
        b.resource = TcAccess::ScaledBuffer(tc, p.buffer, tracked);
        if (!b.resource) {
          std::snprintf(why, why_size, "no pass: objects (scaled buffer %u)", p.buffer);
          ok = false;
          break;
        }
        if (t) {
          WholeStates(*t, b.resource, tracked, b.start, b.end);
        } else {
          b.start = b.end = tracked;
        }
        slot = uint32_t(sc.scaled_bufs.size());
        sc.scaled_bufs.push_back(b);
      }
      ScaledCopy x;
      x.buffer = p.buffer;
      x.slot = slot;
      x.offset = p.offset;
      x.length = p.length;
      x.packed = q.packed;
      x.start_packed = q.start_packed;
      sc.scaled_copies.push_back(x);
    }
    if (!ok) break;
  }
  Grew(sc.scaled_copies, ccap);
  Grew(sc.scaled_bufs, bcap);
  return ok;
}

// The scaled copies between the scaled buffers and `unit` (to_scaled: unit -> buffers), at each copy's packed offset
// (save, restore) or start offset (use_start: the rewind); an AliasPair between two pieces in different buffers
// (consecutive buffers map the same heaps). Recorded only at scale > 1 (the copies are empty at scale 1). Returns the
// bytes copied.
uint64_t RecordScaledCopies(ID3D12GraphicsCommandList* l, const PassScratch& sc, ID3D12Resource* unit, bool to_scaled,
                            bool use_start) {
  uint64_t bytes = 0;
  uint32_t last = UINT32_MAX;
  for (const ScaledCopy& x : sc.scaled_copies) {
    if (last != UINT32_MAX && x.buffer != last) AliasPair(l);
    last = x.buffer;
    ID3D12Resource* r = sc.scaled_bufs[x.slot].resource;
    const uint64_t at = use_start ? x.start_packed : x.packed;
    if (to_scaled) {
      l->CopyBufferRegion(r, x.offset, unit, at, x.length);
    } else {
      l->CopyBufferRegion(unit, at, r, x.offset, x.length);
    }
    bytes += x.length;
  }
  return bytes;
}

// The scaled buffers' transitions: each buffer once per batch (sc.scaled_bufs is distinct), from its start or end state
// to `target` or back.
void ScaledBufBarriers(PassScratch& sc, bool use_end, D3D12_RESOURCE_STATES target, bool to_target) {
  for (const ScaledBuf& b : sc.scaled_bufs) {
    const D3D12_RESOURCE_STATES st = use_end ? b.end : b.start;
    PushTransition(sc.to, b.resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, to_target ? st : target,
                   to_target ? target : st);
  }
}

// The presenter's protected static conversion, named through a never-instantiated derived class (no base change).
struct PresenterConversion : ui::Presenter {
  using ui::Presenter::Packed10bpcRGBTo8bpcBytes;
};

// (4c): pred_<n>.png from the readback of the unit's image (complete: the caller waited), each texel converted by
// ui::Presenter::Packed10bpcRGBTo8bpcBytes into a RawImage of stride width x 4, as real_<n> (brief rev 2 m2).
void SavePred(uint32_t swap, ID3D12Resource* readback, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& fp) {
  char name[32];
  std::snprintf(name, sizeof(name), "pred_%u", swap);
  const uint32_t w = fp.Footprint.Width, h = fp.Footprint.Height;
  D3D12_RANGE read_range;
  read_range.Begin = SIZE_T(fp.Offset);
  read_range.End = SIZE_T(fp.Offset + uint64_t(fp.Footprint.RowPitch) * h);
  void* mapping = nullptr;
  if (!w || !h || FAILED(readback->Map(0, &read_range, &mapping))) {
    dev::Log("save failed %s map", name);
    return;
  }
  dev::CountAlloc();  // the image
  ui::RawImage image;
  image.width = w;
  image.height = h;
  image.stride = sizeof(uint32_t) * w;
  image.data.resize(image.stride * h);
  uint32_t* out = reinterpret_cast<uint32_t*>(image.data.data());
  for (uint32_t y = 0; y < h; ++y) {
    const uint32_t* row = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(mapping) + fp.Offset +
                                                            size_t(fp.Footprint.RowPitch) * y);
    for (uint32_t x = 0; x < w; ++x) out[size_t(w) * y + x] = PresenterConversion::Packed10bpcRGBTo8bpcBytes(row[x]);
  }
  D3D12_RANGE written = {0, 0};
  readback->Unmap(0, &written);
  char path[1200];
  std::snprintf(path, sizeof(path), "%s/%s.png", neutral::InstrumentDir(), name);
  uint32_t crc = 0;
  if (!dev::WritePng(path, image, crc)) {
    dev::Log("save failed %s write", name);
    return;
  }
  dev::Log("saved %s %ux%u crc %08x", name, w, h, crc);
}

// ---- B3b (4b-ii, brief rev 2 M4): the start save ----

// At a kept tick's close (its own swap, well-formed): its ranges, and its texture destinations with their last
// StateAfter (copyable ones only, held by reference), for the next kept tick's start save.
void CarryTick(KeptTick& t, uint32_t swap) {
  UnitState& s = St();
  const uint32_t slot = swap & 1;
  const size_t rcap = s.carry_ranges[slot].capacity();
  s.carry_ranges[slot].assign(t.ranges.begin(), t.ranges.end());
  Grew(s.carry_ranges[slot], rcap);
  const size_t scap = s.carry_scaled[slot].capacity();  // Task 5b: the scaled class, same slot and swap number
  s.carry_scaled[slot].assign(t.scaled_ranges.begin(), t.scaled_ranges.end());
  Grew(s.carry_scaled[slot], scap);
  s.carry_ranges_swap[slot] = swap;
  // Fix round 1 (I1): two slots, as the ranges. The other slot holds tick N-1's destinations (this is N): their state
  // now is this tick's last StateAfter when it moved them, so they stay right for tick N+1's start save.
  std::vector<StartTex>& older = s.carry_tex[slot ^ 1];
  if (s.carry_tex_swap[slot ^ 1] == swap - 1) {
    for (StartTex& x : older) {
      if (const StateRec* rec = FindRec(t, x.resource.Get(), x.sub)) {
        x.state_sub = rec->subresource;
        x.state = rec->end;
      }
    }
  }
  std::vector<StartTex>& mine = s.carry_tex[slot];
  mine.clear();  // the references of tick N-2's destinations go (their start save and pass are complete)
  s.carry_tex_swap[slot] = swap;
  for (uint32_t i = 0; i < t.lists; ++i) {
    ListAccess::Scan(
        t.kept[i].stream, SIZE_MAX, [](SIZE_T) {}, [](ID3D12Resource*) {},
        [&](const D3D12_TEXTURE_COPY_LOCATION& dst) {
          if (!dst.pResource || dst.Type != D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX) return;
          if (dst.pResource == s.swap_in.guest_output) return;
          for (const StartTex& x : mine) {
            if (x.resource.Get() == dst.pResource && x.sub == dst.SubresourceIndex) return;
          }
          const StateRec* rec = FindRec(t, dst.pResource, dst.SubresourceIndex);
          if (!rec || !TexDescCopyable(dst.pResource->GetDesc(), dst.SubresourceIndex)) return;
          StartTex x;
          x.resource = dst.pResource;  // AddRef: held until the next kept tick's start save is replaced
          x.sub = dst.SubresourceIndex;
          x.state_sub = rec->subresource;
          x.state = rec->end;
          const size_t cap = mine.capacity();
          mine.push_back(std::move(x));
          Grew(mine, cap);
        },
        [](size_t, const D3D12_RESOURCE_TRANSITION_BARRIER&) {});
  }
}

// A kept tick's first BeginSubmission, after StartTick's hold wait: the start content of the ranges ticks N-2 and N-1
// wrote and of the textures tick N-1 loaded, copied into the start buffers in the unit's start list, queued before the
// tick's own lists (one signal, no wait). Nothing when the tick before was not kept (the pass then stands down: no
// start save) or after the unit's end.
void TakeStartSave(D3D12CommandProcessor& cp, uint32_t swap) {
  UnitState& s = St();
  PassObjects& o = s.obj;
  s.start_swap = UINT32_MAX;
  s.start_over_cap = false;
  s.start_ranges.clear();
  s.start_scaled.clear();
  s.start_scaled_incomplete = false;
  s.start_copied = 0;
  s.start_clipped = 0;
  s.start_tex.clear();  // the earlier tick's references: its pass is complete (the hold wait came first)
  if (g_finished || swap == 0 || s.carry_tex_swap[(swap - 1) & 1] != swap - 1) return;
  // Fix round 1 (I1): the texture start set is the union of ticks N-1 and N-2's destinations (pass_rules.h
  // UnionTextures); the references are copied (AddRef) and held until the next StartTick.
  {
    const std::vector<StartTex>& newer = s.carry_tex[(swap - 1) & 1];
    const bool have_older = swap >= 2 && s.carry_tex_swap[(swap - 2) & 1] == swap - 2;
    const std::vector<StartTex>& older = s.carry_tex[(swap - 2) & 1];
    auto keys_of = [](const std::vector<StartTex>& v, std::vector<neutral::TexKey>& out) {
      const size_t cap = out.capacity();
      out.clear();
      for (const StartTex& x : v) out.push_back(neutral::TexKey{uintptr_t(x.resource.Get()), x.sub});
      Grew(out, cap);
    };
    keys_of(newer, s.keys_newer);
    if (have_older) {
      keys_of(older, s.keys_older);
    } else {
      s.keys_older.clear();
    }
    const size_t pcap = s.picks.capacity();
    neutral::UnionTextures(s.keys_newer, s.keys_older, s.picks);
    Grew(s.picks, pcap);
    const size_t tcap = s.start_tex.capacity();
    for (const neutral::TexPick& p : s.picks) s.start_tex.push_back(p.newer ? newer[p.index] : older[p.index]);
    Grew(s.start_tex, tcap);
  }
  PassScratch& sc = s.scratch;
  // Fix round 1 (review M5): ticks N-1's and N-2's carried extents through pass_rules.h GatherCarried (host cases).
  const size_t rin_cap = sc.ranges_in.capacity();
  neutral::GatherCarried(swap, s.carry_ranges_swap, s.carry_ranges, sc.ranges_in);
  Grew(sc.ranges_in, rin_cap);
  const size_t scap = s.start_ranges.capacity();
  const uint64_t range_bytes = neutral::MergeRanges(sc.ranges_in, s.start_ranges);
  Grew(s.start_ranges, scap);
  // Task 5b: the scaled class's start extents, ticks N-2 and N-1's (merged on unscaled addresses; A x wider in
  // start_scaled). Empty at scale 1 (NoteRange is never called with scaled = true there).
  uint32_t scale_x = 1, scale_y = 1;
  CpAccess::Scale(cp, scale_x, scale_y);
  const uint32_t area = scale_x * scale_y;
  const size_t sin_cap = sc.scaled_in.capacity();
  neutral::GatherCarried(swap, s.carry_ranges_swap, s.carry_scaled, sc.scaled_in);
  Grew(sc.scaled_in, sin_cap);
  const size_t sscap = s.start_scaled.capacity();
  const uint64_t scaled_bytes = neutral::MergeRanges(sc.scaled_in, s.start_scaled) * area;
  Grew(s.start_scaled, sscap);
  ID3D12Device* device = CpAccess::Device(cp);
  D3D12SharedMemory* shm_owner = CpAccess::Shm(cp);
  ID3D12CommandQueue* queue = CpAccess::Queue(cp);
  if (!device || !shm_owner || !queue || !EnsureObjects(device) || !ObjectsReady()) return;
  // Task 5b: the scaled copies (start_packed unused here: `packed` is the place in start_scaled). A span that cannot be
  // placed or a clip leaves bytes out of the start save: a pass with scaled extents then stands down.
  sc.scaled_copies.clear();
  sc.scaled_bufs.clear();
  if (!s.start_scaled.empty()) {
    D3D12TextureCache* tc = CpAccess::Tc(cp);
    char why[64];
    if (!tc || !BuildScaledCopies(s.start_scaled, nullptr, area, *tc, nullptr, sc, s.start_clipped, why, sizeof(why))) {
      s.start_scaled_incomplete = true;
      sc.scaled_copies.clear();
      sc.scaled_bufs.clear();
    }
    if (s.start_clipped) s.start_scaled_incomplete = true;
  }
  const bool have_scaled = !sc.scaled_copies.empty();
  uint64_t tex_bytes = 0;
  for (StartTex& x : s.start_tex) {
    const D3D12_RESOURCE_DESC desc = x.resource->GetDesc();
    UINT rows = 0;
    UINT64 row_bytes = 0, total = 0;
    const uint64_t offset = (tex_bytes + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1) &
                            ~uint64_t(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1);
    device->GetCopyableFootprints(&desc, x.sub, 1, offset, &x.footprint, &rows, &row_bytes, &total);
    if (!total || total == UINT64_MAX) {
      x.resource.Reset();  // left out: tick N's pass stands down if it writes this one
      continue;
    }
    tex_bytes = offset + total;
    s.start_copied += total;  // Task 5b: the dev line's start bytes
  }
  // Task 5b (V97 O2): per-class caps; the texture cap is today's at A = 1.
  if (!neutral::RangeBytesAllowed(range_bytes) || !neutral::TextureBytesAllowed(tex_bytes, area) ||
      !neutral::ScaledBytesAllowed(scaled_bytes)) {
    s.start_over_cap = true;
    return;
  }
  if (!EnsureBuffer(o.start_resolve, range_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON) ||
      !EnsureBuffer(o.start_texture, tex_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON) ||
      (have_scaled &&
       !EnsureBuffer(o.start_scaled, scaled_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON))) {
    return;
  }
  ID3D12Resource* start_scaled = o.start_scaled.resource.Get();
  ID3D12Resource* shm = shm_owner->GetBuffer();
  const D3D12_RESOURCE_STATES shm_state = shm_owner->unlocked_buffer_state();
  ID3D12GraphicsCommandList* l = o.start_list.Get();
  if (FAILED(o.start_allocator->Reset()) || FAILED(l->Reset(o.start_allocator.Get(), nullptr))) return;
  UnitBegin(l, GpuPart::kStartSave, swap);  // B3d: the start save's begin stamp, its list's first command
  constexpr UINT kAll = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  constexpr D3D12_RESOURCE_STATES kSrc = D3D12_RESOURCE_STATE_COPY_SOURCE, kDst = D3D12_RESOURCE_STATE_COPY_DEST,
                                  kCommon = D3D12_RESOURCE_STATE_COMMON;
  const bool have_ranges = shm && !s.start_ranges.empty();
  auto tex_barriers = [&](bool to_src) {
    for (size_t i = 0; i < s.start_tex.size(); ++i) {
      const StartTex& x = s.start_tex[i];
      if (!x.resource) continue;
      bool dup = false;
      for (size_t j = 0; j < i && !dup; ++j) {
        dup = s.start_tex[j].resource.Get() == x.resource.Get() && s.start_tex[j].state_sub == x.state_sub;
      }
      if (!dup) PushTransition(sc.to, x.resource.Get(), x.state_sub, to_src ? x.state : kSrc, to_src ? kSrc : x.state);
    }
  };
  // Task 5b (design 8.2): at scale > 1 a barrier pair before and after the copies (O4: none at scale 1).
  const bool scaled_pass = area > 1;
  if (scaled_pass) AliasPair(l);
  if (have_ranges) {
    PushTransition(sc.to, shm, kAll, shm_state, kSrc);
    PushTransition(sc.to, o.start_resolve.resource.Get(), kAll, kCommon, kDst);
  }
  if (have_scaled) {  // the tracked states now (design 5, as shm_state above)
    ScaledBufBarriers(sc, false, kSrc, true);
    PushTransition(sc.to, start_scaled, kAll, kCommon, kDst);
  }
  if (tex_bytes) PushTransition(sc.to, o.start_texture.resource.Get(), kAll, kCommon, kDst);
  tex_barriers(true);
  FlushBarriers(l, sc.to);
  if (have_ranges) {
    for (const neutral::MergedRange& m : s.start_ranges) {
      l->CopyBufferRegion(o.start_resolve.resource.Get(), m.offset, shm, m.address, m.length);
      s.start_copied += m.length;
    }
  }
  if (have_scaled) s.start_copied += RecordScaledCopies(l, sc, start_scaled, false, false);
  for (const StartTex& x : s.start_tex) {
    if (x.resource) TexCopy(l, x.resource.Get(), x.sub, o.start_texture.resource.Get(), x.footprint, false);
  }
  if (have_ranges) {
    PushTransition(sc.to, shm, kAll, kSrc, shm_state);
    PushTransition(sc.to, o.start_resolve.resource.Get(), kAll, kDst, kCommon);
  }
  if (have_scaled) {
    ScaledBufBarriers(sc, false, kSrc, false);
    PushTransition(sc.to, start_scaled, kAll, kDst, kCommon);
  }
  if (tex_bytes) PushTransition(sc.to, o.start_texture.resource.Get(), kAll, kDst, kCommon);
  tex_barriers(false);
  FlushBarriers(l, sc.to);
  if (scaled_pass) AliasPair(l);
  UnitEnd(l, GpuPart::kStartSave);  // B3d: end stamp and resolve, the last commands before Close
  if (FAILED(l->Close())) {
    UnitDisarm(GpuPart::kStartSave);  // B3d (M1): recorded, never executed
    return;
  }
  ID3D12CommandList* lists[1] = {l};
  queue->ExecuteCommandLists(1, lists);
  const uint64_t start_value = o.marks.Signal(false);
  queue->Signal(o.fence.Get(), start_value);
  UnitSubmitted(GpuPart::kStartSave, start_value);  // B3d (M1): submitted with the value its Signal used
  s.start_swap = swap;
}

// Records the pass of the closing tick `swap` into the unit's lists, executes them back to back and signals the unit's
// fence once (brief rev 2 M5); never waits. On a stand-down, `text` names the reason and nothing is submitted.
neutral::PassBlock RecordPass(const Context& ctx, uint32_t swap, char* text, size_t text_size) {
  using neutral::PassBlock;
  UnitState& s = St();
  KeptTick& t = s.tick;
  PassScratch& sc = s.scratch;
  PassObjects& o = s.obj;
  D3D12CommandProcessor& cp = *ctx.cp;
  auto block = [&](PassBlock b, const char* what) {
    UnitDisarm(GpuPart::kPass);  // B3d (M1): a stand-down after the begin stamp frees its pair (no-op before it)
    std::snprintf(text, text_size, "%s", what);
    return b;
  };
  // The swap tail (brief rev 2 B1) and the swap pass's inputs.
  if (!(t.swap_tail_set && t.swap_tail_list + 1 == t.lists)) return block(PassBlock::kNoSwapTail, "no pass: no swap tail");
  const SwapInputs& in = s.swap_in;
  if (s.swap_in_swap != swap || !in.swap_texture || !in.width || !in.height) {
    return block(PassBlock::kNoSwapInputs, "no pass: no swap inputs");
  }
  D3D12RenderTargetCache* rtc = CpAccess::Rtc(cp);
  D3D12SharedMemory* shm_owner = CpAccess::Shm(cp);
  ID3D12CommandQueue* queue = CpAccess::Queue(cp);
  ID3D12Device* device = CpAccess::Device(cp);
  if (!rtc || !shm_owner || !queue || !device) return block(PassBlock::kObjects, "no pass: objects (processor)");
  // The plan: RTs written (Q3), texture destinations, the tail's barriers.
  RtcAccess::Rts(*rtc, sc.rts, [](const std::vector<RtInfo>& v, size_t cap) { Grew(v, cap); });
  sc.wholes.clear();
  sc.texs.clear();
  sc.tail.clear();
  SIZE_T first_unmapped = 0;
  uint32_t unmapped = 0;
  auto add_rt = [&](const RtInfo& rt) {
    for (const WholeItem& w : sc.wholes) {
      if (w.resource == rt.resource) return;
    }
    WholeItem w;
    w.resource = rt.resource;
    WholeStates(t, rt.resource, rt.state, w.start, w.end);
    const size_t cap = sc.wholes.capacity();
    sc.wholes.push_back(w);
    Grew(sc.wholes, cap);
  };
  auto rt_of = [&](const ID3D12Resource* r) -> const RtInfo* {
    for (const RtInfo& rt : sc.rts) {
      if (rt.resource == r) return &rt;
    }
    return nullptr;
  };
  bool walk_ok = true;
  for (uint32_t i = 0; i < t.lists; ++i) {
    const size_t limit = i == t.swap_tail_list ? t.swap_tail_elements : SIZE_MAX;
    walk_ok = walk_ok && ListAccess::Scan(
        t.kept[i].stream, limit,
        [&](SIZE_T h) {
          if (!h || RtcAccess::IsNullRtv(*rtc, h)) return;
          for (const RtInfo& rt : sc.rts) {
            if (rt.draw == h || rt.load == h) {
              add_rt(rt);
              return;
            }
          }
          if (!unmapped++) first_unmapped = h;
        },
        [&](ID3D12Resource* r) {
          if (const RtInfo* rt = rt_of(r)) add_rt(*rt);
        },
        [&](const D3D12_TEXTURE_COPY_LOCATION& dst) {
          if (!dst.pResource || dst.Type != D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX) return;
          if (dst.pResource == in.guest_output || rt_of(dst.pResource)) return;
          for (const TexItem& x : sc.texs) {
            if (x.resource == dst.pResource && x.sub == dst.SubresourceIndex) return;
          }
          TexItem x;
          x.resource = dst.pResource;
          x.sub = dst.SubresourceIndex;
          const size_t cap = sc.texs.capacity();
          sc.texs.push_back(x);
          Grew(sc.texs, cap);
        },
        [&](size_t, const D3D12_RESOURCE_TRANSITION_BARRIER& b) {
          if (const RtInfo* rt = rt_of(b.pResource)) add_rt(*rt);
        });
  }
  // The tail (barriers after the mark in the last list): the state the replay leaves each in, and its S_end.
  const size_t mark = t.swap_tail_elements;
  walk_ok = walk_ok && ListAccess::Scan(
      t.kept[t.swap_tail_list].stream, SIZE_MAX, [](SIZE_T) {}, [](ID3D12Resource*) {},
      [](const D3D12_TEXTURE_COPY_LOCATION&) {},
      [&](size_t at, const D3D12_RESOURCE_TRANSITION_BARRIER& b) {
        if (at < mark) return;
        for (const TailItem& x : sc.tail) {
          if (x.resource == b.pResource && x.sub == b.Subresource) return;
        }
        const StateRec* rec = FindRec(t, b.pResource, b.Subresource);
        TailItem x;
        x.resource = b.pResource;
        x.sub = b.Subresource;
        x.at_mark = b.StateBefore;
        x.end = rec ? rec->end : b.StateAfter;
        const size_t cap = sc.tail.capacity();
        sc.tail.push_back(x);
        Grew(sc.tail, cap);
      });
  if (!walk_ok) return block(PassBlock::kMalformed, "no pass: malformed stream");
  // Texture destinations: R12 states and footprints in the save buffer.
  uint32_t not_copyable = 0;
  uint64_t tex_bytes = 0;
  for (TexItem& x : sc.texs) {
    const StateRec* rec = FindRec(t, x.resource, x.sub);
    const D3D12_RESOURCE_DESC desc = x.resource->GetDesc();
    if (!rec || !TexDescCopyable(desc, x.sub)) {
      ++not_copyable;
      continue;
    }
    x.state_sub = rec->subresource;
    x.start = rec->start;
    x.end = rec->end;
    UINT rows = 0;
    UINT64 row_bytes = 0, total = 0;
    const uint64_t offset = (tex_bytes + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1) &
                            ~uint64_t(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1);
    device->GetCopyableFootprints(&desc, x.sub, 1, offset, &x.footprint, &rows, &row_bytes, &total);
    if (!total || total == UINT64_MAX) {
      ++not_copyable;
      continue;
    }
    tex_bytes = offset + total;
    x.bytes = total;  // Task 5b: the copy_mb tally
  }
  // The tick's ranges, merged (resolve class).
  const size_t ranges_in_cap = sc.ranges_in.capacity();
  sc.ranges_in.assign(t.ranges.begin(), t.ranges.end());
  Grew(sc.ranges_in, ranges_in_cap);  // fix round 1 (V47 (5))
  const size_t ranges_cap = sc.ranges.capacity();
  const uint64_t range_bytes = neutral::MergeRanges(sc.ranges_in, sc.ranges);
  Grew(sc.ranges, ranges_cap);
  // Task 5b: the tick's scaled extents, merged on unscaled addresses (the scaled class); A x the bytes. Empty at scale 1.
  uint32_t scale_x = 1, scale_y = 1;
  CpAccess::Scale(cp, scale_x, scale_y);
  const uint32_t area = scale_x * scale_y;
  const bool scaled_pass = area > 1;  // V97 O4: every barrier pair and downscale copy below is recorded only then
  const size_t scaled_in_cap = sc.scaled_in.capacity();
  sc.scaled_in.assign(t.scaled_ranges.begin(), t.scaled_ranges.end());
  Grew(sc.scaled_in, scaled_in_cap);
  const size_t scaled_cap = sc.scaled.capacity();
  const uint64_t scaled_bytes = neutral::MergeRanges(sc.scaled_in, sc.scaled) * area;
  Grew(sc.scaled, scaled_cap);
  // (4b-ii) the start save's coverage (M4): every range and texture destination of this tick inside it.
  const bool have_start = s.start_swap == swap;
  uint32_t missing_ranges = 0, missing_texs = 0, missing_scaled = 0;
  if (have_start) {
    missing_ranges = neutral::CountUncoveredRanges(s.start_ranges, sc.ranges);
    // Task 5b: the scaled extents inside the start save's, and none of its bytes left out (clip or refusal there).
    missing_scaled = neutral::CountUncoveredRanges(s.start_scaled, sc.scaled);
    if (!sc.scaled.empty() && s.start_scaled_incomplete && missing_scaled == 0) missing_scaled = 1;
    // Fix round 1 (I2): the tested neutral rule (pass_rules.h FindTexture / CountMissingTextures).
    const size_t hcap = s.keys_have.capacity(), ncap = s.keys_need.capacity();
    s.keys_have.clear();
    for (const StartTex& st : s.start_tex) s.keys_have.push_back(neutral::TexKey{uintptr_t(st.resource.Get()), st.sub});
    s.keys_need.clear();
    for (const TexItem& x : sc.texs) s.keys_need.push_back(neutral::TexKey{uintptr_t(x.resource), x.sub});
    Grew(s.keys_have, hcap);
    Grew(s.keys_need, ncap);
    missing_texs = neutral::CountMissingTextures(s.keys_have, s.keys_need);
    for (size_t i = 0; i < sc.texs.size(); ++i) {
      const size_t at = neutral::FindTexture(s.keys_have, s.keys_need[i]);
      if (at != neutral::kNoTexture) sc.texs[i].start_offset = s.start_tex[at].footprint.Offset;
    }
  }
  // The rest of m3's order (unmapped RT write, no start save, uncovered start save, range cap), then the checks only
  // this unit has (texture destinations it cannot copy).
  neutral::PassFacts f;
  f.unmapped_rt = unmapped != 0;
  f.no_start_save = !have_start && !s.start_over_cap;
  f.start_save_missing = missing_ranges != 0 || missing_texs != 0 || missing_scaled != 0;
  // Task 5b (V97 O2): per-class caps (shared memory kRangeCap as before; texture today's cap at A = 1; scaled 1 GiB).
  f.range_cap = s.start_over_cap || !neutral::RangeBytesAllowed(range_bytes) ||
                !neutral::TextureBytesAllowed(tex_bytes, area) || !neutral::ScaledBytesAllowed(scaled_bytes);
  f.not_copyable = not_copyable != 0;
  switch (neutral::FirstBlock(f)) {
    case PassBlock::kUnmappedRt:
      std::snprintf(text, text_size, "no pass: rt handle 0x%llx unmapped (%u writes)",
                    static_cast<unsigned long long>(first_unmapped), unmapped);
      return PassBlock::kUnmappedRt;
    case PassBlock::kNoStartSave:
      return block(PassBlock::kNoStartSave, "no start save");
    case PassBlock::kStartSaveMissing:
      if (missing_ranges) {
        std::snprintf(text, text_size, "start save missing resolve %u", missing_ranges);
      } else if (missing_scaled) {
        std::snprintf(text, text_size, "start save missing scaled %u", missing_scaled);  // Task 5b
      } else {
        std::snprintf(text, text_size, "start save missing texture %u", missing_texs);
      }
      return PassBlock::kStartSaveMissing;
    case PassBlock::kRangeCap:
      std::snprintf(text, text_size, "range cap: ranges %zu bytes %llu texture bytes %llu scaled bytes %llu%s",
                    sc.ranges.size(), static_cast<unsigned long long>(range_bytes),
                    static_cast<unsigned long long>(tex_bytes), static_cast<unsigned long long>(scaled_bytes),
                    s.start_over_cap ? " (start save)" : "");
      return PassBlock::kRangeCap;
    case PassBlock::kNotCopyable:
      std::snprintf(text, text_size, "no pass: texture destinations not copyable %u", not_copyable);
      return PassBlock::kNotCopyable;
    default:
      break;
  }
  ID3D12Resource* start_resolve = o.start_resolve.resource.Get();
  ID3D12Resource* start_texture = o.start_texture.resource.Get();
  ID3D12Resource* start_scaled = o.start_scaled.resource.Get();  // Task 5b
  if ((!sc.ranges.empty() && !start_resolve) || (!sc.texs.empty() && !start_texture) ||
      (!sc.scaled.empty() && !start_scaled)) {
    return block(PassBlock::kNoStartSave, "no start save");
  }
  // R10's replay-time union (mx@9d961717:5724-5752): the readback buffers live now.
  CpAccess::ReadbackSet(cp, sc.readback_now);
  // The objects. The previous pass must be complete before its lists, buffers or image are reused (it is: the next
  // kept tick's first BeginSubmission waits for it; checked again here, a stand-down and never a wait).
  if (!EnsureObjects(device) || !ObjectsReady()) return block(PassBlock::kObjects, "no pass: objects");
  // Fix round 1 (m2): the last PASS's value, not this tick's own start save (signalled after it).
  if (neutral::PassReuseBlocked(o.marks, o.fence->GetCompletedValue())) {
    return block(PassBlock::kObjects, "no pass: previous pass in flight");
  }
  D3D12_RESOURCE_STATES edram_tracked = D3D12_RESOURCE_STATE_COMMON;
  ID3D12Resource* edram = RtcAccess::Edram(*rtc, edram_tracked);
  const uint64_t edram_bytes = edram ? edram->GetDesc().Width : 0;
  // Task 5b: the scaled class's copies (i), and the readback downscale buffer whole (ii, V97 O6), at scale > 1 only.
  uint64_t pass_clipped = 0;
  sc.scaled_copies.clear();
  sc.scaled_bufs.clear();
  if (!sc.scaled.empty()) {
    D3D12TextureCache* tc = CpAccess::Tc(cp);
    if (!tc) return block(PassBlock::kObjects, "no pass: objects (texture cache)");
    char why[64];
    if (!BuildScaledCopies(sc.scaled, &s.start_scaled, area, *tc, &t, sc, pass_clipped, why, sizeof(why))) {
      return block(PassBlock::kObjects, why);
    }
  }
  const bool have_scaled = !sc.scaled_copies.empty();
  uint64_t downscale_bytes = 0;
  ID3D12Resource* downscale = scaled_pass ? CpAccess::Downscale(cp, downscale_bytes) : nullptr;
  if (!downscale_bytes) downscale = nullptr;
  D3D12_RESOURCE_STATES downscale_start = D3D12_RESOURCE_STATE_UNORDERED_ACCESS, downscale_end = downscale_start;
  if (downscale) WholeStates(t, downscale, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, downscale_start, downscale_end);
  if (!EnsureImage(in.width, in.height) ||
      !EnsureBuffer(o.save_resolve, range_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON) ||
      !EnsureBuffer(o.save_texture, tex_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON) ||
      !EnsureBuffer(o.save_edram, edram_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON) ||
      (have_scaled &&
       !EnsureBuffer(o.save_scaled, scaled_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON)) ||
      (downscale &&
       !EnsureBuffer(o.save_downscale, downscale_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON))) {
    return block(PassBlock::kObjects, "no pass: objects (image or buffers)");
  }
  ID3D12Resource* save_scaled = o.save_scaled.resource.Get();
  ID3D12Resource* save_downscale = o.save_downscale.resource.Get();
  for (WholeItem& w : sc.wholes) {
    w.copy = RtCopyFor(w.resource, w.tally);  // fix round 1 (review M2): the RT bytes cached with the copy
    if (!w.copy) return block(PassBlock::kObjects, "no pass: objects (rt copy)");
  }
  // (4c, M4 second half) a shot swap (n or n - 1 in DOA4_UF_SHOTS, as real_<n>) with Instrumented(): the readback.
  const dev::Switches& sw = Latch().sw;
  const bool shot = Dev() && neutral::ShotSwap(sw.shots, sw.shot_count, swap);
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT shot_footprint = {};
  if (shot) {
    const D3D12_RESOURCE_DESC image_desc = o.image->GetDesc();
    UINT rows = 0;
    UINT64 row_bytes = 0, total = 0;
    device->GetCopyableFootprints(&image_desc, 0, 1, 0, &shot_footprint, &rows, &row_bytes, &total);
    if (!total || total == UINT64_MAX ||
        !EnsureBuffer(o.readback, total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)) {
      return block(PassBlock::kObjects, "no pass: objects (readback)");
    }
  }
  if (edram) {
    WholeItem w;
    w.resource = edram;
    w.copy = o.save_edram.resource.Get();
    w.buffer = true;
    w.bytes = edram_bytes;
    w.tally = edram_bytes;
    WholeStates(t, edram, edram_tracked, w.start, w.end);
    const size_t cap = sc.wholes.capacity();
    sc.wholes.push_back(w);
    Grew(sc.wholes, cap);
  }
  ID3D12Resource* shm = shm_owner->GetBuffer();
  D3D12_RESOURCE_STATES shm_start, shm_end;
  WholeStates(t, shm, shm_owner->unlocked_buffer_state(), shm_start, shm_end);
  const bool have_ranges = shm && !sc.ranges.empty();
  const bool have_texs = !sc.texs.empty();
  ID3D12Resource* save_resolve = o.save_resolve.resource.Get();
  ID3D12Resource* save_texture = o.save_texture.resource.Get();
  constexpr UINT kAll = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  constexpr D3D12_RESOURCE_STATES kSrc = D3D12_RESOURCE_STATE_COPY_SOURCE, kDst = D3D12_RESOURCE_STATE_COPY_DEST,
                                  kCommon = D3D12_RESOURCE_STATE_COMMON;
  // Per (texture, record subresource) once: the batch must not name a subresource twice.
  auto tex_barriers = [&](bool use_end, D3D12_RESOURCE_STATES target, bool to_target) {
    for (size_t i = 0; i < sc.texs.size(); ++i) {
      const TexItem& x = sc.texs[i];
      bool dup = false;
      for (size_t j = 0; j < i && !dup; ++j) {
        dup = sc.texs[j].resource == x.resource && sc.texs[j].state_sub == x.state_sub;
      }
      if (dup) continue;
      const D3D12_RESOURCE_STATES st = use_end ? x.end : x.start;
      PushTransition(sc.to, x.resource, x.state_sub, to_target ? st : target, to_target ? target : st);
    }
  };
  if (FAILED(o.allocator->Reset())) return block(PassBlock::kObjects, "no pass: allocator reset");
  // List 0: states S_end -> S_start (R12), then the saves of resolve, texture (end content), edram and rt.
  ID3D12GraphicsCommandList* pre = PassList(0);
  if (!pre || FAILED(pre->Reset(o.allocator.Get(), nullptr))) return block(PassBlock::kObjects, "no pass: list");
  UnitBegin(pre, GpuPart::kPass, swap);  // B3d: the pass's begin stamp, the first command of pre
  for (const StateRec& r : t.states) PushTransition(sc.to, r.resource, r.subresource, r.end, r.start);
  FlushBarriers(pre, sc.to);
  // Task 5b: the copy_mb tally (pass_rules.h CopyTally), every copy below added as recorded; the tick's start save.
  neutral::CopyTally& tally = s.tally;
  tally.Reset();
  if (have_start) tally.Add(neutral::CopyClass::kShm, neutral::CopyStep::kStart, s.start_copied);
  tally.Clip(pass_clipped + (have_start ? s.start_clipped : 0));
  using CopyCls = neutral::CopyClass;
  using CopyStp = neutral::CopyStep;
  if (scaled_pass) AliasPair(pre);  // Task 5b (design 8.2, O4): before the first scaled copy
  if (have_ranges) {
    PushTransition(sc.to, shm, kAll, shm_start, kSrc);
    PushTransition(sc.to, save_resolve, kAll, kCommon, kDst);
  }
  if (have_scaled) {
    ScaledBufBarriers(sc, false, kSrc, true);
    PushTransition(sc.to, save_scaled, kAll, kCommon, kDst);
  }
  if (downscale) {
    PushTransition(sc.to, downscale, kAll, downscale_start, kSrc);
    PushTransition(sc.to, save_downscale, kAll, kCommon, kDst);
  }
  if (have_texs) {
    tex_barriers(false, kSrc, true);
    PushTransition(sc.to, save_texture, kAll, kCommon, kDst);
  }
  for (const WholeItem& w : sc.wholes) {
    PushTransition(sc.to, w.resource, kAll, w.start, kSrc);
    if (w.buffer) PushTransition(sc.to, w.copy, kAll, kCommon, kDst);
  }
  FlushBarriers(pre, sc.to);
  if (have_ranges) {
    for (const neutral::MergedRange& m : sc.ranges) {
      pre->CopyBufferRegion(save_resolve, m.offset, shm, m.address, m.length);
      tally.Add(CopyCls::kShm, CopyStp::kSave, m.length);
    }
  }
  if (have_scaled) tally.Add(CopyCls::kScaled, CopyStp::kSave, RecordScaledCopies(pre, sc, save_scaled, false, false));
  if (downscale) {
    pre->CopyBufferRegion(save_downscale, 0, downscale, 0, downscale_bytes);
    tally.Add(CopyCls::kDownscale, CopyStp::kSave, downscale_bytes);
  }
  for (const TexItem& x : sc.texs) {
    TexCopy(pre, x.resource, x.sub, save_texture, x.footprint, false);
    tally.Add(CopyCls::kTexture, CopyStp::kSave, x.bytes);
  }
  for (const WholeItem& w : sc.wholes) {
    if (w.buffer) {
      pre->CopyBufferRegion(w.copy, 0, w.resource, 0, w.bytes);
    } else {
      pre->CopyResource(w.copy, w.resource);
    }
    tally.Add(w.buffer ? CopyCls::kEdram : CopyCls::kRt, CopyStp::kSave, w.tally);
  }
  if (have_ranges) PushTransition(sc.to, shm, kAll, kSrc, shm_start);
  if (have_scaled) ScaledBufBarriers(sc, false, kSrc, false);
  if (downscale) PushTransition(sc.to, downscale, kAll, kSrc, downscale_start);
  if (have_texs) tex_barriers(false, kSrc, false);
  for (const WholeItem& w : sc.wholes) PushTransition(sc.to, w.resource, kAll, kSrc, w.start);
  FlushBarriers(pre, sc.to);
  // (4b-ii) the rewind: the start content of the tick's ranges and texture destinations written back (the spike's
  // RewindFill mx@9d961717:4215 and TexRewindFill 4384, from the start save of TakeStartSave). Task 5b: and of the
  // scaled extents (from start_scaled); the downscale buffer has no rewind (rewritten before read within a tick).
  if (have_ranges) {
    PushTransition(sc.to, shm, kAll, shm_start, kDst);
    PushTransition(sc.to, start_resolve, kAll, kCommon, kSrc);
  }
  if (have_scaled) {
    ScaledBufBarriers(sc, false, kDst, true);
    PushTransition(sc.to, start_scaled, kAll, kCommon, kSrc);
  }
  if (have_texs) {
    tex_barriers(false, kDst, true);
    PushTransition(sc.to, start_texture, kAll, kCommon, kSrc);
  }
  FlushBarriers(pre, sc.to);
  if (have_ranges) {
    for (const neutral::MergedRange& m : sc.ranges) {
      pre->CopyBufferRegion(shm, m.address, start_resolve, neutral::StartOffsetFor(s.start_ranges, m.address, m.length),
                            m.length);
      tally.Add(CopyCls::kShm, CopyStp::kRewind, m.length);
    }
  }
  if (have_scaled) tally.Add(CopyCls::kScaled, CopyStp::kRewind, RecordScaledCopies(pre, sc, start_scaled, true, true));
  for (const TexItem& x : sc.texs) {
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp = x.footprint;
    fp.Offset = x.start_offset;  // the same description, so the same layout at the start copy's offset
    TexCopy(pre, x.resource, x.sub, start_texture, fp, true);
    tally.Add(CopyCls::kTexture, CopyStp::kRewind, x.bytes);
  }
  if (have_ranges) {
    PushTransition(sc.to, shm, kAll, kDst, shm_start);
    PushTransition(sc.to, start_resolve, kAll, kSrc, kCommon);
  }
  if (have_scaled) {
    ScaledBufBarriers(sc, false, kDst, false);
    PushTransition(sc.to, start_scaled, kAll, kSrc, kCommon);
  }
  if (have_texs) {
    tex_barriers(false, kDst, false);
    PushTransition(sc.to, start_texture, kAll, kSrc, kCommon);
  }
  FlushBarriers(pre, sc.to);
  // B3c (5b): the private constant copies, GPU to GPU (design 5), after the saves and rewinds (design 1's order). Each
  // block is SplitBlock's disjoint pieces (Predict): pool spans from the kept page, predicted rows from the ring. The
  // buffer rests in COMMON; the first copy promotes it to COPY_DEST; then it goes to the constant-buffer state before
  // the first kept list (m6).
  ID3D12Resource* const_copy = s.copy_cmds.empty() ? nullptr : o.const_copy.resource.Get();
  if (const_copy) {
    ID3D12Resource* ring = o.const_ring.resource.Get();
    for (const CopyCmd& c : s.copy_cmds) {
      if (c.ring) {
        pre->CopyBufferRegion(const_copy, c.dst, ring, c.src_offset, c.bytes);  // site R: a ring run
      } else {
        pre->CopyBufferRegion(const_copy, c.dst, c.src, c.src_offset, c.bytes);  // site P: a pool span
      }
      tally.Add(CopyCls::kConst, CopyStp::kSave, c.bytes);  // fix round 1 (review M1)
    }
    s.pred.copies += s.copy_cmds.size();
    PushTransition(sc.to, const_copy, kAll, kDst, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
    FlushBarriers(pre, sc.to);
  }
  if (scaled_pass) AliasPair(pre);  // Task 5b (design 8.2, O4): after the last scaled copy, before the replay
  if (FAILED(pre->Close())) return block(PassBlock::kObjects, "no pass: list close");
  // Lists 1..k: the kept lists with their R10 drops, the last one only up to the swap-tail mark.
  uint32_t draw = 0;
  uint32_t replay_drops = 0;  // copies left out by the replay-time union only
  auto resolve = [&](void* handle) { return cp.GetD3D12PipelineByHandle(handle); };
  auto cbv = [](uint32_t, UINT root, D3D12_GPU_VIRTUAL_ADDRESS address) { return PassConstantsFor(root, address); };
  for (uint32_t i = 0; i < t.lists; ++i) {
    const KeptList& k = t.kept[i];
    ID3D12GraphicsCommandList* l = PassList(1 + i);
    if (!l || FAILED(l->Reset(o.allocator.Get(), nullptr))) return block(PassBlock::kObjects, "no pass: list");
    if (scaled_pass) AliasPair(l);  // Task 5b (design 5 (b), U1): each kept list's first command at scale > 1
    ComPtr<ID3D12GraphicsCommandList1> l1;
    l->QueryInterface(IID_PPV_ARGS(&l1));
    auto drop = [&](size_t at, const ID3D12Resource* dst) {
      bool readback_now = false;
      for (const ID3D12Resource* r : sc.readback_now) readback_now = readback_now || (dst && r == dst);
      const bool kept_drop = std::binary_search(k.drops.begin(), k.drops.end(), at);
      if (readback_now && !kept_drop) ++replay_drops;
      return neutral::DropAtReplay(kept_drop, readback_now);
    };
    const size_t limit = i == t.swap_tail_list ? t.swap_tail_elements : SIZE_MAX;
    const bool ok = ListAccess::Execute(k.stream, limit, l, l1.Get(), resolve, drop, cbv, draw);
    if (FAILED(l->Close()) || !ok) return block(PassBlock::kMalformed, "no pass: malformed stream at replay");
  }
  // List k+1: the swap pass into the unit's image (B1: its own barriers), the tail to S_end, the restores.
  ID3D12GraphicsCommandList* post = PassList(1 + t.lists);
  if (!post || FAILED(post->Reset(o.allocator.Get(), nullptr))) return block(PassBlock::kObjects, "no pass: list");
  constexpr D3D12_RESOURCE_STATES kNpsr = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  ID3D12Resource* inputs[3] = {in.swap_texture, in.gamma_ramp, in.use_fxaa ? in.fxaa_source : nullptr};
  auto is_input = [&](const ID3D12Resource* r) { return r && (r == inputs[0] || r == inputs[1] || r == inputs[2]); };
  for (ID3D12Resource* r : inputs) {
    if (!r) continue;
    D3D12_RESOURCE_STATES at_mark = kNpsr;  // no barrier after the mark: the real swap read it as it was
    for (const TailItem& x : sc.tail) {
      if (x.resource == r) at_mark = x.at_mark;
    }
    PushTransition(sc.to, r, kAll, at_mark, kNpsr);
  }
  FlushBarriers(post, sc.to);
  CpAccess::RecordSwapPass(cp, post, in, o.heap.Get(), o.heap_increment, o.image.Get());
  if (shot) {
    // (4c) pred_<n>: the unit's image into the readback buffer at the swap pass's end.
    PushTransition(sc.to, o.image.Get(), kAll, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kSrc);
    FlushBarriers(post, sc.to);
    D3D12_TEXTURE_COPY_LOCATION dst = {};
    dst.pResource = o.readback.resource.Get();
    dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint = shot_footprint;
    D3D12_TEXTURE_COPY_LOCATION src = {};
    src.pResource = o.image.Get();
    src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.SubresourceIndex = 0;
    post->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    PushTransition(sc.to, o.image.Get(), kAll, kSrc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    FlushBarriers(post, sc.to);
  }
  for (const TailItem& x : sc.tail) PushTransition(sc.to, x.resource, x.sub, is_input(x.resource) ? kNpsr : x.at_mark, x.end);
  FlushBarriers(post, sc.to);
  // Restores: every saved class except the one DOA4_UF_BREAK names (its unit buffer still goes back to COMMON).
  const bool skip_resolve = BreakIs("resolve"), skip_texture = BreakIs("texture"), skip_edram = BreakIs("edram"),
             skip_rt = BreakIs("rt"), skip_scaled = BreakIs("scaled");  // Task 5b: `scaled` skips (i) and (ii)
  if (Dev() && !s.break_logged && Latch().sw.break_class[0]) {
    s.break_logged = true;
    dev::Log("break %s: restore skipped", Latch().sw.break_class);
  }
  auto skip_whole = [&](const WholeItem& w) { return w.buffer ? skip_edram : skip_rt; };
  if (scaled_pass) AliasPair(post);  // Task 5b (design 8.2, O4): before the restores
  if (have_ranges) {
    if (!skip_resolve) PushTransition(sc.to, shm, kAll, shm_end, kDst);
    PushTransition(sc.to, save_resolve, kAll, kDst, kSrc);
  }
  if (have_scaled) {  // Task 5b: the scaled class between resolve and texture (design 8.2)
    if (!skip_scaled) ScaledBufBarriers(sc, true, kDst, true);
    PushTransition(sc.to, save_scaled, kAll, kDst, kSrc);
  }
  if (downscale) {
    if (!skip_scaled) PushTransition(sc.to, downscale, kAll, downscale_end, kDst);
    PushTransition(sc.to, save_downscale, kAll, kDst, kSrc);
  }
  if (have_texs) {
    if (!skip_texture) tex_barriers(true, kDst, true);
    PushTransition(sc.to, save_texture, kAll, kDst, kSrc);
  }
  for (const WholeItem& w : sc.wholes) {
    if (!skip_whole(w)) PushTransition(sc.to, w.resource, kAll, w.end, kDst);
    PushTransition(sc.to, w.copy, kAll, kDst, kSrc);
  }
  FlushBarriers(post, sc.to);
  if (have_ranges && !skip_resolve) {
    for (const neutral::MergedRange& m : sc.ranges) {
      post->CopyBufferRegion(shm, m.address, save_resolve, m.offset, m.length);
      tally.Add(CopyCls::kShm, CopyStp::kRestore, m.length);
    }
  }
  if (have_scaled && !skip_scaled) {
    tally.Add(CopyCls::kScaled, CopyStp::kRestore, RecordScaledCopies(post, sc, save_scaled, true, false));
  }
  if (downscale && !skip_scaled) {
    post->CopyBufferRegion(downscale, 0, save_downscale, 0, downscale_bytes);
    tally.Add(CopyCls::kDownscale, CopyStp::kRestore, downscale_bytes);
  }
  if (!skip_texture) {
    for (const TexItem& x : sc.texs) {
      TexCopy(post, x.resource, x.sub, save_texture, x.footprint, true);
      tally.Add(CopyCls::kTexture, CopyStp::kRestore, x.bytes);
    }
  }
  for (const WholeItem& w : sc.wholes) {
    if (skip_whole(w)) continue;
    if (w.buffer) {
      post->CopyBufferRegion(w.resource, 0, w.copy, 0, w.bytes);
    } else {
      post->CopyResource(w.resource, w.copy);
    }
    tally.Add(w.buffer ? CopyCls::kEdram : CopyCls::kRt, CopyStp::kRestore, w.tally);
  }
  if (have_ranges) {
    if (!skip_resolve) PushTransition(sc.to, shm, kAll, kDst, shm_end);
    PushTransition(sc.to, save_resolve, kAll, kSrc, kCommon);
  }
  if (have_scaled) {
    if (!skip_scaled) ScaledBufBarriers(sc, true, kDst, false);
    PushTransition(sc.to, save_scaled, kAll, kSrc, kCommon);
  }
  if (downscale) {
    if (!skip_scaled) PushTransition(sc.to, downscale, kAll, kDst, downscale_end);
    PushTransition(sc.to, save_downscale, kAll, kSrc, kCommon);
  }
  if (have_texs) {
    if (!skip_texture) tex_barriers(true, kDst, false);
    PushTransition(sc.to, save_texture, kAll, kSrc, kCommon);
  }
  for (const WholeItem& w : sc.wholes) {
    if (!skip_whole(w)) PushTransition(sc.to, w.resource, kAll, kDst, w.end);
    PushTransition(sc.to, w.copy, kAll, kSrc, w.buffer ? kCommon : kDst);
  }
  // B3c (5b): the private copies back to COMMON (the state they rest in; decay would do the same).
  if (const_copy) PushTransition(sc.to, const_copy, kAll, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, kCommon);
  FlushBarriers(post, sc.to);
  if (scaled_pass) AliasPair(post);  // Task 5b (design 8.2, O4): after the restores, before the end stamp
  // Design 1's closing "S_start -> S_end": the replay itself left every resource at S_end, and the tail resources were
  // moved there above, so no further push is recorded.
  UnitEnd(post, GpuPart::kPass);  // B3d: end stamp and resolve, the last commands of post before its Close
  if (FAILED(post->Close())) return block(PassBlock::kObjects, "no pass: list close");
  // Back to back, one signal, no wait.
  ID3D12CommandList* lists[64];
  const uint32_t count = t.lists + 2;
  if (count > 64) return block(PassBlock::kObjects, "no pass: too many lists");
  for (uint32_t i = 0; i < count; ++i) lists[i] = o.lists[i].Get();
  queue->ExecuteCommandLists(count, lists);
  const uint64_t pass_value = o.marks.Signal(true);
  queue->Signal(o.fence.Get(), pass_value);
  UnitSubmitted(GpuPart::kPass, pass_value);  // B3d (M1): submitted with the value its Signal used
  if (Dev() && replay_drops) dev::Log("swap %u replay-time readback drops %u", swap, replay_drops);
  if (shot) {
    // Task 5b (design 7), fix round 1 (review M2): the pass's copied bytes per class, its tick's start save and the
    // clipped bytes (O7, the start save's plus the pass's), on DOA4_UF_SHOTS swaps only (never timing runs: ufrun.py
    // refuses shots with --quiet), inside the shot's excluded span. Every made pass's tally goes to the exit totals and
    // copy_mb in MakePredicted, after pass_cpu_ms is read.
    // The shot swap's one CPU wait (brief rev 2 M3: shot runs are never timing runs), then pred_<n>.png with
    // real_<n>'s conversion (D3D12Presenter::CaptureGuestOutput, d3d12_presenter.cpp 380-396). B3c (5c): the wait,
    // the save and its drain are left out of pass_cpu_ms.
    const int64_t shot_start = neutral::StampNow();
    char text[256];
    neutral::CopyTallyText(tally, text, sizeof(text));
    dev::Log("swap %u copied %s", swap, text);
    if (WaitPass(o.marks.last_signal)) {
      SavePred(swap, o.readback.resource.Get(), shot_footprint);
    } else {
      ++s.counts.wait_failed;  // fix round 1 (A-M5): the readback may be unwritten: no pred_ picture
      dev::Log("save failed pred_%u wait failed", swap);
    }
    char label[48];
    std::snprintf(label, sizeof(label), "after_pass_%u", swap);
    dev::Drain(device, label);
    s.shot_wait_ticks += neutral::StampNow() - shot_start;
  } else if (Dev()) {
    dev::Drain(device, "pass");  // design 8 / m4: after every pass, quiet when empty
  }
  return PassBlock::kNone;
}

// ---- B3c (5b): pairing, the predicted rows and the private constant copies ----

// The ring at `bytes` or more, mapped once per size (CPU write only: the read range is empty).
bool EnsureRing(uint64_t bytes) {
  PassObjects& o = St().obj;
  if (!EnsureBuffer(o.const_ring, bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)) {
    o.ring_map = nullptr;
    o.ring_mapped_size = 0;
    return false;
  }
  if (o.ring_map && o.ring_mapped_size == o.const_ring.size) return true;
  o.ring_map = nullptr;
  o.ring_mapped_size = 0;
  const D3D12_RANGE none = {0, 0};
  void* mapping = nullptr;
  if (FAILED(o.const_ring.resource->Map(0, &none, &mapping)) || !mapping) return false;
  o.ring_map = static_cast<uint8_t*>(mapping);
  o.ring_mapped_size = o.const_ring.size;
  return true;
}

void BuildViews(std::vector<neutral::DrawConsts>& views, const CaptureSlot& slot) {
  const size_t cap = views.capacity();
  views.clear();
  for (const DrawCap& c : slot.draws) views.push_back(neutral::DrawConsts{c.key, c.regs, c.used});
  Grew(views, cap);
}

inline uint32_t RegBits(const float* regs, size_t i) {
  uint32_t b;
  std::memcpy(&b, regs + i, sizeof(b));
  return b;
}

// A stand-down of (5b) with its text: once to the game log, every time to uf.log (as LogBlock).
StandDown PredictBlock(uint32_t swap, StandDown reason, const char* text, bool& logged) {
  if (!logged) {
    logged = true;
    REXGPU_INFO("unlocked: {}", text);
  }
  if (Dev()) dev::Log("swap %u %s", swap, text);
  return reason;
}

// Runs inside Pass after FirstBlock(f) returned kNone and before RecordPass (brief rev 2 M3): the tick is kept and
// closed, and its StartTick waited for the previous pass, so the private copies and the ring are free.
StandDown Predict(const Context& ctx, uint32_t swap, float t) {
  UnitState& s = St();
  KeptTick& tk = s.tick;
  s.tick_pred = UnitState::TickPred{};
  const CaptureSlot& cn = s.caps[swap % kCaptureSlots];
  if (!neutral::SlotValidFor(cn.swap, swap, 0) || cn.draws.size() != tk.draws.size()) {
    static bool logged = false;  // an escalation (M3): the kept, closed tick has no capture of its own
    return PredictBlock(swap, StandDown::kPassFailed, "no pass: capture slot invalid", logged);
  }
  const CaptureSlot& cp1 = s.caps[(swap + 2) % kCaptureSlots];  // tick N - 1's
  if (!neutral::SlotValidFor(cp1.swap, swap, 1)) {
    ++s.pred.noprevtick;
    return PredictBlock(swap, StandDown::kNoPrevTick, "no pass: no previous tick", s.noprev_logged);
  }
  const CaptureSlot& cp2 = s.caps[(swap + 1) % kCaptureSlots];  // tick N - 2's
  // reversing needs N - 2's capture and the N-1 -> N-2 array computed at swap - 1 (M3); else its cell is empty.
  const uint32_t prev_parity = (swap + 1) & 1;
  const bool have_pp = neutral::SlotValidFor(cp2.swap, swap, 2) &&
                       neutral::SlotValidFor(s.partners_swap[prev_parity], swap, 1);
  BuildViews(s.views[0], cn);
  BuildViews(s.views[1], cp1);
  if (have_pp) BuildViews(s.views[2], cp2);
  const std::vector<neutral::DrawConsts>& vn = s.views[0];
  const std::vector<neutral::DrawConsts>& vp = s.views[1];
  // Pairing (pairing.h; it allocates per call: one count per call site, m8).
  std::vector<uint32_t>& partner = s.partners[swap & 1];
  const size_t partner_cap = partner.capacity();
  dev::CountAlloc();
  neutral::PairByConstants(vn, vp, partner);
  Grew(partner, partner_cap);
  s.partners_swap[swap & 1] = swap;
  UnitState::TickPred& tp = s.tick_pred;
  tp.ran = true;
  // Camera (recorded, not acted on: no kCut or kNoCamera in B3c).
  float cam_n[16], cam_p[16];
  dev::CountAlloc();
  const bool have_cam_n = neutral::SelectCamera(vn, cam_n);
  dev::CountAlloc();
  const bool have_cam_p = neutral::SelectCamera(vp, cam_p);
  if (have_cam_n && have_cam_p) {
    tp.have_camera = true;
    tp.camera_step = neutral::CameraStep(cam_n, cam_p);
  }
  if (have_pp) {
    tp.have_reversing = true;
    tp.reversing = neutral::CountReversing(vn, vp, s.views[2], partner, s.partners[prev_parity]);
  }
  // The predicted rows: per paired draw, the registers used by it and its partner with a packed index in its block
  // (m5), 4 components each by PredictBits (t = 0 runs the same path and returns n's bits).
  const size_t n = vn.size();
  const size_t bits_cap = s.pred_bits.capacity(), steps_cap = s.draw_steps.capacity(), cd_cap = s.copy_draws.capacity();
  s.pred_bits.resize(n * 48);
  s.draw_steps.assign(n, 0.0f);
  s.copy_draws.clear();
  for (size_t i = 0; i < n; ++i) {
    const DrawNote& dn = tk.draws[i];
    const DrawCap& c = cn.draws[i];
    neutral::CopyDraw cd{dn.cb_address, dn.block, partner[i] != neutral::kNoPartner, 0, nullptr};
    if (cd.paired) {
      const uint32_t j = partner[i];
      const DrawCap& pc = cp1.draws[j];
      ++tp.paired;
      const float step = neutral::DrawStep(vn[i], vp[j]);
      s.draw_steps[i] = step;
      if (!tp.have_max_step || step > tp.max_draw_step) tp.max_draw_step = step;
      tp.have_max_step = true;
      uint16_t rows = 0;
      for (uint32_t r = 0; r < neutral::kPredRegCount; ++r) {
        if ((c.used & pc.used & (1u << r)) && c.packed[r] != UINT32_MAX) rows |= uint16_t(1u << r);
      }
      if (rows) {
        uint32_t* out = &s.pred_bits[i * 48];
        for (uint32_t r = 0; r < neutral::kPredRegCount; ++r) {
          if (!(rows & (1u << r))) continue;
          for (uint32_t k = 0; k < 4; ++k) {
            out[r * 4 + k] = neutral::PredictBits(RegBits(c.regs, r * 4 + k), RegBits(pc.regs, r * 4 + k), t);
          }
        }
        cd.rows = rows;
        cd.pred = out;
      }
    }
    s.copy_draws.push_back(cd);
  }
  Grew(s.pred_bits, bits_cap);
  Grew(s.draw_steps, steps_cap);
  Grew(s.copy_draws, cd_cap);
  // One private copy per bound address, the first paired draw with rows defines it (const_copies.h PlanCopies).
  neutral::CopyCounts counts;
  const size_t order_cap = s.copy_order.capacity(), defs_cap = s.copy_defs.capacity();
  neutral::PlanCopies(s.copy_draws, s.copy_order, s.copy_defs, counts);
  Grew(s.copy_order, order_cap);
  Grew(s.copy_defs, defs_cap);
  tp.held = counts.no_block + counts.no_rows;
  ++s.pred.ticks;
  s.pred.paired += tp.paired;
  s.pred.conflict += counts.conflict;
  s.pred.unpaired += counts.unpaired;
  s.pred.no_block += counts.no_block;
  s.pred.no_rows += counts.no_rows;
  // The copies' layout: each block at a 256-byte aligned offset, split into disjoint pool spans and ring runs; the rows
  // staged in a heap array in the ring's order (m7).
  const size_t cmds_cap = s.copy_cmds.capacity(), map_cap = s.copy_map.capacity(), stage_cap = s.ring_stage.capacity(),
               pieces_cap = s.pieces.capacity();
  s.copy_cmds.clear();
  s.copy_map.clear();
  s.ring_stage.clear();
  uint64_t copy_bytes = 0;
  uint64_t ring_rows = 0;
  for (const neutral::CopyDef& def : s.copy_defs) {
    const DrawNote& dn = tk.draws[def.draw];
    const neutral::CopyDraw& cd = s.copy_draws[def.draw];
    const DrawCap& c = cn.draws[def.draw];
    uint32_t idx[neutral::kPredRegCount], reg[neutral::kPredRegCount];
    uint32_t m = 0;
    for (uint32_t r = 0; r < neutral::kPredRegCount; ++r) {
      if (!(cd.rows & (1u << r))) continue;
      uint32_t x = m++;
      for (; x > 0 && idx[x - 1] > c.packed[r]; --x) {
        idx[x] = idx[x - 1];
        reg[x] = reg[x - 1];
      }
      idx[x] = c.packed[r];
      reg[x] = r;
    }
    if (!neutral::SplitBlock(uint32_t(dn.cb_size), std::span<const uint32_t>(idx, m), s.pieces)) {
      ++s.pred.split_refused;  // a caller defect (m10): logged; the address keeps its recorded constants
      if (Dev()) dev::Log("swap %u split refused: size %zu rows %u", swap, dn.cb_size, m);
      continue;
    }
    const uint64_t dst = (copy_bytes + D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1) &
                         ~uint64_t(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1);
    copy_bytes = dst + dn.cb_size;
    uint32_t row_at = 0;  // the next of this block's sorted rows
    for (const neutral::CopyPiece& piece : s.pieces) {
      CopyCmd cmd;
      cmd.ring = piece.ring;
      if (piece.ring) {
        cmd.dst = dst + uint64_t(piece.first) * 16;
        cmd.src_offset = (ring_rows + row_at) * 16;
        cmd.bytes = uint64_t(piece.count) * 16;
        row_at += piece.count;
      } else {
        cmd.src = dn.cb_resource;
        cmd.dst = dst + piece.first;
        cmd.src_offset = dn.cb_offset + piece.first;
        cmd.bytes = piece.count;
      }
      s.copy_cmds.push_back(cmd);
    }
    for (uint32_t x = 0; x < m; ++x) {
      const uint8_t* row = reinterpret_cast<const uint8_t*>(cd.pred + reg[x] * 4);
      s.ring_stage.insert(s.ring_stage.end(), row, row + 16);
    }
    ring_rows += m;
    s.copy_map.push_back(CopyMapEntry{def.address, dst, 0});
  }
  Grew(s.copy_cmds, cmds_cap);
  Grew(s.copy_map, map_cap);
  Grew(s.ring_stage, stage_cap);
  Grew(s.pieces, pieces_cap);
  // (5c) The pair log (DOA4_UF_PAIRLOG=1): the 8 paired draws with the largest DrawStep, rank 0 the largest.
  if (Dev() && Latch().sw.pairlog) {
    uint32_t top[neutral::kPairLogTop];
    const uint32_t count = neutral::TopSteps(partner, s.draw_steps, top);
    for (uint32_t rank = 0; rank < count; ++rank) {
      const uint32_t i = top[rank], j = partner[i];
      const neutral::DrawKey& k = vn[i].key;
      dev::PairRow(swap, rank, i, k.vs, k.ps, k.primitive, k.index_count, neutral::Occurrence(vn, i), j,
                   neutral::Occurrence(vp, j), s.draw_steps[i]);
    }
  }
  s.vc_root = CpAccess::FloatConstantsVertexRoot(*ctx.cp);
  if (s.copy_cmds.empty()) return StandDown::kNone;
  // The buffers (grown only here, after StartTick's wait; checked again: a stand-down, never a wait).
  PassObjects& o = s.obj;
  ID3D12Device* device = CpAccess::Device(*ctx.cp);
  if (!device || !EnsureObjects(device) || !ObjectsReady()) {
    LogBlock(neutral::PassBlock::kObjects, swap, "no pass: objects");
    return neutral::StandDownFor(neutral::PassBlock::kObjects);
  }
  if (neutral::PassReuseBlocked(o.marks, o.fence->GetCompletedValue())) {
    LogBlock(neutral::PassBlock::kObjects, swap, "no pass: previous pass in flight");
    return neutral::StandDownFor(neutral::PassBlock::kObjects);
  }
  if (!EnsureBuffer(o.const_copy, copy_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON) ||
      !EnsureRing(s.ring_stage.size())) {
    s.copy_map.clear();
    s.copy_cmds.clear();
    LogBlock(neutral::PassBlock::kObjects, swap, "no pass: objects (constant copies)");
    return neutral::StandDownFor(neutral::PassBlock::kObjects);
  }
  std::memcpy(o.ring_map, s.ring_stage.data(), s.ring_stage.size());  // the tick's one write into the ring
  const D3D12_GPU_VIRTUAL_ADDRESS base = o.const_copy.resource->GetGPUVirtualAddress();
  for (CopyMapEntry& e : s.copy_map) e.copy = base + e.dst;
  return StandDown::kNone;
}

// The pass for the closing tick `swap` (scene gate true): the stand-downs, the prediction (B3c), then the pass.
StandDown Pass(const Context& ctx, uint32_t swap, float t) {
  UnitState& s = St();
  s.copy_map.clear();  // no copy is bound unless (5b) ran for this pass
  s.copy_cmds.clear();
  s.tick_pred = UnitState::TickPred{};
  uint32_t scale_x = 1, scale_y = 1;
  const neutral::PassFacts f = BasicFacts(ctx, swap, scale_x, scale_y);
  const neutral::PassBlock b = neutral::FirstBlock(f);
  if (b != neutral::PassBlock::kNone) {
    char text[192];
    BlockText(b, scale_x, scale_y, text, sizeof(text));
    LogBlock(b, swap, text);
    return neutral::StandDownFor(b);
  }
  const StandDown pb = Predict(ctx, swap, t);
  if (pb != StandDown::kNone) {
    s.copy_map.clear();
    s.copy_cmds.clear();
    return pb;
  }
  char text[192];
  const neutral::PassBlock rb = RecordPass(ctx, swap, text, sizeof(text));
  if (rb != neutral::PassBlock::kNone) {
    LogBlock(rb, swap, text);
    return neutral::StandDownFor(rb);
  }
  return StandDown::kNone;
}

}  // namespace

bool Enabled() {
  static const bool enabled = Latch().enabled;
  return enabled;
}

float PredictT() { return Latch().sw.t; }

// B3d (B1): a plain flag read; counts no hook.
bool GpuTime() { return g_gpu_time; }

void BeforeRealExecute(D3D12CommandProcessor& cp, ID3D12GraphicsCommandList* list, bool is_swap) {
  CountHook();
  GpuObjects& go = Go();
  const uint32_t tick = neutral::gpu::SubmissionTick(is_swap, neutral::SwapsEntered());
  go.cur_pair = dev::Gpu().ledger.BeginReal(CpAccess::SubmissionCurrent(cp), tick, is_swap);  // busy: untimed
  if (go.cur_pair != kNoPair) list->EndQuery(go.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * go.cur_pair);
}

void AfterRealExecute(D3D12CommandProcessor& cp, ID3D12GraphicsCommandList* list) {
  CountHook();
  (void)cp;
  GpuObjects& go = Go();
  const uint32_t p = go.cur_pair;
  go.cur_pair = kNoPair;
  if (p == kNoPair) return;
  list->EndQuery(go.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * p + 1);
  list->ResolveQueryData(go.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * p, 2, go.readback.Get(),
                         uint64_t(2 * p) * sizeof(uint64_t));
}

void Start() {
  const LatchState& l = Latch();
  if (!l.offered) {
    REXGPU_WARN("unlocked: value {} not offered in Stage 1, staying at 60", l.cvar_value);
  }
  REXGPU_INFO("unlocked: rate={}", l.enabled ? 120 : 60);
  // B3a: the exit line's writer at the shutdown start (ReXApp::OnDestroy, before the app's OnShutdown and its watchdog).
  neutral::SetShutdownWriter(&ShutdownStart);
  if (l.enabled && !(l.sw.set_dry && l.sw.dry)) {
    // Task 4 never hands a predicted picture to the presenter (Task 7 adds that); it behaves as dry.
    REXGPU_INFO("unlocked dev: present not built before Task 7");
  }
  if (Dev()) {
    // The scene word's claims land in the dev rows (scene.h ClaimWait).
    neutral::SetWaitSink(&dev::TakeWait);
  }
}

void OnSwapEntry(D3D12CommandProcessor& cp) {
  CountHook();
  const uint32_t swap = neutral::NoteSwapEntry();
  if (!Dev()) {
    // B3a: rate 120's exit line at the first swap after the shutdown start (the guest still runs then).
    if (neutral::ShutdownRequested()) Finish(cp);
    return;
  }
  if (neutral::ShutdownRequested() || g_finished) {
    Finish(cp);  // B3a: the drain, the files and the exit line in uf.log, then the dev unit is silent
    return;
  }
  UnitState& s = St();
  if (!s.first_swap_done) {
    s.first_swap_done = true;
    const LatchState& l = Latch();
    dev::WriteEcho(CpAccess::EchoOf(cp), l.sw);  // uf.log's first line
    if (!l.offered) dev::Log("value %d not offered in Stage 1, staying at 60", l.cvar_value);
    if (l.damp_refused) dev::Log("damp %g outside 0..1, using 1", l.damp_value);
    if (l.enabled && !(l.sw.set_dry && l.sw.dry)) dev::Log("present not built before Task 7");
    if (l.sw.force_refused) dev::Log("FORCE %s not offered before Task 8", l.sw.force_text);
    if (l.sw.break_unknown) dev::Log("BREAK %s unknown, ignored", l.sw.break_text);
    if (l.sw.set_census) dev::Log("CENSUS not built in Stage 1 (ruling V33), ignored");
    if (l.qpc_cost_ns >= 0.0) dev::Log("qpc_cost_ns %.1f", l.qpc_cost_ns);
    if (l.sw.gpu_time) GpuSetup(cp, swap);  // B3d: sets g_gpu_time when every step succeeded
    dev::DebugLayerControl(CpAccess::Device(cp));
  }
  if (g_gpu_time) {
    // B3d (m4): calibrate, harvest (converting with that calibration), then the rows; the refresh's submission is
    // looked for from here on, and V is the newest guest vblank before this IssueSwap's refresh.
    GpuCalibrate();
    GpuHarvest(cp);
    dev::Gpu().ledger.ClearLast();
    dev::Gpu().ledger.SetVblank(swap, neutral::LastVblankStamp());
  }
  // Row swap - 1 is complete (its wait claim came before this entry on both paths). B3d: with GPU time on, rows are
  // held kGpuHold swaps for late GPU results (FlushBound(swap, false) = swap: unchanged without it).
  dev::FlushBefore(neutral::gpu::FlushBound(swap, g_gpu_time));
  dev::RowFor(swap);
}

void MarkSwapTail(const DeferredCommandList& list) {
  CountHook();
  UnitState& s = St();
  if (!s.tick_kept) return;
  // Q5: the swap pass starts here, in the open list (kept next, at index lists).
  s.tick.swap_tail_set = true;
  s.tick.swap_tail_list = s.tick.lists;
  s.tick.swap_tail_elements = list.size();
}

void NoteCacheClear(bool cache_clear_requested) {
  CountHook();
  UnitState& s = St();
  if (cache_clear_requested && s.tick_kept) s.tick.cache_clear = true;  // R11: no pass for this tick
}

void AfterRefresh(D3D12CommandProcessor& cp, ui::Presenter* presenter, bool refreshed) {
  CountHook();
  if (!Dev() || g_finished) return;  // B3a: nothing after the unit's end
  const uint32_t swap = neutral::SwapsEntered() - 1;  // this IssueSwap's number (OnSwapEntry counted it)
  dev::CsvState& c = dev::Csv();
  const int64_t now = neutral::StampNow();
  dev::Row& row = dev::RowFor(swap);
  if (c.have_last_refresh) {
    if (c.ms_per_tick == 0.0) c.ms_per_tick = 1000.0 / double(neutral::StampFrequency());
    row.have_interval = true;
    row.interval_ms = double(now - c.last_refresh) * c.ms_per_tick;
  }
  c.have_last_refresh = true;
  c.last_refresh = now;
  // B3d (M3, V59): the refresh's submission is the last real one since OnSwapEntry n, a swap submission of tick n
  // (CP 2312's EndSubmission(true)); otherwise real_done_ms stays empty, counted no_refresh_stamp.
  if (g_gpu_time && refreshed) dev::Gpu().ledger.MarkRefresh(swap);
  const dev::Switches& sw = Latch().sw;
  const bool shot = neutral::ShotSwap(sw.shots, sw.shot_count, swap);  // the rule pred_<n> shares (pass_rules.h)
  if (shot) {
    char name[32];
    std::snprintf(name, sizeof(name), "real_%u", swap);
    if (refreshed) {
      dev::SavePicture(presenter, name);
    } else {
      dev::Log("save failed %s not refreshed", name);
    }
    char label[48];
    std::snprintf(label, sizeof(label), "at_swap_%u", swap);
    dev::Drain(CpAccess::Device(cp), label);
  }
}

PassResult MakePredicted(const Context& ctx, float t) {
  CountHook();
  const int64_t pass_start = Dev() ? neutral::StampNow() : 0;  // B3c (5c): pass_cpu_ms
  UnitState& s = St();
  s.shot_wait_ticks = 0;
  const LatchState& l = Latch();
  const uint32_t swap = neutral::SwapsEntered() - 1;
  if (Dev() && l.sw.force_scene_on) {
    neutral::SetSceneAllows(true, swap);  // DOA4_UF_FORCE=scene_on: true at every swap, the stamp advancing
  }
  // The one read of this swap, before any other stand-down test: it clears the word's kSceneFalseSeen and returns the
  // word with it, so `now` and scene_prev (WantKeep's input) keep a false seen since the read before (fix round 1).
  const uint64_t now = neutral::ReadScene();
  const bool gate = neutral::SceneGate(now, s.scene_prev);
  s.scene_prev = now;
  // Fix round 1 (B-m1, s5check SDK-M2): a tick below DOA4_UF_FROM (WantKeep's predicate, the same swap number) is
  // counted before_from only: Pass is not called (on such a tick, never kept, it would only log "tick not kept"), and
  // fight_ticks, standdown[] and the passblock counts are not touched; its row's action is `before_from`. The scene
  // read above, the row's cells and CloseTick still run (no early return). Invariant: fight_ticks + before_from +
  // standdown scene = MakePredicted calls.
  const bool before_from = Dev() && l.sw.have_from && swap < l.sw.from;
  StandDown reason = StandDown::kScene;
  if (before_from) {
    ++s.counts.before_from;
  } else if (gate) {
    ++s.counts.fight_ticks;
    reason = Pass(ctx, swap, t);
  }
  const bool made = !before_from && reason == StandDown::kNone;
  if (made) {
    ++s.counts.made;
  } else if (!before_from) {
    const uint32_t r = uint32_t(reason);
    if (r < neutral::kStandDownCount) ++s.counts.standdown[r];
  }
  if (Dev()) {
    const char* why = before_from ? "before_from" : neutral::StandDownName(reason);
    dev::RowFor(swap).action = made ? "made" : why;
    if (!made && neutral::ShotSwap(l.sw.shots, l.sw.shot_count, swap)) {
      dev::Log("pred_%u not made: %s", swap, why);  // the reason's own line came first
    }
  }
  if (Dev()) {
    // B3c (5c): this tick's cells. The prediction's (m4: empty unless pairing ran at this swap's Pass).
    dev::Row& row = dev::RowFor(swap);
    const UnitState::TickPred& tp = s.tick_pred;
    if (gate && tp.ran) {
      row.have_pairing = true;
      row.paired = tp.paired;
      row.held = tp.held;
      row.have_camera_step = tp.have_camera;
      row.camera_step = tp.camera_step;
      row.have_max_draw_step = tp.have_max_step;
      row.max_draw_step = tp.max_draw_step;
      row.have_reversing = tp.have_reversing;
      row.reversing = tp.reversing;
    }
    row.have_capture = true;
    row.capture_cpu_ms = StampMs(s.capture_ticks);
    s.capture_ticks = 0;
    if (made) {
      // pass_done_ms waits for this pass (its fence is the last pass signal), from this swap's real refresh.
      const dev::CsvState& c = dev::Csv();
      if (s.done_pending) ++s.pred.pass_done_late;  // not reached: the next kept tick's StartTick waits for it
      s.done_pending = c.have_last_refresh;
      s.done_fence = s.obj.marks.last_pass;
      s.done_swap = swap;
      s.done_ref = c.last_refresh;
      // Fix round 1 (B-I1, V70): pass_end_ms's reference, held per tick by the ledger until row `swap` is taken (0 when
      // this swap had no refresh stamp: the cell stays empty).
      if (g_gpu_time) dev::Gpu().ledger.SetPassRef(swap, c.have_last_refresh ? c.last_refresh : 0);
    }
  }
  s.tick_pred = UnitState::TickPred{};
  // The hold covers everything the unit submitted for this tick (the pass, or the start save alone).
  const uint64_t fence_value = s.obj.marks.last_signal;
  CloseTick(swap, fence_value);
  if (Dev()) {
    dev::Row& row = dev::RowFor(swap);
    row.have_pass_cpu = true;
    row.pass_cpu_ms = StampMs(neutral::StampNow() - pass_start - s.shot_wait_ticks);
    if (made) {
      // Fix round 1 (review M2): after the read above, outside pass_cpu_ms. The pass's tally (RecordPass reached its
      // end: made) to copy_mb's bytes (formatted at the row write) and to the unit's totals (one line at exit).
      row.have_copy = true;
      row.copy_bytes = s.tally.Total();
      s.copied.AddTally(s.tally);
      ++s.copied_passes;
    }
  }
  return PassResult{reason, made ? fence_value : 0};
}

bool PassComplete(uint64_t fence_value) {
  UnitState& s = St();
  ID3D12Fence* fence = s.pass_fence_object;
  if (fence_value == 0 || !fence) return true;  // no pass made (stage (3) makes none)
  const uint64_t completed = fence->GetCompletedValue();
  if (s.done_pending && completed >= s.done_fence) NotePassDone(false);  // B3c (5c, M4): first seen complete
  return completed >= fence_value;
}

void OnBeginSubmission(D3D12CommandProcessor& cp) {
  CountHook();
  const CaptureStamp stamp;  // B3c (5c)
  UnitState& s = St();
  s.cp = &cp;
  s.openings.BeginOpening();
  // The hold of a closed kept tick ends when its pass is first seen complete at a BeginSubmission.
  if (s.hold.EndIfComplete([&] { return PassComplete(s.pass_fence); }, s.tick_kept, s.tick.lists)) s.pass_fence = 0;
  if (!s.tick_started) StartTick(cp);
}

bool HoldReclaim() {
  CountHook();
  UnitState& s = St();
  const bool held = s.hold.HoldReclaim(s.tick_kept, s.tick.lists);  // the one release after a hold ended, or the hold
  s.counts.held_in_tick = s.hold.held_in_tick;
  return held;
}

bool ForceRelease() {
  CountHook();
  return St().hold.ForceRelease();
}

uint64_t ReclaimFrame(uint64_t frame_completed) {
  CountHook();
  UnitState& s = St();
  const uint64_t f_safe = neutral::SafeFrame(PassInFlight(), s.pass_first_frame);
  s.openings.Note(neutral::ReclaimCapped(frame_completed, f_safe));
  s.counts.reclaim_deferred = s.openings.deferred;
  return neutral::CappedReclaimFrame(frame_completed, f_safe);
}

bool SkipFrameReclaim(uint64_t frame_completed) {
  CountHook();
  UnitState& s = St();
  const uint64_t f_safe = neutral::SafeFrame(PassInFlight(), s.pass_first_frame);
  const bool capped = neutral::ReclaimCapped(frame_completed, f_safe);
  s.openings.Note(capped);
  s.counts.reclaim_deferred = s.openings.deferred;
  return capped;
}

void OnEndSubmission(const DeferredCommandList& list, bool is_swap) {
  CountHook();
  if (!Enabled()) return;  // instrumented only (rate 60): counts
  UnitState& s = St();
  s.hold.ListSubmitted();  // a list of the recording tick goes to the GPU: no release outside the holds from here
  if (s.tick_started && s.tick_kept && s.cp) {
    const CaptureStamp stamp;  // B3c (5c)
    KeepList(*s.cp, list, is_swap);
  }
}

void OnDraw(D3D12CommandProcessor& cp, const D3D12Shader* vertex_shader, const D3D12Shader* pixel_shader,
            xenos::PrimitiveType primitive_type, uint32_t index_count) {
  CountHook();
  if (!Enabled()) return;  // instrumented only (rate 60): counts
  UnitState& s = St();
  if (!s.tick_kept) return;
  const CaptureStamp stamp;  // B3c (5c)
  KeptTick& t = s.tick;
  CaptureSlot& slot = s.caps[t.swap % kCaptureSlots];
  DrawNote d;
  d.block = s.vc_resource && s.vc_gen == s.tick_gen;  // noted in this tick (m10)
  if (d.block) {
    d.cb_resource = s.vc_resource;
    d.cb_offset = s.vc_offset;
    d.cb_size = s.vc_size;
    d.cb_address = s.vc_address;
  }
  d.list = t.lists;  // the open list is kept next, at this index
  // B3c (5a): the capture (design 5 and 6), after UpdateBindings: the register file holds this draw's values.
  DrawCap c;
  c.key.vs = vertex_shader ? vertex_shader->ucode_data_hash() : 0;
  c.key.ps = pixel_shader ? pixel_shader->ucode_data_hash() : 0;
  c.key.primitive = uint32_t(primitive_type);
  c.key.index_count = index_count;
  if (const uint32_t* regs = CpAccess::Regs(cp)) {
    for (uint32_t i = 0; i < neutral::kPredRegCount; ++i) {
      std::memcpy(&c.regs[i * 4], &regs[XE_GPU_REG_SHADER_CONSTANT_000_X + 4 * kPredRegs[i]], 4 * sizeof(uint32_t));
    }
  }
  const uint32_t float4s = d.block ? uint32_t(d.cb_size / 16) : 0;
  for (uint32_t i = 0; i < neutral::kPredRegCount; ++i) {
    const uint32_t packed =
        vertex_shader ? vertex_shader->constant_register_map().GetPackedFloatConstantIndex(kPredRegs[i]) : UINT32_MAX;
    if (packed != UINT32_MAX) c.used |= uint16_t(1u << i);
    c.packed[i] = packed < float4s ? packed : UINT32_MAX;
  }
  const size_t cap = t.draws.capacity();
  t.draws.push_back(d);
  Grew(t.draws, cap);
  const size_t slot_cap = slot.draws.capacity();
  slot.draws.push_back(c);
  Grew(slot.draws, slot_cap);
}

void NoteVertexConstants(ID3D12Resource* resource, size_t offset, size_t size) {
  CountHook();
  UnitState& s = St();
  const CaptureStamp stamp;  // B3c (5c)
  s.vc_resource = resource;  // kept across draws until the buffer is re-requested
  s.vc_offset = offset;
  // B3c (5a, M1): the bound address is the pool page's GPU VA + offset, as Request fills cbuffer_binding_float_vertex_
  // (d3d12_upload_buffer_pool.cpp 37, 43, 98).
  s.vc_size = size;
  s.vc_address = resource ? resource->GetGPUVirtualAddress() + offset : 0;
  s.vc_gen = s.tick_gen;
}

void NoteRange(uint32_t address, uint32_t length, bool scaled) {
  CountHook();
  UnitState& s = St();
  if (!s.tick_kept || !length) return;
  const CaptureStamp stamp;  // B3c (5c)
  KeptTick& t = s.tick;
  // Task 5b (V97 O1): a resolve at scale > 1 wrote the scaled buffers only (RTC 1290-1350): the `scaled` class.
  std::vector<neutral::GuestRange>& v = scaled ? t.scaled_ranges : t.ranges;
  const size_t cap = v.capacity();
  v.push_back(neutral::GuestRange{address, length});
  Grew(v, cap);
}

void NoteSwapInputs(const SwapInputs& inputs) {
  CountHook();
  UnitState& s = St();
  s.swap_in = inputs;
  s.swap_in_swap = neutral::SwapsEntered() - 1;  // this IssueSwap's number (OnSwapEntry counted it)
}

void NoteMemexportRanges(const std::vector<draw_util::MemExportRange>& ranges) {
  CountHook();
  for (const draw_util::MemExportRange& range : ranges) {
    NoteRange(range.base_address_dwords << 2, range.size_bytes, false);  // memexport writes shared memory
  }
}

void NoteReadbackReleased(ID3D12Resource* resource) {
  CountHook();
  UnitState& s = St();
  if (!resource || !s.tick_kept || !s.cp) return;
  const size_t cap = s.released_pending.capacity();
  s.released_pending.emplace_back(resource, CpAccess::OpenListElements(*s.cp));
  Grew(s.released_pending, cap);
}

void NoteSamplerHeapReuse() {
  CountHook();
  UnitState& s = St();
  if (PassInFlight()) {
    // Q6: the pass in flight is void (B3b: a shot pass was waited inside MakePredicted, so no picture is left to drop;
    // brief rev 2 m5). Fix round 1 (B-m5): the pass_voided flag set here had no reader and was removed.
    ++s.counts.sampler_reuse;
  }
  if (s.tick_kept) s.tick.sampler_reused = true;
}

namespace {

// ---- B3a: the exit line survives the app's shutdown watchdog ----
// Teardown order (DOA4): ReXApp::OnDestroy -> NoteShutdownStarting -> the app's OnShutdown (arms a 5 s watchdog that
// ends the process with TerminateProcess) -> the module thread's join -> Runtime::Shutdown -> GraphicsSystem::Shutdown
// -> the GPU thread's exit -> ShutdownContext -> AtExit. The exit line is written once, by whichever comes first:
// - rate 60: ShutdownStart on the UI thread (both values are atomics);
// - rate 120 and the dev unit's files: Finish on the GPU command thread, at the first swap after the shutdown start
//   (OnSwapEntry) or at ShutdownContext (AtExit).
// The game log is flushed right after the line; with the dev unit the same line goes to uf.log (Log fflushes).
std::atomic<int> g_line_state{0};  // 0 not written, 1 being formatted (one thread claimed it), 2 g_line holds it
char g_line[1024] = {};

void FlushGameLog() {
  if (spdlog::logger* logger = ::rex::GetLoggerRaw(::rex::log::gpu())) logger->flush();
}

// Claims the line (false: another thread wrote or is writing it).
bool ClaimLine() {
  int expected = 0;
  return g_line_state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel);
}

template <typename... Args>
void PublishLine(fmt::format_string<Args...> format, Args&&... args) {
  const auto r = fmt::format_to_n(g_line, sizeof(g_line) - 1, format, std::forward<Args>(args)...);
  *r.out = 0;
  g_line_state.store(2, std::memory_order_release);
  REXGPU_INFO("{}", g_line);
  FlushGameLog();
}

// Any thread.
void WriteRate60Line() {
  if (!ClaimLine()) return;
  PublishLine("unlocked: rate=60 hooks {} allocations {}", neutral::g_hooks.load(std::memory_order_relaxed),
              neutral::g_allocations.load(std::memory_order_relaxed));
}

// GPU command thread (St() is its state).
void WriteRate120Line() {
  if (!ClaimLine()) return;
  const Counts& c = St().counts;
  char standdown[512];
  size_t n = 0;
  standdown[0] = 0;
  for (uint32_t i = 0; i < neutral::kStandDownCount; ++i) {
    if (!c.standdown[i] || n >= sizeof(standdown)) continue;
    const int w = std::snprintf(standdown + n, sizeof(standdown) - n, " %s=%llu",
                                neutral::StandDownName(StandDown(i)), static_cast<unsigned long long>(c.standdown[i]));
    if (w > 0) n += size_t(w);
  }
  PublishLine(
      "unlocked: fight_ticks {} before_from {} made {} presented - late - dropped - longest_gap - kept {} hold_waits {} "
      "wait_failed {} reclaim_deferred {} sampler_reuse {} hooks {} allocations {} standdown{} held_in_tick {}",
      c.fight_ticks, c.before_from, c.made, c.kept, c.hold_waits, c.wait_failed, c.reclaim_deferred, c.sampler_reuse,
      neutral::g_hooks.load(std::memory_order_relaxed), neutral::g_allocations.load(std::memory_order_relaxed),
      standdown[0] ? standdown : " none",  // fix round 1 (B-m1, B-m2, B-m8): Task 7 fills the `-` fields
      c.held_in_tick);                      // Task 5 pre-flight A-M1: appended after the last existing field
}

// The shutdown start's writer (UI thread, neutral::NoteShutdownStarting). Rate 120's counts are the GPU thread's.
void ShutdownStart() {
  if (!Enabled()) WriteRate60Line();
}

void Finish(D3D12CommandProcessor& cp) {
  if (g_finished) return;
  g_finished = true;
  g_gpu_time = false;  // B3d (B1, m5): stamping stops here, before the final harvest
  const LatchState& l = Latch();
  if (Enabled() || Dev()) {
    CountHook();
    if (Dev()) {
      dev::Drain(CpAccess::Device(cp), "exit");
      if (dev::Gpu().on) {
        // B3d: the final harvest (no wait), every row, then the exit dev line.
        GpuHarvest(cp);
        dev::FlushBefore(UINT32_MAX);
        GpuExitLine();
      }
      if (Enabled()) {
        // B3c: the prediction's exit dev line (brief (5c), rev 2 M4 and M5).
        const UnitState& s = St();
        const PredCounts& p = s.pred;
        auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
        dev::Log("prediction ticks %llu paired %llu redirected %llu cbv_conflict %llu cbv_unpaired %llu held no_block "
                 "%llu no_rows %llu noprevtick %llu copy_bytes_max %llu ring_bytes_max %llu copies %llu "
                 "pass_done_waited %llu pass_done_late %llu",
                 u(p.ticks), u(p.paired), u(p.redirected), u(p.conflict), u(p.unpaired), u(p.no_block), u(p.no_rows),
                 u(p.noprevtick), u(s.obj.const_copy.size), u(s.obj.const_ring.size), u(p.copies),
                 u(p.pass_done_waited), u(p.pass_done_late));
        if (p.split_refused) dev::Log("prediction split_refused %llu", u(p.split_refused));
        // Fix round 1 (B-m1, SDK-m6): stand-downs per PassBlock (counted in LogBlock), non-zero only. Predict's
        // "capture slot invalid" has no PassBlock, so their sum can fall short of standdown passfailed.
        char blocks[512];
        size_t bn = 0;
        blocks[0] = 0;
        for (uint32_t i = 1; i < neutral::kPassBlockCount; ++i) {
          if (!s.counts.passblock[i] || bn >= sizeof(blocks)) continue;
          const int w = std::snprintf(blocks + bn, sizeof(blocks) - bn, " %s=%llu",
                                      neutral::PassBlockName(neutral::PassBlock(i)), u(s.counts.passblock[i]));
          if (w > 0) bn += size_t(w);
        }
        dev::Log("passblock%s", blocks[0] ? blocks : " none");
        // Fix round 1 (review M2, V101): every made pass's copies per class, summed (pass_rules.h CopyTallyText; the
        // per-pass line is printed on DOA4_UF_SHOTS swaps only). `clipped` sums the start saves' and the passes' clips.
        char copied[256];
        neutral::CopyTallyText(s.copied, copied, sizeof(copied));
        dev::Log("copied total passes %llu %s", u(s.copied_passes), copied);
      }
      if (l.sw.saveconfig) dev::SaveConfigAtExit([](const std::filesystem::path& p) { rex::cvar::SaveConfig(p); });
    }
  }
  if (Enabled()) {
    WriteRate120Line();
  } else {
    WriteRate60Line();  // nothing when the shutdown start wrote it
  }
  if (Dev()) {
    // The UI thread may be between its claim and its store (a format into a fixed buffer): wait for the text.
    while (g_line_state.load(std::memory_order_acquire) != 2) std::this_thread::yield();
    dev::Log("%s", g_line);
    dev::CloseFiles();
  }
}

}  // namespace

void AtExit(D3D12CommandProcessor& cp) {
  Finish(cp);
  // B3b (M2): the pass's objects go here only (after the CP's await, CP 1668), after one wait on the unit's fence.
  if (Enabled()) {
    // B3d (m5): GpuRelease after the CP's await and the unit-fence wait; at rate 60 left to process exit. Fix round 2
    // (S1): skipped when the exit wait failed (ReleaseObjects then left the GPU-time objects unreleased too). Fix
    // round 3 (S3): the CP's await does not cover the unit's last pass when no later submission opened; the base
    // objects that pass reads are released by ShutdownContext, which the unit does not delay (see LeftAtExit).
    if (ReleaseObjects()) GpuRelease();
  }
}

}  // namespace rex::graphics::d3d12::unlocked
