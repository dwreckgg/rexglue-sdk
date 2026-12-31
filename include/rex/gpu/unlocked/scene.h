// Unlocked frame rate, Stage 1: the platform-neutral part (rulings V33 D-M8, V35 Q7; plan Task 4 "Threads").
// Compiled on every platform (src/gpu/unlocked_scene.cpp into rexgpu), so the game can call SetSceneAllows on a build
// without the D3D12 unit, and the base wait loop and MarkVblank (both neutral code) can stamp their times.
//
// - The scene word: one atomic 64-bit word, (frame << 1) | allows, plus bit 63 kSceneFalseSeen (Task 4 Step 10 fix
//   round 1, review A I1, ledger V70): set by every write of allows false and kept by later writes until the GPU
//   command thread's read clears it, so a false written between two reads is never lost to a newer true. Written by
//   the game's thread (SetSceneAllows: a CAS loop applying SceneWrite) and read once per swap by the GPU command
//   thread (ReadScene: fetch_and clearing the bit, returning the word as it was). One atomic operation observes
//   allows, frame and the bit together, so no torn pair can be read. SceneWrite, SceneReadClear, SceneAllows and the
//   gate rule SceneGate are pure and host-tested (tests/host/unlocked_host_test.cpp).
// - Instrumented(): DOA4_UF_DIR is set (read once, at the first call).
// - The dev stamps: the base wait loop's entry and wake, the early present's result, and the guest vblank's time.
// - The counters of the exit line: hook bodies entered and unit allocations.
//
// This header compiles standalone in host tests when REX_UNLOCKED_HOST_TEST is defined; PackScene, SceneGate and
// kSceneWordDefault are inline here, so the host test checks the same code the product runs.
#pragma once

#include <atomic>
#include <cstdint>

#if !defined(REX_UNLOCKED_HOST_TEST)
#include <rex/platform.h>
#endif

#if defined(REX_GPU_API)
#define REX_GPU_UNLOCKED_API REX_GPU_API
#else
#define REX_GPU_UNLOCKED_API
#endif

namespace rex::gpu::unlocked {

// The word the GPU thread reads when the game never called SetSceneAllows: allows false, frame 0.
inline constexpr uint64_t kSceneWordDefault = 0;

// Bit 63: an allows-false write happened since the GPU thread's last read (sticky until that read clears it).
inline constexpr uint64_t kSceneFalseSeen = 1ull << 63;

// The scene word for (allows, frame): frame in bits 1..32, allows in bit 0.
constexpr uint64_t PackScene(bool allows, uint32_t frame) {
  return (uint64_t(frame) << 1) | (allows ? 1u : 0u);
}

// The game thread's write: the new (allows, frame), the old word's kSceneFalseSeen kept, and set when allows is false.
constexpr uint64_t SceneWrite(uint64_t old, bool allows, uint32_t frame) {
  return PackScene(allows, frame) | (old & kSceneFalseSeen) | (allows ? 0 : kSceneFalseSeen);
}

// Mid-frame discontinuity marker: sets kSceneFalseSeen on an already-published scene word without disturbing its frame
// stamp or allows bit, guaranteeing SceneAllows(ReadScene()) == false for the current frame's swap.
constexpr uint64_t SceneMarkDiscontinuity(uint64_t word) { return word | kSceneFalseSeen; }

// The GPU thread's read leaves this word behind: kSceneFalseSeen cleared (the read itself returns the word with it).
constexpr uint64_t SceneReadClear(uint64_t word) { return word & ~kSceneFalseSeen; }

// A word read as allows true: bit 0 set and no false seen since the read before (a word carrying kSceneFalseSeen reads
// as allows false, so the gate needs the next two reads true after any false, seen or lost).
constexpr bool SceneAllows(uint64_t word) { return (word & 1) != 0 && (word & kSceneFalseSeen) == 0; }

// Whether a predicted pass may be made at this swap. now: the word read at this swap; prev: the word read at the swap
// before, as read (kSceneFalseSeen included; kSceneWordDefault before the first read).
// - The same frame stamp at both reads (bit 63 masked out of both) is a stale word (the game did not call in between,
//   or never called): false.
// - Otherwise true only when both reads are SceneAllows (allows true, no false seen) at this swap and the swap before.
constexpr bool SceneGate(uint64_t now, uint64_t prev) {
  if ((SceneReadClear(now) >> 1) == (SceneReadClear(prev) >> 1)) return false;  // stale (also "never called")
  return SceneAllows(now) && SceneAllows(prev);
}

// Whether a fight that starts again is a new scene, whose GPU cost the budget guard has to learn from nothing. A
// rollback closes the gate for a frame or two at a time in the middle of a round: the stage and its cost are the same,
// and a guard that forgot them would try the pass counts that already failed after every rollback. A menu, a load or a
// round change closes it for longer. Swap numbers may wrap.
inline constexpr uint32_t kSceneGapSwaps = 30;  // swaps in a row without a fight tick (half a second) make a new scene
class SceneSpan {
 public:
  void NoteFightSwap(uint32_t swap) {
    had_fight_ = true;
    last_fight_swap_ = swap;
  }
  // enter_swap: the first swap of the fight that starts now.
  bool IsNewScene(uint32_t enter_swap) const {
    return !had_fight_ || enter_swap - last_fight_swap_ > kSceneGapSwaps;
  }

 private:
  bool had_fight_ = false;
  uint32_t last_fight_swap_ = 0;
};

// The game's thread: applies SceneWrite(current word, allows, game_frame) by a compare-exchange loop (Task 8 wires the
// game; DOA4_UF_FORCE=scene_on in Task 4).
REX_GPU_UNLOCKED_API void SetSceneAllows(bool allows, uint32_t game_frame);
// The game's thread: atomically sets kSceneFalseSeen on the current scene word (e.g. mid-frame spectator chunk jump)
// so this frame's swap stands down without waiting for the next frame head.
REX_GPU_UNLOCKED_API void MarkSceneDiscontinuity();
// The GPU command thread: one relaxed fetch_and that clears kSceneFalseSeen and returns the word as it was (the bit
// included, so SceneGate and WantKeep see it).
REX_GPU_UNLOCKED_API uint64_t ReadScene();

// DOA4_UF_DIR is set and not empty (read once, at the first call, from any thread).
REX_GPU_UNLOCKED_API bool Instrumented();
// The DOA4_UF_DIR value ("" when not instrumented).
REX_GPU_UNLOCKED_API const char* InstrumentDir();

// The exit line's counters (plan Task 4, brief M8): hook bodies entered past their predicate, and allocations by the
// unit and the dev unit. Atomic: the vblank stamp counts from the GPU vsync thread.
REX_GPU_UNLOCKED_API extern std::atomic<uint64_t> g_hooks;
REX_GPU_UNLOCKED_API extern std::atomic<uint64_t> g_allocations;

// ---- the dev stamps (design 7), behind Instrumented() at every call site ----

// The platform clock (rex::Clock::GetHostTickCount, QueryPerformanceCounter on Windows) and its
// ticks per second.
REX_GPU_UNLOCKED_API int64_t StampNow();
REX_GPU_UNLOCKED_API int64_t StampFrequency();

// XenosGraphicsDriverBase::MarkVblank (GPU vsync thread): the guest vblank's time.
REX_GPU_UNLOCKED_API void StoreVblankStamp();
// B3d: the newest guest vblank stamp (0 = none yet), read with relaxed order (GPU command thread).
REX_GPU_UNLOCKED_API int64_t LastVblankStamp();

// The base wait loop (ExecutePacketType3_WAIT_REG_MEM, GPU command thread): NoteWaitEnter at each unmet check (only
// the packet's first one is stamped); NoteWake after the loop (stores the pending wait when this packet waited).
REX_GPU_UNLOCKED_API void NoteWaitEnter();
REX_GPU_UNLOCKED_API void NoteWake(bool early);

// One WAIT_REG_MEM packet's loop that waited (its first check was unmet), held until the next swap packet claims it.
struct WaitStamp {
  bool valid = false;
  int64_t enter = 0;   // StampNow at the first unmet check
  int64_t wake = 0;    // StampNow at the loop's exit
  int64_t vblank = 0;  // the newest vblank stamp, read right after `wake`; 0: none stamped yet
  bool early = false;  // PresentBeforeVblankWait returned true inside this loop (the swap was presented early)
};

// The swap counter the dev rows and pictures are numbered by: IssueSwap calls so far, counted at IssueSwap's entry by
// the D3D12 unit (NoteSwapEntry returns the number of this call, 0 for the first). GPU command thread only.
REX_GPU_UNLOCKED_API uint32_t NoteSwapEntry();
REX_GPU_UNLOCKED_API uint32_t SwapsEntered();

// The swap packet's handler (GPU command thread): the pending wait (if any) belongs to swap SwapsEntered() - 1 when
// this packet's picture was presented early (its IssueSwap ran inside that wait), else to swap SwapsEntered() (the
// IssueSwap this packet is about to make). Hands it to the sink and clears it either way.
REX_GPU_UNLOCKED_API void ClaimWait(bool presented_early);
using WaitSink = void (*)(uint32_t swap, const WaitStamp& wait);
REX_GPU_UNLOCKED_API void SetWaitSink(WaitSink sink);

// ---- the shutdown start (Task 4 B3a) ----
// App::Shutdown / TitleApp::OnStop calls NoteShutdownStarting() right before the app's OnShutdown. In DOA4 that arms a
// 5 s watchdog which ends the process with TerminateProcess, and the GPU teardown (ShutdownContext) comes only after
// OnShutdown, the module thread's join and Runtime::Shutdown, so it can be cut off. NoteShutdownStarting raises the
// request (ShutdownRequested: read by the GPU command thread at its next swap) and then runs the writer the D3D12
// unit registered (SetShutdownWriter) on the calling thread. Neither waits for anything.
using ShutdownWriter = void (*)();
REX_GPU_UNLOCKED_API void SetShutdownWriter(ShutdownWriter writer);
REX_GPU_UNLOCKED_API void NoteShutdownStarting();
REX_GPU_UNLOCKED_API bool ShutdownRequested();

// ---- UI/FPS telemetry (Task 8 Step 5; platform-neutral) ----
// Total predicted pictures handed to the presenter since start (always 0 at rate 60).
REX_GPU_UNLOCKED_API uint64_t PresentedCount();
REX_GPU_UNLOCKED_API void AddPresentedCount(uint64_t delta);
// Latched active rate: 60 (default/off), 120, 240, or 0 (unlocked).
REX_GPU_UNLOCKED_API int32_t ActiveRate();
REX_GPU_UNLOCKED_API void SetActiveRate(int32_t rate);
// True while unlocked frame prediction is stood down (menus, loading, pause, replays, etc.). Presentation
// does not depend on it: the present route is the same with and without predicted frames.
REX_GPU_UNLOCKED_API bool StoodDown();
REX_GPU_UNLOCKED_API void SetStoodDown(bool stood_down);

}  // namespace rex::gpu::unlocked
