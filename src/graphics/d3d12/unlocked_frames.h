// Unlocked frame rate, Stage 1 (plan Task 4): the D3D12 unit that makes one extra predicted picture between the game's
// 60 Hz ticks. Its hook lines in the base files are marked `// unlocked`.
//
// Predicates (ruling V33 D-M5): Enabled() = the latched unlocked_frame_rate is 120; Instrumented() (scene.h) =
// DOA4_UF_DIR is set. With the rate at 60 and no DOA4_UF_ variable both are false and no hook body runs: the exit line
// then reads `unlocked: rate=60 hooks 0 allocations 0`.
//
// Phase B1: the switches, the latch, the counters, the start and exit lines, every hook with a counting body, and the
// dev unit (unlocked_dev.h). Phase B2 stage (3) (this state): the kept lists (stream, readback set, R10 drop set, R12
// state record), the reclaim hold (R2) and the capped frame-opening reclaims (ruling M6). Stage (4) adds the saves and
// rewinds and the pass; until then MakePredicted makes no pass (it stands down with kScene or kPassFailed) and nothing
// reaches the presenter.
//
// Threads: every function here runs on the GPU command processor thread, except Start (SetupContext, also that thread).
#pragma once

#include <chrono>
#include <cstdint>
#include <vector>

#include <rex/graphics/unlocked/mode.h>
#include <rex/graphics/unlocked/scene.h>
#include <rex/graphics/util/draw.h>
#include <rex/graphics/xenos.h>
#include <rex/ui/d3d12/d3d12_api.h>

namespace rex::ui {
class Presenter;
}  // namespace rex::ui

namespace rex::graphics::d3d12 {

class D3D12CommandProcessor;
class D3D12Shader;
class DeferredCommandList;

namespace unlocked {

using ::rex::graphics::unlocked::Instrumented;
using ::rex::graphics::unlocked::StandDown;

// The latched rate is 120 (read once, at the first call; Start makes that call in SetupContext).
bool Enabled();

// SetupContext's first line, always: latches the switches and logs `unlocked: rate=<60|120>`.
void Start();

// ShutdownContext, right after AwaitAllQueueOperationsCompletion, always: the dev unit's last rows, drain and files,
// then the exit line (rate 120: the pass counts; rate 60: `unlocked: rate=60 hooks <H> allocations <A>`).
void AtExit(D3D12CommandProcessor& cp);

// The prediction amount t (DOA4_UF_T, default 0.5), as parsed at the latch.
float PredictT();

// ---- hooks (each call site is behind its predicate; see the design's hook table) ----

// IssueSwap's entry, before any early return (Enabled or Instrumented): numbers the swap; the dev unit's echo line and
// debug-layer control at the first swap.
void OnSwapEntry(D3D12CommandProcessor& cp);

// IssueSwap, after the swap tail's BeginSubmission (Enabled): the stream position where the swap pass starts (Q5).
void MarkSwapTail(const DeferredCommandList& list);

// B3b (brief rev 2 B1): the swap pass's inputs, as the refresher uses them (handed over before CP 2204, Enabled).
struct SwapInputs {
  ID3D12Resource* swap_texture = nullptr;  // the frontbuffer texture RequestSwapTexture returned
  D3D12_SHADER_RESOURCE_VIEW_DESC swap_srv = {};
  uint32_t width = 0;  // the guest output's size
  uint32_t height = 0;
  bool use_fxaa = false;
  bool fxaa_extreme = false;
  bool use_pwl_gamma_ramp = false;
  ID3D12Resource* gamma_ramp = nullptr;    // gamma_ramp_buffer_
  ID3D12Resource* fxaa_source = nullptr;   // fxaa_source_texture_ (apply-gamma's destination with FXAA)
  ID3D12Resource* guest_output = nullptr;  // the presenter's: compared only, never written by the unit (G2)
  uint32_t swap_guest_address = 0;         // Batch 4+: frontbuffer guest physical address (key.base_page << 12)
  uint32_t swap_guest_size = 0;            // Batch 4+: frontbuffer unscaled guest byte extent (GetGuestBaseSize)
  uint32_t display_aspect_ratio_x = 16;    // Task 7: presenter aspect ratio for predicted refresh
  uint32_t display_aspect_ratio_y = 9;
};
void NoteSwapInputs(const SwapInputs& inputs);

// IssueSwap's refresher, before its EndSubmission (Enabled): a cache clear in this tick means no replay (R11).
void NoteCacheClear(bool cache_clear_requested);

// IssueSwap, right after RefreshGuestOutput returns (Enabled or Instrumented): the real picture's save and stamps.
void AfterRefresh(D3D12CommandProcessor& cp, ui::Presenter* presenter, bool refreshed);

struct Context {
  D3D12CommandProcessor* cp = nullptr;
  ui::Presenter* presenter = nullptr;
  bool refreshed = false;
};

struct PassResult {
  StandDown reason;
  uint64_t fence_value;
};

// IssueSwap's end (Enabled): records and submits the pass (B3b: the kept constants as recorded, whatever t is); never
// waits, except on a shot swap with Instrumented() (pred_<n>).
PassResult MakePredicted(const Context& ctx, float t);

// One fence read of the unit's fence. Value 0 (nothing submitted), or no fence yet, is complete.
bool PassComplete(uint64_t fence_value);

// Task 7: multi-slot pacing inside WAIT_REG_MEM (GPU command thread). HasPendingPresents() is a fast flag check so
// 60 fps and stood-down ticks pay zero overhead; WaitForRegisterWake waits on both the guest vblank wake event and
// a high-resolution waitable timer to present each predicted pass at its target sub-tick time.
bool HasPendingPresents();
void WaitForRegisterWake(D3D12CommandProcessor& cp, void* wake_event_native_handle,
                         std::chrono::milliseconds timeout);

// BeginSubmission, before CheckSubmissionFence (Enabled): a new tick's first submission decides whether the tick is
// kept and starts the reclaim hold for it; the hold of an earlier kept tick ends here once its pass is complete (at the
// latest at the next kept tick's first submission, which waits once for it: hold_waits). Also opens the count of
// reclaim_deferred for a frame opening.
void OnBeginSubmission(D3D12CommandProcessor& cp);

// CheckSubmissionFence, before the release block (Enabled): true while held (R2), false for the one release after a
// hold ends. The decisions are reclaim.h's HoldMachine (Task 5 pre-flight A-M1), which also counts held_in_tick (the
// rate-120 exit line's last field): skips while the recording tick is kept and has handed a list over.
bool HoldReclaim();
// CheckSubmissionFence's "nothing completed since the last check" return (Enabled): true when a hold has just ended,
// so its one release runs although no submission completed in this call (ported from the spike's ForceRelease).
bool ForceRelease();

// The frame opening's frame-indexed reclaims (Enabled; ruling M6): the frame value to reclaim up to,
// min(frame_completed, F_safe) (reclaim.h). Counts reclaim_deferred once per opening when capped.
uint64_t ReclaimFrame(uint64_t frame_completed);
// The frame opening's reclaim that takes no frame value at its call (Enabled; ruling M6): true (skip it) while
// F_safe < frame_completed; counted the same way.
bool SkipFrameReclaim(uint64_t frame_completed);

// EndSubmission, after SubmitBarriers (Enabled or Instrumented): keeps the stream before it executes.
void OnEndSubmission(const DeferredCommandList& list, bool is_swap);

// B3d (DOA4_UF_GPU_TIME=1): a plain read of a flag (GPU command thread), false at start, set by the setup at the
// first OnSwapEntry with the instrument and the switch on and every setup step succeeded, cleared at the unit's
// Finish. Never derived from the switches at the call (EndSubmission calls it before the first swap). Counts no hook.
bool GpuTime();
// EndSubmission (GpuTime): the real submission's begin stamp on command_list_ right after its Reset, before the
// deferred Execute; its end stamp and the pair's resolve right after the deferred Execute, before Close. Never in the
// deferred stream.
void BeforeRealExecute(D3D12CommandProcessor& cp, ID3D12GraphicsCommandList* list, bool is_swap);
void AfterRealExecute(D3D12CommandProcessor& cp, ID3D12GraphicsCommandList* list);

// IssueDraw, after UpdateBindings (Enabled or Instrumented; instrumented only, the body only counts).
void OnDraw(D3D12CommandProcessor& cp, const D3D12Shader* vertex_shader, const D3D12Shader* pixel_shader,
            xenos::PrimitiveType primitive_type, uint32_t index_count);

// UpdateBindings, when the vertex float constants get a new buffer (Enabled; ruling Q2): its resource and offset, and
// (B3c) the block's size in bytes as Request is asked for it (CP: sizeof(float) * 4 * max(float count, 1)).
// Batch 4: returns a CPU staging pointer (at least `size` bytes) to mirror the packed constants into while the tick is
// kept, or nullptr when not kept (avoids thousands of GPU CopyBufferRegion calls per pass).
uint8_t* BeginVertexConstants(ID3D12Resource* resource, size_t offset, size_t size);

// A range of the GPU copy of guest memory the tick writes (Enabled): resolves (RTC) and memexport ranges. Task 5b
// (V97 O1): `scaled` = the resolve wrote the texture cache's scaled resolve buffers (resolution scale > 1), not shared
// memory; such a range goes to the `scaled` class, every other one to `resolve`. Memexport passes false.
void NoteRange(uint32_t address, uint32_t length, bool scaled);
void NoteMemexportRanges(const std::vector<draw_util::MemExportRange>& ranges);

// A readback buffer released by the base (Enabled): pointer-only match with the kept lists' drop set (R10).
void NoteReadbackReleased(ID3D12Resource* resource);

// The bindless sampler heap overflow reuse (Enabled; ruling Q6): voids an in-flight pass.
void NoteSamplerHeapReuse();

}  // namespace unlocked
}  // namespace rex::graphics::d3d12
