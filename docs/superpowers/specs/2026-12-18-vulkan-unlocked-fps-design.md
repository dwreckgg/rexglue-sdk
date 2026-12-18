# Vulkan Unlocked Frame Rate (120 / 240 / Unlocked) Design

**Date:** 2026-12-18  
**Target Repository:** `rexglue-sdk` (`src/gpu/xenos/vulkan/`)  
**Target Platforms:** Native Linux x86-64 (Vulkan) and Windows x64 (`--gpu=vulkan`)  
**Status:** Draft (pending builder review and user approval)

---

## 1. Intent & Why

Windows builds of DOA4 Online support `120 FPS`, `240 FPS`, and `Unlocked` frame rates in offline fights and DOA4 Online netplay by extrapolating fighter/camera/shadow transforms between the Xbox 360 game's fixed 60 Hz simulation ticks inside the D3D12 GPU backend (`src/gpu/xenos/d3d12/unlocked_frames.cpp`). Native Linux builds already expose the exact same ESC menu choices (`60 / 120 / 240 / Unlocked`) and compile all platform-neutral prediction math, pairing, pacing, and budgeting headers (`include/rex/gpu/unlocked/*.h`), but the Vulkan backend (`src/gpu/xenos/vulkan/`) has no unlocked-frame replay unit, so Linux is stuck at 60 FPS.

This design brings the native Linux Vulkan build to **feature parity with Windows**, staged in two milestones so that **rock-solid 120 FPS lands first** and is independently shippable before `240 FPS` and `Unlocked` dynamic multi-pass tuning are enabled.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Zero cost at 60 FPS:** When `gpu.unlocked_frame_rate == 60` (default), zero hook bodies run and zero unit allocations occur (`unlocked: rate=60 hooks 0 allocations 0`), matching D3D12.
2. **Exact visual & gameplay parity with Windows:**
   - Reuse all 10 shared `include/rex/gpu/unlocked/*.h` headers so draw pairing, camera extrapolation, 4-bone skinning (`c58–c65`), skinned view-projection (`c29–c32`), shadow MVP (`c12–c15`), scene gating, pacing, and `BudgetGuard` behave identically to D3D12.
   - Support **1x–5x resolution scaling**, **FXAA / FXAA Extreme / gamma-only** swap paths, **both** `VulkanRenderTargetCache::Path::kHostRenderTargets` and `Path::kPixelShaderInterlock` (EDRAM buffer), and both offline play and DOA4 Online rollback netplay.
3. **Milestone 1 (120 FPS rock-solid):** Deliver a complete, clean, validation-layer-clean 120 FPS mode (`t = 0.5`, 1 predicted frame per 60 Hz tick) across all stages, 1x–5x resolution scales, and Vulkan drivers (RADV, ANV, NVIDIA, Windows Vulkan), backed by `VkQueryPool` GPU timestamps (`BudgetGuard`, with `LateWindow` fallback on drivers lacking timestamp support) so overloaded stages/scales never stall 60 Hz. While in Milestone 1, selecting `240` or `Unlocked` cleanly caps at 1 predicted pass (120 FPS) rather than crashing or corrupting output.
4. **Milestone 2 (240 FPS & Unlocked parity):** Lift the Milestone 1 single-pass cap and enable multi-pass rendering (`extra = 1..3`) with per-slot `pred_output_images_[0..2]`, `pass_fence_[0..2]`, and multi-slot pacing (`pacing.h`) for full 120 / 240 / Unlocked parity.
5. **Cross-platform verification:** Develop and visually verify on Windows Vulkan (`--gpu=vulkan`) with `VK_LAYER_KHRONOS_validation`, then verify on Linux (`clang++-23` build, POSIX host tests, Catch2 `[gpu]` unit tests, and Linux Vulkan runtime).

### Non-Goals
- **No game-side (`doa4-recomp`) changes required:** `doa4_unlocked_fps.h`, `np_session.cpp` (`SetSceneAllows`), `doa4_menu.cpp`, and `dead_or_alive_4_app.h` (`ActiveRate()`, `PresentedCount()`) already compile and run identically on Linux.
- **No legacy D3D12 Stage-1 dev/screenshot dump scaffolding:** Do not port D3D12's `DOA4_UF_DIR` BMP/PPM frame-dumper or verbose CSV dump machinery (`Dev()`). Keep concise `REXGPU_INFO` startup/exit summary counters and lightweight opt-in diagnostic logging (`DOA4_UF_LOG=1` or similar) only.
- **No guest-thread direct present on Vulkan:** `VulkanPresenter::SupportsGuestThreadPaint()` remains `false`. Presentation stays on the presenter thread so X11/Wayland WSI thread rules are never violated.

### Anti-Goals
- **No state corruption across ticks:** Predicted passes must never leak modified guest shared memory, scaled-resolve buffers, EDRAM, render targets, textures, occlusion query results, readback buffers, or mismatched `VkImageLayout`s into the next real tick (including rollback discard ticks and menu/pause standdowns).
- **No blocking the 60 Hz simulation loop:** Predicted pass submission is strictly non-blocking; if the GPU falls behind, `BudgetGuard` / fence backpressure skips or steps down extra passes rather than stalling real frames.
- **No Vulkan validation errors:** Every replayed command buffer, descriptor set, dynamic UBO offset, render pass, and image layout transition must pass `VK_LAYER_KHRONOS_validation` cleanly.

---

## 3. Constraints

1. **Shared headers stay platform-neutral:** All 10 headers under `include/rex/gpu/unlocked/` must remain free of Vulkan/Win32 headers and continue to pass both Windows (`run_unlocked_test.bat`) and Linux (`posix_sdk_manifest.txt`) host tests. Any pure Vulkan-agnostic helper logic added (e.g., layout rewind predicates) must be header-only and covered by host tests.
2. **Disable `VulkanSharedMemory::upload_hoisting_` when unlocked is enabled:** Just like `d3d12/shared_memory.cpp`, hoisting `CmdSegmentCopies` out of submission order conflicts with per-tick start-save/rewind capture. Gate `upload_hoisting_` on `!unlocked::Enabled()` (leaving 60 FPS unchanged).
3. **Single queue synchronization with `VulkanPresenter`:** `VulkanPresenter::DriverRefreshGuestOutput` runs the refresher callback and immediately submits its tracker fence on `vulkan_device_->AcquireQueue(vulkan_device_->GetQueueFamilyGraphicsCompute(), 0)`. All predicted-pass and predicted-present submissions must submit on that same queue (`QueueFamilyGraphicsCompute`, index `0`) so queue ordering guarantees visibility without extra cross-queue semaphores.
4. **WSI present mode:** `ChooseVulkanPresentMode` in `present_policy.h` already selects `IMMEDIATE` / `MAILBOX` when `present_vsync = false` and `FIFO` when `present_vsync = true`. When `present_vsync = true`, the display caps output to refresh rate (identical to Windows).
5. **Reclaim safety under Vulkan:** `VulkanCommandProcessor` reclaims `uniform_buffer_pool_`, `single_transient_descriptors_used_`, `texture_transient_descriptor_sets_used_`, `readback_buffers_`, `memexport_readback_buffers_`, `primitive_processor_`, `texture_cache_`, `render_target_cache_`, `scratch_buffer_`, `swap_framebuffers_`, and `transient_descriptor_allocator_uniform_buffer_` on `frame_completed_` / `submission_completed_`. None of these may be recycled while referenced by a kept tick stream or an in-flight predicted pass.

---

## 4. Approaches Considered

### Approach A — Full Vulkan Port of the Batch-4 Replay Engine, Staged in Two Milestones *(Chosen)*
Build `src/gpu/xenos/vulkan/unlocked_frames.{h,cpp}` directly around the final D3D12 Batch-4 architecture, reusing all 10 shared `include/rex/gpu/unlocked/` headers and omitting D3D12's legacy Stage-1 dev-dump scaffolding:
- **Milestone 1:** Complete 120 FPS (`t = 0.5`) across 1x–5x resolution scaling, FXAA/gamma swap, both `kHostRenderTargets` and `kPixelShaderInterlock` EDRAM paths, `VkQueryPool` GPU timing + `BudgetGuard` (with `LateWindow` fallback when timestamps are unavailable), and full Vulkan validation compliance.
- **Milestone 2:** Lift the 1-pass cap to multi-pass (`extra = 1..3`) with per-slot output images, fences, and multi-slot pacing for full `240 FPS` / `Unlocked` parity.

### Approach B — Narrow 120 FPS Prototype (1x Resolution & Host Render Targets Only)
Build a stripped-down replay path restricted to 1x resolution and `kHostRenderTargets` with no scaled-resolve save/restore, no EDRAM interlock path, and no multi-pass/GPU timing structure.
- **Why rejected:** Fails or stands down at 2x–5x resolution scaling and on Linux drivers using `kPixelShaderInterlock`, and requires major rewrites to reach Windows parity.

---

## 5. Architecture & Detailed Design

### 5.1 File Layout & Build Wiring
- New files in `rexglue-sdk`:
  - `src/gpu/xenos/vulkan/unlocked_frames.h` — Hook surface mirroring `src/gpu/xenos/d3d12/unlocked_frames.h`, using Vulkan types (`VulkanCommandProcessor`, `VulkanShader`, `DeferredCommandBuffer`, `VkBuffer`, `VkImage`, `VkImageView`, `VkFormat`).
  - `src/gpu/xenos/vulkan/unlocked_frames.cpp` — Vulkan replay, state save/restore, swap-tail execution, staging buffers/images, pacing, and GPU timing implementation.
- Add `vulkan/unlocked_frames.cpp` to `REXGPU_XENOS_VULKAN_SOURCES` in `src/gpu/xenos/CMakeLists.txt` (compiled on both Linux and Windows).
- Guard `VulkanSharedMemory::upload_hoisting_` with `&& !unlocked::Enabled()` in `src/gpu/xenos/vulkan/shared_memory.cpp`.
- *(Builder/design call)* In `src/gpu/xenos/host/vulkan/vulkan_presenter.cpp` (`GuestOutputImage::Initialize`), add `VK_IMAGE_USAGE_TRANSFER_DST_BIT` when `unlocked::ActiveRate() != 60` (leaving 60 FPS image usage flags byte-for-byte identical) so the predicted-present refresher can copy `pred_output_images_[slot]` directly via `vkCmdCopyImage` with zero validation errors.

### 5.2 Shared Platform-Neutral Components (Reused As-Is)
All core algorithms live in `include/rex/gpu/unlocked/` and are reused directly:
- `mode.h`: `ParseRate`, `Rate`, `StandDown`
- `scene.h`: `ReadScene`, `SceneGate`, `ActiveRate`/`SetActiveRate`, `StoodDown`/`SetStoodDown`, `AddPresentedCount`, `SetShutdownWriter`/`ShutdownRequested`, `g_hooks`, `g_allocations`
- `predict_math.h`: camera, 4-bone skinning (`c58–c65`), skinned VP (`c29–c32`), shadow MVP (`c12–c15`), cut/dampening rules
- `pairing.h`: draw pairing between tick `N-1` and tick `N`
- `pass_rules.h`: range merging/capping, scaled-resolve span planning (`PlanScaledCopies`), `GrowBufferBytes`, `TexNeedsStartRewind`
- `pacing.h`: predicted presentation deadline calculation & multi-slot pacing
- `reclaim.h`: `HoldMachine` and `ReclaimFrame` / `SkipFrameReclaim` safety rules
- `const_copies.h`: constant register diff/patch planning
- `gpu_time.h` & `budget_guard.h` (Milestone 1 + 2): GPU timestamp ledger and adaptive budget guard (`OnSceneEnter`, fight-only observations, cold-start guard, exponential multi-pass backoff), plus `pacing.h`'s `LateWindow` fallback on drivers without GPU timestamp support

### 5.3 Hook Surface in Vulkan Backend
Mirror the D3D12 hook points (every hook guarded by `if (unlocked::Enabled())` so 60 FPS pays a single predicted branch):

| Location | Hook | Purpose |
|---|---|---|
| `VulkanCommandProcessor::SetupContext` | `unlocked::Start(*this)` | Latch `gpu.unlocked_frame_rate`, set `ActiveRate` & `StoodDown(enabled)`, pre-warm unit objects if enabled |
| `VulkanCommandProcessor::ShutdownContext` | `unlocked::AtExit(*this)` | Wait/destroy unit Vulkan objects, log exit summary |
| `VulkanCommandProcessor::IssueSwap` (entry) | `unlocked::OnSwapEntry(*this)` | Number swap, track start-of-tick boundary |
| `VulkanCommandProcessor::IssueSwap` (after swap `BeginSubmission`) | `unlocked::MarkSwapTail(deferred_command_buffer_)` | Mark byte offset where swap pass begins in the deferred stream |
| `VulkanCommandProcessor::IssueSwap` (inside refresher) | `unlocked::NoteSwapInputs(inputs)` | Record frontbuffer `VkImage`/`VkImageView`, extent, format, `use_fxaa`, `fxaa_extreme`, `use_pwl_gamma_ramp`, `rb_swap`, gamma ramp descriptor/buffer, guest address/size, display aspect |
| `VulkanCommandProcessor::IssueSwap` (before swap `EndSubmission`) | `unlocked::NoteCacheClear(cache_clear_requested)` | Stand down replay for ticks that cleared caches |
| `VulkanCommandProcessor::IssueSwap` (after `RefreshGuestOutput`) | `unlocked::AfterRefresh(*this, presenter, refreshed)` | Finalize real-tick capture |
| `VulkanCommandProcessor::IssueSwap` (end) | `unlocked::MakePredicted(ctx, t)` | Run scene gate, pairing, state save/restore, predicted pass(es), and schedule paced presents |
| `VulkanCommandProcessor::WaitForRegisterWake` (override) | `if (unlocked::HasPendingPresents()) unlocked::WaitForRegisterWake(*this, timeout)` | Cross-platform deadline wait using `rex::platform::Wait(register_wait_wake_event_.get(), ...)` and staged `RefreshPredictedGuestOutput` |
| `VulkanCommandProcessor::BeginSubmission` | `unlocked::OnBeginSubmission(*this)` + `ReclaimFrame` / `SkipFrameReclaim` | Hold per-frame reclaim (`uniform_buffer_pool_`, transient descriptors, readbacks, primitive/texture caches) while streams/passes are held |
| `VulkanCommandProcessor::CheckSubmissionFenceAndDeviceLoss` | `unlocked::HoldReclaim()` / `ForceRelease()` | Hold submission-indexed reclaim while a predicted pass is in flight |
| `VulkanCommandProcessor::EndSubmission` | `unlocked::OnEndSubmission(deferred_command_buffer_, is_swap)` + GPU timestamp hooks (M2) | Copy deferred command stream + `segment_copies_` before reset |
| `VulkanCommandProcessor::IssueDraw` (after `UpdateBindings`) | `unlocked::OnDraw(*this, vs, ps, prim_type, index_count)` | Record draw key, constant-buffer snapshot index, and stream offset |
| `VulkanCommandProcessor::UpdateBindings` (vertex float UBO write) | `unlocked::BeginVertexConstants(buffer, offset, size)` | Capture raw vertex float constant bytes & `(VkBuffer, offset)` + `ConstantsDescriptorSetKey` |
| `VulkanRenderTargetCache::Resolve` & memexport | `unlocked::NoteRange(addr, len, scaled)` / `NoteMemexportRanges(...)` | Track guest shared-memory & scaled-resolve ranges written during tick |
| `VulkanRenderTargetCache` (active RTs / EDRAM writes) | Track touched `VkImage`s + initial/final `VkImageLayout`s & EDRAM modification | Plan start-save and end-restore for `kHostRenderTargets` and `kPixelShaderInterlock` |
| `VulkanTextureCache` (texture upload / load) | Track touched `VulkanTexture` subresources + initial/final `VkImageLayout`s | Plan texture start-save (skipping `UNDEFINED`/`TRANSFER_DST_OPTIMAL` newly created textures via `TexNeedsStartRewind`) and end-restore |
| `VulkanCommandProcessor` (readback / descriptor pool reset) | `unlocked::NoteReadbackReleased(...)` / `NoteDescriptorPoolReset()` | Drop/void kept lists if a referenced readback buffer or transient descriptor pool is invalidated |

### 5.4 DeferredCommandBuffer Capture & Replay
`VulkanCommandProcessor` already records all GPU work into `DeferredCommandBuffer` (`DeferredStream` byte stream + `std::vector<SegmentCopy> segment_copies_`).

1. **Read-only inspection accessor on `DeferredCommandBuffer`:**
   - Expose read-only access to the recorded command stream bytes and `segment_copies_` vector (plus current write cursor for `MarkSwapTail` and draw/binding stream positions). Zero behavioral change when `unlocked::Enabled()` is false.
2. **Capture on `OnEndSubmission`:**
   - Append a copy of the closed submission's command stream bytes and `segment_copies_` into the current tick's `KeptTick` list (up to the swap-tail offset for the swap submission, since the swap tail itself is executed separately onto `pred_output_images_[slot]`).
3. **Replay into a unit-owned `VkCommandBuffer`:**
   - Re-execute captured `DeferredCommandBuffer::Command` entries onto the unit's `VkCommandBuffer` via a dedicated replay walker:
     - **`kVkBindDescriptorSets` (with `first_set == 0` / constants set):** If the upcoming draw(s) use a patched vertex float constant block, substitute `descriptor_sets[0]` with the unit's cached constants `VkDescriptorSet` (whose `kConstantBufferFloatVertex` binding points to `pred_const_buf_` while keeping the other 4 `VkBuffer`s identical to the original `ConstantsDescriptorSetKey`) and replace `dynamic_offsets[kConstantBufferFloatVertex]` with `pred_offset`.
     - **Occlusion queries (`kVkBeginQuery`, `kVkEndQuery`, `kVkCopyQueryPoolResults`, `kVkResetQueryPool`):** Skip during replay so predicted passes never overwrite guest query results or violate Vulkan query pool reset rules.
     - **Readback / host-visible copy destinations:** Skip any `kVkCopyBuffer` whose destination is a guest readback buffer (`readback_buffers_` / `memexport_readback_buffers_`).
     - **All other commands** (`kVkBeginRenderPass`, `kVkEndRenderPass`, `kVkBindPipeline`, `kVkBindVertexBuffers`, `kVkBindIndexBuffer`, `kVkDraw`, `kVkDrawIndexed`, `kVkDispatch`, `kVkPushConstants`, `kVkPipelineBarrier`, `kSegmentCopies`, `kVkCopyBuffer`, `kVkCopyBufferToImage`, `kVkCopyImage`, `kVkCopyImageToBuffer`, `kVkBlitImage`, `kVkClear*`, dynamic state): replay directly.

### 5.5 Vertex Float Constant Patching (Dynamic UBO Design)
In `VulkanCommandProcessor::UpdateBindings`, `kConstantBufferFloatVertex` is bound as `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC` inside `kDescriptorSetConstants` (5 dynamic UBO bindings total, `range = kMaxFloatConstantsSize = 4096`).

- During `UpdateBindings`, `BeginVertexConstants` copies the freshly packed vertex float constants into the tick's CPU snapshot vector and records the `ConstantsDescriptorSetKey` (the 5 `VkBuffer` handles).
- Before replaying a predicted pass at fraction `t`, the unit computes predicted float registers using `predict_math.h` + `pairing.h` and writes each draw's patched constant block (aligned to `minUniformBufferOffsetAlignment`, padded/bounded so `pred_offset + kMaxFloatConstantsSize <= pred_const_buf_size`) into a unit-owned host-visible, persistently mapped `VkBuffer` (`pred_const_buf_`, grown geometrically via `GrowBufferBytes`).
- A tiny unit-owned `VkDescriptorPool` + map caches one `VkDescriptorSet` per unique `(sys_buf, pred_const_buf_, fp_buf, bool_buf, fetch_buf)` key (typically 1–4 sets per session, cleared only if `pred_const_buf_` grows or on `AtExit`).
- Because `pred_const_buf_` is completely separate from `uniform_buffer_pool_`, the real tick's constant memory is never mutated, and multi-pass (`t = 0.25, 0.50, 0.75`) writes disjoint slices in the same submission cleanly.

### 5.6 State Save & Restore (Start-Save + End-Restore)
To replay tick `N` at predicted time `t` without corrupting tick `N`'s end state (needed by tick `N+1`), the unit preserves four resource classes — matching D3D12 Batch 4:

1. **Shared Memory Ranges (`VulkanSharedMemory::GetBuffer()`):**
   - At tick `N` start (before tick `N` draws), save the ranges predicted from tick `N-1`'s `NoteRange` / `NoteMemexportRanges` set into unit `start_resolve_buf_` (`vkCmdCopyBuffer`).
   - Before each predicted pass: copy tick `N` end-of-tick contents into `end_resolve_buf_` (once before pass 0), then rewind from `start_resolve_buf_`.
   - After the last predicted pass: restore from `end_resolve_buf_` and transition memory barrier back to the exact access/stage mask `VulkanSharedMemory` expects.
2. **Scaled Resolve Buffer (`VulkanTextureCache::GetScaledResolveBuffer()`):**
   - Identical start-save / end-save / rewind / end-restore using `pass_rules.h` (`PlanScaledCopies`) into `start_scaled_buf_` / `end_scaled_buf_` (grown via `GrowBufferBytes`). Supports 1x–5x resolution scaling.
3. **Render Targets & EDRAM (`VulkanRenderTargetCache`) — End-of-Tick Save/Restore Only (Matching D3D12 Batch 4):**
   - *(Design call)* Matching D3D12 Batch 4 (`d3d12/unlocked_frames.cpp`), render targets are **never** saved in `TakeStartSave`; only shared memory, scaled-resolve ranges, and textures participate in start-save. Touched RTs are saved at **end-of-tick** before the predicted pass runs, and restored after the final predicted pass completes. Steady-state covered-cleared-first RTs elide end-of-tick save/restore just like D3D12.
   - **`kHostRenderTargets` path:** Track every `RenderTarget` `VkImage` touched during tick `N` along with its tick-start `VkImageLayout` (before tick `N`'s first use) and tick-end `VkImageLayout`.
     - Save/restore end-of-tick contents using matching format & sample-count **staging `VkImage`s + `vkCmdCopyImage`** (handles single-sampled color, depth/stencil, and MSAA uniformly without aspect-splitting buffer copies or custom `VK_EXT_shader_stencil_export` copy shaders). For single-sampled color and uncompressed depth/stencil RTs at 2x–5x scale, use `VkImageCopy` sub-regions (`OwnedRtBand` / `DepthBandWorthwhile` from `pass_rules.h`) directly in `vkCmdCopyImage` to avoid copying unused rows.
     - Transition each RT back to its exact tick-start `VkImageLayout` before replaying the tick's command streams, and restore both end-of-tick contents AND end-of-tick `VkImageLayout` after the final predicted pass.
   - **`kPixelShaderInterlock` path:** Save/restore `VulkanRenderTargetCache::GetEDRAMBuffer()` at end-of-tick via `vkCmdCopyBuffer` with barriers matching `EDRAMBufferUsage`.
4. **Textures (`VulkanTextureCache`):**
   - Track texture subresources uploaded/modified during tick `N` along with their initial and final `VkImageLayout`s.
   - Apply `TexNeedsStartRewind(initial_layout == VK_IMAGE_LAYOUT_UNDEFINED || initial_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)` so newly created textures (with no pre-tick content) skip start-save rewind — preventing the `start_save_missing_texture` round-start stall we fixed in D3D12 — while still saving and restoring their end-of-tick contents and layout.

**Strict Vulkan Layout Invariant:** After the predicted pass command buffer completes, every touched `VkImage` MUST be back in the exact `VkImageLayout` tracked by `VulkanRenderTargetCache` / `VulkanTextureCache` at the end of tick `N`, with a barrier flushing transfer writes to the tracked stage/access masks. If any resource cannot be cleanly saved/restored (e.g., range cap, unsupported format, cache clear, pool reset), `MakePredicted` stands down for that tick cleanly without submitting.

### 5.7 Swap Tail & Staged Paced Presentation
1. **Unit-owned predicted output images (`pred_output_images_[3]`):**
   - Up to 3 `VkImage`s (1 used in Milestone 1, up to 3 in Milestone 2) matching `GuestOutputImage`'s dimensions and format (`VK_FORMAT_A2B10G10R10_UNORM_PACK32` or `VK_FORMAT_R8G8B8A8_UNORM`), created with `VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT`.
   - Recreated lazily when `guest_output_width`, `guest_output_height`, or format changes (after waiting for any in-flight `pass_fence_`).
2. **Swap tail execution inside the predicted pass:**
   - Immediately after replaying tick `N`'s draw/resolve commands for pass `k` (into the restored/rewound frontbuffer), execute the swap tail (same apply-gamma compute or graphics pipeline + optional FXAA/FXAA Extreme using `SwapInputs` captured in `IssueSwap`) targeting `pred_output_images_[k]`, then transition `pred_output_images_[k]` to `VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL`.
   - After the final predicted pass in the tick, restore all end-of-tick game state (shared memory, scaled resolve, RTs/EDRAM, textures & layouts) in the same command buffer, and submit once on `QueueFamilyGraphicsCompute` queue 0 with `pass_fence_[k]` (or per-pass submissions with `pass_fence_[k]` in Milestone 2 so slot 0 can present before slot 1 finishes!).
3. **Paced presentation in `VulkanCommandProcessor::WaitForRegisterWake`:**
   - Override `CommandProcessor::WaitForRegisterWake(std::chrono::milliseconds timeout)`.
   - While `HasPendingPresents()` is true, compute time until the next scheduled predicted slot deadline (`pacing.h`). Sleep in bounded slices using `rex::platform::Wait(register_wait_wake_event_.get(), false, wait_ms)` (cross-platform on Linux and Windows).
   - When the deadline arrives (and `vkGetFenceStatus(device, slot.fence) == VK_SUCCESS`), call `presenter->RefreshPredictedGuestOutput(width, height, aspect_x, aspect_y, refresher)`.
   - Inside `refresher(context)`, record a tiny unit-owned `VkCommandBuffer`:
     1. Transition `vulkan_context.GetImage()` (`UNDEFINED` -> `TRANSFER_DST_OPTIMAL`).
     2. `vkCmdCopyImage(pred_output_images_[slot], vulkan_context.GetImage())`.
     3. Transition `vulkan_context.GetImage()` (`TRANSFER_DST_OPTIMAL` -> `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL` with `kGuestOutputInternalStageMask` / `kGuestOutputInternalAccessMask`).
     4. Submit on `QueueFamilyGraphicsCompute` queue 0.
     `VulkanPresenter::DriverRefreshGuestOutput` then immediately signals its refresher submission tracker fence on the same queue and publishes the mailbox slot to the present thread.
   - Increment `neutral::AddPresentedCount(1)`.

### 5.8 Reclaim & Lifetime Coordination
- In `VulkanCommandProcessor::BeginSubmission` (frame opening): clamp `frame_completed_` through `unlocked::ReclaimFrame(frame_completed_)` and respect `unlocked::SkipFrameReclaim(frame_completed_)` before calling `uniform_buffer_pool_->Reclaim(...)`, releasing `single_transient_descriptors_used_`, `texture_transient_descriptor_sets_used_`, `EvictOldReadbackBuffers`, `primitive_processor_->BeginFrame()`, and `texture_cache_->BeginFrame()`.
- In `VulkanCommandProcessor::CheckSubmissionFenceAndDeviceLoss`: when `unlocked::HoldReclaim()` is true (predicted pass in flight or stream held), defer destructive reclamation of `texture_cache_`, `render_target_cache_`, `transient_descriptor_allocator_uniform_buffer_`, `swap_framebuffers_`, and `scratch_buffer_` until `HoldReclaim()` clears (matching D3D12's `HoldMachine` bounded hold so VRAM cannot grow unbounded).
- If `VulkanCommandProcessor` forces a synchronous wait/drain (e.g., rollback `DrainGpu`, device idle, or shutdown), wait for all unit `pass_fence_`s and clear pending presents cleanly first.

### 5.9 GPU Timing (`VkQueryPool`, Milestone 1) & Multi-Pass (`240 FPS` / `Unlocked`, Milestone 2)
1. **GPU timing & backpressure (Milestone 1):**
   - *(Design call)* Include `VkQueryPool` (`VK_QUERY_TYPE_TIMESTAMP`) in Milestone 1 whenever `vulkan_device->GetProperties().limits.timestampComputeAndGraphics` is true and queue `timestampValidBits > 0`.
   - Stamp `vkCmdWriteTimestamp` around real tick execution (`BeforeRealExecute` / `AfterRealExecute`), start-save, and each predicted pass; harvest completed queries via non-blocking `vkGetQueryPoolResults`, scaled by `timestampPeriod` ns/tick, into `gpu_time.h` `Ledger` and `budget_guard.h` `BudgetGuard` (`OnSceneEnter()`, fight-only observations, cold-start guard, exponential multi-pass backoff).
   - On any Vulkan driver lacking GPU timestamp support (`timestampValidBits == 0`), fall back to `pacing.h`'s `LateWindow` standdown + fence completion check so overloaded scales still never stall the 60 Hz simulation loop.
   - In Milestone 1, `AllowedExtraPasses` is capped at `1` (`120 FPS` max) even if the user selected `240` or `Unlocked`.
2. **Multi-pass parity (Milestone 2):**
   - Lift the Milestone 1 single-pass cap so `k240` (`extra = 1..3`, `t = 0.25, 0.50, 0.75`) and `kUnlocked` (`extra = 1..3` adaptive) run per-slot submissions with `pass_fence_[0..2]` and `pred_output_images_[0..2]`, paced across the 16.67 ms interval by `pacing.h`.

---

## 6. Verification Plan

1. **Automated Host & Unit Tests (Windows + Linux):**
   - `unlocked_host_test.cpp` passes on both Windows (`run_unlocked_test.bat`) and Linux (`posix_sdk_manifest.txt`, `clang++-23`), including any new pure Vulkan layout/rewind helper tests.
   - `unit_tests "[gpu]"` passes on both Windows and Linux.
2. **Vulkan Validation Layers (`VK_LAYER_KHRONOS_validation`):**
   - Run DOA4 under Windows `--gpu=vulkan` with validation layers enabled through menus -> Sparring (Crash Club & Bio Lab) at 1x and 3x, FXAA off and FXAA Extreme, pause/unpause, stage change, and exit: **0 validation errors**, clean exit line.
3. **Visual & Behavioral Verification:**
   - **60 FPS regression check:** `unlocked: rate=60 hooks 0 allocations 0`.
   - **Milestone 1 (120 FPS):** Smooth 120 FPS in Sparring/Versus/Online fights at 1x and 3x (no skinning seams, no shadow lag, no HUD flicker, no pause flicker, no round-start texture misses, clean standdown in menus/pause/KO slow-mo/replays).
   - **Milestone 2 (240 FPS & Unlocked):** Adaptive pass count scales smoothly on light vs heavy stages (`Crash Club x3`), zero stalls or drops, clean `BudgetGuard` backoff/recovery.
   - **Native Linux verification:** Full Linux build (`clang++-23`), POSIX host tests, `[gpu]` unit tests, and Linux Vulkan smoke/runtime verification.

---

## 7. Left to the Builder

- Internal class/struct breakdown inside `src/gpu/xenos/vulkan/unlocked_frames.cpp` and friend/accessor naming on `VulkanCommandProcessor`, `VulkanRenderTargetCache`, and `VulkanTextureCache`.
- Exact staging memory allocation helper (VMA vs direct `vkAllocateMemory` matching the rest of `src/gpu/xenos/vulkan/`).
- Exact descriptor pool chunk sizes for cached patched `kDescriptorSetConstants` sets and swap-tail descriptors.
- Concrete diagnostic log format (while preserving the `unlocked: rate=...` startup/exit contract).
