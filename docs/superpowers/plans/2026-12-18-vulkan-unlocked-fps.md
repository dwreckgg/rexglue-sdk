# Vulkan Unlocked Frame Rate (120 / 240 / Unlocked) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the D3D12 Batch-4 unlocked frame rate engine (`120 FPS`, `240 FPS`, `Unlocked`) to the Vulkan backend (`rexgpu-xenos-vulkan`) for full Linux/Windows parity, shipping rock-solid 120 FPS in Milestone 1 (Tasks 1–6) and multi-pass 240 FPS / Unlocked parity in Milestone 2 (Task 7).

**Architecture:** Reuse all 10 platform-neutral `include/rex/gpu/unlocked/*.h` headers unchanged (with minimal additive pure helpers) and implement `src/gpu/xenos/vulkan/unlocked_frames.{h,cpp}` mirroring `src/gpu/xenos/d3d12/unlocked_frames.h`. Capture `DeferredCommandBuffer` streams and vertex float constant UBO snapshots per 60 Hz tick, replay them with patched dynamic-UBO descriptor sets and staging-`VkImage`/buffer state save-and-restore, execute the apply-gamma/FXAA swap tail into unit-owned `pred_output_images_[slot]`, and present via `Presenter::RefreshPredictedGuestOutput` paced on `rex::platform::Wait` inside `VulkanCommandProcessor::WaitForRegisterWake`.

**Tech Stack:** C++20, Vulkan 1.1+ (`VkCommandBuffer`, `VkFence`, `VkQueryPool`, `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC`), ReXGlue SDK (`rexgpu`, `rexgpu-xenos-vulkan`), Catch2 v3, LLVM Clang 23 (Windows & Linux Ubuntu 24.04).

**Spec:** `docs/superpowers/specs/2026-12-18-vulkan-unlocked-fps-design.md`

## Global Constraints

- Zero overhead at 60 FPS: when `gpu.unlocked_frame_rate == 60`, zero hook bodies run and zero unit allocations occur (`unlocked: rate=60 hooks 0 allocations 0`).
- All 10 headers under `include/rex/gpu/unlocked/` remain free of Vulkan/Win32 headers and pass both Windows (`run_unlocked_test.bat`) and Linux (`posix_sdk_manifest.txt`) host tests.
- `VulkanSharedMemory::upload_hoisting_` is disabled when `unlocked::Enabled()` is true (unchanged at 60 FPS).
- `VulkanPresenter::SupportsGuestThreadPaint()` remains `false` (no guest-thread WSI present on X11/Wayland).
- `VulkanPresenter::GuestOutputImage::Initialize()` adds `VK_IMAGE_USAGE_TRANSFER_DST_BIT` only when `unlocked::ActiveRate() != 60` (60 FPS flags byte-for-byte unchanged).
- All predicted-pass and predicted-present submissions run on `QueueFamilyGraphicsCompute` queue `0` (same queue as `VulkanPresenter::DriverRefreshGuestOutput`'s tracker fence).
- Render targets are saved/restored at end-of-tick only (never in `TakeStartSave`), using matching-format/sample-count staging `VkImage`s + `vkCmdCopyImage`.
- Zero `VK_LAYER_KHRONOS_validation` errors across 1x–5x scaling, FXAA/gamma swap, both `kHostRenderTargets` and `kPixelShaderInterlock`, pause/unpause, stage changes, and shutdown.
- No game-side (`doa4-recomp`) edits required.

## Review Focus

1. **Newly created textures mid-round (`UNDEFINED` / `TRANSFER_DST_OPTIMAL`)** — must skip start-save rewind (`VkTexNeedsStartRewind`) instead of falsely standing down with `start_save_missing_texture` (pinned in Task 1 & Task 5).
2. **Strict `minUniformBufferOffsetAlignment` + fixed `kMaxFloatConstantsSize` (4096 B) UBO range** — patched UBO offsets must be aligned up and leave at least `4096` bytes before buffer end on drivers with 256 B alignment (pinned in Task 1 & Task 4).
3. **Guest output resize / extent mismatch while a predicted frame is queued** — pending presents with mismatched width/height/format must be dropped cleanly and `pred_output_images_` recreated only after awaiting `pass_fence_` (pinned in Task 6).
4. **Rollback `DrainGpu`, discarded resim ticks, or `NoteCacheClear` while streams/passes are held** — must await in-flight `pass_fence_`s, clear pending presents, and stand down cleanly without dangling `VkImage`/`VkBuffer`/`VkDescriptorSet` references (pinned in Task 5).
5. **Vulkan drivers without GPU timestamps (`timestampComputeAndGraphics == VK_FALSE` or `timestampValidBits == 0`)** — must fall back to `pacing.h`'s `LateWindow` + fence check so overloaded scales never stall 60 Hz (pinned in Task 1 & Task 6).

---

## File Structure

| Action | File | Responsibility |
|---|---|---|
| Modify | `include/rex/gpu/unlocked/pass_rules.h` | Pure Vulkan-agnostic helpers: `VkTexNeedsStartRewind`, `AlignUpU64`, `UboSliceFits`, `ClampExtraPasses` |
| Modify | `tests/host/unlocked_host_test.cpp` | Unit tests for the new pure helpers + no-timestamp `LateWindow` fallback checks |
| Modify | `src/gpu/xenos/vulkan/deferred_command_buffer.h` | Read-only stream cursor/slice accessors (`StreamSize`, `StreamData`, `SegmentCopies`) and replay callback interface |
| Modify | `src/gpu/xenos/vulkan/deferred_command_buffer.cpp` | Replay execution helper supporting constants-set rewrite and query/readback filtering |
| Modify | `src/gpu/xenos/host/vulkan/vulkan_presenter.cpp` | Add `VK_IMAGE_USAGE_TRANSFER_DST_BIT` in `GuestOutputImage::Initialize()` when `unlocked::ActiveRate() != 60` |
| Create | `src/gpu/xenos/vulkan/unlocked_frames.h` | Hook API for Vulkan backend (mirrors `d3d12/unlocked_frames.h`) |
| Create | `src/gpu/xenos/vulkan/unlocked_frames.cpp` | Vulkan unlocked frame engine (capture, UBO patching, save/restore, swap tail, pacing, `VkQueryPool`, multi-pass) |
| Modify | `src/gpu/xenos/CMakeLists.txt` | Add `vulkan/unlocked_frames.cpp` to `REXGPU_XENOS_VULKAN_SOURCES` |
| Modify | `src/gpu/xenos/vulkan/command_processor.h` & `.cpp` | Hook call sites (`Start`, `AtExit`, `IssueSwap`, `WaitForRegisterWake`, `BeginSubmission`, `CheckSubmissionFenceAndDeviceLoss`, `EndSubmission`, `IssueDraw`, `UpdateBindings`, `EvictOldReadbackBuffers`, `DrainGpu`) |
| Modify | `src/gpu/xenos/vulkan/shared_memory.cpp` | Disable `upload_hoisting_` when `unlocked::Enabled()` |
| Modify | `src/gpu/xenos/vulkan/render_target_cache.h` & `.cpp` | Notify `unlocked::NoteRange` on resolves and expose touched RT image/layout/EDRAM state to `unlocked_frames` |
| Modify | `src/gpu/xenos/vulkan/texture_cache.h` & `.cpp` | Expose touched texture subresources/layouts and scaled-resolve buffer access to `unlocked_frames` |
| Create/Modify | `tests/unit/gpu/vulkan_unlocked_test.cpp` (or `direct_present_test.cpp`) | Catch2 unit tests for `DeferredCommandBuffer` cursor/slice & `GuestOutputImage` usage policy |

---

### Task 1: Platform-Neutral Vulkan Replay Helpers & Host Tests

**Files:**
- Modify: `include/rex/gpu/unlocked/pass_rules.h`
- Test: `tests/host/unlocked_host_test.cpp`

**Interfaces:**
- Consumes: `include/rex/gpu/unlocked/pass_rules.h`, `include/rex/gpu/unlocked/pacing.h`
- Produces:
  - `constexpr bool VkTexNeedsStartRewind(bool starts_undefined, bool starts_transfer_dst)` in `rex::gpu::unlocked`
  - `constexpr uint64_t AlignUpU64(uint64_t value, uint64_t alignment)` in `rex::gpu::unlocked`
  - `constexpr bool UboSliceFits(uint64_t offset, uint64_t fixed_range, uint64_t buffer_size)` in `rex::gpu::unlocked`
  - `constexpr uint32_t ClampExtraPasses(uint32_t allowed, uint32_t cap)` in `rex::gpu::unlocked`

- [ ] **Step 1: Write failing host test cases in `tests/host/unlocked_host_test.cpp`**

Add test case `vk.pass_helpers` asserting:
- `VkTexNeedsStartRewind(true, false) == false` (`VK_IMAGE_LAYOUT_UNDEFINED`)
- `VkTexNeedsStartRewind(false, true) == false` (`VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL`)
- `VkTexNeedsStartRewind(true, true) == false`
- `VkTexNeedsStartRewind(false, false) == true` (pre-existing shader-read/general texture)
- `AlignUpU64(0, 256) == 0`, `AlignUpU64(1, 256) == 256`, `AlignUpU64(256, 256) == 256`, `AlignUpU64(4096, 64) == 4096`, `AlignUpU64(17, 0) == 17`
- `UboSliceFits(0, 4096, 4096) == true`, `UboSliceFits(256, 4096, 4096) == false`, `UboSliceFits(256, 4096, 4352) == true`, `UboSliceFits(UINT64_MAX - 10, 4096, UINT64_MAX) == false` (overflow-safe)
- `ClampExtraPasses(3, 1) == 1`, `ClampExtraPasses(0, 1) == 0`, `ClampExtraPasses(2, 3) == 2`
- `LateWindow` fallback verification: when GPU timestamps are unavailable, 6 late frames in a 60-frame window trip `LateWindow` standdown cleanly.

- [ ] **Step 2: Run host test to verify it fails**

Run: `C:\Users\fsop1\doa4\sdk-vk-uf\tests\host\run_unlocked_test.bat`
Expected: Compile error (`VkTexNeedsStartRewind` not declared).

- [ ] **Step 3: Implement the four `constexpr` helpers in `include/rex/gpu/unlocked/pass_rules.h`**

Add `VkTexNeedsStartRewind`, `AlignUpU64` (guarding `alignment <= 1`), `UboSliceFits` (`offset <= buffer_size && fixed_range <= buffer_size - offset`), and `ClampExtraPasses` in `namespace rex::gpu::unlocked`.

- [ ] **Step 4: Run host tests on both Windows and Linux (WSL)**

Run (Windows): `tests\host\run_unlocked_test.bat` -> Expected: `PASSED: <N> checks, 0 failures`
Run (Linux WSL): `python3 -I tools/run_host_tests_posix.py --repo <SDK> --manifest tests/host/posix_sdk_manifest.txt --cxx clang++-23` -> Expected: `5 ran, 5 passed`.

- [ ] **Step 5: Commit**

```bash
git add include/rex/gpu/unlocked/pass_rules.h tests/host/unlocked_host_test.cpp
git commit -m "feat(gpu): add pure Vulkan unlocked-FPS alignment and rewind helpers"
```

---

### Task 2: `DeferredCommandBuffer` Stream Accessors & `GuestOutputImage` Transfer Usage

**Files:**
- Modify: `src/gpu/xenos/vulkan/deferred_command_buffer.h`
- Modify: `src/gpu/xenos/vulkan/deferred_command_buffer.cpp`
- Modify: `src/gpu/xenos/host/vulkan/vulkan_presenter.cpp:906-930`
- Modify: `tests/unit/gpu/direct_present_test.cpp` (or add `tests/unit/gpu/vulkan_unlocked_test.cpp` to `tests/unit/CMakeLists.txt`)

**Interfaces:**
- Consumes: `rex::gpu::unlocked::ActiveRate()` (`include/rex/gpu/unlocked/scene.h`)
- Produces:
  - `DeferredCommandBuffer::StreamSize() const -> size_t` (element count in `command_stream_`)
  - `DeferredCommandBuffer::StreamData() const -> const uintmax_t*`
  - `DeferredCommandBuffer::SegmentCopies() const -> const std::vector<SegmentCopy>&`
  - `struct DeferredCommandBuffer::ReplayHooks`:
    - `VkDescriptorSet (*rewrite_constants_set)(void* user, size_t cmd_elem_offset, VkDescriptorSet orig_set, u32* dynamic_offsets, u32 dynamic_offset_count)`
    - `bool (*skip_copy_buffer)(void* user, VkBuffer dst_buffer)`
    - `void* user = nullptr`
  - `static void DeferredCommandBuffer::ExecuteSlice(const VulkanCommandProcessor& cp, VkCommandBuffer command_buffer, const uintmax_t* stream_data, size_t stream_size, const std::vector<SegmentCopy>& segment_copies, const ReplayHooks* hooks)`
  - `GuestOutputImage::Initialize()` sets `VK_IMAGE_USAGE_TRANSFER_DST_BIT` iff `rex::gpu::unlocked::ActiveRate() != 60`.

- [ ] **Step 1: Write failing Catch2 unit test**

Add a Catch2 test `[gpu][vulkan_unlocked]` verifying:
- `DeferredCommandBuffer` records commands (`CmdVkBindPipeline`, `CmdVkBindDescriptorSets`, `CmdVkDraw`, `CmdVkBeginQuery`, `CmdVkEndQuery`, `CmdVkResetQueryPool`, `CmdVkCopyQueryPoolResults`), exposes non-zero `StreamSize()` and `StreamData()`, and resets `StreamSize() == 0` on `Reset()`.
- Verify `GuestOutputImage` usage helper (a small pure function `VulkanGuestOutputImageUsage(int32_t active_rate)`) returns flags without `VK_IMAGE_USAGE_TRANSFER_DST_BIT` at `60` and with `VK_IMAGE_USAGE_TRANSFER_DST_BIT` at `120`, `240`, `0`.

- [ ] **Step 2: Run `unit_tests "[vulkan_unlocked]"` to verify it fails**

Run: `unit_tests.exe "[vulkan_unlocked]"`
Expected: Compile error (new accessors / `VulkanGuestOutputImageUsage` missing).

- [ ] **Step 3: Implement `DeferredCommandBuffer` accessors + `ExecuteSlice` and `GuestOutputImage` usage update**

- In `deferred_command_buffer.h/.cpp`:
  - Factor `Execute(VkCommandBuffer)` to call `ExecuteSlice(*this's cp, command_buffer, command_stream_.Data(), command_stream_.Size(), segment_copies_, nullptr)`.
  - When `hooks != nullptr`:
    - Skip `kVkBeginQuery`, `kVkEndQuery`, `kVkCopyQueryPoolResults`, `kVkResetQueryPool`.
    - On `kVkCopyBuffer`, skip if `hooks->skip_copy_buffer && hooks->skip_copy_buffer(hooks->user, args.dst_buffer)`.
    - On `kVkBindDescriptorSets` with `args.first_set == SPIRVShaderTranslator::kDescriptorSetConstants && args.descriptor_set_count >= 1 && hooks->rewrite_constants_set`: copy `descriptor_sets` and `dynamic_offsets` to small stack arrays, call `hooks->rewrite_constants_set(...)` to substitute `sets[0]` and patch `dynamic_offsets[kConstantBufferFloatVertex]`, and emit `vkCmdBindDescriptorSets`.
- In `vulkan_presenter.cpp`:
  - Include `<rex/gpu/unlocked/scene.h>` and set `image_create_info.usage = VulkanGuestOutputImageUsage(unlocked::ActiveRate())` (adding `VK_IMAGE_USAGE_TRANSFER_DST_BIT` only when `active_rate != 60`).

- [ ] **Step 4: Build & run Catch2 unit tests on Windows and Linux (WSL)**

Run (Windows): `unit_tests.exe "[gpu]"` -> Expected: All tests passed.
Run (Linux WSL): `unit_tests "[gpu]"` -> Expected: All tests passed.

- [ ] **Step 5: Commit**

```bash
git add src/gpu/xenos/vulkan/deferred_command_buffer.h src/gpu/xenos/vulkan/deferred_command_buffer.cpp src/gpu/xenos/host/vulkan/vulkan_presenter.cpp tests/unit/
git commit -m "feat(vulkan): expose DeferredCommandBuffer replay slice and guest output transfer dst"
```

---

### Task 3: `vulkan/unlocked_frames.{h,cpp}` Skeleton, Backend Hook Wiring & 60 FPS Zero-Cost Contract

**Files:**
- Create: `src/gpu/xenos/vulkan/unlocked_frames.h`
- Create: `src/gpu/xenos/vulkan/unlocked_frames.cpp`
- Modify: `src/gpu/xenos/CMakeLists.txt`
- Modify: `src/gpu/xenos/vulkan/command_processor.h`
- Modify: `src/gpu/xenos/vulkan/command_processor.cpp`
- Modify: `src/gpu/xenos/vulkan/shared_memory.cpp:44-48`
- Modify: `src/gpu/xenos/vulkan/render_target_cache.h` & `.cpp`
- Modify: `src/gpu/xenos/vulkan/texture_cache.h` & `.cpp`

**Interfaces:**
- Consumes: `include/rex/gpu/unlocked/*.h`, `DeferredCommandBuffer` accessors from Task 2
- Produces: Complete `rex::gpu::vulkan::unlocked` namespace API in `src/gpu/xenos/vulkan/unlocked_frames.h`:
  - `bool Enabled()`
  - `void Start(VulkanCommandProcessor& cp)`
  - `void AtExit(VulkanCommandProcessor& cp)`
  - `void OnSwapEntry(VulkanCommandProcessor& cp)`
  - `void MarkSwapTail(const DeferredCommandBuffer& list)`
  - `struct SwapInputs { VkImage swap_image; VkImageView swap_view; VkImageLayout swap_layout; u32 width; u32 height; bool use_fxaa; bool fxaa_extreme; bool use_pwl_gamma_ramp; bool swap_source_requires_compute_rb_swap; u32 gamma_ramp_frame_index; VkDescriptorSet gamma_ramp_set; VkDescriptorSet swap_source_set; u32 swap_guest_address; u32 swap_guest_size; u32 display_aspect_ratio_x; u32 display_aspect_ratio_y; }`
  - `void NoteSwapInputs(const SwapInputs& inputs)`
  - `void NoteCacheClear(bool cache_clear_requested)`
  - `void AfterRefresh(VulkanCommandProcessor& cp, gpu::Presenter* presenter, bool refreshed)`
  - `PassResult MakePredicted(const Context& ctx, float t)`
  - `bool HasPendingPresents()`
  - `void WaitForRegisterWake(VulkanCommandProcessor& cp, std::chrono::milliseconds timeout)`
  - `void OnBeginSubmission(VulkanCommandProcessor& cp)`
  - `bool HoldReclaim()`, `bool ForceRelease()`, `u64 ReclaimFrame(u64 frame_completed)`, `bool SkipFrameReclaim(u64 frame_completed)`
  - `void OnEndSubmission(const DeferredCommandBuffer& list, bool is_swap)`
  - `void BeforeRealExecute(VulkanCommandProcessor& cp, VkCommandBuffer cmd, bool is_swap)`, `void AfterRealExecute(VulkanCommandProcessor& cp, VkCommandBuffer cmd)`
  - `void OnDraw(VulkanCommandProcessor& cp, const VulkanShader* vs, const VulkanShader* ps, xenos::PrimitiveType prim, u32 index_count)`
  - `void RecordVertexConstants(VkBuffer buffer, VkDeviceSize offset, const u8* data, size_t size, const std::array<VkBuffer, 5>& key_buffers)`
  - `void NoteRange(u32 address, u32 length, bool scaled)`, `void NoteMemexportRanges(const std::vector<draw_state::MemExportRange>& ranges)`
  - `void NoteRenderTargetUsed(VkImage image, VkFormat format, VkExtent2D extent, VkSampleCountFlagBits samples, VkImageAspectFlags aspect, VkImageLayout start_layout, VkImageLayout end_layout, bool covered_cleared_first, u32 owned_min_row, u32 owned_max_row)`
  - `void NoteEDRAMModified()`
  - `void NoteTextureUploaded(VkImage image, VkFormat format, VkExtent3D extent, u32 mip_level, u32 array_layer, VkImageAspectFlags aspect, VkImageLayout start_layout, VkImageLayout end_layout)`
  - `void NoteReadbackReleased(VkBuffer buffer)`, `void NoteDescriptorPoolReset()`, `void OnDrainGpu(VulkanCommandProcessor& cp)`

- [ ] **Step 1: Create `src/gpu/xenos/vulkan/unlocked_frames.h` and `unlocked_frames.cpp` skeleton**

Implement `Start(cp)` latching `gpu.unlocked_frame_rate` via `neutral::ParseRate`, setting `neutral::SetActiveRate(rate_num)` and `neutral::SetStoodDown(enabled)`, logging `REXGPU_INFO("unlocked: rate={}", rate_num)`, and registering `SetShutdownWriter`; implement `AtExit(cp)` logging `unlocked: rate=60 hooks <H> allocations <A>` when at 60 FPS (and pass summary when enabled). All other hooks start as clean no-ops behind `if (!Enabled()) return;`.

- [ ] **Step 2: Wire all hook call sites in Vulkan backend and `src/gpu/xenos/CMakeLists.txt`**

- Add `vulkan/unlocked_frames.cpp` to `REXGPU_XENOS_VULKAN_SOURCES`.
- Guard every hook in `VulkanCommandProcessor`, `VulkanRenderTargetCache`, and `VulkanTextureCache` with `if (unlocked::Enabled())`.
- Update `VulkanSharedMemory` constructor (`src/gpu/xenos/vulkan/shared_memory.cpp:45`): `upload_hoisting_ = !EnvEquals("DOA4_GX_HOIST", "0") && !unlocked::Enabled();`.
- Override `WaitForRegisterWake(std::chrono::milliseconds timeout)` in `VulkanCommandProcessor` calling `unlocked::WaitForRegisterWake(*this, timeout)` when `unlocked::HasPendingPresents()`, else delegating to `CommandProcessor::WaitForRegisterWake(timeout)`.

- [ ] **Step 3: Build `rexgpu-xenos-vulkan` and `unit_tests` on Windows and Linux (WSL)**

Run (Windows): `cmake --build ... --target rexgpu-xenos-vulkan unit_tests` and `unit_tests.exe "[gpu]"`
Run (Linux WSL): `cmake --build ... --target rexgpu-xenos-vulkan unit_tests` and `unit_tests "[gpu]"`
Expected: Zero compile errors, all `[gpu]` unit tests pass.

- [ ] **Step 4: Verify 60 FPS zero-cost contract on Windows `--gpu=vulkan`**

Run DOA4 briefly at `unlocked_frame_rate = 60` with `--gpu=vulkan` and check log for `unlocked: rate=60 hooks 0 allocations 0`.

- [ ] **Step 5: Commit**

```bash
git add src/gpu/xenos/CMakeLists.txt src/gpu/xenos/vulkan/
git commit -m "feat(vulkan): wire unlocked_frames hook surface and 60 FPS zero-cost contract"
```

---

### Task 4: Deferred Stream Capture, Draw Pairing, Vertex UBO Patching & Command Replay

**Files:**
- Modify: `src/gpu/xenos/vulkan/unlocked_frames.cpp`

**Interfaces:**
- Consumes: `DeferredCommandBuffer::StreamSize/StreamData/SegmentCopies/ExecuteSlice`, `pairing.h`, `predict_math.h`, `const_copies.h`, `pass_rules.h` (`GrowBufferBytes`, `AlignUpU64`, `UboSliceFits`)
- Produces: Complete `KeptTick` capture (`OnEndSubmission`, `OnDraw`, `RecordVertexConstants`, `MarkSwapTail`), draw pairing & register prediction, host-visible persistently mapped `pred_const_buf_` + cached `kDescriptorSetConstants` `VkDescriptorSet` pool, and `ReplayTickDraws(VkCommandBuffer, float t)` helper inside `unlocked_frames.cpp`.

- [ ] **Step 1: Implement per-tick stream, draw, and vertex-constant capture**

- In `OnEndSubmission(list, is_swap)`: copy `[0, end_elem)` (where `end_elem` is `swap_tail_elem_` if `is_swap` and marked, else `list.StreamSize()`) + `list.SegmentCopies()` into `current_tick_.submissions`.
- In `RecordVertexConstants(...)`: append raw vertex float bytes into `current_tick_.vconst_bytes` and record `VConstRec{buffer, offset, size, key_buffers, stream_sub_idx, stream_elem_offset}`.
- In `OnDraw(...)`: record `DrawRec` (matching D3D12's `DrawKey` from `vs`/`ps` hashes, `prim`, `index_count`, `vconst_idx`, `stream_sub_idx`, `bind_elem_offset`) and feed `pairing.h` + `predict_math.h` (camera, 4-bone skinning `c58-c65`, skinned VP `c29-c32`, shadow MVP `c12-c15`).

- [ ] **Step 2: Implement `pred_const_buf_` & cached constants `VkDescriptorSet` pool**

- Create/grow host-visible persistently mapped `pred_const_buf_` (`VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT`, size grown via `GrowBufferBytes`, honoring `minUniformBufferOffsetAlignment` via `AlignUpU64` and ensuring `UboSliceFits(offset, kMaxFloatConstantsSize, size)`).
- Cache one `VkDescriptorSet` (from a dedicated unit `VkDescriptorPool` using `VulkanCommandProcessor`'s constants `VkDescriptorSetLayout`) per unique `(key_buffers[0], pred_const_buf_, key_buffers[2], key_buffers[3], key_buffers[4])`, clearing cache cleanly if `pred_const_buf_` is reallocated or on `AtExit`.

- [ ] **Step 3: Implement `ReplayTickDraws(VkCommandBuffer, float t)`**

- For each paired draw with predicted constants, write patched float registers into `pred_const_buf_` at aligned `pred_offset`.
- Walk `current_tick_.submissions` calling `DeferredCommandBuffer::ExecuteSlice(..., &hooks)` where:
  - `rewrite_constants_set` substitutes the cached patched `VkDescriptorSet` and sets `dynamic_offsets[kConstantBufferFloatVertex] = pred_offset`.
  - `skip_copy_buffer` skips copies targeting tracked guest readback `VkBuffer`s.

- [ ] **Step 4: Build on Windows and Linux (WSL) and run tests**

Run Windows + Linux builds of `rexgpu-xenos-vulkan` and `unit_tests "[gpu]"`.
Expected: Clean build, zero warnings in `unlocked_frames.cpp`, all tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/gpu/xenos/vulkan/unlocked_frames.cpp
git commit -m "feat(vulkan): implement deferred stream capture, UBO patching, and command replay"
```

---

### Task 5: State Save/Restore (Shared Memory, Scaled Resolve, Host RTs / EDRAM, Textures & Layouts) & Reclaim Hold

**Files:**
- Modify: `src/gpu/xenos/vulkan/unlocked_frames.cpp`
- Modify: `src/gpu/xenos/vulkan/render_target_cache.cpp` (if any additional layout/band query accessors are needed)
- Modify: `src/gpu/xenos/vulkan/texture_cache.cpp` (if any additional subresource/layout query accessors are needed)

**Interfaces:**
- Consumes: `pass_rules.h` (`PlanScaledCopies`, `GrowBufferBytes`, `VkTexNeedsStartRewind`, `OwnedRtBand`, `DepthBandWorthwhile`), `reclaim.h` (`HoldMachine`, `ReclaimFrame`, `SkipFrameReclaim`)
- Produces:
  - `TakeStartSave(VulkanCommandProcessor&, VkCommandBuffer)` (shared memory + scaled resolve + textures with `VkTexNeedsStartRewind`)
  - `RecordPrePassSaveAndRewind(...)` (end-of-tick save of shared memory, scaled resolve, textures, host RTs via staging `VkImage`s / EDRAM buffer, then rewind to tick-start contents & layouts)
  - `RecordPostPassRestore(...)` (restore end-of-tick contents & exact `VkImageLayout`s + stage/access barriers)
  - Full `HoldReclaim()`, `ForceRelease()`, `ReclaimFrame()`, `SkipFrameReclaim()`, and `OnDrainGpu()` / `NoteCacheClear()` / `NoteDescriptorPoolReset()` safety handlers.

- [ ] **Step 1: Implement `TakeStartSave` for shared memory, scaled resolve, and textures**

- At tick `N` start (when previous tick was in-fight and `scene` gate active):
  - Copy predicted shared-memory ranges (`VulkanSharedMemory::GetBuffer()`) into `start_resolve_buf_`.
  - Copy predicted scaled-resolve ranges (`VulkanTextureCache::GetScaledResolveBuffer()`) using `PlanScaledCopies` into `start_scaled_buf_`.
  - Copy predicted pre-existing texture subresources (excluding textures whose start layout is `UNDEFINED` or `TRANSFER_DST_OPTIMAL` per `VkTexNeedsStartRewind`) into `start_tex_buf_`.
  - Restore all layouts/barriers back to pre-tick state.

- [ ] **Step 2: Implement end-of-tick save, pre-pass rewind, and post-pass restore**

- **Shared memory & scaled resolve:** save end-of-tick ranges to `end_resolve_buf_` / `end_scaled_buf_`, rewind from `start_*_buf_` before each pass, restore from `end_*_buf_` after final pass.
- **Host RTs (`kHostRenderTargets`):** for each touched `RenderTarget` (eliding steady-state covered-cleared-first RTs), allocate/reuse a matching-format, matching-sample-count staging `VkImage`, copy end-of-tick image (or owned row band `VkImageCopy` for single-sampled color & uncompressed depth/stencil) into staging `VkImage`, transition RT to tick-start `VkImageLayout` before replay, and copy staging `VkImage` back + transition to tick-end `VkImageLayout` after final pass.
- **EDRAM (`kPixelShaderInterlock`):** copy `edram_buffer_` to `end_edram_buf_` before pass and restore with `EDRAMBufferUsage` barrier after final pass.
- **Textures:** save end-of-tick contents for every uploaded texture subresource, rewind only those with `needs_start_rewind == true` (`VkTexNeedsStartRewind`), and restore all end-of-tick contents + exact `end_layout` after final pass.

- [ ] **Step 3: Wire `HoldMachine` reclaim guards and synchronous drain safety**

- Implement `HoldReclaim()`, `ForceRelease()`, `ReclaimFrame()`, `SkipFrameReclaim()` via `reclaim.h`.
- In `OnDrainGpu(cp)`, `NoteCacheClear(true)`, `NoteDescriptorPoolReset()`, and `AtExit(cp)`: await all unit `pass_fence_`s (`vkWaitForFences`), clear pending presents, and release held streams safely.

- [ ] **Step 4: Build on Windows and Linux (WSL)**

Run Windows + Linux builds of `rexgpu-xenos-vulkan` and `unit_tests "[gpu]"`.
Expected: Clean build, all tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/gpu/xenos/vulkan/
git commit -m "feat(vulkan): implement state save/restore, staging RT images, and reclaim hold"
```

---

### Task 6: Swap Tail, Staged Pacing (`WaitForRegisterWake`), `VkQueryPool` GPU Timing & Milestone 1 (120 FPS) Validation

**Files:**
- Modify: `src/gpu/xenos/vulkan/unlocked_frames.cpp`

**Interfaces:**
- Consumes: `pacing.h` (`LateWindow`, slot deadline schedule), `gpu_time.h` (`Ledger`), `budget_guard.h` (`BudgetGuard`), `VulkanPresenter::RefreshPredictedGuestOutput`, `rex::platform::Wait`, `SwapInputs`
- Produces: Complete **Milestone 1** (rock-solid 120 FPS across 1x–5x, FXAA/gamma, both RT paths, with `VkQueryPool` GPU timing + `BudgetGuard` + `LateWindow` fallback; `ClampExtraPasses(allowed, 1)` cap for M1).

- [ ] **Step 1: Implement `pred_output_images_[3]` & swap-tail execution**

- Lazily allocate `pred_output_images_[slot]` (`VkImage` + `VkImageView` + `VkFramebuffer` for graphics gamma pass + storage descriptor for compute gamma/FXAA pass) matching `GuestOutputImage`'s `kGuestOutputFormat` and `width x height`.
- On extent/format change, await `pass_fence_`s, clear pending presents, and recreate `pred_output_images_`.
- After `ReplayTickDraws` in the pass command buffer, execute the tick's swap tail (compute apply-gamma + optional FXAA/FXAA Extreme or graphics apply-gamma, honoring `use_pwl_gamma_ramp` and `swap_source_requires_compute_rb_swap`) targeting `pred_output_images_[slot]`, then transition `pred_output_images_[slot]` to `VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL`, run `RecordPostPassRestore`, and submit on `QueueFamilyGraphicsCompute` queue `0` with `pass_fence_[slot]`.

- [ ] **Step 2: Implement cross-platform pacing in `WaitForRegisterWake` & `RefreshPredictedGuestOutput` copy**

- In `WaitForRegisterWake(cp, timeout)`: loop while `HasPendingPresents()` and before `timeout` expires; sleep via `rex::platform::Wait(cp.GetRegisterWaitWakeEvent(), false, slice_ms)` until the next pending slot's target timestamp (`pacing.h`).
- At deadline, if `vkGetFenceStatus(device, slot.fence) == VK_SUCCESS` (and extent still matches), call `presenter->RefreshPredictedGuestOutput(slot.width, slot.height, slot.aspect_x, slot.aspect_y, refresher)` whose callback records `UNDEFINED -> TRANSFER_DST_OPTIMAL`, `vkCmdCopyImage(pred_output_images_[slot], ctx.GetImage())`, `TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL` (`kGuestOutputInternalStageMask`/`AccessMask`), and submits on `QueueFamilyGraphicsCompute` queue `0`. Call `neutral::AddPresentedCount(1)`.
- On `!gate` / standdown / resize mismatch, clear pending presents and call `neutral::SetStoodDown(true)`.

- [ ] **Step 3: Implement `VkQueryPool` GPU timing + `BudgetGuard` + `LateWindow` fallback (capped at 1 extra pass for M1)**

- Create `VkQueryPool` (`VK_QUERY_TYPE_TIMESTAMP`) when `limits.timestampComputeAndGraphics` and queue `timestampValidBits > 0`.
- Stamp `vkCmdWriteTimestamp` in `BeforeRealExecute` / `AfterRealExecute`, around `TakeStartSave`, and around the predicted pass; harvest completed pairs non-blockingly via `vkGetQueryPoolResults` scaled by `timestampPeriod * 1e-6` ms/tick into `gpu_time.h` `Ledger` -> `BudgetGuard` (fight-only `fight_tick_ring[16]` + `OnSceneEnter()`).
- When `timestampValidBits == 0`, gate extra passes with `pacing.h`'s `LateWindow` + `pass_fence_` completion check.
- Cap M1 extra passes via `ClampExtraPasses(allowed, 1)`.

- [ ] **Step 4: End-to-end Milestone 1 verification (Windows `--gpu=vulkan` + Validation Layers + Linux build/tests)**

- Build Windows Release `dead_or_alive_4` + `rexgpu-xenos-vulkan.dll` and run DOA4 with `--gpu=vulkan` and `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` at `unlocked_frame_rate = 120`:
  - Menus -> Sparring (Crash Club & Bio Lab) at 1x and 3x, FXAA off and FXAA Extreme, pause/unpause, stage change, clean exit.
  - Verify: **0 Vulkan validation errors**, smooth 120 FPS readout (`FPS 60 (120)`), `start_save_missing_texture == 0`, clean standdown in menus/pause, and `unlocked_frame_rate = 60` still logs `hooks 0 allocations 0`.
- Build Linux (`clang++-23`, WSL Ubuntu 24.04) and run `posix_sdk_manifest.txt` + Linux `unit_tests "[gpu]"`.

- [ ] **Step 5: Commit Milestone 1**

```bash
git add src/gpu/xenos/vulkan/
git commit -m "feat(vulkan): complete Milestone 1 (120 FPS unlocked frame rate with VkQueryPool BudgetGuard)"
```

---

### Task 7: Milestone 2 — Multi-Pass `240 FPS` & `Unlocked` Parity

**Files:**
- Modify: `src/gpu/xenos/vulkan/unlocked_frames.cpp`

**Interfaces:**
- Consumes: `BudgetGuard::AllowedExtraPasses(target_extra)`, `BudgetGuard::NoteSubmittedExtra(extra)`, `pacing.h` multi-slot schedule, `pred_output_images_[0..2]`, `pass_fence_[0..2]`
- Produces: Full `120 FPS` / `240 FPS` / `Unlocked` parity on Vulkan.

- [ ] **Step 1: Lift Milestone 1 cap and implement per-slot multi-pass loop (`extra = 1..3`)**

- Replace `ClampExtraPasses(allowed, 1)` with `ClampExtraPasses(allowed, 3)` (keeping `1` only when `VkQueryPool` timestamps are unavailable on a driver).
- For `extra` in `1..3`, compute fractions `t_k = (k + 1) / float(extra + 1)` (`0.5` for 1; `0.333, 0.667` for 2; `0.25, 0.50, 0.75` for 3):
  - Pass `0`: end-of-tick save + rewind + `ReplayTickDraws(t_0)` + swap tail into `pred_output_images_[0]` (submitted with `pass_fence_[0]`).
  - Pass `k` (`k > 0`): rewind from `start_*` + `ReplayTickDraws(t_k)` + swap tail into `pred_output_images_[k]` (submitted with `pass_fence_[k]`).
  - Final pass (`k == extra - 1`): appends `RecordPostPassRestore` + timestamp end before signaling `pass_fence_[extra - 1]`.
- Queue all `extra` slots into `pending_presents_` with `pacing.h` deadlines, and pass `extra` to `BudgetGuard::NoteSubmittedExtra(extra)` and `pass_extra_ring[swap & 15u]`.

- [ ] **Step 2: End-to-end Milestone 2 verification (Windows `--gpu=vulkan` + Validation Layers + Linux)**

- Run DOA4 under Windows `--gpu=vulkan` with `VK_LAYER_KHRONOS_validation` at `unlocked_frame_rate = 240` and `unlocked_frame_rate = 0` (`Unlocked`):
  - Light stage (1x) reaches `FPS 60 (180..240)`; heavy stage (Crash Club x3) adapts smoothly via `BudgetGuard` with zero stalls/drops and 0 validation errors.
  - Pause/unpause, stage switches, and `unlocked_frame_rate = 120` remain rock-solid.
- Run full Linux build (`clang++-23`, WSL Ubuntu 24.04), `posix_sdk_manifest.txt`, Windows `run_unlocked_test.bat`, and Windows + Linux `unit_tests "[gpu]"`.

- [ ] **Step 3: Commit Milestone 2**

```bash
git add src/gpu/xenos/vulkan/
git commit -m "feat(vulkan): enable Milestone 2 multi-pass 240 FPS and Unlocked parity"
```
