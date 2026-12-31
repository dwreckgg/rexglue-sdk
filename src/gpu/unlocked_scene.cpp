// Unlocked frame rate, Stage 1: the platform-neutral part (include/rex/gpu/unlocked/scene.h; rulings V33 D-M8,
// V35 Q7). Compiled into rexgpu.dll so one instance of the atomics is shared across exe, rexapp, and rexgpu-xenos-*.

#include <rex/gpu/unlocked/scene.h>

#include <cstdlib>
#include <cstring>

#include <rex/chrono.h>

namespace rex::gpu::unlocked {

std::atomic<uint64_t> g_hooks{0};
std::atomic<uint64_t> g_allocations{0};

namespace {

std::atomic<uint64_t> g_scene{kSceneWordDefault};

// The DOA4_UF_DIR value, copied once (no allocation on the hot path): "" when unset, empty, or longer than the buffer.
struct InstrumentLatch {
  bool on = false;
  char dir[1024] = {};
};

const InstrumentLatch& Latch() {
  static const InstrumentLatch latch = [] {
    InstrumentLatch l;
#if defined(_WIN32)
    char* dir_buf = nullptr;
    size_t dir_len = 0;
    if (_dupenv_s(&dir_buf, &dir_len, "DOA4_UF_DIR") == 0 && dir_buf != nullptr) {
      const size_t len = std::strlen(dir_buf);
      if (len > 0 && len < sizeof(l.dir)) {
        std::memcpy(l.dir, dir_buf, len + 1);
        l.on = true;
      }
      std::free(dir_buf);
    }
#else
    const char* dir = std::getenv("DOA4_UF_DIR");
    if (dir && dir[0] && std::strlen(dir) < sizeof(l.dir)) {
      std::memcpy(l.dir, dir, std::strlen(dir) + 1);
      l.on = true;
    }
#endif
    return l;
  }();
  return latch;
}

std::atomic<int64_t> g_vblank{0};  // GPU vsync thread writes, GPU command thread reads
WaitStamp g_pending;               // GPU command thread only
int64_t g_wait_enter = 0;          // GPU command thread only: the current packet's first unmet check, 0 none
uint32_t g_swaps = 0;              // GPU command thread only
WaitSink g_sink = nullptr;         // set by the D3D12 dev unit on the GPU command thread

}  // namespace

// Task 4 Step 10 fix round 1 (review A I1, V70): relaxed order kept. The word is self-contained (no other memory is
// published through it), and the CAS and the fetch_and are read-modify-writes on the one atomic, so they see every
// earlier write of it in its modification order whatever the ordering: a false's bit cannot be lost between them.
void SetSceneAllows(bool allows, uint32_t game_frame) {
  uint64_t old = g_scene.load(std::memory_order_relaxed);
  while (!g_scene.compare_exchange_weak(old, SceneWrite(old, allows, game_frame), std::memory_order_relaxed)) {
  }
}

void MarkSceneDiscontinuity() { g_scene.fetch_or(kSceneFalseSeen, std::memory_order_relaxed); }

uint64_t ReadScene() { return g_scene.fetch_and(~kSceneFalseSeen, std::memory_order_relaxed); }

bool Instrumented() { return Latch().on; }

const char* InstrumentDir() { return Latch().dir; }

int64_t StampNow() { return int64_t(rex::Clock::GetHostTickCount()); }

int64_t StampFrequency() { return int64_t(rex::Clock::GetHostTickFrequency()); }

void StoreVblankStamp() {
  g_hooks.fetch_add(1, std::memory_order_relaxed);
  g_vblank.store(StampNow(), std::memory_order_relaxed);
}

int64_t LastVblankStamp() { return g_vblank.load(std::memory_order_relaxed); }

void NoteWaitEnter() {
  g_hooks.fetch_add(1, std::memory_order_relaxed);
  if (!g_wait_enter) g_wait_enter = StampNow();
}

void NoteWake(bool early) {
  g_hooks.fetch_add(1, std::memory_order_relaxed);
  if (!g_wait_enter) return;  // the packet's condition held at its first check: no wait
  const int64_t wake = StampNow();
  g_pending.valid = true;
  g_pending.enter = g_wait_enter;
  g_pending.wake = wake;
  g_pending.vblank = g_vblank.load(std::memory_order_relaxed);  // the newest vblank, read right after the wake
  g_pending.early = early;
  g_wait_enter = 0;
}

uint32_t NoteSwapEntry() { return g_swaps++; }

uint32_t SwapsEntered() { return g_swaps; }

void ClaimWait(bool presented_early) {
  g_hooks.fetch_add(1, std::memory_order_relaxed);
  if (!g_pending.valid) return;
  // Early: this packet's IssueSwap (number SwapsEntered() - 1) ran inside the wait; late: the IssueSwap this packet
  // makes next is number SwapsEntered().
  const uint32_t swap = presented_early && g_swaps ? g_swaps - 1 : g_swaps;
  if (g_sink) g_sink(swap, g_pending);
  g_pending = WaitStamp{};
}

void SetWaitSink(WaitSink sink) { g_sink = sink; }

namespace {
std::atomic<ShutdownWriter> g_shutdown_writer{nullptr};  // set by the GPU command thread (Start), run by the UI thread
std::atomic<bool> g_shutdown_requested{false};
}  // namespace

void SetShutdownWriter(ShutdownWriter writer) { g_shutdown_writer.store(writer, std::memory_order_release); }

void NoteShutdownStarting() {
  g_shutdown_requested.store(true, std::memory_order_release);
  if (ShutdownWriter writer = g_shutdown_writer.load(std::memory_order_acquire)) writer();
}

bool ShutdownRequested() { return g_shutdown_requested.load(std::memory_order_acquire); }

namespace {
std::atomic<uint64_t> g_presented_count{0};
std::atomic<int32_t> g_active_rate{60};
std::atomic<bool> g_stood_down{false};
}  // namespace

uint64_t PresentedCount() { return g_presented_count.load(std::memory_order_relaxed); }

void AddPresentedCount(uint64_t delta) { g_presented_count.fetch_add(delta, std::memory_order_relaxed); }

int32_t ActiveRate() { return g_active_rate.load(std::memory_order_relaxed); }

void SetActiveRate(int32_t rate) {
  g_active_rate.store(rate, std::memory_order_relaxed);
  if (rate == 60) {
    g_stood_down.store(false, std::memory_order_relaxed);
  }
}

bool StoodDown() { return g_stood_down.load(std::memory_order_relaxed); }

void SetStoodDown(bool stood_down) { g_stood_down.store(stood_down, std::memory_order_relaxed); }

}  // namespace rex::gpu::unlocked
