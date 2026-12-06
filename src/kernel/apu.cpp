#include "kernel/apu.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>

#include <rex/platform/perf.h>
#include <rex/logging/log_category.h>
#include <rex/apu/audio_driver.h>
#include <rex/kernel/title_runtime.h>
#include <rex/kernel/types/status.h>
#include <rex/kernel/function_dispatcher.h>
#include <rex/kernel/object/object_table.h>
#include <rex/kernel/thread_registry.h>
#include <rex/kernel/heap.h>
#include <rex/kernel/object/object.h>
#include <rex/kernel/object/kernel_thread.h>
#include <rex/netplay/audio_control.h>
#include <rex/netplay/audio_lockstep_rules.h>
#include <rex/netplay/lockstep.h>
#include <rex/platform/sync.h>
#include <rex/savestate.h>

#include "kernel/thread_wait.h"
#include "kernel/xma/decoder.h"
#include "kernel/title_state.h"

namespace rex::kernel {

namespace {

constexpr std::chrono::milliseconds kWorkerShutdownTimeout{500};
constexpr u32 kDefaultQueuedFrames = 8;

constexpr std::chrono::milliseconds kIdlePause{500};
/** The longest the worker sleeps at the lockstep gate before it looks again. */
constexpr std::chrono::milliseconds kLockstepPoll{100};

std::atomic<bool> g_lockstep{false};
/** True from the stop of the title threads until an APU starts. */
std::atomic<bool> g_lockstep_closing{false};
std::atomic<u64> g_callback_budget{0};
std::atomic<u64> g_callbacks_done{0};
/** g_callbacks_done when the lockstep was last switched. */
std::atomic<u64> g_callback_base{0};
std::atomic<u32> g_registrations{0};
thread_local bool t_audio_worker = false;

struct LockstepWait {
  std::mutex mutex;
  std::condition_variable changed;
};

LockstepWait& GetLockstepWait() {
  static LockstepWait wait;
  return wait;
}

/** Wakes every lockstep waiter. A waiter that read an old state before it sleeps sees the new. */
void WakeLockstep() {
  LockstepWait& wait = GetLockstepWait();
  { std::lock_guard lock(wait.mutex); }
  wait.changed.notify_all();
}

void CountCallback() {
  LockstepWait& wait = GetLockstepWait();
  {
    std::lock_guard lock(wait.mutex);
    ++g_callbacks_done;
  }
  wait.changed.notify_all();
}

void FadeOut(std::array<f32, rex::apu::kAudioFrameSamples>& frame) {
  constexpr u32 kSamples = rex::apu::kAudioChannelSamples;
  for (u32 channel = 0; channel < rex::apu::kAudioFrameChannels; ++channel) {
    for (u32 n = 0; n < kSamples; ++n) {
      frame[(channel * kSamples) + n] *=
          static_cast<f32>(kSamples - 1 - n) / static_cast<f32>(kSamples);
    }
  }
}

}  // namespace

bool IsAudioLockstep() {
  return g_lockstep.load(std::memory_order_acquire);
}

void CloseAudioLockstep() {
  g_lockstep_closing.store(true, std::memory_order_release);
  WakeLockstep();
}

APU::APU(TitleRuntime& runtime, rex::apu::IAudioSystem* audio)
    : runtime_(runtime),
      audio_(audio),
      queued_frames_(audio ? audio->GetSettings().max_queued_frames.Get() : kDefaultQueuedFrames) {
  for (u32 i = 0; i < kMaxClients; ++i) {
    semaphores_[i] = platform::Semaphore::Create(0, static_cast<i32>(queued_frames_));
    wait_handles_[i] = semaphores_[i].get();
  }
  shutdown_event_ = platform::Event::CreateAutoResetEvent(false);
  wait_handles_[kMaxClients] = shutdown_event_.get();
  xma_decoder_ = std::make_unique<XMADecoder>(StateOf(runtime).GetFunctionDispatcher());
  resume_event_ = platform::Event::CreateAutoResetEvent(false);
}

APU::~APU() {
  Shutdown();
}

Result<void> APU::Setup() {
  if (X_STATUS status = xma_decoder_->Setup(); status != X_STATUS_SUCCESS) {
    return Err(StatusError(status));
  }
  g_lockstep_closing.store(false, std::memory_order_release);
  worker_running_ = true;
  auto thread = std::make_unique<KernelThread>(runtime_, 128 * 1024, 0, [this]() {
    WorkerMain();
    return 0;
  });
  thread->SetName("Audio Worker");
  thread->GetSavestateRecord()->kind = 2;
  thread->GetSavestateRecord()->kind_name = rex::savestate::kNameAudioWorker;
  auto launched = runtime_.GetThreadRegistry().Launch(std::move(thread));
  if (!launched) {
    worker_running_ = false;
    return std::unexpected(launched.error());
  }
  worker_thread_ = *launched;
  return Ok();
}

bool APU::WaitForLockstepBudget() {
  LockstepWait& wait = GetLockstepWait();
  while (IsAudioLockstep()) {
    if (!worker_running_) {
      return false;
    }
    if (paused_) {
      // SetPaused sets the event after paused_ and waits for the fence.
      platform::Wait(shutdown_event_.get(), false);
      if (paused_) {
        pause_fence_.Signal();
        rex::savestate::WaitScope ss_wait(true);
        platform::Wait(resume_event_.get(), false);
      }
      continue;
    }
    std::unique_lock lock(wait.mutex);
    bool changed = false;
    {
      rex::savestate::WaitScope ss_wait(true);
      changed = wait.changed.wait_for(lock, kLockstepPoll, [this] {
        return !IsAudioLockstep() || g_callbacks_done < g_callback_budget || !worker_running_ ||
               paused_;
      });
    }
    if (changed && worker_running_ && !paused_) {
      return true;
    }
  }
  return true;
}

void APU::WorkerMain() {
  rex::savestate::BindHostThreadKind(2, rex::savestate::kNameAudioWorker);
  t_audio_worker = true;
  while (worker_running_) {
    if (!WaitForLockstepBudget()) {
      break;
    }
    std::pair<platform::WaitResult, size_t> result;
    {
      rex::savestate::WaitScope ss_wait(true);
      result = platform::WaitAny(wait_handles_.data(), wait_handles_.size(), true,
                                 std::chrono::milliseconds(500));
    }
    if (result.first == platform::WaitResult::kFailed) {
      REXAPU_WARN("Audio worker: WaitAny failed");
      continue;
    }

    if (result.first == platform::WaitResult::kSuccess && result.second == kMaxClients) {
      if (paused_) {
        pause_fence_.Signal();
        rex::savestate::WaitScope ss_wait(true);
        platform::Wait(resume_event_.get(), false);
      }
      continue;
    }

    bool pumped = false;
    if (result.first == platform::WaitResult::kSuccess) {
      // The lockstep may have started inside the wait. The credit is held until the budget allows.
      if (!WaitForLockstepBudget()) {
        break;
      }
      const auto index = result.second;
      u32 client_callback;
      u32 client_callback_arg;
      {
        std::lock_guard lock(mutex_);
        client_callback = clients_[index].callback;
        client_callback_arg = clients_[index].wrapped_callback_arg;
      }
      if (client_callback) {
        REX_PROFILE_SCOPE_TEXT("apu", "rex::kernel::APU->client_callback");
        u64 args[] = {client_callback_arg};
        StateOf(runtime_).GetFunctionDispatcher()->Execute(
            KernelThread::GetCallingThread()->GetThreadState(), client_callback, args,
            std::size(args));
        CountCallback();
      }
      pumped = true;
    }

    if (!worker_running_) {
      break;
    }

    if (!pumped) {
      REX_PROFILE_SCOPE_TEXT("apu", "Sleep");
      // A start of the lockstep ends the pause, the title waits for its callbacks then.
      LockstepWait& wait = GetLockstepWait();
      std::unique_lock lock(wait.mutex);
      rex::savestate::WaitScope ss_wait(true);
      wait.changed.wait_for(lock, kIdlePause, [] { return IsAudioLockstep(); });
    }
  }
  worker_running_ = false;
}

void APU::StopWorker() {
  {
    std::lock_guard pause_lock(pause_mutex_);
    if (worker_running_) {
      xma_decoder_->Shutdown();
      worker_running_ = false;
      shutdown_event_->Set();
      WakeLockstep();
    }
    paused_ = false;
    if (parked_) {
      parked_ = false;
      resume_event_->Set();
    }
  }
  if (worker_thread_) {
    {
      if (ThreadPin pin = runtime_.GetThreadRegistry().FindByHandle(worker_thread_)) {
        pin->RequestStop();
        std::array<ThreadPin, 1> threads{std::move(pin)};
        WaitForThreadsToStop(threads, kWorkerShutdownTimeout, [](const ThreadPin&) {
          REXAPU_WARN("Audio worker still running after {} ms", kWorkerShutdownTimeout.count());
        });
      }
    }
    CloseOwned(runtime_.GetObjectTable(), worker_thread_);
    worker_thread_ = 0;
  }
}

void APU::Shutdown() {
  StopWorker();
  std::lock_guard lock(mutex_);
  for (Client& client : clients_) {
    if (!client.in_use) {
      continue;
    }
    audio_->CloseStream(client.stream);
    if (client.wrapped_callback_arg) {
      StateOf(runtime_).GetAddressSpace()->SystemHeapFree(client.wrapped_callback_arg);
    }
    client = {};
  }
}

Result<u32> APU::RegisterClient(u32 callback, u32 callback_arg) {
  if (!audio_) {
    REXAPU_ERROR("the program has no audio system, a render client is refused");
    return Err<u32>(StatusError(X_STATUS_UNSUCCESSFUL));
  }
  std::lock_guard lock(mutex_);
  auto free = std::ranges::find_if(clients_, [](const Client& c) { return !c.in_use; });
  if (free == clients_.end()) {
    return Err<u32>(StatusError(X_STATUS_NO_MEMORY));
  }
  const u32 index = static_cast<u32>(free - clients_.begin());
  platform::Semaphore* semaphore = semaphores_[index].get();
  auto stream = audio_->OpenStream([semaphore] { semaphore->Release(1, nullptr); });
  if (!stream) {
    REXAPU_ERROR("the audio system refused a stream, {}", stream.error().message);
    return Err<u32>(StatusError(X_STATUS_UNSUCCESSFUL));
  }
  semaphore->Release(static_cast<i32>(queued_frames_), nullptr);
  const u32 ptr = StateOf(runtime_).GetAddressSpace()->SystemHeapAlloc(0x4);
  *StateOf(runtime_).GetAddressSpace()->TranslateVirtual<be_u32*>(ptr) = callback_arg;
  *free = {*stream, callback, callback_arg, ptr, true};
  g_registrations.fetch_add(1, std::memory_order_release);
  return index;
}

void APU::UnregisterClient(u32 index) {
  REX_PROFILE_SCOPE("apu");
  std::lock_guard lock(mutex_);
  if (index >= kMaxClients || !clients_[index].in_use) {
    return;
  }
  audio_->CloseStream(clients_[index].stream);
  StateOf(runtime_).GetAddressSpace()->SystemHeapFree(clients_[index].wrapped_callback_arg);
  clients_[index] = {};
  platform::Semaphore* semaphore = semaphores_[index].get();
  while (platform::Wait(semaphore, false, std::chrono::milliseconds(0)) ==
         platform::WaitResult::kSuccess) {}
}

void APU::SubmitFrame(u32 index, u32 samples_ptr) {
  REX_PROFILE_SCOPE("apu");
  std::lock_guard lock(mutex_);
  if (index >= kMaxClients || !clients_[index].in_use) {
    return;
  }
  Client& client = clients_[index];
  const bool silenced = silenced_.load(std::memory_order_acquire);
  std::array<f32, rex::apu::kAudioFrameSamples> frame{};
  if (!silenced || !client.faded) {
    const auto* samples =
        StateOf(runtime_).GetAddressSpace()->TranslateVirtual<const be_f32*>(samples_ptr);
    for (size_t i = 0; i < frame.size(); ++i) {
      frame[i] = samples[i];
    }
    if (silenced) {
      FadeOut(frame);
      client.faded = true;
    }
  }
  if (auto submitted = audio_->Submit(client.stream, frame); !submitted && !client.refused_logged) {
    client.refused_logged = true;
    REXAPU_WARN("the audio system refused a frame for client {}, {}", index,
                submitted.error().message);
  }
}

void APU::Silence() {
  silenced_.store(true, std::memory_order_release);
}

u32 APU::GetOutputChannels() const {
  return audio_ ? audio_->GetOutputChannels() : 2;
}

void APU::SetPaused(bool paused) {
  std::lock_guard pause_lock(pause_mutex_);
  if (paused_ == paused) {
    return;
  }
  paused_ = paused;
  if (paused) {
    if (worker_running_) {
      shutdown_event_->Set();
      WakeLockstep();
      pause_fence_.Wait();
      parked_ = true;
    }
    xma_decoder_->Pause();
  } else {
    if (parked_) {
      parked_ = false;
      resume_event_->Set();
    }
    xma_decoder_->Resume();
  }
}

u32 APU::CountCredits(u32 index) {
  platform::Semaphore* semaphore = semaphores_[index].get();
  u32 count = 0;
  while (platform::Wait(semaphore, false, std::chrono::milliseconds(0)) ==
         platform::WaitResult::kSuccess) {
    ++count;
  }
  if (count > 0) {
    semaphore->Release(static_cast<i32>(count), nullptr);
  }
  return count;
}

bool APU::TakeCredit(u32 index) {
  return platform::Wait(semaphores_[index].get(), false, std::chrono::milliseconds(0)) ==
         platform::WaitResult::kSuccess;
}

}  // namespace rex::kernel

extern "C" void rex_audio_lockstep(int on) {
  rex::kernel::LockstepWait& wait = rex::kernel::GetLockstepWait();
  {
    std::lock_guard lock(wait.mutex);
    const rex::u64 done = rex::kernel::g_callbacks_done.load();
    rex::kernel::g_callback_budget = done;
    rex::kernel::g_callback_base = done;
    rex::kernel::g_lockstep.store(on != 0, std::memory_order_release);
  }
  if (auto* ctrl = REX_INTERFACE(rex::netplay::IAudioTitleControl)) {
    ctrl->SetLockstepActive(on != 0);
  }
  wait.changed.notify_all();
}

extern "C" int rex_audio_advance(rex::u32 n, int timeout_ms) {
  // Before the lock, so a close never waits behind it.
  if (rex::kernel::g_lockstep_closing.load(std::memory_order_acquire)) {
    rex::kernel::g_callback_budget += n;
    return 0;
  }
  if (n > 0) {
    if (auto* ctrl = REX_INTERFACE(rex::netplay::IAudioTitleControl)) {
      ctrl->NotifyAdvanceGrant(n);
    }
  }
  rex::kernel::LockstepWait& wait = rex::kernel::GetLockstepWait();
  std::unique_lock lock(wait.mutex);
  rex::kernel::g_callback_budget += n;
  wait.changed.notify_all();
  const auto is_done = [] {
    return rex::kernel::g_callbacks_done >= rex::kernel::g_callback_budget;
  };
  wait.changed.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&is_done] {
    return rex::kernel::g_lockstep_closing.load(std::memory_order_acquire) || is_done();
  });
  return !rex::kernel::g_lockstep_closing.load(std::memory_order_acquire) && is_done() ? 1 : 0;
}

extern "C" int rex_audio_worker_callback(rex::u64* index) {
  if (!rex::kernel::t_audio_worker || !rex::kernel::IsAudioLockstep()) {
    return 0;
  }
  *index = rex::kernel::g_callbacks_done - rex::kernel::g_callback_base;
  return 1;
}

extern "C" rex::u32 rex_audio_registrations() {
  return rex::kernel::g_registrations.load(std::memory_order_acquire);
}

extern "C" bool rex_audio_lockstep_get(rex::u64* done, rex::u64* budget, rex::u64* lock_base) {
  if (!done || !budget || !lock_base) {
    return false;
  }
  if (!rex::kernel::IsAudioLockstep() || !rex::savestate::Enabled()) {
    return false;
  }
  *done = rex::kernel::g_callbacks_done.load();
  *budget = rex::kernel::g_callback_budget.load();
  *lock_base = rex::kernel::g_callback_base.load();
  return true;
}

extern "C" bool rex_audio_lockstep_set(rex::u64 done, rex::u64 budget, rex::u64 lock_base) {
  if (!rex::audio::LockstepSetAllowed(rex::kernel::IsAudioLockstep(), rex::savestate::Enabled(),
                                      rex::kernel::g_callbacks_done.load(),
                                      rex::kernel::g_callback_budget.load())) {
    return false;
  }
  rex::kernel::g_callbacks_done = done;
  rex::kernel::g_callback_budget = budget;
  rex::kernel::g_callback_base = lock_base;
  return true;
}
