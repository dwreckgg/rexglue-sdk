/**
 * @file        gpu/xenos/d3d12/command_processor_gpu_timing.cpp
 * @brief       Lightweight D3D12 GPU timestamp and command-thread CPU timing telemetry
 */

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

#include <rex/chrono.h>
#include <rex/logging/log_category.h>
#include "gpu/xenos/d3d12/command_processor.h"
#include "gpu/xenos/d3d12/shared_memory.h"
#include "gpu/xenos/host/d3d12/d3d12_objects.h"

namespace rex::gpu::d3d12 {

namespace {

// CPU time (kernel + user) of a thread in 100 ns units, 0 if unavailable.
u64 ThreadCpuTime100ns(HANDLE thread) {
  FILETIME creation, exit, kernel, user;
  if (!thread || !GetThreadTimes(thread, &creation, &exit, &kernel, &user)) {
    return 0;
  }
  return ((static_cast<u64>(kernel.dwHighDateTime) << 32) | kernel.dwLowDateTime) +
         ((static_cast<u64>(user.dwHighDateTime) << 32) | user.dwLowDateTime);
}

bool EnvGpuTimingLogRequested() {
  static const bool requested = [] {
    char* env = nullptr;
    size_t len = 0;
    if (_dupenv_s(&env, &len, "DOA4_GX") != 0 || !env || !env[0]) {
      std::free(env);
      return false;
    }
    std::string owned(env);
    std::free(env);
    std::string_view text(owned);
    size_t start = 0;
    while (start <= text.size()) {
      size_t end = text.find(',', start);
      if (end == std::string_view::npos) {
        end = text.size();
      }
      if (text.substr(start, end - start) == "timing") {
        return true;
      }
      if (end == text.size()) {
        break;
      }
      start = end + 1;
    }
    return false;
  }();
  return requested;
}

}  // namespace

void D3D12CommandProcessor::GpuTimingBeginSubmission() {
  gpu_timing_slot_ = nullptr;
  if (gpu_timing_failed_) {
    return;
  }
  if (!gpu_timing_heap_) {
    const gpu::d3d12::D3D12Provider& provider = GetD3D12Provider();
    ID3D12Device* device = provider.GetDevice();
    ID3D12CommandQueue* queue = provider.GetDirectQueue();
    if (!device || !queue) {
      gpu_timing_failed_ = true;
      return;
    }
    UINT64 frequency = 0;
    if (FAILED(queue->GetTimestampFrequency(&frequency)) || frequency == 0) {
      gpu_timing_failed_ = true;
      return;
    }
    constexpr u32 kCount = kGpuTimingSlots * kGpuTimingPerSlot;
    D3D12_QUERY_HEAP_DESC heap_desc = {};
    heap_desc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    heap_desc.Count = kCount;
    D3D12_RESOURCE_DESC buffer_desc;
    gpu::d3d12::objects::FillBufferResourceDesc(buffer_desc, kCount * sizeof(u64),
                                                D3D12_RESOURCE_FLAG_NONE);
    Microsoft::WRL::ComPtr<ID3D12QueryHeap> heap;
    Microsoft::WRL::ComPtr<ID3D12Resource> readback;
    void* mapping = nullptr;
    if (FAILED(device->CreateQueryHeap(&heap_desc, IID_PPV_ARGS(&heap))) ||
        FAILED(device->CreateCommittedResource(&gpu::d3d12::objects::kHeapPropertiesReadback,
                                               D3D12_HEAP_FLAG_NONE, &buffer_desc,
                                               D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                               IID_PPV_ARGS(&readback))) ||
        FAILED(readback->Map(0, nullptr, &mapping)) || !mapping) {
      gpu_timing_failed_ = true;
      return;
    }
    gpu_timing_heap_ = std::move(heap);
    gpu_timing_readback_ = std::move(readback);
    gpu_timing_mapping_ = reinterpret_cast<const u64*>(mapping);
    gpu_timing_frequency_ = frequency;
    gpu_timing_slots_.assign(kGpuTimingSlots, GpuTimingSlot{});
    const u64 now = Clock::GetHostTickCount();
    gpu_timing_window_start_ = now;
    gpu_timing_log_start_ = now;
    DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(),
                    &gpu_timing_gpu_thread_, THREAD_QUERY_INFORMATION, FALSE, 0);
    const u64 cpu_now = ThreadCpuTime100ns(gpu_timing_gpu_thread_);
    gpu_timing_gpu_thread_cpu_start_ = cpu_now;
    gpu_timing_log_cpu_start_ = cpu_now;
    if (shared_memory_) {
      gpu_timing_log_upload_calls_start_ = shared_memory_->GetUploadCalls();
      gpu_timing_log_upload_bytes_start_ = shared_memory_->GetUploadBytes();
      gpu_timing_log_prefetch_pages_start_ = shared_memory_->GetPrefetchPages();
    }
  }

  GpuTimingHarvest(false);

  const u32 slot_index = static_cast<u32>(submission_current_ % kGpuTimingSlots);
  GpuTimingSlot& slot = gpu_timing_slots_[slot_index];
  if (slot.pending) {
    ++gpu_timing_overflows_;
    return;
  }
  slot.submission = submission_current_;
  slot.count = 0;
  slot.pending = false;
  const u32 base_query = slot_index * kGpuTimingPerSlot;
  deferred_command_list_.D3DEndQuery(gpu_timing_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
                                     base_query);
  slot.zone[slot.count++] = static_cast<u8>(GpuZone::kSetup);
  slot.last_stream_size = deferred_command_list_.GetCommandStreamSize();
  gpu_timing_slot_ = &slot;
}

void D3D12CommandProcessor::GpuTimingZone(GpuZone zone) {
  if (!gpu_timing_slot_ || !gpu_timing_heap_) {
    return;
  }
  GpuTimingSlot& slot = *gpu_timing_slot_;
  const u8 target_zone = static_cast<u8>(zone);
  if (slot.count == 0 || slot.zone[slot.count - 1] == target_zone) {
    return;
  }
  const size_t stream_size = deferred_command_list_.GetCommandStreamSize();
  if (stream_size == slot.last_stream_size) {
    // No GPU commands were recorded since the last timestamp; just relabel the open zone.
    slot.zone[slot.count - 1] = target_zone;
    return;
  }
  // Reserve the last slot entry for the closing timestamp.
  if (slot.count + 1 >= kGpuTimingPerSlot) {
    return;
  }
  const u32 slot_index = static_cast<u32>(slot.submission % kGpuTimingSlots);
  const u32 query_index = slot_index * kGpuTimingPerSlot + slot.count;
  deferred_command_list_.D3DEndQuery(gpu_timing_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
                                     query_index);
  slot.zone[slot.count++] = target_zone;
  slot.last_stream_size = deferred_command_list_.GetCommandStreamSize();
}

void D3D12CommandProcessor::GpuTimingEndSubmission() {
  if (!gpu_timing_slot_ || !gpu_timing_heap_) {
    return;
  }
  GpuTimingSlot& slot = *gpu_timing_slot_;
  gpu_timing_slot_ = nullptr;
  const u32 slot_index = static_cast<u32>(slot.submission % kGpuTimingSlots);
  const u32 base_query = slot_index * kGpuTimingPerSlot;
  deferred_command_list_.D3DEndQuery(gpu_timing_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
                                     base_query + slot.count);
  slot.zone[slot.count++] = static_cast<u8>(GpuZone::kCount);
  deferred_command_list_.D3DResolveQueryData(gpu_timing_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
                                             base_query, slot.count, gpu_timing_readback_.Get(),
                                             static_cast<u64>(base_query) * sizeof(u64));
  slot.pending = true;
}

void D3D12CommandProcessor::GpuTimingHarvest(bool force) {
  if (!gpu_timing_heap_) {
    return;
  }
  std::vector<GpuTimingSlot*> done;
  for (GpuTimingSlot& slot : gpu_timing_slots_) {
    if (slot.pending && slot.submission <= submission_completed_) {
      done.push_back(&slot);
    }
  }
  std::sort(done.begin(), done.end(), [](const GpuTimingSlot* a, const GpuTimingSlot* b) {
    return a->submission < b->submission;
  });
  for (GpuTimingSlot* slot : done) {
    slot->pending = false;
    const u64* t = gpu_timing_mapping_ +
                   static_cast<u32>(slot->submission % kGpuTimingSlots) * kGpuTimingPerSlot;
    for (u32 i = 0; i + 1 < slot->count; ++i) {
      if (t[i + 1] > t[i]) {
        const u64 dt = t[i + 1] - t[i];
        gpu_timing_ticks_[slot->zone[i]] += dt;
        gpu_timing_log_ticks_[slot->zone[i]] += dt;
      }
    }
    if (slot->submission == gpu_timing_last_submission_ + 1 && gpu_timing_last_end_ &&
        t[0] > gpu_timing_last_end_) {
      const u64 idle_dt = t[0] - gpu_timing_last_end_;
      gpu_timing_ticks_[static_cast<size_t>(GpuZone::kCount)] += idle_dt;
      gpu_timing_log_ticks_[static_cast<size_t>(GpuZone::kCount)] += idle_dt;
    }
    gpu_timing_last_submission_ = slot->submission;
    gpu_timing_last_end_ = t[slot->count - 1];
    ++gpu_timing_window_submissions_;
    ++gpu_timing_log_submissions_;
  }

  const u64 now = Clock::GetHostTickCount();
  const u64 host_frequency = Clock::GetHostTickFrequency();
  if (!host_frequency) {
    return;
  }

  // Publish rolling 1-second snapshot for GetGpuTimingStats (overlay + benchmarks).
  if (force || now - gpu_timing_window_start_ >= host_frequency) {
    const f64 seconds = static_cast<f64>(now - gpu_timing_window_start_) /
                        static_cast<f64>(host_frequency);
    const u64 frames = gpu_timing_window_frames_;
    const f64 per_frame = frames ? 1.0 / static_cast<f64>(frames) : 0.0;
    auto ms = [&](size_t zone) {
      return static_cast<f64>(gpu_timing_ticks_[zone]) * 1000.0 /
             static_cast<f64>(gpu_timing_frequency_) * per_frame;
    };
    f64 busy = 0.0;
    for (size_t i = 0; i < static_cast<size_t>(GpuZone::kCount); ++i) {
      busy += ms(i);
    }
    const u64 gpu_thread_cpu = ThreadCpuTime100ns(gpu_timing_gpu_thread_);
    const f64 gpu_thread_ms =
        static_cast<f64>(gpu_thread_cpu -
                         std::min(gpu_thread_cpu, gpu_timing_gpu_thread_cpu_start_)) *
        1.0e-4 * per_frame;

    pace_stats::GpuTimingStats snap;
    snap.gpu_frame_ms = busy;
    snap.gpu_setup_ms = ms(static_cast<size_t>(GpuZone::kSetup));
    snap.gpu_draw_ms = ms(static_cast<size_t>(GpuZone::kDraw));
    snap.gpu_rt_ms = ms(static_cast<size_t>(GpuZone::kRenderTargets));
    snap.gpu_tex_ms = ms(static_cast<size_t>(GpuZone::kTextures));
    snap.gpu_upload_ms = ms(static_cast<size_t>(GpuZone::kUploads));
    snap.gpu_resolve_ms = ms(static_cast<size_t>(GpuZone::kResolves));
    snap.gpu_swap_ms = ms(static_cast<size_t>(GpuZone::kSwap));
    snap.gpu_idle_ms = ms(static_cast<size_t>(GpuZone::kCount));
    snap.gpu_thread_cpu_ms = gpu_thread_ms;
    snap.window_seconds = seconds;
    snap.window_frames = frames;
    snap.command_submissions = total_command_submissions_.load(std::memory_order_relaxed);
    snap.window_submissions = gpu_timing_window_submissions_;
    snap.guest_swap_count = GetSwapCount();
    if (shared_memory_) {
      snap.upload_calls = shared_memory_->GetUploadCalls();
      snap.upload_bytes = shared_memory_->GetUploadBytes();
      snap.prefetch_pages = shared_memory_->GetPrefetchPages();
    }
    snap.gpu_timestamps_valid = frames > 0 && gpu_timing_window_submissions_ > 0;

    {
      std::lock_guard<std::mutex> lock(gpu_timing_stats_mutex_);
      gpu_timing_snapshot_ = snap;
    }

    std::fill(std::begin(gpu_timing_ticks_), std::end(gpu_timing_ticks_), 0);
    gpu_timing_window_submissions_ = 0;
    gpu_timing_window_frames_ = 0;
    gpu_timing_window_start_ = now;
    gpu_timing_gpu_thread_cpu_start_ = gpu_thread_cpu;
  }

  // Optional 10-second log line when gpu.d3d12.gpu_timing or DOA4_GX=timing is enabled.
  const bool log_enabled = GetD3D12Settings().gpu_timing.Get() || EnvGpuTimingLogRequested();
  if (log_enabled && (force || now - gpu_timing_log_start_ >= host_frequency * 10)) {
    const f64 seconds =
        static_cast<f64>(now - gpu_timing_log_start_) / static_cast<f64>(host_frequency);
    const u64 frames = gpu_timing_log_frames_;
    const f64 per_frame = frames ? 1.0 / static_cast<f64>(frames) : 0.0;
    auto ms = [&](size_t zone) {
      return static_cast<f64>(gpu_timing_log_ticks_[zone]) * 1000.0 /
             static_cast<f64>(gpu_timing_frequency_) * per_frame;
    };
    f64 busy = 0.0;
    for (size_t i = 0; i < static_cast<size_t>(GpuZone::kCount); ++i) {
      busy += ms(i);
    }
    const u64 gpu_thread_cpu = ThreadCpuTime100ns(gpu_timing_gpu_thread_);
    const f64 gpu_thread_ms =
        static_cast<f64>(gpu_thread_cpu - std::min(gpu_thread_cpu, gpu_timing_log_cpu_start_)) *
        1.0e-4 * per_frame;
    const u64 upload_calls_now = shared_memory_ ? shared_memory_->GetUploadCalls() : 0;
    const u64 upload_bytes_now = shared_memory_ ? shared_memory_->GetUploadBytes() : 0;
    const u64 prefetch_pages_now = shared_memory_ ? shared_memory_->GetPrefetchPages() : 0;
    const u64 upload_calls = upload_calls_now - gpu_timing_log_upload_calls_start_;
    const u64 upload_bytes = upload_bytes_now - gpu_timing_log_upload_bytes_start_;
    const u64 prefetch_pages = prefetch_pages_now - gpu_timing_log_prefetch_pages_start_;
    REXGPU_INFO(
        "gx timing: secs={:.1f} frames={} gpu_ms_per_frame={:.3f} setup={:.3f} draw={:.3f} "
        "rt={:.3f} tex={:.3f} upload={:.3f} resolve={:.3f} swap={:.3f} idle={:.3f} "
        "submissions={} overflows={} | gpu_thread_cpu_ms_per_frame={:.3f} | "
        "upload_calls={:.1f} upload_kb={:.1f} prefetch_pages={:.1f} per frame{}",
        seconds, frames, busy, ms(static_cast<size_t>(GpuZone::kSetup)),
        ms(static_cast<size_t>(GpuZone::kDraw)), ms(static_cast<size_t>(GpuZone::kRenderTargets)),
        ms(static_cast<size_t>(GpuZone::kTextures)), ms(static_cast<size_t>(GpuZone::kUploads)),
        ms(static_cast<size_t>(GpuZone::kResolves)), ms(static_cast<size_t>(GpuZone::kSwap)),
        ms(static_cast<size_t>(GpuZone::kCount)), gpu_timing_log_submissions_, gpu_timing_overflows_,
        gpu_thread_ms, static_cast<f64>(upload_calls) * per_frame,
        static_cast<f64>(upload_bytes) / 1024.0 * per_frame,
        static_cast<f64>(prefetch_pages) * per_frame, force ? " (at shutdown)" : "");
    std::fill(std::begin(gpu_timing_log_ticks_), std::end(gpu_timing_log_ticks_), 0);
    gpu_timing_log_submissions_ = 0;
    gpu_timing_overflows_ = 0;
    gpu_timing_log_frames_ = 0;
    gpu_timing_log_start_ = now;
    gpu_timing_log_cpu_start_ = gpu_thread_cpu;
    gpu_timing_log_upload_calls_start_ = upload_calls_now;
    gpu_timing_log_upload_bytes_start_ = upload_bytes_now;
    gpu_timing_log_prefetch_pages_start_ = prefetch_pages_now;
  }
}

void D3D12CommandProcessor::GpuTimingShutdown() {
  GpuTimingHarvest(true);
  gpu_timing_failed_ = true;
  gpu_timing_slot_ = nullptr;
  gpu_timing_slots_.clear();
  gpu_timing_mapping_ = nullptr;
  gpu_timing_readback_.Reset();
  gpu_timing_heap_.Reset();
  if (gpu_timing_gpu_thread_) {
    CloseHandle(gpu_timing_gpu_thread_);
    gpu_timing_gpu_thread_ = nullptr;
  }
}

bool D3D12CommandProcessor::GetGpuTimingStats(pace_stats::GpuTimingStats* out) const {
  if (!out) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(gpu_timing_stats_mutex_);
    *out = gpu_timing_snapshot_;
  }
  // Always refresh live monotonic counters so callers see up-to-the-instant totals.
  out->command_submissions = total_command_submissions_.load(std::memory_order_relaxed);
  out->guest_swap_count = GetSwapCount();
  if (shared_memory_) {
    out->upload_calls = shared_memory_->GetUploadCalls();
    out->upload_bytes = shared_memory_->GetUploadBytes();
    out->prefetch_pages = shared_memory_->GetPrefetchPages();
  }
  return true;
}

}  // namespace rex::gpu::d3d12
