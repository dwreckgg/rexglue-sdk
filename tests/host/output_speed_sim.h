// Test-only simulator of the output queue, the SDL stream and the audio lockstep's producer, driving the
// output speed follower (rex/audio/output_speed.h). Used by output_speed_host_test.cpp.
//
// The model, in 48 kHz sample time:
// - Start: the queue full (queue_frames chunks; start_depth chunks when it is >= 0), the stream empty,
//   the device's first callback and the game's first frame boundary both at t = 0 (at equal times the
//   device goes first).
// - Device: every device_frames of time it takes device_frames output frames; at ratio r that needs
//   r * device_frames input frames. The stream keeps leftover input. Before converting, the callback
//   pops whole 256-frame chunks while the stream holds less input than the request (SDL sizes the request
//   with the ratio read BEFORE the callback); a pop on an empty queue is a silence chunk. After the
//   callback the stream converts with the ratio read AFTER it; a request it cannot fill counts
//   short_requests.
// - Follower: fed by each real pop (depth after the pop, the production rate), never by a silence chunk
//   (the ratio holds through a gap). The ratio it returns is applied to the stream at the next producer
//   push (R-A: the driver's SubmitFrame applies it). follow = false holds the ratio at 1.
// - Producer: a game frame boundary every 48000 / fps (fps_after from event_s on for kStep; for kGap no
//   boundary in [event_s, event_s + gap_s): one that would fall there moves to the gap's end). At
//   boundary u it is granted (u+1)*800/256 - u*800/256 chunks and ProductionRate::OnGrant(n, t) is
//   called; each chunk needs a free slot; while the queue is full the producer waits (blocked_ms) and the
//   next boundary moves by the wait.
// - Jitter (jitter_ms > 0): each boundary lands at its nominal time (the schedule above) plus a uniform
//   draw in [-jitter_ms, +jitter_ms] (splitmix64 from `seed`); the offsets do not accumulate, so a late
//   frame is followed by a short interval, as a frame pacer does. With jitter_walk the jittered time
//   becomes the nominal one (the draws accumulate). A boundary never lands before the time it is
//   scheduled at. jitter_ms = 0 is the unjittered schedule, bit for bit.
// "After event" counts from the event's end (the step time, or the gap's end); for kNone, from t = 0.
// The ratio statistics are taken at each real pop, from the ratio the follower returned there (the
// follower's own ratio: the applied ratio takes a subset of these values, later, so a lower bound on the
// follower's ratio bounds the applied one too). max_step is the follower's largest step between pops;
// max_applied_step is the largest change of the ratio the stream converts with, at one push (the audible
// step: several pops can pass between two pushes).

#pragma once

#include <rex/audio/output_speed.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace rex::audio {

enum class SimEvent { kNone, kStep, kGap };

struct SimSetup {
  double fps;
  uint32_t queue_frames = 8;
  uint32_t device_frames = 480;
  double seconds = 60;
  double warmup_s = 5;
  SimEvent event = SimEvent::kNone;
  double event_s = 0;
  double fps_after = 0;
  double gap_s = 0;
  bool follow = true;
  // Producer timing jitter (see the model above): 0 = none. jitter_walk: the draw moves the nominal
  // schedule too (each interval is drawn, the offsets accumulate: the local production rate wanders
  // while the long-run rate stays fps).
  double jitter_ms = 0;
  bool jitter_walk = false;
  uint64_t seed = 1;
  // Chunks in the queue at the start; -1 = full (queue_frames).
  int32_t start_depth = -1;
};

struct SimResult {
  uint64_t pops, silence, silence_after_warmup, silence_after_event_2s;
  uint64_t short_requests;
  double blocked_ms, achieved_fps;
  float ratio_min_after_warmup, ratio_max, ratio_mean_last_s, ratio_min_after_event, max_step;
  double s_below_0995_after_event;
  uint32_t depth_min, depth_max;
  // Added for the pins (Task 1):
  // Seconds from the event's end until the ratio is >= 0.98 and stays so to the end; -1 if never.
  // (s_below_0995_after_event is the same measure at 0.995.)
  double s_to_098_after_event;
  // The lowest ratio over the whole run (the floor pin covers the warm-up too).
  float ratio_min;
  // Chunks the producer pushed, and the queue depth at the end (for the conservation check).
  uint64_t pushed;
  uint32_t depth_end;
  // Added for Task 3 Step 5:
  // The largest change of the applied (stream) ratio at one push: the audible step.
  float max_applied_step;
  // Depth after each pop (real and silence) from the warm-up on, bin min(depth, 64).
  uint64_t depth_hist[65];
  // The production rate the follower was given, lowest and highest from the warm-up on (follow only;
  // 0 when the follower never ran after the warm-up).
  float rate_min_after_warmup, rate_max_after_warmup;
};

// The depth at or below which `fraction` of the counted pops lie (depth_hist); 0 if none counted.
inline uint32_t SimDepthPercentile(const SimResult& r, double fraction) {
  uint64_t total = 0;
  for (uint64_t c : r.depth_hist) total += c;
  if (total == 0) return 0;
  uint64_t seen = 0;
  for (uint32_t d = 0; d < 65; ++d) {
    seen += r.depth_hist[d];
    if (double(seen) >= fraction * double(total)) return d;
  }
  return 64;
}

inline SimResult Simulate(const SpeedFollowParams& params, const SimSetup& s) {
  constexpr double kHz = 48000.0;
  const double end = s.seconds * kHz;
  const double warm = s.warmup_s * kHz;
  const double ev_start = s.event_s * kHz;
  const double ev_end = (s.event == SimEvent::kGap ? s.event_s + s.gap_s : s.event_s) * kHz;
  const double ev_end_2s = ev_end + 2.0 * kHz;
  const double last_second = end - kHz;
  const double period = double(s.device_frames);
  const uint32_t q_size = s.queue_frames;

  ProductionRate rate(params.rate_window);
  SpeedFollower follower(params, q_size);
  SimResult r{};
  r.ratio_min = 1.0f;
  r.ratio_min_after_warmup = 1.0f;
  r.ratio_min_after_event = 1.0f;
  r.ratio_max = 0.0f;
  r.depth_min = std::numeric_limits<uint32_t>::max();
  r.rate_min_after_warmup = std::numeric_limits<float>::max();

  uint32_t queue = s.start_depth < 0 ? q_size : std::min<uint32_t>(uint32_t(s.start_depth), q_size);
  double stream_in = 0.0;      // input frames the stream holds
  float stream_ratio = 1.0f;   // the ratio the stream converts with
  float pending_ratio = 1.0f;  // the follower's latest ratio, applied at the next push
  float prev_out = 1.0f;
  double t_dev = 0.0, t_frame = 0.0;
  uint64_t u = 0, frames_after_warmup = 0;
  uint32_t remaining = 0;  // chunks of the current grant still waiting for a slot
  double block_start = 0.0, blocked = 0.0;
  double mean_sum = 0.0;
  uint64_t mean_n = 0;
  bool below_0995 = false, below_098 = false;
  double rec_0995 = ev_end, rec_098 = ev_end;

  auto record = [&](double t, float ratio) {
    r.ratio_min = std::min(r.ratio_min, ratio);
    r.ratio_max = std::max(r.ratio_max, ratio);
    r.max_step = std::max(r.max_step, std::fabs(ratio - prev_out));
    prev_out = ratio;
    if (t >= warm) r.ratio_min_after_warmup = std::min(r.ratio_min_after_warmup, ratio);
    if (t >= last_second) {
      mean_sum += ratio;
      ++mean_n;
    }
    if (t >= ev_end) {
      r.ratio_min_after_event = std::min(r.ratio_min_after_event, ratio);
      if (ratio < 0.995f) {
        below_0995 = true;
      } else if (below_0995) {
        below_0995 = false;
        rec_0995 = t;
      }
      if (ratio < 0.98f) {
        below_098 = true;
      } else if (below_098) {
        below_098 = false;
        rec_098 = t;
      }
    }
  };

  auto push = [&]() {
    while (remaining > 0 && queue < q_size) {
      ++queue;
      --remaining;
      ++r.pushed;
      // R-A: the ratio is applied on the submit path.
      r.max_applied_step = std::max(r.max_applied_step, std::fabs(pending_ratio - stream_ratio));
      stream_ratio = pending_ratio;
    }
  };

  // splitmix64: a uniform draw in [-1, 1) for the producer jitter.
  uint64_t rng = s.seed;
  auto draw = [&]() {
    uint64_t z = (rng += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return double(z >> 11) * (2.0 / 9007199254740992.0) - 1.0;
  };
  const double jitter = s.jitter_ms * 48.0;  // in 48 kHz samples
  double t_nom = 0.0;                        // the current boundary's nominal (unjittered) time

  // The boundary after the current one (nominal time t_nom), given the producer's wait at the current
  // one; `now` is the time the call is made at (the next boundary is never before it).
  auto next_boundary = [&](double wait, double now) {
    const double fps_now = (s.event == SimEvent::kStep && t_nom >= ev_start) ? s.fps_after : s.fps;
    double next = t_nom + kHz / fps_now + wait;
    if (s.event == SimEvent::kGap && next >= ev_start && next < ev_end) next = ev_end;
    t_nom = next;
    if (jitter > 0.0) {
      next += jitter * draw();
      if (s.event == SimEvent::kGap && next >= ev_start && next < ev_end) next = ev_end;
      next = std::max(next, now);
      if (s.jitter_walk) t_nom = next;
    }
    return next;
  };

  auto device = [&](double t) {
    const double need_before = double(stream_ratio) * period;
    while (stream_in < need_before) {
      stream_in += double(kOutputChunkFrames);
      ++r.pops;
      if (queue == 0) {
        ++r.silence;
        if (t >= warm) ++r.silence_after_warmup;
        if (t >= ev_end && t < ev_end_2s) ++r.silence_after_event_2s;
      } else {
        --queue;
        float out = 1.0f;
        if (s.follow) {
          const float produced = rate.Rate();
          out = follower.OnPop(queue, produced);
          pending_ratio = out;
          if (t >= warm) {
            r.rate_min_after_warmup = std::min(r.rate_min_after_warmup, produced);
            r.rate_max_after_warmup = std::max(r.rate_max_after_warmup, produced);
          }
        }
        record(t, out);
      }
      if (t >= warm) {
        r.depth_min = std::min(r.depth_min, queue);
        r.depth_max = std::max(r.depth_max, queue);
        ++r.depth_hist[std::min<uint32_t>(queue, 64)];
      }
    }
    const double need_after = double(stream_ratio) * period;
    if (stream_in < need_after) {
      ++r.short_requests;
      stream_in = 0.0;
    } else {
      stream_in -= need_after;
    }
  };

  while (true) {
    const bool device_next = remaining > 0 || t_dev <= t_frame;
    const double t = device_next ? t_dev : t_frame;
    if (t >= end) break;
    if (device_next) {
      device(t);
      t_dev += period;
      if (remaining > 0) {
        push();
        if (remaining == 0) {
          const double wait = t - block_start;
          blocked += wait;
          t_frame = next_boundary(wait, t);
        }
      }
    } else {
      const uint32_t n = uint32_t((u + 1) * 800 / 256 - u * 800 / 256);
      ++u;
      rate.OnGrant(n, t / kHz);
      if (t >= warm) ++frames_after_warmup;
      remaining = n;
      push();
      if (remaining > 0) {
        block_start = t;
      } else {
        t_frame = next_boundary(0.0, t);
      }
    }
  }
  if (remaining > 0) blocked += end - block_start;

  r.blocked_ms = blocked / 48.0;
  r.achieved_fps = end > warm ? double(frames_after_warmup) / ((end - warm) / kHz) : 0.0;
  r.ratio_mean_last_s = mean_n ? float(mean_sum / double(mean_n)) : prev_out;
  r.s_below_0995_after_event = below_0995 ? -1.0 : (rec_0995 - ev_end) / kHz;
  r.s_to_098_after_event = below_098 ? -1.0 : (rec_098 - ev_end) / kHz;
  if (r.depth_min == std::numeric_limits<uint32_t>::max()) r.depth_min = 0;
  if (r.rate_min_after_warmup == std::numeric_limits<float>::max()) r.rate_min_after_warmup = 0.0f;
  r.depth_end = queue;
  return r;
}

}  // namespace rex::audio
