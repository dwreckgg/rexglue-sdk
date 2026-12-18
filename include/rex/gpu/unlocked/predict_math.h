// Unlocked frame rate, Stage 1: the prediction maths. A predicted picture at t (0 < t < 1 of a tick after tick N)
// gives each predicted constant the value n + t * (n - p) (spec line 125: value(N) + t * (value(N) - value(N-1))),
// scaled per register group by DampFor; the camera step decides a cut. Pure, header-only; host-tested by
// tests/host/unlocked_host_test.cpp. PredictBits switches floating-point contraction off for its own arithmetic
// (#pragma clang fp contract(off)), so n + t * (n - p) is two rounded operations, not one fused one, on the
// targets that build the product: the game target and the SDK target (whose CMakeLists.txt already sets
// -ffp-model=strict in its global add_compile_options, line 105). The pragma is not stronger than every flag:
// -ffp-contract=fast or -ffast-math on a command line wins over it and may fuse the product again.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

#include <rex/gpu/unlocked/pairing.h>

namespace rex::gpu::unlocked {

// Float bits in, float bits out. t == 0 returns n_bits untouched (also -0.0, denormals and NaN payloads).
// Otherwise n + t * (n - p); a non-finite n, p or result returns n_bits.
inline uint32_t PredictBits(uint32_t n_bits, uint32_t p_bits, float t) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (t == 0.0f) return n_bits;
  const float n = std::bit_cast<float>(n_bits);
  const float p = std::bit_cast<float>(p_bits);
  if (!std::isfinite(n) || !std::isfinite(p)) return n_bits;
  const float r = n + t * (n - p);
  if (!std::isfinite(r)) return n_bits;
  return std::bit_cast<uint32_t>(r);
}

// Reusable scratch for O(N) zero-allocation SelectCamera.
struct CameraScratch {
  struct Slot {
    uint64_t hash = 0;
    uint32_t first = 0;
    uint32_t count = 0;  // 0 = empty slot
  };
  std::vector<Slot> table;
  std::vector<uint32_t> used_slots;
};

// The c21-c24 value (16 floats, compared by bit pattern) carried by the most records among those with
// (used & 0xF) == 0xF; a tie goes to the value whose first record comes first in draw order. Writes it to out and
// returns true; no such record -> false (out untouched).
inline bool SelectCamera(std::span<const DrawConsts> tick, float out[16], CameraScratch& scratch) {
  // Power-of-two table >= max(256, 2 * tick.size()).
  size_t need = 256;
  while (need < tick.size() * 2) need <<= 1;
  if (scratch.table.size() < need) {
    scratch.table.assign(need, CameraScratch::Slot{});
    scratch.used_slots.clear();
  } else {
    for (uint32_t idx : scratch.used_slots) scratch.table[idx].count = 0;
    scratch.used_slots.clear();
  }
  const size_t mask = scratch.table.size() - 1;
  for (uint32_t i = 0; i < uint32_t(tick.size()); ++i) {
    if ((tick[i].used & 0xFu) != 0xFu) continue;
    // FNV-1a 64-bit hash over the 8 uint64_t words (64 bytes) of c21-c24.
    uint64_t h = 14695981039346656037ull;
    uint64_t words[8];
    std::memcpy(words, tick[i].regs, sizeof(words));
    for (int w = 0; w < 8; ++w) {
      h ^= words[w];
      h *= 1099511628211ull;
    }
    size_t pos = size_t(h) & mask;
    while (true) {
      CameraScratch::Slot& s = scratch.table[pos];
      if (s.count == 0) {
        s.hash = h;
        s.first = i;
        s.count = 1;
        scratch.used_slots.push_back(uint32_t(pos));
        break;
      }
      if (s.hash == h && std::memcmp(tick[s.first].regs, tick[i].regs, 16 * sizeof(float)) == 0) {
        ++s.count;
        break;
      }
      pos = (pos + 1) & mask;
    }
  }
  if (scratch.used_slots.empty()) return false;
  uint32_t best_first = UINT32_MAX;
  uint32_t best_count = 0;
  for (uint32_t idx : scratch.used_slots) {
    const CameraScratch::Slot& s = scratch.table[idx];
    if (s.count > best_count || (s.count == best_count && s.first < best_first)) {
      best_count = s.count;
      best_first = s.first;
    }
  }
  std::memcpy(out, tick[best_first].regs, 16 * sizeof(float));
  return true;
}

inline bool SelectCamera(std::span<const DrawConsts> tick, float out[16]) {
  CameraScratch scratch;
  return SelectCamera(tick, out, scratch);
}

// The largest |n[i] - p[i]|; any NaN (in an element, or inf - inf) -> +infinity.
inline float CameraStep(const float n[16], const float p[16]) {
  float step = 0.0f;
  for (int i = 0; i < 16; ++i) {
    const float d = std::fabs(n[i] - p[i]);
    if (std::isnan(d)) return std::numeric_limits<float>::infinity();
    if (d > step) step = d;
  }
  return step;
}

inline bool IsCut(float camera_step, float threshold) { return camera_step > threshold; }

// The largest |n - p| / max(1, |n|) over the components of every register both use. A non-finite component on
// either side (of a register both use) -> +infinity (the safe side, as CameraStep). No register both use -> 0.
inline float DrawStep(const DrawConsts& n, const DrawConsts& p) {
  const uint32_t both = uint32_t(n.used) & uint32_t(p.used);
  float step = 0.0f;
  for (uint32_t i = 0; i < kPredRegCount; ++i) {
    if (!(both & (1u << i))) continue;
    for (uint32_t k = 0; k < 4; ++k) {
      const float a = n.regs[i * 4 + k];
      const float b = p.regs[i * 4 + k];
      if (!std::isfinite(a) || !std::isfinite(b)) return std::numeric_limits<float>::infinity();
      const float s = std::fabs(a - b) / std::max(1.0f, std::fabs(a));
      if (s > step) step = s;
    }
  }
  return step;
}

// dot(n - p, p - pp) over count floats < 0 (the motion reversed) -> damp, else 1.0. With damp = 1.0 the
// prediction is the spec's formula exactly.
inline double DampFor(const float* n, const float* p, const float* pp, size_t count, double damp) {
  double dot = 0.0;
  for (size_t i = 0; i < count; ++i) dot += (double(n[i]) - double(p[i])) * (double(p[i]) - double(pp[i]));
  return dot < 0.0 ? damp : 1.0;
}

// For an unpaired draw whose c21-c24 (group 0) and/or c29-c32 (group 5) carries the tick's global camera VP
// (bit-exact match with cam_n), returns the bitmask of those matching packed registers so the draw stays locked
// to the extrapolated 3D camera instead of lagging half a tick behind on frustum-entry/exit frames.
inline uint32_t CameraFallbackRows(const float* regs, uint32_t used, const uint32_t packed[kPredRegCount],
                                   const float cam_n[16]) {
  uint32_t rows = 0;
  for (uint32_t g : {0u, 5u}) {
    const uint32_t base = g * 4u;
    const uint32_t gmask = 0xFu << base;
    if ((used & gmask) != gmask) continue;
    if (std::memcmp(regs + g * 16u, cam_n, 16u * sizeof(float)) != 0) continue;
    for (uint32_t r = base; r < base + 4u; ++r) {
      if (packed[r] != UINT32_MAX) rows |= (1u << r);
    }
  }
  return rows;
}

// Writes predicted bits for the camera-VP row mask returned by CameraFallbackRows into `out` (kPredFloatCount words).
inline void PredictCameraFallbackRows(const float cam_n[16], const float cam_p[16], uint32_t rows, float tr,
                                      uint32_t* out) {
  for (uint32_t r = 0; r < kPredRegCount; ++r) {
    if (!(rows & (1u << r))) continue;
    const uint32_t cam_row = r & 3u;
    for (uint32_t k = 0; k < 4u; ++k) {
      uint32_t n_bits = 0, p_bits = 0;
      std::memcpy(&n_bits, &cam_n[cam_row * 4u + k], sizeof(uint32_t));
      std::memcpy(&p_bits, &cam_p[cam_row * 4u + k], sizeof(uint32_t));
      out[r * 4u + k] = PredictBits(n_bits, p_bits, tr);
    }
  }
}

}  // namespace rex::gpu::unlocked
