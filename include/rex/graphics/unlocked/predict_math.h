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

#include <rex/graphics/unlocked/pairing.h>

namespace rex::graphics::unlocked {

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

// The c21-c24 value (16 floats, compared by bit pattern) carried by the most records among those with
// (used & 0xF) == 0xF; a tie goes to the value whose first record comes first in draw order. Writes it to out and
// returns true; no such record -> false (out untouched).
inline bool SelectCamera(std::span<const DrawConsts> tick, float out[16]) {
  struct Value {
    uint32_t first;  // index of the value's first record
    uint32_t count;
  };
  std::vector<Value> values;  // in order of first record
  for (uint32_t i = 0; i < uint32_t(tick.size()); ++i) {
    if ((tick[i].used & 0xFu) != 0xFu) continue;
    bool found = false;
    for (Value& v : values) {
      if (std::memcmp(tick[v.first].regs, tick[i].regs, 16 * sizeof(float)) == 0) {
        ++v.count;
        found = true;
        break;
      }
    }
    if (!found) values.push_back(Value{i, 1});
  }
  if (values.empty()) return false;
  const Value* best = &values[0];
  for (const Value& v : values) {
    if (v.count > best->count) best = &v;  // strictly more: a tie keeps the earlier first record
  }
  std::memcpy(out, tick[best->first].regs, 16 * sizeof(float));
  return true;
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

}  // namespace rex::graphics::unlocked
