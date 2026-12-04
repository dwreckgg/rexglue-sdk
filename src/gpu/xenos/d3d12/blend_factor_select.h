/**
 * @file        gpu/xenos/d3d12/blend_factor_select.h
 * @brief       Host blend factor selection for D3D12 constant-alpha blending (issue #23)
 *
 * Xenos blend factors 14 and 15 (constant alpha, one minus constant alpha) map to
 * D3D12_BLEND_BLEND_FACTOR and D3D12_BLEND_INV_BLEND_FACTOR in the pipeline, and D3D12 reads
 * those per channel. A draw that blends with constant alpha, and with no constant color (12, 13),
 * therefore receives (A, A, A, A). A draw that mixes constant color and constant alpha keeps
 * (R, G, B, A) and is logged once.
 */

#pragma once

#include <cstdint>
#include <cstring>

#include <rex/types.h>
#include <rex/xenos/register.h>
#include <rex/xenos/state.h>

namespace rex::gpu::d3d12 {

enum class HostBlendFactorChoice : u8 {
  kRgba,
  kAlphaReplicated,
  kMixed,
};

inline u32 HostBlendColorRtMask(u32 normalized_color_mask,
                                u32 bound_depth_and_color_render_target_bits) {
  u32 color_rt_mask = 0;
  for (u32 i = 0; i < 4; ++i) {
    bool bound = (bound_depth_and_color_render_target_bits & (static_cast<u32>(1) << (1 + i))) != 0;
    bool written = ((normalized_color_mask >> (i * 4)) & 0xF) != 0;
    if (bound && written) {
      color_rt_mask |= static_cast<u32>(1) << i;
    }
  }
  return color_rt_mask;
}

inline bool IsHostBlendConstantColorFactor(xenos::BlendFactor factor) {
  return factor == xenos::BlendFactor::kConstantColor ||
         factor == xenos::BlendFactor::kOneMinusConstantColor;
}

inline bool IsHostBlendConstantAlphaFactor(xenos::BlendFactor factor) {
  return factor == xenos::BlendFactor::kConstantAlpha ||
         factor == xenos::BlendFactor::kOneMinusConstantAlpha;
}

inline HostBlendFactorChoice SelectHostBlendFactor(const xenos::reg::RB_BLENDCONTROL blendcontrol[4],
                                                   u32 color_rt_mask, bool replicate_constant_alpha,
                                                   const f32 constant_rgba[4], f32 factor_out[4]) {
  bool constant_color = false;
  bool constant_alpha = false;
  for (u32 i = 0; i < 4; ++i) {
    if (!(color_rt_mask & (static_cast<u32>(1) << i))) {
      continue;
    }
    const xenos::reg::RB_BLENDCONTROL bc = blendcontrol[i];
    constant_color = constant_color || IsHostBlendConstantColorFactor(bc.color_srcblend) ||
                     IsHostBlendConstantColorFactor(bc.color_destblend);
    constant_alpha = constant_alpha || IsHostBlendConstantAlphaFactor(bc.color_srcblend) ||
                     IsHostBlendConstantAlphaFactor(bc.color_destblend);
  }
  if (constant_color && constant_alpha) {
    std::memcpy(factor_out, constant_rgba, sizeof(f32) * 4);
    return HostBlendFactorChoice::kMixed;
  }
  if (replicate_constant_alpha && constant_alpha) {
    for (u32 c = 0; c < 4; ++c) {
      std::memcpy(&factor_out[c], &constant_rgba[3], sizeof(f32));
    }
    return HostBlendFactorChoice::kAlphaReplicated;
  }
  std::memcpy(factor_out, constant_rgba, sizeof(f32) * 4);
  return HostBlendFactorChoice::kRgba;
}

}  // namespace rex::gpu::d3d12
