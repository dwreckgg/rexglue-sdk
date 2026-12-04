/**
 * @file        gpu/xenos/d3d12/intel_policy.h
 * @brief       Intel D3D12 render target path and depth clear policy (issue #21)
 */

#pragma once

#include <string_view>

namespace rex::gpu::d3d12::intel_policy {

enum class Path { kHostRenderTargets, kPixelShaderInterlock };

constexpr bool DrawDepthClears(bool force, bool intel_default, bool is_intel) {
  return force || (is_intel && intel_default);
}

constexpr Path ChoosePath(std::string_view path_setting, bool is_intel, bool rov_supported,
                          bool depth_clears_drawn) {
  Path path;
  if (path_setting == "rtv") {
    path = Path::kHostRenderTargets;
  } else if (path_setting == "rov") {
    path = Path::kPixelShaderInterlock;
  } else {
    path = (is_intel && !depth_clears_drawn) ? Path::kPixelShaderInterlock
                                             : Path::kHostRenderTargets;
  }
  if (path == Path::kPixelShaderInterlock && !rov_supported) {
    path = Path::kHostRenderTargets;
  }
  return path;
}

}  // namespace rex::gpu::d3d12::intel_policy
