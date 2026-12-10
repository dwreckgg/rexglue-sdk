/**
 * @file        gpu/xenos/env_switch.h
 * @brief       Environment variables that turn single optimizations off, to find a fault.
 *
 * @copyright   Copyright (c) 2026 Tom Clay
 * @license     BSD 3-Clause License - see LICENSE for details.
 */

#pragma once

#include <cstdlib>
#include <string_view>

namespace rex::gpu {

/** Reports whether an environment variable is set to exactly the value. */
inline bool EnvEquals(const char* name, std::string_view value) {
#if defined(_MSC_VER)
  char* text = nullptr;
  size_t length = 0;
  const bool equal = _dupenv_s(&text, &length, name) == 0 && text && value == text;
  std::free(text);
  return equal;
#else
  const char* text = std::getenv(name);
  return text && value == text;
#endif
}

}  // namespace rex::gpu
