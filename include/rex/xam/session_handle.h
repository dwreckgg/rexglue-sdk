/**
 * @file        xam/session_handle.h
 * @brief       Pure session-handle/object encoding helpers (standard library only)
 *
 * Standard library only, so a pure host test can include it standalone.
 *
 * Note: ReXGlue v0.12.0's XamSessionCreateHandle / XamSessionRefObjByHandle natively allocate
 * distinct kernel SessionObject instances with real guest object addresses (handled directly by
 * ObDereferenceObject / NtClose). These pure encoding helpers are kept for host-side unit tests
 * and compatibility.
 */

#pragma once

#include <cstdint>

namespace rex::xam {

inline constexpr uint32_t kSessionHandleBase = 0xCAFE0000, kSessionObjectBase = 0xDEAD0001;
inline constexpr uint32_t kLegacySessionObject = 0xDEADF00D;  // == SessionObjectOf(kLegacyIndex)
inline constexpr uint32_t kMaxSessionIndex = 0x3FFF, kLegacyIndex = 0x3C03;

// The next index after `prev`: 1..kMaxSessionIndex, never 0, never kLegacyIndex; 1 after
// kMaxSessionIndex (and after any value above it).
constexpr uint32_t NextSessionIndex(uint32_t prev) {
  uint32_t n = prev >= kMaxSessionIndex ? 1 : prev + 1;
  if (n == kLegacyIndex) {
    ++n;
  }
  return n;
}

constexpr uint32_t SessionHandle(uint32_t n) { return kSessionHandleBase | n; }
constexpr uint32_t SessionObjectOf(uint32_t n) { return kSessionObjectBase | (n << 2); }

// The object for a handle: SessionObjectOf(n) for a handle SessionHandle(n) with n in
// 1..kMaxSessionIndex and n != kLegacyIndex; kLegacySessionObject for any other value
// (0xCAFEDEAD included: 0xDEAD > kMaxSessionIndex).
constexpr uint32_t SessionObject(uint32_t handle) {
  if ((handle & 0xFFFF0000u) != kSessionHandleBase) {
    return kLegacySessionObject;
  }
  const uint32_t n = handle & 0xFFFFu;
  if (n == 0 || n > kMaxSessionIndex || n == kLegacyIndex) {
    return kLegacySessionObject;
  }
  return SessionObjectOf(n);
}

// True for every value SessionObject can give: (p & 0xFFFF0003) == 0xDEAD0001. Always odd, so never
// a real kernel object's address.
constexpr bool IsSessionObject(uint32_t p) { return (p & 0xFFFF0003u) == kSessionObjectBase; }

}  // namespace rex::xam
