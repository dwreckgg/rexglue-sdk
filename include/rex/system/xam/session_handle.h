/**
 * @file        session_handle.h
 * @brief       The session handles and objects XamSessionCreateHandle and XamSessionRefObjByHandle hand out
 *
 * Added for DOA4 real online, milestone 1, the session identity round (ledger R298). Standard library only, so a host
 * test can include it (DOA4 wt-ro tests/host/rpo_sessions_host_test.cpp).
 *
 * Before this round every session handle was 0xCAFEDEAD and every session object 0xDEADF00D, so a title's stand-in
 * could not tell the title's sessions apart (the game keeps several at once, and names the session OBJECT as the first
 * word of each session message). Now XamSessionCreateHandle hands out SessionHandle(n) for n = 1, 2, .. (the next index
 * after the last one, NextSessionIndex), and XamSessionRefObjByHandle answers SessionObject(handle) = 0xDEAD0001 |
 * (n << 2) for it. Every such object is ODD, so it is never a real kernel object's address (an object header is
 * aligned): ObDereferenceObject skips any value IsSessionObject accepts, as it skipped the dummy 0xDEADF00D, which has
 * the same form (n = 0x3C03, kLegacyIndex). That index is never handed out, so the legacy object stays the answer for a
 * handle this file did not make (0xCAFEDEAD included) and is never a live session's object.
 */

#pragma once

#include <cstdint>

namespace rex::system::xam {

inline constexpr uint32_t kSessionHandleBase = 0xCAFE0000, kSessionObjectBase = 0xDEAD0001;
inline constexpr uint32_t kLegacySessionObject = 0xDEADF00D;  // == SessionObjectOf(kLegacyIndex)
inline constexpr uint32_t kMaxSessionIndex = 0x3FFF, kLegacyIndex = 0x3C03;

// The next index after `prev`: 1..kMaxSessionIndex, never 0, never kLegacyIndex; 1 after kMaxSessionIndex (and after
// any value above it).
constexpr uint32_t NextSessionIndex(uint32_t prev) {
  uint32_t n = prev >= kMaxSessionIndex ? 1 : prev + 1;
  if (n == kLegacyIndex) ++n;
  return n;
}

constexpr uint32_t SessionHandle(uint32_t n) { return kSessionHandleBase | n; }
constexpr uint32_t SessionObjectOf(uint32_t n) { return kSessionObjectBase | (n << 2); }

// The object for a handle: SessionObjectOf(n) for a handle SessionHandle(n) with n in 1..kMaxSessionIndex and
// n != kLegacyIndex; kLegacySessionObject for any other value (0xCAFEDEAD included: 0xDEAD > kMaxSessionIndex).
constexpr uint32_t SessionObject(uint32_t handle) {
  if ((handle & 0xFFFF0000u) != kSessionHandleBase) return kLegacySessionObject;
  const uint32_t n = handle & 0xFFFFu;
  if (n == 0 || n > kMaxSessionIndex || n == kLegacyIndex) return kLegacySessionObject;
  return SessionObjectOf(n);
}

// True for every value SessionObject can give: (p & 0xFFFF0003) == 0xDEAD0001. Always odd, so never a real kernel
// object's address.
constexpr bool IsSessionObject(uint32_t p) { return (p & 0xFFFF0003u) == kSessionObjectBase; }

}  // namespace rex::system::xam
