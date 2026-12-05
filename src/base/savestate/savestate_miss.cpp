/**
 * rex::savestate T5: the miss (design 6.2).
 *
 * The generated code calls rex_savestate_miss when a store's first or last byte lies on an armed page, with every
 * register live (preserve_all), so the call costs its callers nothing but the test. It must give every register back
 * whole, the YMM registers' upper halves too. Clang ends a function whose code leaves the YMM upper halves in use
 * with a vzeroupper, and in a preserve_all function that comes after the registers were restored, so this file is
 * compiled without vzeroupper insertion (-mno-vzeroupper, src/system/CMakeLists.txt). The convention, the reason and
 * the register test (tests/host/savestate_map_host_test.cpp, group e) are carried from tarball/doa4-recomp
 * (GPL-3.0): runtime/store_miss.cpp, runtime/ppc_overrides.h, runtime/tests/runtime_tests.cpp.
 *
 * The miss counts the call; a call with length 0 does nothing more (T6 ruling L6: the host announce may pass an
 * empty range, generated code never does). Otherwise the page log (savestate_log.cpp, detail::LogMiss) copies each
 * of the store's first and last pages it keeps before clearing it, and clears any other through the alias rule
 * (SetPageArmed), as T5 did. Its callees are this file's only code that clobbers registers: the lock, PageKey,
 * SetPageArmed, the alias clear and the page copy (a rep movsb, no VEX code).
 * What the convention saves, read from the objects (T5 review F1): xmm0-5 saved, xmm6-15 kept by Win64 callees, YMM
 * upper halves only when compiled with AVX (the host runner's -march=x86-64-v3); under the product's
 * -march=x86-64-v2 the upper halves survive only while no callee runs VEX code. T10's build check stops a generated
 * build with AVX beside a miss without it.
 */

#include <rex/savestate.h>

#include <atomic>

namespace rex::savestate {
namespace {
constinit std::atomic<uint64_t> g_miss_calls{0};  // constinit: no dynamic initialiser
}  // namespace

uint64_t MissCalls() {
  return g_miss_calls.load(std::memory_order_relaxed);
}

}  // namespace rex::savestate

extern "C" REX_SAVESTATE_API __attribute__((preserve_all, cold, noinline)) void rex_savestate_miss(uint32_t guest_address,
                                                                                  uint32_t length) {
  using namespace rex::savestate;
  g_miss_calls.fetch_add(1, std::memory_order_relaxed);
  if (length == 0) {
    return;  // L6: counted, nothing touched
  }
  detail::LogMiss(guest_address, length);  // the first and the last byte's pages: an unaligned store can cross one
}
