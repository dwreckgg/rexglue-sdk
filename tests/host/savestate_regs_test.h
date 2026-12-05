// The rex::savestate host tests' register harness for the miss (group e): moved here from
// savestate_map_host_test.cpp by T6, unchanged, so the page log test (T6) runs the same calls. Carried from
// tarball/doa4-recomp (GPL-3.0), runtime/tests/runtime_tests.cpp, test_store_miss_preserves_registers.
// Each test is its own exe and includes this once.

#pragma once

#include <rex/savestate.h>

#include <intrin.h>

#include <cstddef>
#include <cstdint>

static bool CpuHasAvx() {
  int r[4];
  __cpuid(r, 1);
  const bool osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
  if (!osxsave || !avx) {
    return false;
  }
  return (_xgetbv(0) & 6) == 6;  // the OS saves XMM and YMM state
}

// The 16 YMM registers, 4 words each, then rax, rcx, rdx, rsi, rdi, r8, r9 and r10 (preserve_all keeps every general
// purpose register but r11; rcx and rdx carry the arguments, as the Windows convention passes them).
constexpr size_t kYmmWords = 16 * 4;
constexpr size_t kWords = kYmmWords + 8;

static void CallMissYmm(const uint64_t* in, uint64_t* out) {
  __asm__ volatile(
      "vmovdqu 0x000(%[in]), %%ymm0\n\t"
      "vmovdqu 0x020(%[in]), %%ymm1\n\t"
      "vmovdqu 0x040(%[in]), %%ymm2\n\t"
      "vmovdqu 0x060(%[in]), %%ymm3\n\t"
      "vmovdqu 0x080(%[in]), %%ymm4\n\t"
      "vmovdqu 0x0A0(%[in]), %%ymm5\n\t"
      "vmovdqu 0x0C0(%[in]), %%ymm6\n\t"
      "vmovdqu 0x0E0(%[in]), %%ymm7\n\t"
      "vmovdqu 0x100(%[in]), %%ymm8\n\t"
      "vmovdqu 0x120(%[in]), %%ymm9\n\t"
      "vmovdqu 0x140(%[in]), %%ymm10\n\t"
      "vmovdqu 0x160(%[in]), %%ymm11\n\t"
      "vmovdqu 0x180(%[in]), %%ymm12\n\t"
      "vmovdqu 0x1A0(%[in]), %%ymm13\n\t"
      "vmovdqu 0x1C0(%[in]), %%ymm14\n\t"
      "vmovdqu 0x1E0(%[in]), %%ymm15\n\t"
      "movq 0x200(%[in]), %%rax\n\t"
      "movq 0x208(%[in]), %%rcx\n\t"
      "movq 0x210(%[in]), %%rdx\n\t"
      "movq 0x218(%[in]), %%rsi\n\t"
      "movq 0x220(%[in]), %%rdi\n\t"
      "movq 0x228(%[in]), %%r8\n\t"
      "movq 0x230(%[in]), %%r9\n\t"
      "movq 0x238(%[in]), %%r10\n\t"
      // A call as the generated code makes it: the stack aligned, with the shadow space Windows' convention has.
      "movq %%rsp, %%rbx\n\t"
      "andq $-16, %%rsp\n\t"
      "subq $32, %%rsp\n\t"
      "callq rex_savestate_miss\n\t"
      "movq %%rbx, %%rsp\n\t"
      "vmovdqu %%ymm0, 0x000(%[out])\n\t"
      "vmovdqu %%ymm1, 0x020(%[out])\n\t"
      "vmovdqu %%ymm2, 0x040(%[out])\n\t"
      "vmovdqu %%ymm3, 0x060(%[out])\n\t"
      "vmovdqu %%ymm4, 0x080(%[out])\n\t"
      "vmovdqu %%ymm5, 0x0A0(%[out])\n\t"
      "vmovdqu %%ymm6, 0x0C0(%[out])\n\t"
      "vmovdqu %%ymm7, 0x0E0(%[out])\n\t"
      "vmovdqu %%ymm8, 0x100(%[out])\n\t"
      "vmovdqu %%ymm9, 0x120(%[out])\n\t"
      "vmovdqu %%ymm10, 0x140(%[out])\n\t"
      "vmovdqu %%ymm11, 0x160(%[out])\n\t"
      "vmovdqu %%ymm12, 0x180(%[out])\n\t"
      "vmovdqu %%ymm13, 0x1A0(%[out])\n\t"
      "vmovdqu %%ymm14, 0x1C0(%[out])\n\t"
      "vmovdqu %%ymm15, 0x1E0(%[out])\n\t"
      "movq %%rax, 0x200(%[out])\n\t"
      "movq %%rcx, 0x208(%[out])\n\t"
      "movq %%rdx, 0x210(%[out])\n\t"
      "movq %%rsi, 0x218(%[out])\n\t"
      "movq %%rdi, 0x220(%[out])\n\t"
      "movq %%r8, 0x228(%[out])\n\t"
      "movq %%r9, 0x230(%[out])\n\t"
      "movq %%r10, 0x238(%[out])\n\t"
      "vzeroupper\n\t"
      :
      : [in] "r"(in), [out] "r"(out)
      : "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11", "memory", "xmm0", "xmm1", "xmm2", "xmm3",
        "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
}

// The same with the XMM registers only (words 0-1 of each register's four), for a CPU without AVX.
static void CallMissXmm(const uint64_t* in, uint64_t* out) {
  __asm__ volatile(
      "movdqu 0x000(%[in]), %%xmm0\n\t"
      "movdqu 0x020(%[in]), %%xmm1\n\t"
      "movdqu 0x040(%[in]), %%xmm2\n\t"
      "movdqu 0x060(%[in]), %%xmm3\n\t"
      "movdqu 0x080(%[in]), %%xmm4\n\t"
      "movdqu 0x0A0(%[in]), %%xmm5\n\t"
      "movdqu 0x0C0(%[in]), %%xmm6\n\t"
      "movdqu 0x0E0(%[in]), %%xmm7\n\t"
      "movdqu 0x100(%[in]), %%xmm8\n\t"
      "movdqu 0x120(%[in]), %%xmm9\n\t"
      "movdqu 0x140(%[in]), %%xmm10\n\t"
      "movdqu 0x160(%[in]), %%xmm11\n\t"
      "movdqu 0x180(%[in]), %%xmm12\n\t"
      "movdqu 0x1A0(%[in]), %%xmm13\n\t"
      "movdqu 0x1C0(%[in]), %%xmm14\n\t"
      "movdqu 0x1E0(%[in]), %%xmm15\n\t"
      "movq 0x200(%[in]), %%rax\n\t"
      "movq 0x208(%[in]), %%rcx\n\t"
      "movq 0x210(%[in]), %%rdx\n\t"
      "movq 0x218(%[in]), %%rsi\n\t"
      "movq 0x220(%[in]), %%rdi\n\t"
      "movq 0x228(%[in]), %%r8\n\t"
      "movq 0x230(%[in]), %%r9\n\t"
      "movq 0x238(%[in]), %%r10\n\t"
      "movq %%rsp, %%rbx\n\t"
      "andq $-16, %%rsp\n\t"
      "subq $32, %%rsp\n\t"
      "callq rex_savestate_miss\n\t"
      "movq %%rbx, %%rsp\n\t"
      "movdqu %%xmm0, 0x000(%[out])\n\t"
      "movdqu %%xmm1, 0x020(%[out])\n\t"
      "movdqu %%xmm2, 0x040(%[out])\n\t"
      "movdqu %%xmm3, 0x060(%[out])\n\t"
      "movdqu %%xmm4, 0x080(%[out])\n\t"
      "movdqu %%xmm5, 0x0A0(%[out])\n\t"
      "movdqu %%xmm6, 0x0C0(%[out])\n\t"
      "movdqu %%xmm7, 0x0E0(%[out])\n\t"
      "movdqu %%xmm8, 0x100(%[out])\n\t"
      "movdqu %%xmm9, 0x120(%[out])\n\t"
      "movdqu %%xmm10, 0x140(%[out])\n\t"
      "movdqu %%xmm11, 0x160(%[out])\n\t"
      "movdqu %%xmm12, 0x180(%[out])\n\t"
      "movdqu %%xmm13, 0x1A0(%[out])\n\t"
      "movdqu %%xmm14, 0x1C0(%[out])\n\t"
      "movdqu %%xmm15, 0x1E0(%[out])\n\t"
      "movq %%rax, 0x200(%[out])\n\t"
      "movq %%rcx, 0x208(%[out])\n\t"
      "movq %%rdx, 0x210(%[out])\n\t"
      "movq %%rsi, 0x218(%[out])\n\t"
      "movq %%rdi, 0x220(%[out])\n\t"
      "movq %%r8, 0x228(%[out])\n\t"
      "movq %%r9, 0x230(%[out])\n\t"
      "movq %%r10, 0x238(%[out])\n\t"
      :
      : [in] "r"(in), [out] "r"(out)
      : "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11", "memory", "xmm0", "xmm1", "xmm2", "xmm3",
        "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
}
