// Host test for the guest loop-data store (rex/audio/xma/loop_data.h): what XMASetLoopData writes into a guest
// XMA context. Built and run by run_xma_loop_data_test.bat.
//
// Expected values come from the guest's XMA_LOOP_DATA layout, not from the code: 12 bytes, big-endian,
// {u32 LoopStart, u32 LoopEnd, u8 LoopCount, u8 LoopSubframeEnd, u8 LoopSubframeSkip, 1 pad byte} (the struct the
// SDK's XMAInitializeContext already reads correctly inside XMA_CONTEXT_INIT, and the reference emulator's
// XMASetLoopData parameter type). The guest context is 64 big-endian bytes, read and written through the real
// XMA_CONTEXT_DATA (its constructor and Store do the byte swap).
//
// Mechanism test only: it shows the five loop fields land in the context and nothing else moves. Whether looped
// voices then loop in the game (the reported symptom) is judged by traced game runs, not here.
// Wiring: XMASetLoopData_entry passes loop_data.host_address() to StoreXmaLoopData, which takes a
// const XMA_LOOP_DATA*; restoring the old ppc_ptr_t<XMA_CONTEXT_DATA> parameter stops the SDK compiling (no
// conversion), so that one line is guarded at compile time, not by this test.

#include <rex/audio/xma/loop_data.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

static int g_failures = 0;
static int g_checks = 0;
#define CHECK_EQ(got, want)                                                                         \
  do {                                                                                              \
    ++g_checks;                                                                                     \
    const uint64_t got_ = static_cast<uint64_t>(got);                                               \
    const uint64_t want_ = static_cast<uint64_t>(want);                                             \
    if (got_ != want_) {                                                                            \
      std::printf("FAIL %s:%d: %s = 0x%llX, want 0x%llX\n", __FILE__, __LINE__, #got,              \
                  static_cast<unsigned long long>(got_), static_cast<unsigned long long>(want_)); \
      std::fflush(stdout);                                                                          \
      ++g_failures;                                                                                 \
    }                                                                                               \
  } while (0)

// Stand-in for the two swap helpers XMA_CONTEXT_DATA's constructor and Store call (src/core/memory.cpp, not linked
// here: it pulls in the cvar registry). Contract, as the real ones: copy `count` 32-bit words, reversing the byte
// order of each. CheckGuestByteOrder below holds it to the guest's big-endian layout.
namespace rex::memory {
static void SwapWords(void* dst, const void* src, size_t count) {
  auto* d = static_cast<uint8_t*>(dst);
  const auto* s = static_cast<const uint8_t*>(src);
  for (size_t i = 0; i < count; ++i) {
    uint8_t w[4] = {s[4 * i + 3], s[4 * i + 2], s[4 * i + 1], s[4 * i + 0]};
    std::memcpy(d + 4 * i, w, 4);
  }
}
void copy_and_swap_32_aligned(void* dst, const void* src, size_t count) { SwapWords(dst, src, count); }
void copy_and_swap_32_unaligned(void* dst, const void* src, size_t count) { SwapWords(dst, src, count); }
}  // namespace rex::memory

using rex::audio::StoreXmaLoopData;
using rex::audio::XMA_CONTEXT_DATA;
using rex::audio::XMA_LOOP_DATA;

static void PutBe32(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v >> 24);
  p[1] = static_cast<uint8_t>(v >> 16);
  p[2] = static_cast<uint8_t>(v >> 8);
  p[3] = static_cast<uint8_t>(v);
}

// The guest request as the game lays it out in its memory: 12 bytes of XMA_LOOP_DATA, then whatever follows it on
// the guest stack (here a fixed non-zero pattern, so a reader that strays past byte 12 reads something visible).
struct GuestRequest {
  alignas(4) uint8_t bytes[64];
};

static GuestRequest MakeRequest(uint32_t loop_start, uint32_t loop_end, uint8_t loop_count, uint8_t subframe_end,
                                uint8_t subframe_skip) {
  GuestRequest r{};
  for (int i = 12; i < 64; ++i) r.bytes[i] = static_cast<uint8_t>(0xC0 + i);
  PutBe32(r.bytes + 0, loop_start);
  PutBe32(r.bytes + 4, loop_end);
  r.bytes[8] = loop_count;
  r.bytes[9] = subframe_end;
  r.bytes[10] = subframe_skip;
  r.bytes[11] = 0x5A;  // pad byte: never read
  return r;
}

// A guest context (64 big-endian bytes) whose non-loop fields hold distinct values and whose loop fields hold
// values different from every request below, so both "copied" and "left alone" are visible.
static void MakeContext(uint8_t* guest) {
  std::memset(guest, 0, 64);
  XMA_CONTEXT_DATA c(guest);  // all zero
  c.input_buffer_0_packet_count = 0x7A1;
  c.input_buffer_0_valid = 1;
  c.output_buffer_block_count = 0x13;
  c.input_buffer_1_packet_count = 0x2B4;
  c.loop_subframe_start = 2;
  c.subframe_decode_count = 5;
  c.sample_rate = 2;
  c.input_buffer_0_ptr = 0x1D2C3B4A;
  c.input_buffer_1_ptr = 0x0A1B2C3D;
  c.output_buffer_ptr = 0x00ABCDE0;
  c.input_buffer_read_offset = 0x4F31;
  c.loop_start = 0x3000111;
  c.loop_end = 0x3000222;
  c.loop_count = 0xEE;
  c.loop_subframe_end = 1;
  c.loop_subframe_skip = 1;
  c.Store(guest);
}

static void ExpectUntouched(const XMA_CONTEXT_DATA& c) {
  CHECK_EQ(c.input_buffer_0_packet_count, 0x7A1);
  CHECK_EQ(c.input_buffer_0_valid, 1);
  CHECK_EQ(c.output_buffer_block_count, 0x13);
  CHECK_EQ(c.input_buffer_1_packet_count, 0x2B4);
  CHECK_EQ(c.loop_subframe_start, 2);
  CHECK_EQ(c.subframe_decode_count, 5);
  CHECK_EQ(c.sample_rate, 2);
  CHECK_EQ(c.input_buffer_0_ptr, 0x1D2C3B4A);
  CHECK_EQ(c.input_buffer_1_ptr, 0x0A1B2C3D);
  CHECK_EQ(c.output_buffer_ptr, 0x00ABCDE0);
  CHECK_EQ(c.input_buffer_read_offset, 0x4F31);
}

// The stand-in swap against the guest layout: DWORD 0 of the context built by MakeContext is
// packet_count 0x7A1 (bits 0-11) | loop_count 0xEE (bits 12-19) | buffer 0 valid (bit 20) | block count 0x13
// (bits 22-26) = 0x04DEE7A1, which the guest holds big-endian: 04 DE E7 A1.
static void CheckGuestByteOrder() {
  std::printf("row guest_byte_order\n");
  std::fflush(stdout);
  alignas(4) uint8_t guest[64];
  MakeContext(guest);
  CHECK_EQ(guest[0], 0x04);
  CHECK_EQ(guest[1], 0xDE);
  CHECK_EQ(guest[2], 0xE7);
  CHECK_EQ(guest[3], 0xA1);
}

static void Row(const char* name, uint32_t ls, uint32_t le, uint8_t lc, uint8_t sfe, uint8_t sfs) {
  std::printf("row %s\n", name);
  std::fflush(stdout);
  alignas(4) uint8_t guest[64];
  MakeContext(guest);
  const GuestRequest req = MakeRequest(ls, le, lc, sfe, sfs);
  StoreXmaLoopData(guest, reinterpret_cast<const XMA_LOOP_DATA*>(req.bytes));
  const XMA_CONTEXT_DATA c(guest);
  CHECK_EQ(c.loop_start, ls);
  CHECK_EQ(c.loop_end, le);
  CHECK_EQ(c.loop_count, lc);
  CHECK_EQ(c.loop_subframe_end, sfe);
  CHECK_EQ(c.loop_subframe_skip, sfs);
  ExpectUntouched(c);

  // Whole image: a context of patterned bytes (every bit, named or not, set to something) must come back equal to
  // the same bytes with only the five loop fields replaced. The expected image is built here from the field list.
  alignas(4) uint8_t pattern[64];
  for (int i = 0; i < 64; ++i) pattern[i] = static_cast<uint8_t>(0x3D + 37 * i);
  alignas(4) uint8_t got[64];
  std::memcpy(got, pattern, 64);
  StoreXmaLoopData(got, reinterpret_cast<const XMA_LOOP_DATA*>(req.bytes));
  alignas(4) uint8_t want[64];
  std::memcpy(want, pattern, 64);
  {
    XMA_CONTEXT_DATA w(want);
    w.loop_start = ls;
    w.loop_end = le;
    w.loop_count = lc;
    w.loop_subframe_end = sfe;
    w.loop_subframe_skip = sfs;
    w.Store(want);
  }
  int differing = 0;
  for (int i = 0; i < 64; ++i) {
    if (got[i] != want[i]) {
      std::printf("  byte %d: got 0x%02X want 0x%02X\n", i, got[i], want[i]);
      ++differing;
    }
  }
  CHECK_EQ(differing, 0);
  // The pattern differs from the request in every loop field, so the image check also sees a store that writes
  // nothing.
  CHECK_EQ(std::memcmp(got, pattern, 64) != 0, 1);
}

int main() {
  static_assert(sizeof(XMA_LOOP_DATA) == 12, "guest XMA_LOOP_DATA is 12 bytes");
  CheckGuestByteOrder();
  // Every field distinct, no byte of one value equal to a byte of another, each value different when byte-swapped,
  // all inside the context's field widths (26, 26, 8, 3, 3 bits).
  Row("distinct", 0x0123457, 0x02A6C3B, 0x5B, 6, 3);
  // Field order: start and end exchanged, subframe end and skip exchanged.
  Row("exchanged", 0x02A6C3B, 0x0123457, 0x5B, 3, 6);
  // Count edges (0 and 255) with subframe extremes.
  Row("count0", 0x0004A20, 0x001F3E0, 0, 0, 7);
  Row("count255", 0x0004A20, 0x001F3E0, 255, 7, 0);
  // A looped voice's loop points as bit offsets inside a 58-packet buffer (2048 bytes each): frame-aligned start,
  // end near the buffer's last packet.
  Row("in_buffer", 0x0000020, 0x00E7F21, 16, 1, 2);
  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
