/**
 * rex::savestate T9: the wait count, the thread kinds, the event counters (design 6.6, 6.11; plan G1-I, G1-F;
 * brief t9-brief.md, rulings W1-W13; t9-waits-ruling.md, rulings K1-K12).
 *
 * The wait record (ThreadRecord) is a member of the SDK's thread object; this file reaches it through the seams
 * current_record and read_sp_lr only (read from savestate_log.cpp, where SetSeams stores them) and includes no kernel
 * header, so a host test can compile it (G1-F, B11; tests/host/run_savestate_threads_test.bat). The model is the
 * scratch m4 instrument on d283ac22 (sdk-sc src/system/m4_trace.cpp: WaitEnter and WaitLeave, the census copy).
 * T14: CtxHash, the census rows' context hash (pure; rex/ppc/context.h is its one more header, no kernel header).
 * T14 fix 1 (ledger R190): the cut gate (CutBegin, CutEnd, and the wait in rex_savestate_wait_leave; plan B3 / R-20),
 * CtxHash's cr2-cr4, and CensusCtxHash (the census hashes kind 1 and 2 rows only).
 * T14 fix 2 (ledger R193): the gated leave publishes its depth before it reads the gate and checks again after every
 * wake; CutBegin claims the owner by a compare-exchange from null and fences after its step; two test seams
 * (REX_SAVESTATE_TEST_SEAMS, host test only).
 * T15f (ledger R256): the kind table's names (KindNameOfStart) and KindNameOfCurrentThread (R-22); the parked set's
 * pure copy and write (CopyNvSet, WriteNvSet), NvAllowed and CutHeldByCaller (R-21; the glue's CopyThreadNv and
 * WriteThreadNv call them). Since R-34 the set is copied and written for kind 1 and kind 2 rows alike: kind 1 rows
 * parked at their saved site, sp and lr, and idle host kind 2 rows (T16a carry 4).
 *
 * Threads. The record's owner (the waiting thread) writes it through std::atomic_ref: on the step from depth 0 to 1
 * site, sp and lr (relaxed), then depth (release). A leave from depth 2 or more stores depth - 1 (release); the leave
 * from 1 stores depth 0 (seq_cst), then loads the cut generation (seq_cst), and a leave a held cut gates stores 1 again
 * (seq_cst), waits and loops (T14 fix 2; T15s m-3 rewording); the switch found off before that store or after a wake
 * ends the loop at depth 0 (T15s fix 1, K3: the cut against Disable, see CutBegin and the leave). A reader on another
 * thread (the census) reads depth (acquire), then the rest (ReadThreadRecord). The counters are std::atomic, added to
 * relaxed and handed over by one exchange(0) a field.
 */

#include <rex/ppc/context.h>
#include <rex/savestate.h>

#include <atomic>
#include <cstddef>

namespace rex::savestate {

namespace {

// Ledger R43, D6 (LEDGER.md 1828-1840): the kind of each guest start address seen in the fights. 1 = a game thread
// (stack saved, context and site compared), 2 = idle at the cut, owns nothing saved, 3 = free running. 825414B0 is
// kind 1 provisionally (R43: "falsified by rung 1's context compare"). 82385A40 and 82731758 run before the fights
// only and are not listed (kind 0). Host threads (start 0) are not in the table: their kind is the one their body
// binds (BindHostThreadKind, savestate_glue.cpp).
struct KindOfStartRow {
  uint32_t start;
  uint8_t kind;
  const char* name;  // T15f (R-22, M3): KindNameOfStart's answer, stored in the record beside the kind; one word (fix 1)
};
constexpr KindOfStartRow kKindOfStart[] = {
    {0x827929B0u, 1, "main"},  // the main thread
    {0x82370638u, 1, "pool"},  // the six pool entries
    {0x82573A40u, 1, "pool"},
    {0x825689E8u, 1, "pool"},
    {0x8234A160u, 1, "pool"},
    {0x82374990u, 1, "pool"},
    {0x82573958u, 1, "pool"},
    {0x825414B0u, 1, "game_825414B0"},  // provisional (R43)
    {0x823FC5A0u, 2, "loader"},  // the loader thread
    {0x82790780u, 2, "xapi_helper"},  // an XAPI helper thread
    {0x829C96B0u, 2, "sound"},  // the sound library threads
    {0x829BC8F8u, 2, "sound"},
    {0x829BC980u, 2, "sound"},
    {0x829BC458u, 2, "sound"},
    {0x8275BD18u, 3, "d3d_kick"},  // the D3D kick thread
};

// The counters, one a Counter but the detector's, which lives in savestate_log.cpp (ruling K6).
constinit std::atomic<uint32_t> g_counts[kCounterCount] = {};

std::atomic<uint32_t>& Slot(Counter counter) {
  if (counter == Counter::kDetector) {
    return detail::DetectorEvents();
  }
  return g_counts[uint32_t(counter)];
}

constinit thread_local uint32_t t_heap_depth = 0;

ThreadRecord* CurrentRecord() {
  ThreadRecord* (*const seam)() = detail::CurrentRecordSeam();
  return seam ? seam() : nullptr;
}

}  // namespace

uint8_t KindOfStart(uint32_t start) {
  for (const KindOfStartRow& row : kKindOfStart) {
    if (row.start == start) {
      return row.kind;
    }
  }
  return 0;
}

ThreadRow BuildThreadRow(uint32_t id, uint32_t start, uint8_t kind, uint32_t kthread, const ThreadRecord& record) {
  ThreadRow row{};
  row.id = id;
  row.start = start;
  row.depth = record.depth;
  if (record.depth == 0) {
    row.site = -1;
    row.sp = 0;
    row.lr = 0;
  } else {
    row.site = record.site;
    row.sp = record.sp;
    row.lr = record.lr;
  }
  row.kind = kind;
  row.kthread = kthread;
  return row;
}

namespace {
constexpr uint64_t kFnvOffset = 0xCBF29CE484222325ull;
constexpr uint64_t kFnvPrime = 0x100000001B3ull;

// FNV-1a over `size` bytes of `p`, continuing from `h`.
uint64_t Fnv1a(uint64_t h, const void* p, size_t size) {
  const uint8_t* const b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < size; i++) {
    h ^= b[i];
    h *= kFnvPrime;
  }
  return h;
}
}  // namespace

// T14 (plan R-15, ledger R182): the set and order are savestate.h's. Each register's bytes are read as they are (the
// union's 8 or 16 bytes, not through one of its members). r1, r2, r13-r31, f14-f31 and v14-v31 are hashed by name, so
// a layout change cannot widen or narrow the set silently; v64-v127 as one run of 64 members, checked contiguous by
// the static_assert below (context.h's SaveNonVolatiles copies them the same way).
uint64_t CtxHash(const ::PPCContext& ctx) {
  uint64_t h = kFnvOffset;
  const PPCRegister* const gpr[] = {&ctx.r1,  &ctx.r2,  &ctx.r13, &ctx.r14, &ctx.r15, &ctx.r16, &ctx.r17,
                                    &ctx.r18, &ctx.r19, &ctx.r20, &ctx.r21, &ctx.r22, &ctx.r23, &ctx.r24,
                                    &ctx.r25, &ctx.r26, &ctx.r27, &ctx.r28, &ctx.r29, &ctx.r30, &ctx.r31};
  for (const PPCRegister* r : gpr) {
    h = Fnv1a(h, r, sizeof(uint64_t));
  }
  const PPCRegister* const fpr[] = {&ctx.f14, &ctx.f15, &ctx.f16, &ctx.f17, &ctx.f18, &ctx.f19,
                                    &ctx.f20, &ctx.f21, &ctx.f22, &ctx.f23, &ctx.f24, &ctx.f25,
                                    &ctx.f26, &ctx.f27, &ctx.f28, &ctx.f29, &ctx.f30, &ctx.f31};
  for (const PPCRegister* f : fpr) {
    h = Fnv1a(h, f, sizeof(uint64_t));
  }
  static_assert(sizeof(PPCVRegister) == 16, "a vector register is 16 bytes");
  const PPCVRegister* const vr[] = {&ctx.v14, &ctx.v15, &ctx.v16, &ctx.v17, &ctx.v18, &ctx.v19,
                                    &ctx.v20, &ctx.v21, &ctx.v22, &ctx.v23, &ctx.v24, &ctx.v25,
                                    &ctx.v26, &ctx.v27, &ctx.v28, &ctx.v29, &ctx.v30, &ctx.v31};
  for (const PPCVRegister* v : vr) {
    h = Fnv1a(h, v, sizeof(PPCVRegister));
  }
  // v64-v127: 64 contiguous members (context.h declares them in order, as SaveNonVolatiles relies on).
  static_assert(offsetof(::PPCContext, v127) - offsetof(::PPCContext, v64) == 63 * sizeof(PPCVRegister),
                "v64-v127 are contiguous");
  h = Fnv1a(h, &ctx.v64, 64 * sizeof(PPCVRegister));
  // T14 fix 1 (review M-1): cr2, cr3, cr4, the PPC ABI's non-volatile CR fields, each as its 4 bytes, by name.
  static_assert(sizeof(PPCCRRegister) == 4, "a CR field is 4 bytes (lt, gt, eq, so)");
  const PPCCRRegister* const cr[] = {&ctx.cr2, &ctx.cr3, &ctx.cr4};
  for (const PPCCRRegister* c : cr) {
    h = Fnv1a(h, c, sizeof(PPCCRRegister));
  }
  return h;
}

uint64_t CensusCtxHash(uint8_t kind, const ::PPCContext* ctx) {
  if (!ctx || (kind != 1 && kind != 2)) {
    return 0;  // T14 fix 1 (review M-2): a row that is never parked; its context is not read
  }
  return CtxHash(*ctx);
}

// T15f (plan R-21, ledger R256; R-34: kind 1 and kind 2 rows, T16a carry 4): the parked set, member by member in
// CtxHash's order and with the byte sizes CtxHash
// hashes (each register's 8 or 16 bytes, each CR field's 4), so FNV-1a over the kNvSetBytes bytes equals CtxHash by
// construction. The only span copied whole is v64..v127, under the same contiguity static_assert as CtxHash's.
namespace {
constexpr size_t kNvGprCount = 21, kNvFprCount = 18, kNvVrCount = 18, kNvVrRunCount = 64, kNvCrCount = 3;
static_assert(kNvGprCount * sizeof(uint64_t) + kNvFprCount * sizeof(uint64_t) + kNvVrCount * sizeof(PPCVRegister) +
                      kNvVrRunCount * sizeof(PPCVRegister) + kNvCrCount * sizeof(PPCCRRegister) ==
                  kNvSetBytes,
              "the set's members sum to kNvSetBytes (168 + 144 + 288 + 1024 + 12 = 1636)");
static_assert(kNvSetBytes == 1636, "CtxHash's set is 1636 bytes");
}  // namespace

void CopyNvSet(const ::PPCContext& ctx, uint8_t* out) {
  size_t at = 0;
  auto put = [&](const void* p, size_t n) {
    const uint8_t* const b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; i++) {
      out[at + i] = b[i];
    }
    at += n;
  };
  const PPCRegister* const gpr[kNvGprCount] = {&ctx.r1,  &ctx.r2,  &ctx.r13, &ctx.r14, &ctx.r15, &ctx.r16, &ctx.r17,
                                               &ctx.r18, &ctx.r19, &ctx.r20, &ctx.r21, &ctx.r22, &ctx.r23, &ctx.r24,
                                               &ctx.r25, &ctx.r26, &ctx.r27, &ctx.r28, &ctx.r29, &ctx.r30, &ctx.r31};
  for (const PPCRegister* r : gpr) put(r, sizeof(uint64_t));
  const PPCRegister* const fpr[kNvFprCount] = {&ctx.f14, &ctx.f15, &ctx.f16, &ctx.f17, &ctx.f18, &ctx.f19,
                                               &ctx.f20, &ctx.f21, &ctx.f22, &ctx.f23, &ctx.f24, &ctx.f25,
                                               &ctx.f26, &ctx.f27, &ctx.f28, &ctx.f29, &ctx.f30, &ctx.f31};
  for (const PPCRegister* f : fpr) put(f, sizeof(uint64_t));
  const PPCVRegister* const vr[kNvVrCount] = {&ctx.v14, &ctx.v15, &ctx.v16, &ctx.v17, &ctx.v18, &ctx.v19,
                                              &ctx.v20, &ctx.v21, &ctx.v22, &ctx.v23, &ctx.v24, &ctx.v25,
                                              &ctx.v26, &ctx.v27, &ctx.v28, &ctx.v29, &ctx.v30, &ctx.v31};
  for (const PPCVRegister* v : vr) put(v, sizeof(PPCVRegister));
  static_assert(offsetof(::PPCContext, v127) - offsetof(::PPCContext, v64) == 63 * sizeof(PPCVRegister),
                "v64-v127 are contiguous");
  put(&ctx.v64, kNvVrRunCount * sizeof(PPCVRegister));
  const PPCCRRegister* const cr[kNvCrCount] = {&ctx.cr2, &ctx.cr3, &ctx.cr4};
  for (const PPCCRRegister* c : cr) put(c, sizeof(PPCCRRegister));
}

void WriteNvSet(::PPCContext& ctx, const uint8_t* in) {
  size_t at = 0;
  auto take = [&](void* p, size_t n) {
    uint8_t* const b = static_cast<uint8_t*>(p);
    for (size_t i = 0; i < n; i++) {
      b[i] = in[at + i];
    }
    at += n;
  };
  PPCRegister* const gpr[kNvGprCount] = {&ctx.r1,  &ctx.r2,  &ctx.r13, &ctx.r14, &ctx.r15, &ctx.r16, &ctx.r17,
                                         &ctx.r18, &ctx.r19, &ctx.r20, &ctx.r21, &ctx.r22, &ctx.r23, &ctx.r24,
                                         &ctx.r25, &ctx.r26, &ctx.r27, &ctx.r28, &ctx.r29, &ctx.r30, &ctx.r31};
  for (PPCRegister* r : gpr) take(r, sizeof(uint64_t));
  PPCRegister* const fpr[kNvFprCount] = {&ctx.f14, &ctx.f15, &ctx.f16, &ctx.f17, &ctx.f18, &ctx.f19,
                                         &ctx.f20, &ctx.f21, &ctx.f22, &ctx.f23, &ctx.f24, &ctx.f25,
                                         &ctx.f26, &ctx.f27, &ctx.f28, &ctx.f29, &ctx.f30, &ctx.f31};
  for (PPCRegister* f : fpr) take(f, sizeof(uint64_t));
  PPCVRegister* const vr[kNvVrCount] = {&ctx.v14, &ctx.v15, &ctx.v16, &ctx.v17, &ctx.v18, &ctx.v19,
                                        &ctx.v20, &ctx.v21, &ctx.v22, &ctx.v23, &ctx.v24, &ctx.v25,
                                        &ctx.v26, &ctx.v27, &ctx.v28, &ctx.v29, &ctx.v30, &ctx.v31};
  for (PPCVRegister* v : vr) take(v, sizeof(PPCVRegister));
  take(&ctx.v64, kNvVrRunCount * sizeof(PPCVRegister));
  PPCCRRegister* const cr[kNvCrCount] = {&ctx.cr2, &ctx.cr3, &ctx.cr4};
  for (PPCCRRegister* c : cr) take(c, sizeof(PPCCRRegister));
}

bool NvAllowed(uint8_t kind) {
  return kind == 1 || kind == 2;
}

const char* KindNameOfStart(uint32_t start) {
  for (const KindOfStartRow& row : kKindOfStart) {
    if (row.start == start) {
      return row.name;
    }
  }
  // T15f fix 1 (ledger R258, review nit 1): a host thread (start 0) is "host" until its body binds its own name
  return start == 0 ? kNameHost : kNameGuest;
}

// The cut gate (T14 fix 1; plan B3 / R-20, ledger R190; savestate.h at CutBegin and rex_savestate_wait_leave).
// g_cut_gen is a generation: odd while a cut is held, even otherwise. CutBegin and CutEnd each step it by one. T14
// fix 2 (ledger R193): a gated leave waits on the generation it read and then checks again, so it obeys every cut,
// not only the one that blocked it. The leave and CutBegin are a Dekker pair: the leave stores its depth, then loads
// the generation; CutBegin steps the generation, then (fence) the census loads the depths; all seq_cst, so at least
// one side sees the other. The owner is claimed (compare-exchange from null) before the step to odd and read after a
// load that saw odd; only the owner's own thread compares equal to it.
namespace {
constinit std::atomic<uint32_t> g_cut_gen{0};
constinit std::atomic<ThreadRecord*> g_cut_owner{nullptr};
}  // namespace

#if defined(REX_SAVESTATE_TEST_SEAMS)
// T14 fix 2: the leave's host-test hooks (savestate.h); compiled only where the host test's runner defines the macro.
namespace test_seams {
std::atomic<void (*)()> leave_published{nullptr};
std::atomic<void (*)()> leave_woken{nullptr};
const char* KindTableName(size_t i) {
  return i < sizeof(kKindOfStart) / sizeof(kKindOfStart[0]) ? kKindOfStart[i].name : nullptr;
}
}  // namespace test_seams
#define REX_SAVESTATE_SEAM(name)                                                           \
  do {                                                                                     \
    if (void (*const hook)() = ::rex::savestate::test_seams::name.load()) {                \
      hook();                                                                              \
    }                                                                                      \
  } while (0)
#else
#define REX_SAVESTATE_SEAM(name) ((void)0)
#endif

bool CutBegin() {
  if (!g_on) {
    return false;  // the switch off: nothing held
  }
  ThreadRecord* const me = CurrentRecord();
  // T14 fix 2 (re-review M-2): claim the owner from null first, so a refused caller never overwrites the owner of a
  // held cut. A null record claims "null" (a host driver; every kind 1 and 2 thread is then gated).
  ThreadRecord* expected = nullptr;
  if (!g_cut_owner.compare_exchange_strong(expected, me, std::memory_order_relaxed, std::memory_order_relaxed)) {
    return false;  // another caller's cut is held (or being begun)
  }
  uint32_t gen = g_cut_gen.load(std::memory_order_relaxed);
  // One driver begins and ends cuts (savestate.h); the compare-exchange keeps a second caller from stepping it twice.
  if ((gen & 1u) ||
      !g_cut_gen.compare_exchange_strong(gen, gen + 1, std::memory_order_seq_cst, std::memory_order_relaxed)) {
    // a cut is already held (one cut at a time): give back only the owner this call set
    ThreadRecord* mine = me;
    g_cut_owner.compare_exchange_strong(mine, nullptr, std::memory_order_relaxed, std::memory_order_relaxed);
    return false;
  }
  // The census's depth loads (ParkOthers, after CutBegin returns) come after the step to odd: with the leave's
  // seq_cst store and load, a leave either sees the cut or is seen at depth 0 (T14 fix 2).
  std::atomic_thread_fence(std::memory_order_seq_cst);
  // T15s fix 1 (K3, ledger R204; observation #0953): the switch again, after the step. A Dekker pair with Disable,
  // which stores g_on 0 (seq_cst) and then loads the generation in CutEnd (seq_cst): this step and that store come in
  // one total order with the two loads, so either this load sees 0 (Disable's store came first: this call ends its
  // own cut and refuses), or Disable's CutEnd sees the generation odd (this step came first: it releases the cut).
  // Both can happen; the compare-exchange below steps only from this call's own odd value, so the cut is ended once.
  // Without it, a CutBegin that read g_on = 1 just before Disable's store held a cut after Disable for ever.
  if (std::atomic_ref<uint8_t>(g_on).load(std::memory_order_seq_cst) == 0) {
    ThreadRecord* mine = me;
    g_cut_owner.compare_exchange_strong(mine, nullptr, std::memory_order_relaxed, std::memory_order_relaxed);
    uint32_t held = gen + 1;
    if (g_cut_gen.compare_exchange_strong(held, gen + 2, std::memory_order_seq_cst, std::memory_order_relaxed)) {
      g_cut_gen.notify_all();  // a leave that saw this cut and the switch still on is waiting on it
    }
    return false;
  }
  return true;
}

void CutEnd() {
  // T15s fix 1 (K3): seq_cst, the load half of Disable's side of the pair (DisableCore stores g_on 0 seq_cst, then
  // calls CutEnd): a step to odd ordered before Disable's store is seen here and released.
  uint32_t gen = g_cut_gen.load(std::memory_order_seq_cst);
  if (!(gen & 1u)) {
    return;  // no cut held
  }
  g_cut_owner.store(nullptr, std::memory_order_relaxed);
  g_cut_gen.store(gen + 1, std::memory_order_release);
  g_cut_gen.notify_all();  // every leave blocked on the held generation
}

// T15f (plan R-21): the cut is held (odd generation, seq_cst, as CutEnd reads it) and the caller owns it. Owner
// equality alone is true at rest for a caller with no record (CutBegin claims null for it and the owner is null when
// no cut is held), so the generation is tested first.
bool CutHeldByCaller() {
  return (g_cut_gen.load(std::memory_order_seq_cst) & 1u) != 0 &&
         g_cut_owner.load(std::memory_order_relaxed) == CurrentRecord();
}

ThreadRecord ReadThreadRecord(const ThreadRecord& record) {
  ThreadRecord& r = const_cast<ThreadRecord&>(record);  // atomic_ref needs a non-const object; nothing is written
  ThreadRecord out{};
  out.depth = std::atomic_ref<uint32_t>(r.depth).load(std::memory_order_acquire);
  out.site = std::atomic_ref<int>(r.site).load(std::memory_order_relaxed);
  out.sp = std::atomic_ref<uint32_t>(r.sp).load(std::memory_order_relaxed);
  out.lr = std::atomic_ref<uint32_t>(r.lr).load(std::memory_order_relaxed);
  out.kind = std::atomic_ref<uint8_t>(r.kind).load(std::memory_order_relaxed);
  out.ended = std::atomic_ref<uint8_t>(r.ended).load(std::memory_order_relaxed);
  return out;
}

void CensusAdd(uint32_t id, uint32_t start, uint32_t kthread, const ThreadRecord& live, ThreadRow* out,
               size_t capacity, size_t* listed, size_t* ended) {
  const ThreadRecord copy = ReadThreadRecord(live);  // read once; every decision below is on the copy
  if (copy.ended != 0) {
    ++*ended;  // left out: no row, no slot
    return;
  }
  if (*listed < capacity) {
    out[*listed] = BuildThreadRow(id, start, copy.kind, kthread, copy);
  }
  ++*listed;
}

void Count(Counter counter) {
  if (!g_on) {
    return;
  }
  Slot(counter).fetch_add(1, std::memory_order_relaxed);
}

void TakeCounts(FrameCounts* out) {
  out->va_alloc = Slot(Counter::kVaAlloc).exchange(0, std::memory_order_relaxed);
  out->va_free = Slot(Counter::kVaFree).exchange(0, std::memory_order_relaxed);
  out->pa_alloc = Slot(Counter::kPaAlloc).exchange(0, std::memory_order_relaxed);
  out->pa_free = Slot(Counter::kPaFree).exchange(0, std::memory_order_relaxed);
  out->thr_new = Slot(Counter::kThrNew).exchange(0, std::memory_order_relaxed);
  out->thr_end = Slot(Counter::kThrEnd).exchange(0, std::memory_order_relaxed);
  out->susp = Slot(Counter::kSusp).exchange(0, std::memory_order_relaxed);
  out->detector = Slot(Counter::kDetector).exchange(0, std::memory_order_relaxed);
  out->heap_seg_alloc = Slot(Counter::kHeapSegAlloc).exchange(0, std::memory_order_relaxed);
  out->heap_seg_free = Slot(Counter::kHeapSegFree).exchange(0, std::memory_order_relaxed);
  out->fib_new = Slot(Counter::kFibNew).exchange(0, std::memory_order_relaxed);
  out->fib_del = Slot(Counter::kFibDel).exchange(0, std::memory_order_relaxed);
}

void BindHostThreadKind(uint8_t kind, const char* name) {
  SetHostThreadKind(kind, name);
  if (auto* const fn = detail::CurrentRecordSeam()) {
    if (ThreadRecord* const rec = fn()) {
      std::atomic_ref<uint8_t>(rec->kind).store(kind, std::memory_order_relaxed);
      std::atomic_ref<const char*>(rec->kind_name).store(name, std::memory_order_relaxed);
    }
  }
}

uint8_t KindOfCurrentThread() {
  ThreadRecord* const record = CurrentRecord();
  if (record) {
    return std::atomic_ref<uint8_t>(record->kind).load(std::memory_order_relaxed);
  }
  return HostThreadKind();
}

// T15f (plan R-22, M3): as KindOfCurrentThread: the record's name when the thread has a record, else the thread-local.
const char* KindNameOfCurrentThread() {
  ThreadRecord* const record = CurrentRecord();
  if (record) {
    return std::atomic_ref<const char*>(record->kind_name).load(std::memory_order_relaxed);
  }
  return HostThreadKindName();
}

bool MarkThreadEnded(ThreadRecord* record) {
  return std::atomic_ref<uint8_t>(record->ended).exchange(1, std::memory_order_relaxed) == 0;
}

void CountThreadEnd(ThreadRecord* record) {
  if (!g_on || !record) {
    return;
  }
  if (MarkThreadEnded(record)) {
    Count(Counter::kThrEnd);
  }
}

namespace detail {
bool HeapPassEnter() {
  return t_heap_depth++ == 0;
}
void HeapPassLeave() {
  --t_heap_depth;
}
}  // namespace detail

}  // namespace rex::savestate

extern "C" REX_SAVESTATE_API void rex_savestate_wait_enter(int site) {
  using namespace rex::savestate;
  if (!g_on) {
    return;
  }
  ThreadRecord* const record = CurrentRecord();
  if (!record) {
    return;  // a thread with no guest record (W4)
  }
  std::atomic_ref<uint32_t> depth(record->depth);
  const uint32_t d = depth.load(std::memory_order_relaxed);  // only this thread writes it
  if (d == 0) {
    uint32_t sp = 0, lr = 0;
    if (void (*const read)(uint32_t*, uint32_t*) = detail::ReadSpLrSeam()) {
      read(&sp, &lr);
    }
    std::atomic_ref<int>(record->site).store(site, std::memory_order_relaxed);
    std::atomic_ref<uint32_t>(record->sp).store(sp, std::memory_order_relaxed);
    std::atomic_ref<uint32_t>(record->lr).store(lr, std::memory_order_relaxed);
  }
  depth.store(d + 1, std::memory_order_release);  // after the fields (T0's M6)
}

extern "C" REX_SAVESTATE_API void rex_savestate_wait_leave() {
  using namespace rex::savestate;
  if (!g_on) {
    return;
  }
  ThreadRecord* const record = CurrentRecord();
  if (!record) {
    return;
  }
  std::atomic_ref<uint32_t> depth(record->depth);
  const uint32_t d = depth.load(std::memory_order_relaxed);
  if (d == 0) {
    return;  // a leave at depth 0 does nothing (G1-F, B1)
  }
  if (d == 1) {
    // The cut gate (T14 fix 1, R-20; T14 fix 2, ledger R193): on the step from 1 to 0, publish, then check. Store
    // depth 0, then load the generation (both seq_cst; CutBegin's step and fence are the other half of the pair). No
    // cut held, or a thread the gate never holds (any kind but 1 and 2, the owner): done. Else the thread is counted
    // again (depth 1; site, sp, lr untouched, so the census reads the wait it is in), waits for that cut to end, and
    // checks again: a later cut that began before it ran holds it too. A census may see depth 0 for a moment: one more
    // poll.
    // T15s fix 1 (K3, ledger R204): the switch is tested again (seq_cst) before the thread counts itself and waits, and
    // after every wake; off = depth 0 and return. Against Disable (g_on stored 0, then CutEnd's generation load, both
    // seq_cst): this leave loaded the generation odd and then the switch; if the switch load saw 1, Disable's store
    // comes after it in the total order, so Disable's CutEnd loads the generation after this leave did and finds this
    // cut held (or a later one), releases it and wakes this wait; if it saw 0, the leave returns without waiting. A cut
    // begun just before Disable is ended by CutBegin itself or by Disable's CutEnd (CutBegin's pair), so no cut
    // outlives Disable and no leave waits on one after it.
    for (;;) {
      depth.store(0, std::memory_order_seq_cst);
      REX_SAVESTATE_SEAM(leave_published);
      const uint32_t gen = g_cut_gen.load(std::memory_order_seq_cst);
      if (!(gen & 1u)) {
        return;
      }
      const uint8_t kind = std::atomic_ref<uint8_t>(record->kind).load(std::memory_order_relaxed);
      if ((kind != 1 && kind != 2) || record == g_cut_owner.load(std::memory_order_relaxed)) {
        return;
      }
      if (std::atomic_ref<uint8_t>(g_on).load(std::memory_order_seq_cst) == 0) {
        return;  // Disable ran: depth 0 is stored above
      }
      depth.store(1, std::memory_order_seq_cst);
      g_cut_gen.wait(gen, std::memory_order_acquire);  // returns once the generation is not `gen` (CutEnd)
      REX_SAVESTATE_SEAM(leave_woken);
      if (std::atomic_ref<uint8_t>(g_on).load(std::memory_order_seq_cst) == 0) {
        depth.store(0, std::memory_order_seq_cst);
        return;
      }
    }
  }
  depth.store(d - 1, std::memory_order_release);
}
