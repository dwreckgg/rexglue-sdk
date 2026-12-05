// Host test for rex::savestate T9: the wait count, the thread kinds, the event counters (design 6.6, 6.11; plan T9,
// G1-I and G1-F; brief t9-brief.md, rulings W1-W13 and t9-waits-ruling.md K1-K12).
//
// Run through run_savestate_threads_test.bat. With no argument the exe is the driver: it starts itself once for each
// mode, so every check sees the state production code made (there is no test-only reset). Mode "off" runs with the
// switch as the process starts (never set), then calls Enable on a guest space for its positive control; mode "counts"
// makes one heap pass with the switch off (group n) and then calls Enable; "nest" calls Enable first and "kinds" never
// does. The driver prints every child line, then "savestate_threads: N checks, F
// failures", and exits non-zero when F is not 0, when a child crashed, or when a check group did not run.
//
// The record seams (G1-F, B11) are fakes: current_record answers a thread-local pointer the test sets (null = a
// thread with no guest record), read_sp_lr answers two thread-locals. The glue binds the real ones to XThread
// (savestate_glue.cpp); that binding is wiring, shown by T9g's probe run, not here.

#define _CRT_SECURE_NO_WARNINGS  // sscanf in the driver
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN

#include <rex/memory/virtual_memory.h>
#include <rex/ppc/context.h>
#include <rex/savestate.h>
#include <rex/types.h>

#include <windows.h>

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "savestate_test_space.h"

static Space g_space;

// ---- the fake seams
static thread_local ss::ThreadRecord* t_record = nullptr;
static thread_local uint32_t t_sp = 0;
static thread_local uint32_t t_lr = 0;

static ss::ThreadRecord* FakeCurrentRecord() {
  return t_record;
}

static void FakeReadSpLr(uint32_t* sp, uint32_t* lr) {
  *sp = t_sp;
  *lr = t_lr;
}

static void BindFakes() {
  ss::SetSeams(ss::Seams{nullptr, nullptr, nullptr, &FakeCurrentRecord, &FakeReadSpLr});
}

static ss::ThreadRecord MakeRecord(uint32_t depth, int site, uint32_t sp, uint32_t lr, uint8_t kind, uint8_t ended);

// ---- T14 fix 1 (F1; plan B3 / R-20, ledger R190): the cut gate's fakes. A leave runs on a thread of its own with its
// own record (t_record is thread-local, so the seam answers that thread's record). The waits below are bounded, so a
// gate that never releases makes a FAIL line, not a hang: a thread whose leave never returned is detached and leaked
// with its record (a mutant's thread blocked for ever ends with the process).
static bool WaitTrue(const std::atomic<bool>& flag, int ms) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
  while (!flag.load()) {
    if (std::chrono::steady_clock::now() >= end) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

struct LeaveRun {
  ss::ThreadRecord* rec;  // null = a thread with no record
  std::atomic<bool> started{false};
  std::atomic<bool> done{false};
  std::thread th;
  explicit LeaveRun(ss::ThreadRecord* r) : rec(r) {
    th = std::thread([this] {
      t_record = rec;
      started.store(true);
      rex_savestate_wait_leave();
      done.store(true);
    });
  }
};

// Records and runs are heap objects: a run whose thread never returned is detached and both are leaked.
static ss::ThreadRecord* NewRecord(uint32_t depth, int site, uint32_t sp, uint32_t lr, uint8_t kind) {
  return new ss::ThreadRecord(MakeRecord(depth, site, sp, lr, kind, 0));
}

static void Finish(LeaveRun* run) {
  if (run->done.load()) {
    run->th.join();
    delete run;
  } else {
    run->th.detach();
  }
}

static bool EnableOn(const char* tag) {
  if (!MakeSpace(g_space, tag)) {
    CHECK(false, "precondition: the guest space could not be made");
    return false;
  }
  const bool on = ss::Enable(SetupOf(g_space));
  CHECK(on && ss::g_on != 0, "precondition: Enable failed");
  return on;
}

// The field of FrameCounts that counter i (G1-F's order) lands in, written from the struct's declaration order, not
// from the code under test.
static uint32_t Field(const ss::FrameCounts& c, int i) {
  switch (i) {
    case 0: return c.va_alloc;
    case 1: return c.va_free;
    case 2: return c.pa_alloc;
    case 3: return c.pa_free;
    case 4: return c.thr_new;
    case 5: return c.thr_end;
    case 6: return c.susp;
    case 7: return c.detector;
    case 8: return c.heap_seg_alloc;
    case 9: return c.heap_seg_free;
    case 10: return c.fib_new;
    case 11: return c.fib_del;
  }
  return 0xDEADBEEF;
}

static const char* const kFieldNames[12] = {"va_alloc", "va_free",        "pa_alloc",      "pa_free",
                                            "thr_new",  "thr_end",        "susp",          "detector",
                                            "heap_seg_alloc", "heap_seg_free", "fib_new", "fib_del"};

static uint32_t SumAll(const ss::FrameCounts& c) {
  uint32_t s = 0;
  for (int i = 0; i < 12; i++) {
    s += Field(c, i);
  }
  return s;
}

// ---- mode off: group e (and WaitScope with the switch off, ruling K11)
static void RunOff() {
  BeginGroup("e");
  // Read before anything else of the test ran: the switch as the process starts (its initialiser, not a reset).
  CHECK(ss::g_on == 0 && ss::Map() == nullptr, "precondition: the switch is on as the process starts");
  BindFakes();
  ss::ThreadRecord rec{};
  t_record = &rec;
  t_sp = 0x7000FF00u;
  t_lr = 0x82001234u;
  rex_savestate_wait_enter(4);
  CHECK(rec.depth == 0 && rec.site == 0 && rec.sp == 0 && rec.lr == 0,
        "off: enter changed the record (depth %u site %d sp %08X lr %08X)", rec.depth, rec.site, rec.sp, rec.lr);
  rex_savestate_wait_leave();
  CHECK(rec.depth == 0, "off: leave changed the depth to %u", rec.depth);
  {
    ss::WaitScope scope(true, 2);
    CHECK(rec.depth == 0 && rec.site == 0, "off: WaitScope entered (depth %u site %d)", rec.depth, rec.site);
  }
  CHECK(rec.depth == 0, "off: WaitScope's end changed the depth to %u", rec.depth);
  {
    // a record at depth 1 (as a wait entered before the switch could ever be cleared would leave it): a leave with
    // the switch off does not lower it (the leave's own test of the switch, not its depth-0 guard)
    ss::ThreadRecord deep{};
    deep.depth = 1;
    t_record = &deep;
    rex_savestate_wait_leave();
    CHECK(deep.depth == 1, "off: leave lowered a depth-1 record to %u", deep.depth);
    t_record = &rec;
  }
  for (int i = 0; i < 12; i++) {
    ss::Count(ss::Counter(i));
  }
  {
    ss::HeapPass pass;
    pass.Count(ss::Counter::kVaAlloc);
  }
  ss::CountThreadEnd(&rec);
  CHECK(rec.ended == 0, "off: CountThreadEnd marked the record");
  ss::FrameCounts c{};
  for (int i = 0; i < 12; i++) {
    reinterpret_cast<uint32_t*>(&c)[i] = 0xA5A5A5A5u;  // so a TakeCounts that writes nothing shows
  }
  ss::TakeCounts(&c);
  for (int i = 0; i < 12; i++) {
    CHECK(Field(c, i) == 0, "off: %s = %u after Count, HeapPass and CountThreadEnd, want 0", kFieldNames[i],
          Field(c, i));
  }
  // T14 fix 1 (F1): CutBegin with the switch off does nothing and says so (false). Whether it held a cut anyway is
  // read below, after Enable: a kind 1 leave from depth 1 must then return at once.
  const bool cut_off = ss::CutBegin();
  CHECK(!cut_off, "off: CutBegin returned true with the switch off, want false (nothing held)");
  // The positive control: the same calls with the switch on (Enable) move the record and a counter.
  if (EnableOn("threads_off")) {
    rex_savestate_wait_enter(4);
    CHECK(rec.depth == 1 && rec.site == 4 && rec.sp == 0x7000FF00u && rec.lr == 0x82001234u,
          "on: enter gave depth %u site %d sp %08X lr %08X, want 1 4 7000FF00 82001234", rec.depth, rec.site, rec.sp,
          rec.lr);
    rex_savestate_wait_leave();
    CHECK(rec.depth == 0, "on: leave gave depth %u, want 0", rec.depth);
    ss::Count(ss::Counter::kSusp);
    ss::TakeCounts(&c);
    CHECK(c.susp == 1 && SumAll(c) == 1, "on: susp %u (sum %u) after one Count(kSusp), want 1 (1)", c.susp, SumAll(c));
    // T14 fix 1 (F1): the CutBegin refused while the switch was off left no cut: a kind 1 thread's leave from depth 1
    // on another thread returns and lowers the depth.
    ss::ThreadRecord* const k1 = NewRecord(1, 1, 0x70080000u, 0x82880000u, 1);
    LeaveRun* const run = new LeaveRun(k1);
    const bool returned = WaitTrue(run->done, 2000);
    CHECK(returned && k1->depth == 0,
          "on: a kind 1 leave from depth 1 after the refused CutBegin: returned %d depth %u, want 1 0 (the refused "
          "call held a cut)",
          int(returned), k1->depth);
    if (!returned) {
      ss::CutEnd();  // the rescue: release it, so the run can end
      WaitTrue(run->done, 2000);
    }
    Finish(run);
    // its positive control: with the switch on, CutBegin holds the cut (true); CutEnd releases it
    CHECK(ss::CutBegin(), "on: CutBegin returned false with the switch on and no cut held, want true");
    ss::CutEnd();
  }
  t_record = nullptr;
  EndGroup();
}

// ---- group q (mode nest): the cut gate (T14 fix 1, F1; plan B3 / R-20, ledger R190; review Q3)
// Who must block (kind 1 and kind 2 at depth 1, not the owner) and who must not (kind 3, kind 0, no record, depth 2,
// the owner). The likeliest wrong versions and the input that separates each from the right code: the gate ignored
// (A and B return before CutEnd); the gate after the depth store (A and B blocked at depth 0); the owner not exempt
// (the owner's own leave from depth 1 blocks); kind 3 blocks (C does not return); no wake in CutEnd (A and B do not
// return after it). The owner is a thread of its own (the driver's stand-in), so an owner that blocks itself is a FAIL
// line and a rescue (CutEnd from this thread), not a hang.
struct OwnerRun {
  ss::ThreadRecord* rec;
  std::atomic<bool> ready{false};
  std::atomic<bool> go_leave{false};
  std::atomic<bool> left{false};
  std::atomic<bool> go_end{false};
  std::atomic<bool> ended{false};
  bool began = false;
  bool began_again = false;
  std::thread th;
  explicit OwnerRun(ss::ThreadRecord* r) : rec(r) {
    th = std::thread([this] {
      t_record = rec;
      began = ss::CutBegin();
      began_again = ss::CutBegin();
      ready.store(true);
      WaitTrue(go_leave, 60000);
      rex_savestate_wait_leave();
      left.store(true);
      WaitTrue(go_end, 60000);
      ss::CutEnd();
      ended.store(true);
    });
  }
};

static void RunCutGate() {
  BeginGroup("q");
  // the cut's caller: kind 1 at depth 1, as the main thread would be inside a counted wait of its own (route 2)
  OwnerRun* const owner = new OwnerRun(NewRecord(1, 1, 0x70090000u, 0x82990000u, 1));
  const bool ready = WaitTrue(owner->ready, 2000);
  CHECK(ready && owner->began, "CutBegin (switch on, no cut held): ready %d returned %d, want 1 1", int(ready),
        int(ready && owner->began));
  CHECK(ready && !owner->began_again, "a second CutBegin while the cut is held returned true, want false");
  // must block until CutEnd
  ss::ThreadRecord* const ra = NewRecord(1, 1, 0x700A1000u, 0x82A10000u, 1);
  ss::ThreadRecord* const rb = NewRecord(1, 5, 0x700B2000u, 0x82B20000u, 2);
  // must never block
  ss::ThreadRecord* const rc = NewRecord(1, 4, 0x700C3000u, 0x82C30000u, 3);
  ss::ThreadRecord* const rd = NewRecord(1, 4, 0x700D4000u, 0x82D40000u, 0);
  ss::ThreadRecord* const re = NewRecord(2, 1, 0x700E5000u, 0x82E50000u, 1);
  LeaveRun* const a = new LeaveRun(ra);
  LeaveRun* const b = new LeaveRun(rb);
  LeaveRun* const c = new LeaveRun(rc);
  LeaveRun* const d = new LeaveRun(rd);
  LeaveRun* const e = new LeaveRun(re);
  LeaveRun* const f = new LeaveRun(nullptr);
  const bool c_back = WaitTrue(c->done, 2000);
  CHECK(c_back && rc->depth == 0, "kind 3 at depth 1, cut held: returned %d depth %u, want 1 0 (never blocks)",
        int(c_back), rc->depth);
  const bool d_back = WaitTrue(d->done, 2000);
  CHECK(d_back && rd->depth == 0, "kind 0 at depth 1, cut held: returned %d depth %u, want 1 0 (never blocks)",
        int(d_back), rd->depth);
  const bool e_back = WaitTrue(e->done, 2000);
  CHECK(e_back && re->depth == 1, "kind 1 at depth 2, cut held: returned %d depth %u, want 1 1 (a leave from depth 2 "
        "never blocks)", int(e_back), re->depth);
  const bool f_back = WaitTrue(f->done, 2000);
  CHECK(f_back, "no record, cut held: the leave did not return within 2 s, want it never blocked");
  const bool a_started = WaitTrue(a->started, 2000), b_started = WaitTrue(b->started, 2000);
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  CHECK(a_started && !a->done, "kind 1 at depth 1, cut held: started %d, the leave returned %d, want 1 0 (blocked "
        "until CutEnd)", int(a_started), int(a->done.load()));
  CHECK(b_started && !b->done, "kind 2 at depth 1, cut held: started %d, the leave returned %d, want 1 0 (blocked "
        "until CutEnd)", int(b_started), int(b->done.load()));
  const ss::ThreadRecord ga = ss::ReadThreadRecord(*ra);
  CHECK(ga.depth == 1 && ga.site == 1 && ga.sp == 0x700A1000u && ga.lr == 0x82A10000u,
        "kind 1 blocked in its leave: depth %u site %d sp %08X lr %08X, want 1 1 700A1000 82A10000 (still counted: "
        "the gate comes before the depth store)",
        ga.depth, ga.site, ga.sp, ga.lr);
  const ss::ThreadRecord gb = ss::ReadThreadRecord(*rb);
  CHECK(gb.depth == 1 && gb.site == 5 && gb.sp == 0x700B2000u && gb.lr == 0x82B20000u,
        "kind 2 blocked in its leave: depth %u site %d sp %08X lr %08X, want 1 5 700B2000 82B20000", gb.depth, gb.site,
        gb.sp, gb.lr);
  // the owner's own leave from depth 1 never blocks (review Q3, deadlock route 2)
  owner->go_leave.store(true);
  const bool owner_left = WaitTrue(owner->left, 2000);
  CHECK(owner_left && owner->rec->depth == 0,
        "the owner's own leave from depth 1 (kind 1): returned %d depth %u, want 1 0 (the owner never blocks)",
        int(owner_left), owner->rec->depth);
  if (!owner_left) {
    ss::CutEnd();  // the rescue: release the cut from here, so the owner's thread can end
    WaitTrue(owner->left, 2000);
  } else {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(!a->done && !b->done, "the owner's leave released the blocked leaves (kind 1 %d, kind 2 %d), want both "
          "still blocked", int(a->done.load()), int(b->done.load()));
  }
  // CutEnd (on the owner's thread, as the driver will call it) wakes every blocked leave
  owner->go_end.store(true);
  CHECK(WaitTrue(owner->ended, 2000), "the owner's CutEnd did not return within 2 s");
  const bool a_back = WaitTrue(a->done, 2000);
  CHECK(a_back && ra->depth == 0, "kind 1 after CutEnd: returned %d depth %u, want 1 0 (CutEnd woke it)", int(a_back),
        ra->depth);
  const bool b_back = WaitTrue(b->done, 2000);
  CHECK(b_back && rb->depth == 0, "kind 2 after CutEnd: returned %d depth %u, want 1 0 (CutEnd woke it)", int(b_back),
        rb->depth);
  // with no cut held, a kind 1 leave from depth 1 returns at once
  ss::ThreadRecord* const rh = NewRecord(1, 1, 0x700F6000u, 0x82F60000u, 1);
  LeaveRun* const h = new LeaveRun(rh);
  const bool h_back = WaitTrue(h->done, 2000);
  CHECK(h_back && rh->depth == 0, "kind 1 at depth 1 after CutEnd: returned %d depth %u, want 1 0", int(h_back),
        rh->depth);
  // a later cut can begin once the first has ended; CutEnd with no cut held does nothing
  t_record = nullptr;
  CHECK(ss::CutBegin(), "CutBegin after CutEnd (a record-less caller): false, want true");
  ss::CutEnd();
  ss::CutEnd();
  for (LeaveRun* run : {a, b, c, d, e, f, h}) {
    Finish(run);
  }
  if (owner->ended.load()) {
    owner->th.join();
  } else {
    owner->th.detach();
  }
  EndGroup();
}

// ---- group r (mode nest): the gate publishes before it checks, and checks again after a wake (T14 fix 2, ledger
// R193; the re-review's I-1 and M-2). The leave's two test seams (savestate.h, test_seams) stand in for an OS
// preemption at a fixed point: the hook holds only the target record's thread, once, for at most 3 s, so a hook that
// is never released ends as a FAIL line, not a hang. The wrong versions each input separates from the right code:
// (r1) the gate checked before the depth is published (80216aff's order: load the generation, then store the depth):
// a thread held between its two accesses is counted parked by the census after CutBegin, then leaves while the cut
// is held; (r2) no re-check after a wake (80216aff: wait once, then return): a thread woken by CutEnd and run only
// after the next CutBegin leaves inside that cut; (r3) the owner written before its compare-exchange: a refused
// CutBegin from another thread replaces (and clears) the owner, so the owner's own leave is gated (deadlock route 2).
// r3 cannot go red on 80216aff (its refusal returns before the owner store when the cut is already held); it pins
// fix 2's claim by compare-exchange, red on the mutant that stores the owner first.
static std::atomic<ss::ThreadRecord*> g_hook_target{nullptr};
static std::atomic<bool> g_hook_fired{false};
static std::atomic<bool> g_hook_in{false};
static std::atomic<bool> g_hook_release{false};

static void ArmHook(ss::ThreadRecord* target) {
  g_hook_fired.store(false);
  g_hook_in.store(false);
  g_hook_release.store(false);
  g_hook_target.store(target);
}

static void HoldTarget() {
  if (t_record == nullptr || t_record != g_hook_target.load() || g_hook_fired.exchange(true)) {
    return;
  }
  g_hook_in.store(true);
  WaitTrue(g_hook_release, 3000);
}

static void RunGateOrder() {
  BeginGroup("r");
  t_record = nullptr;  // the driver here is a thread with no guest record (owner null)
  // r1: a leave held between its two accesses while CutBegin and a census run
  {
    ss::ThreadRecord* const r1 = NewRecord(1, 5, 0x70111000u, 0x82111000u, 1);
    ArmHook(r1);
    ss::test_seams::leave_published.store(&HoldTarget);
    LeaveRun* const p = new LeaveRun(r1);
    const bool at_seam = WaitTrue(g_hook_in, 2000);
    CHECK(at_seam, "precondition: r1's leave did not reach the seam between its two accesses within 2 s");
    const bool began = ss::CutBegin();
    CHECK(began, "precondition: r1's CutBegin returned false, want true");
    const ss::ThreadRecord seen = ss::ReadThreadRecord(*r1);  // the census ParkOthers takes after CutBegin
    g_hook_release.store(true);
    const bool early = WaitTrue(p->done, 300);
    CHECK(!(seen.depth >= 1 && early),
          "r1: the census after CutBegin counted the leave held between its two accesses (depth %u) and it then "
          "returned while the cut is held (%d): want not counted (depth 0), or counted and still blocked",
          seen.depth, int(early));
    const ss::ThreadRecord held = ss::ReadThreadRecord(*r1);
    CHECK(!early && held.depth == 1 && held.site == 5 && held.sp == 0x70111000u && held.lr == 0x82111000u,
          "r1 after the seam, cut held: returned %d depth %u site %d sp %08X lr %08X, want 0 1 5 70111000 82111000 "
          "(it saw the cut, counted again, blocked)",
          int(early), held.depth, held.site, held.sp, held.lr);
    ss::CutEnd();
    const bool back = WaitTrue(p->done, 2000);
    CHECK(back && r1->depth == 0, "r1 after CutEnd: returned %d depth %u, want 1 0", int(back), r1->depth);
    ss::test_seams::leave_published.store(nullptr);
    g_hook_release.store(true);
    Finish(p);
  }
  // r2: CutEnd, then the next CutBegin, before the woken leave runs again
  {
    ss::ThreadRecord* const r2 = NewRecord(1, 6, 0x70122000u, 0x82122000u, 2);
    ArmHook(r2);
    ss::test_seams::leave_woken.store(&HoldTarget);
    const bool began = ss::CutBegin();
    CHECK(began, "precondition: r2's first CutBegin returned false, want true");
    LeaveRun* const q = new LeaveRun(r2);
    const bool started = WaitTrue(q->started, 2000);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    CHECK(started && !q->done && r2->depth == 1,
          "precondition: r2 (kind 2, depth 1) in the first cut: started %d returned %d depth %u, want 1 0 1",
          int(started), int(q->done.load()), r2->depth);
    ss::CutEnd();
    const bool woke = WaitTrue(g_hook_in, 2000);
    CHECK(woke, "precondition: r2's leave did not reach the after-wake seam within 2 s of CutEnd");
    const bool again = ss::CutBegin();
    CHECK(again, "precondition: r2's second CutBegin returned false, want true");
    g_hook_release.store(true);
    const bool early = WaitTrue(q->done, 300);
    const ss::ThreadRecord held = ss::ReadThreadRecord(*r2);
    CHECK(!early && held.depth == 1 && held.site == 6 && held.sp == 0x70122000u && held.lr == 0x82122000u,
          "r2 woken by CutEnd, run after the next CutBegin: returned %d depth %u site %d sp %08X lr %08X, want 0 1 6 "
          "70122000 82122000 (it obeys the second cut too)",
          int(early), held.depth, held.site, held.sp, held.lr);
    ss::CutEnd();
    const bool back = WaitTrue(q->done, 2000);
    CHECK(back && r2->depth == 0, "r2 after the second CutEnd: returned %d depth %u, want 1 0", int(back),
          r2->depth);
    ss::test_seams::leave_woken.store(nullptr);
    g_hook_release.store(true);
    Finish(q);
  }
  // r3: a CutBegin refused while a cut is held, from a thread with a record of its own, leaves the owner as it was
  {
    OwnerRun* const owner = new OwnerRun(NewRecord(1, 1, 0x70133000u, 0x82133000u, 1));
    const bool ready = WaitTrue(owner->ready, 2000);
    CHECK(ready && owner->began, "precondition: r3's owner CutBegin: ready %d returned %d, want 1 1", int(ready),
          int(ready && owner->began));
    ss::ThreadRecord* const rx = NewRecord(0, 0, 0, 0, 1);
    t_record = rx;
    const bool refused = !ss::CutBegin();
    t_record = nullptr;
    CHECK(refused, "r3: a second CutBegin (another thread, kind 1 record) while the cut is held returned true, want "
          "false");
    // the cut is still held: a kind 1 leave from depth 1 on a third thread blocks
    ss::ThreadRecord* const ry = NewRecord(1, 1, 0x70144000u, 0x82144000u, 1);
    LeaveRun* const y = new LeaveRun(ry);
    const bool y_started = WaitTrue(y->started, 2000);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    CHECK(y_started && !y->done && ry->depth == 1,
          "r3 after the refused CutBegin, a kind 1 leave: started %d returned %d depth %u, want 1 0 1 (the cut is "
          "still held)", int(y_started), int(y->done.load()), ry->depth);
    owner->go_leave.store(true);
    const bool owner_left = WaitTrue(owner->left, 2000);
    CHECK(owner_left && owner->rec->depth == 0,
          "r3: the owner's own leave from depth 1 after another thread's refused CutBegin: returned %d depth %u, "
          "want 1 0 (still the owner, never gated)",
          int(owner_left), owner->rec->depth);
    if (!owner_left) {
      ss::CutEnd();  // the rescue, as in group q
      WaitTrue(owner->left, 2000);
    }
    owner->go_end.store(true);
    CHECK(WaitTrue(owner->ended, 2000), "r3: the owner's CutEnd did not return within 2 s");
    const bool y_back = WaitTrue(y->done, 2000);
    CHECK(y_back && ry->depth == 0, "r3: the kind 1 leave after CutEnd: returned %d depth %u, want 1 0", int(y_back),
          ry->depth);
    Finish(y);
    if (owner->ended.load()) {
      owner->th.join();
    } else {
      owner->th.detach();
    }
  }
  ss::CutEnd();  // nothing held after the group, whatever failed above
  EndGroup();
}

// ---- modes "cutoff" (groups dc, dd) and "cutoffleave" (group de): the cut gate against Disable (T15s fix 1, ledger
// R204; brief K3; review M1, observation #0953). Disable stores the switch 0 (seq_cst) and then CutEnd loads the
// generation (seq_cst); CutBegin steps the generation (seq_cst), fences and loads the switch (seq_cst); the gated
// leave loads the generation and then the switch. DisableCore is one-way, so each mode runs it once, last.
// The wrong versions and the input that separates each from the right code:
// (dc) the leave loop without its switch tests: a leave that finds a cut held after the switch went off (the window
//      between Disable's store and its CutEnd, made here by storing the switch 0 by hand while a cut is held) waits
//      for that cut instead of returning. dc1 holds the leave at leave_published (the cut begun there), dc2 at
//      leave_woken (woken by one cut's end, run after the next cut's start). The test before depth.store(1) and the
//      one after a wake are redundant with each other on every input here (after a wake the loop reaches the first).
// (dd) CutBegin without its test after the step: a CutBegin that read the switch on, then Disable ran in full (its
//      CutEnd found no cut), then the step: the cut is held after Disable. Made deterministic through the existing
//      current_record seam, which CutBegin calls between its first switch test and its step: the seam runs the real
//      DisableCore once. Seen by the answer and by a kind 1 leave (switch poked on) that a held cut would gate.
// (de) the brief's leaves held at the seams while a cut is held, then the real DisableCore: both return. A guard of
//      DisableCore's cut release; it passes both wrong versions above (DisableCore's CutEnd releases the cut).
// Unmeasured: CutEnd's generation load as seq_cst against relaxed (the same x86 instruction; the order is argued in
// savestate_threads.cpp), and the interleavings no seam reaches (CutBegin's step against DisableCore's CutEnd load).
static void PokeSwitch(uint8_t value) {
  std::atomic_ref<uint8_t>(ss::g_on).store(value, std::memory_order_seq_cst);
}

static std::atomic<bool> g_disable_in_seam{false};
static std::atomic<int> g_disable_ran{0};  // 1 = DisableCore ran inside the seam, 2 = it did nothing
static ss::ThreadRecord* DisablingCurrentRecord() {
  if (g_disable_in_seam.exchange(false)) {
    g_disable_ran = ss::detail::DisableCore(nullptr) ? 1 : 2;
  }
  return t_record;
}

static void RunCutOff() {
  BeginGroup("dc");
  if (!EnableOn("threads_cutoff")) {
    EndGroup();
    return;
  }
  BindFakes();
  t_record = nullptr;  // the driver: a thread with no guest record (owner null)
  // dc1: a kind 1 leave held between its depth store and its generation load; a cut begun; the switch off
  {
    ss::ThreadRecord* const r = NewRecord(1, 7, 0x70155000u, 0x82155000u, 1);
    ArmHook(r);
    ss::test_seams::leave_published.store(&HoldTarget);
    LeaveRun* const run = new LeaveRun(r);
    CHECK(WaitTrue(g_hook_in, 2000), "precondition: dc1's leave did not reach leave_published within 2 s");
    CHECK(ss::CutBegin(), "precondition: dc1's CutBegin returned false, want true");
    PokeSwitch(0);  // Disable's store; its CutEnd has not run
    g_hook_release.store(true);
    const bool back = WaitTrue(run->done, 1000);
    CHECK(back && r->depth == 0,
          "dc1: a leave at leave_published when a cut was held and the switch went off: returned %d depth %u, want "
          "1 0 (it tests the switch before it waits)",
          int(back), r->depth);
    ss::CutEnd();  // as Disable's CutEnd would: a leave the wrong version gated returns now
    WaitTrue(run->done, 2000);
    ss::test_seams::leave_published.store(nullptr);
    PokeSwitch(1);
    Finish(run);
  }
  // dc2: a kind 2 leave gated by cut A, woken by its end, held at leave_woken; cut B begun; the switch off
  {
    ss::ThreadRecord* const r = NewRecord(1, 8, 0x70166000u, 0x82166000u, 2);
    ArmHook(r);
    ss::test_seams::leave_woken.store(&HoldTarget);
    CHECK(ss::CutBegin(), "precondition: dc2's first CutBegin returned false, want true");
    LeaveRun* const run = new LeaveRun(r);
    const bool started = WaitTrue(run->started, 2000);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    CHECK(started && !run->done && r->depth == 1,
          "precondition: dc2 (kind 2, depth 1) in the first cut: started %d returned %d depth %u, want 1 0 1",
          int(started), int(run->done.load()), r->depth);
    ss::CutEnd();
    CHECK(WaitTrue(g_hook_in, 2000), "precondition: dc2's leave did not reach leave_woken within 2 s of CutEnd");
    CHECK(ss::CutBegin(), "precondition: dc2's second CutBegin returned false, want true");
    PokeSwitch(0);
    g_hook_release.store(true);
    const bool back = WaitTrue(run->done, 1000);
    CHECK(back && r->depth == 0,
          "dc2: a leave woken by CutEnd, run after the next CutBegin and after the switch went off: returned %d "
          "depth %u, want 1 0 (it tests the switch after a wake)",
          int(back), r->depth);
    ss::CutEnd();
    WaitTrue(run->done, 2000);
    ss::test_seams::leave_woken.store(nullptr);
    PokeSwitch(1);
    Finish(run);
  }
  ss::CutEnd();  // nothing held after the group, whatever failed above
  EndGroup();

  BeginGroup("dd");
  {
    ss::SetSeams(ss::Seams{nullptr, nullptr, nullptr, &DisablingCurrentRecord, &FakeReadSpLr});
    t_record = nullptr;
    g_disable_in_seam = true;
    const bool began = ss::CutBegin();
    BindFakes();
    CHECK(g_disable_ran.load() == 1 && ss::g_on == 0,
          "precondition: DisableCore inside CutBegin ran %d (want 1), switch %u (want 0)", g_disable_ran.load(),
          unsigned(ss::g_on));
    CHECK(!began, "dd: a CutBegin that read the switch on, then saw Disable run before its step, returned true, want "
          "false (refused)");
    // Whether a cut is held: with the switch poked on, a kind 1 leave from depth 1 returns at once unless one is.
    PokeSwitch(1);
    ss::ThreadRecord* const r = NewRecord(1, 9, 0x70177000u, 0x82177000u, 1);
    LeaveRun* const run = new LeaveRun(r);
    const bool back = WaitTrue(run->done, 2000);
    CHECK(back && r->depth == 0,
          "dd: after that CutBegin, a kind 1 leave from depth 1 (switch poked on): returned %d depth %u, want 1 0 (no "
          "cut held: the generation even)",
          int(back), r->depth);
    if (!back) {
      ss::CutEnd();  // the rescue
      WaitTrue(run->done, 2000);
    }
    Finish(run);
    // its positive control: a cut held (switch poked on) gates the same probe until CutEnd
    CHECK(ss::CutBegin(), "control: CutBegin with the switch poked on returned false, want true");
    ss::ThreadRecord* const rc = NewRecord(1, 9, 0x70188000u, 0x82188000u, 1);
    LeaveRun* const ctl = new LeaveRun(rc);
    const bool ctl_started = WaitTrue(ctl->started, 2000);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    CHECK(ctl_started && !ctl->done, "control: a held cut did not gate the kind 1 probe (returned %d)",
          int(ctl->done.load()));
    ss::CutEnd();
    CHECK(WaitTrue(ctl->done, 2000), "control: the probe did not return after CutEnd");
    Finish(ctl);
    PokeSwitch(0);
  }
  EndGroup();
}

// Two seam holds at once (group de): one per seam, each for its own record.
struct SeamHold {
  std::atomic<ss::ThreadRecord*> target{nullptr};
  std::atomic<bool> fired{false};
  std::atomic<bool> in{false};
  std::atomic<bool> release{false};
};
static SeamHold g_pub_hold;
static SeamHold g_woken_hold;
static void HoldAt(SeamHold& hold) {
  if (t_record == nullptr || t_record != hold.target.load() || hold.fired.exchange(true)) {
    return;
  }
  hold.in.store(true);
  WaitTrue(hold.release, 3000);
}
static void HoldPublished() {
  HoldAt(g_pub_hold);
}
static void HoldWoken() {
  HoldAt(g_woken_hold);
}

static void RunCutOffLeave() {
  BeginGroup("de");
  if (!EnableOn("threads_cutoffleave")) {
    EndGroup();
    return;
  }
  BindFakes();
  t_record = nullptr;
  ss::ThreadRecord* const r2 = NewRecord(1, 11, 0x70199000u, 0x82199000u, 2);
  ss::ThreadRecord* const r1 = NewRecord(1, 10, 0x701AA000u, 0x821AA000u, 1);
  g_woken_hold.target.store(r2);
  g_pub_hold.target.store(r1);
  ss::test_seams::leave_woken.store(&HoldWoken);
  CHECK(ss::CutBegin(), "precondition: de's cut A: CutBegin returned false");
  LeaveRun* const l2 = new LeaveRun(r2);
  const bool started = WaitTrue(l2->started, 2000);
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  CHECK(started && !l2->done && r2->depth == 1, "precondition: de's kind 2 leave not gated by cut A (returned %d)",
        int(l2->done.load()));
  ss::CutEnd();
  CHECK(WaitTrue(g_woken_hold.in, 2000), "precondition: de's kind 2 leave did not reach leave_woken");
  CHECK(ss::CutBegin(), "precondition: de's cut B: CutBegin returned false");
  ss::test_seams::leave_published.store(&HoldPublished);
  LeaveRun* const l1 = new LeaveRun(r1);
  CHECK(WaitTrue(g_pub_hold.in, 2000), "precondition: de's kind 1 leave did not reach leave_published");
  const bool ran = ss::detail::DisableCore(nullptr);
  CHECK(ran && ss::g_on == 0, "precondition: DisableCore ran %d, switch %u", int(ran), unsigned(ss::g_on));
  g_pub_hold.release.store(true);
  g_woken_hold.release.store(true);
  const bool b1 = WaitTrue(l1->done, 2000);
  const bool b2 = WaitTrue(l2->done, 2000);
  CHECK(b1 && r1->depth == 0 && b2 && r2->depth == 0,
        "de: leaves held at leave_published (kind 1) and leave_woken (kind 2) while cut B was held, then DisableCore: "
        "returned %d %d, depths %u %u, want 1 1, 0 0",
        int(b1), int(b2), r1->depth, r2->depth);
  CHECK(!ss::CutBegin(), "de: CutBegin after DisableCore returned true, want false");
  if (!b1 || !b2) {
    ss::CutEnd();  // the rescue
    WaitTrue(l1->done, 2000);
    WaitTrue(l2->done, 2000);
  }
  ss::test_seams::leave_published.store(nullptr);
  ss::test_seams::leave_woken.store(nullptr);
  Finish(l1);
  Finish(l2);
  EndGroup();
}

// ---- mode nest: groups a, f, i, b, k, q, r
static void RunNest() {
  if (!EnableOn("threads_nest")) {
    return;
  }
  BindFakes();

  BeginGroup("a");
  {
    ss::ThreadRecord rec{};
    t_record = &rec;
    t_sp = 0x7001F000u;
    t_lr = 0x82110000u;
    uint32_t seen[5];
    seen[0] = rec.depth;
    rex_savestate_wait_enter(3);
    seen[1] = rec.depth;
    // the inner wait: another site, sp and lr, which must not replace the outer ones
    t_sp = 0x7002E000u;
    t_lr = 0x82220000u;
    rex_savestate_wait_enter(5);
    seen[2] = rec.depth;
    CHECK(rec.site == 3 && rec.sp == 0x7001F000u && rec.lr == 0x82110000u,
          "depth 2: site %d sp %08X lr %08X, want the 0-to-1 step's 3 7001F000 82110000", rec.site, rec.sp, rec.lr);
    const ss::ThreadRecord read = ss::ReadThreadRecord(rec);
    CHECK(read.depth == 2 && read.site == 3 && read.sp == 0x7001F000u && read.lr == 0x82110000u,
          "ReadThreadRecord at depth 2: %u %d %08X %08X, want 2 3 7001F000 82110000", read.depth, read.site, read.sp,
          read.lr);
    rex_savestate_wait_leave();
    seen[3] = rec.depth;
    CHECK(rec.site == 3 && rec.sp == 0x7001F000u && rec.lr == 0x82110000u,
          "depth 1 after the inner leave: site %d sp %08X lr %08X, want 3 7001F000 82110000", rec.site, rec.sp, rec.lr);
    rex_savestate_wait_leave();
    seen[4] = rec.depth;
    CHECK(seen[0] == 0 && seen[1] == 1 && seen[2] == 2 && seen[3] == 1 && seen[4] == 0,
          "depths %u %u %u %u %u, want 0 1 2 1 0", seen[0], seen[1], seen[2], seen[3], seen[4]);
    // a second outer wait takes its own site, sp and lr (the next 0-to-1 step writes them again)
    rex_savestate_wait_enter(5);
    CHECK(rec.depth == 1 && rec.site == 5 && rec.sp == 0x7002E000u && rec.lr == 0x82220000u,
          "a new 0-to-1 step: %u %d %08X %08X, want 1 5 7002E000 82220000", rec.depth, rec.site, rec.sp, rec.lr);
    rex_savestate_wait_leave();
  }
  t_record = nullptr;
  EndGroup();

  BeginGroup("f");
  {
    ss::ThreadRecord rec{};
    t_record = &rec;
    t_sp = 0x7003D000u;
    t_lr = 0x82330000u;
    rex_savestate_wait_leave();
    CHECK(rec.depth == 0, "a leave at depth 0 gave depth %u (0xFFFFFFFF = wrapped), want 0", rec.depth);
    rex_savestate_wait_leave();
    CHECK(rec.depth == 0, "a second leave at depth 0 gave depth %u, want 0", rec.depth);
    rex_savestate_wait_enter(2);
    CHECK(rec.depth == 1 && rec.site == 2 && rec.sp == 0x7003D000u && rec.lr == 0x82330000u,
          "the enter after them: %u %d %08X %08X, want a 0-to-1 step: 1 2 7003D000 82330000", rec.depth, rec.site,
          rec.sp, rec.lr);
    rex_savestate_wait_leave();
    CHECK(rec.depth == 0, "its leave gave depth %u, want 0", rec.depth);
  }
  t_record = nullptr;
  EndGroup();

  BeginGroup("i");
  {
    ss::ThreadRecord rec{};
    t_record = &rec;
    t_sp = 0x7004C000u;
    t_lr = 0x82440000u;
    // the game's form: the two C names, as the game's sites 1 to 5 call them
    void (*const enter)(int) = &rex_savestate_wait_enter;
    void (*const leave)() = &rex_savestate_wait_leave;
    const uint32_t d0 = rec.depth;
    enter(3);
    const uint32_t d1 = rec.depth;
    const int site = rec.site;
    leave();
    const uint32_t d2 = rec.depth;
    CHECK(d0 == 0 && d1 == 1 && d2 == 0 && site == 3, "export pair: depths %u %u %u site %d, want 0 1 0 and 3", d0, d1,
          d2, site);
  }
  t_record = nullptr;
  EndGroup();

  BeginGroup("b");
  {
    // a thread with no record: the seam answers null
    t_record = nullptr;
    rex_savestate_wait_enter(1);
    rex_savestate_wait_leave();
    rex_savestate_wait_leave();
    {
      ss::WaitScope scope(true, 1);
    }
    ss::CountThreadEnd(nullptr);
    CHECK(true, "no record: enter, leave, WaitScope and CountThreadEnd(nullptr) returned (no crash)");
    // no current_record seam at all
    ss::SetSeams(ss::Seams{nullptr, nullptr, nullptr, nullptr, &FakeReadSpLr});
    ss::ThreadRecord rec{};
    t_record = &rec;
    rex_savestate_wait_enter(1);
    CHECK(rec.depth == 0, "no current_record seam: enter gave depth %u, want 0", rec.depth);
    rex_savestate_wait_leave();
    // positive control: the seam bound again, the same thread's record moves
    BindFakes();
    t_sp = 0x7005B000u;
    t_lr = 0x82550000u;
    rex_savestate_wait_enter(1);
    CHECK(rec.depth == 1 && rec.site == 1, "record bound: enter gave depth %u site %d, want 1 1", rec.depth, rec.site);
    rex_savestate_wait_leave();
    // no read_sp_lr seam: the 0-to-1 step writes sp 0 and lr 0
    ss::ThreadRecord rec2{};
    rec2.sp = 0x11111111u;
    rec2.lr = 0x22222222u;
    t_record = &rec2;
    ss::SetSeams(ss::Seams{nullptr, nullptr, nullptr, &FakeCurrentRecord, nullptr});
    rex_savestate_wait_enter(4);
    CHECK(rec2.depth == 1 && rec2.site == 4 && rec2.sp == 0 && rec2.lr == 0,
          "no read_sp_lr seam: %u %d %08X %08X, want 1 4 0 0", rec2.depth, rec2.site, rec2.sp, rec2.lr);
    rex_savestate_wait_leave();
    BindFakes();
  }
  t_record = nullptr;
  EndGroup();

  BeginGroup("k");
  {
    ss::ThreadRecord rec{};
    t_record = &rec;
    t_sp = 0x7006A000u;
    t_lr = 0x82660000u;
    {
      ss::WaitScope scope(true, 4);
      CHECK(rec.depth == 1 && rec.site == 4 && rec.sp == 0x7006A000u, "WaitScope(true, 4): depth %u site %d sp %08X",
            rec.depth, rec.site, rec.sp);
    }
    CHECK(rec.depth == 0, "after WaitScope(true): depth %u, want 0 (leave paired)", rec.depth);
    {
      ss::WaitScope scope(false, 4);
      CHECK(rec.depth == 0, "WaitScope(false) (a poll): depth %u, want 0", rec.depth);
    }
    CHECK(rec.depth == 0, "after WaitScope(false): depth %u, want 0 (no leave without an enter)", rec.depth);
    {
      ss::WaitScope outer(true, 2);
      {
        ss::WaitScope inner(true, 1);
        CHECK(rec.depth == 2 && rec.site == 2, "nested scopes: depth %u site %d, want 2 2", rec.depth, rec.site);
      }
      CHECK(rec.depth == 1, "inner scope ended: depth %u, want 1", rec.depth);
    }
    CHECK(rec.depth == 0, "both ended: depth %u, want 0", rec.depth);
    // A poll scope inside a counted wait on the same thread (review F1: a site 1-5 enter, then an SDK wait with a 0
    // timeout): the poll's end must not leave, so the outer wait stays at depth 1. Only here do WaitScope's own
    // entered_ test and the leave's depth-0 guard disagree; a ~WaitScope that leaves whatever entered_ says gives 0.
    rex_savestate_wait_enter(1);
    {
      ss::WaitScope poll(false, 0);
    }
    CHECK(rec.depth == 1, "a poll scope inside a counted wait: depth %u after its end, want 1 (NOT 0: the poll left)",
          rec.depth);
    rex_savestate_wait_leave();
    CHECK(rec.depth == 0, "the counted wait's leave after the poll: depth %u, want 0", rec.depth);
  }
  t_record = nullptr;
  EndGroup();

  RunCutGate();
  RunGateOrder();
}

// ---- mode kinds: groups c, h (no Enable: pure functions and the kind reader)
struct KindRow {
  uint32_t start;
  uint8_t kind;
};
// ledger R43, D6 (LEDGER.md 1828-1840), copied by hand from the ledger, not from savestate_threads.cpp
static const KindRow kD6[] = {
    {0x827929B0u, 1}, {0x82370638u, 1}, {0x82573A40u, 1}, {0x825689E8u, 1}, {0x8234A160u, 1},
    {0x82374990u, 1}, {0x82573958u, 1}, {0x825414B0u, 1}, {0x823FC5A0u, 2}, {0x82790780u, 2},
    {0x829C96B0u, 2}, {0x829BC8F8u, 2}, {0x829BC980u, 2}, {0x829BC458u, 2}, {0x8275BD18u, 3},
};

// ---- group o (mode kinds): the census leaves out ended threads (T9f, ledger R85). The five records are the probe
// run's shapes (s2g_probe1): the caller alive in a wait (A), an ended file thread whose kind byte says listed (B), the
// alive unlisted start-up thread (C, kind 0: it must stay; T14 refuses a save on it), an ended kind-0 file thread (D)
// and a thread that ended inside a wait (E, depth 1). Expected rows are written from the fixture, not from the code.
struct CensusFixtureRow {
  const char* name;
  uint32_t id, start, kthread;
  ss::ThreadRecord record;
};

static ss::ThreadRecord MakeRecord(uint32_t depth, int site, uint32_t sp, uint32_t lr, uint8_t kind, uint8_t ended) {
  ss::ThreadRecord r{};
  r.depth = depth;
  r.site = site;
  r.sp = sp;
  r.lr = lr;
  r.kind = kind;
  r.ended = ended;
  return r;
}

// T14: the sentinel's ctx_hash is non-zero, so a slot written field by field without ctx_hash keeps 0x8888... and
// CheckRowIs (want 0) sees it; IsSentinel compares it too.
static const ss::ThreadRow kSentinelRow = {0xFFFFFFFFu, 0xEEEEEEEEu, 0xDDDDDDDDu, -2, 0xCCCCCCCCu,
                                           0xBBBBBBBBu, 0xAAu,       0x99999999u, 0x8888888888888888ull};

static bool IsSentinel(const ss::ThreadRow& r) {
  return r.id == kSentinelRow.id && r.start == kSentinelRow.start && r.depth == kSentinelRow.depth &&
         r.site == kSentinelRow.site && r.sp == kSentinelRow.sp && r.lr == kSentinelRow.lr &&
         r.kind == kSentinelRow.kind && r.kthread == kSentinelRow.kthread && r.ctx_hash == kSentinelRow.ctx_hash;
}

// One check per field; each message names the sequence, the slot, the row expected there and the field.
static void CheckRowIs(const char* seq, int slot, const char* row, const ss::ThreadRow& got,
                       const ss::ThreadRow& want) {
  CHECK(got.id == want.id, "%s out[%d] row %s: id %u, want %u (0xFFFFFFFF = sentinel, nothing written)", seq, slot,
        row, got.id, want.id);
  CHECK(got.start == want.start, "%s out[%d] row %s: start %08X, want %08X", seq, slot, row, got.start, want.start);
  CHECK(got.kind == want.kind, "%s out[%d] row %s: kind %u, want %u", seq, slot, row, got.kind, want.kind);
  CHECK(got.depth == want.depth, "%s out[%d] row %s: depth %u, want %u", seq, slot, row, got.depth, want.depth);
  CHECK(got.site == want.site, "%s out[%d] row %s: site %d, want %d", seq, slot, row, got.site, want.site);
  CHECK(got.sp == want.sp, "%s out[%d] row %s: sp %08X, want %08X", seq, slot, row, got.sp, want.sp);
  CHECK(got.lr == want.lr, "%s out[%d] row %s: lr %08X, want %08X", seq, slot, row, got.lr, want.lr);
  CHECK(got.kthread == want.kthread, "%s out[%d] row %s: kthread %08X, want %08X", seq, slot, row, got.kthread,
        want.kthread);
  CHECK(got.ctx_hash == want.ctx_hash, "%s out[%d] row %s: ctx_hash %016llX, want %016llX", seq, slot, row,
        (unsigned long long)got.ctx_hash, (unsigned long long)want.ctx_hash);
}

static void RunCensusAdd() {
  BeginGroup("o");
  const CensusFixtureRow rows[5] = {
      {"A", 6, 0x827929B0u, 0x80075006u, MakeRecord(1, 3, 0x7009D000u, 0x82779000u, 1, 0)},
      {"B", 41, 0x82731758u, 0x80075041u, MakeRecord(0, 0, 0, 0, 1, 1)},
      // C: depth 0 with stale fields from an earlier wait: its row shows site -1, sp 0, lr 0
      {"C", 39, 0x82385A40u, 0x80075039u, MakeRecord(0, 4, 0x700AC000u, 0x82388000u, 0, 0)},
      {"D", 42, 0x82731758u, 0x80075042u, MakeRecord(0, 0, 0, 0, 0, 1)},
      {"E", 7, 0x82370638u, 0x80075007u, MakeRecord(1, 2, 0x700BB000u, 0x82371000u, 1, 1)},
  };
  // Written from the table above by hand (BuildThreadRow's rule: depth 0 gives site -1, sp 0, lr 0).
  // ctx_hash 0: CensusAdd never reads a context (ThreadCensus in the glue fills it after); the sentinel's is not 0.
  const ss::ThreadRow want_a = {6, 0x827929B0u, 1, 3, 0x7009D000u, 0x82779000u, 1, 0x80075006u, 0};
  const ss::ThreadRow want_c = {39, 0x82385A40u, 0, -1, 0, 0, 0, 0x80075039u, 0};

  // Sequence 1: capacity 5, every slot pre-filled with the sentinel.
  {
    ss::ThreadRow out[5];
    for (ss::ThreadRow& r : out) {
      r = kSentinelRow;
    }
    size_t listed = 0, ended = 0;
    for (const CensusFixtureRow& f : rows) {
      ss::CensusAdd(f.id, f.start, f.kthread, f.record, out, 5, &listed, &ended);
    }
    CHECK(listed == 2, "seq1 (capacity 5): listed %zu, want 2 (A and C; 5 = the ended test gone, 3 = row E kept)",
          listed);
    CHECK(ended == 3, "seq1 (capacity 5): ended %zu, want 3 (B, D, E)", ended);
    CheckRowIs("seq1", 0, "A", out[0], want_a);
    CheckRowIs("seq1", 1, "C", out[1], want_c);
    for (int i = 2; i < 5; i++) {
      CHECK(IsSentinel(out[i]), "seq1 out[%d]: no row expected (sentinel), found id %u start %08X (an ended row wrote "
            "a slot)", i, out[i].id, out[i].start);
    }
  }
  // Sequence 2: capacity 1, the same five rows: C is counted but not written (out[1] is past capacity).
  {
    ss::ThreadRow out[5];
    for (ss::ThreadRow& r : out) {
      r = kSentinelRow;
    }
    size_t listed = 0, ended = 0;
    for (const CensusFixtureRow& f : rows) {
      ss::CensusAdd(f.id, f.start, f.kthread, f.record, out, 1, &listed, &ended);
    }
    CHECK(listed == 2, "seq2 (capacity 1): listed %zu, want 2 (above capacity: C counted, not written)", listed);
    CHECK(ended == 3, "seq2 (capacity 1): ended %zu, want 3", ended);
    CheckRowIs("seq2", 0, "A", out[0], want_a);
    CHECK(IsSentinel(out[1]), "seq2 out[1] (one past capacity): sentinel expected, found id %u start %08X", out[1].id,
          out[1].start);
  }
  // Sequence 3: capacity 0, out null, rows A and B: counted only, no write (a write through null crashes here).
  {
    size_t listed = 0, ended = 0;
    ss::CensusAdd(rows[0].id, rows[0].start, rows[0].kthread, rows[0].record, nullptr, 0, &listed, &ended);
    ss::CensusAdd(rows[1].id, rows[1].start, rows[1].kthread, rows[1].record, nullptr, 0, &listed, &ended);
    CHECK(listed == 1, "seq3 (capacity 0, out null, rows A B): listed %zu, want 1 (A)", listed);
    CHECK(ended == 1, "seq3 (capacity 0, out null, rows A B): ended %zu, want 1 (B)", ended);
  }
  EndGroup();
}

// ---- group x (mode kinds): CtxHash (T14; plan R-15 as amended by ledger R182; t14-brief.md P5, P6 (g))
// The register lists are written from context.h's member names, not from the code under test. The pins come from an
// independent model of the brief's rule (np_runs/rbk/scratch/T14/impl/ctxhash_pin.py: FNV-1a 64 over r1, r2, r13-r31,
// f14-f31 as 8 bytes each, v14-v31 and v64-v127 as 16 bytes each; T14 fix 1: then cr2, cr3, cr4 as 4 bytes each,
// np_runs/rbk/scratch/T14/fix1/ctxhash_pin.py), on FillPattern's values below.
#define T14_R(n) &PPCContext::r##n
static PPCRegister PPCContext::* const kGpr[32] = {
    T14_R(0),  T14_R(1),  T14_R(2),  T14_R(3),  T14_R(4),  T14_R(5),  T14_R(6),  T14_R(7),
    T14_R(8),  T14_R(9),  T14_R(10), T14_R(11), T14_R(12), T14_R(13), T14_R(14), T14_R(15),
    T14_R(16), T14_R(17), T14_R(18), T14_R(19), T14_R(20), T14_R(21),
    T14_R(22), T14_R(23), T14_R(24), T14_R(25), T14_R(26), T14_R(27), T14_R(28), T14_R(29), T14_R(30), T14_R(31)};
#undef T14_R
#define T14_F(n) &PPCContext::f##n
static PPCRegister PPCContext::* const kFpr[32] = {
    T14_F(0),  T14_F(1),  T14_F(2),  T14_F(3),  T14_F(4),  T14_F(5),  T14_F(6),  T14_F(7),
    T14_F(8),  T14_F(9),  T14_F(10), T14_F(11), T14_F(12), T14_F(13), T14_F(14), T14_F(15),
    T14_F(16), T14_F(17), T14_F(18), T14_F(19), T14_F(20), T14_F(21),
    T14_F(22), T14_F(23), T14_F(24), T14_F(25), T14_F(26), T14_F(27), T14_F(28), T14_F(29), T14_F(30), T14_F(31)};
#undef T14_F
#define T14_V(n) &PPCContext::v##n
#define T14_V8(a) T14_V(a##0), T14_V(a##1), T14_V(a##2), T14_V(a##3), T14_V(a##4), T14_V(a##5), T14_V(a##6), T14_V(a##7)
#define T14_V10(a) T14_V8(a), T14_V(a##8), T14_V(a##9)
static PPCVRegister PPCContext::* const kVr[128] = {
    T14_V(0),  T14_V(1),  T14_V(2),  T14_V(3),  T14_V(4),  T14_V(5),  T14_V(6),  T14_V(7),  T14_V(8),  T14_V(9),
    T14_V10(1), T14_V10(2), T14_V10(3), T14_V10(4), T14_V10(5), T14_V10(6), T14_V10(7), T14_V10(8), T14_V10(9),
    T14_V10(10), T14_V10(11), T14_V8(12)};
#undef T14_V10
#undef T14_V8
#undef T14_V

// T14 fix 1 (F5, review M-1): the eight CR fields, from context.h's member names.
static PPCCRRegister PPCContext::* const kCr[8] = {&PPCContext::cr0, &PPCContext::cr1, &PPCContext::cr2,
                                                   &PPCContext::cr3, &PPCContext::cr4, &PPCContext::cr5,
                                                   &PPCContext::cr6, &PPCContext::cr7};

static void FillPattern(PPCContext& c) {
  std::memset(static_cast<void*>(&c), 0x5C, sizeof(c));  // every field CtxHash must ignore is non-zero too
  for (uint64_t n = 0; n < 32; n++) {
    (c.*kGpr[n]).u64 = 0xA500000000000000ull | (n * 0x0101010101ull);
    (c.*kFpr[n]).u64 = 0xF600000000000000ull | (n * 0x0203040506ull);
  }
  for (uint32_t n = 0; n < 128; n++) {
    uint8_t* const b = reinterpret_cast<uint8_t*>(&(c.*kVr[n]));
    for (uint32_t j = 0; j < 16; j++) {
      b[j] = uint8_t(n * 13 + j * 7 + 1);
    }
  }
  // T14 fix 1: crN byte j (lt, gt, eq, so) = 0x30 + N * 4 + j (the model's cr(N))
  for (uint32_t n = 0; n < 8; n++) {
    uint8_t* const b = reinterpret_cast<uint8_t*>(&(c.*kCr[n]));
    for (uint32_t j = 0; j < 4; j++) {
      b[j] = uint8_t(0x30 + n * 4 + j);
    }
  }
}

// One changed byte: a register's highest (byte 7: a hash over the low 32 bits misses it), a vector's last (byte 15: a
// hash over one half misses it), any other field's first.
static uint64_t HashWithFlip(const PPCContext& base, void* (*field)(PPCContext&), size_t byte) {
  alignas(0x40) static PPCContext c;
  c = base;
  static_cast<uint8_t*>(field(c))[byte] ^= 0x40;
  return ss::CtxHash(c);
}

static bool InSet(uint32_t n, uint32_t lo, uint32_t hi) { return n >= lo && n <= hi; }

static void RunCtxHash() {
  BeginGroup("x");
  alignas(0x40) static PPCContext base;
  FillPattern(base);
  const uint64_t h0 = ss::CtxHash(base);
  // T14 fix 1 (F5): the pins from the model extended with cr2-cr4 (np_runs/rbk/scratch/T14/fix1/ctxhash_pin.py, its
  // output in ctxhash_pin_out.txt beside it), never from the code under test.
  CHECK(h0 == 0xCB10FB27F443A333ull,
        "CtxHash(pattern) = %016llX, want CB10FB27F443A333 (the model's; without cr2-cr4 FA4CF39FD6976DBF, cr4-cr2 "
        "order 1C6B0264B19ECAB3, CR as raw() u32 436AC6263711C3B9, CR first 5C542240E98A1643)",
        (unsigned long long)h0);
  CHECK(ss::CtxHash(base) == h0, "CtxHash twice on one context: %016llX then %016llX (not pure)",
        (unsigned long long)h0, (unsigned long long)ss::CtxHash(base));
  {
    alignas(0x40) static PPCContext zero;
    std::memset(static_cast<void*>(&zero), 0, sizeof(zero));
    CHECK(ss::CtxHash(zero) == 0x059F580574D67B75ull,
          "CtxHash(all zero) = %016llX, want 059F580574D67B75 (FNV-1a 64 of 1636 zero bytes; 1624 bytes, no CR, "
          "gives 42D482EC259D6005)",
          (unsigned long long)ss::CtxHash(zero));
  }
  static uint32_t s_n = 0;
  // cr0-cr7 (T14 fix 1, F5): in the hash exactly cr2, cr3 and cr4. Byte 3 (so) of each: a hash over fewer than the
  // field's 4 bytes misses it; byte 0 (lt) of cr2 and cr4: the run's first and last field are both in.
  for (uint32_t n = 0; n < 8; n++) {
    s_n = n;
    const uint64_t h = HashWithFlip(base, [](PPCContext& c) -> void* { return &(c.*kCr[s_n]); }, 3);
    const bool want_differ = InSet(n, 2, 4);
    CHECK((h != h0) == want_differ, "cr%u (so) changed: hash %s, want %s", n, h != h0 ? "differs" : "equal",
          want_differ ? "differs" : "equal");
  }
  for (uint32_t n : {2u, 4u}) {
    s_n = n;
    const uint64_t h = HashWithFlip(base, [](PPCContext& c) -> void* { return &(c.*kCr[s_n]); }, 0);
    CHECK(h != h0, "cr%u (lt) changed: hash equal, want differs", n);
  }
  // CensusCtxHash (T14 fix 1, F6, review M-2): the census hashes kind 1 and 2 rows only. The likeliest wrong version
  // (the T14 form: every listed row hashed) gives h0 for kinds 0 and 3 below.
  {
    const uint8_t hashed[] = {1, 2};
    for (uint8_t k : hashed) {
      const uint64_t h = ss::CensusCtxHash(k, &base);
      CHECK(h == h0, "CensusCtxHash(kind %u, pattern) = %016llX, want CtxHash's %016llX", k, (unsigned long long)h,
            (unsigned long long)h0);
    }
    const uint8_t zeroed[] = {0, 3, 4, 0xAA, 0xFF};
    for (uint8_t k : zeroed) {
      const uint64_t h = ss::CensusCtxHash(k, &base);
      CHECK(h == 0, "CensusCtxHash(kind %u, pattern) = %016llX, want 0 (a row of that kind is never parked)", k,
            (unsigned long long)h);
    }
    CHECK(ss::CensusCtxHash(1, nullptr) == 0 && ss::CensusCtxHash(2, nullptr) == 0,
          "CensusCtxHash(kind 1 or 2, no context) not 0");
  }
  // r0-r31: in the hash exactly r1, r2, r13-r31.
  for (uint32_t n = 0; n < 32; n++) {
    s_n = n;
    const uint64_t h = HashWithFlip(base, [](PPCContext& c) -> void* { return &(c.*kGpr[s_n]); }, 7);
    const bool want_differ = n == 1 || n == 2 || InSet(n, 13, 31);
    CHECK((h != h0) == want_differ, "r%u changed: hash %s, want %s", n, h != h0 ? "differs" : "equal",
          want_differ ? "differs" : "equal");
  }
  // f0-f31: in the hash exactly f14-f31.
  for (uint32_t n = 0; n < 32; n++) {
    s_n = n;
    const uint64_t h = HashWithFlip(base, [](PPCContext& c) -> void* { return &(c.*kFpr[s_n]); }, 7);
    const bool want_differ = InSet(n, 14, 31);
    CHECK((h != h0) == want_differ, "f%u changed: hash %s, want %s", n, h != h0 ? "differs" : "equal",
          want_differ ? "differs" : "equal");
  }
  // v0-v127: in the hash exactly v14-v31 and v64-v127.
  for (uint32_t n = 0; n < 128; n++) {
    s_n = n;
    const uint64_t h = HashWithFlip(base, [](PPCContext& c) -> void* { return &(c.*kVr[s_n]); }, 15);
    const bool want_differ = InSet(n, 14, 31) || InSet(n, 64, 127);
    CHECK((h != h0) == want_differ, "v%u changed: hash %s, want %s", n, h != h0 ? "differs" : "equal",
          want_differ ? "differs" : "equal");
  }
  // Every other field: not in the hash.
  struct Other {
    const char* name;
    void* (*field)(PPCContext&);
  };
  const Other others[] = {
      {"lr", [](PPCContext& c) -> void* { return &c.lr; }},
      {"ctr", [](PPCContext& c) -> void* { return &c.ctr; }},
      {"xer", [](PPCContext& c) -> void* { return &c.xer; }},
      {"reserved", [](PPCContext& c) -> void* { return &c.reserved; }},
      {"msr", [](PPCContext& c) -> void* { return &c.msr; }},
      // cr0-cr7: the CR loop above (T14 fix 1)
      {"fpscr", [](PPCContext& c) -> void* { return &c.fpscr; }},
      {"vscr", [](PPCContext& c) -> void* { return &c.vscr; }},
      {"last_indirect_target", [](PPCContext& c) -> void* { return &c.last_indirect_target; }},
  };
  for (const Other& o : others) {
    const uint64_t h = HashWithFlip(base, o.field, 0);
    CHECK(h == h0, "%s changed: hash differs, want equal (not in the hash)", o.name);
  }
  EndGroup();
}

// ---- group nv (mode kinds; T15f, plan R-21, ledger R256): the pure copy and write of the kind-2 set. The set and its
// order are the brief's, written here by hand (r1, r2, r13..r31, f14..f31, v14..v31, v64..v127, cr2..cr4), not read
// from savestate_threads.cpp; FNV-1a 64 below is the documented rule (savestate.h at CtxHash), not the file's Fnv1a.
static bool InNvSetGpr(uint32_t n) { return n == 1 || n == 2 || n >= 13; }
static bool InNvSetFpr(uint32_t n) { return n >= 14; }
static bool InNvSetVr(uint32_t n) { return (n >= 14 && n <= 31) || n >= 64; }
static bool InNvSetCr(uint32_t n) { return n >= 2 && n <= 4; }

static uint64_t TestFnv1a(const uint8_t* p, size_t n) {
  uint64_t h = 0xCBF29CE484222325ull;
  for (size_t i = 0; i < n; i++) {
    h ^= p[i];
    h *= 0x100000001B3ull;
  }
  return h;
}

// Every byte of every member of the set (scramble_set) or of the named others (r0, r3, v0, v32, cr0, lr, ctr) XORed
// with x.
static void Scramble(PPCContext& c, bool set, uint8_t x) {
  auto flip = [x](void* p, size_t n) {
    uint8_t* const b = static_cast<uint8_t*>(p);
    for (size_t i = 0; i < n; i++) {
      b[i] ^= x;
    }
  };
  if (set) {
    for (uint32_t n = 0; n < 32; n++) {
      if (InNvSetGpr(n)) flip(&(c.*kGpr[n]), 8);
      if (InNvSetFpr(n)) flip(&(c.*kFpr[n]), 8);
    }
    for (uint32_t n = 0; n < 128; n++) {
      if (InNvSetVr(n)) flip(&(c.*kVr[n]), 16);
    }
    for (uint32_t n = 0; n < 8; n++) {
      if (InNvSetCr(n)) flip(&(c.*kCr[n]), 4);
    }
  } else {
    flip(&c.r0, 8);
    flip(&c.r3, 8);
    flip(&c.v0, 16);
    flip(&c.v32, 16);
    flip(&c.cr0, 4);
    flip(&c.lr, sizeof(c.lr));
    flip(&c.ctr, sizeof(c.ctr));
  }
}

static void RunNv() {
  BeginGroup("nv");
  static_assert(ss::kNvSetBytes == 1636, "the set's size");
  alignas(0x40) static PPCContext base, now, want;
  FillPattern(base);
  // (a) copy, scramble every member of the set AND the others, write: the set is the saved one again (bytes and hash)
  // and the others keep their scrambled values (the write touches the set only).
  uint8_t buf[ss::kNvSetBytes + 16];
  std::memset(buf, 0xEE, sizeof(buf));
  ss::CopyNvSet(base, buf);
  bool guard = true;
  for (size_t i = ss::kNvSetBytes; i < sizeof(buf); i++) {
    guard = guard && buf[i] == 0xEE;
  }
  CHECK(guard, "CopyNvSet wrote past kNvSetBytes (the 16 guard bytes after the set changed)");
  now = base;
  Scramble(now, true, 0xA5);
  Scramble(now, false, 0x3C);
  want = base;
  Scramble(want, false, 0x3C);
  CHECK(ss::CtxHash(now) != ss::CtxHash(base), "precondition: the scrambled context hashes as the saved one");
  ss::WriteNvSet(now, buf);
  CHECK(ss::CtxHash(now) == ss::CtxHash(base), "(a) after WriteNvSet the hash %016llX, want the saved %016llX",
        (unsigned long long)ss::CtxHash(now), (unsigned long long)ss::CtxHash(base));
  CHECK(std::memcmp(&now, &want, sizeof(PPCContext)) == 0, "(a) after WriteNvSet the context differs from the saved "
        "set plus the scrambled others (a member of the set not written, or a byte outside it written)");
  CHECK(now.r0.u64 != base.r0.u64 && now.r3.u64 != base.r3.u64 && now.lr != base.lr && now.ctr.u64 != base.ctr.u64 &&
            std::memcmp(&now.v0, &base.v0, 16) != 0 && std::memcmp(&now.v32, &base.v32, 16) != 0 &&
            std::memcmp(&now.cr0, &base.cr0, 4) != 0,
        "(a) r0, r3, v0, v32, cr0, lr or ctr was put back by WriteNvSet, want each left scrambled");
  // (b) FNV-1a over the copied bytes equals CtxHash (the interface's equality), and on a second pattern too.
  const uint64_t fb = TestFnv1a(buf, ss::kNvSetBytes);
  CHECK(fb == ss::CtxHash(base), "(b) FNV-1a over the copy %016llX, CtxHash %016llX, want equal",
        (unsigned long long)fb, (unsigned long long)ss::CtxHash(base));
  {
    alignas(0x40) static PPCContext other;
    other = base;
    Scramble(other, true, 0x5A);
    uint8_t b2[ss::kNvSetBytes];
    ss::CopyNvSet(other, b2);
    CHECK(TestFnv1a(b2, sizeof(b2)) == ss::CtxHash(other) && std::memcmp(b2, buf, sizeof(b2)) != 0,
          "(b) a second pattern: FNV-1a over its copy differs from CtxHash, or its copy equals the first");
    // the first 8 bytes are r1's, the next 8 r2's, then r13's (the order, by hand)
    CHECK(std::memcmp(b2, &other.r1, 8) == 0 && std::memcmp(b2 + 8, &other.r2, 8) == 0 &&
              std::memcmp(b2 + 16, &other.r13, 8) == 0 && std::memcmp(b2 + 1636 - 4, &other.cr4, 4) == 0,
          "(b) the copy does not start r1, r2, r13 or does not end with cr4");
  }
  // (c) the kinds: 1 and 2 only
  CHECK(!ss::NvAllowed(0) && ss::NvAllowed(1) && ss::NvAllowed(2) && !ss::NvAllowed(3) && !ss::NvAllowed(4),
        "(c) NvAllowed 0..4 = %d %d %d %d %d, want 0 1 1 0 0", int(ss::NvAllowed(0)), int(ss::NvAllowed(1)),
        int(ss::NvAllowed(2)), int(ss::NvAllowed(3)), int(ss::NvAllowed(4)));
  EndGroup();
}

static void RunKinds() {
  BindFakes();
  BeginGroup("c");
  for (const KindRow& r : kD6) {
    const uint8_t k = ss::KindOfStart(r.start);
    CHECK(k == r.kind, "KindOfStart(%08X) = %u, want %u", r.start, k, r.kind);
  }
  const uint32_t others[] = {0x827929B4u /* next to the main thread's */, 0x82385A40u /* listed: none in a fight */,
                             0x82731758u, 0x12345678u, 0x00000000u /* a host thread's start */};
  for (uint32_t a : others) {
    const uint8_t k = ss::KindOfStart(a);
    CHECK(k == 0, "KindOfStart(%08X) = %u, want 0 (unlisted)", a, k);
  }
  // a host thread with no record: the kind it set (SetHostThreadKind); the timer queue's form
  t_record = nullptr;
  static const char kTl3[] = "tl_kind3";
  static const char kTl2[] = "tl_kind2";
  ss::SetHostThreadKind(3, kTl3);
  CHECK(ss::KindOfCurrentThread() == 3, "no record, SetHostThreadKind(3): KindOfCurrentThread %u, want 3",
        ss::KindOfCurrentThread());
  // T15f (M3): with no record the name is the thread-local's (pointer identity with the setter's literal)
  CHECK(ss::KindNameOfCurrentThread() == kTl3, "no record, SetHostThreadKind(3, name): KindNameOfCurrentThread %s, "
        "want the setter's name", ss::KindNameOfCurrentThread() ? ss::KindNameOfCurrentThread() : "(null)");
  ss::SetHostThreadKind(2, kTl2);
  CHECK(ss::KindOfCurrentThread() == 2, "no record, SetHostThreadKind(2): KindOfCurrentThread %u, want 2",
        ss::KindOfCurrentThread());
  CHECK(ss::KindNameOfCurrentThread() == kTl2, "no record, a second SetHostThreadKind: the name is the second "
        "setter's, want it (got %s)", ss::KindNameOfCurrentThread() ? ss::KindNameOfCurrentThread() : "(null)");
  // T15f (M3): the start table's names, written by hand from the table's comments (main thread, loader, kick
  // thread) and the "guest" default for a start not in the table; the likeliest wrong version (one name for all, or
  // null for unlisted) differs on one of the four.
  {
    const char* const m = ss::KindNameOfStart(0x827929B0u);
    const char* const l = ss::KindNameOfStart(0x823FC5A0u);
    const char* const k = ss::KindNameOfStart(0x8275BD18u);
    const char* const g = ss::KindNameOfStart(0x12345678u);
    CHECK(m && l && k && g && std::strcmp(m, "main") == 0 && std::strcmp(l, "loader") == 0 &&
              std::strcmp(k, "d3d_kick") == 0 && std::strcmp(g, "guest") == 0,
          "KindNameOfStart: main %s loader %s kick %s unlisted %s, want main loader \"d3d_kick\" guest",
          m ? m : "(null)", l ? l : "(null)", k ? k : "(null)", g ? g : "(null)");
    int named = 0;
    for (const KindRow& r : kD6) {
      const char* const n = ss::KindNameOfStart(r.start);
      named += (n != nullptr && n[0] != 0 && std::strcmp(n, "guest") != 0);
    }
    CHECK(named == int(sizeof(kD6) / sizeof(kD6[0])), "KindNameOfStart: %d of the %d table starts have a name of "
          "their own, want all", named, int(sizeof(kD6) / sizeof(kD6[0])));
  }
  // T15f fix 1 (ledger R258, review nit 1): a host thread (start 0) is named "host" at creation, never "guest" (the
  // likeliest wrong version: start 0 falls through to the unlisted default).
  {
    const char* const h = ss::KindNameOfStart(0);
    CHECK(h != nullptr && std::strcmp(h, "host") == 0, "KindNameOfStart(0) = %s, want host", h ? h : "(null)");
  }
  // T15f fix 1 (ledger R258, review 4): no kind name holds a space; a walk of the start table's name column (every
  // row, counted against kD6 so an empty walk fails) and of kHostKindNames (the binds' and scope's names, counted).
  // The likeliest wrong version (a name kept as two words, the d3d kick or the audio worker) fails on its own row.
  {
    size_t rows = 0;
    while (const char* const n = ss::test_seams::KindTableName(rows)) {
      CHECK(n[0] != 0 && std::strchr(n, ' ') == nullptr, "table row %zu's name \"%s\": want one word, no space", rows, n);
      ++rows;
    }
    CHECK(rows == sizeof(kD6) / sizeof(kD6[0]), "the table walk saw %zu rows, want %zu", rows,
          sizeof(kD6) / sizeof(kD6[0]));
    size_t binds = 0;
    for (const char* const n : ss::kHostKindNames) {
      CHECK(n != nullptr && n[0] != 0 && std::strchr(n, ' ') == nullptr, "host kind name \"%s\": want one word, no "
            "space", n ? n : "(null)");
      ++binds;
    }
    CHECK(binds == 8, "kHostKindNames holds %zu names, want 8 (host, guest and the six binds)", binds);
    CHECK(std::strcmp(ss::kNameAudioWorker, "audio_worker") == 0 && std::strcmp(ss::kNameTimerApc, "timer_apc") == 0,
          "bind names: %s %s, want audio_worker timer_apc", ss::kNameAudioWorker, ss::kNameTimerApc);
  }
  // a thread with a record: the record's kind wins over the thread-local, and the census row carries the same kind
  ss::ThreadRecord rec{};
  rec.kind = ss::KindOfStart(0x82370638u);  // as XThread::Create writes it
  t_record = &rec;
  const uint8_t seam_kind = ss::KindOfCurrentThread();
  const ss::ThreadRow row = ss::BuildThreadRow(20, 0x82370638u, ss::ReadThreadRecord(rec).kind, 0x80071000u, rec);
  CHECK(seam_kind == 1 && row.kind == 1, "guest record kind 1 (thread-local 2): seam %u row %u, want 1 1", seam_kind,
        row.kind);
  // a start-0 host thread with a record (ids 1 to 5): the kind its body bound (BindHostThreadKind writes record.kind)
  ss::ThreadRecord host{};
  host.kind = 3;
  static const char kRecName[] = "record_name";
  host.kind_name = kRecName;  // as BindHostThreadKind / XThread::Create store it
  t_record = &host;
  ss::SetHostThreadKind(2, kTl2);  // a different thread-local, to tell the two sources apart
  const uint8_t host_seam = ss::KindOfCurrentThread();
  const ss::ThreadRow host_row = ss::BuildThreadRow(3, 0, ss::ReadThreadRecord(host).kind, 0x80072000u, host);
  CHECK(host_seam == 3 && host_row.kind == 3, "start-0 record kind 3: seam %u row %u, want 3 3", host_seam,
        host_row.kind);
  // T15f (F1): a thread with a record: the record's name wins over the thread-local's (the likeliest wrong version
  // reads the thread-local first and answers "tl_kind2")
  CHECK(ss::KindNameOfCurrentThread() == kRecName, "record kind_name \"record_name\" (thread-local \"tl_kind2\"): "
        "KindNameOfCurrentThread %s, want the record's", ss::KindNameOfCurrentThread() ? ss::KindNameOfCurrentThread()
                                                                                         : "(null)");
  t_record = nullptr;
  ss::SetHostThreadKind(0, nullptr);
  EndGroup();

  BeginGroup("h");
  {
    ss::ThreadRecord r0{};
    r0.depth = 0;
    r0.site = 7;  // stale fields from an earlier wait: a depth-0 row must not show them
    r0.sp = 0x7007F000u;
    r0.lr = 0x82770000u;
    r0.kind = 2;
    const ss::ThreadRow a = ss::BuildThreadRow(11, 0x829BC458u, 2, 0x80073000u, r0);
    CHECK(a.id == 11 && a.start == 0x829BC458u && a.depth == 0 && a.site == -1 && a.sp == 0 && a.lr == 0 &&
              a.kind == 2 && a.kthread == 0x80073000u && a.ctx_hash == 0,
          "depth 0 row: id %u start %08X depth %u site %d sp %08X lr %08X kind %u kthread %08X ctx_hash %016llX, want "
          "11 829BC458 0 -1 0 0 2 80073000 0",
          a.id, a.start, a.depth, a.site, a.sp, a.lr, a.kind, a.kthread, (unsigned long long)a.ctx_hash);
    ss::ThreadRecord r2{};
    r2.depth = 2;
    r2.site = 5;
    r2.sp = 0x7008E000u;
    r2.lr = 0x823FC648u;
    const ss::ThreadRow b = ss::BuildThreadRow(40, 0x823FC5A0u, 2, 0x80074000u, r2);
    CHECK(b.id == 40 && b.start == 0x823FC5A0u && b.depth == 2 && b.site == 5 && b.sp == 0x7008E000u &&
              b.lr == 0x823FC648u && b.kind == 2 && b.kthread == 0x80074000u && b.ctx_hash == 0,
          "depth 2 row: %u %08X %u %d %08X %08X %u %08X %016llX, want 40 823FC5A0 2 5 7008E000 823FC648 2 80074000 0",
          b.id, b.start, b.depth, b.site, b.sp, b.lr, b.kind, b.kthread, (unsigned long long)b.ctx_hash);
  }
  EndGroup();

  RunCensusAdd();
  RunCtxHash();
  RunNv();
}

// ---- mode counts: groups n, g, d, j, m, l
static void RunCounts() {
  // Group n (review F1's twin), before Enable: a heap pass made while the switch is off (the start-up thread's passes
  // run before the removed T9g probe) ends without moving the thread's pass depth, so after Enable an outer pass is the
  // outermost one. The likeliest wrong ~HeapPass (it leaves whatever active_ says) wraps the depth below 0: then the
  // outer pass is not counted and the inner one is, which the two different counters tell apart (a single counter
  // would read 1 either way).
  BeginGroup("n");
  CHECK(ss::g_on == 0, "precondition: the switch is on as the process starts");
  {
    ss::HeapPass off_pass;
    off_pass.Count(ss::Counter::kVaAlloc);
  }
  if (!EnableOn("threads_counts")) {
    EndGroup();
    return;
  }
  BindFakes();
  {
    ss::FrameCounts c{};
    ss::TakeCounts(&c);
    CHECK(SumAll(c) == 0, "precondition: counts after the off pass and Enable sum to %u, want 0", SumAll(c));
    {
      ss::HeapPass outer;
      {
        ss::HeapPass inner;
        inner.Count(ss::Counter::kPaAlloc);
      }
      outer.Count(ss::Counter::kVaAlloc);
    }
    ss::TakeCounts(&c);
    CHECK(c.va_alloc == 1 && c.pa_alloc == 0 && SumAll(c) == 1,
          "an outer pass after an off pass: va_alloc %u pa_alloc %u (sum %u), want 1 0 (1) (NOT 0 1: the inner pass "
          "counted, the depth wrapped)",
          c.va_alloc, c.pa_alloc, SumAll(c));
  }
  EndGroup();

  BeginGroup("g");
  {
    ss::FrameCounts c{};
    ss::TakeCounts(&c);  // start from zero (nothing counted yet in this process; shown by the sum)
    CHECK(SumAll(c) == 0, "precondition: counts before the group sum to %u", SumAll(c));
    for (int i = 0; i < 12; i++) {
      for (int n = 0; n <= i; n++) {
        ss::Count(ss::Counter(i));  // counter i counted i + 1 times
      }
    }
    ss::TakeCounts(&c);
    for (int i = 0; i < 12; i++) {
      CHECK(Field(c, i) == uint32_t(i + 1), "Counter %d: field %s = %u, want %d", i, kFieldNames[i], Field(c, i),
            i + 1);
    }
    for (int i = 0; i < 12; i++) {
      reinterpret_cast<uint32_t*>(&c)[i] = 0xA5A5A5A5u;
    }
    ss::TakeCounts(&c);
    CHECK(SumAll(c) == 0, "a second TakeCounts with nothing between: sum %u, want 0", SumAll(c));
  }
  EndGroup();

  BeginGroup("d");
  {
    constexpr int kPerWriter = 500000;
    std::atomic<int> finished{0};
    std::atomic<bool> go{false};
    auto writer = [&]() {
      while (!go.load()) {
      }
      for (int i = 0; i < kPerWriter; i++) {
        ss::Count(ss::Counter::kPaFree);
      }
      finished.fetch_add(1);
    };
    uint64_t sum = 0;
    uint32_t takes = 0, nonzero_takes = 0;
    std::thread w1(writer), w2(writer);
    go.store(true);
    while (finished.load() < 2) {  // bounded by the writers' count, not by time
      ss::FrameCounts c{};
      ss::TakeCounts(&c);
      sum += c.pa_free;
      takes++;
      nonzero_takes += c.pa_free != 0;
    }
    w1.join();
    w2.join();
    ss::FrameCounts last{};
    ss::TakeCounts(&last);
    sum += last.pa_free;
    CHECK(sum == 1000000, "every take plus the last: %" PRIu64 ", want 1000000 (%u takes)", sum, takes);
    CHECK(nonzero_takes >= 2, "precondition: only %u of %u takes overlapped the writers (no contention shown)",
          nonzero_takes, takes);
    CHECK(SumAll(last) - last.pa_free == 0, "the other fields moved: sum %u", SumAll(last) - last.pa_free);
  }
  EndGroup();

  BeginGroup("j");
  {
    ss::ThreadRecord rec{};
    const bool first = ss::MarkThreadEnded(&rec);
    const bool second = ss::MarkThreadEnded(&rec);
    const bool third = ss::MarkThreadEnded(&rec);
    CHECK(first && !second && !third, "MarkThreadEnded: %d %d %d, want 1 0 0", first, second, third);
    ss::ThreadRecord two_paths{};
    ss::CountThreadEnd(&two_paths);  // e.g. Exit
    ss::CountThreadEnd(&two_paths);  // e.g. ~XThread afterwards
    ss::ThreadRecord other{};
    ss::CountThreadEnd(&other);
    ss::CountThreadEnd(nullptr);
    ss::FrameCounts c{};
    ss::TakeCounts(&c);
    CHECK(c.thr_end == 2 && SumAll(c) == 2, "two threads, one ended on two paths: thr_end %u (sum %u), want 2 (2)",
          c.thr_end, SumAll(c));
  }
  EndGroup();

  BeginGroup("m");
  {
    {
      ss::HeapPass outer;
      {
        ss::HeapPass inner;  // e.g. PhysicalHeap::Alloc's BaseHeap::AllocFixed
        inner.Count(ss::Counter::kPaAlloc);
      }
      outer.Count(ss::Counter::kPaAlloc);
    }
    ss::FrameCounts c{};
    ss::TakeCounts(&c);
    CHECK(c.pa_alloc == 1 && SumAll(c) == 1, "outer + inner pass: pa_alloc %u (sum %u), want 1 (1)", c.pa_alloc,
          SumAll(c));
    {
      ss::HeapPass single;  // the depth went back to 0: the next request counts again
      single.Count(ss::Counter::kVaFree);
    }
    ss::TakeCounts(&c);
    CHECK(c.va_free == 1 && SumAll(c) == 1, "the next request: va_free %u (sum %u), want 1 (1)", c.va_free,
          SumAll(c));
  }
  EndGroup();

  BeginGroup("l");
  {
    // the detector's count reaches TakeCounts (ruling K6): one a page counted, none for a page the log does not keep
    const uint32_t watched = 0x40010u, other = 0x40020u;
    bool ok = CommitPage(HostOf(g_space, watched << 12)) && CommitPage(HostOf(g_space, (watched + 1) << 12)) &&
              CommitPage(HostOf(g_space, other << 12));
    CHECK(ok, "precondition: pages could not be committed");
    ss::Start(10);
    ss::Watch(watched, 2);
    ss::Boundary(1);
    ss::FrameCounts c{};
    ss::TakeCounts(&c);
    // 2 pages
    ss::DetectorNoteSlow(HostOf(g_space, (watched << 12) + 0xFF0u), 0x20, ss::DetectorSite::kCpEventWriteExt);
    ss::DetectorNoteSlow(HostOf(g_space, other << 12), 4, ss::DetectorSite::kCpEventWriteExt);  // not kept
    const ss::DetectorStats st = ss::DetectorFrameStats(1);
    ss::TakeCounts(&c);
    CHECK(st.count == 2, "precondition: DetectorFrameStats(1).count %u, want 2", st.count);
    CHECK(c.detector == 2 && SumAll(c) == 2, "detector %u (sum %u), want 2 (2): the same unit as DetectorStats.count",
          c.detector, SumAll(c));
  }
  EndGroup();

  // ---- group e2 (T15f, plan M3): a kind-3 miss under HostThreadKindScope on a thread with no record names its
  // thread: the real kind and name readers bound as the glue binds them (EnableFor), the record seam the fake
  // (null on the new thread). The log is still started from group l, frame 1 open, the two pages watched.
  BeginGroup("e2");
  {
    static const char kScopeName[] = "timer_apc_scope";
    ss::SetSeams(ss::Seams{&ss::KindOfCurrentThread, nullptr, nullptr, &FakeCurrentRecord, &FakeReadSpLr,
                           &ss::KindNameOfCurrentThread});
    const uint32_t watched = 0x40010u;
    ss::Boundary(2);
    std::thread th([&] {
      t_record = nullptr;
      ss::SetHostThreadKind(1, "before_the_scope");
      ss::HostThreadKindScope scope(3, kScopeName);
      rex_savestate_miss((watched << 12) + 0x40u, 4);
    });
    th.join();
    const ss::LogStats s = ss::FrameStats(2);
    CHECK(s.kind3_miss == 1, "precondition: kind3_miss %u in frame 2, want 1", s.kind3_miss);
    CHECK(s.kind3_page == watched && s.kind3_thread == kScopeName, "(e2) kind3_page %05X kind3_thread %s, want %05X "
          "and the scope's name", s.kind3_page, s.kind3_thread ? s.kind3_thread : "(null)", watched);
    BindFakes();
  }
  EndGroup();

  // ---- group nvd (T15f, plan R-21 (d)): CutHeldByCaller: false with no record and no cut (owner null equals the
  // caller's null record at rest: the generation decides), false for a cut another record owns (and for a caller with
  // no record then), true for the owner, false again after CutEnd.
  BeginGroup("nvd");
  {
    ss::ThreadRecord a{}, b{};
    a.kind = 1;
    b.kind = 2;
    t_record = nullptr;
    CHECK(!ss::CutHeldByCaller(), "(d) no cut, no record: CutHeldByCaller true, want false");
    t_record = &a;
    CHECK(!ss::CutHeldByCaller(), "(d) no cut, a record: CutHeldByCaller true, want false");
    const bool began = ss::CutBegin();
    CHECK(began, "precondition: CutBegin (switch on, no cut held) returned false");
    CHECK(ss::CutHeldByCaller(), "(d) the owner (record a) inside its cut: CutHeldByCaller false, want true");
    t_record = &b;
    CHECK(!ss::CutHeldByCaller(), "(d) record b, the cut owned by record a: CutHeldByCaller true, want false");
    t_record = nullptr;
    CHECK(!ss::CutHeldByCaller(), "(d) no record, the cut owned by record a: CutHeldByCaller true, want false");
    t_record = &a;
    ss::CutEnd();
    CHECK(!ss::CutHeldByCaller(), "(d) record a after CutEnd: CutHeldByCaller true, want false");
    t_record = nullptr;
    const bool began2 = ss::CutBegin();  // a caller with no record claims null
    CHECK(began2 && ss::CutHeldByCaller(), "(d) no record, its own cut: began %d CutHeldByCaller %d, want 1 1",
          int(began2), int(ss::CutHeldByCaller()));
    ss::CutEnd();
    CHECK(!ss::CutHeldByCaller(), "(d) no record after CutEnd: CutHeldByCaller true, want false");
  }
  EndGroup();
}

struct ModeRun {
  const char* mode;
  std::vector<std::string> groups;
};

static const ModeRun kRuns[] = {
    {"off", {"e"}},
    {"nest", {"a", "f", "i", "b", "k", "q", "r"}},
    {"kinds", {"c", "h", "o", "x", "nv"}},
    {"counts", {"n", "g", "d", "j", "m", "l", "e2", "nvd"}},
    {"cutoff", {"dc", "dd"}},
    {"cutoffleave", {"de"}},
};

static int RunDriver(const char* self, const char* only) {
  int checks = 0, failures = 0;
  for (const ModeRun& run : kRuns) {
    if (only && std::strcmp(only, run.mode) != 0) {
      continue;
    }
    const std::string command = std::string("\"\"") + self + "\" " + run.mode + "\"";
    FILE* pipe = _popen(command.c_str(), "r");
    if (!pipe) {
      std::printf("FAIL [driver] could not start mode %s\n", run.mode);
      failures++;
      continue;
    }
    char line[1024];
    int child_checks = -1, child_failures = -1, child_fail_lines = 0;
    char child_groups[256] = {};
    while (std::fgets(line, sizeof(line), pipe)) {
      std::fputs(line, stdout);
      child_fail_lines += std::strncmp(line, "FAIL [", 6) == 0;
      std::sscanf(line, "RESULT checks=%d failures=%d groups=%255s", &child_checks, &child_failures, child_groups);
    }
    const int code = _pclose(pipe);
    std::printf("CHILD %s exit %d\n", run.mode, code);
    if (child_checks < 0) {
      std::printf("FAIL [driver] mode %s printed no RESULT line (crashed?)\n", run.mode);
      failures += 1 + child_fail_lines;
    } else {
      checks += child_checks;
      failures += child_failures;
      if (code != 0 && child_failures == 0) {
        std::printf("FAIL [driver] mode %s exit %d with no failure counted\n", run.mode, code);
        failures++;
      }
    }
    const std::string done = std::string(",") + child_groups + ",";
    for (const std::string& g : run.groups) {
      if (done.find("," + g + ",") == std::string::npos) {
        std::printf("FAIL [driver] group %s did not run\n", g.c_str());
        failures++;
      }
    }
  }
  std::printf("savestate_threads: %d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) {
    return RunDriver(argv[0], nullptr);
  }
  const std::string mode = argv[1];
  if (mode == "only" && argc >= 3) {
    return RunDriver(argv[0], argv[2]);
  }
  if (mode == "off") {
    RunOff();
  } else if (mode == "nest") {
    RunNest();
  } else if (mode == "kinds") {
    RunKinds();
  } else if (mode == "counts") {
    RunCounts();
  } else if (mode == "cutoff") {
    RunCutOff();
  } else if (mode == "cutoffleave") {
    RunCutOffLeave();
  } else {
    std::printf("unknown mode %s\n", mode.c_str());
    return 2;
  }
  std::printf("RESULT checks=%d failures=%d groups=%s\n", g_checks, g_failures,
              g_groups_done.empty() ? "-" : g_groups_done.c_str());
  return g_failures == 0 ? 0 : 1;
}
