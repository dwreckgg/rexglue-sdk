// Host test for rex::savestate T11s: the memory and thread observers' delivery rules (savestate_observe.cpp; plan
// G2-I; ledger R119, rulings TS3, TS6, TS7; brief t11s-brief.md S3, S5 and A1 (f)-(j)).
//
// Run through run_savestate_observe_test.bat. With no argument the exe is the driver: it starts itself once for each
// mode, so every check sees the state production code made (there is no test-only reset). Mode "off" starts with the
// switch as the process starts (never set) and calls Enable half way (group f); mode "on" calls Enable first (groups
// g, h, i, j; and k, the free events' page range, a pure function: T11s fix 1). The driver prints every child
// line, then "savestate_observe: N checks, F failures", and exits non-zero when F is not 0, when a child crashed,
// or when a check group did not run.
//
// The read_sp_lr seam is a fake (two thread-locals the test sets, so each thread answers its own values). The DLL
// sites that call the notes (xboxkrnl_memory.cpp, xthread.cpp) and the glue's real seam are wiring: shown by T11's
// run and the review, not here (brief S6).

#define _CRT_SECURE_NO_WARNINGS  // sscanf in the driver
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN

#include <rex/memory/virtual_memory.h>
#include <rex/savestate.h>
#include <rex/types.h>

#include <windows.h>

#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <latch>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "savestate_test_space.h"

// The detector's log part (savestate_log.cpp), declared as savestate_announce.cpp declares it (no header has it).
namespace rex::savestate::detail {
void DetectorCount(uint32_t key, uint32_t thread, DetectorSite site);
}  // namespace rex::savestate::detail

static Space g_space;

// ---- the fake seam: each thread's own sp and lr
static thread_local uint32_t t_sp = 0;
static thread_local uint32_t t_lr = 0;

static void FakeReadSpLr(uint32_t* sp, uint32_t* lr) {
  *sp = t_sp;
  *lr = t_lr;
}

static void BindFakeSeam() {
  ss::SetSeams(ss::Seams{nullptr, nullptr, nullptr, nullptr, &FakeReadSpLr});
}

static void UnbindSeams() {
  ss::SetSeams(ss::Seams{});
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

// ---- the recording observers. A second thread's events are read only after it was joined.
static std::vector<ss::MemEvent> g_mem;
static std::vector<std::thread::id> g_mem_thread;
static std::vector<ss::ThreadEvent> g_thr;
static std::vector<std::thread::id> g_thr_thread;
static int g_mem_other = 0;
static int g_thr_other = 0;

static void MemObs(const ss::MemEvent& e) {
  g_mem.push_back(e);
  g_mem_thread.push_back(std::this_thread::get_id());
}

static void ThrObs(const ss::ThreadEvent& e) {
  g_thr.push_back(e);
  g_thr_thread.push_back(std::this_thread::get_id());
}

static void MemObsOther(const ss::MemEvent&) {
  g_mem_other++;
}

static void ThrObsOther(const ss::ThreadEvent&) {
  g_thr_other++;
}

static void ClearLogs() {
  g_mem.clear();
  g_mem_thread.clear();
  g_thr.clear();
  g_thr_thread.clear();
  g_mem_other = 0;
  g_thr_other = 0;
}

static bool MemIs(const ss::MemEvent& e, uint8_t op, uint32_t base, uint32_t size, uint32_t flags, uint32_t lr,
                  uint32_t r1, uint32_t thread_id) {
  const bool ok = e.op == op && e.base == base && e.size == size && e.flags == flags && e.lr == lr && e.r1 == r1 &&
                  e.thread_id == thread_id;
  if (!ok) {
    std::printf("  MemEvent op %u base %08X size %08X flags %08X lr %08X r1 %08X thread_id %u; want op %u base %08X "
                "size %08X flags %08X lr %08X r1 %08X thread_id %u\n",
                unsigned(e.op), e.base, e.size, e.flags, e.lr, e.r1, e.thread_id, unsigned(op), base, size, flags, lr,
                r1, thread_id);
  }
  return ok;
}

static bool ThrIs(const ss::ThreadEvent& e, uint8_t op, uint32_t id, uint32_t start, uint32_t lo, uint32_t hi) {
  const bool ok = e.op == op && e.id == id && e.start == start && e.stack_lo == lo && e.stack_hi == hi;
  if (!ok) {
    std::printf("  ThreadEvent op %u id %u start %08X stack %08X-%08X; want op %u id %u start %08X stack %08X-%08X\n",
                unsigned(e.op), e.id, e.start, e.stack_lo, e.stack_hi, unsigned(op), id, start, lo, hi);
  }
  return ok;
}

static uint32_t TakeThrEnd() {
  ss::FrameCounts c{};
  ss::TakeCounts(&c);
  return c.thr_end;
}

// T11 fix 2: the event's order stamp (MemEvent::seq), compared on its own so MemIs's callers above stay as they were.
static bool SeqIs(const ss::MemEvent& e, uint64_t seq) {
  if (e.seq != seq) {
    std::printf("  MemEvent seq %016" PRIX64 ", want %016" PRIX64 "\n", e.seq, seq);
    return false;
  }
  return true;
}

// Every note once, with values no other call uses.
static void CallEveryNote(ss::ThreadRecord* record) {
  ss::NoteMemory(1, 0x40000000u, 0x10000u, 0x3000u, 7, 0x100000001ull);
  ss::NoteMemory(2, 0x40010000u, 0x2000u, 0x4000u, 7, 0x100000002ull);
  ss::NoteMemory(3, 0xA0100000u, 0x5000u, 0x404u, 7, 0x100000003ull);
  ss::NoteMemory(4, 0xA0100000u, 0x5000u, 0x0u, 7, 0x100000004ull);
  ss::NoteThreadCreated(9, 0x82370638u, 0x70010000u, 0x70020000u);
  ss::NoteThreadEnded(record, 9, 0x82370638u, 0x70010000u, 0x70020000u);
}

// ---- mode off: group sn (T11 fix 2), then group f
static void RunOff() {
  // sn: with the switch off a MemEventScope does nothing (Stamp() 0 though a stamp was taken inside it), and the
  // counter still moves (TakeMemSeq is taken on every heap change, switch or not). Before f, which turns it on.
  BeginGroup("sn");
  {
    CHECK(ss::g_on == 0, "precondition: the switch is on as the process starts");
    const uint64_t before = ss::CurrentMemSeq();
    ss::MemEventScope scope;
    const uint64_t taken = ss::detail::TakeMemSeq();
    CHECK(taken > before && ss::CurrentMemSeq() == taken,
          "switch off: TakeMemSeq gave %" PRIu64 " after CurrentMemSeq %" PRIu64 ", then CurrentMemSeq %" PRIu64,
          taken, before, ss::CurrentMemSeq());
    CHECK(scope.Stamp() == 0, "switch off: the scope's stamp is %" PRIu64 ", want 0 (a scope opened with the switch "
          "off does nothing)", scope.Stamp());
  }
  EndGroup();

  BeginGroup("f");
  // Read before anything else of the test ran: the switch as the process starts.
  CHECK(ss::g_on == 0 && ss::Map() == nullptr, "precondition: the switch is on as the process starts");
  ClearLogs();
  BindFakeSeam();
  t_sp = 0x7000FF00u;
  t_lr = 0x82001234u;
  ss::SetMemObserver(&MemObs);
  ss::SetThreadObserver(&ThrObs);
  ss::ThreadRecord rec{};
  CallEveryNote(&rec);
  CHECK(g_mem.empty() && g_thr.empty(), "g_on 0: %zu memory and %zu thread events delivered, want 0 and 0",
        g_mem.size(), g_thr.size());
  CHECK(rec.ended == 0, "g_on 0: the ended note marked the record (CountThreadEnd marks nothing while off)");
  if (!EnableOn("observe_off")) {
    EndGroup();
    return;
  }
  // g_on 1, no observer: nothing is delivered; the ended note still marks and counts, as CountThreadEnd does.
  ss::SetMemObserver(nullptr);
  ss::SetThreadObserver(nullptr);
  TakeThrEnd();
  ss::ThreadRecord rec2{};
  CallEveryNote(&rec2);
  CHECK(g_mem.empty() && g_thr.empty(), "g_on 1, no observer: %zu memory and %zu thread events reached a cleared "
        "observer", g_mem.size(), g_thr.size());
  CHECK(rec2.ended == 1 && TakeThrEnd() == 1, "g_on 1, no observer: the ended note did not mark and count once");
  // The positive control: the same calls with the observers set deliver (so the zeros above are the gates').
  ss::SetMemObserver(&MemObs);
  ss::SetThreadObserver(&ThrObs);
  ss::ThreadRecord rec3{};
  CallEveryNote(&rec3);
  CHECK(g_mem.size() == 4 && g_thr.size() == 2, "positive control (g_on 1, observers set): %zu memory and %zu thread "
        "events, want 4 and 2", g_mem.size(), g_thr.size());
  ss::SetMemObserver(nullptr);
  ss::SetThreadObserver(nullptr);
  EndGroup();
}

// ---- mode on: groups g, h, i, j
static bool g_lock_free_in_observer = false;
static int g_lock_observer_calls = 0;

static bool TryLockFromAnotherThread() {
  bool got = false;
  std::thread([&] { got = ss::TryLockLogForTest(); }).join();
  return got;
}

static void LockMemObs(const ss::MemEvent&) {
  g_lock_observer_calls++;
  g_lock_free_in_observer = TryLockFromAnotherThread() && g_lock_free_in_observer;
}

static void LockThrObs(const ss::ThreadEvent&) {
  g_lock_observer_calls++;
  g_lock_free_in_observer = TryLockFromAnotherThread() && g_lock_free_in_observer;
}

static int g_control_calls = 0;
static bool g_control_got = true;

static bool ControlProtectSeam() {  // called by Load under the log lock, exclusive
  g_control_calls++;
  g_control_got = TryLockFromAnotherThread();
  return false;
}

static void RunOn() {
  const bool on = EnableOn("observe_on");

  BeginGroup("g");
  if (on) {
    // Each op once with the fields given; lr and r1 from the seam on the calling thread (values not 0, lr != r1, so
    // a swap shows); then the seam unset gives 0 and 0.
    ClearLogs();
    BindFakeSeam();
    t_sp = 0x7000FF00u;
    t_lr = 0x82001234u;
    ss::SetMemObserver(&MemObs);
    // seq values above 32 bits and each different, so a dropped, swapped or truncated stamp shows (T11 fix 2).
    ss::NoteMemory(1, 0x40000000u, 0x10000u, 0x00003000u, 11, 0x200000011ull);
    ss::NoteMemory(2, 0x40010000u, 0x00002000u, 0x00004000u, 12, 0x300000012ull);
    ss::NoteMemory(3, 0xA0100000u, 0x00005000u, 0x00000404u, 13, 0x400000013ull);
    ss::NoteMemory(4, 0xA0200000u, 0x00006000u, 0x00000001u, 14, 0x500000014ull);
    CHECK(g_mem.size() == 4, "%zu memory events for 4 notes, want 4", g_mem.size());
    if (g_mem.size() == 4) {
      CHECK(MemIs(g_mem[0], 1, 0x40000000u, 0x10000u, 0x3000u, 0x82001234u, 0x7000FF00u, 11), "op 1 event's fields");
      CHECK(MemIs(g_mem[1], 2, 0x40010000u, 0x2000u, 0x4000u, 0x82001234u, 0x7000FF00u, 12), "op 2 event's fields");
      CHECK(MemIs(g_mem[2], 3, 0xA0100000u, 0x5000u, 0x404u, 0x82001234u, 0x7000FF00u, 13), "op 3 event's fields");
      CHECK(MemIs(g_mem[3], 4, 0xA0200000u, 0x6000u, 0x1u, 0x82001234u, 0x7000FF00u, 14), "op 4 event's fields");
      CHECK(SeqIs(g_mem[0], 0x200000011ull) && SeqIs(g_mem[1], 0x300000012ull) && SeqIs(g_mem[2], 0x400000013ull) &&
                SeqIs(g_mem[3], 0x500000014ull),
            "an event's seq is not the seq its note was given (T11 fix 2)");
      bool here = true;
      for (const std::thread::id& id : g_mem_thread) {
        here = here && id == std::this_thread::get_id();
      }
      CHECK(here, "an event was delivered on another thread than the caller's");
    }
    // On a second thread with its own seam values: delivered there, with that thread's lr and r1.
    std::thread::id other_id;
    std::thread([&] {
      other_id = std::this_thread::get_id();
      t_sp = 0x7100AA00u;
      t_lr = 0x82005678u;
      ss::NoteMemory(1, 0x40020000u, 0x1000u, 0x1000u, 15, 0x600000015ull);
    }).join();
    CHECK(g_mem.size() == 5 && g_mem_thread.size() == 5 && g_mem_thread[4] == other_id,
          "a note on a second thread: not delivered once on that thread (%zu events)", g_mem.size());
    if (g_mem.size() == 5) {
      CHECK(MemIs(g_mem[4], 1, 0x40020000u, 0x1000u, 0x1000u, 0x82005678u, 0x7100AA00u, 15),
            "the second thread's event: not its own lr and r1");
    }
    UnbindSeams();
    ss::NoteMemory(2, 0x40030000u, 0x3000u, 0x8000u, 16, 0x700000016ull);
    CHECK(g_mem.size() == 6, "seam unset: %zu events, want 6", g_mem.size());
    if (g_mem.size() == 6) {
      CHECK(MemIs(g_mem[5], 2, 0x40030000u, 0x3000u, 0x8000u, 0, 0, 16), "seam unset: lr and r1 not 0 and 0");
    }
    ss::SetMemObserver(nullptr);
  }
  EndGroup();

  BeginGroup("h");
  if (on) {
    // Created once with its fields; ended ONCE for a record ended twice; the counter as CountThreadEnd moves it.
    ClearLogs();
    BindFakeSeam();
    ss::SetThreadObserver(&ThrObs);
    ss::NoteThreadCreated(21, 0x82573A40u, 0x70100000u, 0x70140000u);
    CHECK(g_thr.size() == 1, "%zu events for one created note, want 1", g_thr.size());
    if (g_thr.size() == 1) {
      CHECK(ThrIs(g_thr[0], 1, 21, 0x82573A40u, 0x70100000u, 0x70140000u), "created event's fields");
      CHECK(g_thr_thread[0] == std::this_thread::get_id(), "created event delivered on another thread");
    }
    TakeThrEnd();
    // The reference: CountThreadEnd on a record ended twice counts 1.
    ss::ThreadRecord ref{};
    ss::CountThreadEnd(&ref);
    ss::CountThreadEnd(&ref);
    const uint32_t ref_count = TakeThrEnd();
    CHECK(ref_count == 1, "precondition: CountThreadEnd twice counted %u, want 1", ref_count);
    ss::ThreadRecord rec{};
    ss::NoteThreadEnded(&rec, 21, 0x82573A40u, 0x70100000u, 0x70140000u);
    const uint32_t first = TakeThrEnd();
    ss::NoteThreadEnded(&rec, 21, 0x82573A40u, 0x70100000u, 0x70140000u);  // a registered-but-ended thread (0880)
    const uint32_t second = TakeThrEnd();
    CHECK(first == 1 && second == 0, "ended note: counted %u then %u, want 1 then 0 (CountThreadEnd's)", first, second);
    CHECK(rec.ended == 1, "ended note: the record not marked");
    CHECK(g_thr.size() == 2, "%zu events after created + two ended notes on one record, want 2", g_thr.size());
    if (g_thr.size() == 2) {
      CHECK(ThrIs(g_thr[1], 2, 21, 0x82573A40u, 0x70100000u, 0x70140000u), "ended event's fields");
    }
    // A record CountThreadEnd already marked: no event, no count. A null record: no event, no count (as
    // CountThreadEnd, which does nothing for null).
    ss::ThreadRecord marked{};
    ss::CountThreadEnd(&marked);
    TakeThrEnd();
    ss::NoteThreadEnded(&marked, 22, 0x82370638u, 0x70200000u, 0x70240000u);
    ss::NoteThreadEnded(nullptr, 23, 0x82370638u, 0x70300000u, 0x70340000u);
    CHECK(g_thr.size() == 2 && TakeThrEnd() == 0,
          "a marked record and a null record: %zu events (want 2), or a count", g_thr.size());
    ss::SetThreadObserver(nullptr);
  }
  EndGroup();

  BeginGroup("i");
  if (on) {
    // The lock rule: inside each observer the page log's lock can be taken exclusively (tried from another thread,
    // which fails while any thread holds it). The control: the same try made inside a seam Load calls under the lock
    // fails, so the try can see the lock held.
    ss::Start(3);
    ss::SetSeams(ss::Seams{nullptr, &ControlProtectSeam, nullptr, nullptr, &FakeReadSpLr});
    const ss::LoadResult r = ss::Load(0);
    CHECK(g_control_calls == 1 && !g_control_got && r == ss::LoadResult::kNotLoadable,
          "control: the try inside Load's lock (calls %d) got the lock %d (want 0), Load %d", g_control_calls,
          int(g_control_got), int(r));
    CHECK(ss::TryLockLogForTest(), "control: the lock not free after Load returned");
    BindFakeSeam();
    ss::SetMemObserver(&LockMemObs);
    ss::SetThreadObserver(&LockThrObs);
    g_lock_free_in_observer = true;
    g_lock_observer_calls = 0;
    ss::ThreadRecord rec{};
    CallEveryNote(&rec);
    CHECK(g_lock_observer_calls == 6, "the lock observers ran %d times, want 6", g_lock_observer_calls);
    CHECK(g_lock_free_in_observer, "an observer was called with the page log's lock held");
    ss::SetMemObserver(nullptr);
    ss::SetThreadObserver(nullptr);
  }
  EndGroup();

  BeginGroup("j");
  if (on) {
    // Null stops delivery; another observer takes over.
    ClearLogs();
    ss::SetMemObserver(&MemObs);
    ss::SetThreadObserver(&ThrObs);
    ss::ThreadRecord r1{};
    CallEveryNote(&r1);
    CHECK(g_mem.size() == 4 && g_thr.size() == 2, "precondition: %zu and %zu events, want 4 and 2", g_mem.size(),
          g_thr.size());
    ss::SetMemObserver(nullptr);
    ss::SetThreadObserver(nullptr);
    ss::ThreadRecord r2{};
    CallEveryNote(&r2);
    CHECK(g_mem.size() == 4 && g_thr.size() == 2, "observers set to null: %zu and %zu events, want 4 and 2",
          g_mem.size(), g_thr.size());
    ss::SetMemObserver(&MemObsOther);
    ss::SetThreadObserver(&ThrObsOther);
    ss::ThreadRecord r3{};
    CallEveryNote(&r3);
    CHECK(g_mem.size() == 4 && g_thr.size() == 2 && g_mem_other == 4 && g_thr_other == 2,
          "observers replaced: old %zu and %zu (want 4 and 2), new %d and %d (want 4 and 2)", g_mem.size(),
          g_thr.size(), g_mem_other, g_thr_other);
    ss::SetMemObserver(nullptr);
    ss::SetThreadObserver(nullptr);
  }
  EndGroup();

  BeginGroup("k");
  {
    // T11s fix 1 (ledger R127, review M2): the free events' range is the pages the heap acted on. Every expected
    // value is the heap's own arithmetic worked by hand (xmemory.cpp BaseHeap::Decommit: page_count =
    // get_page_count(size) = round_up(size, page_size_) >> page_size_shift_, start = (address - heap_base_) >>
    // page_size_shift_, end = start + page_count - 1, both clamped to page_table_.size() - 1; BaseHeap::Release:
    // base_page_number = (base_address - heap_base_) >> page_size_shift_, region_page_count pages), on the two
    // virtual heaps as Memory::Initialize makes them: v00000000 (base 0, 4 KB pages, 0x40000 pages) and v40000000
    // (base 0x40000000, 64 KB pages, 0x3F000000 / 0x10000 = 0x3F00 pages). The BASE code sent the caller's base (the
    // stub returns its input), and the likeliest other wrong version rounds to a 4 KB constant (case 2 tells it).
    struct Case {
      const char* what;
      uint32_t base, size, heap_base, page_size, heap_pages, want_base, want_size;
    };
    static const Case kCases[] = {
        {"1 decommit, unaligned base, 4 KB heap", 0x00012345u, 0x2000u, 0u, 0x1000u, 0x40000u, 0x00012000u, 0x2000u},
        {"2 decommit, unaligned base, 64 KB heap (not the 4 KB 0x40012000)", 0x40012345u, 0x10000u, 0x40000000u,
         0x10000u, 0x3F00u, 0x40010000u, 0x10000u},
        {"3 unaligned end: size 0x10001 is two 64 KB pages", 0x40010000u, 0x10001u, 0x40000000u, 0x10000u, 0x3F00u,
         0x40010000u, 0x20000u},
        {"4 unaligned base and end: 0x1801 bytes from 0x12345 is two pages from 0x12000", 0x00012345u, 0x1801u, 0u,
         0x1000u, 0x40000u, 0x00012000u, 0x2000u},
        {"5 already aligned (unchanged)", 0x40020000u, 0x30000u, 0x40000000u, 0x10000u, 0x3F00u, 0x40020000u,
         0x30000u},
        {"6 release: an address inside the region's first page, the region's size", 0x40012345u, 0x30000u,
         0x40000000u, 0x10000u, 0x3F00u, 0x40010000u, 0x30000u},
        {"7 decommit past the heap's last page: clamped to it", 0x3FFFF000u, 0x3000u, 0u, 0x1000u, 0x40000u,
         0x3FFFF000u, 0x1000u},
        {"8 size 0 rounds to one page (round_up's force_non_zero)", 0x00012000u, 0u, 0u, 0x1000u, 0x40000u,
         0x00012000u, 0x1000u},
    };
    for (const Case& c : kCases) {
      const ss::PageSpan got = ss::HeapPagesActedOn(c.base, c.size, c.heap_base, c.page_size, c.heap_pages);
      CHECK(got.base == c.want_base && got.size == c.want_size,
            "HeapPagesActedOn case %s: base %08X size %08X, want base %08X size %08X", c.what, got.base, got.size,
            c.want_base, c.want_size);
    }
  }
  EndGroup();
}

// ---- mode seq (T11 fix 2, ledger R155, R157; brief t11-fix2s-brief.md section 3 (j)-(m)): the order stamp and the
// event scope. The switch is on (Enable first), as at every export. Stamps are compared by value, never by their
// absolute numbers (other groups in this process take stamps too).
static uint64_t Take() {
  return ss::detail::TakeMemSeq();
}

// Window 1: the next Boundary arms exactly the pages watched at it (Rearm: the logged set is the open frame's listed
// set), so the key's map byte after it says whether the key is watched.
static uint32_t g_seq_frame = 0;
static bool WatchedAtNextBoundary(uint32_t key) {
  ss::Boundary(++g_seq_frame);
  return std::atomic_ref<uint8_t>(ss::Map()[key]).load(std::memory_order_acquire) == 1;
}

static void RunSeq() {
  const bool on = EnableOn("observe_seq");

  // (j) A scope's stamp is the FIRST stamp taken in it, for one, two and three stamps; the likeliest wrong version
  // (the scope keeps the LAST stamp) gives b and c for the two- and three-stamp scopes.
  BeginGroup("sj");
  if (on) {
    {
      ss::MemEventScope scope;
      CHECK(scope.Stamp() == 0, "a fresh scope's stamp is %" PRIu64 ", want 0", scope.Stamp());
      const uint64_t a = Take();
      CHECK(a != 0 && scope.Stamp() == a, "one stamp: scope %" PRIu64 ", want %" PRIu64, scope.Stamp(), a);
    }
    {
      ss::MemEventScope scope;
      const uint64_t a = Take();
      const uint64_t b = Take();
      CHECK(a < b, "precondition: two stamps not increasing (%" PRIu64 ", %" PRIu64 ")", a, b);
      CHECK(scope.Stamp() == a && scope.Stamp() != b, "two stamps: scope %" PRIu64 ", want the first %" PRIu64
            " (NOT the last %" PRIu64 ")", scope.Stamp(), a, b);
    }
    {
      ss::MemEventScope scope;
      const uint64_t a = Take();
      const uint64_t b = Take();
      const uint64_t c = Take();
      CHECK(a < b && b < c, "precondition: three stamps not increasing");
      CHECK(scope.Stamp() == a, "three stamps: scope %" PRIu64 ", want the first %" PRIu64 " (NOT %" PRIu64
            " or %" PRIu64 ")", scope.Stamp(), a, b, c);
    }
    // Nested: an inner scope starts with none; closing it gives its first stamp to an outer one that has none, and
    // leaves an outer one's own first stamp alone.
    {
      ss::MemEventScope outer;
      uint64_t x = 0;
      {
        ss::MemEventScope inner;
        x = Take();
        CHECK(inner.Stamp() == x, "nested: the inner scope's stamp %" PRIu64 ", want %" PRIu64, inner.Stamp(), x);
      }
      Take();
      CHECK(outer.Stamp() == x, "nested: the outer scope (no stamp of its own) has %" PRIu64 ", want the inner's "
            "first %" PRIu64, outer.Stamp(), x);
    }
    {
      ss::MemEventScope outer;
      const uint64_t a = Take();
      {
        ss::MemEventScope inner;
        CHECK(inner.Stamp() == 0, "nested: an inner scope opened after a stamp starts with %" PRIu64 ", want 0",
              inner.Stamp());
        const uint64_t b = Take();
        CHECK(inner.Stamp() == b, "nested: the inner scope's stamp %" PRIu64 ", want %" PRIu64, inner.Stamp(), b);
      }
      CHECK(outer.Stamp() == a, "nested: the outer scope's stamp %" PRIu64 " after the inner closed, want its own "
            "first %" PRIu64, outer.Stamp(), a);
    }
  }
  EndGroup();

  // (k) A stamp taken with no scope open is seen by no later scope; a closed scope's stamp does not carry into the
  // next; a stamp another OS thread takes does not enter this thread's open scope.
  BeginGroup("sk");
  if (on) {
    const uint64_t loose = Take();
    {
      ss::MemEventScope scope;
      CHECK(scope.Stamp() == 0, "a stamp taken with no scope open (%" PRIu64 ") became the next scope's (%" PRIu64
            ")", loose, scope.Stamp());
      const uint64_t d = Take();
      CHECK(scope.Stamp() == d, "after the loose stamp: scope %" PRIu64 ", want %" PRIu64, scope.Stamp(), d);
    }
    {
      ss::MemEventScope scope;
      CHECK(scope.Stamp() == 0, "a closed scope's stamp carried into the next scope (%" PRIu64 ")", scope.Stamp());
      uint64_t other = 0;
      std::thread([&] { other = Take(); }).join();
      CHECK(other != 0 && scope.Stamp() == 0, "another thread's stamp %" PRIu64 " entered this thread's scope (%"
            PRIu64 ")", other, scope.Stamp());
    }
  }
  EndGroup();

  // (l) Stamps follow a lock's order, and Q2's worked case. Part 1: two threads race for one std::mutex (standing for
  // one heap's heap_mutex_) in each of 2000 rounds, both released together by a latch; inside the lock each takes a
  // ticket (a plain counter, the lock's order) and a stamp. The stamps must be in ticket order in every round.
  BeginGroup("sl");
  if (on) {
    constexpr int kRounds = 2000;
    std::mutex table_lock;
    uint32_t next_ticket = 0;
    std::vector<uint32_t> ticket[2] = {std::vector<uint32_t>(kRounds), std::vector<uint32_t>(kRounds)};
    std::vector<uint64_t> stamp[2] = {std::vector<uint64_t>(kRounds), std::vector<uint64_t>(kRounds)};
    std::vector<std::unique_ptr<std::latch>> go;
    for (int r = 0; r < kRounds; r++) {
      go.push_back(std::make_unique<std::latch>(2));
    }
    auto racer = [&](int who) {
      for (int r = 0; r < kRounds; r++) {
        go[r]->arrive_and_wait();
        std::lock_guard<std::mutex> hold(table_lock);
        ticket[who][r] = next_ticket++;
        stamp[who][r] = Take();
      }
    };
    std::thread t0(racer, 0), t1(racer, 1);
    t0.join();
    t1.join();
    int disorder = 0, first_bad = -1, zero_first = 0;
    for (int r = 0; r < kRounds; r++) {
      const bool zero_won = ticket[0][r] < ticket[1][r];
      zero_first += zero_won;
      if (zero_won != (stamp[0][r] < stamp[1][r])) {
        disorder++;
        first_bad = first_bad < 0 ? r : first_bad;
      }
    }
    CHECK(disorder == 0, "%d of %d rounds: the stamps not in the lock's order (first at round %d)", disorder, kRounds,
          first_bad);
    std::printf("  sl: thread 0 took the lock first in %d of %d rounds\n", zero_first, kRounds);

    // Part 2, Q2's worked case: two locks, `parent` (the physical parent heap) and the views' own (`view_e0`,
    // `view_a0`). T1 releases through E0: parent change, then (later) its view change. Between them T2 allocates the
    // same physical page through A0: parent change, then view change. Sequenced by latches: s1 (T1 parent) < s3 (T2
    // parent) < s4 (T2 view) < s2 (T1 view). The events must carry s1 and s3, ordering T1's release before T2's
    // allocation; the view stamps are in the OTHER order (s2 > s4), so the likeliest wrong version (the event stamped
    // with the last change, the view's) orders the release after the allocation.
    std::mutex parent, view_e0, view_a0;
    std::latch t1_parent_done(1), t2_done(1);
    uint64_t s1 = 0, s2 = 0, s3 = 0, s4 = 0, ev1 = 0, ev2 = 0;
    std::thread th1([&] {
      ss::MemEventScope scope;
      {
        std::lock_guard<std::mutex> hold(parent);
        s1 = Take();
      }
      t1_parent_done.count_down();
      t2_done.wait();
      {
        std::lock_guard<std::mutex> hold(view_e0);
        s2 = Take();
      }
      ev1 = scope.Stamp();
    });
    std::thread th2([&] {
      t1_parent_done.wait();
      ss::MemEventScope scope;
      {
        std::lock_guard<std::mutex> hold(parent);
        s3 = Take();
      }
      {
        std::lock_guard<std::mutex> hold(view_a0);
        s4 = Take();
      }
      ev2 = scope.Stamp();
      t2_done.count_down();
    });
    th1.join();
    th2.join();
    CHECK(s1 < s3 && s3 < s4 && s4 < s2, "precondition: the worked case's order s1 %" PRIu64 " < s3 %" PRIu64
          " < s4 %" PRIu64 " < s2 %" PRIu64 " not reached", s1, s3, s4, s2);
    CHECK(ev1 == s1 && ev2 == s3, "worked case: T1's event %" PRIu64 " (want its parent change %" PRIu64 "), T2's %"
          PRIu64 " (want %" PRIu64 ")", ev1, s1, ev2, s3);
    CHECK(ev1 < ev2, "worked case: T1's release event (%" PRIu64 ") not ordered before T2's allocation (%" PRIu64
          "); the view stamps would give %" PRIu64 " and %" PRIu64, ev1, ev2, s2, s4);
    // The I1 miss in miniature through the page log: T2's allocation is watched with its event's stamp, then T1's late
    // release event arrives: the page stays watched, one skip counted.
    ss::Start(1);
    ss::Boundary(++g_seq_frame);
    const uint32_t page = 0x40600;
    const uint64_t skipped = ss::UnwatchSkippedPages();
    ss::Watch(page, 1, ev2);
    ss::Unwatch(page, 1, ev1);
    CHECK(ss::UnwatchSkippedPages() == skipped + 1, "the late release: UnwatchSkippedPages moved by %" PRIu64
          ", want 1", ss::UnwatchSkippedPages() - skipped);
    CHECK(WatchedAtNextBoundary(page), "the late release (stamp %" PRIu64 ") unwatched the newer allocation's page "
          "(stamp %" PRIu64 ")", ev1, ev2);
    ss::Unwatch(page, 1, ev2 + 1);
    CHECK(!WatchedAtNextBoundary(page), "positive control: an Unwatch newer than the watch left the page watched");
  }
  EndGroup();

  // (m) CurrentMemSeq: at or above every stamp this thread took before, exactly the largest issued when no other
  // thread takes stamps, and below every stamp taken after it returns, on this thread and on a thread started after.
  // The likeliest wrong version (the NEXT stamp, counter + 1) equals the next stamp taken.
  BeginGroup("sm");
  if (on) {
    const uint64_t a = Take();
    const uint64_t c = ss::CurrentMemSeq();
    CHECK(c == a, "CurrentMemSeq %" PRIu64 " right after the stamp %" PRIu64 ": want it (the largest issued)", c, a);
    const uint64_t b = Take();
    CHECK(c < b, "CurrentMemSeq %" PRIu64 " not below the next stamp %" PRIu64, c, b);
    uint64_t x = 0;
    std::thread([&] { x = Take(); }).join();
    const uint64_t c2 = ss::CurrentMemSeq();
    CHECK(c2 >= x && c2 >= b, "CurrentMemSeq %" PRIu64 " below a stamp taken before it (%" PRIu64 ", %" PRIu64 ")",
          c2, x, b);
    uint64_t y = 0;
    std::thread([&] { y = Take(); }).join();
    CHECK(y > c2, "a stamp %" PRIu64 " taken after CurrentMemSeq returned %" PRIu64 " is not above it", y, c2);
  }
  EndGroup();
}

// ---------------------------------------------------------------------------------------------------------------
// Modes "disable" and "disablelock" (T15s, ledger R201; brief P4, P6 (c), (d)): detail::DisableCore, one-way, so each
// mode is its own process and DisableCore runs once in it. The current_record seam is a fake (a thread-local record
// pointer); a held cut gates a fake kind 1 thread in its leave. The glue's Disable (the memory pointer) and
// Runtime::Shutdown's call are wiring, not here.

static thread_local ss::ThreadRecord* t_record = nullptr;
static ss::ThreadRecord* FakeCurrentRecord() {
  return t_record;
}
static std::vector<std::string> g_error_lines;  // DisableCore calls it on the calling thread
static void ErrorLine(const char* text) {
  g_error_lines.emplace_back(text);
}
static std::atomic<int> g_dis_mem{0};
static std::atomic<int> g_dis_thr{0};
static void DisMemObs(const ss::MemEvent&) {
  g_dis_mem++;
}
static void DisThrObs(const ss::ThreadEvent&) {
  g_dis_thr++;
}
// T15s fix 1 (K6 (b)): the protect_on_release seam, counting its calls and answering false. Start asks it when it
// runs (g_protect_seen = the seam's answer) and never when it refuses, so the count tells a running Start from a
// refused one where nothing else does.
static std::atomic<int> g_protect_calls{0};
static bool CountProtect() {
  g_protect_calls++;
  return false;
}

static bool MapAllZero() {
  uint8_t* const map = ss::Map();
  if (!map) {
    return false;
  }
  for (size_t i = 0; i < kMapSize; i++) {
    if (std::atomic_ref<uint8_t>(map[i]).load(std::memory_order_relaxed) != 0) {
      return false;
    }
  }
  return true;
}

static uint8_t MapByte(uint32_t page) {
  return std::atomic_ref<uint8_t>(ss::Map()[page]).load(std::memory_order_acquire);
}

template <class Pred>
static bool WaitUntil(Pred pred, int ms) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

// The switch poked on for two notes, then off again: an observer still set would be called (the notes test g_on).
static void NotesWithSwitchPoked() {
  std::atomic_ref<uint8_t>(ss::g_on).store(1);
  ss::NoteMemory(1, 0x10000, 0x1000, 0, 0, 1);
  ss::NoteThreadCreated(9, 0x82000000u, 0x70000000u, 0x70010000u);
  std::atomic_ref<uint8_t>(ss::g_on).store(0);
}

// A held cut (the main thread its owner) and a kind 1 thread gated in its leave; state 1 = gated, 2 = returned.
struct GatedThread {
  ss::ThreadRecord record{};
  std::atomic<int> state{0};
  std::thread thread;
  void Start() {
    record.kind = 1;
    thread = std::thread([this] {
      t_record = &record;
      rex_savestate_wait_enter(1);
      state = 1;
      rex_savestate_wait_leave();
      state = 2;
    });
  }
};

static void RunDisable() {
  BeginGroup("da");
  if (!EnableOn("observe_disable")) {
    EndGroup();
    return;
  }
  const uint32_t p = 0x40600, q = 0x40601, r = 0x40602, s = 0x40603;
  CHECK(CommitPage(HostOf(g_space, p << 12)) && CommitPage(HostOf(g_space, q << 12)) &&
            CommitPage(HostOf(g_space, r << 12)) && CommitPage(HostOf(g_space, s << 12)),
        "precondition: a page could not be committed");
  ss::SetSeams(ss::Seams{nullptr, &CountProtect, nullptr, &FakeCurrentRecord, &FakeReadSpLr});
  ss::Watch(p, 1);
  g_protect_calls = 0;
  ss::Start(10);
  // T15s fix 1 (K6 (b)): the control for group ds (mode disablestart): a Start that runs asks the seam once.
  CHECK(g_protect_calls == 1, "control: a running Start asked the protect_on_release seam %d times, want 1",
        g_protect_calls.load());
  ss::Boundary(1);
  ss::Watch(q, 1, 100);  // stamp 100: an Unwatch with seq 50 is skipped (and counted) while the log runs
  CHECK(MapByte(q) == 1, "control: a Watch in an open frame did not arm the page");
  uint8_t mask[512];
  std::memset(mask, 0x0F, sizeof(mask));
  CHECK(ss::WatchMasked(r, mask), "control: WatchMasked refused before DisableCore");
  ss::SetMemObserver(&DisMemObs);
  ss::SetThreadObserver(&DisThrObs);
  ss::NoteMemory(1, 0x10000, 0x1000, 0, 0, 1);
  ss::NoteThreadCreated(9, 0x82000000u, 0x70000000u, 0x70010000u);
  CHECK(g_dis_mem == 1 && g_dis_thr == 1, "control: the observers got %d %d events, want 1 1", g_dis_mem.load(),
        g_dis_thr.load());
  ss::ThreadRecord driver{};
  t_record = &driver;
  CHECK(ss::CutBegin(), "precondition: CutBegin refused");
  GatedThread gated;
  gated.Start();
  CHECK(WaitUntil([&] { return gated.state.load() == 1; }, 2000), "precondition: the kind 1 thread did not wait");
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  CHECK(gated.state.load() == 1, "precondition: the held cut did not gate the kind 1 leave");
  // A thread looping on the miss path: the miss on the watched page, then the store.
  std::atomic<bool> stop{false};
  std::atomic<uint32_t> loops{0};
  std::thread misser([&] {
    while (!stop.load()) {
      rex_savestate_miss(p << 12, 4);
      *reinterpret_cast<volatile uint32_t*>(HostOf(g_space, p << 12)) = loops.load();
      loops++;
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  });
  bool copied = true;
  for (uint32_t f = 2; f <= 4; f++) {
    ss::Boundary(f);
    copied = WaitUntil([&] { return ss::FrameStats(f).pages == 1; }, 2000) && copied;
  }
  CHECK(copied, "precondition: the looping thread's miss did not copy in each of frames 2-4");
  ss::Boundary(5);
  CHECK(ss::CanLoad(5), "control: CanLoad(5) false before DisableCore");
  // T15s fix 1 (K6, review Q6 (d)): the control for db's DetectorCount line: on a page the log keeps (p, watched) with
  // frame 5 open, DetectorCount counts one in frame 5.
  const uint32_t det5 = ss::DetectorFrameStats(5).count;
  ss::detail::DetectorCount(p, 1, ss::DetectorSite::kHelperKind3);
  CHECK(ss::DetectorFrameStats(5).count == det5 + 1, "control: DetectorCount on a kept page counted %u in frame 5, "
        "want %u", ss::DetectorFrameStats(5).count, det5 + 1);
  const bool ran = ss::detail::DisableCore(&ErrorLine);
  const uint32_t pages_at = ss::FrameStats(5).pages;
  const uint32_t loops_at = loops.load();
  const bool looped = WaitUntil([&] { return loops.load() >= loops_at + 200; }, 5000);
  CHECK(ran, "DisableCore returned false on its first call");
  CHECK(g_error_lines.empty(), "DisableCore wrote an ERROR line (%zu) with no stuck holder",
        g_error_lines.size());
  CHECK(!ss::Enabled() && ss::g_on == 0, "the switch is on after DisableCore");
  CHECK(MapAllZero(), "the store map is not all zero after DisableCore");
  // The looping miss finds its byte zero (DisableCore zeroed the map), so this row shows the zeroing, not LogMiss's
  // OFF test (review M9: it passes a LogMiss that ignores OFF). LogMiss's OFF tests are shown in group dx.
  CHECK(looped && ss::FrameStats(5).pages == pages_at,
        "the looping miss copied after DisableCore: frame 5 pages %u, %u at its return (looped %d)",
        unsigned(ss::FrameStats(5).pages), unsigned(pages_at), int(looped));
  CHECK(MapAllZero(), "a miss after DisableCore armed a page");
  CHECK(WaitUntil([&] { return gated.state.load() == 2; }, 2000),
        "the kind 1 thread gated by the held cut did not return after DisableCore");
  if (gated.state.load() != 2) {
    ss::CutEnd();  // the test's own clean-up, so a failing DisableCore does not hang the join
  }
  gated.thread.join();
  stop = true;
  misser.join();
  CHECK(!ss::CutBegin(), "CutBegin did not refuse after DisableCore");
  g_dis_mem = 0;
  g_dis_thr = 0;
  NotesWithSwitchPoked();
  CHECK(g_dis_mem == 0 && g_dis_thr == 0, "an observer was still set after DisableCore (%d %d events)",
        g_dis_mem.load(), g_dis_thr.load());
  EndGroup();

  BeginGroup("db");
  const uint64_t skipped = ss::UnwatchSkippedPages();
  ss::Watch(s, 1);
  CHECK(MapByte(s) == 0 && MapAllZero(), "Watch after DisableCore armed a page");
  ss::Unwatch(q, 1, 50);
  CHECK(ss::UnwatchSkippedPages() == skipped, "Unwatch after DisableCore ran (skipped %" PRIu64 ", was %" PRIu64 ")",
        ss::UnwatchSkippedPages(), skipped);
  CHECK(!ss::WatchMasked(s, mask), "WatchMasked after DisableCore returned true");
  ss::MarkNotLoadable(5, 7);
  CHECK(ss::FrameStats(5).not_loadable == 0, "MarkNotLoadable after DisableCore marked frame 5");
  CHECK(!ss::CanLoad(5), "CanLoad(5) true after DisableCore");
  const ss::LoadResult lr = ss::Load(5);
  CHECK(lr == ss::LoadResult::kNotStarted, "Load(5) after DisableCore gave %d, want kNotStarted (%d)", int(lr),
        int(ss::LoadResult::kNotStarted));
  // A Boundary across a gap drops every kept frame when it runs (G1-F): frame 4, which holds a copy, stays kept only
  // if the Boundary does nothing (mutant row M8 survived the first form of this check, Boundary(6), which drops
  // nothing and found no page to arm).
  CHECK(ss::FrameStats(4).pages == 1, "precondition: frame 4 holds %u copies, want 1",
        unsigned(ss::FrameStats(4).pages));
  ss::Boundary(20);
  CHECK(MapAllZero() && !ss::CanLoad(20) && ss::FrameStats(4).pages == 1,
        "Boundary(20) after DisableCore ran (frame 4 pages %u, want 1 still kept)", unsigned(ss::FrameStats(4).pages));
  // T15s fix 1 (K6, review Q6 (d)): DetectorCount after DisableCore counts nothing on a page the log still keeps
  // (frame 5 open, p watched; da's control counted one there).
  ss::detail::DetectorCount(p, 1, ss::DetectorSite::kHelperKind3);
  CHECK(ss::DetectorFrameStats(5).count == det5 + 1, "DetectorCount after DisableCore counted in frame 5 (%u, want "
        "%u)", ss::DetectorFrameStats(5).count, det5 + 1);
  // T15s fix 1 (K1, deviation 4 narrowed): Stop after DisableCore returns at once: frame 4 stays kept with its copy.
  ss::Stop();
  CHECK(ss::FrameStats(4).pages == 1 && !ss::CanLoad(4),
        "Stop after DisableCore ran (frame 4 pages %u, want 1 still kept)", unsigned(ss::FrameStats(4).pages));
  // The log is still started here, so this Start is refused by that alone; Start's OFF refusal is group ds's.
  ss::Start(10);
  ss::Boundary(1);
  CHECK(MapAllZero() && !ss::CanLoad(1), "Stop, Start(10), Boundary(1) after DisableCore armed or opened a frame");
  // T15s fix 1 (K6 (c), review M9): a second DisableCore does nothing. The state its steps would change if they ran
  // again: a map byte armed by hand and the memory observer set again (the first form of this check, the answer and
  // the ERROR lines alone, passed a DisableCore whose g_disabled exchange was moved after its steps).
  std::atomic_ref<uint8_t>(ss::Map()[s]).store(1);
  ss::SetMemObserver(&DisMemObs);
  g_dis_mem = 0;
  g_dis_thr = 0;
  const bool again = ss::detail::DisableCore(&ErrorLine);
  const uint8_t s_after = MapByte(s);
  NotesWithSwitchPoked();
  CHECK(!again && g_error_lines.empty() && ss::g_on == 0 && s_after == 1 && g_dis_mem == 1,
        "a second DisableCore ran (%d), logged (%zu), zeroed the byte armed by hand (%u, want 1) or cleared the "
        "observer (%d events, want 1)",
        int(again), g_error_lines.size(), unsigned(s_after), g_dis_mem.load());
  std::atomic_ref<uint8_t>(ss::Map()[s]).store(0);
  ss::SetMemObserver(nullptr);
  EndGroup();
}

// Mode "disablelock": a holder of the shared log lock that never lets go (a miss whose thread_kind seam blocks: the
// shape of a thread TerminateTitle suspended inside the miss).
static thread_local bool t_holder = false;
static std::atomic<int> g_hold{0};  // 1 = inside the miss holding the lock, 2 = let go
static uint8_t HoldingKind() {
  if (t_holder) {
    g_hold = 1;
    while (g_hold.load() != 2) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  return 1;
}

static void RunDisableLock() {
  BeginGroup("dl");
  if (!EnableOn("observe_disablelock")) {
    EndGroup();
    return;
  }
  const uint32_t p = 0x40610;
  CHECK(CommitPage(HostOf(g_space, p << 12)), "precondition: a page could not be committed");
  ss::SetSeams(ss::Seams{&HoldingKind, nullptr, nullptr, &FakeCurrentRecord, &FakeReadSpLr});
  ss::Watch(p, 1);
  ss::Start(10);
  ss::Boundary(1);
  ss::SetMemObserver(&DisMemObs);
  ss::SetThreadObserver(&DisThrObs);
  ss::ThreadRecord driver{};
  t_record = &driver;
  CHECK(ss::CutBegin(), "precondition: CutBegin refused");
  GatedThread gated;
  gated.Start();
  CHECK(WaitUntil([&] { return gated.state.load() == 1; }, 2000), "precondition: the kind 1 thread did not wait");
  std::thread holder([] {
    t_holder = true;
    rex_savestate_miss(0x40610000u, 4);
  });
  CHECK(WaitUntil([] { return g_hold.load() == 1; }, 2000), "precondition: the holder did not enter the miss");
  CHECK(!ss::TryLockLogForTest(), "precondition: the log lock is free while the holder is inside the miss");
  const auto t0 = std::chrono::steady_clock::now();
  const bool ran = ss::detail::DisableCore(&ErrorLine);
  const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
  CHECK(ran, "DisableCore returned false on its first call");
  CHECK(took.count() >= 900 && took.count() < 3000, "DisableCore took %lld ms, want about 1000 (the bounded try)",
        (long long)took.count());
  CHECK(g_error_lines.size() == 1, "%zu ERROR lines, want 1 (the lock not taken)", g_error_lines.size());
  CHECK(!ss::Enabled() && ss::g_on == 0, "the switch is on after DisableCore without the lock");
  CHECK(MapAllZero(), "the store map is not all zero after DisableCore without the lock");
  CHECK(WaitUntil([&] { return gated.state.load() == 2; }, 2000),
        "the kind 1 thread gated by the held cut did not return after DisableCore without the lock");
  g_dis_mem = 0;
  g_dis_thr = 0;
  NotesWithSwitchPoked();
  CHECK(g_dis_mem == 0 && g_dis_thr == 0, "an observer was still set after DisableCore without the lock");
  g_hold = 2;  // let the holder go on: it finds the page quiet and copies nothing
  holder.join();
  if (gated.state.load() != 2) {
    ss::CutEnd();  // the test's own clean-up, so a failing DisableCore does not hang the join
  }
  gated.thread.join();
  // The holder's LogMiss computed "logging" before DisableCore, and its key byte is zero: this row shows the zeroing
  // without the lock, not LogMiss's OFF test (review M9); those are group dx's.
  CHECK(ss::FrameStats(1).pages == 0, "the holder copied the page after DisableCore (pages %u)",
        unsigned(ss::FrameStats(1).pages));
  CHECK(ss::Load(1) == ss::LoadResult::kNotStarted, "Load(1) after DisableCore without the lock was not refused");
  CHECK(ss::TryLockLogForTest(), "the log lock is not free after the holder let go");
  EndGroup();
}

// Mode "disablestart" (T15s fix 1, ledger R204; brief K6 (b), review M9): DisableCore before any Start, so the log was
// never started and Start's only refusal is its OFF test. A Start that ran would ask the protect_on_release seam
// (CountProtect; da's control shows a running Start asks it once). The first form of this check (db: Stop, Start(10)
// with the log still started) passed a Start that ignores OFF.
static void RunDisableStart() {
  BeginGroup("ds");
  if (!EnableOn("observe_disablestart")) {
    EndGroup();
    return;
  }
  const uint32_t p = 0x40620;
  CHECK(CommitPage(HostOf(g_space, p << 12)), "precondition: a page could not be committed");
  ss::SetSeams(ss::Seams{nullptr, &CountProtect, nullptr, &FakeCurrentRecord, &FakeReadSpLr});
  ss::Watch(p, 1);
  const bool ran = ss::detail::DisableCore(&ErrorLine);
  CHECK(ran && g_error_lines.empty() && ss::g_on == 0, "precondition: DisableCore (lock free) ran %d, logged %zu",
        int(ran), g_error_lines.size());
  g_protect_calls = 0;
  ss::Start(10);
  CHECK(g_protect_calls == 0, "Start after DisableCore (the log never started) ran: it asked the protect_on_release "
        "seam %d times, want 0", g_protect_calls.load());
  ss::Boundary(1);
  CHECK(MapByte(p) == 0 && MapAllZero() && !ss::CanLoad(1) && g_protect_calls == 0,
        "Start(10), Boundary(1) after DisableCore armed the watched page (%u) or opened a frame (seam calls %d)",
        unsigned(MapByte(p)), g_protect_calls.load());
  EndGroup();
}

// Mode "disablexl" (T15s fix 1, ledger R204; brief K1, K6 (a), (c); review I1, M9; observation #0958): the state the
// lock-less Disable exists for. A holder takes the log lock EXCLUSIVELY and never lets go until the end: a Boundary(2)
// whose protect_on_release seam blocks on the holder's thread (the shape of a guest thread TerminateTitle suspended
// or killed inside Boundary). DisableCore then takes its lock-less path (its ERROR line). Then:
// (K1) each log entry point, on a helper thread, returns within 2 s with its refusal: it tests OFF before it blocks
//      on the lock (the version that tests OFF only under the lock blocks until the holder lets go);
// (K6 (c)) inside the first DisableCore (its ERROR line, before its steps) a second DisableCore on another thread
//      returns false at once and logs nothing (the version with the g_disabled exchange after the steps runs them
//      and answers true after its own 1 s try);
// (K6 (a)) a LogMiss that passed its early OFF test before the mark and waits on the lock: when the holder goes on,
//      its Boundary re-arms the pages frame 1 copied (Rearm, after DisableCore's lock-less zeroing), and the LogMiss
//      then holds the shared lock with its key byte armed and a frame open, so only its OFF test under the lock keeps
//      it from copying into frame 2. Its margin: the miss is started before DisableCore, whose bounded try (1 s)
//      comes before the OFF mark. p2 (re-armed too, not touched by the LogMiss) shows the re-arming happened.
static thread_local bool t_xl_holder = false;
static std::atomic<int> g_xl_hold{0};  // 1 = the holder inside the seam, the lock exclusive; 2 = let go
static bool XlProtect() {
  if (t_xl_holder) {
    g_xl_hold = 1;
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (g_xl_hold.load() != 2 && std::chrono::steady_clock::now() < end) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  return false;
}

static std::mutex g_xl_mutex;
static std::vector<std::string> g_xl_errors;
static std::atomic<bool> g_xl_spawned{false};
static std::atomic<int> g_xl_second{-1};  // the second DisableCore's answer: 1 ran, 0 did nothing, -1 not back
static std::atomic<bool> g_xl_second_done{false};
static std::atomic<long long> g_xl_second_ms{-1};
static void XlErrorLine(const char* text) {
  {
    std::lock_guard<std::mutex> lock(g_xl_mutex);
    g_xl_errors.emplace_back(text);
  }
  if (g_xl_spawned.exchange(true)) {
    return;  // only the first call's line starts the second call
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::thread second([] {
    g_xl_second = ss::detail::DisableCore(&XlErrorLine) ? 1 : 0;
    g_xl_second_done = true;
  });
  const bool back = WaitUntil([] { return g_xl_second_done.load(); }, 3000);
  g_xl_second_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
  if (back) {
    second.join();
  } else {
    second.detach();
  }
}

struct XlCall {
  const char* name;
  int want;  // the answer that means "refused" (0 for the calls that answer nothing)
  std::atomic<bool> done{false};
  std::atomic<int> got{-1};
  std::thread th;
};

static void RunDisableXl() {
  BeginGroup("dx");
  if (!EnableOn("observe_disablexl")) {
    EndGroup();
    return;
  }
  const uint32_t p = 0x40630, p2 = 0x40631, s = 0x40632;
  CHECK(CommitPage(HostOf(g_space, p << 12)) && CommitPage(HostOf(g_space, p2 << 12)) &&
            CommitPage(HostOf(g_space, s << 12)),
        "precondition: a page could not be committed");
  ss::SetSeams(ss::Seams{nullptr, &XlProtect, nullptr, nullptr, nullptr});
  ss::Watch(p, 1);
  ss::Watch(p2, 1);
  ss::Start(10);
  ss::Boundary(1);
  rex_savestate_miss(p << 12, 4);
  rex_savestate_miss(p2 << 12, 4);
  CHECK(ss::FrameStats(1).pages == 2 && MapByte(p) == 0 && MapByte(p2) == 0,
        "precondition: frame 1 copied %u pages (want 2: p, p2), bytes %u %u (want 0 0)",
        unsigned(ss::FrameStats(1).pages), unsigned(MapByte(p)), unsigned(MapByte(p2)));
  std::thread holder([] {
    t_xl_holder = true;
    ss::Boundary(2);
  });
  CHECK(WaitUntil([] { return g_xl_hold.load() == 1; }, 2000), "precondition: the holder did not reach the seam");
  CHECK(!ss::TryLockLogForTest(), "precondition: the log lock is free while the holder is inside Boundary(2)");
  std::atomic<bool> early_started{false}, early_done{false};
  std::thread early([&] {
    early_started = true;
    ss::detail::LogMiss(p << 12, 4);
    early_done = true;
  });
  CHECK(WaitUntil([&] { return early_started.load(); }, 2000), "precondition: the early LogMiss did not start");
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const auto t0 = std::chrono::steady_clock::now();
  const bool ran = ss::detail::DisableCore(&XlErrorLine);
  const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
  size_t errors = 0;
  {
    std::lock_guard<std::mutex> lock(g_xl_mutex);
    errors = g_xl_errors.size();
  }
  CHECK(ran && took.count() >= 900 && errors >= 1 && ss::g_on == 0 && MapAllZero(),
        "precondition: DisableCore without the lock: ran %d, took %lld ms (want about 1000), %zu ERROR lines, switch "
        "%u, map zero %d",
        int(ran), (long long)took.count(), errors, unsigned(ss::g_on), int(MapAllZero()));
  CHECK(g_xl_second.load() == 0 && g_xl_second_ms.load() >= 0 && g_xl_second_ms.load() < 500 && errors == 1,
        "a second DisableCore during the first (before its steps) answered %d after %lld ms with %zu ERROR lines in "
        "all: want 0 (did nothing) at once, 1 line",
        g_xl_second.load(), g_xl_second_ms.load(), errors);
  // K1: every entry point that takes the log lock, each on its own thread, while the holder keeps the lock.
  uint8_t mask[512];
  std::memset(mask, 0x0F, sizeof(mask));
  std::vector<std::unique_ptr<XlCall>> calls;
  auto add = [&](const char* name, int want, std::function<int()> fn) {
    auto call = std::make_unique<XlCall>();
    call->name = name;
    call->want = want;
    XlCall* const c = call.get();
    call->th = std::thread([c, fn] {
      c->got = fn();
      c->done = true;
    });
    calls.push_back(std::move(call));
  };
  add("LogMiss", 0, [&] { ss::detail::LogMiss(p << 12, 4); return 0; });
  add("DetectorCount", 0, [&] { ss::detail::DetectorCount(p, 1, ss::DetectorSite::kHelperKind3); return 0; });
  add("Watch", 0, [&] { ss::Watch(s, 1); return 0; });
  add("Unwatch", 0, [&] { ss::Unwatch(p, 1, 50); return 0; });
  add("WatchMasked", 0, [&] { return ss::WatchMasked(s, mask) ? 1 : 0; });
  add("Start", 0, [] { ss::Start(10); return 0; });
  add("Stop", 0, [] { ss::Stop(); return 0; });
  add("Boundary", 0, [] { ss::Boundary(3); return 0; });
  add("CanLoad", 0, [] { return ss::CanLoad(1) ? 1 : 0; });
  add("Load", int(ss::LoadResult::kNotStarted), [] { return int(ss::Load(1)); });
  add("MarkNotLoadable", 0, [] { ss::MarkNotLoadable(1, 7); return 0; });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
  for (const auto& c : calls) {
    while (!c->done.load() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  for (const auto& c : calls) {
    CHECK(c->done.load() && c->got.load() == c->want,
          "%s after a lock-less DisableCore, the lock held for ever: returned %d within 2 s, answer %d (want 1, %d)",
          c->name, int(c->done.load()), c->got.load(), c->want);
  }
  // The end of the check: the holder goes on (its Boundary(2) tested OFF before the mark, so it completes and re-arms
  // p and p2), and every thread still blocked on the lock follows it.
  g_xl_hold = 2;
  holder.join();
  const bool all_back = WaitUntil([&] {
    for (const auto& c : calls) {
      if (!c->done.load()) {
        return false;
      }
    }
    return early_done.load();
  }, 5000);
  CHECK(all_back, "precondition: a call still blocked 5 s after the holder let go");
  for (auto& c : calls) {
    if (c->done.load()) {
      c->th.join();
    } else {
      c->th.detach();
      c.release();  // leaked with its thread
    }
  }
  if (early_done.load()) {
    early.join();
  } else {
    early.detach();
  }
  CHECK(MapByte(p2) == 1, "precondition: the holder's Boundary(2) did not re-arm p2 after the zeroing (byte %u)",
        unsigned(MapByte(p2)));
  CHECK(ss::FrameStats(2).pages == 0 && MapByte(p) == 0,
        "a LogMiss that passed its early OFF test before DisableCore and took the lock after the holder re-armed the "
        "page copied it into frame 2 (pages %u, byte %u; want 0 0)",
        unsigned(ss::FrameStats(2).pages), unsigned(MapByte(p)));
  CHECK(ss::FrameStats(1).pages == 2 && ss::FrameStats(1).not_loadable == 0 && MapByte(s) == 0,
        "the calls made after DisableCore changed the log once the lock was free: frame 1 pages %u (want 2), "
        "not_loadable %u (want 0), byte of s %u (want 0)",
        unsigned(ss::FrameStats(1).pages), unsigned(ss::FrameStats(1).not_loadable), unsigned(MapByte(s)));
  CHECK(ss::TryLockLogForTest(), "the log lock is not free at the end");
  EndGroup();
}

struct ModeRun {
  const char* mode;
  std::vector<std::string> groups;
};

static const ModeRun kRuns[] = {
    {"off", {"sn", "f"}},
    {"on", {"g", "h", "i", "j", "k"}},
    {"seq", {"sj", "sk", "sl", "sm"}},
    {"disable", {"da", "db"}},
    {"disablelock", {"dl"}},
    {"disablestart", {"ds"}},
    {"disablexl", {"dx"}},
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
  std::printf("savestate_observe: %d checks, %d failures\n", checks, failures);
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
  } else if (mode == "on") {
    RunOn();
  } else if (mode == "seq") {
    RunSeq();
  } else if (mode == "disable") {
    RunDisable();
  } else if (mode == "disablelock") {
    RunDisableLock();
  } else if (mode == "disablestart") {
    RunDisableStart();
  } else if (mode == "disablexl") {
    RunDisableXl();
  } else {
    std::printf("unknown mode %s\n", mode.c_str());
    return 2;
  }
  std::printf("RESULT checks=%d failures=%d groups=%s\n", g_checks, g_failures,
              g_groups_done.empty() ? "-" : g_groups_done.c_str());
  return g_failures == 0 ? 0 : 1;
}
