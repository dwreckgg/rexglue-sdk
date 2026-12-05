/**
 * rex::savestate T11s: the saved list's observers (plan G2-I; ledger R119, rulings TS3, TS6; brief t11s-brief.md S3).
 *
 * The delivery rules in one place: the two observer pointers (atomic, set and cleared at any time, null = none) and
 * the three notes the DLL sites call (xboxkrnl_memory.cpp: the four memory exports' success returns; xthread.cpp:
 * the created site and the four end sites). Each note tests g_on first, takes no lock and calls the observer on the
 * calling thread. lr and r1 come through T9's seam read_sp_lr (detail::ReadSpLrSeam, stored by SetSeams); 0 and 0
 * when it is unset (the glue's binding answers 0 and 0 itself on a host thread). The ended note keeps
 * CountThreadEnd's count exactly and delivers only when MarkThreadEnded returned true (once a thread).
 * HeapPagesActedOn (T11s fix 1, ledger R127): the pages a heap free acts on, the range the two free events send.
 * T11 fix 2 (ledger R155, R157): the memory order stamp (detail::TakeMemSeq, which xmemory.cpp calls at every
 * allocation-state change), the exports' event scope (MemEventScope's parts) and CurrentMemSeq; the memory event
 * carries the scope's stamp as MemEvent::seq.
 *
 * This file includes no kernel header, so a host test can compile it (tests/host/run_savestate_observe_test.bat).
 */

#include <rex/savestate.h>

#include <algorithm>
#include <atomic>

namespace rex::savestate {

namespace {

constinit std::atomic<MemObserver> g_mem_observer{nullptr};
constinit std::atomic<ThreadObserver> g_thread_observer{nullptr};

void DeliverThread(uint8_t op, uint32_t id, uint32_t start, uint32_t stack_lo, uint32_t stack_hi) {
  if (const ThreadObserver observer = g_thread_observer.load(std::memory_order_acquire)) {
    observer(ThreadEvent{op, id, start, stack_lo, stack_hi});
  }
}

// T11 fix 2 (ledger R155, R157): the order stamp's counter (the last stamp issued; 0 = none yet) and the calling OS
// thread's event scope (savestate.h, MemEventScope). Sequentially consistent operations on the counter: every stamp
// and every CurrentMemSeq read sit in its one modification order, so a stamp taken after a lock release that another
// thread's lock acquire then follows is below that thread's next stamp, and a CurrentMemSeq value is below every stamp
// taken after it returns. On x86-64 the add is one lock xadd and the load one mov, as with weaker orders.
constinit std::atomic<uint64_t> g_mem_seq{0};
thread_local detail::MemScopeSaved t_mem_scope{0, false};

}  // namespace

namespace detail {
uint64_t TakeMemSeq() {
  const uint64_t seq = g_mem_seq.fetch_add(1) + 1;
  detail::MemScopeSaved& scope = t_mem_scope;
  if (scope.open && scope.first == 0) {
    scope.first = seq;  // the FIRST stamp of the open scope: the serialising change (savestate.h, MemEvent::seq)
  }
  return seq;
}

MemScopeSaved MemScopeOpen() {
  const MemScopeSaved saved = t_mem_scope;
  t_mem_scope = MemScopeSaved{0, true};
  return saved;
}

void MemScopeClose(const MemScopeSaved& saved) {
  const uint64_t inner = t_mem_scope.first;
  t_mem_scope = saved;
  if (t_mem_scope.open && t_mem_scope.first == 0) {
    t_mem_scope.first = inner;  // an outer scope with no stamp of its own takes the inner one's first
  }
}

uint64_t MemScopeStamp() {
  return t_mem_scope.first;
}
}  // namespace detail

uint64_t CurrentMemSeq() {
  return g_mem_seq.load();
}

void SetMemObserver(MemObserver observer) {
  g_mem_observer.store(observer, std::memory_order_release);
}

void SetThreadObserver(ThreadObserver observer) {
  g_thread_observer.store(observer, std::memory_order_release);
}

void NoteMemory(uint8_t op, uint32_t base, uint32_t size, uint32_t flags, uint32_t thread_id, uint64_t seq) {
  if (!g_on) {
    return;
  }
  const MemObserver observer = g_mem_observer.load(std::memory_order_acquire);
  if (!observer) {
    return;
  }
  uint32_t sp = 0, lr = 0;
  if (void (*const read)(uint32_t*, uint32_t*) = detail::ReadSpLrSeam()) {
    read(&sp, &lr);
  }
  observer(MemEvent{op, base, size, flags, lr, sp, thread_id, seq});
}

void NoteThreadCreated(uint32_t id, uint32_t start, uint32_t stack_lo, uint32_t stack_hi) {
  if (!g_on) {
    return;
  }
  DeliverThread(1, id, start, stack_lo, stack_hi);
}

void NoteThreadEnded(ThreadRecord* record, uint32_t id, uint32_t start, uint32_t stack_lo, uint32_t stack_hi) {
  if (!g_on || !record) {
    return;  // CountThreadEnd's refusals
  }
  if (MarkThreadEnded(record)) {
    Count(Counter::kThrEnd);
    DeliverThread(2, id, start, stack_lo, stack_hi);
  }
}

PageSpan HeapPagesActedOn(uint32_t base, uint32_t size, uint32_t heap_base, uint32_t page_size,
                          uint32_t heap_page_count) {
  if (page_size == 0 || heap_page_count == 0) {
    return PageSpan{base, 0};  // no heap: never at the sites (LookupHeap found one)
  }
  // BaseHeap::Decommit (xmemory.cpp), step for step in uint32_t: get_page_count = rex::round_up(size, page_size_)
  // >> page_size_shift_ (round_up gives page_size for 0); start = (address - heap_base_) >> page_size_shift_;
  // end = start + page_count - 1; both clamped to page_table_.size() - 1 (= heap_size / page_size). Division by
  // the page size is the shift (a power of two). BaseHeap::Release starts at the same page and its size is
  // region_page_count << page_size_shift_, a region inside the table, so the same steps give its pages.
  const uint32_t rounded = size ? (size + page_size - 1) / page_size * page_size : page_size;
  const uint32_t page_count = rounded / page_size;
  const uint32_t first_raw = (base - heap_base) / page_size;
  const uint32_t last_raw = first_raw + page_count - 1;
  const uint32_t first = std::min(heap_page_count - 1, first_raw);
  const uint32_t last = std::min(heap_page_count - 1, last_raw);
  if (last < first) {
    return PageSpan{heap_base + first * page_size, 0};  // the heap's loop runs no page
  }
  return PageSpan{heap_base + first * page_size, (last - first + 1) * page_size};
}

}  // namespace rex::savestate
