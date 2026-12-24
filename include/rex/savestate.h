/**
 * rex::savestate: the rollback savestate core (design 2026-11-20-doa4-rollback-savestate-core-design.md, 6.1 and
 * 6.2). Everything here sits behind one runtime switch that only the rollback exe sets, with Enable. With the
 * switch off there is no map, no view and no log.
 *
 * T5: the switch, the store map and the miss. T7: the save view (SavePtr) and InvalidateGpu. T6: the page log
 * (design 6.3, 6.4: Watch, Start, Boundary, Load and the rest), which the miss feeds.
 *
 * The store map is one byte for each 4 KB page of the
 * 4 GB guest space (1 MB) just below the guest base: a set byte means "this page is armed", and the generated
 * code's store test calls rex_savestate_miss before it writes to an armed page.
 *
 * Threads. Enable is called before any guest code runs and succeeds once (a refused call may be repeated). The
 * generated code reads the map bytes with plain loads. They are written by SetPageArmed (arming, and the miss's
 * clear of a page the log does not keep) and by the page log: a miss on a page the log keeps claims the page on its
 * key byte (1 armed, 2 being copied, 0 quiet) with a compare-exchange through std::atomic_ref. The rules that
 * follow are stated at g_on, SetPageArmed, MissCalls, the T6 calls and the miss below.
 *
 * Lock order (plan G1-F, B7): the global critical region before the page log's lock; the page log's lock is never
 * held across a call that can take the global one (the seams of SetSeams are called under it, except invalidate).
 */

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include <rex/memory/virtual_memory.h>  // rex::memory::FileMappingHandle; through it rex/types.h, which declares g_on,
                                // REX_SAVESTATE_DATA, BeforeHostWrite and BeforeHostWriteSlow (T8, see there)

struct PPCContext;  // rex/ppc/context.h (global namespace); CtxHash (T14) reads it

namespace rex::savestate {

// What Enable needs from Memory.
struct Setup {
  uint8_t* virtual_membase;
  uint8_t* physical_membase;
  rex::memory::FileMappingHandle mapping;
};

// The switch: non-zero once Enable has placed the map. The inline tests read it. Enable sets g_on and the map
// pointer with plain stores and no order between them, so neither is safe to read from another thread while
// Enable runs. Every call of Enable is made before any guest code runs; it succeeds once. After that the map pointer
// is only read, and g_on is written once more, by Disable (T15s, R-19: 0, through std::atomic_ref, at shutdown, while
// guest and host threads may still read it with plain loads: a formal race, see Disable). The map stays placed (the
// generated store test reads it, not g_on). Declared in rex/types.h (`REX_SAVESTATE_DATA extern uint8_t g_on;`, a
// plain byte: its type is exported and read inline elsewhere), defined in savestate_map.cpp.

// Called before any guest code runs; succeeds once. Places the store map (1,048,576 bytes ending at
// virtual_membase), then the save view (a view of the whole file setup.mapping, see SavePtr), and turns the switch
// on. False when the map cannot be placed (the megabyte is taken) or the view cannot (setup.mapping is
// kFileMappingHandleInvalid, or the OS refuses the view); then nothing is left half-made (the megabyte is released,
// no view is mapped) and Enable may be called again. After a call that returned true, a second call returns false
// and changes nothing.
REX_SAVESTATE_API bool Enable(const Setup& setup);

// One load of g_on.
REX_SAVESTATE_API bool Enabled();

// The store map: null until Enable succeeds; index = guest address >> 12. The pointer is set once, by Enable (see
// g_on). The bytes it points at are written from any guest thread at any time by the miss (see the miss below), so
// a reader other than the store test reads them through std::atomic_ref or with the guest threads parked.
REX_SAVESTATE_API uint8_t* Map();

// The page number a guest address is logged under. Every guest page that shares a file page with another has one
// key, derived from the view table (memory_map_table.h): a physical page under A0, C0, E0 or 0x7F000000-0x7FFFFFFF
// gives its A0 page; a page under 0x9... gives its 0x8... page; any other address gives address >> 12.
REX_SAVESTATE_API uint32_t PageKey(uint32_t guest_address);

// Sets (armed) or clears the map byte of the key's page and of every alias of it. Does nothing before Enable.
// Threads: it writes plain bytes and takes no lock. Arming (armed = true) is done from one thread at a time, and
// only while no other thread can be clearing the same alias set: no guest thread can be in a miss on it (the guest
// threads parked). An arm that overlaps a clear of the same set can be half lost (some alias bytes 1, others 0).
// Clearing (armed = false) is what the miss does for a page the page log does not keep (log not started, no frame
// open, or the page not watched by any kept frame), from any guest thread at any time; a clear that overlaps another
// clear of the same set is harmless (both write 0). The page log calls it under its own lock: exclusive to arm,
// shared from the miss. A page the log keeps is never cleared through it by the miss (see the miss below).
REX_SAVESTATE_API void SetPageArmed(uint32_t page_key, bool armed);

// The number of calls of rex_savestate_miss so far. An atomic count, readable from any thread.
REX_SAVESTATE_API uint64_t MissCalls();

// T7: the save view (design 6.9). A second mapping of the whole guest memory file, placed by Enable where the OS
// chooses, mapped read-write and never re-protected; it is never unmapped. Its pages are readable and writable
// wherever a guest view has committed them, whatever protection the guest views carry. A file page that no guest
// view has committed is reserved in the save view too, and a read or write there faults. The load and the judge
// write through it, so they never change a page's protection.
// SavePtr gives the save view's byte for a guest address: the same file byte the generated code reaches for that
// address (every alias of a page gives the same pointer, and SavePtr(a) lies on the page of
// SavePtr(PageKey(a) << 12)). Null until Enable succeeded; after that the pointer is never null (the page behind it
// is usable as said above). It never calls Protect and takes no lock.
// Threads: the view pointer is set once, inside Enable, before any guest code runs; afterwards any thread may call
// SavePtr.
REX_SAVESTATE_API uint8_t* SavePtr(uint32_t guest_address);

// Fires the GPU's invalidation for a guest range of physical memory after a load wrote it through the save view,
// the way a file read into physical memory fires it (xfile.cpp); the protection form is at its definition.
// The address is a guest address of physical memory under A0, C0 or E0 (for a page key: key << 12). Returns the
// result of TriggerPhysicalMemoryCallbacks (T15s, R60 F2: Load counts a false in LoadCounts::invalidate_none): true
// when some page of the range was GPU-watched (the callbacks fired, the watch bits were cleared and, R-10, the host
// protection the watch took was given back: unprotect = true, the form a file read uses, xfile.cpp); false when
// nothing in the range was watched, the address is in another heap (a physical offset such as 0x00ABC000 lands in the
// 0x00000000 heap) or out of range, the three not told apart; false too before EnableFor or after Disable.
// Defined in savestate_glue.cpp (the DLL only); does nothing until EnableFor (savestate_glue.h) succeeded.
// The caller must NOT hold the global critical region: the call takes it once and the GPU's callback takes it
// again, which needs a locking depth of 1.
// Declared in <rex/kernel/savestate_glue.h> (REX_KERNEL_API): bool InvalidateGpu(uint32_t guest_address, uint32_t length);

// ---------------------------------------------------------------------------------------------------------------
// T6: the page log (design 6.3, 6.4; plan G1-I and G1-F; savestate_log.cpp). One lock (a std::shared_mutex, "the
// log lock"): the miss, CanLoad, FrameStats and LastLoadCounts take it shared; LogLimit takes none (one load of a
// global); every other call here takes it exclusively. Before Enable succeeded, every call but SetSeams, LogLimit and
// the test calls SetCarryLimitForTest and TryLockLogForTest (which take the lock: their own notes) returns before the
// lock and does nothing (or answers "nothing": false, zeros, kNotStarted); SetSeams
// stores the seams whenever it is called, and LogLimit answers 65,536 (or what SetLogLimitForTest set after Enable).
// The T5 and T7 calls Map, PageKey, Enabled, MissCalls and SavePtr take no lock.
// After Disable (T15s) the log is OFF for good: Start, Boundary, Watch, Unwatch, MarkNotLoadable and Stop do nothing,
// WatchMasked returns false, CanLoad false and Load kNotStarted; the miss and the detector keep nothing (each finds
// the map zeroed or the log off) and none of them arms a page. Each of these tests OFF before it takes the log lock
// (T15s fix 1, ledger R204), so it returns even when Disable could not take the lock (a holder that never lets go),
// and again under the lock. SetSeams, the stats and the test calls work, and take the lock (they block on such a
// holder). Stop leaves the logs' memory to the process's exit.
//
// Frames (G1-F, "Frames, fixed"). Start opens no frame. Boundary(n) closes frame n-1 (if one is open) and opens
// frame n: the stores from then until the next Boundary are frame n's, and a frame's log holds, for each page it
// keeps that was stored to in the frame, one copy of the page as it was before the frame's first store to it. A
// savestate of frame F is the call Boundary(F): Load(F) gives the watched memory as it was at that call. "Frame n
// lists page p" means p was watched at the call Boundary(n). The log keeps the last `window` frames opened (the
// open one included); a page is armed and logged while it is watched or some kept frame lists it (design 6.4).

// Watches the pages [first_page, first_page + page_count) (page numbers, each canonicalised as
// PageKey(page << 12)). A page watched while a frame is open is armed at once; otherwise the call only records it
// and the next Boundary arms it. A range with first_page + page_count > 0x100000 is refused whole (nothing
// watched), page_count 0 does nothing. Exclusive lock; it may be called with the global critical region held (that
// order is the allowed one) and takes nothing else, from a hook on any guest thread (T11, T12) or with the guest
// threads parked.
// T11 fix 2 (ledger R155, R157): stamped watches. Each page key keeps the stamp of its last Watch: a Watch (and a
// WatchMasked that returns true) sets the key's stamp to the larger of the stored one and `seq`. A stamp is an order
// stamp of the memory changes (MemEvent::seq, CurrentMemSeq below); 0, the default, means "no stamp" and gives
// today's behaviour (every Unwatch with its default clears the page). Pass an event's seq or a CurrentMemSeq value,
// never kUnwatchAlways (a page watched with it could not be cleared). The stamps (8 bytes a key, 8 MiB) are made
// with the watched set, after Enable; a refused call changes no stamp.
REX_SAVESTATE_API void Watch(uint32_t first_page, uint32_t page_count, uint64_t seq = 0);
// Unwatch's default stamp: above every stamp, so the page is cleared whatever its stamp (today's behaviour).
inline constexpr uint64_t kUnwatchAlways = UINT64_MAX;
// Unwatches the pages, with Watch's refusals. A watched page is cleared only when its stamp is STRICTLY below `seq`
// (its last Watch is older than the change `seq` stamps), and the clear sets its stamp to 0; a watched page whose
// stamp is at or above `seq` stays watched, keeps its stamp and its mask (WatchMasked), and adds 1 to
// UnwatchSkippedPages() (one a page number of the range). A page not watched is left as it is. A cleared page stays
// armed and logged while any kept frame lists it, and stops being armed at the Boundary that drops the last such
// frame (design 6.4). Exclusive lock. Load does not change a stamp: a page Load puts back into or takes out of the
// watched set keeps the stamp it had (see Load).
REX_SAVESTATE_API void Unwatch(uint32_t first_page, uint32_t page_count, uint64_t seq = kUnwatchAlways);
// The pages Unwatch left watched because their stamp was at or above its seq, counted since the process started
// (never reset; Stop and Start keep it). 0 before Enable. Shared lock.
REX_SAVESTATE_API uint64_t UnwatchSkippedPages();
// T11s (plan G2-I; ledger R119, TS2): watches one page (by PageKey, as Watch) through a byte mask: bit (i & 7) of
// mask[i >> 3] set = byte i of the page is saved. The log still copies the whole page; Load writes, and its "already
// holds the copy" test compares, only the mask's bytes, and leaves every other byte of the live page as it is. One
// mask a page, read by every Load (no per-frame copy): so a page's mask never changes while the page is in the logged
// set. Returns true when the page is watched by this mask afterwards: a new mask on a page with none, or the same
// mask again (no change), or a page already watched whole (it stays whole: G2-I "a page also watched whole stays
// whole"; nothing changes). Returns false, with nothing changed and nothing watched: before Enable, a page number
// past 0xFFFFF, a DIFFERENT mask on a page that has one and is in the logged set, or any mask on a page in the
// logged set that has none (logged whole by a kept frame, not watched now). A whole Watch over a masked page drops
// its mask: the page is whole from then on, and every later Load, of any kept frame, restores it whole. Unwatch
// keeps the mask; it is dropped by the Boundary or Load that takes the page out of the logged set, and by Stop for a
// page not watched (Stop empties the logged set). (G2-I wrote `void`; the bool is ruling TS2's widening.) Exclusive
// lock, as Watch. `seq` as Watch's: a true return sets the key's stamp to the larger of the stored one and `seq`; a
// false return changes no stamp.
REX_SAVESTATE_API bool WatchMasked(uint32_t first_page, const uint8_t (&mask)[512], uint64_t seq = 0);
// Starts the log keeping `window` frames (1 to 64; the product passes 10). It opens no frame and arms nothing: the
// first Boundary arms every watched page. Another window, a second Start while started, or a Start before Enable
// changes nothing. Exclusive lock. T15s (P5, recon Q5): Start also sets the "protect_on_release seen on" bit to the
// seam's answer now (cleared when the seam is null or false); Boundary and Load set it when the seam answers true,
// and only Start clears it; Load refuses kProtectOnRelease while it is set (a release made with the cvar on during a
// kept frame left a page no-access that a load would not give back).
REX_SAVESTATE_API void Start(uint32_t window);
// Stops the log: every byte of the store map 0 (the whole megabyte), every log dropped and its memory given back
// to the OS. The watched set is kept; Start may follow. Exclusive lock; the guest threads parked.
REX_SAVESTATE_API void Stop();
// Closes the open frame and opens frame `frame` (seal, re-arm what the closed frame copied and every page a kept
// frame lists, drop the frame that fell out of the window). A frame number other than open + 1 drops every kept
// frame first: no load reaches across the gap. Does nothing before Start. Exclusive lock; the caller holds the
// guest threads parked ("threads parked", plan T9): a thread that kept a stale "quiet" across it would store into
// the new frame unlogged.
REX_SAVESTATE_API void Boundary(uint32_t frame);
// Whether Load(frame) would load: the log is started, `frame` is one of the kept frames (the last `window` opened)
// and every kept frame from `frame` to the open one is loadable (no overflow, no MarkNotLoadable). Shared lock.
REX_SAVESTATE_API bool CanLoad(uint32_t frame);
// kNoMemory (T15s, carry R66 N2) is the LAST enumerator: a printer of int(r) elsewhere keeps its numbers.
enum class LoadResult { kOk, kNotLoadable, kProtectOnRelease, kNotStarted, kNoMemory };
// Puts back, through the save view (SavePtr, design 6.9: no protection changes), every page that frame `frame`
// lists and that a kept frame from `frame` on copied: the oldest such copy is the page as at Boundary(frame). A
// page already holding its copy is skipped. A masked page (WatchMasked) is compared and written on its mask's bytes
// only; its other bytes keep their live values. A page logged that `frame` does not list is not written ("everything
// else stays as it is"). Then the frames above `frame` are dropped, frame `frame` is open again with an empty log,
// the watched set is the one at Boundary(frame), every page a kept frame lists is armed and the rest disarmed; the
// next call is Boundary(frame + 1). One exception to "an empty log" (ruling R64, review F1): a page that an older
// kept frame lists and `frame` does not, and that a frame from `frame` on copied, is not written back but its
// oldest such copy (the page as at Boundary(frame)) is carried into the reopened frame's log, counted in its pages
// and against LogLimit() (one that does not fit is an overflow of the reopened frame), and the page stays disarmed
// for the rest of that frame; so a later Load of the older frame still finds the copy (design 6.4). Refuses, with
// no byte written, in this order: kNotStarted (never started, stopped, or Disable ran), kProtectOnRelease (the
// protect_on_release seam answers true now, or answered true at Start, a Boundary or a Load since the last Start:
// see Start), kNotLoadable (CanLoad false), kNoMemory (T15s: the buffers the load grows could not be reserved:
// std::bad_alloc, or a reservation above SetCarryLimitForTest's limit; the log, the map and every guest byte are as
// before the call). Every buffer is reserved before the first write, from a first walk of the same copies that
// writes nothing; after the first write the load allocates nothing (a carried copy's chunk comes from the pool the
// dropped frames' chunks went back to; carries past the reopened frame's limit are counted as overflow and never
// buffered).
// Exclusive lock; the guest threads parked. After the lock is released and before it returns, it calls the
// invalidate seam once for each run of adjacent restored physical pages, with (A0 address, length).
// The watch stamps (Watch, T11 fix 2) are not rewound: a page the load puts back into the watched set keeps the
// stamp it has now (0 when an Unwatch cleared it), and a page the load takes out of it keeps its stamp until a
// Watch raises it or an Unwatch finds it watched. The order stamps never go back, so a stamp issued after the load
// is above every stamp a page holds.
REX_SAVESTATE_API LoadResult Load(uint32_t frame);
// Marks a kept frame not loadable (T14: a thread not parked, an unlisted thread). The first non-zero reason is kept;
// reason 0 and a frame not kept are ignored. Exclusive lock.
REX_SAVESTATE_API void MarkNotLoadable(uint32_t frame, uint32_t reason);
// A kept frame's counts: pages = copies in its log (carried copies of Load included), overflow = pages refused by
// the limit (or by no memory), kind3_miss = misses on kept pages from a thread whose kind is 3, not_loadable =
// MarkNotLoadable's reason (0 = none). A frame not kept gives all zero. Shared lock.
// T15f (plan R-22, ledger R256): kind3_page = the page key of the frame's FIRST kind-3 miss (0xFFFFFFFF = none) and
// kind3_thread = that miss's thread's kind name (the thread_kind_name seam's answer; null = none, or no such seam, or
// read while the winning miss had not stored it yet). First wins: a later kind-3 miss in the frame changes neither.
// Reset with the frame (Retire); a frame not kept gives the defaults.
struct LogStats {
  uint32_t pages;
  uint32_t overflow;
  uint32_t kind3_miss;
  uint32_t not_loadable;
  uint32_t kind3_page = 0xFFFFFFFFu;
  const char* kind3_thread = nullptr;
};
REX_SAVESTATE_API LogStats FrameStats(uint32_t frame);
// The counts of the last Load that returned kOk: pages written, pages skipped because they held their copy, runs
// of adjacent written physical pages (the invalidate seam's calls, when the seam is set), and (T15s, R60 F2; the LAST
// member) the invalidate calls that returned false (see Seams). Zero before any. Shared lock.
struct LoadCounts {
  uint32_t restored;
  uint32_t skipped_equal;
  uint32_t runs;
  uint32_t invalidate_none;
};
REX_SAVESTATE_API LoadCounts LastLoadCounts();
// For host tests (T15s): Load's reservations (the carried keys, the carried pages and the restored physical keys,
// each checked on its own, in bytes) above `bytes` throw std::bad_alloc inside Load as a failed reservation would.
// 0 = no limit (the start). Read by Load under the exclusive lock, where it reserves. Exclusive lock; like SetSeams it
// stores its value before Enable too.
REX_SAVESTATE_API void SetCarryLimitForTest(size_t bytes);
// The most pages one frame's log holds: 65,536 unless SetLogLimitForTest changed it. A frame takes the limit in
// force when it is opened. One load of a global.
REX_SAVESTATE_API uint32_t LogLimit();
// For host tests: the limit for frames opened from now on (1 to 65,536; another value changes nothing). Exclusive
// lock.
REX_SAVESTATE_API void SetLogLimitForTest(uint32_t pages);
// For host tests (T11s, the observers' lock rule): tries to take the log lock exclusively and, when it got it,
// releases it at once. True = it was free. Works before Enable too (the lock exists from the start). It must not be
// called by a thread that holds the lock.
REX_SAVESTATE_API bool TryLockLogForTest();
// For host tests (T17a): LoggedHostWrite calls `hook` (null = none, the start) inside its shared hold of the log
// lock, after its copy, before the hold ends, on its logged path (4) only. An atomic store; no lock.
REX_SAVESTATE_API void SetLoggedWriteHookForTest(void (*hook)());

// T9's: a guest thread's wait record (plan G1-F; brief t9-brief.md W1, W3). Declared here because Seams carries it.
// It is a member of the SDK's thread object (XThread), reached through the current_record seam. The owning thread
// writes it through std::atomic_ref: on a wait's step from depth 0 to 1, site, sp and lr (relaxed), then depth
// (release). A leave from depth 2 or more stores depth - 1 (release); the leave from 1 stores depth 0 (seq_cst), then
// loads the cut generation (seq_cst), and when a held cut gates the thread it stores 1 again (seq_cst), waits and
// loops (T14 fix 2, rex_savestate_wait_leave); the switch found off before that store or after a wake (Disable ran)
// ends the loop at depth 0 (T15s fix 1, K3). Another thread (the census) reads depth (acquire), then the three, and
// takes depth 0 as "no site". kind is the thread's kind (see KindOfStart), written once before the thread can be
// counted and read by the census.
struct ThreadRecord {
  uint32_t depth;
  int site;
  uint32_t sp;
  uint32_t lr;
  uint8_t kind;
  uint8_t ended;  // set once by MarkThreadEnded (thr_end counted once, ruling K4); also the census's alive filter
                  // (ThreadCensus hides a marked thread, ledger R85), so it is set only after the thread's last guest
                  // instruction or after UnregisterThread (T9f review F1)
  // T15f (plan R-22, M3; ledger R256): the kind's name (a string literal, static storage; null = none), kept where the
  // kind is kept: XThread::Create stores KindNameOfStart(start) beside the kind (before the thread exists), and
  // BindHostThreadKind stores its name beside its kind (the thread itself). Stores and loads relaxed (atomic_ref).
  // Read by KindNameOfCurrentThread (the thread itself) only.
  const char* kind_name;
};
// What the page log asks the glue (plan G1-F). Each may be null. What each may do (review F4, re-review N1, carried
// to T9, T15). No seam may throw: each is called from code that holds the page log's lock or is half way through a
// load, and nothing there catches.
// - thread_kind (null = kind 0): called inside the miss (preserve_all) on a kept page, under the page log's SHARED
//   lock, on the storing guest thread, so on many guest threads at once: it must be thread-safe. It must run no
//   VEX code when the DLL is built without AVX (no CRT memcpy, memset or memcmp, nothing compiled with AVX: the miss
//   does not save the YMM upper halves then); make no guest store that tests the store map (a second shared
//   acquire waits behind a queued exclusive one); take no lock (none that a thread holding the page log's lock
//   exclusively may wait for, and never the global critical region); allocate nothing; and reach nothing of the page
//   log (call no rex::savestate function but the three below). Reading a thread-local or the current thread's
//   record is the intent. The bound seam, KindOfCurrentThread (review F6), calls exactly these, each lock-free:
//   detail::CurrentRecordSeam (one load of the stored seam); the current_record seam it returns (the glue's binding
//   reads two thread-locals, XThread::IsInThread and XThread::GetCurrentThread); and, for a thread with no record,
//   HostThreadKind (one thread-local load).
// - protect_on_release (null = off): called by Load under the page log's EXCLUSIVE lock, with the guest threads
//   parked. It calls no rex::savestate function that takes the page log's lock (that deadlocks on the same thread;
//   see the T6 lock rules above for which take it), writes no watched page (a store to a disarmed watched page is
//   not logged, so the load would lose it), and never takes the global critical region; reading the
//   protect_on_release cvar is the intent.
// - protect_on_release is also called by Start and Boundary under the exclusive lock (T15s: the sticky bit, see
//   Start), with the same rules.
// - invalidate (null = skipped): read by Load under the lock and called after the lock is released, before Load
//   returns, once a run of restored physical pages, with an A0 address; a SetSeams that returns between the two
//   does not stop the old seam's calls for that load. It may take the global critical region (InvalidateGpu does)
//   and may call CanLoad or FrameStats; it must not call Load, Boundary or another exclusive call (the guest threads
//   are still parked and the load is not finished for its caller). It returns true when it invalidated something;
//   false means nothing in the range was GPU-watched, or the range is in the wrong heap or out of range (not told
//   apart; InvalidateGpu's result). Load counts the false answers (LoadCounts::invalidate_none, T15s).
// - current_record and read_sp_lr are T9's and unused by the log.
struct Seams {
  uint8_t (*thread_kind)();
  bool (*protect_on_release)();
  bool (*invalidate)(uint32_t, uint32_t);
  ThreadRecord* (*current_record)();
  void (*read_sp_lr)(uint32_t* sp, uint32_t* lr);
  // T15f (plan R-22, ledger R256; the LAST member, so a positional Seams{...} of five leaves it null): the calling
  // thread's kind name (null = not asked). Called inside the miss, under the page log's SHARED lock, only where a
  // kind-3 miss is counted, with thread_kind's rules (no lock, no allocation, no log call, nothing of the page log).
  // The glue binds KindNameOfCurrentThread.
  const char* (*thread_kind_name)();
};
// Replaces the seams. Exclusive lock. Unlike the other T6 calls it works before Enable too (review F3): seams set
// before Enable are in force once the log runs.
REX_SAVESTATE_API void SetSeams(const Seams& seams);

// ---------------------------------------------------------------------------------------------------------------
// T8: the announce and the detector (design 6.5; plan G1-I, G1-F; brief t8-brief.md, rulings A1-A11;
// savestate_announce.cpp).
//
// The announce. BeforeHostWrite(host_pointer, length) and BeforeHostWriteSlow are declared in rex/types.h (above):
// BeforeHostWrite is one test of g_on and calls nothing while the switch is off. Host code (the SDK's kernel, audio
// and GPU code) calls it BEFORE it writes guest memory, with the host pointer and the length of the bytes it is about
// to write; endian_store's assignment from a T, memory::store and memory::store_and_swap call it themselves where
// REX_SAVESTATE_ANNOUNCE is defined (the DLL's targets that hold sites; never the plain exe). With the switch on,
// BeforeHostWriteSlow keys each 4 KB page of the host range [host_pointer, host_pointer + length) by the FILE page
// that host address reaches (rule A7): a pointer in the 4 GB view (virtual_membase + guest offset, the view's own
// host offset included, so an E0 pointer gives its A0 key) or in the raw physical view (virtual_membase +
// 0x100000000, the product's physical_membase) gives the key of that file page (a physical page: its A0 page); a
// pointer in neither does nothing, and length 0 does nothing. On a thread whose host kind is not 3, every page of
// the range whose key byte in the store map is armed gets the miss (rex_savestate_miss) for that page, in page
// order, before the call returns, so the page log holds its copy before any byte of the write lands; a page not
// armed gets nothing. On a thread whose host kind is 3 nothing is logged and no map byte changes: the write is
// counted by the detector under DetectorSite::kHelperKind3 instead (below).
// Threads: any thread at any time; it takes the page log's lock shared, through the miss or the detector, and so
// must not be called with that lock held exclusively, nor (like the miss) by a seam of SetSeams.

// The host thread's kind (G1-F, B2): thread-local, 0 until the thread sets it. 3 = free running (the command
// processor's thread, the vsync worker, the kernel dispatch thread): its writes are counted by the detector, never
// logged; 2 = idle at the cut (the audio worker, the XMA decoder thread): read by T9, changes nothing here. Each of
// those threads sets its kind first thing in its body, unconditionally (they start before Enable).
// T15f (plan R-22, M3): every kind setter takes the kind's name too (a string literal, static storage; null = none),
// kept in a thread-local beside the kind. Plain-path cost (B7's list; T15f fix 1, ledger R258): the name store at a
// thread's start (XThread::Create, KindNameOfStart into the record), the bind stores (BindHostThreadKind: the
// thread-local and the record), and the timer APC scope's name save, store and restore (HostThreadKindScope).
REX_SAVESTATE_API void SetHostThreadKind(uint8_t kind, const char* name);
REX_SAVESTATE_API void BindHostThreadKind(uint8_t kind, const char* name);
// The calling thread's kind (T9's kind reader calls it). No lock.
REX_SAVESTATE_API uint8_t HostThreadKind();
// The calling thread's kind name, the thread-local beside HostThreadKind (null until a setter ran). No lock.
REX_SAVESTATE_API const char* HostThreadKindName();

// Sets the calling thread's kind and name for the scope's life and puts the kind and name it found back when it ends
// (T8 ruling T2: the timer queue's thread, a rexcore thread that no SetHostThreadKind call can reach, runs the timer's
// APC queueing as kind 3). Nested scopes restore in order. Thread-local, no lock.
class REX_SAVESTATE_API HostThreadKindScope {
 public:
  HostThreadKindScope(uint8_t kind, const char* name);
  ~HostThreadKindScope();
  HostThreadKindScope(const HostThreadKindScope&) = delete;
  HostThreadKindScope& operator=(const HostThreadKindScope&) = delete;

 private:
  uint8_t saved_;
  const char* saved_name_;
};

// The detector's sites (design 6.5): one value a detector row of T8's site table (t8-table-ruling.md), and
// kHelperKind3 for every announce (helper or hand) made on a kind-3 thread (the vblank path, the kernel dispatch
// thread, the timer's APC queueing and the command processor's helper writes among them).
enum class DetectorSite : uint32_t {
  kHelperKind3 = 0,
  kCpEventWriteExt = 1,       // graphics/command_processor.cpp EVENT_WRITE_EXT: copy_and_swap_16_unaligned
  kCpSampleCountsZpd = 2,     // graphics/command_processor.cpp EVENT_WRITE_ZPD: memset and the sample counts
  kD3d12SampleCountsZpd = 3,  // d3d12/command_processor.cpp EVENT_WRITE_ZPD: memset and the sample counts
  kD3d12OcclusionResult = 4,  // d3d12/command_processor.cpp WriteGuestOcclusionResult
  kD3d12Memexport = 5,        // d3d12/command_processor.cpp: both memexport copies (the page tells them apart)
  kD3d12ResolveReadback = 6,  // d3d12/command_processor.cpp: the resolve readback copy
};

// The detector, by hand: at a site where a free-running host thread writes guest memory without a helper, called
// with the host pointer and length of the write (before or after it: it copies nothing). One test of g_on, then
// DetectorNoteSlow. While the page log is started and a frame is open, every 4 KB page of the range (keyed as the
// announce keys it) that the log keeps (watched now or listed by a kept frame: armed or not) is counted in the open
// frame with (page key, thread, site), whatever the calling thread's kind. It never calls the miss and never changes
// a map byte. Threads: any thread at any time; takes the page log's lock shared.
REX_SAVESTATE_API void DetectorNoteSlow(const void* host_pointer, size_t length, DetectorSite site);
inline void DetectorNote(const void* host_pointer, size_t length, DetectorSite site) {
  if (g_on) {
    DetectorNoteSlow(host_pointer, length, site);
  }
}

// T17a (ledger R332, R333): a host write that is LOGGED like a guest store and cannot straddle a frame boundary.
// Copies `length` bytes from `source` to `host_pointer`. In order: (1) the detector's count, the same counts and kept
// triples DetectorNote(host_pointer, length, site) gives, taken before the log lock; (2) the switch off (no map),
// length 0, or a range outside the host span: the plain copy, nothing else; (3) the log Off (after Disable), tested
// before the lock: every armed page of the range disarmed, then the copy, no lock taken; (4) otherwise, under ONE
// shared hold of the page log's lock, from before the first claim until after the copy: every 4 KB page of the range
// (keyed as the announce keys it) whose map byte is not 0 gets the miss's per-page rule (not logging or not kept by
// the log: disarmed, L5; else claimed and copied into the open frame's log), pages whose map byte is 0 are skipped
// (A8), then the copy. So every exclusive taker of the lock (Boundary, Load among them) runs wholly before or wholly
// after it, and the write lands in the frame whose log holds the pages' prior bytes. Never counted as a kind-3 miss
// (kind3_miss marks a kind-3 store that can straddle a boundary; this one cannot): any thread kind may call it, and
// ruling T1 still holds for every other kind-3 write. Restriction: `host_pointer` must be a host pointer that is
// never host-protected (the raw physical view, Memory::TranslatePhysical): a fault inside the hold would wait on the
// global critical region with the log lock held. One caller: site 6 (kD3d12ResolveReadback,
// d3d12/command_processor.cpp). Takes the page log's lock shared; allocates nothing beyond the miss's own copy slots.
REX_SAVESTATE_API void LoggedHostWrite(void* host_pointer, const void* source, size_t length, DetectorSite site);

// A kept frame's detector counts: count = writes counted in the frame (one a page), kept = how many of the first
// triples are held (at most kDetectorKept); thread = the OS thread id of the writer (GetCurrentThreadId on Windows,
// gettid on Linux). Kept and dropped with the frame, and rewound by Load as the frame's log is (the frames above the
// loaded one are gone, the reopened one starts at zero). A frame not kept gives all zero. Shared lock.
inline constexpr uint32_t kDetectorKept = 64;
struct DetectorTriple {
  uint32_t page_key;
  uint32_t thread;
  DetectorSite site;
};
struct DetectorStats {
  uint32_t count;
  uint32_t kept;
  DetectorTriple triples[kDetectorKept];
};
REX_SAVESTATE_API DetectorStats DetectorFrameStats(uint32_t frame);

// ---------------------------------------------------------------------------------------------------------------
// T9: the wait count, the thread kinds, the event counters (design 6.6, 6.11; plan G1-I, G1-F; brief t9-brief.md,
// rulings W1-W13; savestate_threads.cpp, and the census in savestate_glue.cpp).
//
// Wait sites (plan G1-I): 0 an SDK wait; 1 the lanes' turn wait; 2 the audio lockstep; 3 an inline completion; 4 the
// game's GPU-progress wait; 5 the loader gate. The enter and leave are rex_savestate_wait_enter and
// rex_savestate_wait_leave, declared below the namespace.

// A thread's kind from its guest start address: ledger R43's D6 table (1 a game thread, 2 idle at the cut, 3 free
// running); an address not in the table gives 0 ("unlisted"). Start 0 (a host thread) is not in the table and gives 0:
// such a thread's kind is the one it set with SetHostThreadKind. A pure function; any thread, no lock.
REX_SAVESTATE_API uint8_t KindOfStart(uint32_t start);
// T15f (plan R-22, M3): the table row's name for a start address (a string literal), "guest" for a start not in the
// table. XThread::Create stores it into the new thread's record beside KindOfStart's kind. Pure; any thread.
// T15f fix 1 (ledger R258, review nit 1): start 0 (a host thread) gives "host", never "guest"; the thread's body
// overwrites it when it binds (BindHostThreadKind).
REX_SAVESTATE_API const char* KindNameOfStart(uint32_t start);
// T15f fix 1 (ledger R258, review 4): the kind names outside the start table, one word each (no spaces: a log line's
// fields split on spaces, e.g. the frame line's kind3_thread=<name>). Every SDK caller of BindHostThreadKind and
// HostThreadKindScope passes one of these (the table's own names follow the same rule); kHostKindNames lists them for
// the host test's walk (savestate_threads_host_test.cpp, beside test_seams::KindTableName's walk of the table).
inline constexpr char kNameHost[] = "host";    // KindNameOfStart(0)
inline constexpr char kNameGuest[] = "guest";  // KindNameOfStart(a start not in the table)
inline constexpr char kNameAudioWorker[] = "audio_worker";
inline constexpr char kNameXmaDecoder[] = "xma_decoder";
inline constexpr char kNameGpuCommands[] = "gpu_commands";
inline constexpr char kNameGpuVsync[] = "gpu_vsync";
inline constexpr char kNameKernelDispatch[] = "kernel_dispatch";
inline constexpr char kNameTimerApc[] = "timer_apc";
inline constexpr const char* kHostKindNames[] = {kNameHost,         kNameGuest,          kNameAudioWorker,
                                                 kNameXmaDecoder,   kNameGpuCommands,    kNameGpuVsync,
                                                 kNameKernelDispatch, kNameTimerApc};

// One row of the thread census (plan G1-I, G1-F): the thread's id, guest start address (0 for a host thread), the
// wait record as read (depth; site, sp, lr only at depth 1 or more, else -1, 0, 0), the thread's kind and the guest
// address of its KTHREAD.
// Exactness (review F3): a row's site, sp and lr are exact only for a thread that stays in one wait while the census
// reads it (a parked thread). For a running thread the reader's depth load and its field loads can straddle a leave
// and a re-enter, so the three may come from two different waits (or a mix of them); nothing detects or retries that.
// ctx_hash (T14, plan R-15 as amended by ledger R182) is the last field, so an older brace-init of eight values still
// compiles and leaves it 0: CtxHash of the thread's own context, filled by ThreadCensus (savestate_glue.cpp) through
// CensusCtxHash, for rows of kind 1 and 2 only (T14 fix 1, review M-2: only those are ever parked); 0 for a row of any
// other kind (0, 3, ...), for a thread with no context, and in every row BuildThreadRow and CensusAdd make (they never
// read a context). Exact, like site, sp and lr, only for a parked thread.
struct ThreadRow {
  uint32_t id;
  uint32_t start;
  uint32_t depth;
  int site;
  uint32_t sp;
  uint32_t lr;
  uint8_t kind;
  uint32_t kthread;
  uint64_t ctx_hash;
};
// T14 (plan R-15, ledger R182): FNV-1a 64 (offset basis 0xCBF29CE484222325, prime 0x100000001B3) over, in this order,
// r1, r2, r13 to r31, f14 to f31 (each as its 64-bit pattern, 8 bytes in host order), v14 to v31 and v64 to v127
// (each as its 16 bytes), then cr2, cr3 and cr4 (each as its 4 bytes lt, gt, eq, so; T14 fix 1, review M-1): the
// non-volatile registers of the PPC ABI (context.h's SaveNonVolatiles set, plus the three non-volatile CR fields) plus
// r1, r2 and r13. Nothing else: r0, r3 to r12, f0 to f13, v0 to v13, v32 to v63, lr, ctr, xer, cr0, cr1 and cr5 to
// cr7 are volatile across a call (a wait call's own arguments and scratch); fpscr, vscr_sat and msr are limited-access
// state only the thread itself changes; the rest is the host's. Pure; any thread; the caller keeps the context alive
// across the call.
REX_SAVESTATE_API uint64_t CtxHash(const ::PPCContext& ctx);
// The census row's hash (T14 fix 1, review M-2): CtxHash(*ctx) when kind is 1 or 2 and ctx is not null; 0 otherwise
// (kind 0, kind 3 and any other kind are never parked, so their context is never read). ThreadCensus calls it for each
// row it writes. Pure; any thread.
REX_SAVESTATE_API uint64_t CensusCtxHash(uint8_t kind, const ::PPCContext* ctx);

// T15f (plan R-21, G3-I; ledger R256): a parked thread's whole hashed set, copied at a save and written back at a
// load; since R-34 for kind 1 and kind 2 alike (kind 1 rows parked at their saved site, sp and lr; idle host kind 2
// rows; T16a carry 4).
// kNvSetBytes = CtxHash's set in CtxHash's order (r1, r2, r13..r31 and f14..f31 as 8 bytes each, v14..v31 by name and
// then v64..v127 as one run of 16 bytes each, cr2, cr3, cr4 as 4 bytes each), so FNV-1a over the bytes CopyNvSet writes
// equals CtxHash of the context, by construction. Not SaveNonVolatiles' 1600 (no r1, r2, r13, no CR field).
inline constexpr size_t kNvSetBytes = 1636;
// The pure pair (savestate_threads.cpp; host-tested): member by member in CtxHash's order, nothing else read or written.
// out / in hold kNvSetBytes bytes. Any thread; the caller keeps the context alive and still (a parked thread).
REX_SAVESTATE_API void CopyNvSet(const ::PPCContext& ctx, uint8_t* out);
REX_SAVESTATE_API void WriteNvSet(::PPCContext& ctx, const uint8_t* in);
// The kinds whose set may be copied and written: 1 and 2 (the parked kinds). Pure.
REX_SAVESTATE_API bool NvAllowed(uint8_t kind);
// True only while a cut is held (the generation odd, seq_cst) AND the calling thread is its owner (the current record
// equals the owner; a caller with no record owns a cut it began, which claimed null). Owner equality alone is not
// enough: at rest the owner is null, which a caller with no record also is. No lock.
REX_SAVESTATE_API bool CutHeldByCaller();
// The glue's exports (savestate_glue.cpp, DLL only; wiring, no host check): the thread with this id looked up under the
// global critical region by threads_by_id_locked (as ThreadCensus), its record's kind read (ReadThreadRecord) and
// NvAllowed tested. CopyThreadNv: false = no such thread (or no context) or the kind not 1 or 2; else CopyNvSet into
// out. WriteThreadNv: the same, and false when CutHeldByCaller() is false; else WriteNvSet from in. The caller (the
// driver, rb_driver.cpp) calls CopyThreadNv at a parked save and WriteThreadNv inside LoadFrame, both inside its cut.
// Declared in <rex/kernel/savestate_glue.h> (REX_KERNEL_API): bool CopyThreadNv(uint32_t thread_id, uint8_t* out);
// Declared in <rex/kernel/savestate_glue.h> (REX_KERNEL_API): bool WriteThreadNv(uint32_t thread_id, const uint8_t* in);

// T16a (rulings Z9, Z12, R283; ledger R279-R281): the judge's reads of the log, its miss-drop control and the
// free-running register (the judge, wt-rbk src/rollback/rb_judge*, is their caller; no caller in the plain exe but
// NoteFreeRunning's one registration).
// ListedKeys: the keys watched now (g_watched, after every Watch, WatchMasked and Unwatch so far; one key per page as
// PageKey gives it, so aliases of one physical page appear once), in ascending order. Writes the first min(count,
// max) keys to out and returns the count; out == nullptr writes nothing and returns the count. 0 before Enable and
// before the first Watch. Takes the log lock SHARED and reads g_watched directly (never WatchedSnapshot, which writes
// g_snapshot); does not test the off mark (a read, like FrameStats). Any thread.
REX_SAVESTATE_API size_t ListedKeys(uint32_t* out, size_t max);
// ListedMask: true when the key is watched now AND masked (WatchMasked); then mask512 receives its 512 bytes in the
// SDK's own bit order, the one Load's MaskedCopy applies: byte i of the page is saved when bit (i & 7) of
// mask512[i >> 3] is set. False, with mask512 not written, for a whole key, an unwatched key (also one that Unwatch
// dropped while a kept frame still holds its mask), a key past 0xFFFFF, before Enable, and for mask512 == nullptr.
// Takes the log lock SHARED. Any thread.
REX_SAVESTATE_API bool ListedMask(uint32_t key, uint8_t* mask512);
// SetMissDropForTest: 0 = off (the default); any other value = on: EVERY armed page a miss claims is dropped (B5 of
// G3-F: N = 1; zero or not zero only): the claim (1 -> 2) is made, no log slot is taken, nothing is copied, the other
// alias bytes are cleared, the key byte is stored 0. While in the logged set the page then stays unlogged in EVERY
// later frame (R281: Rearm re-arms only the closing frame's copies and newly joined pages) until Stop + Start
// (RetireForTest) or an overflowing frame re-arms it. Relaxed atomic, no lock. Only the judge's control (a) sets it.
REX_SAVESTATE_API void SetMissDropForTest(uint32_t every);
// The free-running register (Z12): guest byte ranges a host writer changes while the guest threads are parked (the
// kernel's 1 ms timer), which a load does not rewind and the judge allows. At most kFreeRunningMax ranges, kept in
// the order noted. name is kept as given, never copied (pass a string literal). Neither function tests Enable, the
// off mark or Start: the registration runs at the kernel module's start in both exes. Both take the register's own
// mutex (not the log lock). Any thread.
// NoteFreeRunning (savestate_glue.cpp, DLL only, for its log call): detail::AddFreeRunning, and when that refuses (a
// ninth range) one REXLOG_ERROR line; nothing is stored then.
// FreeRunning: writes the first min(count, max) ranges to out and returns the count; out == nullptr writes nothing and
// returns the count.
struct FreeRunningRange {
  uint32_t address, bytes;
  const char* name;
};
inline constexpr size_t kFreeRunningMax = 8;
// Declared in <rex/kernel/savestate_glue.h> (REX_KERNEL_API): void NoteFreeRunning(uint32_t guest_address, uint32_t bytes, const char* name);
REX_SAVESTATE_API size_t FreeRunning(FreeRunningRange* out, size_t max);
namespace detail {
// NoteFreeRunning's host-tested part (savestate_log.cpp): stores the range and returns true, or returns false and
// stores nothing when kFreeRunningMax ranges are held already.
REX_SAVESTATE_API bool AddFreeRunning(uint32_t guest_address, uint32_t bytes, const char* name);
}  // namespace detail
// Builds a row from a record ALREADY READ (record.depth first, then the rest, as the record's rule says): depth 0
// gives site -1, sp 0, lr 0; any other depth gives the record's site, sp and lr. id, start, kind and kthread are
// carried. Pure; any thread.
REX_SAVESTATE_API ThreadRow BuildThreadRow(uint32_t id, uint32_t start, uint8_t kind, uint32_t kthread, const ThreadRecord& record);
// Reads a live record by its rule (depth with acquire, then site, sp, lr, kind, each through std::atomic_ref) into a
// plain copy. Any thread; the record must stay alive across the call (the census holds the thread list's lock).
REX_SAVESTATE_API ThreadRecord ReadThreadRecord(const ThreadRecord& record);

// One step of the census (ledger R85): reads `live` ONCE (ReadThreadRecord) and decides on that copy. A copy whose
// ended byte is not 0 adds one to *ended and writes nothing else (no row, no slot used). Any other copy is listed:
// when *listed < capacity, out[*listed] = BuildThreadRow(id, start, copy.kind, kthread, copy); in either case *listed
// goes up by one. listed and ended must not be null; out may be null only when capacity is 0. Pure apart from those
// writes; any thread; the record must stay alive across the call (the census holds the thread list's lock).
REX_SAVESTATE_API void CensusAdd(uint32_t id, uint32_t start, uint32_t kthread, const ThreadRecord& live, ThreadRow* out,
               size_t capacity, size_t* listed, size_t* ended);

// The census (savestate_glue.cpp, the DLL only): under the global critical region it passes each thread of the
// kernel's thread list to CensusAdd, so out gets one row for each thread ALIVE, at most `capacity` rows. It returns
// the number listed (above capacity when out was too small: then only the first `capacity` rows are written) and,
// when ended_left_out is not null, writes there the number of threads still in the list that it left out as ended.
// "Alive" means: the record's ended byte is 0. The list keeps a thread until its last handle is released (the game
// never closes some), so a list entry alone does not mean alive (ledger R85). The ended byte is written only while
// the switch is on (CountThreadEnd, ruling K4): a thread that ended while the switch was off is still listed (T10's
// order: EnableFor runs inside kernel_init, runtime.cpp:122, before the first guest or host XThread, so thr_new counts
// all of them). A thread that ends while the census runs may land on either side. With no kernel state it returns 0
// and writes 0 to *ended_left_out. Logs nothing under the lock. Works with the switch off too (it is a read). Any
// thread that may take the global critical region. Its rows are exact for parked threads only (see ThreadRow).
// T14: each row written also gets ctx_hash = CensusCtxHash(row kind, the thread's thread_state()->context()), read
// under the same lock: CtxHash for a row of kind 1 or 2, 0 for any other kind and when the thread has no thread state
// or context (T14 fix 1, review M-2: no context of a row that is never parked is read).
// Declared in <rex/kernel/savestate_glue.h> (REX_KERNEL_API): size_t ThreadCensus(ThreadRow* out, size_t capacity, size_t* ended_left_out = nullptr);

// The per-frame event counters (design 6.11; plan G1-I, G1-F). One field a Counter, in the same order.
enum class Counter : uint32_t {
  kVaAlloc,
  kVaFree,
  kPaAlloc,
  kPaFree,
  kThrNew,
  kThrEnd,
  kSusp,
  kDetector,
  kHeapSegAlloc,
  kHeapSegFree,
  kFibNew,
  kFibDel,
};
inline constexpr uint32_t kCounterCount = 12;
struct FrameCounts {
  uint32_t va_alloc, va_free, pa_alloc, pa_free, thr_new, thr_end, susp, detector;
  uint32_t heap_seg_alloc, heap_seg_free, fib_new, fib_del;
};
// Adds one to the counter's field; nothing while the switch is off. Each field is a std::atomic, added to relaxed:
// any thread at any time, no lock. Exported: the game counts the last four (T12, T13). SDK sites call it behind their
// own test of g_on.
REX_SAVESTATE_API void Count(Counter counter);
// Hands over every field and zeroes it, one exchange(0) a field: a count that lands between two fields' exchanges is
// in this take or the next, never lost. Any thread; out must not be null.
REX_SAVESTATE_API void TakeCounts(FrameCounts* out);

// The calling thread's kind (the glue binds the thread_kind seam to it; ruling K7): the kind byte of the calling
// thread's record (the current_record seam) when it has one, else HostThreadKind() (a host thread with no record,
// such as the timer queue's). It runs inside the miss, so it keeps the thread_kind rule (at Seams): it calls
// detail::CurrentRecordSeam (one atomic load of the stored seam), then the current_record seam it returns (the glue's
// binding reads two thread-locals), then loads one byte; with no record it calls HostThreadKind (one thread-local
// load) instead. No other call; no lock, no allocation, no VEX code in the product build, nothing of the page log.
REX_SAVESTATE_API uint8_t KindOfCurrentThread();
// T15f (plan R-22, M3): the calling thread's kind name, as KindOfCurrentThread reads the kind: the record's kind_name
// when the thread has a record, else HostThreadKindName(). The same rules (the thread_kind_name seam is bound to it).
REX_SAVESTATE_API const char* KindNameOfCurrentThread();

// A thread's end, counted once (brief W8, ruling K4): true the first time it is called for a record (one exchange of
// record->ended through std::atomic_ref), false after that. Any thread; the record must be alive.
REX_SAVESTATE_API bool MarkThreadEnded(ThreadRecord* record);
// One test of the switch; then, for a record not null whose MarkThreadEnded returns true, Count(kThrEnd). Called on
// every path a thread ends by (xthread.cpp), so a thread ended on two paths counts one. A call site marks only after
// the thread's last guest instruction (or after UnregisterThread): the census hides a marked thread (ledger R85; T9f
// review F1), so a mark made earlier, or on another thread that is still running, would hide a live thread.
REX_SAVESTATE_API void CountThreadEnd(ThreadRecord* record);

// T11s: the saved list's observers (plan G2-I; ledger R119, TS3, TS6; savestate_observe.cpp). Each observer is one
// atomic pointer, set and cleared at any time from any thread (null = none). Every event is delivered on the thread
// that calls the note, only while the switch is on (one test of g_on), after the operation succeeded, and with no
// lock taken by the note itself, so after the heap call returned and dropped its lock: two events about the same
// pages can arrive in the other order than their changes took effect. Order events by `seq`, never by arrival (T11
// fix 2, ledger R155, R157). No site holds the page log's lock. The global critical region is not held at the
// four memory exports (xboxkrnl_memory.cpp), the created site, or the Execute, Exit and Terminate end sites
// (xthread.cpp); but the ~XThread end site can run under it: when the last handle drop deletes the thread, the
// destructor runs inside ObjectTable::RemoveHandle (global critical region taken) -> XObject::Release -> delete
// (review M1, ledger R127). No live route to an ended event from there is known (the other three end sites mark the
// thread first), but an observer must not assume the region is free at an ended event. An observer swapped out
// while a note runs may still get that one event.
struct MemEvent { uint8_t op; uint32_t base, size, flags, lr, r1, thread_id; uint64_t seq; };
    // op: 1 virtual allocate (flags = the MEM_ type as granted), 2 virtual free or decommit (flags = the free type),
    // 3 physical allocate (flags = the export's protect_bits), 4 physical free (flags = the export's type); base and
    // size as GRANTED (observation 0813; for ops 2 and 4 the pages the heap acted on, HeapPagesActedOn); lr and r1
    // of the calling guest thread when the export succeeded (the T9 seam read_sp_lr), 0 and 0 from a host thread or
    // with the seam unset; thread_id = the calling XThread's thread_id(), 0 when the caller has none (passed by the
    // site).
    // seq (T11 fix 2, ledger R155, R157; the LAST member, so an older brace list that stops before it gives 0): the
    // order stamp of the allocation-state change that serialises the event's pages, the export's MemEventScope
    // stamp: the first stamp taken on the calling thread inside the export's heap call. For a virtual heap that is
    // the heap's own change; for a physical view (A0, C0, E0) it is the PARENT heap's change (each PhysicalHeap call
    // changes the parent's table first, then the view's), which orders the reuse of a physical page across views.
    // Two events about the same page key carry stamps in the order their changes took effect. Never 0 on an event
    // delivered while the switch stays on: the first stamp is 1, the scope is open whenever the switch was on at
    // its open, and every heap call an export notes after succeeded by changing a page table, so it took a stamp.
    // After Disable (T15s) nothing is delivered (the observers are null and the notes test the switch); a scope
    // opened before Disable and noted after it is refused by the note's own switch test, so seq 0 is never sent.
using MemObserver = void (*)(const MemEvent&);
REX_SAVESTATE_API void SetMemObserver(MemObserver);
struct ThreadEvent { uint8_t op; uint32_t id, start, stack_lo, stack_hi; };   // op 1 created, 2 ended
    // id = XThread::thread_id(), start = the guest start address (creation_params_.start_address), stack_lo =
    // stack_limit_, stack_hi = stack_base_. Created: after the stack exists, before the thread runs guest code.
    // Ended: where T9 marks ended (MarkThreadEnded), once a thread; an end by Terminate from another thread is
    // delivered on the terminating thread, and one from ~XThread on the thread that released the last handle.
    // An ended event from Terminate can be delivered while every other guest thread is suspended and then
    // force-killed at an arbitrary point (window close: KernelState::TerminateTitle suspends them all, then each
    // Terminate delivers its event before thread_->Terminate kills the thread), possibly holding the page log's
    // lock (a miss's shared lock, never released). So the thread observer must take neither the page log's lock (no
    // Watch, Unwatch or WatchMasked from inside it) nor any lock a guest thread may hold, and should queue its
    // change for the next Boundary (review I1, ledger R127).
using ThreadObserver = void (*)(const ThreadEvent&);
REX_SAVESTATE_API void SetThreadObserver(ThreadObserver);
// A memory export's success return: g_on, then (an observer set) lr and r1 from ReadSpLrSeam() and one MemEvent;
// seq = the export's MemEventScope stamp (MemEvent::seq).
REX_SAVESTATE_API void NoteMemory(uint8_t op, uint32_t base, uint32_t size, uint32_t flags, uint32_t thread_id, uint64_t seq);
// XThread::Create, the host thread made suspended: g_on, then (an observer set) one op 1 ThreadEvent.
REX_SAVESTATE_API void NoteThreadCreated(uint32_t id, uint32_t start, uint32_t stack_lo, uint32_t stack_hi);
// Replaces CountThreadEnd at its four sites: its count exactly, and one op 2 event only when MarkThreadEnded is true.
REX_SAVESTATE_API void NoteThreadEnded(ThreadRecord* record, uint32_t id, uint32_t start, uint32_t stack_lo, uint32_t stack_hi);
// T11s fix 1 (ledger R127, review M2): the byte range of the pages BaseHeap::Decommit and BaseHeap::Release act on
// for (base, size), in a heap of heap_page_count pages of page_size bytes (a power of two) from heap_base, by the
// heap's own arithmetic (xmemory.cpp): first page (base - heap_base) / page_size, so the base rounded down to the
// heap's page (a caller's base may be unaligned); page count = size rounded up to the page (rex::round_up: 0 rounds
// to one page); first and last page clamped to the heap's last page, as Decommit clamps them (a Release region lies
// inside). The two free exports send this range in their events (ops 2 and 4), not the caller's base.
struct PageSpan { uint32_t base, size; };
REX_SAVESTATE_API PageSpan HeapPagesActedOn(uint32_t base, uint32_t size, uint32_t heap_base, uint32_t page_size,
                          uint32_t heap_page_count);

namespace detail {
// savestate_threads.cpp: the calling thread's depth of heap passes (thread-local). Enter returns true for the
// outermost pass.
REX_SAVESTATE_API bool HeapPassEnter();
REX_SAVESTATE_API void HeapPassLeave();
// savestate_log.cpp (ruling K5, K6): the two record seams as SetSeams last stored them (acquire loads, no lock), and
// the detector's event counter (DetectorCount adds one a page counted; Count(kDetector) and TakeCounts reach it).
REX_SAVESTATE_API ThreadRecord* (*CurrentRecordSeam())();
REX_SAVESTATE_API void (*ReadSpLrSeam())(uint32_t* sp, uint32_t* lr);
REX_SAVESTATE_API std::atomic<uint32_t>& DetectorEvents();
}  // namespace detail

// One heap pass of the SDK's memory layer (brief W8, m4's HeapScope model): a request counts once, at its outermost
// pass on the calling thread. With the switch off the constructor is one test of g_on and nothing else runs.
class HeapPass {
 public:
  HeapPass() : active_(g_on != 0), outer_(active_ && detail::HeapPassEnter()) {}
  ~HeapPass() {
    if (active_) {
      detail::HeapPassLeave();
    }
  }
  // Counts `counter` when this pass is the outermost one (and the switch was on at its start); call it on success.
  void Count(Counter counter) const {
    if (outer_) {
      ::rex::savestate::Count(counter);
    }
  }
  HeapPass(const HeapPass&) = delete;
  HeapPass& operator=(const HeapPass&) = delete;

 private:
  bool active_;
  bool outer_;
};

// T11 fix 2 (ledger R155, R157; savestate_observe.cpp): the memory order stamp. One process-wide counter; stamp 0
// means "no stamp" and the first stamp is 1. Every change of a heap's allocation state (BaseHeap::AllocFixed,
// AllocRange, Decommit and Release, xmemory.cpp; a PhysicalHeap call makes two of them, the parent's first) takes the
// next stamp with detail::TakeMemSeq, inside the lock that serialises that page table (the heap's own heap_mutex_),
// so two changes of one page table get stamps in the order they took effect. With the switch off it is still taken
// (one atomic increment a change, then a thread-local read and a branch: savestate_observe.cpp TakeMemSeq) and nothing
// reads it.
//
// The largest stamp issued so far (0 before the first). One sequentially consistent load of the counter: by the
// counter's single modification order, a stamp taken on this thread before the call is at or below the value, and a
// stamp taken by any change that happens after the call returns (later on this thread, or on another thread ordered
// after it, as a heap lock or a thread start orders it) is above it. For a caller outside an event: a Watch of a
// range made after its memory exists (part G: a thread's or a fiber's stack, read once the stack is allocated) passes
// this, so the watch is newer than every change made to the range before and older than every later release of it.
// Any thread, no lock.
REX_SAVESTATE_API uint64_t CurrentMemSeq();

namespace detail {
// The increment (xmemory.cpp calls only this): the next stamp, one atomic add on the counter; when the calling OS
// thread has a MemEventScope open and the scope has no stamp yet, the stamp becomes the scope's. No lock, no other
// call. Returns the stamp.
REX_SAVESTATE_API uint64_t TakeMemSeq();
// MemEventScope's parts (thread-local state of the calling OS thread; no lock).
struct MemScopeSaved {
  uint64_t first;
  bool open;
};
REX_SAVESTATE_API MemScopeSaved MemScopeOpen();
REX_SAVESTATE_API void MemScopeClose(const MemScopeSaved& saved);
REX_SAVESTATE_API uint64_t MemScopeStamp();
}  // namespace detail

// The event scope of a memory export (xboxkrnl_memory.cpp: the four exports that note memory). Opened right before
// the export's heap call; Stamp() is the FIRST stamp taken on this OS thread while the scope is open (0 while none
// was). The first is the serialising change: a virtual heap's own change, or, through a physical view, the parent
// heap's change (PhysicalHeap changes the parent's table before the view's). Thread-local on the OS thread: the span
// from the open to the note runs only SDK code (no guest code, no wait that switches a fiber), so no other fiber of the
// thread can take a stamp into it (observation 0919). A scope opened inside an open one starts with no stamp and, when
// it closes, gives its first stamp to the outer one if that has none yet. With the switch off at the open the scope
// does nothing and Stamp() is 0 (one test of g_on). A stamp taken while no scope is open (a thread's stack, the
// system heap, start-up) is seen by no scope.
class MemEventScope {
 public:
  MemEventScope() : active_(g_on != 0), saved_{} {
    if (active_) {
      saved_ = detail::MemScopeOpen();
    }
  }
  ~MemEventScope() {
    if (active_) {
      detail::MemScopeClose(saved_);
    }
  }
  uint64_t Stamp() const { return active_ ? detail::MemScopeStamp() : 0; }
  MemEventScope(const MemEventScope&) = delete;
  MemEventScope& operator=(const MemEventScope&) = delete;

 private:
  bool active_;
  detail::MemScopeSaved saved_;
};

namespace detail {
// The miss's log part (savestate_log.cpp): for the pages of the store's first and last bytes (length >= 1), a page
// the log keeps is claimed, copied into the open frame's log and cleared (log before clear, see the miss); any other
// page is cleared through SetPageArmed. Takes the log lock shared.
REX_SAVESTATE_API void LogMiss(uint32_t guest_address, uint32_t length);
// savestate_map.cpp: writes 0, with release order through std::atomic_ref, to the map byte of every alias of the
// key's page EXCEPT the key's own byte (T6 ruling L4: the key byte is the claim, cleared last by its owner).
REX_SAVESTATE_API void ClearAliasesButKey(uint32_t page_key);
}  // namespace detail

}  // namespace rex::savestate

// The miss: the generated code calls it when a store's first or last byte lies on an armed page. It keeps every
// register as it found it (preserve_all, and its file is compiled without vzeroupper insertion): what clang saves is
// rax, rbx, rcx, rdx, rsi, rdi, r8-r10 and xmm0-5 saved, xmm6-15 kept by Win64 callees, YMM upper halves only when
// compiled with AVX (T5 review F1; under the product's -march=x86-64-v2 the upper halves survive only while no
// callee runs VEX code, and the page copy is a rep movsb). It counts the call; a call with length 0 does nothing
// more. Otherwise, for the pages of the store's first and last bytes: a page the page log keeps (log started, a
// frame open, the page watched or listed by a kept frame) is claimed on its KEY byte (1 -> 2 by compare-exchange),
// copied through SavePtr into the open frame's log, then every other alias byte cleared, then the key byte set to 0
// with release order; a thread finding 2 spins until 0. So no alias byte is 0 before the copy is finished, and a
// store through any alias lands after the copy (log before clear, T6 ruling L4). Any other page is cleared through
// the alias rule as in T5. The convention is carried from tarball/doa4-recomp (GPL-3.0), runtime/ppc_overrides.h
// and runtime/store_miss.cpp.
// Threads: any guest thread may call it at any time; it takes the log lock shared (it waits while a Boundary, Load,
// Watch or Stop holds it). Two misses clearing the same unkept set at once are harmless (both write 0).
extern "C" REX_SAVESTATE_API __attribute__((preserve_all, cold, noinline)) void rex_savestate_miss(uint32_t guest_address,
                                                                                  uint32_t length);

// T9: the wait count (design 6.6; brief t9-brief.md W1, W5). Called on the waiting thread itself: enter right before
// a blocking wait, leave right after it, on every return path. Each is one test of the switch (nothing while it is
// off), then the record's step on the calling thread's record (the current_record seam; a thread with no record, or
// no seam, does nothing). enter raises the depth; on the step from 0 to 1 it first writes the site and the guest sp
// and lr (the read_sp_lr seam; 0 and 0 without it), so an inner wait keeps the outer one's site. leave lowers the
// depth; at depth 0 it does nothing. Exported from rexruntime.dll for the game's sites 1 to 6. No lock.
// The cut gate (T14 fix 1; plan B3 / R-20, ledger R190; CutBegin below): a leave that would lower the depth from 1 to
// 0 while a cut is held, on a thread whose record's kind is 1 or 2 and that is not the cut's owner, blocks until
// CutEnd and does not return while any cut is held: the thread stays counted, and its site, sp, lr and context stay as
// the census read them. T14 fix 2 (ledger R193): the step publishes before it checks, and checks again after every
// wake. It stores depth 0, then loads the generation (both seq_cst; CutBegin's step to odd is seq_cst and followed by
// a seq_cst fence, so either the leave sees the cut or the census after CutBegin sees depth 0, "running", and polls
// again). When the cut held now gates it, it stores depth 1 again (site, sp, lr untouched), waits on that generation
// and loops: a thread woken by one CutEnd that runs only after the next CutBegin obeys that cut too. Never blocks: the
// switch off, no record, a leave from depth 2 or more, kind 0, kind 3 (any kind but 1 and 2), the owner. The block is
// a host wait on an atomic (std::atomic::wait) that holds no lock of the SDK's; the thread keeps whatever locks its
// own site holds at the leave (the counted sites table, T14 fix 1 F3). The step from 1 to 0 costs one seq_cst store
// and one seq_cst load in the rollback build; a census may see a gated thread at depth 0 for a moment (one more poll).
extern "C" REX_SAVESTATE_API void rex_savestate_wait_enter(int site);
extern "C" REX_SAVESTATE_API void rex_savestate_wait_leave();

namespace rex::savestate {
// A counted wait for a scope: enters when `counted` and the switch is on, and leaves when the scope ends only if it
// entered (W5: the caller's own flag pairs the two). `counted` is the site's "not a poll" test (a zero timeout is a
// poll, not counted).
class WaitScope {
 public:
  explicit WaitScope(bool counted, int site = 0) : entered_(counted && g_on) {
    if (entered_) {
      rex_savestate_wait_enter(site);
    }
  }
  ~WaitScope() {
    if (entered_) {
      rex_savestate_wait_leave();
    }
  }
  WaitScope(const WaitScope&) = delete;
  WaitScope& operator=(const WaitScope&) = delete;

 private:
  bool entered_;
};

// The cut gate (T14 fix 1; plan B3 / R-20, ledger R190; the leave's rule is at rex_savestate_wait_leave above).
// CutBegin: with the switch on and no cut held, records the calling thread's record (the current_record seam; may be
// null) as the cut's owner, holds the cut and returns true. With the switch off, or a cut already held, it changes
// nothing and returns false. T14 fix 2 (re-review M-2): the owner is claimed by a compare-exchange from null, then the
// generation is stepped; a caller whose step fails clears only the owner it set, so a refused CutBegin never replaces
// the owner of the cut that is held. T15s fix 1 (K3, ledger R204): after its step and fence CutBegin loads the switch
// again (seq_cst); off (Disable ran meanwhile) = it ends its own cut and returns false, so no cut outlives Disable (the
// pair: Disable stores the switch 0, then CutEnd loads the generation, both seq_cst; a gated leave tests the switch
// before it waits and after each wake). CutEnd: when a cut is held, clears the owner, releases the cut and wakes every
// leave
// blocked on it; with no cut held it does nothing. Called by the driver (T15, rb_driver.cpp) in plan B5's order:
// CutBegin, ParkOthers, the host block, Boundary, then (in the same cut, when due) LoadFrame, CutEnd. One cut at a
// time, begun and ended by the same driver; between the two the owner takes none of the locks a gated leave holds (T14
// fix 1's counted sites table). The cut's own waits are on the command processor (DrainGpu) and on the global critical
// region, which ThreadCensus and InvalidateGpu take (T15g fix 1, review S-M2). Exported (WINDOWS_EXPORT_ALL_SYMBOLS);
// no lock.
REX_SAVESTATE_API bool CutBegin();
REX_SAVESTATE_API void CutEnd();

// T15s (plan R-18, B4 as replaced by the T15s brief P2): the GPU drain. From the driver's thread (not the command
// processor's), with the cut held: queues a step on the command processor's worker that queues itself again for the
// next pass while the ring is not empty (the worker consumes it in between) and then awaits the work the back end has
// submitted and signals a fence (rex/graphics/cp_drain.h); the caller waits at most timeout_ms (plan: 100). kIdle: the
// ring consumed and the work the back end had submitted awaited (T15s fix 1, K4: not "the host queue idle"; Vulkan's
// open submission and D3D12's work not yet submitted are not awaited, and AwaitHostQueueIdle's answer is not read);
// kTimeout: not within the limit (a WAIT_REG_MEM in progress keeps the step from running at all: a time-out, not a
// hang); kNoGpu: the savestate switch off (Enabled() false: before Enable or after Disable; T15s fix 1, K5, tested
// first), no runtime, no graphics system, no command processor, its
// worker not running, or the caller is the worker itself (logged once). The step's wake is the worker's 5 ms wait
// time-out or the next write-pointer update (no new wake). Defined in savestate_glue.cpp (the DLL only).
enum class GpuDrain { kIdle, kTimeout, kNoGpu };
// Declared in <rex/kernel/savestate_glue.h> (REX_KERNEL_API): GpuDrain DrainGpu(uint32_t timeout_ms);

// Rollback GPU discard mode (M1): skips IssueDraw (including EdramMode::kCopy resolves and memexport writes),
// IssueSwap, and pre-swap vblank WAIT_REG_MEM on the command processor for frames recorded between
// BeginGpuDiscard() and EndGpuDiscard(). Valid when live frames re-render and gameplay simulation does not
// read back GPU resolves. Safe no-op when savestate is off or no CommandProcessor exists. Defined in
// savestate_glue.cpp (the DLL only).
struct GpuDiscardStats {
  uint64_t frames = 0;
  uint64_t draws = 0;
  uint64_t waits = 0;
};
// True between BeginGpuDiscard() and EndGpuDiscard(), so while a rollback runs frames again. Any thread. It lives in
// savestate_switch.cpp and not in the glue because rexxam asks it and does not link rexkernel.
REX_SAVESTATE_API bool IsGpuDiscardActive();
namespace detail {
REX_SAVESTATE_API void SetGpuDiscardActive(bool active);
}  // namespace detail
// Declared in <rex/kernel/savestate_glue.h> (REX_KERNEL_API): void BeginGpuDiscard();
// Declared in <rex/kernel/savestate_glue.h> (REX_KERNEL_API): void EndGpuDiscard();
// Declared in <rex/kernel/savestate_glue.h> (REX_KERNEL_API): GpuDiscardStats GetGpuDiscardStats();

// T15s (plan R-19, M3 as replaced by the T15s brief P4): turns the savestate core off for good, at shutdown, while
// guest and host threads may still run. detail::DisableCore's steps, then the glue's memory pointer cleared (so
// InvalidateGpu does nothing). Callers: the game's OnClosing before TerminateTitle and its OnShutdown (T15), and
// Runtime::Shutdown when the switch is still on (Setup's failure paths). A second call does nothing. Defined in
// savestate_glue.cpp (the DLL only).
// Declared in <rex/kernel/savestate_glue.h> (REX_KERNEL_API): void Disable();

namespace detail {
// savestate_switch.cpp (host-compiled): Disable without the glue. In order: the page log's lock taken EXCLUSIVELY by a
// bounded try_lock loop (1 s by the steady clock); under it the log marked OFF (see the T6 calls), the store map's
// megabyte zeroed and g_on stored 0 (std::atomic_ref, seq_cst); the lock released. When the lock was not taken in
// 1 s (a holder suspended or killed by TerminateTitle inside the miss, R127 I1, or a miss spinning on a page whose
// copier was killed, R64 F7): one ERROR line through `error_line` (when not null), then the same steps without the
// lock (the OFF mark and g_on by atomic stores, the map by atomic byte stores). Then a held cut is released (CutEnd:
// a gated kind 1 or 2 leave returns, and finds the switch off), and both observers are set to null. Returns true when
// it ran, false on every call after the first (which does nothing).
// The formal race (named, accepted): readers of g_on use plain loads; a reader that saw 1 just before the store goes
// on into a log that is OFF and refuses (or a map that is zero), so its cost is work the log then refuses; each log
// entry point tests OFF before the log lock too (T15s fix 1, K1). A CutBegin that read g_on = 1 before the store and
// steps the generation after this call's CutEnd loaded it finds the switch 0 when it loads it again after its step,
// ends its own cut and refuses; one that stepped before is seen and released by this call's CutEnd (both seq_cst: a
// Dekker pair, T15s fix 1, K3). A leave inside its gate loop tests the switch before it waits and after each wake.
// (The T15s text here said no leave is gated by such a cut; the loop did not test the switch: review M1, ledger R204.)
REX_SAVESTATE_API bool DisableCore(void (*error_line)(const char* text));
// savestate_log.cpp, DisableCore's log part: the bounded exclusive try (true = taken), the OFF mark (an atomic store;
// with or without the lock), and the release of a lock LogLockForDisable took.
REX_SAVESTATE_API bool LogLockForDisable(uint32_t limit_ms);
REX_SAVESTATE_API void LogMarkOff();
REX_SAVESTATE_API void LogUnlockForDisable();
}  // namespace detail

#if defined(REX_SAVESTATE_TEST_SEAMS)
// T14 fix 2 (ledger R193): host-test seams in rex_savestate_wait_leave's step from 1 to 0, compiled only where this
// macro is defined (tests/host/run_savestate_threads_test.bat; never the production build). Each is a hook, called
// when not null: leave_published between the leave's two accesses (after its depth store, before its generation
// load: a preemption there), leave_woken right after a gate wait returns, before the step checks again.
namespace test_seams {
extern std::atomic<void (*)()> leave_published;
extern std::atomic<void (*)()> leave_woken;
// T15f fix 1 (ledger R258): the start table's name column, row i (null past the last row), for the host test's walk.
const char* KindTableName(size_t i);
}  // namespace test_seams
#endif
}  // namespace rex::savestate
