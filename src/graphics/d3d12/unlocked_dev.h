// Unlocked frame rate, Stage 1: the dev instrument (plan Task 4; design sections 6-8), inert unless DOA4_UF_DIR is set.
// Included by unlocked_frames.cpp only. Every line it writes to <DOA4_UF_DIR>/uf.log starts with `unlocked dev: `.
//
// - The switches (environment, read once at the unit's latch; ParseSwitches allocates nothing).
// - uf.log: the echo line first (each setting as the renderer reads it, then rate, damp, present_vsync,
//   present_before_vblank_wait and switches= with each DOA4_UF_ variable's effective value as parsed), then notes.
// - uf_tick.csv: one row per swap (columns below; a cell this build cannot fill is written empty).
// - The debug-layer control and drain (ruling V33 D-m12): with the debug layer on, at the first swap, one application
//   message of severity ERROR `unlocked dev: debug-layer control`; the drain prints every stored message as
//   `unlocked dev: d3d12 <severity> <text> (id <n>)` (after the control, at each shot swap, at exit; quiet when empty).
// - The picture saver (DOA4_UF_SHOTS): real_<n>.png and real_<n+1>.png for each listed n, read from the presenter's
//   guest output right after that swap's own refresh (CaptureGuestOutput; never at a later swap). pred_<n>.png is
//   Phase B2's (the unit's own image after a fence wait on shot swaps only).
// - g_allocations (scene.h) is incremented right before every allocation this file makes (CountAlloc).
#pragma once

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#include <rex/graphics/unlocked/gpu_time.h>
#include <rex/graphics/unlocked/mode.h>
#include <rex/graphics/unlocked/pass_rules.h>
#include <rex/logging.h>
#include <rex/graphics/unlocked/scene.h>
#include <rex/ui/d3d12/d3d12_api.h>
#include <rex/ui/presenter.h>

namespace rex::graphics::d3d12::unlocked::dev {

namespace neutral = ::rex::graphics::unlocked;

inline void CountAlloc() { neutral::g_allocations.fetch_add(1, std::memory_order_relaxed); }

// ---- the switches ----

inline constexpr uint32_t kMaxShots = 32;

struct Switches {
  // Which variables were set (non-empty) in the environment; the echo line lists only those.
  bool set_dry = false, set_from = false, set_shots = false, set_t = false, set_pairlog = false, set_gpu_time = false,
       set_saveconfig = false, set_break = false, set_force = false, set_census = false, set_no_guard = false;
  bool dry = false;
  bool no_guard = false;
  bool have_from = false;
  uint32_t from = 0;
  uint32_t shots[kMaxShots] = {};
  uint32_t shot_count = 0;
  bool shots_truncated = false;
  float t = 0.5f;
  bool pairlog = false;
  bool gpu_time = false;
  bool saveconfig = false;
  // DOA4_UF_BREAK: one of the pass's save classes (design 1), or "" (none, or an unknown value: break_unknown).
  char break_class[16] = {};
  bool break_unknown = false;
  char break_text[64] = {};
  // DOA4_UF_FORCE: Task 4 offers scene_on only (ruling V33 D-m8).
  bool force_scene_on = false;
  bool force_refused = false;
  char force_text[64] = {};
};

inline const char* EnvText(const char* name) {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"  // std::getenv; read once at the latch
#endif
  const char* v = std::getenv(name);
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
  return (v && v[0]) ? v : nullptr;
}

inline void CopyText(char* out, size_t size, const char* text) {
  std::snprintf(out, size, "%s", text);
}

// "1" -> true; anything else -> false (shown as 0 in the echo line).
inline bool ParseOne(const char* v) { return v[0] == '1' && v[1] == 0; }

inline Switches ParseSwitches() {
  Switches s;
  if (const char* v = EnvText("DOA4_UF_DRY")) {
    s.set_dry = true;
    s.dry = ParseOne(v);
  }
  if (const char* v = EnvText("DOA4_UF_FROM")) {
    s.set_from = true;
    char* end = nullptr;
    const unsigned long n = std::strtoul(v, &end, 10);
    s.have_from = end != v;
    s.from = s.have_from ? uint32_t(n) : 0;
  }
  if (const char* v = EnvText("DOA4_UF_SHOTS")) {
    s.set_shots = true;
    const char* p = v;
    while (*p) {
      char* end = nullptr;
      const unsigned long n = std::strtoul(p, &end, 10);
      if (end == p) break;  // not a number: the list ends here (the echo shows what was parsed)
      if (s.shot_count < kMaxShots) {
        s.shots[s.shot_count++] = uint32_t(n);
      } else {
        s.shots_truncated = true;
      }
      p = end;
      if (*p != ',') break;
      ++p;
    }
  }
  if (const char* v = EnvText("DOA4_UF_T")) {
    s.set_t = true;
    s.t = std::strtof(v, nullptr);
  }
  if (const char* v = EnvText("DOA4_UF_PAIRLOG")) {
    s.set_pairlog = true;
    s.pairlog = ParseOne(v);
  }
  if (const char* v = EnvText("DOA4_UF_GPU_TIME")) {
    s.set_gpu_time = true;
    s.gpu_time = ParseOne(v);
  }
  if (const char* v = EnvText("DOA4_UF_SAVECONFIG")) {
    s.set_saveconfig = true;
    s.saveconfig = ParseOne(v);
  }
  if (const char* v = EnvText("DOA4_UF_BREAK")) {
    s.set_break = true;
    CopyText(s.break_text, sizeof(s.break_text), v);
    // Task 5b: the classes are pass_rules.h's kBreakClasses ("scaled" added), matched exactly by BreakClassFor.
    if (const char* c = neutral::BreakClassFor(v)) CopyText(s.break_class, sizeof(s.break_class), c);
    s.break_unknown = s.break_class[0] == 0;
  }
  if (const char* v = EnvText("DOA4_UF_FORCE")) {
    s.set_force = true;
    CopyText(s.force_text, sizeof(s.force_text), v);
    s.force_scene_on = std::strcmp(v, "scene_on") == 0;
    s.force_refused = !s.force_scene_on;
  }
  if (const char* v = EnvText("DOA4_UF_NO_GUARD")) {
    s.set_no_guard = true;
    s.no_guard = ParseOne(v);
  }
  s.set_census = EnvText("DOA4_UF_CENSUS") != nullptr;  // not built (ruling V33): noted in uf.log
  return s;
}

inline bool Listed(const Switches& s, uint32_t swap) {
  for (uint32_t i = 0; i < s.shot_count; ++i) {
    if (s.shots[i] == swap) return true;
  }
  return false;
}

// ---- the settings the echo line shows, as the renderer reads them (filled by unlocked_frames.cpp) ----

struct Echo {
  bool async_shader_compilation = false;
  bool upload_prefetch = false;
  const char* readback_resolve = "?";
  uint32_t scale_x = 0, scale_y = 0;
  bool submit_on_primary_buffer_end = false;
  int rate = 60;
  double damp = 1.0;
  bool present_vsync = false;
  bool present_before_vblank_wait = false;
};

// ---- uf.log ----

struct LogFile {
  FILE* f = nullptr;
  bool tried = false;
};

inline LogFile& LogState() {
  static LogFile l;
  return l;
}

// The folder <DOA4_UF_DIR> (Task 4 B3a): the runner does not create it, so the dev unit does, once, before its first
// file, and only when Instrumented(). A failure is logged once to the game log and the dev unit stays silent after it
// (OpenFile returns nullptr). After CloseFiles (the unit's exit) it is silent too. GPU command thread only.
struct DirState {
  bool tried = false;
  bool ok = false;
  bool closed = false;
};

inline DirState& Dir() {
  static DirState d;
  return d;
}

inline bool EnsureDir() {
  DirState& d = Dir();
  if (d.closed) return false;
  if (d.tried) return d.ok;
  d.tried = true;
  if (!neutral::Instrumented()) return false;
  CountAlloc();  // the path and create_directories' own, counted once as the other opens are
  std::error_code ec;
  const std::filesystem::path dir(neutral::InstrumentDir());
  std::filesystem::create_directories(dir, ec);
  std::error_code is_ec;
  d.ok = !ec && std::filesystem::is_directory(dir, is_ec);
  if (!d.ok) {
    REXGPU_WARN("unlocked dev: cannot create the folder {} ({}); the dev unit writes nothing", neutral::InstrumentDir(),
                ec ? ec.message() : std::string("not a folder"));
  }
  return d.ok;
}

inline FILE* OpenFile(const char* path, const char* mode) {
  if (!EnsureDir()) return nullptr;  // no folder, or after the exit: silent
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"  // std::fopen
#endif
  CountAlloc();  // fopen's FILE and its buffer
  return std::fopen(path, mode);
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
}

// Opens <DOA4_UF_DIR>/<name> for writing; nullptr when it cannot be opened.
inline FILE* OpenInDir(const char* name, const char* mode) {
  char path[1200];
  std::snprintf(path, sizeof(path), "%s/%s", neutral::InstrumentDir(), name);
  return OpenFile(path, mode);
}

// Appends printf-style text at buf + n, keeping n at most size.
inline void Append(char* buf, size_t size, size_t& n, const char* format, ...) {
  if (n >= size) return;
  va_list args;
  va_start(args, format);
  const int w = std::vsnprintf(buf + n, size - n, format, args);
  va_end(args);
  if (w > 0) n = n + size_t(w) < size ? n + size_t(w) : size;
}

inline void Log(const char* format, ...) {
  LogFile& l = LogState();
  if (!l.tried) {
    l.tried = true;
    l.f = OpenInDir("uf.log", "w");
  }
  if (!l.f) return;
  std::fputs("unlocked dev: ", l.f);
  va_list args;
  va_start(args, format);
  std::vfprintf(l.f, format, args);
  va_end(args);
  std::fputc('\n', l.f);
  std::fflush(l.f);
}

// The echo line: the log's first line (written at the first swap, before any other uf.log line).
inline void WriteEcho(const Echo& e, const Switches& s) {
  char sw[768];
  const size_t z = sizeof(sw);
  size_t n = 0;
  sw[0] = 0;
  Append(sw, z, n, "DOA4_UF_DIR=%s", neutral::InstrumentDir());
  if (s.set_dry) Append(sw, z, n, ";DOA4_UF_DRY=%d", s.dry ? 1 : 0);
  if (s.set_from) {
    if (s.have_from) {
      Append(sw, z, n, ";DOA4_UF_FROM=%u", s.from);
    } else {
      Append(sw, z, n, ";DOA4_UF_FROM=none");
    }
  }
  if (s.set_shots) {
    Append(sw, z, n, ";DOA4_UF_SHOTS=");
    for (uint32_t i = 0; i < s.shot_count; ++i) Append(sw, z, n, i ? ",%u" : "%u", s.shots[i]);
    if (s.shots_truncated) Append(sw, z, n, "(truncated)");
  }
  if (s.set_t) Append(sw, z, n, ";DOA4_UF_T=%g", double(s.t));
  if (s.set_pairlog) Append(sw, z, n, ";DOA4_UF_PAIRLOG=%d", s.pairlog ? 1 : 0);
  if (s.set_gpu_time) Append(sw, z, n, ";DOA4_UF_GPU_TIME=%d", s.gpu_time ? 1 : 0);
  if (s.set_saveconfig) Append(sw, z, n, ";DOA4_UF_SAVECONFIG=%d", s.saveconfig ? 1 : 0);
  if (s.set_break) Append(sw, z, n, ";DOA4_UF_BREAK=%s", s.break_unknown ? "none" : s.break_class);
  if (s.set_force) Append(sw, z, n, ";DOA4_UF_FORCE=%s", s.force_scene_on ? "scene_on" : "none");
  if (s.set_no_guard) Append(sw, z, n, ";DOA4_UF_NO_GUARD=%d", s.no_guard ? 1 : 0);
  Log("async_shader_compilation=%d upload_prefetch=%d readback_resolve=%s resolution_scale=%ux%u "
      "submit_on_primary_buffer_end=%d rate=%d damp=%g present_vsync=%d present_before_vblank_wait=%d switches=%s",
      e.async_shader_compilation ? 1 : 0, e.upload_prefetch ? 1 : 0, e.readback_resolve, e.scale_x, e.scale_y,
      e.submit_on_primary_buffer_end ? 1 : 0, e.rate, e.damp, e.present_vsync ? 1 : 0,
      e.present_before_vblank_wait ? 1 : 0, sw);
}

// ---- uf_tick.csv ----

// pass_done_ms is the first poll that found the pass complete, minus done_ref: an upper bound that, with early
// present, equals the vblank wait (the poll comes at the first submission after the wake; ledger V68). It is never a
// C input (PLAN's C reads pass_end_ms). pass_end_ms (fix round 1, B-I1, V70; GPU time only) is the pass pair's own GPU
// end stamp through ToStamp minus done_ref (gpu_time.h).
inline constexpr const char* kCsvHeader =
    "swap,early,interval_ms,room_ms,reversing,late_ms,capture_cpu_ms,pass_cpu_ms,pass_done_ms,pred_ms,action,"
    "camera_step,max_draw_step,paired,held,real_gpu_ms,pass_gpu_ms,real_done_ms,pass_end_ms,copy_mb\n";
// Task 5b (design 7, U4): copy_mb, appended after the last column (uf_ticks.py reads columns by name), is the MiB of the
// swap's pass copies including the private constant copies, excluding the shot readback, plus its tick's start save
// (pass_rules.h CopyTally::Total, formatted by CopyTally::MibText at the row write); empty when no pass was made.

// One swap's row while its parts arrive: IssueSwap (interval, action) and the swap packet's wait claim (early,
// room_ms, late_ms). The claim of swap n comes before IssueSwap n+1's entry on both paths (late: before IssueSwap n;
// early: after it), so row n is written at IssueSwap n+1's entry (or at exit).
struct Row {
  bool used = false;
  uint32_t swap = 0;
  bool have_interval = false;
  double interval_ms = 0.0;
  bool have_wait = false;
  neutral::WaitStamp wait;
  const char* action = "off";
  // B3c (5c): the CPU columns and the prediction's cells (a cell whose `have_` is false is written empty; m4).
  bool have_capture = false;
  double capture_cpu_ms = 0.0;
  bool have_pass_cpu = false;
  double pass_cpu_ms = 0.0;
  bool have_pass_done = false;
  double pass_done_ms = 0.0;
  bool have_pairing = false;  // pairing ran: paired and held are integers (0 allowed)
  uint32_t paired = 0;
  uint32_t held = 0;
  bool have_reversing = false;
  uint32_t reversing = 0;
  bool have_camera_step = false;
  double camera_step = 0.0;
  bool have_max_draw_step = false;
  double max_draw_step = 0.0;
  // Task 5b: the bytes of the pass made at this swap (CopyTally::Total; fix round 1, review M2: stored after pass_cpu_ms
  // is read, formatted here at the row write).
  bool have_copy = false;
  uint64_t copy_bytes = 0;
};

// B3d: 8 (was 4). With GPU time on, rows are held kGpuHold = 3 swaps (gpu_time.h FlushBound): the rows alive at once
// are at most kGpuHold + 2 (swap - 3 .. swap after OnSwapEntry's flush, plus swap + 1 from an early wait claim), so
// RowFor never reuses a held row's slot. Without GPU time at most 2 are alive, as before.
inline constexpr uint32_t kRows = 8;

// B3d: the GPU-time columns (DOA4_UF_GPU_TIME=1). `on` = the setup succeeded; rows then take their three GPU cells
// from the ledger at write time (also after Finish has stopped the stamping). Fixed arrays, no allocation.
struct GpuCols {
  bool on = false;
  uint32_t first_row = 0;  // the setup swap + 1: earlier ticks had submissions before the stamping began (cells empty)
  uint64_t gpu_freq = 0;
  neutral::gpu::Ledger ledger;
  uint64_t pass_end_rows = 0;  // fix round 1 (B-I1, s5check SDK-m1): rows written with the pass_end_ms cell filled
};

inline GpuCols& Gpu() {
  static GpuCols g;
  return g;
}

struct CsvState {
  FILE* f = nullptr;
  bool tried = false;
  Row rows[kRows];
  bool have_last_refresh = false;
  int64_t last_refresh = 0;
  double ms_per_tick = 0.0;
};

inline CsvState& Csv() {
  static CsvState c;
  return c;
}

inline Row& RowFor(uint32_t swap) {
  Row& r = Csv().rows[swap % kRows];
  if (!r.used || r.swap != swap) {
    r = Row{};
    r.used = true;
    r.swap = swap;
  }
  return r;
}

// B3c (5c): row `swap` while it is not yet written (nullptr once it is: a late cell stays empty).
inline Row* OpenRow(uint32_t swap) {
  Row& r = Csv().rows[swap % kRows];
  return (r.used && r.swap == swap) ? &r : nullptr;
}

// B3c (5c): uf_pairs.csv (DOA4_UF_PAIRLOG=1), flushed with the csv's rows.
struct PairFile {
  FILE* f = nullptr;
  bool tried = false;
};

inline PairFile& Pairs() {
  static PairFile p;
  return p;
}

inline void PairRow(uint32_t swap, uint32_t rank, uint32_t draw, uint64_t vs, uint64_t ps, uint32_t primitive,
                    uint32_t index_count, uint32_t nth, uint32_t partner, uint32_t partner_nth, float draw_step) {
  PairFile& p = Pairs();
  if (!p.tried) {
    p.tried = true;
    p.f = OpenInDir("uf_pairs.csv", "w");
    if (p.f) {
      std::fputs("swap,rank,draw,vs,ps,primitive,index_count,nth,partner,partner_nth,draw_step\n", p.f);
    } else {
      Log("csv open failed uf_pairs.csv");
    }
  }
  if (!p.f) return;
  std::fprintf(p.f, "%u,%u,%u,%016llx,%016llx,%u,%u,%u,%u,%u,%.6g\n", swap, rank, draw,
               static_cast<unsigned long long>(vs), static_cast<unsigned long long>(ps), primitive, index_count, nth,
               partner, partner_nth, double(draw_step));
}

inline void WriteRow(Row& r) {
  CsvState& c = Csv();
  if (!c.tried) {
    c.tried = true;
    c.f = OpenInDir("uf_tick.csv", "w");
    if (c.f) {
      std::fputs(kCsvHeader, c.f);
    } else {
      Log("csv open failed uf_tick.csv");
    }
  }
  if (c.f && r.used) {
    if (c.ms_per_tick == 0.0) c.ms_per_tick = 1000.0 / double(neutral::StampFrequency());
    char interval[32] = "", room[32] = "", late[32] = "";
    if (r.have_interval) std::snprintf(interval, sizeof(interval), "%.3f", r.interval_ms);
    if (r.have_wait) {
      std::snprintf(room, sizeof(room), "%.3f", double(r.wait.wake - r.wait.enter) * c.ms_per_tick);
      if (r.wait.vblank) {
        std::snprintf(late, sizeof(late), "%.3f", double(r.wait.wake - r.wait.vblank) * c.ms_per_tick);
      }
    }
    // B3c (5c): the CPU columns (%.3f like room_ms) and the prediction's cells (counts as integers); pred_ms stays
    // empty (Task 7). B3d: the three GPU columns from the ledger (empty without GPU time).
    char reversing[16] = "", capture[32] = "", pass_cpu[32] = "", pass_done[32] = "", camera[32] = "", max_step[32] = "",
         paired[16] = "", held[16] = "";
    if (r.have_reversing) std::snprintf(reversing, sizeof(reversing), "%u", r.reversing);
    if (r.have_capture) std::snprintf(capture, sizeof(capture), "%.3f", r.capture_cpu_ms);
    if (r.have_pass_cpu) std::snprintf(pass_cpu, sizeof(pass_cpu), "%.3f", r.pass_cpu_ms);
    if (r.have_pass_done) std::snprintf(pass_done, sizeof(pass_done), "%.3f", r.pass_done_ms);
    // Fix round 1 (ledger V52, concern 4): the two steps keep 6 significant digits (small relative steps).
    if (r.have_camera_step) std::snprintf(camera, sizeof(camera), "%.6g", r.camera_step);
    if (r.have_max_draw_step) std::snprintf(max_step, sizeof(max_step), "%.6g", r.max_draw_step);
    if (r.have_pairing) {
      std::snprintf(paired, sizeof(paired), "%u", r.paired);
      std::snprintf(held, sizeof(held), "%u", r.held);
    }
    char real_gpu[32] = "", pass_gpu[32] = "", real_done[32] = "", pass_end[32] = "";
    char copy_mb[32] = "";  // Task 5b (fix round 1, review M2): empty when no pass was made
    if (r.have_copy) neutral::CopyTally::MibText(r.copy_bytes, copy_mb, sizeof(copy_mb));
    char early[4] = "";  // fix round 1 (B-m6): empty when the swap had no wait claim
    if (r.have_wait) std::snprintf(early, sizeof(early), "%d", r.wait.early ? 1 : 0);
    GpuCols& g = Gpu();
    if (g.on) {
      neutral::gpu::Cells cells = g.ledger.Take(r.swap);  // frees the tick: a later result is counted late
      if (r.swap < g.first_row) cells = neutral::gpu::Cells{};  // a tick only partly stamped: no GPU cell
      const double gpu_ms = 1000.0 / double(g.gpu_freq);
      if (cells.have_real) std::snprintf(real_gpu, sizeof(real_gpu), "%.3f", double(cells.real_ticks) * gpu_ms);
      if (cells.have_pass) std::snprintf(pass_gpu, sizeof(pass_gpu), "%.3f", double(cells.pass_ticks) * gpu_ms);
      if (cells.have_done) std::snprintf(real_done, sizeof(real_done), "%.3f", double(cells.done_qpc) * c.ms_per_tick);
      // Fix round 1 (B-I1): counted here, after the first_row override, where the cell is printed (SDK-m1).
      if (cells.have_pass_end) {
        std::snprintf(pass_end, sizeof(pass_end), "%.3f", double(cells.pass_end_qpc) * c.ms_per_tick);
        ++g.pass_end_rows;
      }
    }
    // swap, early, interval_ms, room_ms, reversing, late_ms, capture_cpu_ms, pass_cpu_ms, pass_done_ms, pred_ms,
    // action, camera_step, max_draw_step, paired, held, real_gpu_ms, pass_gpu_ms, real_done_ms, pass_end_ms, copy_mb
    std::fprintf(c.f, "%u,%s,%s,%s,%s,%s,%s,%s,%s,,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n", r.swap,
                 early, interval, room, reversing, late, capture, pass_cpu, pass_done,
                 r.action, camera, max_step, paired, held, real_gpu, pass_gpu, real_done, pass_end, copy_mb);
    std::fflush(c.f);
    if (Pairs().f) std::fflush(Pairs().f);  // the pair log is flushed with the csv's rows
  }
  r.used = false;
}

// The neutral claim's sink (scene.h SetWaitSink): the wait stamps of swap `swap`.
inline void TakeWait(uint32_t swap, const neutral::WaitStamp& wait) {
  Row& r = RowFor(swap);
  r.have_wait = true;
  r.wait = wait;
}

// Writes every row older than `swap`, oldest first.
inline void FlushBefore(uint32_t swap) {
  CsvState& c = Csv();
  for (;;) {
    Row* oldest = nullptr;
    for (Row& r : c.rows) {
      if (r.used && r.swap < swap && (!oldest || r.swap < oldest->swap)) oldest = &r;
    }
    if (!oldest) return;
    WriteRow(*oldest);
  }
}

inline void CloseFiles() {
  FlushBefore(UINT32_MAX);
  CsvState& c = Csv();
  if (c.f) {
    std::fclose(c.f);
    c.f = nullptr;
  }
  PairFile& p = Pairs();
  if (p.f) {
    std::fclose(p.f);
    p.f = nullptr;
  }
  LogFile& l = LogState();
  if (l.f) {
    std::fclose(l.f);
    l.f = nullptr;
  }
  Dir().closed = true;  // B3a: nothing is opened after the exit
}

// ---- the debug layer's info queue (design 8) ----

inline const char* SeverityName(D3D12_MESSAGE_SEVERITY severity) {
  switch (severity) {
    case D3D12_MESSAGE_SEVERITY_CORRUPTION:
      return "corruption";
    case D3D12_MESSAGE_SEVERITY_ERROR:
      return "error";
    case D3D12_MESSAGE_SEVERITY_WARNING:
      return "warning";
    case D3D12_MESSAGE_SEVERITY_INFO:
      return "info";
    case D3D12_MESSAGE_SEVERITY_MESSAGE:
      return "message";
    default:
      return "unknown";
  }
}

// The info queue (AddRef'd; Release it), or nullptr when the debug layer is off (logged once).
inline ID3D12InfoQueue* InfoQueue(ID3D12Device* device) {
  ID3D12InfoQueue* queue = nullptr;
  if (device && SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&queue)))) return queue;
  static bool absent_logged = false;
  if (!absent_logged) {
    absent_logged = true;
    Log("d3d12 info queue absent");
  }
  return nullptr;
}

// Writes every stored message as "d3d12 <severity> <text> (id <n>)" and clears the store; quiet when empty.
inline void Drain(ID3D12Device* device, const char* label) {
  ID3D12InfoQueue* queue = InfoQueue(device);
  if (!queue) return;
  const UINT64 n = queue->GetNumStoredMessagesAllowedByRetrievalFilter();
  if (n) {
    Log("drain %s messages %llu discarded_total %llu", label, static_cast<unsigned long long>(n),
        static_cast<unsigned long long>(queue->GetNumMessagesDiscardedByMessageCountLimit()));
    std::vector<uint8_t> buffer;
    for (UINT64 i = 0; i < n; ++i) {
      SIZE_T length = 0;
      if (FAILED(queue->GetMessage(i, nullptr, &length)) || length < sizeof(D3D12_MESSAGE)) continue;
      CountAlloc();  // the message buffer
      buffer.resize(length);
      D3D12_MESSAGE* message = reinterpret_cast<D3D12_MESSAGE*>(buffer.data());
      if (FAILED(queue->GetMessage(i, message, &length))) continue;
      Log("d3d12 %s %s (id %d)", SeverityName(message->Severity),
          message->pDescription ? message->pDescription : "", int(message->ID));
    }
    // A message stored between the count above and this clear is dropped unwritten (as the spike, review M4).
    queue->ClearStoredMessages();
  }
  queue->Release();
}

// The debug-layer control (ruling V33 D-m12), once, before the first pass: one application message of severity
// ERROR, then the drain that must print it as `unlocked dev: d3d12 error unlocked dev: debug-layer control (id 0)`.
inline void DebugLayerControl(ID3D12Device* device) {
  ID3D12InfoQueue* queue = InfoQueue(device);
  if (!queue) return;
  if (queue->GetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR)) {
    Log("debug-layer control skipped (break on error)");
    queue->Release();
    return;
  }
  Drain(device, "before_control");
  const HRESULT hr = queue->AddApplicationMessage(D3D12_MESSAGE_SEVERITY_ERROR, "unlocked dev: debug-layer control");
  Log("debug-layer control added hr 0x%08x", unsigned(hr));
  queue->Release();
  Drain(device, "after_control");
}

// ---- the picture saver (ported from the spike's WritePng/SavePicture, sdk-mx mx_spike.h, by name) ----

inline uint32_t Crc32(uint32_t crc, const uint8_t* p, size_t n) {
  crc = ~crc;
  while (n--) {
    crc ^= *p++;
    for (int k = 0; k < 8; ++k) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
  }
  return ~crc;
}

inline uint32_t Adler32(const uint8_t* p, size_t n) {
  uint32_t a = 1, b = 0;
  while (n) {
    size_t chunk = n < 5552 ? n : 5552;
    n -= chunk;
    while (chunk--) {
      a += *p++;
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return (b << 16) | a;
}

inline void PutBe32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(uint8_t(v >> 24));
  out.push_back(uint8_t(v >> 16));
  out.push_back(uint8_t(v >> 8));
  out.push_back(uint8_t(v));
}

inline void PutChunk(std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& body) {
  PutBe32(out, uint32_t(body.size()));
  const size_t start = out.size();
  out.insert(out.end(), type, type + 4);
  out.insert(out.end(), body.begin(), body.end());
  PutBe32(out, Crc32(0, out.data() + start, out.size() - start));
}

// An 8-bit RGB PNG (colour type 2), filter 0 on every row, deflate in stored blocks. pixel_crc_out is the CRC32 of
// the RGB bytes, row after row, without the filter bytes (what a decoder returns).
inline bool WritePng(const char* path, const ui::RawImage& image, uint32_t& pixel_crc_out) {
  const uint32_t w = image.width, h = image.height;
  const size_t row_len = size_t(w) * 3;
  CountAlloc();  // raw
  std::vector<uint8_t> raw;
  raw.reserve((row_len + 1) * h);
  uint32_t pixel_crc = 0;
  CountAlloc();  // row
  std::vector<uint8_t> row(row_len);
  for (uint32_t y = 0; y < h; ++y) {
    const uint8_t* src = image.data.data() + image.stride * y;
    for (uint32_t x = 0; x < w; ++x) {
      row[x * 3 + 0] = src[x * 4 + 0];
      row[x * 3 + 1] = src[x * 4 + 1];
      row[x * 3 + 2] = src[x * 4 + 2];
    }
    pixel_crc = Crc32(pixel_crc, row.data(), row_len);
    raw.push_back(0);  // filter type None
    raw.insert(raw.end(), row.begin(), row.end());
  }
  CountAlloc();  // z
  std::vector<uint8_t> z;
  z.reserve(raw.size() + raw.size() / 65535 * 5 + 16);
  z.push_back(0x78);  // CMF: deflate, 32K window
  z.push_back(0x01);  // FLG: no dictionary, check bits ((0x78 << 8) | 0x01) % 31 == 0
  size_t pos = 0;
  do {
    const size_t n = raw.size() - pos < 65535 ? raw.size() - pos : 65535;
    const bool final_block = pos + n == raw.size();
    z.push_back(final_block ? 1 : 0);  // BFINAL, BTYPE 00 (stored)
    z.push_back(uint8_t(n));
    z.push_back(uint8_t(n >> 8));
    z.push_back(uint8_t(~n));
    z.push_back(uint8_t(~n >> 8));
    z.insert(z.end(), raw.begin() + pos, raw.begin() + pos + n);
    pos += n;
  } while (pos < raw.size());
  PutBe32(z, Adler32(raw.data(), raw.size()));
  CountAlloc();  // ihdr
  std::vector<uint8_t> ihdr;
  PutBe32(ihdr, w);
  PutBe32(ihdr, h);
  ihdr.push_back(8);  // bit depth
  ihdr.push_back(2);  // colour type RGB
  ihdr.push_back(0);  // compression
  ihdr.push_back(0);  // filter method
  ihdr.push_back(0);  // no interlace
  CountAlloc();  // file
  std::vector<uint8_t> file = {137, 80, 78, 71, 13, 10, 26, 10};
  PutChunk(file, "IHDR", ihdr);
  PutChunk(file, "IDAT", z);
  CountAlloc();  // the empty IEND body
  PutChunk(file, "IEND", std::vector<uint8_t>());
  FILE* f = OpenFile(path, "wb");
  if (!f) return false;
  const bool wrote = std::fwrite(file.data(), 1, file.size(), f) == file.size();
  const bool closed = std::fclose(f) == 0;
  pixel_crc_out = pixel_crc;
  return wrote && closed;
}

// Captures the presenter's current guest output and writes <DOA4_UF_DIR>/<name>.png. Logs
// "saved <name> <w>x<h> crc <hex>" or "save failed <name> <reason>".
inline bool SavePicture(ui::Presenter* presenter, const char* name) {
  CountAlloc();  // the captured image
  ui::RawImage image;
  if (!presenter || !presenter->CaptureGuestOutput(image)) {
    Log("save failed %s capture", name);
    return false;
  }
  if (!image.width || !image.height || image.stride < size_t(image.width) * 4 ||
      image.data.size() < image.stride * (image.height - 1) + size_t(image.width) * 4) {
    Log("save failed %s image %ux%u stride %zu bytes %zu", name, image.width, image.height, image.stride,
        image.data.size());
    return false;
  }
  char path[1200];
  std::snprintf(path, sizeof(path), "%s/%s.png", neutral::InstrumentDir(), name);
  uint32_t crc = 0;
  if (!WritePng(path, image, crc)) {
    Log("save failed %s write", name);
    return false;
  }
  Log("saved %s %ux%u crc %08x", name, image.width, image.height, crc);
  return true;
}

// DOA4_UF_SAVECONFIG=1 at exit: the SDK's SaveConfig into <DOA4_UF_DIR>/saved.toml (Task 8 Step 8's control).
template <typename SaveFn>
inline void SaveConfigAtExit(SaveFn save) {
  if (!EnsureDir()) return;  // B3a: the folder first; silent without it
  CountAlloc();  // the path
  const std::filesystem::path path = std::filesystem::path(neutral::InstrumentDir()) / "saved.toml";
  save(path);
  Log("saveconfig wrote saved.toml");
}

}  // namespace rex::graphics::d3d12::unlocked::dev
