/**
 * @file        live_hooks.cpp
 * @brief       The Xbox Live hook table and the log lines of the covered exports (live_hooks.h)
 *
 * Added for the DOA4 retail online proof (a throwaway proof; nothing here ships).
 */

#include <rex/system/xam/live_hooks.h>

#include <algorithm>
#include <atomic>
#include <iterator>
#include <string>

#include <fmt/format.h>

#include <rex/memory.h>
#include <rex/string/util.h>
#include <rex/system/xthread.h>
#include <rex/system/xtypes.h>

namespace rex::kernel::xam {

LiveHooks& live_hooks() {
  static LiveHooks hooks;
  return hooks;
}

namespace live {
namespace {

constexpr uint32_t kWouldBlock = 10035;  // WSAEWOULDBLOCK: a non-blocking recvfrom found nothing
constexpr uint64_t kPollSummaryEvery = 600;

// This thread's decoded values for its next line.
thread_local std::string t_detail;
// This thread's last covered call was an empty recvfrom poll.
thread_local bool t_after_empty_poll = false;
std::atomic<uint64_t> g_empty_polls{0};
std::atomic<uint64_t> g_folded_errors{0};  // WSAGetLastError calls folded with an empty poll

std::string Args(std::span<const uint32_t> args, uint32_t pointers) {
  std::string text;
  for (size_t i = 0; i < args.size(); ++i) {
    if (i < 32 && (pointers >> i) & 1u) {
      fmt::format_to(std::back_inserter(text), " @{:08X}", args[i]);
    } else {
      fmt::format_to(std::back_inserter(text), " {:#x}", args[i]);
    }
  }
  return text;
}

}  // namespace

bool Active() {
  const LiveHooks& h = live_hooks();
  return h.log || h.signin_state || h.xuid || h.name || h.privilege || h.xmsg || h.net;
}

std::optional<uint32_t> Consult(Ask ask, std::string_view name, std::span<const uint32_t> args,
                                uint8_t* base) {
  const LiveHooks& h = live_hooks();
  switch (ask) {
    case Ask::kNone:
      return std::nullopt;
    case Ask::kNet:
      if (!h.net)
        return std::nullopt;
      return h.net(name, args);
    case Ask::kSigninState:  // XamUserGetSigninState(user_index): the value is the result
      if (!h.signin_state || args.size() < 1)
        return std::nullopt;
      return h.signin_state(args[0]);
    case Ask::kXuid: {  // XamUserGetXUID(user_index, type_mask, xuid_ptr)
      if (!h.xuid || args.size() < 3 || !args[2])
        return std::nullopt;
      const std::optional<uint64_t> xuid = h.xuid(args[0]);
      if (!xuid)
        return std::nullopt;
      rex::memory::store_and_swap<uint64_t>(rex::memory::GuestPtr<uint8_t*>(base, args[2]), *xuid);
      return uint32_t(X_E_SUCCESS);
    }
    case Ask::kName: {  // XamUserGetName(user_index, buffer, buffer_len)
      if (!h.name || args.size() < 3 || !args[1])
        return std::nullopt;
      const std::optional<std::string> name_value = h.name(args[0]);
      if (!name_value)
        return std::nullopt;
      rex::string::util_copy_truncating(rex::memory::GuestPtr<char*>(base, args[1]), *name_value,
                                        std::min(args[2], uint32_t(16)));
      return uint32_t(X_E_SUCCESS);
    }
    case Ask::kPrivilege: {  // XamUserCheckPrivilege(user_index, mask, out_value)
      if (!h.privilege || args.size() < 3 || !args[2])
        return std::nullopt;
      const std::optional<uint32_t> value = h.privilege(args[0], args[1]);
      if (!value)
        return std::nullopt;
      rex::memory::store_and_swap<uint32_t>(rex::memory::GuestPtr<uint8_t*>(base, args[2]), *value);
      return uint32_t(X_ERROR_SUCCESS);
    }
  }
  return std::nullopt;
}

void SetDetail(std::string text) {
  t_detail = std::move(text);
}

void Emit(std::string_view name, std::span<const uint32_t> args, uint32_t pointers,
          std::string_view result, bool standin) {
  std::string detail = std::move(t_detail);
  t_detail.clear();
  t_after_empty_poll = false;
  const LiveHooks& h = live_hooks();
  if (!h.log)
    return;
  h.log(fmt::format("{}{}{}{} -> {} {}", name, Args(args, pointers), detail.empty() ? "" : " ",
                    detail, result, standin ? "standin" : "sdk"));
}

void EmitResult(std::string_view name, std::span<const uint32_t> args, uint32_t pointers,
                uint32_t result, bool standin) {
  const LiveHooks& h = live_hooks();
  if (!h.log)
    return;  // no string is built without the log
  if (!standin) {
    // An empty poll: counted, and one summary line per 600 (the per-frame socket poll would fill
    // the log).
    if (name == "NetDll_recvfrom" && result == 0xFFFFFFFFu && rex::system::XThread::IsInThread() &&
        rex::system::XThread::GetLastError() == kWouldBlock) {
      t_detail.clear();
      t_after_empty_poll = true;
      const uint64_t polls = g_empty_polls.fetch_add(1, std::memory_order_relaxed) + 1;
      if (polls % kPollSummaryEvery == 0) {
        // "NetDll_recvfrom (empty polls: 600 more, 1200 in all, last error 0x2733; folded
        // NetDll_WSAGetLastError -> 0x2733: 1200 in all) -> 0xffffffff sdk"
        h.log(fmt::format("NetDll_recvfrom (empty polls: {} more, {} in all, last error {:#x}; "
                          "folded NetDll_WSAGetLastError -> {:#x}: {} in all) -> 0xffffffff sdk",
                          kPollSummaryEvery, polls, kWouldBlock, kWouldBlock,
                          g_folded_errors.load(std::memory_order_relaxed)));
      }
      return;
    }
    // The error read that follows an empty poll on the same thread belongs with it.
    if (name == "NetDll_WSAGetLastError" && t_after_empty_poll && result == kWouldBlock) {
      t_after_empty_poll = false;
      g_folded_errors.fetch_add(1, std::memory_order_relaxed);
      return;
    }
  }
  Emit(name, args, pointers, fmt::format("{:#x}", result), standin);
}

std::optional<uint32_t> AppMessage(uint32_t app, uint32_t message, uint32_t buffer,
                                   uint32_t length) {
  const LiveHooks& h = live_hooks();
  if (!h.xmsg)
    return std::nullopt;
  const std::optional<uint32_t> answer = h.xmsg(app, message, buffer, length);
  if (answer && h.log) {
    h.log(fmt::format("{:X}:{:08X} @{:08X} {:#x} -> {:#x} standin", app, message, buffer, length,
                      *answer));
  }
  return answer;
}

void Stub(std::string_view name, const PPCContext& ctx) {
  if (!live_hooks().log)
    return;
  const std::array<uint32_t, 4> args{ctx.r3.u32, ctx.r4.u32, ctx.r5.u32, ctx.r6.u32};
  Emit(name, args, 0, "stub", false);
}

std::optional<uint32_t> NetStub(std::string_view name, const PPCContext& ctx) {
  const LiveHooks& h = live_hooks();
  if (!h.net && !h.log)
    return std::nullopt;
  const std::array<uint32_t, 4> args{ctx.r3.u32, ctx.r4.u32, ctx.r5.u32, ctx.r6.u32};
  if (h.net) {
    if (const std::optional<uint32_t> answer = h.net(name, args)) {
      EmitResult(name, args, 0, *answer, true);
      return answer;
    }
  }
  Emit(name, args, 0, "stub", false);
  return std::nullopt;
}

}  // namespace live
}  // namespace rex::kernel::xam
