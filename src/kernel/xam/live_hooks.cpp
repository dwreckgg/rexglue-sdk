/**
 * @file        live_hooks.cpp
 * @brief       The Xbox Live hook table and the log lines of the covered exports (live_hooks.h)
 *
 * Added for the DOA4 retail online proof (a throwaway proof; nothing here ships).
 */

#include <rex/system/xam/live_hooks.h>

#include <algorithm>
#include <iterator>
#include <string>

#include <fmt/format.h>

#include <rex/memory.h>
#include <rex/string/util.h>
#include <rex/system/xtypes.h>

namespace rex::kernel::xam {

LiveHooks& live_hooks() {
  static LiveHooks hooks;
  return hooks;
}

namespace live {
namespace {

// This thread's decoded values for its next line.
thread_local std::string t_detail;
// An application message on this thread was answered by xmsg: the enclosing XMsg export's line ends "standin" (M4).
thread_local bool t_answered = false;
// A sendto on this thread was dropped by the address hook: its line ends "dropped".
thread_local bool t_dropped = false;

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
  return h.log || h.signin_state || h.xuid || h.name || h.privilege || h.xmsg || h.net || h.ui ||
         h.address || h.after || h.xmsg_later || h.xmsg_cancel || h.enumerate_later;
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
    case Ask::kUi:
      if (!h.ui)
        return std::nullopt;
      return h.ui(name, args);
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
  // A second value of one call (bind's address, then its error) follows the first after a space.
  if (t_detail.empty()) {
    t_detail = std::move(text);
  } else {
    t_detail += ' ';
    t_detail += text;
  }
}

void Emit(std::string_view name, std::span<const uint32_t> args, uint32_t pointers,
          std::string_view result, bool standin) {
  std::string detail = std::move(t_detail);
  t_detail.clear();
  const bool answered = standin || t_answered;
  const bool dropped = t_dropped;
  t_answered = false;
  t_dropped = false;
  const LiveHooks& h = live_hooks();
  if (!h.log)
    return;
  h.log(fmt::format("{}{}{}{} -> {} {}", name, Args(args, pointers), detail.empty() ? "" : " ",
                    detail, result, dropped ? "dropped" : answered ? "standin" : "sdk"));
}

void EmitResult(std::string_view name, std::span<const uint32_t> args, uint32_t pointers,
                uint32_t result, bool standin) {
  if (!live_hooks().log) {
    Emit(name, args, pointers, std::string_view(), standin);  // clears this thread's values; no string built
    return;
  }
  // Every call is one line; the title folds repeated lines (src/retail/rp_fold.h in the DOA4 port).
  Emit(name, args, pointers, fmt::format("{:#x}", result), standin);
}

std::optional<uint32_t> AppMessage(uint32_t app, uint32_t message, uint32_t buffer,
                                   uint32_t length) {
  const LiveHooks& h = live_hooks();
  if (!h.xmsg)
    return std::nullopt;
  const std::optional<uint32_t> answer = h.xmsg(app, message, buffer, length);
  if (answer) {
    t_answered = true;  // the enclosing XMsg export's line ends "standin" too
    if (h.log) {
      h.log(fmt::format("{:X}:{:08X} @{:08X} {:#x} -> {:#x} standin", app, message, buffer, length,
                        *answer));
    }
  }
  return answer;
}

std::optional<uint32_t> LaterMessage(uint32_t app, uint32_t message, uint32_t overlapped,
                                     uint32_t buffer, uint32_t length) {
  const LiveHooks& h = live_hooks();
  if (!h.xmsg_later)
    return std::nullopt;
  const std::optional<uint32_t> answer = h.xmsg_later(app, message, overlapped, buffer, length);
  if (answer) {
    t_answered = true;  // the enclosing XMsg export's line ends "standin" too
    if (h.log) {
      h.log(fmt::format("{:X}:{:08X} @{:08X} {:#x} -> {:#x} standin", app, message, buffer, length,
                        *answer));
    }
  }
  return answer;
}

bool CancelLater(uint32_t overlapped) {
  const LiveHooks& h = live_hooks();
  if (!h.xmsg_cancel)
    return false;
  const bool taken = h.xmsg_cancel(overlapped);
  if (taken)
    t_answered = true;  // the export's line ends "standin"
  return taken;
}

std::optional<uint32_t> LaterEnumerate(uint32_t handle, uint32_t buffer, uint32_t length,
                                       uint32_t overlapped) {
  // M1 B3, R314: the title claims an overlapped XamEnumerate (it has marked the overlapped pending
  // itself) instead of the SDK's deferred completion with the page it had at the create.
  const LiveHooks& h = live_hooks();
  if (!h.enumerate_later)
    return std::nullopt;
  const std::optional<uint32_t> answer = h.enumerate_later(handle, buffer, length, overlapped);
  if (answer) {
    t_answered = true;  // the enclosing XamEnumerate export's line ends "standin" too
    if (h.log) {
      h.log(fmt::format("enumerate {:#x} @{:08X} {:#x} @{:08X} -> {:#x} standin", handle, buffer,
                        length, overlapped, *answer));
    }
  }
  return answer;
}

LiveAddress MapAddress(LiveRoute route, LiveEndpoint endpoint) {
  const LiveHooks& h = live_hooks();
  if (!h.address)
    return {};
  LiveAddress answer = h.address(route, endpoint);
  if (answer.kind == LiveAddressKind::kDrop && route != LiveRoute::kSendTo)
    answer = {};  // only a send can be dropped
  if (answer.kind == LiveAddressKind::kUse)
    t_answered = true;  // the export's line ends "standin"
  if (answer.kind == LiveAddressKind::kDrop)
    t_dropped = true;  // the export's line ends "dropped"
  return answer;
}

bool AddressAsked() {
  return bool(live_hooks().address);
}

void After(std::string_view name, std::span<const uint32_t> args, uint32_t result,
           uint32_t return_address) {
  const LiveHooks& h = live_hooks();
  if (!h.after)
    return;
  std::string text = h.after(name, args, result, return_address);
  if (!text.empty() && h.log)
    SetDetail(std::move(text));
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
