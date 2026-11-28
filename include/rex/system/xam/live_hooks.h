/**
 * @file        live_hooks.h
 * @brief       Xbox Live hook table: a title logs, and later answers, its guest's Live calls
 *
 * Added for the DOA4 retail online proof (a throwaway proof; nothing here ships). Every member
 * of the table may be empty, and an empty table is the plain SDK: each covered export checks the
 * table once and, with nothing set, takes exactly the path it took before the table existed.
 *
 * - log: receives one line per guest call of a covered export,
 *     "<export or app:message> <args> -> <result> <sdk|standin>"
 *   (the title adds its own sequence number and frame). Arguments are the guest's 32-bit
 *   argument values in call order: a plain integer as 0x<hex>, a pointer as @<8 hex digits> (a
 *   guest address, never dereferenced for the log); a few exports add values they decode anyway
 *   (bind and sendto: the address and port; recvfrom: the sender; a socket export that fails
 *   with -1: err=<decimal>, the last error it sets, where the export holds that value itself).
 *   The result is 0x<hex> (r3 as the export returns it), "void" (written before the call, as a
 *   void export may not return) or "stub" (an export with no implementation: r3 is left as the
 *   guest had it). The last word is "dropped" for a sendto the address hook dropped, else
 *   "standin" when a hook answered, including an XMsg export whose application message xmsg
 *   answered, else "sdk". Every call is one line; the title
 *   folds repeated lines if it wants to.
 * - signin_state, xuid, name, privilege: consulted first by XamUserGetSigninState,
 *   XamUserGetXUID, XamUserGetName and XamUserCheckPrivilege. A value is written where the SDK
 *   writes its own (the return value; *xuid_ptr; the name buffer, truncated as the SDK
 *   truncates; *out_value) and the export returns success. The profile itself
 *   (UserProfile::xuid(), which names the save folder) is never changed.
 * - xmsg: consulted first where applications 0xFB (XGI) and 0xFC (XLiveBase) dispatch a
 *   message, so the synchronous and the asynchronous XMsg routes alike; its value is the
 *   message's result.
 * - net: consulted first by every NetDll_* export the title imports and by
 *   XNetLogonGetTitleID, with the export's name (without "__imp__") and its guest arguments; its
 *   value is the export's result (r3).
 * - ui (Task 5): consulted first by the covered XamShow* exports (XamShowSigninUI,
 *   XamShowMessageBoxUI, XamShowMessageBoxUIEx, XamShowKeyboardUI, XamShowDeviceSelectorUI,
 *   XamShowDirtyDiscErrorUI), as net is: the export's name and guest arguments; its value is the
 *   export's result, and the SDK's own body (its notifications, its dialog) does not run.
 * - address (Task 5): consulted by bind and sendto with the address and port the guest gave, before
 *   the host socket gets them, and by recvfrom with the sender the host socket saw, before the
 *   guest is given it (a LiveEndpoint, live_endpoint.h). Its answer is one of three:
 *   kNoAnswer: the SDK's own path, unchanged. kUse: its endpoint is used in their place; the
 *   call's line then ends "standin" and carries the other side of the exchange as a second detail
 *   (bind and sendto: host=a.b.c.d:port; recvfrom: guest=a.b.c.d:port). kDrop (sendto only): the
 *   datagram is not handed to the OS at all; the export returns the length the guest gave, as a
 *   network that loses a datagram would, and its line ends "dropped" instead of "standin" (bind
 *   and recvfrom take kDrop as kNoAnswer). An answered sendto hands the OS the endpoint through
 *   live::ToSockaddr (network byte order). While this member is set, recvfrom reads the sender
 *   through live::FromSockaddr and asks with that; with it empty, sendto and recvfrom take exactly
 *   the path they took before the table existed. Round 3: an answered sendto through a socket that
 *   is not yet bound (live::BindBeforeSend) first asks the hook (route kBind) with live::kAnyLocal
 *   and binds the socket to the endpoint answered, its line gaining bound=a.b.c.d:port; with no
 *   kUse answer, or a bind that fails, the send returns -1 (WSAEINVAL, or the bind's error) and
 *   nothing is handed to the OS. A socket bound through a kUse answer (the bind export's, or that
 *   one) has the OS's report of an undeliverable datagram as a reset (Windows SIO_UDP_CONNRESET)
 *   switched off; the line gains connreset=off, or connreset=failed err=<n> (not fatal).
 * - after (Task 5): told each call of an export covered by REX_LIVE_EXPORT once it is done (not a
 *   void export, not a stub): the name, the guest arguments, the result (r3, or the hook's answer)
 *   and the caller's return address (the link register at the import). A non-empty text it returns
 *   is appended to the call's line as one more detail. It answers nothing.
 * - xmsg_later (Task 5 round 4): consulted first by XMsgStartIORequest and XMsgStartIORequestEx
 *   when the guest gave an overlapped, before the message is dispatched, with the application, the
 *   message, the overlapped, the buffer and its length (guest addresses). While this member is set,
 *   the SDK marks the overlapped pending BEFORE it asks the hook (Task 7 round 3a, review F2: the
 *   overlapped's result 997, the calling thread its context, its event reset, as a deferred
 *   completion marks it), for every such request, the ones the hook declines too. No value: the
 *   SDK's own dispatch, then the overlapped completed at once, which writes its result, extended
 *   error and length and sets its event, so a declined request ends in the state it ended in
 *   before the member existed; the only difference is the early mark and event reset made first
 *   (round 3a review M-e). A value takes the request and is logged at the call as
 *   "<app>:<message> @<buffer> <length> -> <value> standin", the export's line ending "standin"
 *   too: X_ERROR_IO_PENDING (997) leaves it pending, as marked, for the title to complete later
 *   with KernelState::CompleteOverlappedEx from a thread of its choosing (at any moment after the
 *   hook took it, even before the hook returns: the mark is already made); any other value
 *   completes it now with that result, as a dispatched message's result completes it. The export
 *   returns X_ERROR_IO_PENDING either way, as it does for any request with an overlapped. With
 *   the member empty nothing is marked early and the path is the plain SDK's.
 * - xmsg_cancel (Task 5 round 4): consulted first by XMsgCancelIORequest with the overlapped. True:
 *   the title has dealt with it (a request it took with xmsg_later, now completed as cancelled);
 *   the export returns 0 at once, its line ending "standin", and waits on nothing. False: the SDK's
 *   own path, unchanged.
 * - enumerate_later (M1 B3, R314): consulted by XamEnumerate when the guest gave an overlapped,
 *   after the handle lookup has succeeded (a missing handle still returns X_ERROR_INVALID_HANDLE
 *   first), with the handle, the buffer, its length and the overlapped (guest addresses). Unlike
 *   xmsg_later, the SDK marks NOTHING before it asks: the title marks the overlapped pending itself,
 *   under its own lock, before it takes the call, so a declined call is exactly the plain path and a
 *   cancel can never fall between a mark and a take (plan check B4/m11). A value takes the call and
 *   is logged at the call as "enumerate <handle> @<buffer> <length> @<overlapped> -> <value>
 *   standin", the export's line ending "standin" too: X_ERROR_IO_PENDING (997) queues nothing and
 *   leaves it for the title to complete later with KernelState::CompleteOverlappedEx from a thread
 *   of its choosing; any other value v completes it now (CompleteOverlappedImmediateEx with v, the
 *   extended error X_HRESULT_FROM_WIN32(v) and length 0). The export returns X_ERROR_IO_PENDING
 *   either way, as it does for any request with an overlapped. No value: the SDK's own deferred
 *   completion, unchanged. A synchronous XamEnumerate (items_returned, no overlapped) never asks
 *   it; with the member empty XamEnumerate is the plain SDK's.
 * A hook that returns std::nullopt leaves the SDK's own behaviour in place. Hooks run on
 * whichever guest thread made the call; the title fills the table once, before any guest code
 * runs, and only reads happen afterwards.
 */

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

#include <rex/hook.h>
#include <rex/ppc/function.h>
#include <rex/system/xam/live_endpoint.h>

namespace rex::kernel::xam {

// Which socket export asks the address hook.
enum class LiveRoute { kBind, kSendTo, kRecvFrom };
// The address hook's answer (see `address` above).
enum class LiveAddressKind { kNoAnswer, kUse, kDrop };
struct LiveAddress {
  LiveAddressKind kind = LiveAddressKind::kNoAnswer;
  LiveEndpoint endpoint;  // kUse only
};

struct LiveHooks {
  std::function<void(std::string_view line)> log;
  std::function<std::optional<uint32_t>(uint32_t user)> signin_state;
  std::function<std::optional<uint64_t>(uint32_t user)> xuid;
  std::function<std::optional<std::string>(uint32_t user)> name;
  std::function<std::optional<uint32_t>(uint32_t user, uint32_t privilege)> privilege;
  std::function<std::optional<uint32_t>(uint32_t app, uint32_t message, uint32_t buffer,
                                        uint32_t length)>
      xmsg;
  std::function<std::optional<uint32_t>(std::string_view export_name,
                                        std::span<const uint32_t> args)>
      net;
  std::function<std::optional<uint32_t>(std::string_view export_name,
                                        std::span<const uint32_t> args)>
      ui;
  std::function<LiveAddress(LiveRoute route, LiveEndpoint endpoint)> address;
  std::function<std::string(std::string_view export_name, std::span<const uint32_t> args,
                            uint32_t result, uint32_t return_address)>
      after;
  std::function<std::optional<uint32_t>(uint32_t app, uint32_t message, uint32_t overlapped,
                                        uint32_t buffer, uint32_t length)>
      xmsg_later;
  std::function<bool(uint32_t overlapped)> xmsg_cancel;
  // Last member (M1 B3, R314): added at the end so every other member keeps its offset.
  std::function<std::optional<uint32_t>(uint32_t handle, uint32_t buffer, uint32_t length,
                                        uint32_t overlapped)>
      enumerate_later;
};

// The one table (src/kernel/xam/live_hooks.cpp; the title reaches it through rexruntime's exports).
LiveHooks& live_hooks();

// ---- SDK side: what the covered exports call (live_hooks.cpp) ----
namespace live {

// Which hook an export consults before the SDK runs (besides log).
enum class Ask { kNone, kNet, kSigninState, kXuid, kName, kPrivilege, kUi };

// True when any member of the table is set. False: the export takes its plain path.
bool Active();

// The hook the export consults, with its guest arguments; a value when the hook answered (its side
// effects, the guest writes listed above, already done).
std::optional<uint32_t> Consult(Ask ask, std::string_view name, std::span<const uint32_t> args,
                                uint8_t* base);

// One call's log line. `pointers` has bit i set when argument i is a guest pointer. `result` is
// "0x..", "void" or "stub". Each call clears this thread's detail and xmsg-answered flag.
void Emit(std::string_view name, std::span<const uint32_t> args, uint32_t pointers,
          std::string_view result, bool standin);
void EmitResult(std::string_view name, std::span<const uint32_t> args, uint32_t pointers,
                uint32_t result, bool standin);

// Values an export decodes anyway (bind's address and port...), appended to this thread's next
// line (a second value follows the first after a space). Built only when the log is on.
void SetDetail(std::string text);
template <typename F>
void Detail(F&& make) {
  if (live_hooks().log)
    SetDetail(make());
}

// A failing socket export's last error, as it sets it (a value it holds, never read back from the
// guest): "err=<decimal>" on this thread's next line.
inline void ErrDetail(uint32_t error) {
  Detail([error] { return "err=" + std::to_string(error); });
}

// An application message (0xFB, 0xFC) answered by xmsg, or std::nullopt for the SDK's own dispatch.
std::optional<uint32_t> AppMessage(uint32_t app, uint32_t message, uint32_t buffer,
                                   uint32_t length);

// XMsgStartIORequest(Ex) with an overlapped: xmsg_later's value (logged as above), or std::nullopt
// when the member is empty or does not take the request.
std::optional<uint32_t> LaterMessage(uint32_t app, uint32_t message, uint32_t overlapped,
                                     uint32_t buffer, uint32_t length);
// XMsgCancelIORequest: xmsg_cancel's answer (false when the member is empty).
bool CancelLater(uint32_t overlapped);
// XamEnumerate with an overlapped (M1 B3, R314): enumerate_later's value (logged as above), or
// std::nullopt when the member is empty or does not take the call.
std::optional<uint32_t> LaterEnumerate(uint32_t handle, uint32_t buffer, uint32_t length,
                                       uint32_t overlapped);

// bind, sendto, recvfrom: the address hook's answer for `endpoint` (kNoAnswer when the member is
// empty). kUse makes this thread's next line end "standin", kDrop makes it end "dropped".
LiveAddress MapAddress(LiveRoute route, LiveEndpoint endpoint);
// True when the address member is set (recvfrom then reads its sender through FromSockaddr).
bool AddressAsked();

// The after hook's text for a finished call, appended to this thread's next line (nothing when the
// hook is empty or returns "").
void After(std::string_view name, std::span<const uint32_t> args, uint32_t result,
           uint32_t return_address);

// A stub export (REX_LIVE_EXPORT_STUB): logs its raw r3-r6 as "stub" when the log is on.
void Stub(std::string_view name, const PPCContext& ctx);

// A stub export that consults net first (raw r3-r6): a value when net answered.
std::optional<uint32_t> NetStub(std::string_view name, const PPCContext& ctx);

// A stub export with more than four arguments that consults net first (Task 13 of the DOA4 proof,
// XamUserCreateStatsEnumerator): net gets r3 to r10, each its low 32 bits, then the high 32 bits
// of each of those registers whose bit is set in `wide` (bit i: register r3+i), in register order:
// a 64-bit argument's two halves. An answer is logged with those values and "standin". With no
// net member, or no answer, it is exactly Stub (its raw r3-r6 "stub" line when the log is on).
inline std::optional<uint32_t> NetStubArgs(std::string_view name, const PPCContext& ctx,
                                           uint32_t wide) {
  const LiveHooks& h = live_hooks();
  if (h.net) {
    const std::array<uint64_t, 8> regs{ctx.r3.u64, ctx.r4.u64, ctx.r5.u64, ctx.r6.u64,
                                       ctx.r7.u64, ctx.r8.u64, ctx.r9.u64, ctx.r10.u64};
    std::array<uint32_t, 16> args{};
    size_t n = 0;
    for (const uint64_t r : regs)
      args[n++] = uint32_t(r);
    for (size_t i = 0; i < regs.size(); ++i) {
      if ((wide >> i) & 1u)
        args[n++] = uint32_t(regs[i] >> 32);
    }
    const std::span<const uint32_t> given(args.data(), n);
    if (const std::optional<uint32_t> answer = h.net(name, given)) {
      EmitResult(name, given, 0, *answer, true);
      return answer;
    }
  }
  Stub(name, ctx);
  return std::nullopt;
}

// An IPv4 address held most significant octet first (a sockaddr's sin_addr as the SDK reads it), as
// a.b.c.d.
inline std::string Dotted(uint32_t address) {
  return std::to_string(address >> 24) + "." + std::to_string((address >> 16) & 0xFF) + "." +
         std::to_string((address >> 8) & 0xFF) + "." + std::to_string(address & 0xFF);
}

constexpr std::string_view Bare(std::string_view symbol) {
  return symbol.starts_with("__imp__") ? symbol.substr(7) : symbol;
}

template <typename T>
constexpr bool kIsPointer = rex::is_mapped_ptr_v<T>;

template <typename R, typename... A>
constexpr uint32_t PointerMask(R (*)(A...)) {
  uint32_t mask = 0;
  uint32_t bit = 1;
  ((mask |= (kIsPointer<A> ? bit : 0u), bit <<= 1), ...);
  return mask;
}

template <typename R, typename... A>
constexpr bool AnyFloat(R (*)(A...)) {
  return (rex::ppc::is_precise_v<A> || ...);
}

// The hooked path of a covered export: Func is the SDK's own entry, run unchanged when no hook
// answers.
template <auto Func>
void Call(std::string_view symbol, Ask ask, PPCContext& ctx, uint8_t* base) {
  using R = decltype(std::apply(Func, rex::ppc::function_args(Func)));
  constexpr size_t kArgs = rex::ppc::arg_count_t<Func>::value;
  static_assert(kArgs <= 32 && !AnyFloat(Func), "integer and pointer arguments only");
  constexpr uint32_t kPointers = PointerMask(Func);
  const std::string_view name = Bare(symbol);
  std::array<uint32_t, kArgs> args{};
  for (size_t i = 0; i < kArgs; ++i) {
    args[i] = uint32_t(rex::ppc::ArgTranslator::GetIntegerArgumentValue(ctx, base, i));
  }
  const uint32_t return_address = uint32_t(ctx.lr);  // read before the call: the body may move lr
  if (ask != Ask::kNone) {
    if (const std::optional<uint32_t> answer = Consult(ask, name, args, base)) {
      if constexpr (!std::is_void_v<R>) {
        ctx.r3.u64 = static_cast<uint64_t>(static_cast<R>(*answer));
      }
      After(name, args, *answer, return_address);
      EmitResult(name, args, kPointers, *answer, true);
      return;
    }
  }
  if constexpr (std::is_void_v<R>) {
    Emit(name, args, kPointers, "void", false);
    rex::ppc::HostToGuestFunction<Func>(ctx, base);
  } else {
    rex::ppc::HostToGuestFunction<Func>(ctx, base);
    After(name, args, ctx.r3.u32, return_address);
    EmitResult(name, args, kPointers, ctx.r3.u32, false);
  }
}

}  // namespace live
}  // namespace rex::kernel::xam

// A covered export: as REX_EXPORT(name, function), plus the hook table. With every hook empty the
// body is REX_HOOK's own (HostToGuestFunction<function>).
#ifdef REXGLUE_ENABLE_PROFILING
#define REX_LIVE_EXPORT(name, function, ask)                                                 \
  extern "C" REX_FUNC(name) {                                                                \
    ZoneNamedN(___tracy_hook_zone, #name, true);                                             \
    if (!::rex::kernel::xam::live::Active()) {                                               \
      rex::ppc::HostToGuestFunction<function>(ctx, base);                                    \
      return;                                                                                \
    }                                                                                        \
    ::rex::kernel::xam::live::Call<function>(#name, ::rex::kernel::xam::live::Ask::ask, ctx, \
                                             base);                                          \
  }                                                                                          \
  static rex::ppc::detail::PPCFuncRegistrar _ppc_reg_##name(#name, &name);
#else
#define REX_LIVE_EXPORT(name, function, ask)                                                 \
  extern "C" REX_FUNC(name) {                                                                \
    if (!::rex::kernel::xam::live::Active()) {                                               \
      rex::ppc::HostToGuestFunction<function>(ctx, base);                                    \
      return;                                                                                \
    }                                                                                        \
    ::rex::kernel::xam::live::Call<function>(#name, ::rex::kernel::xam::live::Ask::ask, ctx, \
                                             base);                                          \
  }                                                                                          \
  static rex::ppc::detail::PPCFuncRegistrar _ppc_reg_##name(#name, &name);
#endif

// A stub export with its call logged: REX_EXPORT_STUB(name) plus one "stub" log line (raw r3-r6)
// when the log is on. Nothing else changes: the same warning, r3 untouched.
#define REX_LIVE_EXPORT_STUB(name)                                              \
  extern "C" REX_FUNC(name) {                                                   \
    (void)base;                                                                 \
    ::rex::kernel::xam::live::Stub(::rex::kernel::xam::live::Bare(#name), ctx); \
    REXKRNL_WARN("{} STUB", #name);                                             \
  }                                                                             \
  static rex::ppc::detail::PPCFuncRegistrar _ppc_reg_##name(#name, &name);

// A stub export that asks net first (raw r3-r6). With no answer it is REX_LIVE_EXPORT_STUB.
#define REX_LIVE_EXPORT_NET_STUB(name)                                                       \
  extern "C" REX_FUNC(name) {                                                                \
    (void)base;                                                                              \
    if (const auto answer =                                                                  \
            ::rex::kernel::xam::live::NetStub(::rex::kernel::xam::live::Bare(#name), ctx)) { \
      ctx.r3.u64 = *answer;                                                                  \
      return;                                                                                \
    }                                                                                        \
    REXKRNL_WARN("{} STUB", #name);                                                          \
  }                                                                                          \
  static rex::ppc::detail::PPCFuncRegistrar _ppc_reg_##name(#name, &name);

// A stub export that asks net first with r3-r10 and the high halves `wide` names (NetStubArgs).
// With no answer it is REX_LIVE_EXPORT_STUB: the same "stub" line, the same warning, r3 untouched.
#define REX_LIVE_EXPORT_NET_STUB_ARGS(name, wide)                                      \
  extern "C" REX_FUNC(name) {                                                          \
    (void)base;                                                                        \
    if (const auto answer = ::rex::kernel::xam::live::NetStubArgs(                     \
            ::rex::kernel::xam::live::Bare(#name), ctx, (wide))) {                     \
      ctx.r3.u64 = *answer;                                                            \
      return;                                                                          \
    }                                                                                  \
    REXKRNL_WARN("{} STUB", #name);                                                    \
  }                                                                                    \
  static rex::ppc::detail::PPCFuncRegistrar _ppc_reg_##name(#name, &name);
