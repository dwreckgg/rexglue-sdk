/**
 * @file        xam/live_hooks_internal.h
 * @brief       Private SDK-side dispatch helpers and body macros for the Live hook table
 */

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

#include <rex/logging/log_category.h>
#include <rex/memory/mapped_ptr.h>
#include <rex/ppc/call.h>
#include <rex/ppc/context.h>
#include <rex/xam/live_hooks.h>

#include "xam/categories.h"
#include "xam/xam_bodies.h"

namespace rex::xam::live {

// Which hook an export consults before the SDK runs (besides log).
enum class Ask { kNone, kNet, kSigninState, kXuid, kName, kPrivilege, kUi };

// True when any hook member of the table is set. False: the export takes its plain path.
bool Active();

// The hook the export consults, with its guest arguments; a value when the hook answered (its side
// effects, the guest writes for xuid/name/privilege, already done).
std::optional<uint32_t> Consult(Ask ask, std::string_view name, std::span<const uint32_t> args,
                                uint8_t* base);

// One call's log line. `pointers` has bit i set when argument i is a guest pointer. `result` is
// "0x..", "void" or "stub". Each call clears this thread's detail and xmsg-answered/dropped flags.
void Emit(std::string_view name, std::span<const uint32_t> args, uint32_t pointers,
          std::string_view result, bool standin);
void EmitResult(std::string_view name, std::span<const uint32_t> args, uint32_t pointers,
                uint32_t result, bool standin);

// Values an export decodes anyway (bind's address and port...), appended to this thread's next
// line (a second value follows the first after a space). Built only when the log is on.
void SetDetail(std::string text);

template <typename F>
void Detail(F&& make) {
  if (live_hooks().log) {
    SetDetail(make());
  }
}

// A failing socket export's last error, as it sets it: "err=<decimal>" on this thread's next line.
inline void ErrDetail(uint32_t error) {
  Detail([error] { return "err=" + std::to_string(error); });
}

// An application message (0xFB, 0xFC) answered by xmsg, or std::nullopt for the SDK's own dispatch.
std::optional<uint32_t> AppMessage(uint32_t app, uint32_t message, uint32_t buffer,
                                   uint32_t length);

// XMsgStartIORequest(Ex) with an overlapped: xmsg_later's value, or std::nullopt.
std::optional<uint32_t> LaterMessage(uint32_t app, uint32_t message, uint32_t overlapped,
                                     uint32_t buffer, uint32_t length);

// XMsgCancelIORequest: xmsg_cancel's answer (false when the member is empty).
bool CancelLater(uint32_t overlapped);

// XamEnumerate with an overlapped: enumerate_later's value, or std::nullopt.
std::optional<uint32_t> LaterEnumerate(uint32_t handle, uint32_t buffer, uint32_t length,
                                       uint32_t overlapped);

// bind, sendto, recvfrom: the address hook's answer for `endpoint`.
LiveAddress MapAddress(LiveRoute route, LiveEndpoint endpoint);

// True when the address member is set.
bool AddressAsked();

// The after hook's text for a finished call, appended to this thread's next line.
void After(std::string_view name, std::span<const uint32_t> args, uint32_t result,
           uint32_t return_address);

// A stub export: logs its raw r3-r6 as "stub" when the log is on.
void Stub(std::string_view name, const PPCContext& ctx);

// A stub export that consults net first (raw r3-r6): a value when net answered.
std::optional<uint32_t> NetStub(std::string_view name, const PPCContext& ctx);

// An IPv4 address held most significant octet first (a.b.c.d).
inline std::string Dotted(uint32_t address) {
  return std::to_string(address >> 24) + "." + std::to_string((address >> 16) & 0xFF) + "." +
         std::to_string((address >> 8) & 0xFF) + "." + std::to_string(address & 0xFF);
}

constexpr std::string_view Bare(std::string_view symbol) {
  return symbol.starts_with("__imp__") ? symbol.substr(7) : symbol;
}

template <typename T>
constexpr bool kIsPointer = rex::memory::is_mapped_ptr_v<T>;

template <typename R, typename... A>
constexpr uint32_t PointerMask(R (*)(A...)) {
  uint32_t mask = 0;
  uint32_t bit = 1;
  ((mask |= (kIsPointer<A> ? bit : 0u), bit <<= 1), ...);
  return mask;
}

template <typename R, typename... A>
constexpr bool AnyFloat(R (*)(A...)) {
  return (rex::ppc::is_float_v<A> || ...);
}

// The hooked path of a covered export: Func is the SDK's own entry, run unchanged when no hook
// answers.
template <auto Func>
void Call(std::string_view symbol, Ask ask, PPCContext& ctx, uint8_t* base) {
  using R = decltype(std::apply(Func, rex::ppc::FunctionArgs(Func)));
  constexpr size_t kArgs = rex::ppc::ArgCountT<Func>::value;
  static_assert(kArgs <= 32 && !AnyFloat(Func), "integer and pointer arguments only");
  constexpr uint32_t kPointers = PointerMask(Func);
  const std::string_view name = Bare(symbol);
  std::array<uint32_t, kArgs> args{};
  if constexpr (kArgs > 0) {
    for (size_t i = 0; i < kArgs; ++i) {
      args[i] = uint32_t(rex::ppc::ArgTranslator::GetIntegerArgumentValue(ctx, base, i));
    }
  }
  const uint32_t return_address = uint32_t(ctx.lr);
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
    rex::ppc::GuestToHostThunk<Func>(ctx, base);
  } else {
    rex::ppc::GuestToHostThunk<Func>(ctx, base);
    After(name, args, ctx.r3.u32, return_address);
    EmitResult(name, args, kPointers, ctx.r3.u32, false);
  }
}

// A real export with 64-bit register arguments that consults net first with r3..r10 low 32 bits,
// followed by the high 32 bits of each register whose bit is set in `wide` (e.g.
// XamUserCreateStatsEnumerator with wide=0x4 for 64-bit pivot in r5). Falls through to the SDK's
// own Func when net declines or is unset.
template <auto Func>
void CallNetArgs(std::string_view symbol, uint32_t wide, PPCContext& ctx, uint8_t* base) {
  using R = decltype(std::apply(Func, rex::ppc::FunctionArgs(Func)));
  const std::string_view name = Bare(symbol);
  const std::array<uint64_t, 8> regs{ctx.r3.u64, ctx.r4.u64, ctx.r5.u64, ctx.r6.u64,
                                     ctx.r7.u64, ctx.r8.u64, ctx.r9.u64, ctx.r10.u64};
  std::array<uint32_t, 16> args{};
  size_t n = 0;
  for (const uint64_t r : regs) {
    args[n++] = uint32_t(r);
  }
  for (size_t i = 0; i < regs.size(); ++i) {
    if ((wide >> i) & 1u) {
      args[n++] = uint32_t(regs[i] >> 32);
    }
  }
  const std::span<const uint32_t> given(args.data(), n);
  const uint32_t return_address = uint32_t(ctx.lr);
  const LiveHooks& h = live_hooks();
  if (h.net) {
    if (const std::optional<uint32_t> answer = h.net(name, given)) {
      if constexpr (!std::is_void_v<R>) {
        ctx.r3.u64 = static_cast<uint64_t>(static_cast<R>(*answer));
      }
      After(name, given, *answer, return_address);
      EmitResult(name, given, 0, *answer, true);
      return;
    }
  }
  rex::ppc::GuestToHostThunk<Func>(ctx, base);
  After(name, given, ctx.r3.u32, return_address);
  EmitResult(name, given, 0, ctx.r3.u32, false);
}

}  // namespace rex::xam::live

// A covered XAM export body: as REX_XAM_BODY(name, function), plus the Live hook table.
#define REX_XAM_LIVE_BODY(name, function, ask)                                            \
  namespace {                                                                             \
  REX_FUNC(rex_xam_body_##name) {                                                         \
    REX_XAM_BODY_ZONE(name);                                                              \
    if (!::rex::xam::live::Active()) {                                                    \
      rex::ppc::GuestToHostThunk<function>(ctx, base);                                    \
      return;                                                                             \
    }                                                                                     \
    ::rex::xam::live::Call<function>(#name, ::rex::xam::live::Ask::ask, ctx, base);       \
  }                                                                                       \
  ::rex::xam::XAMBodyRegistrar rex_xam_registrar_##name{#name, &rex_xam_body_##name};     \
  }

// A real XAM export with wide 64-bit register args routed to `net` (falls through to `function`).
#define REX_XAM_LIVE_NET_ARGS_BODY(name, function, wide)                                  \
  namespace {                                                                             \
  REX_FUNC(rex_xam_body_##name) {                                                         \
    REX_XAM_BODY_ZONE(name);                                                              \
    if (!::rex::xam::live::Active()) {                                                    \
      rex::ppc::GuestToHostThunk<function>(ctx, base);                                    \
      return;                                                                             \
    }                                                                                     \
    ::rex::xam::live::CallNetArgs<function>(#name, (wide), ctx, base);                    \
  }                                                                                       \
  ::rex::xam::XAMBodyRegistrar rex_xam_registrar_##name{#name, &rex_xam_body_##name};     \
  }

// A stub XAM export with its call logged (raw r3-r6 as "stub") when the log is on.
#define REX_XAM_LIVE_STUB_BODY(name)                                                      \
  namespace {                                                                             \
  REX_FUNC(rex_xam_body_##name) {                                                         \
    (void)base;                                                                           \
    ::rex::xam::live::Stub(::rex::xam::live::Bare(#name), ctx);                           \
    static constinit ::std::atomic_flag rex_stub_seen_;                                   \
    ::rex::log::detail::WriteStub(::rex::log::xam, rex_stub_seen_, #name, {});            \
    ctx.r3.u64 = 0;                                                                       \
  }                                                                                       \
  ::rex::xam::XAMBodyRegistrar rex_xam_registrar_##name{#name, &rex_xam_body_##name};     \
  }

// A stub XAM export that asks `net` first (raw r3-r6). With no answer it logs like a stub.
#define REX_XAM_LIVE_NET_STUB_BODY(name)                                                  \
  namespace {                                                                             \
  REX_FUNC(rex_xam_body_##name) {                                                         \
    (void)base;                                                                           \
    if (const auto answer =                                                               \
            ::rex::xam::live::NetStub(::rex::xam::live::Bare(#name), ctx)) {              \
      ctx.r3.u64 = *answer;                                                               \
      return;                                                                             \
    }                                                                                     \
    static constinit ::std::atomic_flag rex_stub_seen_;                                   \
    ::rex::log::detail::WriteStub(::rex::log::xam, rex_stub_seen_, #name, {});            \
    ctx.r3.u64 = 0;                                                                       \
  }                                                                                       \
  ::rex::xam::XAMBodyRegistrar rex_xam_registrar_##name{#name, &rex_xam_body_##name};     \
  }
