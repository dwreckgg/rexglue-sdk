/**
 * @file        xam/live_hooks.h
 * @brief       Xbox Live hook table: a title logs and answers its guest's Live calls
 *
 * Every member of the table may be empty, and an empty table is the plain SDK: each covered export
 * checks the table once and, with nothing set, takes exactly the path it took before the table
 * existed.
 *
 * - log: receives one line per guest call of a covered export,
 *     "<export or app:message> <args> -> <result> <sdk|standin|dropped>"
 * - signin_state, xuid, name, privilege: consulted first by XamUserGetSigninState,
 *   XamUserGetXUID, XamUserGetName and XamUserCheckPrivilege.
 * - xmsg: consulted first where applications 0xFB (XGI) and 0xFC (XLiveBase) dispatch a message.
 * - net: consulted first by covered NetDll_* exports, XNetLogonGetTitleID, and
 *   XamUserCreateStatsEnumerator (which passes r3..r10 low 32 bits followed by r5 high 32 bits).
 * - ui: consulted first by covered XamShow* exports.
 * - address: consulted by bind, sendto, and recvfrom (LiveEndpoint, live_endpoint.h).
 * - after: notified after each covered non-void, non-stub export finishes; non-empty return text
 *   is appended to the call's log line.
 * - xmsg_later: consulted first by XMsgStartIORequest(Ex) when an overlapped is given; the SDK
 *   marks the overlapped pending (result 997, event reset, context via current_thread_handle)
 *   before asking the hook.
 * - xmsg_cancel: consulted first by XMsgCancelIORequest with the overlapped guest address.
 * - enumerate_later: consulted by XamEnumerate when an overlapped is given, after handle lookup
 *   succeeds; the SDK marks nothing before asking.
 * - current_thread_handle: optional helper returning the calling guest thread's handle for
 *   xmsg_later's early pending mark (since rexxam does not link rexkernel).
 *
 * A hook that returns std::nullopt leaves the SDK's own behaviour in place. Hooks run on whichever
 * guest thread made the call; the title fills the table once before any guest code runs, and only
 * reads happen afterwards.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include <rex/platform.h>
#include <rex/xam/live_endpoint.h>

namespace rex::xam {

// Which socket export asks the address hook.
enum class LiveRoute { kBind, kSendTo, kRecvFrom };

// The address hook's answer.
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
  std::function<std::optional<uint32_t>(uint32_t handle, uint32_t buffer, uint32_t length,
                                        uint32_t overlapped)>
      enumerate_later;
  // Optional: returns the calling guest thread's handle for XMsgStartIORequest(Ex)'s early
  // XOverlappedSetContext mark when xmsg_later is set (rexxam does not link rexkernel).
  std::function<uint32_t()> current_thread_handle;
};

// The process-wide hook table exported by rexxam.
REX_XAM_API LiveHooks& live_hooks();

}  // namespace rex::xam
