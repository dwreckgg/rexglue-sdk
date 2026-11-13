/**
 * @file        live_endpoint.h
 * @brief       The address hook's endpoint and its conversion to and from the OS's sockaddr_in
 *
 * Added for the DOA4 retail online proof (a throwaway proof; nothing here ships). Standard
 * library only, so a host test can include it with its own sockaddr_in.
 *
 * A LiveEndpoint holds an IPv4 address most significant octet first (127.0.0.1 is 0x7F000001) and
 * a port in host order (7302 is 0x1C86). The OS's sockaddr_in holds both in network byte order:
 * 127.0.0.1:7302 is sin_addr bytes 7F 00 00 01 and sin_port bytes 1C 86, whatever the host's own
 * byte order. ToSockaddr and FromSockaddr write and read those bytes one by one; the socket
 * export's send path (an answered sendto) and receive path (recvfrom while the address hook is
 * set) both go through them (src/system/xsocket.cpp SendToEndpoint, RecvFromEndpoint).
 */

#pragma once

#include <cstdint>
#include <cstring>

namespace rex::kernel::xam {

// An IPv4 endpoint as the address hook sees it: the address most significant octet first, the port
// in host order.
struct LiveEndpoint {
  uint32_t address = 0;
  uint16_t port = 0;
};

namespace live {

// `out` (a sockaddr_in: sin_family, sin_port, sin_addr) zeroed, then AF_INET and `e` in network
// byte order.
template <typename SockaddrIn>
void ToSockaddr(const LiveEndpoint& e, SockaddrIn& out) {
  static_assert(sizeof(out.sin_port) == 2 && sizeof(out.sin_addr) == 4, "an IPv4 sockaddr_in");
  std::memset(&out, 0, sizeof(out));
  out.sin_family = 2;  // AF_INET
  const uint8_t port[2] = {uint8_t(e.port >> 8), uint8_t(e.port & 0xFF)};
  const uint8_t address[4] = {uint8_t(e.address >> 24), uint8_t((e.address >> 16) & 0xFF),
                              uint8_t((e.address >> 8) & 0xFF), uint8_t(e.address & 0xFF)};
  std::memcpy(&out.sin_port, port, 2);
  std::memcpy(&out.sin_addr, address, 4);
}

// The endpoint a sockaddr_in names (its sin_port and sin_addr read as network byte order).
template <typename SockaddrIn>
LiveEndpoint FromSockaddr(const SockaddrIn& in) {
  static_assert(sizeof(in.sin_port) == 2 && sizeof(in.sin_addr) == 4, "an IPv4 sockaddr_in");
  uint8_t port[2];
  uint8_t address[4];
  std::memcpy(port, &in.sin_port, 2);
  std::memcpy(address, &in.sin_addr, 4);
  LiveEndpoint e;
  e.port = uint16_t((uint16_t(port[0]) << 8) | port[1]);
  e.address = (uint32_t(address[0]) << 24) | (uint32_t(address[1]) << 16) |
              (uint32_t(address[2]) << 8) | uint32_t(address[3]);
  return e;
}

// The send path's local bind (retail proof round 3): while the address hook is set, a socket the
// guest never bound is bound before the OS sees a send through it, so the OS never chooses its local
// address. The SDK asks the address hook (route bind) with kAnyLocal and binds to the endpoint the
// hook answers. True when a send the hook answered (kUse) goes through a socket not yet bound.
inline constexpr LiveEndpoint kAnyLocal{0, 0};
constexpr bool BindBeforeSend(bool send_answered, bool socket_bound) {
  return send_answered && !socket_bound;
}

}  // namespace live
}  // namespace rex::kernel::xam
