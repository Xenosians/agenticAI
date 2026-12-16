"""Where an account's own link may connect: never this machine or a cloud metadata service (SSRF).

A link URL is checked when it is saved, but a host name can resolve, or be rebound later, to loopback, link-local
(169.254.169.254 serves cloud metadata) or an unspecified address. ``LinkAddressBackend`` resolves the host itself
when a connection opens, refuses it unless every address is allowed, and connects to exactly the address it checked,
so no second lookup can change the answer. TLS still verifies the certificate for the URL's host name (or the link's
own TLS server name).

Unlike the crawler (``services/knowledge/address_policy.py``, public addresses only), a link may point at a private
or tailnet address: a user's Proxmox normally lives on a LAN or tailnet. What it may never reach is this machine.
"""
from __future__ import annotations

import ipaddress
import socket

import httpcore
import httpx

from services.lua_adapters.http_clients import CONNECT_RETRIES
from services.transport_tls import configured_context

TAILNET = ipaddress.ip_network("100.64.0.0/10")
THIS_NETWORK = ipaddress.ip_network("0.0.0.0/8")


class LinkAddressRefused(httpcore.ConnectError):
    """The link's host resolved to an address on this machine, link-local, or otherwise unreachable by policy."""


def literal_address(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """The address a host written as an IP literal names, in any spelling the resolver accepts (127.1, 2130706433)."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except (OSError, ValueError):
        return None


def link_address_allowed(address: str) -> bool:
    """Public, private and tailnet addresses; never loopback, link-local, unspecified, multicast or reserved."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif int(ip) < 2 ** 32 and not ip.is_unspecified and not ip.is_loopback:
            return False  # IPv4-compatible (::a.b.c.d): deprecated, never a real server
    if (ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast or ip.is_reserved
            or (isinstance(ip, ipaddress.IPv4Address) and ip in THIS_NETWORK)):
        return False
    return ip.is_global or ip.is_private or (isinstance(ip, ipaddress.IPv4Address) and ip in TAILNET)


class LinkAddressBackend(httpcore.NetworkBackend):
    """Opens TCP connections only to allowed addresses, resolved once and then used."""

    def __init__(self, backend: httpcore.NetworkBackend | None = None):
        self._backend = backend or httpcore.SyncBackend()

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as error:
            raise httpcore.ConnectError(str(error)) from error
        addresses = list(dict.fromkeys(str(info[4][0]) for info in infos))
        if not addresses or not all(link_address_allowed(address) for address in addresses):
            raise LinkAddressRefused("the link's server resolves to an address Janus never connects to")
        return self._backend.connect_tcp(addresses[0], port, timeout=timeout, local_address=local_address,
                                         socket_options=socket_options)

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise LinkAddressRefused("local sockets are not reachable through a link")

    def sleep(self, seconds):
        self._backend.sleep(seconds)


def link_transport(*, verify) -> httpx.HTTPTransport:
    """An httpx transport for an account link: checked addresses, the given TLS trust, never environment proxies.

    ``verify`` is what the provider would have given httpx: True (the deployment's CA bundle when one is set, else
    the system's), False, a CA file path, or an SSL context (a link's own private CA).
    """
    if verify is True:
        context = configured_context() or httpx.create_ssl_context(trust_env=False)
    else:
        context = httpx.create_ssl_context(verify=verify, trust_env=False)
    transport = httpx.HTTPTransport(verify=context, trust_env=False)
    transport._pool = httpcore.ConnectionPool(  # the same pool httpx builds, with the checked network backend
        ssl_context=context, max_connections=100, max_keepalive_connections=20, keepalive_expiry=5.0,
        network_backend=LinkAddressBackend(),
        # One more connection attempt after a failed one (a stalled name lookup); every attempt is checked again.
        retries=CONNECT_RETRIES)
    return transport
