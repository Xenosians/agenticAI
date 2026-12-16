"""An account's own link never reaches this machine or a cloud metadata service (SSRF, security review 15 Dec 2026).

The link URL is checked when it is saved (HTTPS origin, no loopback alias), but a host name can resolve, or be
rebound later, to loopback, link-local (169.254.169.254 metadata) or an unspecified address, and IP spellings such as
`127.1` or `[::ffff:127.0.0.1]` slipped past the string check. `LinkAddressBackend` resolves the host itself when a
connection opens, refuses it unless every address is allowed, and connects to exactly the address it checked.

Allowed: public, private and tailnet (100.64.0.0/10) addresses: a user's Proxmox is typically on a LAN or tailnet
(the one live account link resolves into the tailnet range). Refused: loopback, link-local, unspecified, multicast.
"""
import socket

import httpcore
import pytest

from services.extensions.link_addresses import LinkAddressBackend, LinkAddressRefused, link_address_allowed
from services.extensions.links import LinkError, _https_origin


@pytest.mark.parametrize("address", ["127.0.0.1", "127.1.2.3", "::1", "::ffff:127.0.0.1", "169.254.169.254",
                                     "fe80::1", "0.0.0.0", "::", "224.0.0.1"])
def test_this_machine_and_metadata_addresses_are_refused(address):
    assert link_address_allowed(address) is False


@pytest.mark.parametrize("address", ["93.184.216.34", "10.0.0.5", "192.168.1.20", "172.16.4.4", "100.101.102.103",
                                     "fd7a:115c:a1e0::1", "2606:4700::1111"])
def test_public_private_and_tailnet_addresses_are_allowed(address):
    assert link_address_allowed(address) is True


@pytest.mark.parametrize("url", ["https://127.1", "https://2130706433", "https://[::ffff:127.0.0.1]",
                                 "https://169.254.169.254", "https://[fe80::1]", "https://0.0.0.0",
                                 "https://localhost.", "https://LOCALHOST"])
def test_ip_spellings_of_this_machine_are_refused_when_the_link_is_saved(url):
    with pytest.raises(LinkError) as refused:
        _https_origin(url)
    assert refused.value.code == "link_url_invalid"


class Backend:
    def __init__(self):
        self.connected = []

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self.connected.append((host, port))
        return "stream"


def backend_resolving(monkeypatch, *addresses):
    inner = Backend()
    infos = [(socket.AF_INET6 if ":" in a else socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, 443)) for a in addresses]
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, port, **kwargs: infos)
    return LinkAddressBackend(inner), inner


def test_a_name_that_resolves_to_this_machine_is_refused_before_any_connection(monkeypatch):
    backend, inner = backend_resolving(monkeypatch, "127.0.0.1")
    with pytest.raises(LinkAddressRefused):
        backend.connect_tcp("pve.example.test", 443)
    assert inner.connected == []


def test_one_bad_address_among_good_ones_refuses_the_name(monkeypatch):
    backend, inner = backend_resolving(monkeypatch, "100.101.102.103", "169.254.169.254")
    with pytest.raises(LinkAddressRefused):
        backend.connect_tcp("pve.example.test", 8006)
    assert inner.connected == []


def test_an_allowed_name_connects_to_exactly_the_address_that_was_checked(monkeypatch):
    backend, inner = backend_resolving(monkeypatch, "100.101.102.103")
    assert backend.connect_tcp("pve.example.test", 8006) == "stream"
    assert inner.connected == [("100.101.102.103", 8006)]


def test_a_name_that_does_not_resolve_is_a_connect_error(monkeypatch):
    def fail(host, port, **kwargs):
        raise socket.gaierror("no such host")

    monkeypatch.setattr(socket, "getaddrinfo", fail)
    with pytest.raises(httpcore.ConnectError):
        LinkAddressBackend(Backend()).connect_tcp("nowhere.example.test", 443)


def test_owner_link_clients_use_the_checked_backend():
    """Both owner-link providers build their HTTP client with the checked transport; the machine's own does not."""
    from services.extensions.link_addresses import link_transport
    from services.proxmox import ProxmoxConfig, ProxmoxService

    transport = link_transport(verify=True)
    assert isinstance(transport._pool._network_backend, LinkAddressBackend)

    def backend(service):
        return service.client._transport._pool._network_backend

    config = dict(base_url="https://pve.example.test:8006", token_id="janus@pve!reader", token_secret="x")
    linked = ProxmoxService(ProxmoxConfig(**config, checked_addresses=True))
    machine = ProxmoxService(ProxmoxConfig(**config))
    try:
        assert isinstance(backend(linked), LinkAddressBackend)
        assert not isinstance(backend(machine), LinkAddressBackend)
    finally:
        linked.close()
        machine.close()


def test_an_accounts_jira_link_is_built_with_the_checked_transport(monkeypatch):
    import services.ticketing.factory as factory
    from config import Settings

    monkeypatch.setattr(factory, "_owner_jira_link", lambda: {
        "base_url": "https://alice.atlassian.net", "email": "alice@example.test", "api_token": "t"})
    service = factory.build_ticket_service(Settings(_env_file=None, ticketing_backend="jira"))
    try:
        assert isinstance(service.client._transport._pool._network_backend, LinkAddressBackend)
    finally:
        service.close()
