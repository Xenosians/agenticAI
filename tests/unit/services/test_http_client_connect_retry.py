"""A connection that could not be made is attempted once more, for every project HTTP client (live, 16 Dec 2026).

WSL name resolution stalls at times on the live machine: `ConnectError <- gaierror [Errno -3] Temporary failure in
name resolution` after up to 10 s, while the next lookup answers in 0.03 s (per-process sampling: 1-3 failed of
about 650 lookups in 4 minutes). One stalled lookup failed a Jira read and with it the trusted ticket_create policy
and a label-intake pass.

The project clients (`services/lua_adapters/http_clients.py`) now attempt the TCP connection once more after a
failure to connect (httpcore's connection retry). A request that never reached a server was never sent, so this is
safe for every method, including a POST; nothing is retried once a connection exists (a read timeout, a reset, an
error status). A caller that brings its own transport keeps it unchanged.
"""
import httpcore
import httpx
import pytest

from services.lua_adapters import http_clients


class FlakyBackend(httpcore.NetworkBackend):
    """Fails the first N TCP connections, then hands out a stream that answers one HTTP/1.1 response."""

    def __init__(self, failures, exc=httpcore.ConnectError):
        self.failures, self.exc, self.connects = failures, exc, 0

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self.connects += 1
        if self.connects <= self.failures:
            raise self.exc("[Errno -3] Temporary failure in name resolution")
        return httpcore._backends.mock.MockStream(
            [b"HTTP/1.1 200 OK\r\n", b"Content-Type: application/json\r\n", b"Content-Length: 2\r\n\r\n", b"{}"])

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise AssertionError("not used")

    def sleep(self, seconds):
        pass


def client_with(backend, **kwargs):
    client = http_clients.client(**kwargs)
    pool = client._transport._pool
    pool._network_backend = backend
    return client


@pytest.fixture(autouse=True)
def quiet_lua(monkeypatch):
    monkeypatch.setattr(http_clients, "inspect_data", lambda *args, **kwargs: None)


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_one_failed_connection_is_attempted_again_for_any_method(method):
    backend = FlakyBackend(failures=1)
    with client_with(backend, base_url="http://provider.example.test") as client:
        response = client.request(method, "/x")
    assert response.status_code == 200 and backend.connects == 2


def test_two_failed_connections_in_a_row_still_fail():
    backend = FlakyBackend(failures=2)
    with client_with(backend, base_url="http://provider.example.test") as client:
        with pytest.raises(httpx.ConnectError):
            client.get("/x")
    assert backend.connects == 2


def test_a_connection_not_made_in_time_is_attempted_again_too():
    backend = FlakyBackend(failures=1, exc=httpcore.ConnectTimeout)
    with client_with(backend, base_url="http://provider.example.test") as client:
        assert client.get("/x").status_code == 200
    assert backend.connects == 2


def test_a_callers_own_transport_is_kept_as_given():
    transport = httpx.MockTransport(lambda request: httpx.Response(204))
    with http_clients.client(transport=transport) as client:
        assert client._transport is transport


def test_a_client_class_without_a_transport_pool_is_returned_untouched(monkeypatch):
    """A stand-in client (tests replace httpx.AsyncClient) has no pool to adjust; it is returned as built."""

    class Bare:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(httpx, "AsyncClient", Bare)
    built = http_clients.async_client(timeout=1)
    assert isinstance(built, Bare) and built.kwargs["timeout"] == 1


def test_the_async_client_attempts_a_failed_connection_again_too():
    client = http_clients.async_client()
    try:
        assert client._transport._pool._retries == 1
    finally:
        import asyncio

        asyncio.run(client.aclose())


def test_an_account_links_checked_transport_attempts_a_failed_connection_again_too():
    from services.extensions.link_addresses import link_transport

    transport = link_transport(verify=True)
    try:
        assert transport._pool._retries == 1
    finally:
        transport.close()
