"""Internal routes that name an owner check the internal token first.

The convention of api/automation.py: an unauthenticated call is a 401 whatever its parameters, never a 422 that
describes the route's parameters to a caller without the token (15 Dec 2026: three owner routes validated ``owner``
before the token).
"""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import extensions, ticket_queue, work_overview

TOKEN = "owner-routes-internal"
ROUTES = ("/internal/v1/ticket-queue", "/internal/v1/tickets/overview", "/internal/v1/tickets/SUP-26/work-plan")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(extensions, "get_settings", lambda: SimpleNamespace(require_internal_job_token=lambda: TOKEN))
    app = FastAPI()
    app.include_router(ticket_queue.router)
    app.include_router(work_overview.router)
    return TestClient(app)


@pytest.mark.parametrize("path", ROUTES)
def test_without_the_internal_token_an_owner_route_is_a_401_whatever_its_parameters(client, path):
    assert client.get(path).status_code == 401
    assert client.get(path, params={"owner": ""}).status_code == 401
    assert client.get(path, params={"owner": "x" * 500}).status_code == 401
    assert client.get(path, params={"owner": "owner-1"}, headers={"x-internal-token": "wrong"}).status_code == 401


@pytest.mark.parametrize("path", ROUTES)
def test_with_the_token_a_missing_or_oversized_owner_is_refused_before_any_work(client, path):
    headers = {"x-internal-token": TOKEN}
    assert client.get(path, headers=headers).status_code == 422
    assert client.get(path, params={"owner": ""}, headers=headers).status_code == 422
    assert client.get(path, params={"owner": "x" * 201}, headers=headers).status_code == 422
