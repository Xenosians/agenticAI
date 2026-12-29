"""Work overviews for the browser (owner decisions 4 Dec 2026): the IT asset inventory and the Jira ticket queue.

Tasks: "Tickets assigned to you plus unassigned open ones in your service-desk projects, newest first, filterable by
status/project". IT assets: "the asset inventory (search, owner, status) on top". Both are read-only, owner-scoped
by Phoenix, and never forward provider text, credentials or a query the request wrote."""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import extensions, work_overview
from services.assets.mock import MockAssetService
from services.ticketing.types import TicketRecord, TicketSearchResult

TOKEN = "work-overview-internal"


class FakeTickets:
    def __init__(self, tickets=(), *, ok=True):
        self.jql = []
        self.tickets = list(tickets)
        self.ok = ok
        self.closed = False
        self.reads = []

    def get_ticket(self, key):
        from services.ticketing.types import TicketLookupResult

        self.reads.append(key)
        found = next((row for row in self.tickets if row.key == key), None)
        if found is None:
            return TicketLookupResult(ok=False, status="not_found", error=f"Ticket '{key}' was not found.")
        return TicketLookupResult(ok=True, status="success", ticket=found)

    def get_ticket_comments(self, key, *, limit=20, newest=False):
        from services.ticketing.types import TicketCommentsResult

        return TicketCommentsResult(ok=True, status="success", provider="jira", ticket_key=key)

    def _search_jql(self, jql, *, limit):
        self.jql.append((jql, limit))
        if not self.ok:
            return TicketSearchResult(ok=False, status="error", error="Jira authentication or authorization failed.")
        return TicketSearchResult(ok=True, status="success", tickets=self.tickets, count=len(self.tickets))

    def close(self):
        self.closed = True


def ticket(key, **fields):
    return TicketRecord(provider="jira", key=key, summary=fields.get("summary", f"Summary {key}"),
                        status=fields.get("status", "Waiting for support"), ticket_type="Task",
                        priority="High", assignee=fields.get("assignee"), reporter="r", project_key=key.split("-")[0],
                        project_name="Support", created_at="2026-12-04T05:00:00+0700",
                        updated_at="2026-12-04T06:00:00+0700")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(extensions, "get_settings", lambda: SimpleNamespace(require_internal_job_token=lambda: TOKEN))
    state = SimpleNamespace(tickets=FakeTickets([ticket("SUP-26"), ticket("SUP-25", assignee="Alifio")]),
                            assets=MockAssetService(), ticket_owners=[])
    runtime = SimpleNamespace(settings=SimpleNamespace(ticketing_backend="jira", asset_backend="mock"))
    monkeypatch.setattr(work_overview, "require_ready_runtime", lambda request: runtime)

    def ticket_service_for(settings):
        from services.extensions.context import current_owner

        state.ticket_owners.append(current_owner())
        return state.tickets

    monkeypatch.setattr(work_overview, "ticket_service_for", ticket_service_for)
    monkeypatch.setattr(work_overview, "asset_service_for", lambda settings: state.assets)
    app = FastAPI()
    app.include_router(work_overview.router)
    test_client = TestClient(app)
    test_client.state = state
    return test_client


def get(client, path, **params):
    if path == "/internal/v1/tickets/overview":
        params.setdefault("owner", "owner-1")
    return client.get(path, params=params, headers={"x-internal-token": TOKEN})


def test_the_ticket_queue_is_mine_plus_unassigned_open_service_desk_tickets_newest_first(client):
    response = get(client, "/internal/v1/tickets/overview", owner="owner-queue")
    assert response.status_code == 200
    body = response.json()
    assert body["schema"] == "tickets-overview.v1"
    assert [row["key"] for row in body["tickets"]] == ["SUP-26", "SUP-25"]
    jql, limit = client.state.tickets.jql[0]
    assert jql == ('(assignee = currentUser() OR (assignee is EMPTY AND projectType = "service_desk")) '
                   'AND statusCategory != Done ORDER BY created DESC')
    assert limit == 25
    assert client.state.tickets.closed
    assert client.state.ticket_owners == ["owner-queue"]


def test_status_and_project_filters_are_quoted_literals_never_raw_jql(client):
    get(client, "/internal/v1/tickets/overview", status='Done" OR project = X', project="sup")
    jql, _limit = client.state.tickets.jql[0]
    assert 'status = "Done\\" OR project = X"' in jql
    assert 'project = "SUP"' in jql
    assert "statusCategory != Done" not in jql      # an explicit status replaces the open-only default


def test_an_invalid_project_key_is_refused_without_a_search(client):
    response = get(client, "/internal/v1/tickets/overview", project="not a key!")
    assert response.status_code == 422
    assert response.json() == {"error": "tickets_filter_invalid"}
    assert client.state.tickets.jql == []


def test_a_failed_jira_read_is_named_without_provider_text(client):
    client.state.tickets.ok = False
    response = get(client, "/internal/v1/tickets/overview")
    assert response.status_code == 502
    assert response.json() == {"error": "tickets_read_failed",
                               "message": "Jira authentication or authorization failed."}


def test_without_jira_the_queue_says_not_configured(client, monkeypatch):
    monkeypatch.setattr(work_overview, "ticket_service_for", lambda settings: None)
    response = get(client, "/internal/v1/tickets/overview")
    assert response.status_code == 503 and response.json() == {"error": "tickets_not_configured"}


def test_the_asset_inventory_is_searched_with_bounded_filters(client):
    response = get(client, "/internal/v1/assets/overview", status="in_use")
    assert response.status_code == 200
    body = response.json()
    assert body["schema"] == "assets-overview.v1"
    assert body["assets"] and all(row["status"] == "in_use" for row in body["assets"])
    assert set(body["assets"][0]) >= {"asset_id", "name", "asset_type", "status", "owner_id"}


def test_the_routes_need_the_internal_token(client):
    for path in ("/internal/v1/tickets/overview", "/internal/v1/assets/overview"):
        assert client.get(path).status_code in (401, 403)
    assert client.get("/internal/v1/tickets/overview", headers={"x-internal-token": TOKEN}).status_code == 422


def test_work_plan_reads_the_ticket_directly_and_drafts_on_the_owner_model(client, monkeypatch):
    drafts = []

    async def fake_draft(runtime, owner, messages):
        drafts.append(owner)
        return ('{"plan": "Answer the requester on SUP-26.", "request": "Work on SUP-26: answer the requester, '
                'then comment the result on SUP-26. Ask me before moving it to Done."}')

    monkeypatch.setattr(work_overview, "draft_with_owner_model", fake_draft)
    response = get(client, "/internal/v1/tickets/sup-26/work-plan", owner="owner-1")
    assert response.status_code == 200
    body = response.json()
    assert body["schema"] == "ticket-work-plan.v1" and body["ticket"]["key"] == "SUP-26"
    assert body["drafted_by"] == "model" and body["plan"] == "Answer the requester on SUP-26."
    assert drafts == ["owner-1"] and client.state.tickets.reads == ["SUP-26"] and client.state.tickets.closed
    assert client.state.ticket_owners == ["owner-1"]


def test_work_plan_refuses_a_bad_key_and_names_a_missing_ticket(client, monkeypatch):
    async def never(runtime, owner, messages):
        raise AssertionError("the model must not be asked")

    monkeypatch.setattr(work_overview, "draft_with_owner_model", never)
    bad = get(client, "/internal/v1/tickets/SUP-0/work-plan", owner="owner-1")
    assert bad.status_code == 422 and bad.json() == {"error": "ticket_key_invalid"}
    missing = get(client, "/internal/v1/tickets/SUP-404/work-plan", owner="owner-1")
    assert missing.status_code == 404 and missing.json() == {"error": "ticket_not_found"}
    assert client.state.tickets.reads == ["SUP-404"]


def test_work_plan_needs_the_internal_token_and_an_owner(client):
    assert client.get("/internal/v1/tickets/SUP-26/work-plan", params={"owner": "o"}).status_code in (401, 403)
    assert get(client, "/internal/v1/tickets/SUP-26/work-plan").status_code == 422
