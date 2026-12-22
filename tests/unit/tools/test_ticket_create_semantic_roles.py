from tools.ticketing.catalog import TICKETING_TOOLS


def test_ticket_create_declares_required_grounded_and_derived_roles():
    tool = TICKETING_TOOLS["ticket_create"]
    assert tool["required_arguments"] == ["project_key", "summary"]
    # The project is the bound scope and an explicit type is a bound value. The description is the user's own words,
    # checked as words by the gateway (quoted, 22 Dec 2026); as a grounded argument the plan never bound it and every
    # description was refused.
    assert tool["grounded_arguments"] == ["project_key", "ticket_type"]
    assert tool["quoted_arguments"] == ["description"]
    assert tool["derived_arguments"] == ["summary"]
    assert set(tool["grounded_arguments"]) & set(tool["derived_arguments"]) == set()
