"""Generated values on an approval (owner decisions 4 and 5 Dec 2026, empty values slice 2).

"Required value: Janus asks and offers 'fill it in for me'. If you say yes, it generates the value ... and marks it
'generated' in the approval card. What to act on (which user, VM or node) is never made up." The approval card is
where the owner says yes: every derived value Janus composed (not found in the owner's own words) is listed as
generated, so it is reviewed before anything runs. Grounded values (targets) are never marked: they come only from
the owner or a live lookup and are checked elsewhere.
"""
from subagents.core.tooling.generated_values import generated_arguments


TOOL = {
    "required_arguments": ["project_key", "summary"],
    "grounded_arguments": ["project_key", "ticket_type"],
    "derived_arguments": ["summary"],
    "parameters": {"project_key": {"type": "str"}, "summary": {"type": "str"}, "ticket_type": {"type": "str"}},
}


def test_a_summary_janus_composed_is_generated():
    assert generated_arguments(TOOL, {"project_key": "SUP", "summary": "Printer on floor 2 is offline"},
                               "open a ticket in SUP, the printer upstairs stopped working") == ["summary"]


def test_a_summary_the_owner_wrote_is_not_generated_even_with_other_case_or_spacing():
    request = 'Create a Jira ticket in project SUP with summary "Janus end-to-end test (safe to close)".'
    assert generated_arguments(TOOL, {"project_key": "SUP", "summary": "janus  end-to-end test (safe to close)"},
                               request) == []


def test_a_summary_quoted_with_curly_quotes_is_the_owners_own():
    request = "Create a ticket in SUP: \u201cVPN drops every hour\u201d"
    assert generated_arguments(TOOL, {"project_key": "SUP", "summary": "VPN drops every hour"}, request) == []


def test_targets_are_never_marked_generated():
    # Even a project key the request does not contain is not "generated": grounding refuses it elsewhere.
    assert generated_arguments(TOOL, {"project_key": "OPS", "summary": "x y z"}, "nothing matches") == ["summary"]


def test_empty_or_non_text_values_are_not_listed():
    tool = {**TOOL, "derived_arguments": ["summary", "cores"],
            "parameters": {**TOOL["parameters"], "cores": {"type": "int"}}}
    assert generated_arguments(tool, {"project_key": "SUP", "summary": "", "cores": 4}, "make it fast") == ["cores"]
    assert generated_arguments(tool, {"project_key": "SUP", "cores": 4}, "use 4 cores") == []


def test_a_number_the_owner_said_is_not_generated_but_a_different_one_is():
    tool = {"required_arguments": ["cores"], "grounded_arguments": [], "derived_arguments": ["cores"],
            "parameters": {"cores": {"type": "int"}}}
    assert generated_arguments(tool, {"cores": 4}, "give it 4 cores") == []
    assert generated_arguments(tool, {"cores": 8}, "give it 4 cores") == ["cores"]
    assert generated_arguments(tool, {"cores": 4}, "give it 14 cores") == ["cores"]


def test_a_tool_without_derived_arguments_lists_nothing():
    assert generated_arguments({"parameters": {"a": {}}}, {"a": "b"}, "x") == []


def test_the_order_follows_the_catalog_and_is_stable():
    tool = {"required_arguments": ["name", "summary"], "grounded_arguments": [],
            "derived_arguments": ["summary", "name"], "parameters": {"name": {}, "summary": {}}}
    assert generated_arguments(tool, {"name": "lab-1", "summary": "s t"}, "please") == ["summary", "name"]


RUN = {
    "required_arguments": ["program"],
    "grounded_arguments": ["program"],
    "derived_arguments": ["args", "stdin"],
    "parameters": {"program": {"type": "str"}, "args": {"type": "list[str]"}, "stdin": {"type": "str"}},
}


def test_a_list_of_arguments_janus_composed_is_generated():
    """The CLI agent's cli_run (6 Dec 2026): arguments Janus wrote stay flagged for the owner's review."""
    assert generated_arguments(RUN, {"program": "ffmpeg", "args": ["-i", "a.mp4", "-c:v", "libvpx", "b.webm"]},
                               "convert a.mp4 to webm with ffmpeg") == ["args"]


def test_a_list_whose_every_item_the_owner_wrote_is_not_generated():
    """Every list value used to count as generated, even "-u +%F" typed by the owner, which flags exact commands
    the owner wrote as if Janus made them up. An empty list is empty, like an empty string."""
    assert generated_arguments(RUN, {"program": "date", "args": ["-u", "+%F"]}, "Run date -u +%F") == []
    assert generated_arguments(RUN, {"program": "date", "args": []}, "Run date") == []
