import pytest

from subagents.core.tooling.parser import parse_tool_calls


def test_parse_single_tool_call():
    response = """
    [
        {
            "name": "account_status",
            "arguments": {
                "user_id": "jdoe"
            }
        }
    ]
    """

    calls = parse_tool_calls(response)

    assert calls == [
        {
            "name": "account_status",
            "arguments": {
                "user_id": "jdoe"
            },
        }
    ]


def test_parse_multiple_tool_calls():
    response = """
    [
        {
            "name": "account_status",
            "arguments": {
                "user_id": "jdoe"
            }
        },
        {
            "name": "account_status",
            "arguments": {
                "user_id": "asmith"
            }
        }
    ]
    """

    calls = parse_tool_calls(response)

    assert len(calls) == 2
    assert calls[0]["arguments"]["user_id"] == "jdoe"
    assert calls[1]["arguments"]["user_id"] == "asmith"


def test_invalid_json_raises_error():
    with pytest.raises(ValueError):
        parse_tool_calls(
            "account_status(jdoe)"
        )


def test_one_bare_tool_call_object_is_that_one_call():
    """Live 6-8 Dec 2026: a worker wrote one complete {"name", "arguments"} object without the array around it
    and the step failed ("Worker response must be a JSON array"). Exactly those two keys is one call, nothing
    inferred; the gateway still checks the tool and its arguments."""
    assert parse_tool_calls(
        '{ "name": "network_interface_status", "arguments": { "interface": "lan" } }'
    ) == [{"name": "network_interface_status", "arguments": {"interface": "lan"}}]


def test_any_other_object_is_still_not_a_tool_call():
    # Live shapes that stay refused: routing context echoed back, a call with extra keys, a call without arguments.
    for response in (
        '{"name": "lan", "allowed_arguments": {"interface": ["lan"]}, "allowed_tools": ["network_interface_status"]}',
        '{"name": "identity", "arguments": {}, "allowed_tools": ["network_system_info"]}',
        '{"name": "account_status"}',
        '{"arguments": {"user_id": "jdoe"}}',
    ):
        with pytest.raises(ValueError):
            parse_tool_calls(response)


def test_non_list_response_raises_error():
    with pytest.raises(ValueError):
        parse_tool_calls(
            '"account_status"'
        )


def test_missing_tool_name_raises_error():
    with pytest.raises(ValueError):
        parse_tool_calls(
            '[{"arguments": {"user_id": "jdoe"}}]'
        )


def test_invalid_arguments_raises_error():
    with pytest.raises(ValueError):
        parse_tool_calls(
            '[{"name": "account_status", "arguments": "jdoe"}]'
        )