from services.ticket_queue_commands import parse_ticket_queue_command


def test_exact_chat_commands_switch_the_queue_and_auto_complete():
    assert parse_ticket_queue_command("auto work on") == ("configure", {"enabled": True})
    assert parse_ticket_queue_command("Turn off auto-work") == ("configure", {"enabled": False})
    assert parse_ticket_queue_command("pause ticket queue") == ("configure", {"paused": True})
    assert parse_ticket_queue_command("resume ticket queue") == ("configure", {"paused": False})
    assert parse_ticket_queue_command("auto complete on") == ("configure", {"auto_complete": True})
    assert parse_ticket_queue_command("turn off auto-complete") == ("configure", {"auto_complete": False})
    assert parse_ticket_queue_command("auto work max attempts 4") == ("max_attempts", {"value": 4})
    assert parse_ticket_queue_command("auto work status") == ("status", {})


def test_ticket_commands_name_one_checked_ticket_key():
    assert parse_ticket_queue_command("queue SUP-31") == ("enqueue", {"ticket_key": "SUP-31"})
    assert parse_ticket_queue_command("Add sup-31 to the queue") == ("enqueue", {"ticket_key": "SUP-31"})
    assert parse_ticket_queue_command("retry SUP-31") == ("retry", {"ticket_key": "SUP-31"})
    assert parse_ticket_queue_command("cancel SUP-31 in the queue") == ("cancel", {"ticket_key": "SUP-31"})
    assert parse_ticket_queue_command("mark SUP-31 complete") == ("complete", {"ticket_key": "SUP-31"})


def test_ordinary_messages_are_not_intercepted():
    for text in (
        "",
        "Why is SUP-31 still in the queue?",
        "Can you turn on auto work and then check my tickets?",
        "queue",
        "auto work on please maybe later",
        "queue NOT A KEY",
        "auto work max attempts 9",
        "x" * 200,
    ):
        assert parse_ticket_queue_command(text) is None
