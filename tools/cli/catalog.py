"""Model-facing catalog of the owner's local CLI agent (owner machine only; services/cli_agent.py).

Three standard MCP capabilities: find an installed program for a job (or a CLI-Hub entry that could be installed),
read a program's own help, and run one program with structured arguments in the sandbox. Every call refuses with
``not_configured`` unless the owner's machine turned the agent on.
"""
from services.cli_agent import TRUSTED_READS, evaluate_run_policy
from tools.cli.presentation import (
    format_cli_lookup_result,
    format_cli_usage_result,
    format_cli_run_approval,
    format_cli_run_result,
)


CLI_TOOLS = {
    "cli_lookup": {
        "description": (
            "Look up which installed command-line program (or CLI-Hub program to install) can do a job."
        ),

        "risk":
            "read",

        "requires_approval":
            False,

        "grounded_arguments":
            [],

        # The job description is composed from the user's need, like a search query.
        "derived_arguments": [
            "need",
        ],

        "parameters": {
            "need": {
                "type":
                    "str",

                "description": (
                    "A few words naming the job the program should do."
                ),
            },
        },

        "result_formatter":
            format_cli_lookup_result,
    },

    "cli_usage": {
        "description": (
            "Show one installed command-line program's own usage help text."
        ),

        "risk":
            "read",

        "requires_approval":
            False,

        "grounded_arguments": [
            "program",
        ],

        "parameters": {
            "program": {
                "type":
                    "str",

                "description": (
                    "Exact program name the user gave or cli_lookup listed."
                ),
            },
        },

        "result_formatter":
            format_cli_usage_result,
    },

    "cli_run": {
        "description": (
            "Run one installed command-line program (jq, bc, sha256sum, date ...) in a sandbox; returns its output."
        ),

        "risk":
            "low",

        "requires_approval":
            True,

        # Trusted code decides per call: a program on the trusted read list runs as a read, anything else
        # waits for the owner's approval; a refused call never reaches an approval card.
        "policy_resolver":
            evaluate_run_policy,

        # The policy above decides per call whether a run is a read: a plan that calls it a read takes "mutation",
        # its only valid effect (subagents/core/orchestration/plan_format.py _per_call_effect).
        "read_decided_per_call":
            True,

        # Selector evidence only, read where a request names a program ("use jq", "with bc"; candidate_selector
        # _named_program): live 6 Dec 2026, "Use jq to ..." named no catalog word and routing fell back. The trusted
        # read list's program names plus common archive and conversion programs; a name here grants nothing, every
        # run is still checked by the policy above.
        "search_terms":
            tuple(sorted(TRUSTED_READS)) + ("gzip", "gunzip", "xz", "bzip2", "zstd", "tar", "zip", "unzip",
                                             "hexdump", "sha512sum", "jo", "yq", "csvlook", "pandoc"),

        "grounded_arguments": [
            "program",
        ],

        # The arguments and input are composed from the request; the sandbox bounds what they can reach.
        "derived_arguments": [
            "args",
            "stdin",
        ],

        "parameters": {
            "program": {
                "type":
                    "str",

                "description": (
                    "Exact program name the user gave or cli_lookup listed."
                ),
            },

            "args": {
                "type":
                    "list[str]",

                "description": (
                    "The program's arguments, one per item."
                ),
            },

            "stdin": {
                "type":
                    "str",

                "description": (
                    "Optional text for the program's standard input."
                ),
            },

            "timeout_seconds": {
                "type":
                    "int",

                "description": (
                    "Optional limit of 1 to 60 seconds."
                ),
            },
        },

        "result_formatter":
            format_cli_run_result,

        "approval_formatter":
            format_cli_run_approval,
    },
}
