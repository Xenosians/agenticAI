"""Human context: a Proxmox guest named the way people name it is found in live inventory.

Owner decision, 26 November 2026 (direction note): "Look it up in live inventory: one clear match is
proposed with its real ID and name for your approval; several matches, you pick from a short list; none,
it says so". The identity comes from Proxmox's own listing, never from a model; the request text the
gateway grounds against gains a trusted line naming the exact guest, so every later check (binding,
SemanticGuard, ToolGateway, the policy freeze, approval and the typed name for a destructive change) runs
unchanged on real values.
"""
from __future__ import annotations

import pytest

from subagents.core.orchestration.target_resolution import (
    GuestRecord,
    ProxmoxInventory,
    match_guests,
    resolution_line,
    resolve_proxmox_target,
)

GUESTS = (
    GuestRecord(vmid=990, node="fixture-node", type="lxc", name="janus-lab-fixture", status="stopped", tags=("janus",)),
    GuestRecord(vmid=991, node="fixture-node", type="lxc", name="janus-trainer-fixture", status="running",
                tags=("janus", "trainer")),
    GuestRecord(vmid=992, node="fixture-node", type="lxc", name="janus-control-fixture", status="running", tags=()),
    GuestRecord(vmid=100, node="fixture-node", type="lxc", name="matrix-11200648", status="stopped", tags=()),
    GuestRecord(vmid=120, node="blackhawk", type="qemu", name="db-postgres", status="running",
                tags=("db-postgresql",)),
)


@pytest.mark.parametrize("request_text,expected", [
    # The exact name, in any case, anywhere in the sentence.
    ("restart janus-lab-fixture please", [990]),
    ("Restart JANUS-LAB-FIXTURE", [990]),
    # The name's distinctive words, as people say them.
    ("start the lab container", [990]),
    ("is the trainer up?", [991]),
    ("shut down the control plane box", [992]),
    ("check the postgres database vm", [120]),
    # A VMID alone is enough; the node comes from inventory.
    ("delete guest 100", [100]),
    ("reboot 991", [991]),
])
def test_one_clear_match_is_found_from_how_people_say_it(request_text, expected):
    assert [guest.vmid for guest in match_guests(request_text, GUESTS)] == expected


def test_words_shared_by_several_guests_give_every_candidate():
    # "janus" names three guests: the owner picks; nothing is chosen for them.
    assert sorted(guest.vmid for guest in match_guests("restart the janus container", GUESTS)) == [990, 991, 992]


def test_nothing_is_matched_from_generic_words_or_from_nothing():
    for text in ("restart the container", "restart it", "start the vm on the node", "show me everything",
                 "reboot guest 4242", ""):
        assert match_guests(text, GUESTS) == [], text


def test_a_number_inside_another_word_or_value_is_not_a_vmid():
    # "1024 MiB", "v100", "port 9910" and "10.0.0.100" do not name guest 100 or 991.
    for text in ("give it 1024 MiB", "the v100 card", "port 9910 is open", "ping 10.0.0.100"):
        assert match_guests(text, GUESTS) == [], text


def test_the_resolution_line_names_the_exact_guest_for_the_gateway():
    guest = GUESTS[0]
    line = resolution_line(guest)
    # Literal values the gateway can ground: the node and the VMID as Proxmox lists them.
    assert "fixture-node" in line and "990" in line and "janus-lab-fixture" in line
    assert line.startswith("[Janus resolved from live Proxmox inventory]")


class Inventory:
    def __init__(self, guests=GUESTS, fail=None):
        self.guests, self.fail, self.calls = guests, fail, 0

    def __call__(self):
        self.calls += 1
        if self.fail is not None:
            raise self.fail
        return self.guests


GUEST_TOOL = {"grounded_arguments": ["node", "vmid"], "required_arguments": ["node", "vmid"]}


def test_a_missing_guest_identity_with_one_match_becomes_the_exact_target():
    inventory = Inventory()
    outcome = resolve_proxmox_target(
        "please restart the lab container", tool=GUEST_TOOL, missing=["node", "vmid"], inventory=inventory)
    assert outcome.status == "resolved"
    assert outcome.guest == GUESTS[0]
    assert outcome.arguments == {"node": ["fixture-node"], "vmid": ["990"]}
    assert inventory.calls == 1


def test_several_matches_ask_with_a_short_list_and_choose_nothing():
    outcome = resolve_proxmox_target(
        "restart the janus container", tool=GUEST_TOOL, missing=["node", "vmid"], inventory=Inventory())
    assert outcome.status == "ambiguous"
    assert outcome.arguments == {}
    text = outcome.question
    for name, vmid in (("janus-lab-fixture", 990), ("janus-trainer-fixture", 991), ("janus-control-fixture", 992)):
        assert name in text and str(vmid) in text
    assert "Which one" in text


def test_no_match_says_so_and_lists_what_exists():
    outcome = resolve_proxmox_target(
        "restart the minecraft server", tool=GUEST_TOOL, missing=["node", "vmid"], inventory=Inventory())
    assert outcome.status == "not_found"
    assert outcome.arguments == {}
    assert "No Proxmox guest" in outcome.question
    assert "janus-lab-fixture" in outcome.question


def test_a_long_candidate_list_is_cut_short():
    many = tuple(GuestRecord(vmid=200 + index, node="fixture-node", type="lxc", name=f"web-{index}",
                             status="running", tags=()) for index in range(30))
    outcome = resolve_proxmox_target(
        "restart the web container", tool=GUEST_TOOL, missing=["node", "vmid"], inventory=Inventory(many))
    assert outcome.status == "ambiguous"
    assert outcome.question.count("\n- ") <= 8
    assert "22 more" in outcome.question


def test_only_the_guest_identity_is_ever_resolved():
    # A snapshot name, a size, a template or a storage is never looked up: those stay the user's words.
    snapshot_tool = {"grounded_arguments": ["node", "vmid"], "required_arguments": ["node", "vmid", "snapshot"]}
    outcome = resolve_proxmox_target("roll back the lab container", tool=snapshot_tool,
                                     missing=["snapshot"], inventory=Inventory())
    assert outcome is None
    template_tool = {"grounded_arguments": ["node", "template", "vmid"], "required_arguments": ["node", "template"]}
    assert resolve_proxmox_target("create a lab container", tool=template_tool,
                                  missing=["template"], inventory=Inventory()) is None
    # A creation's node is looked up (context bridging, 1 Dec 2026); its template never is.
    outcome = resolve_proxmox_target("create a lab container", tool=template_tool,
                                     missing=["node", "template"], inventory=Inventory())
    assert outcome.status == "ambiguous" and outcome.arguments == {}


def test_a_node_only_tool_resolves_the_one_node_named():
    node_tool = {"grounded_arguments": ["node"], "required_arguments": ["node"]}
    outcome = resolve_proxmox_target("how loaded is the fixture-node node", tool=node_tool, missing=["node"],
                                     inventory=Inventory())
    assert outcome.status == "resolved" and outcome.arguments == {"node": ["fixture-node"]}
    # One node in the whole cluster: \"the node\" can only mean it.
    single = tuple(guest for guest in GUESTS if guest.node == "fixture-node")
    outcome = resolve_proxmox_target("how loaded is the node", tool=node_tool, missing=["node"],
                                     inventory=Inventory(single))
    assert outcome.status == "resolved" and outcome.arguments == {"node": ["fixture-node"]}
    # Two nodes, none named: ask.
    outcome = resolve_proxmox_target("how loaded is the node", tool=node_tool, missing=["node"],
                                     inventory=Inventory())
    assert outcome.status == "ambiguous" and "blackhawk" in outcome.question


def test_values_the_request_already_bound_narrow_the_match_and_are_never_replaced():
    # "restart 991" binds the VMID literally; inventory only adds the node it lives on.
    outcome = resolve_proxmox_target("restart 991", tool=GUEST_TOOL, missing=["node"], inventory=Inventory(),
                                     bound={"vmid": ["991"]})
    assert outcome.status == "resolved" and outcome.arguments == {"node": ["fixture-node"]}
    # A bound VMID that contradicts the guest named in the same request is never silently preferred: ask.
    outcome = resolve_proxmox_target("restart janus-lab-fixture, VMID 100", tool=GUEST_TOOL, missing=["node"],
                                     inventory=Inventory(), bound={"vmid": ["100"]})
    assert outcome.status == "ambiguous" and outcome.arguments == {}
    assert "janus-lab-fixture" in outcome.question and "matrix-11200648" in outcome.question
    # A name and a VMID that agree resolve.
    outcome = resolve_proxmox_target("restart 991 (janus-trainer-fixture)", tool=GUEST_TOOL, missing=["node"],
                                     inventory=Inventory(), bound={"vmid": ["991"]})
    assert outcome.status == "resolved" and outcome.guest.vmid == 991
    # A bound VMID no guest has is not found, whatever else the request says.
    outcome = resolve_proxmox_target("restart the lab container 4242", tool=GUEST_TOOL, missing=["node"],
                                     inventory=Inventory(), bound={"vmid": ["4242"]})
    assert outcome.status == "not_found" and outcome.arguments == {}
    # A bound node keeps the search on that node.
    outcome = resolve_proxmox_target("restart janus-control-fixture on fixture-node", tool=GUEST_TOOL, missing=["vmid"],
                                     inventory=Inventory(), bound={"node": ["fixture-node"]})
    assert outcome.status == "resolved" and outcome.arguments == {"vmid": ["992"]}


def test_a_value_bound_to_the_wrong_argument_is_read_as_the_users_description():
    # A model that copies "lab" into vmid or node did not name a VMID or a node: the words describe the guest.
    outcome = resolve_proxmox_target("restart the lab container", tool=GUEST_TOOL, missing=["node"],
                                     inventory=Inventory(), bound={"vmid": ["lab"]})
    assert outcome.status == "resolved"
    assert outcome.arguments == {"node": ["fixture-node"], "vmid": ["990"]}
    outcome = resolve_proxmox_target("restart janus-lab-fixture", tool=GUEST_TOOL, missing=["vmid"],
                                     inventory=Inventory(), bound={"node": ["janus-lab-fixture"]})
    assert outcome.status == "resolved"
    assert outcome.arguments == {"node": ["fixture-node"], "vmid": ["990"]}


def test_a_value_the_user_excluded_is_never_chosen():
    outcome = resolve_proxmox_target("restart the janus containers but not 990", tool=GUEST_TOOL,
                                     missing=["node", "vmid"], inventory=Inventory(),
                                     forbidden={"vmid": ["990"]})
    assert outcome.status == "ambiguous"
    assert "janus-lab-fixture" not in outcome.question
    outcome = resolve_proxmox_target("restart janus-lab-fixture, never 990", tool=GUEST_TOOL, missing=["node", "vmid"],
                                     inventory=Inventory(), forbidden={"vmid": ["990"]})
    # The guest named is the one the owner excluded: say exactly that, propose nothing.
    assert outcome.status == "not_found" and outcome.arguments == {}
    assert "janus-lab-fixture" in outcome.question and "excluded" in outcome.question


CREATE_TOOL = {"grounded_arguments": ["engine", "node", "version", "vmid"],
               "required_arguments": ["engine", "node", "version"]}
TWO_NODES = ProxmoxInventory(nodes=("blackhawk", "fixture-node"), guests=GUESTS)
ONE_NODE = ProxmoxInventory(nodes=("fixture-node",), guests=tuple(g for g in GUESTS if g.node == "fixture-node"))


def test_node_lookup_never_covers_a_tool_whose_node_goes_with_another_value():
    # A disk is read on the node it belongs to: never looked up here.
    smart = {"grounded_arguments": ["disk", "node"], "required_arguments": ["disk", "node"]}
    assert resolve_proxmox_target("smart for sda", tool=smart, missing=["node"], inventory=Inventory()) is None


# Context bridging (owner, 1 December 2026; fix (c) of the 26 Nov log analysis): where something new goes is
# looked up in the real node list too, and only there. A creation's other values stay the owner's.
@pytest.mark.parametrize("request_text", [
    "postgresql for fixture node with 17-alpine",
    "create a database on Fixture-Node",
    "create a database on FIXTURE-NODE",
    "create a database on fixture_node please",
])
def test_a_creation_node_written_with_other_spacing_or_case_is_the_real_node(request_text):
    outcome = resolve_proxmox_target(request_text, tool=CREATE_TOOL, missing=["node"],
                                     inventory=Inventory(TWO_NODES))
    assert outcome.status == "resolved" and outcome.arguments == {"node": ["fixture-node"]}
    assert outcome.grounding_line == "[Janus resolved from live Proxmox inventory] the node meant is fixture-node."


def test_a_creation_on_a_one_node_cluster_goes_on_that_node_and_says_so():
    outcome = resolve_proxmox_target("create postgre database for me", tool=CREATE_TOOL,
                                     missing=["node", "version"], inventory=Inventory(ONE_NODE))
    assert outcome.status == "resolved" and outcome.arguments == {"node": ["fixture-node"]}
    assert "one node, fixture-node" in outcome.note


def test_a_creation_with_several_nodes_and_none_named_asks_and_chooses_nothing():
    outcome = resolve_proxmox_target("create a postgres database like the db-postgres vm", tool=CREATE_TOOL,
                                     missing=["node"], inventory=Inventory(TWO_NODES))
    # A guest the request mentions does not say where something new goes.
    assert outcome.status == "ambiguous" and outcome.arguments == {}
    assert "blackhawk" in outcome.question and "fixture-node" in outcome.question


def test_a_creation_node_the_owner_excluded_is_never_chosen():
    outcome = resolve_proxmox_target("create a database, but not on fixture-node", tool=CREATE_TOOL,
                                     missing=["node"], inventory=Inventory(TWO_NODES),
                                     forbidden={"node": ["fixture-node"]})
    assert outcome.status == "resolved" and outcome.arguments == {"node": ["blackhawk"]}
    outcome = resolve_proxmox_target("create a database on fixture node, not fixture-node", tool=CREATE_TOOL,
                                     missing=["node"], inventory=Inventory(ONE_NODE),
                                     forbidden={"node": ["fixture-node"]})
    assert outcome.status == "not_found" and outcome.arguments == {}


@pytest.mark.parametrize("request_text", [
    "create a database on local-fixture-node",     # part of a longer name (a storage, a guest)
    "create a database on fixture-node2",
    "create a database on the bird",
])
def test_a_node_name_inside_another_name_or_a_fragment_of_one_is_not_that_node(request_text):
    outcome = resolve_proxmox_target(request_text, tool=CREATE_TOOL, missing=["node"],
                                     inventory=Inventory(TWO_NODES))
    assert outcome.status == "ambiguous" and outcome.arguments == {}


def test_a_node_scoped_read_also_finds_a_node_written_with_a_space():
    node_tool = {"grounded_arguments": ["node"], "required_arguments": ["node"]}
    outcome = resolve_proxmox_target("how loaded is black hawk", tool=node_tool, missing=["node"],
                                     inventory=Inventory(TWO_NODES))
    assert outcome.status == "resolved" and outcome.arguments == {"node": ["blackhawk"]}


def test_a_creation_whose_other_values_are_missing_is_still_resolvable():
    from subagents.core.orchestration.target_resolution import resolvable

    assert resolvable(CREATE_TOOL, ["node", "engine", "version"])
    assert not resolvable(CREATE_TOOL, ["engine", "version"])


def test_an_unreadable_inventory_never_guesses():
    outcome = resolve_proxmox_target("restart the lab container", tool=GUEST_TOOL, missing=["node", "vmid"],
                                     inventory=Inventory(fail=RuntimeError("Proxmox returned an invalid answer.")))
    assert outcome.status == "unavailable"
    assert outcome.arguments == {}
    assert "could not read" in outcome.question
