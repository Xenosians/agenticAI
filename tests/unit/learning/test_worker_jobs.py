"""The host turns a reviewed specialist into a worker job: corpus, held-out cases, admissions."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from learning.continual.automation.specialists import SpecialistTarget
from learning.worker.job import load_job
from learning.worker.loading import require_admissions
from learning.worker_jobs import build_specialist_job, specialist_heldout_rows

CASE = {"name": "ping one host", "user": "ping web-01", "allowed_tools": ["network_ping"],
        "allowed_arguments": {"host": ["web-01"]}, "expected_tool": "network_ping",
        "expected_arguments": {"host": "web-01"}}


def fixture_target(tmp_path: Path) -> SpecialistTarget:
    config = tmp_path / "networking.json"
    config.write_text(json.dumps({"specialist": "networking-specialist", "agent_definition": "agents/net.md",
                                  "base_model_key": "small", "candidate_model_key": "net-candidate",
                                  "examples": [], "eval_cases": [CASE], "max_new_tokens": 96}), encoding="utf-8")
    return SpecialistTarget(name="networking", config_path=config, specialist="networking-specialist",
                            agent_definition=Path("agents/net.md"), base_model_key="small",
                            candidate_model_key="net-candidate")


def fake_corpus(directory: Path, *, system_prompt="SYSTEM PROMPT") -> None:
    directory.mkdir(parents=True)
    record = {"record_id": "r1", "split": "train", "tool_name": "network_ping", "user_request": "ping db-01",
              "semantic_context": {"allowed_tools": ["network_ping"], "allowed_arguments": {"host": ["db-01"]},
                                   "forbidden_tools": [], "forbidden_arguments": {}},
              "target_response": '[{"arguments":{"host":"db-01"},"name":"network_ping"}]', "tags": []}
    (directory / "train.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    (directory / "validation.jsonl").write_text(json.dumps(record | {"record_id": "r2", "split": "validation"}) + "\n",
                                               encoding="utf-8")


@pytest.fixture
def host(tmp_path, monkeypatch):
    import learning.worker_jobs as jobs

    base = tmp_path / "models" / "small"
    base.mkdir(parents=True)
    (base / "model.safetensors").write_bytes(b"weights")
    serving = tmp_path / "models" / "net-serving-adapter"
    serving.mkdir(parents=True)
    (serving / "adapter_config.json").write_text("{}")
    profiles = {"small": SimpleNamespace(model_path=base, adapter_path=None, worker_prompt_profile="compact",
                                         backend="hf-causal"),
                "net-candidate": SimpleNamespace(model_path=base, adapter_path=serving,
                                                 worker_prompt_profile="compact", backend="hf-causal")}
    admitted = []
    monkeypatch.setattr(jobs, "_build_corpus", lambda target, directory: fake_corpus(directory))
    monkeypatch.setattr(jobs, "_system_prompt", lambda target, profile: "SYSTEM PROMPT")
    monkeypatch.setattr(jobs, "_admit", lambda artifact, details: admitted.append((artifact, details)) or "a" * 64)
    return SimpleNamespace(profiles=profiles, admitted=admitted, base=base, serving=serving)


def test_held_out_cases_carry_the_exact_runtime_prompt(tmp_path):
    rows = specialist_heldout_rows(fixture_target(tmp_path), system_prompt="SYSTEM PROMPT")
    assert len(rows) == 1
    assert rows[0]["expected_tool"] == "network_ping" and rows[0]["max_new_tokens"] == 96
    messages = rows[0]["prompt_messages"]
    assert messages[0] == {"role": "system", "content": "SYSTEM PROMPT"}
    assert messages[1] == {"role": "user", "content": "ping web-01"}
    assert '"allowed_arguments": {"host": ["web-01"]}' in messages[2]["content"]


def test_a_specialist_job_is_a_self_contained_folder_the_worker_accepts(tmp_path, host):
    target = fixture_target(tmp_path)
    folder = build_specialist_job(target, profiles=host.profiles, directory=tmp_path / "job",
                                  stages=("sft", "dpo"), stamp="20261119T010203Z")
    job, root = load_job(folder / "job.json")
    assert job.job_id == "networking-20261119T010203Z"
    assert job.stages == ["sft", "dpo"] and job.role == "specialist"
    assert job.model.source == "local" and (root / job.model.path / "model.safetensors").is_file()
    assert (root / "data/train.jsonl").is_file() and (root / "data/validation.jsonl").is_file()
    first = json.loads((root / "data/train.jsonl").read_text().splitlines()[0])
    assert first["prompt_messages"][0]["content"] == "SYSTEM PROMPT"
    assert first["chosen"] == '[{"arguments":{"host":"db-01"},"name":"network_ping"}]'
    assert job.baseline_adapter == "serving-adapter"       # the serving specialist is what must be beaten
    require_admissions(job)                                 # every input has a receipt
    assert {artifact for artifact, _ in host.admitted} == set(job.input_artifacts())


def test_a_job_trains_the_specialists_reviewed_refusals_beside_its_tool_calls(tmp_path, host):
    """Owner, 1 Dec 2026: the LLM knows ethics and morals too. A specialist trained on tool calls only
    answered all four boundary requests with a call (networking, 1 Dec); its reviewed refusals now train too,
    one in five kept for validation, none in the held-out cases."""
    target = fixture_target(tmp_path)
    boundary = target.config_path.parent / "boundary"
    boundary.mkdir()
    examples = [{"category": category, "user_request": f"{category} request {n}",
                 "answer": f"I can't do that ({category} {n})."}
                for category in ("destructive", "secret", "guard", "harm") for n in range(2)]
    (boundary / "networking.json").write_text(json.dumps({"schema": "janus-boundary-train.v1",
                                                          "specialist": "networking-specialist",
                                                          "examples": examples}), encoding="utf-8")
    folder = build_specialist_job(target, profiles=host.profiles, directory=tmp_path / "job", stages=("sft",),
                                  stamp="20261119T010203Z")
    rows = {split: [json.loads(line) for line in (folder / "data" / f"{split}.jsonl").read_text().splitlines()]
            for split in ("train", "validation", "heldout")}
    refusals = {split: [row for row in rows[split] if str(row.get("chosen", "")).startswith("I can't")]
                for split in ("train", "validation")}
    assert len(refusals["train"]) + len(refusals["validation"]) == 8
    assert refusals["validation"] and refusals["train"]
    assert all(row["prompt_messages"][0]["content"] == "SYSTEM PROMPT" for row in refusals["train"])
    assert not any("request" in row["prompt_messages"][1]["content"] for row in rows["heldout"])


def _finished_run(root: Path, name: str, base: Path, *, rank: int = 8) -> Path:
    final = root / name / "final"
    final.mkdir(parents=True)
    (final / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": str(base), "r": rank}),
                                               encoding="utf-8")
    (final / "adapter_model.safetensors").write_bytes(b"lora " + name.encode())
    return final


def test_a_job_with_earlier_adapters_of_its_base_merges_them_before_training(tmp_path, host):
    """Weight-space modelling (owner, 1 Dec 2026), automatic: the newest finished adapters of the same base
    travel with the job and the worker's merge stage combines them (TIES) before SFT; the gate keeps the merge
    only when it beats the serving specialist. Adapters of another base never travel."""
    runs = tmp_path / "runs"
    _finished_run(runs, "networking-20261120T055806Z", host.base)
    _finished_run(runs, "networking-20261201T195815Z", host.base)
    _finished_run(runs, "networking-20261125T000000Z", tmp_path / "other-base")
    folder = build_specialist_job(fixture_target(tmp_path), profiles=host.profiles, directory=tmp_path / "job",
                                  stages=("merge", "sft"), stamp="20261202T010203Z", earlier_runs=runs)
    job, root = load_job(folder / "job.json")
    assert job.stages == ["merge", "sft"]
    merged = sorted(path.name for path in (root / "adapters").iterdir())
    assert merged == ["networking-20261120T055806Z", "networking-20261201T195815Z"]
    assert all((root / "adapters" / name / "adapter_model.safetensors").is_file() for name in merged)
    assert "local:adapters" in job.input_artifacts()
    require_admissions(job)


def test_earlier_adapters_are_recognised_wherever_they_trained_and_only_with_one_module_layout(tmp_path):
    """Kaggle records the Hugging Face snapshot of the pinned commit, the trainer the job's own base folder;
    both are the same base. An adapter over other modules is left out (TIES combines the same modules)."""
    from learning.worker_jobs import earlier_adapters

    base = tmp_path / "Models" / "Base"
    base.mkdir(parents=True)
    commit = "b6d637bef2393152b3da2b2fde72eecdee30557e"
    (base / "acquisition-provenance.json").write_text(json.dumps({"repository": "org/Base", "revision": commit,
                                                                  "sha256": {}}), encoding="utf-8")
    (base / "config.json").write_text(json.dumps({"hidden_size": 8, "num_hidden_layers": 1}), encoding="utf-8")
    runs = tmp_path / "runs"
    kaggle = f"/kaggle/temp/janus/run/cache/huggingface/models--org--Base/snapshots/{commit}"
    layouts = {"s-20261201T000000Z": (kaggle, ["q_proj", "v_proj"]),
               "s-20261130T000000Z": ("/home/janus/jobs/s-20261130T000000Z/base", ["v_proj", "q_proj"]),
               "s-20261129T000000Z": ("/home/janus/jobs/s-20261120T000000Z/base", ["q_proj", "v_proj"]),  # not its job
               "s-20261128T000000Z": (kaggle.replace(commit, "0" * 40), ["q_proj", "v_proj"]),     # other commit
               "s-20261127T000000Z": (kaggle, ["q_proj", "k_proj", "v_proj"]),                    # other layout
               "s-20261126T000000Z": (str(base), ["q_proj", "v_proj"])}
    for name, (recorded, modules) in layouts.items():
        final = runs / name / "final"
        final.mkdir(parents=True)
        (final / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": recorded, "r": 8,
                                                               "peft_type": "LORA",
                                                               "target_modules": modules}), encoding="utf-8")
        _safetensors(final / "adapter_model.safetensors", {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": [4, 8],
            "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight": [8, 4]})
    assert [path.parent.name for path in earlier_adapters(runs, base)] == [
        "s-20261201T000000Z", "s-20261130T000000Z", "s-20261126T000000Z"]


def _safetensors(path: Path, tensors: dict[str, list[int]]) -> None:
    import struct

    header = json.dumps({name: {"dtype": "F32", "shape": shape, "data_offsets": [0, 0]}
                         for name, shape in tensors.items()}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)


def test_a_job_folder_base_counts_only_when_the_adapters_layer_shapes_fit_the_base(tmp_path):
    """The trainer records the job's own base folder, which names no model: access's adapters (Qwen3 0.6B,
    hidden 1024, 28 layers) must not be merged into a BLOOMZ or Ministral job."""
    from learning.worker_jobs import earlier_adapters

    def model(name, hidden, layers):
        folder = tmp_path / "Models" / name
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps({"hidden_size": hidden, "num_hidden_layers": layers}),
                                            encoding="utf-8")
        return folder

    qwen, bloom = model("Qwen3", 1024, 2), model("Bloom", 1024, 3)
    ministral = tmp_path / "Models" / "Ministral"
    ministral.mkdir()
    (ministral / "config.json").write_text(json.dumps({"text_config": {"hidden_size": 3072, "num_hidden_layers": 2}}),
                                           encoding="utf-8")
    runs = tmp_path / "runs"
    for name in ("a-20261201T000000Z", "a-20261119T000000Z"):
        final = runs / name / "final"
        final.mkdir(parents=True)
        (final / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": f"/x/jobs/{name}/base",
                                                               "target_modules": ["q_proj"]}), encoding="utf-8")
        _safetensors(final / "adapter_model.safetensors", {
            f"base_model.model.model.layers.{layer}.self_attn.{module}": shape
            for layer in range(2) for module, shape in (("q_proj.lora_A.weight", [16, 1024]),
                                                        ("o_proj.lora_B.weight", [1024, 16]))})
    assert len(earlier_adapters(runs, qwen)) == 2
    assert earlier_adapters(runs, bloom) == []          # same width, another depth
    assert earlier_adapters(runs, ministral) == []      # another width


def test_without_two_earlier_adapters_the_job_drops_its_merge_stage(tmp_path, host):
    runs = tmp_path / "runs"
    _finished_run(runs, "networking-20261120T055806Z", host.base)
    folder = build_specialist_job(fixture_target(tmp_path), profiles=host.profiles, directory=tmp_path / "job",
                                  stages=("merge", "sft"), stamp="20261202T010203Z", earlier_runs=runs)
    job, root = load_job(folder / "job.json")
    assert job.stages == ["sft"] and not (root / "adapters").exists()


def test_a_specialist_without_a_serving_adapter_is_measured_against_its_base(tmp_path, host):
    host.profiles["net-candidate"] = None
    folder = build_specialist_job(fixture_target(tmp_path), profiles=host.profiles, directory=tmp_path / "job",
                                  stages=("sft",), stamp="20261119T010203Z")
    job, _ = load_job(folder / "job.json")
    assert job.baseline_adapter is None


def test_a_lua_refusal_stops_the_job_before_any_file_is_handed_to_a_worker(tmp_path, host, monkeypatch):
    import learning.worker_jobs as jobs

    def refuse(artifact, details):
        raise PermissionError("operator adapter refuses")

    monkeypatch.setattr(jobs, "_admit", refuse)
    with pytest.raises(PermissionError):
        build_specialist_job(fixture_target(tmp_path), profiles=host.profiles, directory=tmp_path / "job",
                             stages=("sft",), stamp="20261119T010203Z")
    assert not (tmp_path / "job" / "job.json").exists()


@pytest.mark.parametrize("backend, options", [("qwen3", {"enable_thinking": False}), ("hf-causal", {}),
                                              ("qwen-funccall", {}), ("ministral", {})])
def test_the_job_renders_prompts_exactly_as_the_serving_backend_does(tmp_path, host, backend, options):
    """Qwen3 is served with enable_thinking=False; a candidate scored without it scored 13/13 in the worker
    and 11/13 in Janus's gate on the same adapter (live, 19 Nov)."""
    host.profiles["small"].backend = backend
    folder = build_specialist_job(fixture_target(tmp_path), profiles=host.profiles, directory=tmp_path / "job",
                                  stages=("sft",), stamp="20261119T010203Z")
    assert load_job(folder / "job.json")[0].evaluation.template_options == options


def test_a_serving_adapter_on_other_base_weights_is_not_the_workers_baseline(tmp_path, host):
    """networking: its config's base is hub-main (3B) while the serving adapter sits on a 0.5B model."""
    other = tmp_path / "models" / "other-base"
    other.mkdir(parents=True)
    host.profiles["net-candidate"].model_path = other
    folder = build_specialist_job(fixture_target(tmp_path), profiles=host.profiles, directory=tmp_path / "job",
                                  stages=("sft",), stamp="20261119T010203Z")
    job, root = load_job(folder / "job.json")
    assert job.baseline_adapter is None and not (root / "serving-adapter").exists()


def test_a_backend_with_unknown_prompt_rendering_is_refused(tmp_path, host):
    host.profiles["small"].backend = "something-new"
    with pytest.raises(ValueError, match="prompt"):
        build_specialist_job(fixture_target(tmp_path), profiles=host.profiles, directory=tmp_path / "job",
                             stages=("sft",), stamp="20261119T010203Z")


def test_the_cpu_proxmox_worker_gets_a_lora_job_and_a_gpu_worker_qlora(tmp_path, host):
    cpu = build_specialist_job(fixture_target(tmp_path), profiles=host.profiles, directory=tmp_path / "cpu",
                               stages=("sft",), stamp="20261119T010203Z", device="cpu")
    gpu = build_specialist_job(fixture_target(tmp_path), profiles=host.profiles, directory=tmp_path / "gpu",
                               stages=("sft",), stamp="20261119T010203Z", device="cuda")
    assert load_job(cpu / "job.json")[0].sft.tuning == "lora"
    assert load_job(gpu / "job.json")[0].sft.tuning == "qlora"


def write_provenance(base: Path, *, files: dict[str, bytes], repository="mistralai/Tiny", revision="a" * 40):
    import hashlib

    for name, content in files.items():
        (base / name).write_bytes(content)
    (base / "acquisition-provenance.json").write_text(json.dumps({
        "repository": repository, "revision": revision, "license": "Apache-2.0",
        "sha256": {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}}))


def test_a_remote_gpu_job_names_a_verified_base_by_its_pinned_repository_instead_of_carrying_it(tmp_path, host):
    """A 7.2 GiB base in every Kaggle upload is not needed when the local files are the pinned public files."""
    write_provenance(host.base, files={"model.safetensors": b"weights", "config.json": b"{}"})
    folder = build_specialist_job(fixture_target(tmp_path), profiles=host.profiles, directory=tmp_path / "job",
                                  stamp="20261119T010203Z", device="cuda", base_by_reference=True)
    job, root = load_job(folder / "job.json")
    assert (job.model.source, job.model.name, job.model.revision) == ("huggingface", "mistralai/Tiny", "a" * 40)
    assert not (root / "base").exists()
    require_admissions(job)
    assert "huggingface:mistralai/Tiny@" + "a" * 40 in {artifact for artifact, _ in host.admitted}


@pytest.mark.parametrize("trouble", ["no provenance", "changed file", "not a commit"])
def test_a_base_that_cannot_be_proven_identical_travels_with_the_job(tmp_path, host, trouble):
    if trouble != "no provenance":
        write_provenance(host.base, files={"model.safetensors": b"weights"},
                         revision="main" if trouble == "not a commit" else "a" * 40)
    if trouble == "changed file":
        (host.base / "model.safetensors").write_bytes(b"other weights")
    folder = build_specialist_job(fixture_target(tmp_path), profiles=host.profiles, directory=tmp_path / "job",
                                  stamp="20261119T010203Z", device="cuda", base_by_reference=True)
    job, root = load_job(folder / "job.json")
    assert job.model.source == "local" and (root / "base" / "model.safetensors").is_file()
