"""The install without local models is the service minus PyTorch and its companions (provider-agnostic handoff, 12:
"Do not require users to install PyTorch/CUDA if they only use an external API"). One list, kept in step here."""
import ast
from importlib import metadata
from pathlib import Path
import sys

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[3]
LOCAL_MODEL_PACKAGES = {"torch", "transformers", "accelerate", "bitsandbytes", "mistral-common", "peft", "datasets",
                        "pyarrow", "safetensors"}
SERVICE = ("agent", "api", "config", "learning", "services", "subagents", "tools", "mcp_server.py")


def _requirements(filename):
    lines = [line.strip() for line in (ROOT / filename).read_text(encoding="utf-8").splitlines()]
    rows = [Requirement(line) for line in lines if line and not line.startswith(("#", "-r ", "-c "))]
    return {canonicalize_name(row.name): row for row in rows}


def _installed_with(names):
    """The packages an install of ``names`` brings along, themselves included."""
    found, waiting = set(), [(name, frozenset()) for name in names]
    while waiting:
        name, extras = waiting.pop()
        if (name, extras) in found:
            continue
        found.add((name, extras))
        try:
            needs = metadata.requires(name) or []
        except metadata.PackageNotFoundError:
            continue
        for need in map(Requirement, needs):
            if need.marker is None or any(need.marker.evaluate({"extra": extra}) for extra in extras or {""}):
                waiting.append((canonicalize_name(need.name), frozenset(need.extras)))
    return {name for name, _extras in found}


def _imported_at_start(path):
    """Top-level modules a file imports when it is itself imported, so not inside a function."""
    waiting, names = list(ast.parse(path.read_text(encoding="utf-8")).body), set()
    while waiting:
        node = waiting.pop()
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.add(node.module.split(".")[0])
        elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            waiting.extend(ast.iter_child_nodes(node))
    return names


def test_every_package_the_service_imports_comes_with_the_hosted_install():
    """The first container without PyTorch could not start (29 Dec 2026): PyYAML was declared nowhere and had only
    ever come along with the local-model packages."""
    provided_by = metadata.packages_distributions()
    installed = _installed_with(_requirements("requirements-hosted.txt")) | LOCAL_MODEL_PACKAGES
    files = [path for name in SERVICE for path in
             ([ROOT / name] if name.endswith(".py") else sorted((ROOT / name).rglob("*.py")))]
    assert len(files) > 200
    missing = {}
    for path in files:
        if path.name.startswith("test_"):
            continue
        for module in _imported_at_start(path) - set(sys.stdlib_module_names):
            packages = {canonicalize_name(package) for package in provided_by.get(module, ())}
            if packages and not packages & installed:
                missing.setdefault(module, path.relative_to(ROOT).as_posix())
    assert missing == {}


def test_the_hosted_install_is_the_service_without_the_local_model_packages():
    service = set(_requirements("requirements.txt"))
    assert set(_requirements("requirements-hosted.txt")) == service - LOCAL_MODEL_PACKAGES


def test_every_hosted_package_takes_its_inspected_version():
    text = (ROOT / "requirements-hosted.txt").read_text(encoding="utf-8")
    assert "-c requirements-container.constraints" in text.splitlines()
    pinned = _requirements("requirements-container.constraints")
    for name, row in _requirements("requirements-hosted.txt").items():
        assert not row.specifier, f"{name}: the version belongs in requirements-container.constraints"
        assert str(pinned[name].specifier).startswith("==")
