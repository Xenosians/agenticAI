"""The install without local models is the service minus PyTorch and its companions (provider-agnostic handoff, 12:
"Do not require users to install PyTorch/CUDA if they only use an external API"). One list, kept in step here."""
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[3]
LOCAL_MODEL_PACKAGES = {"torch", "transformers", "accelerate", "bitsandbytes", "mistral-common", "peft", "datasets",
                        "pyarrow", "safetensors"}


def _requirements(filename):
    lines = [line.strip() for line in (ROOT / filename).read_text(encoding="utf-8").splitlines()]
    rows = [Requirement(line) for line in lines if line and not line.startswith(("#", "-r ", "-c "))]
    return {canonicalize_name(row.name): row for row in rows}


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
