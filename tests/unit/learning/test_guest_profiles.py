"""The machine profile is private deployment data; package defaults are forbidden."""
import json
import pytest

from learning.guest_profiles import GuestProfileError, load_guest_profiles


def profile_data():
    common = {"hostname": "fixture-worker", "cores": 2, "memory_mib": 1024, "swap_mib": 512,
              "disk_gib": 24, "storage": "fixture-disk", "pool": "fixture-pool", "tag": "tag:fixture-worker",
              "address_host": 10, "nameservers": ["192.0.2.53"]}
    return {"trainer": dict(common), "control": dict(common, hostname="fixture-control", tag="tag:fixture-control",
                                                       address_host=11),
            "data": dict(common, hostname="fixture-store", tag="tag:fixture-store", address_host=12,
                         bucket="fixture-models", region="test-region", s3_port=3900)}


def test_reads_only_complete_owner_only_profile_from_a_private_file(tmp_path):
    path = tmp_path / "learning-guests.json"
    path.write_text(json.dumps(profile_data()), encoding="utf-8")
    path.chmod(0o600)

    profiles = load_guest_profiles(path)

    assert set(profiles) == {"trainer", "control", "data"}
    assert profiles["trainer"].address_host == 10
    assert profiles["control"].hostname == "fixture-control"
    assert (profiles["data"].bucket, profiles["data"].region, profiles["data"].s3_port) == (
        "fixture-models", "test-region", 3900)


@pytest.mark.parametrize("mode", [0o644, 0o640])
def test_rejects_group_or_world_readable_profile(tmp_path, mode):
    path = tmp_path / "learning-guests.json"
    path.write_text(json.dumps(profile_data()), encoding="utf-8")
    path.chmod(mode)
    with pytest.raises(GuestProfileError):
        load_guest_profiles(path)


def test_rejects_incomplete_or_malformed_role_data(tmp_path):
    path = tmp_path / "learning-guests.json"
    data = profile_data()
    data["trainer"]["address_host"] = 255
    path.write_text(json.dumps(data), encoding="utf-8")
    path.chmod(0o600)
    with pytest.raises(GuestProfileError):
        load_guest_profiles(path)


def test_rejects_symlink_profile(tmp_path):
    real = tmp_path / "real.json"
    real.write_text(json.dumps(profile_data()), encoding="utf-8")
    real.chmod(0o600)
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(GuestProfileError):
        load_guest_profiles(link)
