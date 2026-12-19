"""scripts/check_policies.py: the release asset checks (manifest and run_config)."""

import importlib.util

import pytest

from tests.conftest import REPO

spec = importlib.util.spec_from_file_location("check_policies", REPO / "scripts" / "check_policies.py")
check_policies = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_policies)

GOOD = {
    "version": "1.2.3",
    "candidate": "policy-v1.2.3-rc.1",
    "sha256": "abc",
    "title": "t",
    "notes": "n",
}


def test_a_good_manifest_passes():
    check_policies.check_manifest(GOOD)


@pytest.mark.parametrize(
    "change",
    [
        {"version": "1.2"},
        {"candidate": "policy-v1.2.2-rc.1"},  # an old candidate under a new version
        {"sha256": ""},
    ],
)
def test_bad_manifests_fail(change):
    with pytest.raises(SystemExit):
        check_policies.check_manifest({**GOOD, **change})


def test_run_config_checks():
    ok = b'{"trip": "forward", "target_semantics": "floor", "deadline_s": 7680}'
    check_policies.check_run_config("forward", ok)
    with pytest.raises(SystemExit):  # forward and return swapped
        check_policies.check_run_config("return", ok)
    with pytest.raises(SystemExit):
        check_policies.check_run_config("forward", b'{"trip": "forward", "target_semantics": "floor"}')
