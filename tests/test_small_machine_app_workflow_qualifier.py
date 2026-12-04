from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "qualify_small_machine_app_workflow.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("small_machine_app_qualifier", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_app_workflow_fails_closed_before_fixture_or_app_when_scope_unknown(monkeypatch):
    qualify = _load_module()

    def unavailable_scope():
        raise ValueError("test scope is unbounded")

    def should_not_create_fixture(_root):
        raise AssertionError("fixture generation must not begin before scope validation")

    monkeypatch.setattr(qualify, "_cgroup_v2_paths", unavailable_scope)
    monkeypatch.setattr(qualify, "_write_fixture", should_not_create_fixture)

    report, exit_code = qualify.qualify()

    assert exit_code == qualify.EXIT_NOT_RUN
    assert report["status"] == "NOT_RUN"
    assert report["qualification_scope"].endswith("no model inference")
    assert report["not_run_reasons"] == ["could not verify cgroup-v2 limits: test scope is unbounded"]


def test_opt_in_real_model_requires_existing_manifest_before_app_setup(tmp_path):
    qualify = _load_module()

    verified_images, manifest, case, exit_code = qualify._verify_real_model_manifest(
        tmp_path / "missing.json",
        tmp_path / "fixture",
        tmp_path / "models",
    )

    assert verified_images == []
    assert manifest == {}
    assert exit_code == 1
    assert case["status"] == "FAIL"
    assert case["reason"].startswith("invalid manifest:")
