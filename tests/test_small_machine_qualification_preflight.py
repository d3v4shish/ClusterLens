from __future__ import annotations

import importlib.util
import json
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "qualify_small_machine_preflight.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("small_machine_preflight", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_cgroup(path: Path, *, cpu: str, memory: str, swap: str, cpus: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "cpu.max").write_text(cpu, encoding="ascii")
    (path / "memory.max").write_text(memory, encoding="ascii")
    (path / "memory.swap.max").write_text(swap, encoding="ascii")
    (path / "cpuset.cpus.effective").write_text(cpus, encoding="ascii")


def test_cgroup_inspection_uses_tightest_ancestor_limits(tmp_path):
    qualify = _load_module()
    root = tmp_path / "cgroup"
    leaf = root / "user" / "app"
    _write_cgroup(root, cpu="max 100000", memory="max", swap="max", cpus="0-7")
    _write_cgroup(root / "user", cpu="200000 100000", memory="1610612736", swap="0", cpus="0-3")
    _write_cgroup(leaf, cpu="max 100000", memory="max", swap="max", cpus="0-1")

    report = qualify.inspect_cgroup([leaf, leaf.parent, root])

    assert report["effective_cpu_capacity"] == 2.0
    assert report["effective_cpu_set"] == [0, 1]
    assert report["effective_memory_limit_bytes"] == 1610612736
    assert report["effective_swap_limit_bytes"] == 0
    assert report["issues"] == []


def test_tighter_ancestor_memory_limit_fails_closed(tmp_path):
    qualify = _load_module()
    root = tmp_path / "cgroup"
    leaf = root / "limited"
    _write_cgroup(root, cpu="max 100000", memory="1073741824", swap="max", cpus="0-7")
    _write_cgroup(leaf, cpu="200000 100000", memory="1610612736", swap="0", cpus="0-1")

    report = qualify.inspect_cgroup([leaf, root])

    assert report["effective_cpu_capacity"] == 2.0
    assert report["effective_memory_limit_bytes"] == 1073741824
    assert report["effective_swap_limit_bytes"] == 0
    assert any("memory" in issue for issue in report["issues"])


def test_manifest_requires_exactly_ten_thousand_and_provenance(tmp_path):
    qualify = _load_module()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "fixture_license": "approved fixture license",
                "fixture_source": "immutable fixture source",
                "images": [
                    {"path": f"image-{index:05}.jpg", "sha256": f"{index:064x}"}
                    for index in range(10_000)
                ],
            }
        ),
        encoding="utf-8",
    )

    report = qualify.inspect_manifest(manifest)

    assert report["image_count"] == 10_000
    assert report["issues"] == []

    manifest.write_text(json.dumps({"images": []}), encoding="utf-8")
    report = qualify.inspect_manifest(manifest)
    assert report["image_count"] == 0
    assert len(report["issues"]) == 3
