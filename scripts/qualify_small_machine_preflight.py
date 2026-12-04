#!/usr/bin/env python3
"""Fail-closed preflight for the Linux x86-64 Small Machine qualification.

This checks the effective cgroup-v2 ancestor limits and a pinned 10,000-image
manifest before any expensive model or application work starts. It does not
open images, load models, change cgroups, or launch the application. A PASS is
only a resource/input preflight; it is not application qualification.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
from pathlib import Path


GiB = 1024**3
EXPECTED_IMAGES = 10_000
EXPECTED_CPUS = 2.0
EXPECTED_MEMORY_BYTES = int(1.5 * GiB)


def _unescape_mount(value: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), value)


def _cgroup_v2_paths(
    *, proc_cgroup: Path = Path("/proc/self/cgroup"), mountinfo: Path = Path("/proc/self/mountinfo"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> list[Path]:
    unified_path = ""
    for line in proc_cgroup.read_text(encoding="utf-8").splitlines():
        hierarchy, controllers, path = line.split(":", 2)
        if hierarchy == "0" and not controllers:
            unified_path = path
            break
    if not unified_path:
        raise ValueError("the process has no unified cgroup-v2 membership")

    mount_root = "/"
    mount_point = str(cgroup_root)
    for line in mountinfo.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        separator = fields.index("-") if "-" in fields else -1
        if separator >= 0 and fields[separator + 1] == "cgroup2":
            mount_root = _unescape_mount(fields[3])
            mount_point = _unescape_mount(fields[4])
            break

    root_path = Path(mount_root)
    process_path = Path(unified_path)
    try:
        relative = process_path.relative_to(root_path)
    except ValueError as exc:
        raise ValueError("cgroup membership is outside the visible cgroup2 mount") from exc
    leaf = Path(mount_point) / relative
    paths: list[Path] = []
    current = leaf
    while True:
        paths.append(current)
        if current == Path(mount_point):
            break
        if Path(mount_point) not in current.parents:
            raise ValueError("cgroup ancestry escaped its mount")
        current = current.parent
    return paths


def _parse_cpu_set(value: str) -> set[int]:
    cpus: set[int] = set()
    for item in value.strip().split(","):
        if not item:
            continue
        if "-" in item:
            start, end = (int(part) for part in item.split("-", 1))
            if end < start:
                raise ValueError(f"invalid CPU range {item!r}")
            cpus.update(range(start, end + 1))
        else:
            cpus.add(int(item))
    return cpus


def inspect_cgroup(paths: list[Path]) -> dict[str, object]:
    cpu_limits: list[float] = []
    memory_limits: list[int] = []
    swap_limits: list[int] = []
    issues: list[str] = []
    mount_root = paths[-1] if paths else None
    for path in paths:
        try:
            quota, period = (path / "cpu.max").read_text(encoding="ascii").split()
            if quota != "max":
                cpu_limits.append(int(quota) / int(period))
            memory = (path / "memory.max").read_text(encoding="ascii").strip()
            if memory != "max":
                memory_limits.append(int(memory))
            swap = (path / "memory.swap.max").read_text(encoding="ascii").strip()
            if swap != "max":
                swap_limits.append(int(swap))
        except (OSError, ValueError) as exc:
            if path != mount_root:
                issues.append(f"cannot read complete cgroup-v2 limits at {path}: {exc}")

    cpuset = set()
    cpuset_error: Exception | None = None
    for path in paths:
        try:
            cpuset = _parse_cpu_set((path / "cpuset.cpus.effective").read_text(encoding="ascii"))
            break
        except (OSError, ValueError) as exc:
            cpuset_error = exc
    if not cpuset:
        issues.append(f"cannot determine effective CPU set: {cpuset_error}")

    cpuset_capacity = float(len(cpuset)) if cpuset else None
    quota_capacity = min(cpu_limits) if cpu_limits else None
    capacities = [value for value in (cpuset_capacity, quota_capacity) if value is not None]
    effective_cpus = min(capacities) if capacities else None
    effective_memory = min(memory_limits) if memory_limits else None
    effective_swap = min(swap_limits) if swap_limits else None
    if effective_cpus != EXPECTED_CPUS:
        issues.append(f"effective CPU capacity is {effective_cpus!r}; expected exactly {EXPECTED_CPUS:g}")
    if effective_memory != EXPECTED_MEMORY_BYTES:
        issues.append(
            f"effective memory limit is {effective_memory!r} bytes; expected exactly {EXPECTED_MEMORY_BYTES}"
        )
    if effective_swap != 0:
        issues.append(f"effective swap limit is {effective_swap!r} bytes; expected 0")
    return {
        "cgroup_ancestors": [str(path) for path in paths],
        "effective_cpu_capacity": effective_cpus,
        "effective_cpu_set": sorted(cpuset),
        "effective_memory_limit_bytes": effective_memory,
        "effective_swap_limit_bytes": effective_swap,
        "issues": issues,
    }


def inspect_manifest(manifest_path: Path) -> dict[str, object]:
    issues: list[str] = []
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        images = payload.get("images") if isinstance(payload, dict) else None
        image_count = len(images) if isinstance(images, list) else None
        if image_count != EXPECTED_IMAGES:
            issues.append(f"manifest has {image_count!r} images; expected exactly {EXPECTED_IMAGES}")
        if isinstance(images, list):
            paths = [str(item.get("path") or "").strip() for item in images if isinstance(item, dict)]
            if len(paths) != len(images) or any(not path for path in paths):
                issues.append("every manifest image must have a relative path")
            elif len(set(paths)) != len(paths):
                issues.append("manifest image paths must be unique")
            checksums = [str(item.get("sha256") or "").strip().lower() for item in images if isinstance(item, dict)]
            if len(checksums) != len(images) or any(
                len(value) != 64 or any(character not in "0123456789abcdef" for character in value)
                for value in checksums
            ):
                issues.append("every manifest image must have a complete SHA-256")
        if not isinstance(payload, dict) or not str(payload.get("fixture_license") or "").strip():
            issues.append("manifest must identify the approved fixture license")
        if not isinstance(payload, dict) or not str(payload.get("fixture_source") or "").strip():
            issues.append("manifest must identify the approved fixture source")
    except (OSError, ValueError) as exc:
        image_count = None
        issues.append(f"cannot read qualification manifest: {exc}")
    return {"path": str(manifest_path), "image_count": image_count, "issues": issues}


def preflight(manifest_path: Path) -> dict[str, object]:
    report: dict[str, object] = {
        "report_version": 1,
        "operation": "small_machine_resource_input_preflight",
        "status": "NOT_RUN",
        "qualification_status": "NOT_QUALIFIED",
        "environment": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()},
        "thread_environment": {
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        },
        "manifest": inspect_manifest(manifest_path.expanduser().resolve()),
        "cgroup": {},
        "issues": [],
    }
    issues: list[str] = []
    if sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        issues.append("qualification requires Linux x86-64")
    try:
        cgroup = inspect_cgroup(_cgroup_v2_paths())
    except (OSError, ValueError) as exc:
        cgroup = {"issues": [str(exc)]}
    report["cgroup"] = cgroup
    issues.extend(str(item) for item in cgroup.get("issues", []))
    issues.extend(str(item) for item in report["manifest"].get("issues", []))
    report["issues"] = issues
    if not issues:
        report["status"] = "PASS"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    report = preflight(args.manifest)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        destination = args.report.expanduser().resolve()
        if destination.exists():
            parser.error(f"refusing to overwrite report: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0 if report["status"] == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())
