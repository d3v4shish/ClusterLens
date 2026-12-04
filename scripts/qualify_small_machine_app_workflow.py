#!/usr/bin/env python3
"""Exercise generated 10,000-photo browse/index in the production app.

Requires a Linux x86-64 cgroup-v2 scope already limited to exactly two CPUs,
1536 MiB memory, and zero swap. It creates deterministic 1x1 PNGs under a
temporary directory, opens ``ProductionClusterApp`` with its Small Machine
profile, waits for production discovery/catalog indexing, pages through the
All Photos view, and records bounded evidence. It uses no models or private
photos and never changes host cgroup settings. The opt-in real-model mode
requires exactly 10,000 valid, scan-eligible photos; its count-completion result
does not replace the broader detector/embedder/backend output qualification or
negative-case coverage.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
for import_path in (REPO_ROOT / "src", REPO_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from PyQt6.QtCore import QEventLoop
from PyQt6.QtWidgets import QApplication

from apps.shared.runtime_support import activate_runtime_root
from scripts.qualify_small_machine_preflight import _cgroup_v2_paths, inspect_cgroup


PHOTO_COUNT = 10_000
FIXED_MTIME = 1_700_000_000
FIXTURE_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360606060000000050001a5f645400000000049454e44ae426082"
)
EXIT_NOT_RUN = 3
SMALL_MACHINE_FACE_PAIR = ("scrfd_500m_kps", "mobilefacenet_arcface")


def _write_fixture(root: Path) -> Path:
    photos = root / "approved-generated-photos"
    photos.mkdir(parents=True)
    for index in range(PHOTO_COUNT):
        path = photos / f"photo-{index:05d}.png"
        path.write_bytes(FIXTURE_PNG)
        os.utime(path, (FIXED_MTIME, FIXED_MTIME))
    return photos


def _process_memory() -> dict[str, int | None]:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    try:
        lines = Path("/proc/self/status").read_text(encoding="ascii").splitlines()
        current = next(int(line.split()[1]) * 1024 for line in lines if line.startswith("VmRSS:"))
    except (OSError, StopIteration, ValueError):
        current = None
    return {"current_rss_bytes": current, "peak_rss_bytes": int(peak) * 1024}


def _wait(app: QApplication, predicate, *, timeout_s: float, label: str) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if predicate():
            return
        time.sleep(0.005)
    app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
    if not predicate():
        raise TimeoutError(f"Timed out waiting for {label}")


def _cgroup_usage(paths: list[Path]) -> dict[str, int | None]:
    leaf = paths[0]
    result: dict[str, int | None] = {}
    for key, filename in (("memory_current_bytes", "memory.current"), ("memory_peak_bytes", "memory.peak")):
        try:
            result[key] = int((leaf / filename).read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            result[key] = None
    return result


def _manifest_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.expanduser().resolve().open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_real_model_manifest(
    manifest_path: Path,
    fixture_root: Path,
    model_root: Path,
) -> tuple[list[dict[str, object]], dict[str, object], dict[str, object] | None, int]:
    """Verify pinned local inputs through the existing real-model verifier."""

    verifier_path = REPO_ROOT / "scripts" / "qualify_real_models.py"
    spec = importlib.util.spec_from_file_location("small_machine_real_model_verifier", verifier_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the existing real-model verifier")
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)

    try:
        manifest = verifier._load_manifest(manifest_path)
    except Exception as exc:
        return [], {}, {"status": "FAIL", "reason": f"invalid manifest: {type(exc).__name__}: {exc}"}, 1
    images = manifest.get("images", [])
    if len(images) != PHOTO_COUNT:
        return [], {}, {
            "status": "FAIL",
            "reason": f"approved manifest has {len(images)} images; expected exactly {PHOTO_COUNT}",
        }, 1

    verified_images, missing, failures = verifier._verify_inputs(
        manifest,
        fixture_root=fixture_root,
        model_root=model_root,
    )
    failures.extend(verifier._validate_case_coverage(manifest))
    if failures:
        return [], {}, {"status": "FAIL", "failures": failures}, 1
    if missing:
        return [], {}, {"status": "NOT_RUN", "not_run_reasons": missing}, EXIT_NOT_RUN

    matching_cases = [
        case for case in manifest["model_cases"]
        if (str(case.get("detector_id")), str(case.get("embedder_id"))) == SMALL_MACHINE_FACE_PAIR
        and str(case.get("mode") or "human").strip().lower() == "human"
    ]
    if len(matching_cases) != 1:
        return [], {}, {
            "status": "FAIL",
            "reason": (
                "manifest must contain exactly one human model case for the Small Machine profile pair "
                f"{SMALL_MACHINE_FACE_PAIR[0]} + {SMALL_MACHINE_FACE_PAIR[1]}"
            ),
        }, 1
    if len({str(image["relative_path"]) for image in verified_images}) != PHOTO_COUNT:
        return [], {}, {"status": "FAIL", "reason": "manifest image paths must be unique"}, 1

    return verified_images, manifest, matching_cases[0], 0


def _run_real_model_app_scan(
    window,
    qt_app: QApplication,
    *,
    expected_paths: set[str],
    timeout_s: float,
) -> dict[str, object]:
    """Run the explicit People scan and require all approved photos to finish."""

    result: dict[str, object] = {"status": "NOT_RUN"}
    previous_readiness_generation = int(window._startup_readiness_generation)
    window.set_active_workspace("people")
    readiness_deadline = time.monotonic() + min(timeout_s, 180.0)
    while time.monotonic() < readiness_deadline:
        qt_app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if (
            int(window._startup_readiness_generation) > previous_readiness_generation
            and (window._startup_readiness_report is not None or window._startup_readiness_error)
        ):
            break
        time.sleep(0.01)
    readiness = window._startup_readiness_report
    if readiness is None:
        result["not_run_reasons"] = [
            window._startup_readiness_error or "production face-model readiness check did not complete"
        ]
        return result
    result["model_pair"] = [readiness.face_detector_id, readiness.face_embedder_id]
    if (readiness.face_detector_id, readiness.face_embedder_id) != SMALL_MACHINE_FACE_PAIR:
        result["status"] = "FAIL"
        result["reason"] = "production Small Machine profile selected a different face model pair"
        return result
    if not readiness.face_ready:
        result["not_run_reasons"] = [readiness.face_message]
        return result
    if readiness.execution_policy.uses_cuda or readiness.execution_policy.preferred_mode != "cpu":
        result["status"] = "FAIL"
        result["reason"] = "Small Machine real-model count run requires the explicit CPU execution policy"
        return result

    discovered = {str(Path(path).resolve()) for path in window._gallery_paths}
    if discovered != expected_paths:
        result["status"] = "FAIL"
        result["reason"] = (
            f"production discovery found {len(discovered)} image paths; manifest pins {len(expected_paths)}; "
            "the sets must match exactly"
        )
        return result
    workflow = window.people_workflow
    scope = window.source_pane.active_scope
    from unittest.mock import patch

    with patch("apps.pyqt_production.people_workflow.confirmBox", return_value=True):
        workflow.request_scan()
    try:
        _wait(
            qt_app,
            lambda: workflow._scan_job is not None,
            timeout_s=30.0,
            label="production People scan start",
        )
    except TimeoutError:
        result["not_run_reasons"] = [workflow._message or "production People scan did not start"]
        return result

    scan_started = time.perf_counter()
    _wait(
        qt_app,
        lambda: workflow._scan_job is None and bool(workflow._message) and workflow._message != "Face scan queued.",
        timeout_s=timeout_s,
        label="production People scan completion",
    )
    elapsed_ms = (time.perf_counter() - scan_started) * 1000.0
    import re

    match = re.search(r"Scanned ([\d,]+) photos?\.", workflow._message)
    scanned_count = int(match.group(1).replace(",", "")) if match else 0
    result.update(
        {
            "status": "PASS" if scanned_count == PHOTO_COUNT else "FAIL",
            "scanned_images": scanned_count,
            "indexed_faces_in_scope": int(workflow._saved_faces),
            "completion_message": workflow._message,
            "elapsed_ms": round(elapsed_ms, 3),
            "execution_policy": {
                "preferred_mode": readiness.execution_policy.preferred_mode,
                "effective_mode": readiness.execution_policy.effective_mode,
                "uses_cuda": readiness.execution_policy.uses_cuda,
            },
            "model_pair": [readiness.face_detector_id, readiness.face_embedder_id],
        }
    )
    if scanned_count != PHOTO_COUNT:
        result["reason"] = f"production People scan completed {scanned_count} of {PHOTO_COUNT} images"
    return result


def qualify(
    *,
    timeout_s: float = 900.0,
    real_model_manifest: Path | None = None,
    fixture_root: Path | None = None,
    model_root: Path | None = None,
) -> tuple[dict[str, object], int]:
    real_model_mode = real_model_manifest is not None
    report: dict[str, object] = {
        "report_version": 1,
        "operation": "small_machine_production_app_browse_index",
        "status": "NOT_RUN",
        "photos": PHOTO_COUNT,
        "environment": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()},
        "qualification_scope": "generated 1x1 PNG discovery, Library metadata index, and paged All Photos browsing; no model inference",
        "cgroup": {},
        "measurements": {},
        "failures": [],
    }
    if sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        report["not_run_reasons"] = ["qualification requires Linux x86-64"]
        return report, EXIT_NOT_RUN
    try:
        cgroup_paths = _cgroup_v2_paths()
        cgroup = inspect_cgroup(cgroup_paths)
        report["cgroup"] = {**cgroup, **_cgroup_usage(cgroup_paths)}
        if cgroup["issues"]:
            report["not_run_reasons"] = list(cgroup["issues"])
            return report, EXIT_NOT_RUN
    except (OSError, ValueError) as exc:
        report["not_run_reasons"] = [f"could not verify cgroup-v2 limits: {exc}"]
        return report, EXIT_NOT_RUN

    verified_images: list[dict[str, object]] = []
    selected_case: dict[str, object] | None = None
    expected_paths: set[str] = set()
    if real_model_mode:
        assert fixture_root is not None and model_root is not None and real_model_manifest is not None
        verified_images, manifest, selected_case, verify_code = _verify_real_model_manifest(
            real_model_manifest.expanduser().resolve(),
            fixture_root.expanduser().resolve(),
            model_root.expanduser().resolve(),
        )
        report["qualification_scope"] = (
            "approved 10,000-image fixture discovery/index, Small Machine paged browsing, and actual production People "
            "face-scan count completion; requires scan-eligible media; negative cases are separate; no downloads; "
            "this is not broader clustering/backend output qualification"
        )
        report["real_model_app_scan"] = {"status": "NOT_RUN", "stage": "production_people_scan"}
        if verify_code:
            report["real_model_app_scan"] = selected_case or {"status": "FAIL", "reason": "input verifier failed"}
            if report["real_model_app_scan"].get("status") == "NOT_RUN":
                report["status"] = "NOT_RUN"
                report["not_run_reasons"] = report["real_model_app_scan"].get("not_run_reasons", [])
                return report, EXIT_NOT_RUN
            report["status"] = "FAIL"
            report["failures"] = report["real_model_app_scan"].get("failures", [report["real_model_app_scan"].get("reason", "manifest verification failed")])
            return report, 1
        expected_paths = {str(Path(image["path"]).resolve()) for image in verified_images}
        report["real_model_input_evidence"] = {
            "status": "CHECKSUMS_VERIFIED",
            "manifest": str(real_model_manifest.expanduser().resolve()),
            "manifest_sha256": _manifest_sha256(real_model_manifest),
            "fixture_id": manifest["fixture_id"],
            "fixture_license": manifest["fixture_license"],
            "fixture_source": manifest["fixture_source"],
            "verified_images": len(verified_images),
            "selected_case_id": selected_case["case_id"],
            "model_pair": [selected_case["detector_id"], selected_case["embedder_id"]],
            "model_artifact_checksums_verified": True,
        }

    with tempfile.TemporaryDirectory(prefix="clusterlens-small-machine-app-") as temporary:
        temporary_root = Path(temporary)
        runtime_root = temporary_root / "runtime"
        settings_root = temporary_root / "settings"
        pycache_root = temporary_root / "pycache"
        os.environ["CLUSTERLENS_RUNTIME_ROOT"] = str(runtime_root)
        os.environ["XDG_CONFIG_HOME"] = str(settings_root)
        os.environ["PYTHONPYCACHEPREFIX"] = str(pycache_root)
        os.environ["CLUSTERLENS_DISABLE_MODEL_DOWNLOADS"] = "1"

        if real_model_mode:
            photo_root = fixture_root.expanduser().resolve()
            fixture_elapsed_ms = None
        else:
            fixture_started = time.perf_counter()
            photo_root = _write_fixture(temporary_root)
            fixture_elapsed_ms = (time.perf_counter() - fixture_started) * 1000.0

        from apps.pyqt_production.app import ProductionClusterApp

        qt_app = QApplication.instance() or QApplication([])
        runtime_layout = activate_runtime_root("SmallMachineQualification")
        window = ProductionClusterApp(runtime_layout, small_machine=True)
        if real_model_mode:
            window.settings_registry.set(window.settings_store, "faces/model_root", str(model_root.expanduser().resolve()))
            window.settings_registry.set(window.settings_store, "runtime/preferred_mode", "cpu")
        window_destroyed = {"value": False}
        window.destroyed.connect(lambda: window_destroyed.__setitem__("value", True))
        window.set_active_workspace("library")
        window.show()
        discovery_started = time.perf_counter()
        window.source_pane.set_active_roots([str(photo_root)])

        try:
            _wait(
                qt_app,
                lambda: len(window._gallery_paths) == PHOTO_COUNT,
                timeout_s=timeout_s,
                label="production photo discovery",
            )
            discovery_elapsed_ms = (time.perf_counter() - discovery_started) * 1000.0
            _wait(
                qt_app,
                lambda: window.library_pane._folder_status.get(str(photo_root)) == "Ready",
                timeout_s=timeout_s,
                label="production Library metadata index",
            )
            index_and_browse_elapsed_ms = (time.perf_counter() - discovery_started) * 1000.0

            pane = window.library_pane
            first_page = len(pane.gallery.images)
            page_starts = [int(pane._discovery_page_start)]
            while pane._discovery_page_start + pane.PAGE_SIZE < len(pane._discovered_photos):
                previous = int(pane._discovery_page_start)
                pane.load_more_button.click()
                _wait(
                    qt_app,
                    lambda: int(pane._discovery_page_start) > previous,
                    timeout_s=20.0,
                    label="next All Photos page",
                )
                page_starts.append(int(pane._discovery_page_start))
            tail_page = len(pane.gallery.images)
            if len(window._gallery_paths) != PHOTO_COUNT or len(pane._discovered_photos) != PHOTO_COUNT:
                raise RuntimeError("production discovery did not retain all 10,000 source paths")
            if first_page <= 0 or tail_page <= 0 or int(pane._discovery_page_start) >= PHOTO_COUNT:
                raise RuntimeError("production Small Machine All Photos paging did not expose first and tail pages")

            real_model_scan: dict[str, object] | None = None
            if real_model_mode:
                real_model_scan = _run_real_model_app_scan(
                    window,
                    qt_app,
                    expected_paths=expected_paths,
                    timeout_s=timeout_s,
                )
                report["real_model_app_scan"] = real_model_scan
                if real_model_scan.get("status") == "NOT_RUN":
                    report["status"] = "NOT_RUN"
                    report["not_run_reasons"] = real_model_scan.get("not_run_reasons", [])
                elif real_model_scan.get("status") != "PASS":
                    report["status"] = "FAIL"
                    report["failures"] = [str(real_model_scan.get("reason") or "production People scan failed")]
                else:
                    report["status"] = "PASS"
                    report["qualification_status"] = "production_face_scan_count_complete"
            else:
                report["status"] = "PASS"
                report["qualification_status"] = "generated_browse_index_only"

            report["small_machine_profile"] = {
                "enabled": bool(window._small_machine_enabled()),
                "coordinator_cpu_capacity": int(window.work_coordinator.cpu_capacity),
            }
            report["measurements"] = {
                "fixture_generation_ms": round(fixture_elapsed_ms, 3) if fixture_elapsed_ms is not None else None,
                "discovery_ms": round(discovery_elapsed_ms, 3),
                "discovery_and_metadata_index_ms": round(index_and_browse_elapsed_ms, 3),
                "discovered_photos": len(window._gallery_paths),
                "indexed_root_status": pane._folder_status.get(str(photo_root)),
                "first_page_photos": first_page,
                "tail_page_photos": tail_page,
                "page_start_offsets": page_starts,
                "process_memory": _process_memory(),
                "cgroup_memory": _cgroup_usage(cgroup_paths),
            }
        except Exception as exc:
            report["failures"] = [f"{type(exc).__name__}: {exc}"]
            report["status"] = "FAIL"
            return report, 1
        finally:
            window.close()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                qt_app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
                if window_destroyed["value"]:
                    break
                time.sleep(0.005)
            report["cgroup"].update(_cgroup_usage(cgroup_paths))

    if report["status"] == "NOT_RUN":
        return report, EXIT_NOT_RUN
    return report, 0 if report["status"] == "PASS" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, help="Override watchdog (default 900 browse-only; 43200 real scan).")
    parser.add_argument("--real-model-manifest", type=Path, help="Opt in to checksum-pinned production People scan.")
    parser.add_argument("--fixture-root", type=Path, help="Root containing the manifest's approved 10,000 images.")
    parser.add_argument("--model-root", type=Path, help="Root containing the manifest's approved local model files.")
    args = parser.parse_args(argv)
    real_args = (args.real_model_manifest, args.fixture_root, args.model_root)
    if any(real_args) and not all(real_args):
        parser.error("--real-model-manifest, --fixture-root, and --model-root must be supplied together")
    report_path = args.report.expanduser().resolve()
    if report_path.exists():
        parser.error(f"refusing to overwrite report: {report_path}")
    timeout_s = args.timeout_seconds
    if timeout_s is None:
        timeout_s = 43_200.0 if args.real_model_manifest else 900.0
    payload, exit_code = qualify(
        timeout_s=max(1.0, float(timeout_s)),
        real_model_manifest=args.real_model_manifest,
        fixture_root=args.fixture_root,
        model_root=args.model_root,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    report_path.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
