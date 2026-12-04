"""Production People actions and their visible state in the desktop shell."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QFileDialog, QHBoxLayout, QInputDialog, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget

from app.path_scope import PathScope
from app.services.face_library_reconnect import (
    inspect_saved_face_libraries,
    preview_face_library_reconnect,
    reconnect_face_library,
    scoped_face_count,
)
from infra.cancel import raise_if_cancelled
from ui.async_job import AsyncJob, defer_async_job_dispose, start_job_in_thread
from ui.common import ResponsiveFlowLayout
from ui.count_copy import counted
from ui.error_mbox import confirmBox, errorBox
from ui.theme import COLORS
from ui.work_coordinator import JobSpec


def _people_count(total: int) -> str:
    return f"{total:,} saved {'person' if total == 1 else 'people'}"


@dataclass(frozen=True)
class ReconnectedLibrary:
    """A published database remains committed if cancellation arrives late."""

    backup: Path | None
    completion_survives_cancellation = True


class PeopleWorkflow(QWidget):
    """Owns shell-level scan consent, background scans, and library reconnect."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self._consent = self._read_consent()
        self._paths: tuple[str, ...] = ()
        self._discovery_finished = False
        self._next_action = "scan"
        self._scope = PathScope()
        self._scan_job = None
        self._reconnect_job = None
        self._export_job = None
        self._scan_scope = PathScope()
        self._manual_scan_scope = PathScope()
        self._message = ""
        self._saved_faces = 0
        self._unnamed_count = 0
        self._refresh_pending = False
        self._checked_snapshot = None
        self._counts_key = None
        self._cpu_pending = None
        self._cpu_approved = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 0, 8, 0)
        layout.setSpacing(3)
        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setAccessibleName("People scan status")
        status_row.addWidget(self.summary, stretch=1)
        self.stop = QPushButton("Stop scan")
        self.stop.clicked.connect(self._stop_scan)
        status_row.addWidget(self.stop)
        layout.addLayout(status_row)
        self.action_panel = QWidget(self)
        actions = ResponsiveFlowLayout(self.action_panel, spacing=6)
        layout.addWidget(self.action_panel)
        self.primary = QPushButton("Scan for faces")
        self.primary.clicked.connect(self._primary_action)
        self.reconnect = QPushButton("Reconnect saved library…")
        self.reconnect.clicked.connect(self._choose_saved_library)
        self.existing_models = QPushButton("Use existing models…")
        self.existing_models.clicked.connect(lambda: window.open_settings_dialog("Face Models", model_action="choose_face_models"))
        self.install_models = QPushButton("Download face models…")
        self.install_models.clicked.connect(lambda: window.open_settings_dialog("Face Models", model_action="install_recommended_faces"))
        self.retry_readiness = QPushButton("Retry model check")
        self.retry_readiness.clicked.connect(window._begin_startup_readiness_check)
        self.compute_settings = QPushButton("Compute settings")
        self.compute_settings.clicked.connect(lambda: window.open_settings_dialog("Performance"))
        self._actions = (self.primary, self.reconnect, self.existing_models,
                         self.install_models, self.compute_settings, self.retry_readiness)
        for button in self._actions:
            actions.addWidget(button)
        self.hide()

    def _read_consent(self) -> dict[str, str]:
        raw = self.window.settings_store.value("workspace/face_scan_consent_v1", "{}", type=str)
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError):
            return {}
        return {key: value for key, value in payload.items() if value in ("approved", "paused")} if isinstance(payload, dict) else {}

    def _update_consent(self, scope: PathScope, state: str) -> None:
        for root in scope.roots:
            self._consent[root] = state
        self.window.settings_store.setValue("workspace/face_scan_consent_v1", json.dumps(self._consent, sort_keys=True))

    def _eligible_scope(self) -> PathScope:
        return PathScope(tuple(root for root in self._scope.roots if self._consent.get(root) == "approved"))

    def _small_machine_profile(self) -> bool:
        """Return whether face scans must be explicitly started by the user."""
        profile = getattr(self.window, "performance_profile", None)
        return str(getattr(profile, "name", "")).strip().lower() == "small_machine"

    def refresh_view(self) -> None:
        app = self.window
        people = app._workspace_group(app._active_workspace) == "people"
        home = app._active_workspace == "names"
        scope = app.source_pane.active_scope
        self.setVisible(people and (home or scope.is_empty or self._scan_job is not None))
        self.reconnect.setVisible(scope.is_empty)
        if home:
            self.refresh_saved_counts()
        report = app._startup_readiness_report
        check_error = app._startup_readiness_error if home and not scope.is_empty and report is None else ""
        self.retry_readiness.setVisible(bool(check_error))
        missing = bool(home and not scope.is_empty and report and not report.face_ready)
        cuda_blocked = bool(missing and report.execution_policy.cuda_required_unavailable)
        self.existing_models.setVisible(missing and not cuda_blocked)
        self.install_models.setVisible(missing and not cuda_blocked and not app._read_only_mode())
        self.compute_settings.setVisible(cuda_blocked or bool(home and self._cpu_pending))
        self.summary.setStyleSheet(f"color: {COLORS['danger_text']}; font-weight: 700;" if missing or check_error else "")
        self.reconnect.setEnabled(self._reconnect_job is None and not app._read_only_mode())
        self.stop.setVisible(self._scan_job is not None)
        self.primary.setVisible((home or scope.is_empty) and self._scan_job is None)
        self.primary.setEnabled(self._scan_job is None and (scope.is_empty or not app._read_only_mode() or bool(self._saved_faces)))
        self.action_panel.setVisible(any(not button.isHidden() for button in self._actions))
        if scope.is_empty:
            self.summary.setText("Choose photo folders or reconnect a saved People library.")
            self._next_action = "choose"
            self.primary.setText("Choose photo folders…")
            return
        paused = any(self._consent.get(root) == "paused" for root in scope.roots)
        awaiting_approval = any(root not in self._consent for root in scope.roots)
        if app._read_only_mode() and bool(self._saved_faces):
            action, label = "browse", "View saved faces"
        elif self._cpu_pending:
            action, label = "cpu", f"Scan {counted(self._cpu_pending[1], 'photo')} on CPU"
        elif self._small_machine_profile():
            # Opening People or refreshing the selected roots must not launch
            # a potentially hours-long CPU scan on a constrained machine.
            # The normal primary action is the explicit start/resume control.
            action, label = "scan", "Continue scan" if paused or self._message.startswith(("Face scan stopped", "Face scan paused")) else "Scan photos"
        elif paused or self._message.startswith(("Face scan stopped", "Face scan paused")):
            action, label = "scan", "Continue scan"
        elif self._unnamed_count:
            action, label = "review", f"Review {counted(self._unnamed_count, 'unnamed face')}"
        elif bool(self._saved_faces) and not awaiting_approval:
            action, label = "browse", "View saved faces"
        else:
            action, label = "scan", f"Scan {counted(len(self._paths), 'photo')}" if self._paths else "Scan for faces"
        self._next_action = action
        self.primary.setText(label)
        if action == "scan" and self._discovery_finished and not self._paths:
            self.primary.setEnabled(False)
        folders = ", ".join(Path(root).name or root for root in scope.roots)
        scope_text = f"{folders} · {counted(len(self._paths), 'photo')}"
        if self._saved_faces:
            scope_text += f" · {counted(self._saved_faces, 'saved face')}"
        if check_error:
            self.summary.setText(f"Face model check failed. {check_error}")
        elif missing:
            waiting = " The approved scan will continue after setup." if not self._eligible_scope().is_empty else ""
            self.summary.setText(f"{scope_text}. {report.face_message}{waiting}")
        else:
            empty = "No photos found in the selected folders." if self._discovery_finished and not self._paths else ""
            self.summary.setText(self._message or empty or scope_text)

    def invalidate_saved_counts(self) -> None:
        """Read a fresh snapshot on the next visit or after a visible edit."""
        self._counts_key = None
        if self.window._active_workspace == "names":
            self.refresh_saved_counts()

    def refresh_saved_counts(self) -> None:
        """Look up saved results independently of scan consent or model availability."""
        app = self.window
        scope = self._scope
        saved_database = getattr(app.face_service_global, "db_path", None)
        if scope.is_empty or not saved_database or app._close_pending or app._is_shutting_down:
            return
        database = Path(saved_database)
        key = (scope, database)
        if self._counts_key == key:
            return
        self._counts_key = key
        token = self._counts_token = object()

        def read(_progress, _cancelled, _cpu):
            return scoped_face_count(database, scope) if database.is_file() else (0, 0)

        def publish(counts):
            if self._counts_key == key and self._counts_token is token:
                self._saved_faces = counts[0]
                self._unnamed_count = counts[1]
                self.refresh_view()

        self._submit(JobSpec("Reading saved face counts", origin="People", foreground=False,
                             io_bound=True, data_home_read=True), read, publish)

    def scope_changed(self, scope: PathScope) -> None:
        self._scope = scope
        self._manual_scan_scope = PathScope()
        self._counts_key = None
        self._discovery_finished = False
        self._cpu_pending = self._cpu_approved = None
        self._paths = ()
        self._saved_faces = 0
        self._unnamed_count = 0
        self._message = "Finding photos…" if not scope.is_empty else ""
        if self._scan_job is not None:
            self.window._cancel_app_async_job(self._scan_job)
        self.refresh_view()

    def discovered(self, scope: PathScope, paths: tuple[str, ...]) -> None:
        self._scope = scope
        self._paths = paths
        self._discovery_finished = True
        self._counts_key = None
        self._checked_snapshot = None
        self._cpu_pending = None
        self._message = ""
        if self._scan_job is not None:
            self._refresh_pending = True
        self.maybe_scan()
        self.refresh_view()

    def _primary_action(self) -> None:
        if self.window.source_pane.active_scope.is_empty:
            self.window._edit_active_roots()
        elif self._next_action == "cpu" and self._cpu_pending:
            self._cpu_approved = self._cpu_pending[0]
            self._cpu_pending = None
            self.maybe_scan(foreground=True)
        elif self._next_action == "browse":
            self.window._activate_people_task("all_faces")
        elif self._next_action == "review":
            self.window._activate_people_task("review_name")
        else:
            self.request_scan()

    def request_scan(self) -> None:
        """Confirm a scan and retain durable consent only outside Small machine mode."""
        if self._scan_job is not None:
            return
        if self.window._read_only_mode():
            self._message = "Turn off read-only safety mode to start face scans."
            self.refresh_view()
            return
        scope = self.window.source_pane.active_scope
        if scope.is_empty:
            self.window._edit_active_roots()
            return
        small_machine = self._small_machine_profile()
        unapproved = [root for root in scope.roots if root not in self._consent]
        if small_machine:
            if self._manual_scan_scope != scope and not confirmBox(
                    "Scan these folders once?",
                    "ClusterLens will scan the currently selected folders on CPU. This scan will not enable automatic scans later.\n\n"
                    + "\n".join(scope.roots),
                    parent=self.window,
                ):
                    return
            self._manual_scan_scope = scope
        else:
            if unapproved and not confirmBox(
                "Scan for faces?",
                "ClusterLens will scan these folders and pick up new or changed photos when the folders refresh. "
                "You can pause automatic scans from People.\n\n" + "\n".join(unapproved),
                parent=self.window,
            ):
                return
            self._update_consent(scope, "approved")
        self.maybe_scan(foreground=True)
        self.refresh_view()

    def _stop_scan(self) -> None:
        if self._scan_job is not None:
            if not self._small_machine_profile():
                self._update_consent(self._scan_scope, "paused")
            self.window._cancel_app_async_job(self._scan_job)

    def _pause_automatic(self) -> None:
        self._cpu_pending = self._cpu_approved = None
        self._update_consent(self._eligible_scope(), "paused")
        self._message = "Automatic face scans paused."
        self.refresh_view()

    def maybe_scan(self, *, foreground=False) -> None:
        app = self.window
        report = app._startup_readiness_report
        scope = self._eligible_scope()
        small_machine = self._small_machine_profile()
        if small_machine and foreground and not self._manual_scan_scope.is_empty:
            scope = self._manual_scan_scope
        if (
            app._is_shutting_down or app._close_pending or app._read_only_mode()
            or self._scan_job is not None or self._reconnect_job is not None or scope.is_empty
        ):
            return
        if small_machine and not foreground:
            return
        if report is None or not report.face_ready:
            if foreground:
                self._message = "Scan approved. Face model setup is required to continue."
            return
        if not self._paths:
            if foreground:
                self._message = "No photos found in the selected folders." if self._discovery_finished else "Waiting for photos to finish loading."
            return
        # The discovery paths already passed shared source admission. The
        # worker checks their approved root membership before running inference.
        candidates = self._paths
        policy = report.execution_policy
        snapshot = (scope, candidates, report.face_detector_id, report.face_embedder_id, policy)
        if self._cpu_pending:
            if self._cpu_pending[0] == snapshot:
                return
            self._cpu_pending = None
        if not foreground and snapshot == self._checked_snapshot:
            return
        active_scope = self._scope
        detector, embedder = report.face_detector_id, report.face_embedder_id
        db_path = app._face_db_path_for_pipeline("global", "human", detector, embedder)
        profile = app.performance_profile
        score_threshold = app._preferred_face_detector_score_threshold("human")
        max_detections = app._preferred_face_max_detections("human")
        model_root = app._face_model_root()
        self._message = "Face scan queued."
        self._scan_scope = scope

        cpu_approved = snapshot == self._cpu_approved and policy.preferred_mode != "cuda"
        available_memory = app.system_resources.available_memory_bytes
        low_memory = bool(available_memory and available_memory < 768 * 1024**2)

        def run(progress, cancelled, use_cpu):
            from app.services.face_search import FaceIndexService

            paths = [path for path in candidates if scope.contains(path)]
            raise_if_cancelled(cancelled)
            if not paths:
                return {"images_total": 0}
            if (not gpu or use_cpu) and not cpu_approved and (len(paths) >= 50_000 or low_memory):
                return {"confirm_cpu_count": len(paths)}
            execution = (
                replace(policy, effective_mode="cpu", torch_device="cpu", onnx_provider="CPUExecutionProvider", precision="fp32")
                if use_cpu or cpu_approved else policy
            )
            device = "GPU" if gpu and not use_cpu else "CPU"
            progress(0, f"Preparing face scan on {device}…")
            service = FaceIndexService(
                model_root=model_root, detector_id=detector, embedder_id=embedder, db_path=db_path,
                performance_profile=profile, execution_policy=execution, store_names_locally=True,
                detector_score_threshold=score_threshold, detector_max_detections=max_detections,
            )
            result = service.index_paths(paths, progress_callback=progress, cancel_check=cancelled)
            result["indexed_faces_in_scope"], result["unnamed_faces_in_scope"] = scoped_face_count(db_path, active_scope)
            return result

        def current_selection():
            active_scope_is_current = self._scope == active_scope
            consent_scope_is_current = (
                self._manual_scan_scope == scope if small_machine else self._eligible_scope() == scope
            )
            return active_scope_is_current and consent_scope_is_current

        def done(metrics):
            if not current_selection():
                return
            if "confirm_cpu_count" in metrics:
                count = metrics["confirm_cpu_count"]
                self._cpu_pending = (snapshot, count)
                self._message = (f"Ready to scan {counted(count, 'photo')} on CPU. "
                                 "Continue here, choose fewer folders, or change Compute settings.")
                return
            checked = int(metrics.get("images_done", 0))
            faces = int(metrics.get("faces_indexed", 0))
            unavailable = int(metrics.get("skipped_unavailable", 0))
            unchanged = int(metrics.get("skipped_unchanged", 0))
            disabled = int(metrics.get("skipped_recognition_disabled", 0))
            reviewed = int(metrics.get("skipped_reviewed", 0))
            too_large = int(metrics.get("skipped_too_large", 0))
            memory_pressure = bool(metrics.get("memory_pressure", False))
            scanned = max(0, checked - unchanged - unavailable - disabled - reviewed - too_large)
            if disabled:
                self._message = "Face recognition is disabled. Turn it on in People settings to scan."
            elif scanned:
                result = f"Found {counted(faces, 'face')}." if faces else "No faces found."
                self._message = f"Scanned {counted(scanned, 'photo')}. {result}"
            else:
                self._message = "Face scans are up to date." if unchanged else "No readable photos to scan."
            if reviewed:
                note = f"{counted(reviewed, 'reviewed photo')} kept for manual review."
                self._message = f"{self._message} {note}" if scanned else note
            if unavailable:
                self._message += f" {counted(unavailable, 'photo')} unavailable."
            if too_large:
                self._message += f" {counted(too_large, 'photo')} exceeded the 25-megapixel Small machine decode limit and remain unindexed."
            if memory_pressure:
                self._message = f"Face scan paused at a safe photo boundary because memory headroom is low. {self._message} Continue scan to resume."
            else:
                self._checked_snapshot = snapshot
            self._saved_faces = int(metrics.get("indexed_faces_in_scope", faces))
            self._unnamed_count = int(metrics.get("unnamed_faces_in_scope", 0))
            self._refresh_people_data()

        def clear():
            self._scan_job = None
            paused_for_resume = self._message.startswith(("Face scan stopped", "Face scan paused"))
            if not self._cpu_pending and not (small_machine and paused_for_resume):
                self._manual_scan_scope = PathScope()
            if self._refresh_pending:
                self._refresh_pending = False
                self.maybe_scan()
            self.refresh_view()

        def stopped():
            if self._scope == active_scope and not app._close_pending:
                if not small_machine:
                    self._update_consent(scope, "paused")
                self._message = "Face scan stopped. Completed scans are saved."
                self._refresh_people_data()

        uses_builtin = detector == "mtcnn_builtin" or embedder == "vggface2_builtin"
        uses_onnx = detector != "mtcnn_builtin" or embedder != "vggface2_builtin"
        gpu = not cpu_approved and ((uses_builtin and policy.uses_cuda) or (uses_onnx and policy.uses_onnx_cuda))
        self._scan_job = self._submit(
            JobSpec("Scanning for faces", origin="People", foreground=foreground, uses_gpu=gpu,
                    cpu_fallback=gpu and foreground and policy.preferred_mode != "cuda",
                    source_reads=scope.roots, data_home_write=True, model_cache_read=True),
            run, done, clear=clear, stopped=stopped,
            progress=lambda value, detail: self._show_scan_progress(value, detail) if current_selection() else None,
            still_current=lambda: current_selection() and not app._read_only_mode() and app._startup_readiness_report is report,
        )
        self.refresh_view()

    def _show_scan_progress(self, _value, detail):
        """Present the indexer's counts and device in the scan strip."""
        status, _, runtime = detail.partition(" [")
        match = re.match(r"(\d+)/(\d+) images[^,]*, (?:indexed |faces=)(\d+)", status)
        if match:
            done, total, found = (int(value) for value in match.groups())
            device = "GPU" if "CUDA" in runtime else "CPU" if "CPU" in runtime else ""
            suffix = f" · {device}" if device else ""
            self._message = f"Scanning {done:,} of {total:,} photos · {counted(found, 'face')} found{suffix}"
        else:
            self._message = status
        self.refresh_view()

    def _refresh_people_data(self) -> None:
        app = self.window
        if app.face_service_global is not None:
            app.face_service_global.release_storage_caches()
        app._on_names_face_labels_changed()
        if app.names_pane is not None and app._active_workspace == "names":
            app.names_pane.refresh_names()

    def _submit(self, spec, run, done, *, clear=lambda: None, stopped=lambda: None, progress=None, still_current=lambda: True):
        """Use shell-owned lifecycle handling with the exact declared resources."""
        app = self.window
        cpu = False
        job = AsyncJob(lambda report, check: run(report, check, cpu))

        def active():
            return not app._is_shutting_down and not app._close_pending

        def failed(message):
            if active():
                self._message = f"{spec.label} stopped. {message}"
                app.footer_bar.set_status(self._message)
                if spec.foreground:
                    errorBox(spec.label, message, parent=app)
            clear()

        def completed(result):
            try:
                if active():
                    done(result)
            finally:
                clear()

        def cancelled():
            if active():
                stopped()
            clear()

        def launch(use_cpu):
            nonlocal cpu
            cpu = use_cpu
            if not active() or not still_current():
                job.cancel()
            thread = start_job_in_thread(job)
            app._retain_async_refs(job, thread)
            thread.finished.connect(lambda: app._release_async_refs(job, thread))
            thread.finished.connect(lambda: defer_async_job_dispose(job))

        job.completed.connect(completed)
        job.failed.connect(failed)
        job.cancelled.connect(cancelled)
        if progress:
            job.progress.connect(progress)
        job_id = app._submit_app_async_job(job, spec, launch)
        state = app.job_manager.get(job_id)
        return job if state is not None and state.status in {"queued", "running", "cancelling"} else None

    def _choose_saved_library(self) -> None:
        app = self.window
        if app._read_only_mode() or self._reconnect_job is not None:
            return
        folder = QFileDialog.getExistingDirectory(app, "Choose a ClusterLens Data Home or backup")
        if not folder:
            return
        source = Path(folder)
        self._reconnect_job = self._submit(
            JobSpec("Reading saved People libraries", origin="People", io_bound=True, source_reads=(folder,)),
            lambda _progress, _cancel, _cpu: inspect_saved_face_libraries(source),
            lambda libraries: self._map_saved_library(source, libraries),
            clear=self._finish_reconnect,
        )
        self.refresh_view()

    def _finish_reconnect(self) -> None:
        self._reconnect_job = None
        self.refresh_view()

    def _map_saved_library(self, source, libraries) -> None:
        app = self.window
        if not libraries:
            errorBox("Reconnect saved library", "No readable saved People library was found in this folder.", parent=app)
            return
        choices = [
            f"{_people_count(item.people)} · {counted(item.faces, 'face')} · {item.detector} + {item.embedder}"
            for item in libraries
        ]
        picked, accepted = QInputDialog.getItem(app, "Reconnect saved library", "Saved library", choices, editable=False)
        if not accepted:
            return
        library = libraries[choices.index(picked)]
        mappings: list[tuple[Path, Path]] = []
        old_suggestion = library.suggested_root
        while True:
            old, accepted = QInputDialog.getText(app, "Reconnect photo folders", "Previous photo folder", text=old_suggestion)
            if not accepted:
                return
            if not Path(old).is_absolute():
                errorBox("Reconnect photo folders", "Enter an absolute path for the previous photo folder.", parent=app)
                return
            suggested = Path(old) if Path(old).is_dir() else source.parent
            if suggested == source.parent and source.parent.name == "share" and source.parent.parent.name == ".local":
                previous_home = source.parents[2]
                relative = Path(old)
                if relative.is_relative_to(Path.home()):
                    archived = previous_home / relative.relative_to(Path.home())
                    if archived.is_dir():
                        suggested = archived
            new = QFileDialog.getExistingDirectory(app, f"Current location of {old}", str(suggested))
            if not new:
                return
            mappings.append((Path(old), Path(new)))
            if not confirmBox("Reconnect another folder?", "Add another folder mapping before previewing the library?", parent=app):
                break
            old_suggestion = ""
        QTimer.singleShot(0, lambda: self._preview_reconnect(source, library, tuple(mappings)))

    def _preview_reconnect(self, source, library, mappings) -> None:
        app = self.window
        if app._close_pending or app._read_only_mode():
            return
        destination = app._face_db_path_for_pipeline("global", "human", library.detector, library.embedder)
        external = app._face_model_root()
        local_assets = source / "cache" / "face_model_assets"

        def run(_progress, cancelled, _cpu):
            from app.services.face_search import resolve_face_detector_bundle, resolve_face_embedder_bundle

            for candidate in (external, str(local_assets)):
                try:
                    detector = resolve_face_detector_bundle(candidate, "human", library.detector)
                    embedder = resolve_face_embedder_bundle(candidate, "human", library.embedder)
                except ValueError:
                    continue
                if detector.available and embedder.available:
                    preview = preview_face_library_reconnect(library, mappings, cancel_check=cancelled)
                    occupied = any(item.database == destination for item in inspect_saved_face_libraries(destination.parent.parent))
                    return preview, candidate, occupied
            raise ValueError("Matching face models are unavailable. Install the saved library's model pair in Settings → Face Models and retry.")

        def done(result):
            preview, model_root, occupied = result
            description = (
                f"{_people_count(library.people)} · {counted(library.faces, 'face')}\n"
                f"{preview.reusable:,} photos ready · {preview.changed:,} need rescanning · {preview.unavailable:,} unavailable\n\n"
                + "\n".join(f"{old} → {new}" for old, new in preview.mappings)
                + ("\n\nReplace the current library with a recoverable backup?" if occupied else "\n\nOpen this saved library and add its photo folders?")
            )
            title = "Replace with recoverable backup?" if occupied else "Reconnect saved library?"
            dialog = QMessageBox(app)
            dialog.setWindowTitle(title)
            dialog.setText(description)
            go = dialog.addButton("Replace with backup" if occupied else "Reconnect library", QMessageBox.ButtonRole.AcceptRole)
            keep = dialog.addButton("Keep current" if occupied else "Cancel", QMessageBox.ButtonRole.RejectRole)
            dialog.setDefaultButton(keep)
            dialog.exec()
            if dialog.clickedButton() is go:
                QTimer.singleShot(0, lambda: self._activate_reconnected(preview, destination, model_root, occupied))

        self._reconnect_job = self._submit(
            JobSpec("Preparing face library reconnect", origin="People", io_bound=True,
                    source_reads=(str(source), *(str(new) for _, new in mappings)), data_home_read=True, model_cache_read=True),
            run, done, clear=self._finish_reconnect,
        )

    def _activate_reconnected(self, preview, destination, model_root, replace_existing) -> None:
        app = self.window
        if app._close_pending or app._read_only_mode():
            return

        def run(progress, cancelled, _cpu):
            progress(-1, "Verifying and reconnecting saved photo references…")
            backup = reconnect_face_library(preview, destination, replace_existing=replace_existing, cancel_check=cancelled)
            return ReconnectedLibrary(backup)

        def done(result):
            backup = result.backup
            library = preview.library
            app.settings_registry.set(app.settings_store, "faces/model_root", model_root)
            app.settings_registry.set(app.settings_store, "faces/default_detector/human", library.detector)
            app.settings_registry.set(app.settings_store, "faces/default_embedder/human", library.embedder)
            app.settings_registry.set(app.settings_store, "faces/pipeline_preferences/human", "")
            app.settings_store.sync()
            app._reload_face_services_from_settings()
            app.source_pane.set_active_roots((*app.source_pane.active_scope.roots, *(str(new) for _, new in preview.mappings)))
            app._activate_people_task("people")
            app._begin_startup_readiness_check()
            self._message = (
                f"Reconnected {_people_count(library.people)}. "
                f"{preview.changed:,} photos need rescanning · {preview.unavailable:,} unavailable."
            )
            if backup:
                app.footer_bar.set_status(f"Previous face library backup saved in {backup.parent.parent}.")
            self.invalidate_saved_counts()

        self._reconnect_job = self._submit(
            JobSpec("Reconnecting saved face library", origin="People", io_bound=True, data_home_write=True,
                    source_reads=(str(preview.library.database), *(str(new) for _, new in preview.mappings))),
            run, done, clear=self._finish_reconnect,
        )

    def write_names_to_photos(self, paths: list[str]) -> None:
        """Preview and write exactly the selected photos using separate jobs."""
        app = self.window
        service = app.face_service_global
        if self._export_job is not None or app._read_only_mode() or service is None or not paths:
            return
        selection = tuple(paths)

        def clear():
            self._export_job = None

        def preview_ready(preview):
            if not preview:
                app.footer_bar.set_status("The selected photos have no face names to write.")
                return
            dialog = QMessageBox(app)
            dialog.setWindowTitle("Write names to photos")
            dialog.setText(f"Write face names for {counted(len(preview), 'photo')}?")
            dialog.setInformativeText("Review the photo or XMP destination under Show Details.")
            dialog.setDetailedText("\n".join(
                f"{target} · {counted(len(updates), 'face region')}" for _, target, updates in preview
            ))
            dialog.setStandardButtons(QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
            dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
            if dialog.exec() == QMessageBox.StandardButton.Ok:
                QTimer.singleShot(0, lambda: self._write_confirmed_names(service, preview))

        self._export_job = self._submit(
            JobSpec("Previewing face name export", origin="People", io_bound=True, data_home_read=True, source_reads=selection),
            lambda _progress, _cancel, _cpu: service.preview_face_name_export(list(selection)),
            preview_ready, clear=clear,
        )

    def _write_confirmed_names(self, service, preview):
        app = self.window
        if app._read_only_mode() or service is not app.face_service_global:
            return

        def done(result):
            succeeded = result
            app.footer_bar.set_status(f"Wrote face names to {counted(succeeded, 'photo')}.")

        def clear():
            self._export_job = None

        # Partial writes are durable. Report their exact outcome to Jobs.
        def write(progress, cancelled, _cpu):
            succeeded, failures = service.export_face_names(preview, progress=progress, cancel_check=cancelled)
            if failures:
                raise ValueError(f"Wrote {counted(succeeded, 'photo')}.\n" + "\n".join(failures))
            return succeeded

        self._export_job = self._submit(
            JobSpec("Writing face names to photo metadata", origin="People", io_bound=True, data_home_read=True,
                    source_reads=tuple(path for path, _, _ in preview),
                    source_writes=tuple(target for _, target, _ in preview)),
            write, done, clear=clear,
        )
