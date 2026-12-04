from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PyQt6.QtCore import QCoreApplication, QEvent, QObject, QItemSelectionModel, QRect, QSettings, Qt, pyqtSignal
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QComboBox, QDialog, QLabel, QLineEdit, QPushButton, QToolButton, QWidget


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from apps.shared.runtime_support import activate_runtime_root
from apps.pyqt_production.identity import PRODUCTION_QSETTINGS_APP, PRODUCTION_QSETTINGS_ORG
from infra import settings as settings_mod
from ui.icons import themed_icon
from ui.list_models import ListEntry, PagedListEntryModel


APP = QApplication.instance() or QApplication([])


class UiUxAcceptanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._initial_top_level_widgets = set(APP.topLevelWidgets())
        self._runtime_env_snapshot = {
            key: os.environ.get(key)
            for key in ("CLUSTERLENS_RUNTIME_ROOT", "IMAGE_CLUSTERING_APP_DIR")
        }
        self._runtime_root_fixture = TemporaryDirectory()
        self.addCleanup(self._runtime_root_fixture.cleanup)
        os.environ["CLUSTERLENS_RUNTIME_ROOT"] = self._runtime_root_fixture.name
        os.environ["IMAGE_CLUSTERING_APP_DIR"] = self._runtime_root_fixture.name
        settings_mod._RUNTIME_BASE_DIR = None
        store = QSettings(PRODUCTION_QSETTINGS_ORG, PRODUCTION_QSETTINGS_APP)
        self._production_settings_snapshot = {
            key: store.value(key)
            for key in store.allKeys()
        }
        store.clear()
        store.setValue("runtime/preferred_mode", "cpu")
        store.setValue("workspace/default_view", "library")
        store.setValue("workspace/faces_mode", "basic")
        store.setValue("workspace/power_user_mode", False)
        store.setValue("setup/completed", True)
        store.sync()

    @staticmethod
    def _wait_for(predicate, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            APP.processEvents()
            if predicate():
                return
            time.sleep(0.005)
        APP.processEvents()
        if not predicate():
            raise AssertionError("Timed out waiting for UI state")

    def tearDown(self) -> None:
        for widget in [
            candidate
            for candidate in APP.topLevelWidgets()
            if candidate not in self._initial_top_level_widgets
        ]:
            try:
                self._close_widget(widget)
                widget.deleteLater()
            except RuntimeError:
                continue
        for _ in range(4):
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            APP.processEvents()
        settings_mod._RUNTIME_BASE_DIR = None
        for key, value in self._runtime_env_snapshot.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        store = QSettings(PRODUCTION_QSETTINGS_ORG, PRODUCTION_QSETTINGS_APP)
        store.clear()
        for key, value in self._production_settings_snapshot.items():
            store.setValue(key, value)
        store.sync()

    @staticmethod
    def _close_widget(widget) -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                if widget.close():
                    APP.processEvents()
                    APP.processEvents()
                    return
            except RuntimeError:
                return
            APP.processEvents()
            time.sleep(0.005)
        raise AssertionError("Timed out waiting for the application window to close")

    def test_minimum_screen_contract_accepts_landscape_and_portrait(self):
        from apps.pyqt_production.app import _screen_geometry_supported

        self.assertTrue(_screen_geometry_supported(QRect(0, 0, 1280, 720)))
        self.assertTrue(_screen_geometry_supported(QRect(0, 0, 720, 1280)))
        self.assertFalse(_screen_geometry_supported(QRect(0, 0, 1279, 719)))

    def test_ui_verifier_negative_controls_reject_disabled_clipping_and_missing_names(self):
        from scripts.verify_ui_redesign import (
            _clipped_controls,
            _contrast_validation,
            _coverage_validation,
            _focus_validation,
            _primary_viewport_validation,
        )

        owner = QWidget()
        owner.resize(220, 100)
        clipped = QPushButton("Disabled action whose complete label must remain readable", owner)
        clipped.setGeometry(10, 10, 80, 28)
        clipped.setEnabled(False)
        clipped_field = QLineEdit(owner)
        clipped_field.setPlaceholderText("Clipped field")
        clipped_field.setStyleSheet("QLineEdit { min-height: 0px; padding: 0px; }")
        clipped_field.setGeometry(100, 10, 110, 8)
        unnamed = QLabel("", owner)
        unnamed.setGeometry(10, 50, 80, 20)
        owner.show()
        APP.processEvents()
        try:
            failures = _clipped_controls(owner)
            self.assertEqual(2, len(failures))
            self.assertEqual(
                {"Disabled action whose complete label must remain readable", "Clipped field"},
                {failure["text"] for failure in failures},
            )

            validation = _focus_validation(
                [{"class": "QPushButton", "name": "", "text": "", "accessible_name": ""}],
                [{"class": "QPushButton", "name": "", "text": "", "accessible_name": ""}],
            )
            self.assertFalse(validation["valid"])
            self.assertEqual([{"class": "QPushButton", "name": ""}], validation["missing_meaningful_name"])

            incomplete = _focus_validation(
                [{"class": "QPushButton", "name": "first", "text": "First", "accessible_name": ""}],
                [
                    {"class": "QPushButton", "name": "first", "text": "First", "accessible_name": ""},
                    {"class": "QPushButton", "name": "second", "text": "Second", "accessible_name": ""},
                ],
            )
            self.assertFalse(incomplete["valid"])
            self.assertEqual("second", incomplete["missing_from_traversal"][0]["name"])

            changing_label = _focus_validation(
                [{"class": "QPushButton", "name": "groupPhotosButton", "text": "Group 3 photos", "accessible_name": ""}],
                [{"class": "QPushButton", "name": "groupPhotosButton", "text": "Group photos", "accessible_name": ""}],
            )
            self.assertTrue(changing_label["valid"])

            coverage = _coverage_validation(("library", "people", "tools"), ("library", "tools"))
            self.assertFalse(coverage["valid"])
            self.assertEqual(["people"], coverage["missing"])

            viewport = _primary_viewport_validation(
                {"primary_search": {"visible": True, "contained": False}},
                ("primary_search",),
            )
            self.assertFalse(viewport["valid"])
            self.assertEqual("primary_search", viewport["failures"][0]["locator"])

            contrast = _contrast_validation(
                [
                    {
                        "locator": "selected_cluster_text",
                        "foreground": "#777777",
                        "background": "#808080",
                        "minimum": 4.5,
                    }
                ]
            )
            self.assertFalse(contrast["valid"])
            self.assertEqual("selected_cluster_text", contrast["pairs"][0]["locator"])
        finally:
            owner.close()

    def test_advanced_backend_focus_remains_reachable_after_scrolling(self):
        from ui.mode_panes import ClusteringOptionsPane

        pane = ClusteringOptionsPane(option_scope="production")
        pane.resize(900, 600)
        pane.show()
        self.addCleanup(self._close_widget, pane)
        tab_index = pane.technical_panel.indexOf(pane.technical_panel.widget(1))
        pane.technical_panel.setCurrentIndex(tab_index)
        APP.processEvents()
        scroll_area = pane.technical_panel.currentWidget()
        hdbscan = pane.backend_checkboxes["hdbscan"]
        graph = pane.backend_checkboxes["graph"]
        scroll_area.ensureWidgetVisible(hdbscan)
        APP.processEvents()

        hdbscan.setFocus(Qt.FocusReason.OtherFocusReason)
        APP.processEvents()
        self.assertIs(APP.focusWidget(), hdbscan)
        QTest.keyClick(hdbscan, Qt.Key.Key_Tab)
        APP.processEvents()
        self.assertIs(APP.focusWidget(), graph)
        QTest.keyClick(graph, Qt.Key.Key_Backtab)
        APP.processEvents()
        self.assertIs(APP.focusWidget(), hdbscan)
        pane.close()

    def test_people_routes_have_named_reachable_keyboard_controls(self):
        from scripts.verify_ui_redesign import _focus_entry, _focusable_controls
        from ui.search_pane import SearchPane

        pane = SearchPane(
            enabled_tabs=["All Faces", "Face Library", "Face Search", "Identities"],
            external_results=False,
        )
        pane.resize(1280, 720)
        pane.show()
        try:
            for tab_index in range(pane.tabs.count()):
                with self.subTest(route=pane.tabs.tabText(tab_index)):
                    pane.tabs.setCurrentIndex(tab_index)
                    APP.processEvents()
                    expected = _focusable_controls(pane)
                    self.assertTrue(expected)
                    unnamed = [
                        _focus_entry(control)
                        for control in expected
                        if not _focus_entry(control)["accessible_name"].strip()
                        and not _focus_entry(control)["text"].strip()
                    ]
                    self.assertEqual([], unnamed)

                    expected_ids = {id(control) for control in expected}
                    observed_ids: set[int] = set()
                    expected[0].setFocus(Qt.FocusReason.OtherFocusReason)
                    for _index in range(max(16, len(expected) * 3)):
                        focused = pane.focusWidget()
                        if focused in expected:
                            observed_ids.add(id(focused))
                        QTest.keyClick(focused or pane, Qt.Key.Key_Tab)
                    self.assertEqual(
                        expected_ids,
                        observed_ids,
                        [_focus_entry(control) for control in expected if id(control) not in observed_ids],
                    )

                    expected[0].setFocus(Qt.FocusReason.OtherFocusReason)
                    before_backtab = pane.focusWidget()
                    QTest.keyClick(pane.focusWidget() or pane, Qt.Key.Key_Backtab)
                    after_backtab = pane.focusWidget()
                    self.assertIsNotNone(after_backtab)
                    self.assertIsNot(after_backtab, before_backtab)
                    self.assertTrue(pane.isAncestorOf(after_backtab))
                    self.assertTrue(after_backtab.isEnabled())
                    pane.tabs.tabBar().setFocus(Qt.FocusReason.OtherFocusReason)
                    APP.processEvents()
        finally:
            focused = APP.focusWidget()
            if focused is not None and pane.isAncestorOf(focused):
                focused.clearFocus()
            pane.close()
            pane.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            APP.processEvents()

    def test_idle_header_is_bounded_and_legacy_controls_are_excluded(self):
        from apps.pyqt_production.app import ProductionClusterApp

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"IMAGE_CLUSTERING_APP_DIR": tmp}, clear=False):
            settings_mod._RUNTIME_BASE_DIR = None
            window = ProductionClusterApp(activate_runtime_root("UiUxHeaderTest"))
            self.addCleanup(self._close_widget, window)
            self._wait_for(lambda: window._storage_usage_thread is None)
            header = window.findChild(QWidget, "applicationHeader")
            direct = [
                widget for widget in header.findChildren(
                    QWidget,
                    options=Qt.FindChildOption.FindDirectChildrenOnly,
                )
                if isinstance(widget, (QPushButton, QToolButton, QComboBox))
            ]
            visible_focus_controls = [
                widget for widget in direct
                if not widget.isHidden() and widget.focusPolicy() != Qt.FocusPolicy.NoFocus
            ]

            self.assertLessEqual(len(visible_focus_controls), 9)
            labels = [
                widget.currentText() if isinstance(widget, QComboBox) else widget.text()
                for widget in visible_focus_controls
            ]
            active_mode = window.mode_selector.currentText()
            self.assertIn(active_mode, {"Basic", "Advanced"})
            for label in ("Library", "Organize", "People", "Tools", "Settings"):
                self.assertIn(label, labels)
            for legacy_label in ("Clustering", "Faces", "Names", "Tags"):
                self.assertNotIn(legacy_label, labels)
            self.assertNotIn(active_mode, labels)
            self.assertTrue(window.mode_selector.isHidden())
            self.assertIs(window.jobs_widget.jobs_btn, window.view_button.nextInFocusChain())
            self.assertIs(window.runtime_badge, window.jobs_widget.jobs_btn.nextInFocusChain())
            self.assertIs(window.settings_button, window.runtime_badge.nextInFocusChain())
            window.source_pane.set_active_roots((tmp,))
            window.set_active_workspace("clustering")
            self.assertFalse(window.organize_options_button.isHidden())
            self.assertEqual("Options", window.organize_options_button.text())
            window.organize_options_button.click()
            APP.processEvents()
            self.assertTrue(window.organize_workspace_button.isChecked())
            self.assertTrue(window.mode_selector.isHidden())
            self.assertEqual("advanced", window._clustering_mode)
            self.assertEqual("Options", window.organize_options_button.text())
            self.assertTrue(window.organize_basic_action.isVisible())
            window.organize_basic_action.trigger()
            self.assertEqual("basic", window._clustering_mode)
            self.assertTrue(all(widget.isHidden() for widget in (
                window.source_toggle,
                window.controls_toggle,
                window.details_toggle,
            )))
            self._close_widget(window)

    def test_advanced_organize_keeps_photos_and_grouping_available_with_collapsed_options(self):
        from apps.pyqt_production.app import ProductionClusterApp
        from PIL import Image

        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Pictures"
            other_folder = Path(tmp) / "More pictures"
            folder.mkdir()
            other_folder.mkdir()
            photos = [str(folder / f"{index}.jpg") for index in range(2)]
            other_photo = str(other_folder / "outside.jpg")
            for path in [*photos, other_photo]:
                Image.new("RGB", (8, 8)).save(path)
            window = ProductionClusterApp(activate_runtime_root("AdvancedOrganizeControlsTest"))
            try:
                window.source_pane.set_active_roots((str(folder), str(other_folder)))
                window.set_active_workspace("clustering")
                window.show()
                window.organize_options_button.click()
                self.assertIs(window.clustering_gallery_stack.currentWidget(), window.photo_gallery)
                self._wait_for(lambda: set(window.photo_gallery.selected_or_all_paths()) == {*photos, other_photo})
                window._readiness_clustering_models = ("siglip",)
                with patch.object(window, "_begin_startup_readiness_check") as refresh:
                    preset = window.clustering_pane.preset_combo
                    preset.setCurrentIndex(preset.findData("fast_preview"))
                    self._wait_for(lambda: refresh.called)
                    refresh.assert_called_once_with(clustering_models=("fast_preview",))
                backends = window.clustering_pane.backend_checkboxes
                backends["hdbscan"].setChecked(True)
                backends["cosine-kmeans"].setChecked(False)
                window.clustering_pane.recursive_checkbox.setChecked(False)
                window._startup_readiness_report = SimpleNamespace(
                    clustering_ready=True, clustering_models=("fast_preview",), clustering_message="Ready.",
                    execution_policy=SimpleNamespace(cuda_required_unavailable=False),
                    face_ready=False, face_message="",
                )
                window._apply_startup_workflow_gate()
                window.clustering_pane.hide_requested.emit()
                window.cluster_pane.hide_requested.emit()
                self.assertTrue(window.clustering_pane.isHidden())
                self.assertTrue(window.advanced_group_button.isVisible())
                self.assertTrue(window.advanced_group_button.isEnabled())
                picker = window.organize_folder_picker
                self.assertTrue(picker.isVisible())
                self.assertEqual("", picker.currentData())
                picker.setCurrentIndex(picker.findData(str(folder)))
                window.tags_pane.set_filter(["saved tag"], "All")
                self.assertEqual(["saved tag"], window.tags_pane.selected_filter_tags())
                with patch.object(window, "_start_request_preflight") as start:
                    window.advanced_group_button.click()
                    request = start.call_args.args[0]
                    self.assertEqual(["fast_preview"], request.embedding_models)
                    self.assertEqual(8, request.num_clusters)
                    self.assertEqual(["hdbscan"], request.clustering_backends)
                    self.assertFalse(request.recursive)
                    self.assertFalse(request.automatic_grouping)
                    self.assertEqual([str(folder)], request.source_roots)
                    self.assertEqual([], request.tag_filter)
                    self.assertCountEqual((str(folder), str(other_folder)), window.source_pane.active_scope.roots)
                    window._run_tag_filter_from_tags_workspace(["saved tag"], "All")
                    tag_request = start.call_args.args[0]
                    self.assertCountEqual([str(folder), str(other_folder)], tag_request.source_roots)
                    self.assertEqual(["saved tag"], tag_request.tag_filter)
                    window._run_saved_clustering_filter({"tags": ["saved tag"]})
                    self.assertEqual(["saved tag"], start.call_args.args[0].tag_filter)
                with (
                    patch.object(window, "_confirm_large_folder_if_needed", return_value=True),
                    patch.object(window, "_prepare_request_model_downloads", side_effect=lambda prepared: prepared),
                    patch.object(window, "_start_request_with_assets", return_value=True) as start_worker,
                ):
                    window._start_request_preflight(request)
                    self._wait_for(lambda: start_worker.called)
                    self.assertEqual(photos, start_worker.call_args.args[0].source_paths)
                window._set_running_state(False)
                window._on_clustering_progress(40, "Fixture analysis")
                self.assertTrue(window.photo_gallery.grouping_progress.isVisible())
                self.assertTrue(window.photo_gallery.cancel_grouping_button.isVisible())
                key = "fast_preview::semantic::cosine-kmeans"
                window.cluster_data = {key: {-1: [photos[1]], 0: [photos[0]]}}
                window.cluster_pane.update_clusters(window.cluster_data)
                selection = window.cluster_pane.select_default_cluster()
                self.assertEqual((key, 0), selection)
                window.update_gallery(*selection)
                self.assertIs(window.clustering_gallery_stack.currentWidget(), window.gallery_pane)
                self.assertTrue(window.photo_gallery.cancel_grouping_button.isVisible())
                self.assertTrue(window.organize_groups_action.isVisible())
                window.organize_groups_action.trigger()
                self.assertTrue(window.cluster_right_splitter.isVisible())
                self.assertTrue(window.organize_options_button.isVisible())
                window.organize_options_button.click()
                self.assertTrue(window.clustering_pane.isVisible())
                window.photo_gallery.set_grouping_stage("")
                self.assertTrue(window.photo_gallery.back_to_folder_button.isVisible())
                window.photo_gallery.back_to_folder_button.click()
                self.assertIs(window.clustering_gallery_stack.currentWidget(), window.photo_gallery)
                self.assertEqual("advanced", window._clustering_mode)
                for path in photos:
                    Path(path).unlink()
                folder.rmdir()
                window._start_request_preflight(request)
                self._wait_for(lambda: "Folder unavailable" in window.photo_gallery.grouping_detail.toolTip())
                window._apply_photo_folder_availability((str(folder),), rediscover=False)
                self.assertEqual(str(folder), picker.currentData())
                self.assertIn("unavailable", picker.currentText())
                self.assertIn("Folder unavailable", window.photo_gallery.grouping_detail.toolTip())
                self.assertFalse(window.advanced_group_button.isEnabled())
                picker.setCurrentIndex(picker.findData(""))
                self.assertTrue(window.advanced_group_button.isEnabled())
            finally:
                self._close_widget(window)

    def test_four_workspace_shell_exposes_contextual_sections(self):
        from apps.pyqt_production.app import ProductionClusterApp

        def sections(window):
            return [window.workspace_subnav.tabText(index) for index in range(window.workspace_subnav.count())]

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"IMAGE_CLUSTERING_APP_DIR": tmp}, clear=False):
            settings_mod._RUNTIME_BASE_DIR = None
            window = ProductionClusterApp(activate_runtime_root("UiUxWorkspaceShellTest"))
            self.addCleanup(self._close_widget, window)
            self._wait_for(lambda: window._storage_usage_thread is None)
            window.source_pane.set_active_roots((tmp,))

            window.set_active_workspace("library")
            window.resize(1280, 720)
            window.show()
            APP.processEvents()
            self.assertEqual(["All Photos", "Timeline", "Search"], sections(window))
            window.workspace_subnav.setFocus(Qt.FocusReason.OtherFocusReason)
            QTest.keyClick(window.workspace_subnav, Qt.Key.Key_Tab)
            self.assertIsNot(window.workspace_subnav, window.focusWidget())
            QTest.keyClick(window.focusWidget(), Qt.Key.Key_Backtab)
            self.assertIs(window.workspace_subnav, window.focusWidget())
            window.workspace_subnav.setCurrentIndex(sections(window).index("Timeline"))
            window.library_pane.search_field.setText("portrait")
            window.library_pane.search_button.click()
            self.assertIs(window.library_pane.tabs.currentWidget(), window.library_pane.search_page)
            self.assertEqual("Search", sections(window)[window.workspace_subnav.currentIndex()])
            self._wait_for(lambda: window.library_pane._search_matches is not None)
            window.workspace_subnav.setFocus()
            QTest.keyClick(window.workspace_subnav, Qt.Key.Key_Left)
            QTest.keyClick(window.workspace_subnav, Qt.Key.Key_Left)
            self.assertIs(window.library_pane.tabs.currentWidget(), window.library_pane.all_photos_page)
            window.set_active_workspace("organize")
            self.assertEqual(["Photos", "Tags", "Descriptions"], sections(window))
            window.set_active_workspace("people_cleanup")
            self.assertEqual(["People", "Review", "Find"], sections(window))
            self.assertEqual("Review", window.workspace_subnav.tabText(window.workspace_subnav.currentIndex()))
            self.assertTrue(window.people_options.isVisible())

            def option(text):
                window._populate_people_options()
                return next(action for action in window.people_options_menu.actions() if action.text() == text)

            option("Inspect detections").trigger()
            self.assertEqual("faces", window._active_workspace)
            try:
                self._wait_for(lambda: window.faces_pane is not None)
            except AssertionError:
                self.fail(str([(job.label, job.status, job.error) for job in window.job_manager.history()]))
            self.assertEqual("detect", window.faces_pane._current_people_section())
            window.workspace_subnav.setCurrentIndex(sections(window).index("People"))
            option("Unnamed faces").trigger()
            self.assertEqual("unlabeled", window.faces_pane.face_album_label_filter_combo.currentData())
            window.workspace_subnav.setCurrentIndex(sections(window).index("Find"))
            self.assertEqual("find", window.faces_pane._current_people_section())
            window.workspace_subnav.setFocus()
            QTest.keyClick(window.workspace_subnav, Qt.Key.Key_Left)
            self.assertEqual("Review", window.workspace_subnav.tabText(window.workspace_subnav.currentIndex()))
            option("Review name suggestions").trigger()
            self.assertEqual("people_cleanup", window._active_workspace)

            window.set_active_workspace("tools")
            self.assertEqual(["Duplicates", "Rename && Metadata", "Recovery"], sections(window))
            self.assertIs(window.workspace_stack.currentWidget(), window.library_pane)
            self.assertEqual("Tools", window.library_pane.workspace_title.text())
            self.assertTrue(window.tools_workspace_button.isChecked())
            self._close_widget(window)

    def test_people_opt_in_resumes_when_models_are_ready_and_limits_refresh_to_approved_folders(self):
        from PIL import Image
        from threading import Event

        from infra.cancel import Cancelled

        from apps.pyqt_production.app import ProductionClusterApp
        from app.services.face_search import FaceIndexService
        from infra.runtime import ExecutionPolicy

        runtime = Path(self._runtime_root_fixture.name)
        first, second = (runtime / name for name in ("first-photos", "second-photos"))
        for folder in (first, second):
            folder.mkdir()
            Image.new("RGB", (80, 80), "white").save(folder / "test.png")
        window = ProductionClusterApp(activate_runtime_root("UiPeopleScanConsent"))
        self.addCleanup(self._close_widget, window)
        workflow = window.people_workflow
        from dataclasses import replace
        window.system_resources = replace(window.system_resources, available_memory_bytes=4 * 1024**3)
        scans: list[tuple[str, ...]] = []

        def scan(paths, *, progress_callback, cancel_check):
            scans.append(tuple(paths))
            progress_callback(100, "1/1 images, faces=0")
            return {"images_done": len(paths), "images_total": len(paths), "faces_indexed": 0}

        policy = ExecutionPolicy(preferred_mode="cpu")
        report = SimpleNamespace(
            face_ready=False, face_message="Install FaceNet.", execution_policy=policy,
            face_detector_id="mtcnn_builtin", face_embedder_id="vggface2_builtin",
        )
        with patch.object(window, "_begin_startup_readiness_check"), patch.object(FaceIndexService, "index_paths", side_effect=scan):
            window.source_pane.set_active_roots((str(first),))
            window._activate_people_task("people")
            window.show()
            self._wait_for(lambda: len(workflow._paths) == 1)
            window._startup_readiness_report = report
            workflow.refresh_view()
            self.assertTrue(workflow.existing_models.isVisible())
            self.assertIn("font-weight: 700", workflow.summary.styleSheet())
            with patch("apps.pyqt_production.people_workflow.confirmBox", return_value=True) as approved:
                workflow.primary.click()
                approved.assert_called_once()
            self.assertEqual([], scans)
            report.face_ready = True
            workflow.maybe_scan()
            self._wait_for(lambda: len(scans) == 1 and workflow._scan_job is None)
            self.assertIn("No faces found.", workflow.summary.text())
            self.assertIn(str(first), window.settings_store.value("workspace/face_scan_consent_v1"))

            scanning = Event()

            def wait_for_stop(_paths, *, progress_callback, cancel_check):
                progress_callback(37, "176/480 images, indexed 308 face(s), writing durable batches [CUDA ONNX · decode 8]")
                scanning.set()
                deadline = time.monotonic() + 5.0
                while not cancel_check() and time.monotonic() < deadline:
                    time.sleep(0.01)
                if cancel_check():
                    raise Cancelled()
                raise AssertionError("Stop was not forwarded to the face scan")

            with patch.object(FaceIndexService, "index_paths", side_effect=wait_for_stop):
                workflow.request_scan()
                self._wait_for(scanning.is_set)
                self._wait_for(lambda: workflow.summary.text() == "Scanning 176 of 480 photos · 308 faces found · GPU")
                self.assertTrue(workflow.stop.isVisible())
                self.assertEqual(workflow.summary.geometry().center().y(), workflow.stop.geometry().center().y())
                workflow.stop.click()
                self._wait_for(lambda: workflow._scan_job is None)
                self.assertEqual("Continue scan", workflow.primary.text())
                self.assertIn("Completed scans are saved", workflow.summary.text())
            workflow.primary.click()
            self._wait_for(lambda: len(scans) == 2 and workflow._scan_job is None)

            window.source_pane.set_active_roots((str(first), str(second)))
            self._wait_for(lambda: len(scans) == 3 and workflow._scan_job is None)
            self.assertEqual([(str(first / "test.png"),)] * 3, scans)
            window._populate_people_options()
            next(a for a in window.people_options_menu.actions() if a.text() == "Pause automatic scans").trigger()
            self.assertEqual("Continue scan", workflow.primary.text())
            workflow.maybe_scan()
            self.assertIsNone(workflow._scan_job)

            # Resume one folder on a constrained CPU. No inference runs until the
            # user accepts the exact candidate count.
            window.source_pane.set_active_roots((str(first),))
            self._wait_for(lambda: len(workflow._paths) == 1)
            window.system_resources = replace(window.system_resources, available_memory_bytes=256 * 1024**2)
            workflow.primary.click()
            self._wait_for(lambda: workflow._cpu_pending is not None and workflow._scan_job is None)
            self.assertEqual("Scan 1 photo on CPU", workflow.primary.text())
            self.assertEqual(3, len(scans))
            workflow.primary.click()
            self._wait_for(lambda: len(scans) == 4 and workflow._scan_job is None)
        self._close_widget(window)

    def test_small_machine_scan_confirmation_does_not_create_automatic_consent(self):
        from apps.pyqt_production.app import ProductionClusterApp
        from app.path_scope import PathScope

        photo_root = Path(self._runtime_root_fixture.name) / "manual-photos"
        photo_root.mkdir()
        window = ProductionClusterApp(activate_runtime_root("UiSmallMachinePeopleConsent"))
        self.addCleanup(self._close_widget, window)
        workflow = window.people_workflow
        window.performance_profile = SimpleNamespace(name="small_machine")
        window.source_pane.set_active_roots((str(photo_root),))
        scope = PathScope((str(photo_root),))
        workflow._scope = scope
        workflow._consent = {"/previously-approved": "approved"}
        consent_key = "workspace/face_scan_consent_v1"
        window.settings_store.setValue(consent_key, json.dumps(workflow._consent, sort_keys=True))
        with patch("apps.pyqt_production.people_workflow.confirmBox", return_value=True) as confirmation, patch.object(
            workflow, "maybe_scan"
        ) as start_scan:
            workflow.request_scan()

        self.assertIn("once", confirmation.call_args.args[0])
        self.assertEqual(scope, workflow._manual_scan_scope)
        self.assertEqual({"/previously-approved": "approved"}, json.loads(window.settings_store.value(consent_key)))
        start_scan.assert_called_once_with(foreground=True)

    def test_saved_face_counts_guide_review_without_a_scan_or_model_install(self):
        import sqlite3
        from apps.pyqt_production.app import ProductionClusterApp

        runtime = Path(self._runtime_root_fixture.name)
        folder = runtime / "photos"
        folder.mkdir()
        database = runtime / "saved.db"
        with sqlite3.connect(database) as db:
            db.execute("CREATE TABLE face_index(image_path TEXT, face_index INTEGER, hidden INTEGER)")
            db.execute("CREATE TABLE face_labels(image_path TEXT, face_index INTEGER, person_name TEXT)")
            db.executemany("INSERT INTO face_index VALUES (?, 0, 0)", [(str(folder / "a.jpg"),), ("/outside.jpg",)])
        window = ProductionClusterApp(activate_runtime_root("SavedReviewHome"))
        self.addCleanup(self._close_widget, window)
        window.source_pane.set_active_roots((str(folder),))
        window.set_active_workspace("names")
        self._wait_for(lambda: window.names_pane is not None)
        workflow = window.people_workflow
        with patch.object(window.face_service_global, "db_path", database):
            workflow.invalidate_saved_counts()
            self._wait_for(lambda: workflow.primary.text() == "Review 1 unnamed face")
            self.assertIsNone(workflow._scan_job)
            self.assertEqual({}, workflow._consent)
            with patch.object(window, "_activate_people_task") as activate:
                workflow.primary.click()
                activate.assert_called_once_with("review_name")
        self._close_widget(window)

    def test_add_folder_and_workflow_download_progress_follow_the_visible_workspace(self):
        from apps.pyqt_production.app import ProductionClusterApp

        runtime = Path(self._runtime_root_fixture.name)
        first, second = runtime / "first", runtime / "second"
        first.mkdir()
        second.mkdir()
        window = ProductionClusterApp(activate_runtime_root("FolderAndModelProgress"))
        self.addCleanup(self._close_widget, window)
        window.source_pane.set_active_roots((str(first),))
        window.set_active_workspace("clustering")
        window.show()
        with patch("apps.pyqt_production.app.QFileDialog.getExistingDirectory", return_value=str(second)):
            window.add_folder_button.click()
        self.assertEqual((str(first),), window.source_pane.active_roots)
        self.assertEqual("1 to add · 0 to remove", window.source_pane.draft_summary_label.text())
        window.source_pane.apply_draft_button.click()
        self.assertEqual({str(first), str(second)}, set(window.source_pane.active_scope.roots))
        self.assertEqual("clustering", window._active_workspace)
        window._edit_active_roots()
        window.source_pane.select_root(str(first))
        window.source_pane.remove_scope_button.click()
        self.assertEqual("0 to add · 1 to remove", window.source_pane.draft_summary_label.text())
        self.assertEqual({str(first), str(second)}, set(window.source_pane.active_scope.roots))
        window.source_pane.discard_draft_button.click()
        self.assertFalse(window.source_pane.has_dirty_draft)
        job = window.job_manager.register_job("Installing face inference pack", origin="Settings")
        self.assertFalse(window.task_download_progress.isVisible())
        window.set_active_workspace("people")
        self.assertTrue(window.task_download_progress.isVisible())
        self.assertEqual(0, window.task_download_progress.maximum())
        window.job_manager.update(job, progress=47, text="Receiving model weights")
        self.assertEqual((47, 100), (window.task_download_progress.value(), window.task_download_progress.maximum()))
        window.job_manager.finish(job, "failed")
        self.assertFalse(window.task_download_progress.isVisible())
        self._close_widget(window)

    def test_people_workspace_state_persists_through_production_reconstruction(self):
        from apps.pyqt_production.app import ProductionClusterApp

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"IMAGE_CLUSTERING_APP_DIR": tmp}, clear=False):
            settings_mod._RUNTIME_BASE_DIR = None
            first = ProductionClusterApp(activate_runtime_root("UiUxPeopleStateRestartTest"))
            self._wait_for(lambda: first._storage_usage_thread is None)
            first.source_pane.set_active_roots((tmp,))
            first.set_active_workspace("faces")
            self._wait_for(lambda: first.faces_pane is not None)
            first.faces_pane.activate_people_section("find")
            first.faces_pane._set_face_walkthrough_visible(False)
            first.faces_pane._set_expander_state(
                first.faces_pane.face_find_options_toggle,
                first.faces_pane.face_find_options_panel,
                True,
            )
            self._close_widget(first)

            stored = QSettings(PRODUCTION_QSETTINGS_ORG, PRODUCTION_QSETTINGS_APP).value(
                "workspace/people_state_v1", ""
            )
            self.assertIn('"active_route": "find"', str(stored))

            settings_mod._RUNTIME_BASE_DIR = None
            second = ProductionClusterApp(activate_runtime_root("UiUxPeopleStateRestartTest"))
            self.addCleanup(self._close_widget, second)
            self._wait_for(lambda: second.faces_pane is not None)
            self.assertEqual("find", second.faces_pane._current_people_section())
            self.assertTrue(second.faces_pane.face_walkthrough_panel.isHidden())
            self.assertTrue(second.faces_pane.face_find_options_toggle.isChecked())
            self._close_widget(second)

    def test_production_people_workspace_state_rejects_malformed_schema_without_startup_failure(self):
        from types import SimpleNamespace
        from apps.pyqt_production.app import ProductionClusterApp

        for raw in (
            "not-json",
            '{"state_version":"malformed","active_route":"identities"}',
            {"state_version": 99, "active_route": "identities"},
            ["not", "an", "object"],
        ):
            fake = SimpleNamespace(settings_store=SimpleNamespace(value=lambda *_args, _raw=raw: _raw))
            self.assertEqual({}, ProductionClusterApp._load_people_workspace_state(fake))

    def test_production_people_workspace_state_migrates_supported_unversioned_schema_once(self):
        from types import SimpleNamespace
        from apps.pyqt_production.app import (
            LEGACY_PEOPLE_WORKSPACE_STATE_KEY,
            PEOPLE_WORKSPACE_STATE_KEY,
            ProductionClusterApp,
        )

        class FakeSettings:
            def __init__(self):
                self.values = {
                    LEGACY_PEOPLE_WORKSPACE_STATE_KEY: json.dumps(
                        {
                            "route": "search",
                            "walkthrough_dismissed": True,
                            "find_options_expanded": True,
                            "identity_management_expanded": False,
                            "result_paths": ["/must/not/migrate.jpg"],
                        }
                    )
                }
                self.sync_count = 0

            def value(self, key, default=None):
                return self.values.get(key, default)

            def setValue(self, key, value):
                self.values[key] = value

            def remove(self, key):
                self.values.pop(key, None)

            def sync(self):
                self.sync_count += 1

        settings = FakeSettings()
        fake = SimpleNamespace(settings_store=settings)
        migrated = ProductionClusterApp._load_people_workspace_state(fake)
        self.assertEqual(1, migrated["state_version"])
        self.assertEqual("find", migrated["active_route"])
        self.assertTrue(migrated["face_walkthrough_dismissed"])
        self.assertTrue(migrated["face_find_options_expanded"])
        self.assertFalse(migrated["face_identity_management_expanded"])
        self.assertNotIn("result_paths", migrated)
        self.assertNotIn(LEGACY_PEOPLE_WORKSPACE_STATE_KEY, settings.values)
        self.assertEqual(migrated, json.loads(settings.values[PEOPLE_WORKSPACE_STATE_KEY]))
        self.assertEqual(1, settings.sync_count)

    def test_people_workspace_state_survives_missing_and_changed_roots(self):
        from apps.pyqt_production.app import ProductionClusterApp

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"IMAGE_CLUSTERING_APP_DIR": tmp}, clear=False):
            runtime_name = "UiUxPeopleStateChangedRootTest"
            missing_root = Path(tmp) / "removed-root"
            changed_root = Path(tmp) / "changed-root"
            missing_root.mkdir()
            changed_root.mkdir()

            settings_mod._RUNTIME_BASE_DIR = None
            first = ProductionClusterApp(activate_runtime_root(runtime_name))
            self._wait_for(lambda: first._storage_usage_thread is None)
            first.source_pane.set_active_roots((str(missing_root),))
            first.set_active_workspace("faces")
            self._wait_for(lambda: first.faces_pane is not None)
            first.faces_pane.activate_people_section("find")
            first.faces_pane._set_face_walkthrough_visible(False)
            self._close_widget(first)
            missing_root.rmdir()

            settings_mod._RUNTIME_BASE_DIR = None
            second = ProductionClusterApp(activate_runtime_root(runtime_name))
            self.addCleanup(self._close_widget, second)
            second.set_active_workspace("faces")
            self._wait_for(lambda: second.faces_pane is not None)
            self.assertEqual((str(missing_root),), second.source_pane.active_scope.roots)
            self.assertEqual("find", second.faces_pane._current_people_section())
            self.assertTrue(second.faces_pane.face_walkthrough_panel.isHidden())

            second.source_pane.set_active_roots((str(changed_root),))
            APP.processEvents()
            self.assertEqual((str(changed_root),), second.source_pane.active_scope.roots)
            self.assertEqual(str(changed_root), second.faces_pane.face_folder_path.text())
            self.assertEqual("find", second.faces_pane._current_people_section())
            self._close_widget(second)

    def test_people_workspace_state_survives_independent_process_restart(self):
        child_code = r'''
import os
from pathlib import Path
import time

from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication

from apps.shared.runtime_support import activate_runtime_root

layout = activate_runtime_root("UiUxPeopleStateSubprocessTest")
from apps.pyqt_production.app import ProductionClusterApp
from apps.pyqt_production.identity import PRODUCTION_QSETTINGS_APP, PRODUCTION_QSETTINGS_ORG

app = QApplication.instance() or QApplication([])
store = QSettings(PRODUCTION_QSETTINGS_ORG, PRODUCTION_QSETTINGS_APP)
store.setValue("runtime/preferred_mode", "cpu")
store.setValue("setup/completed", True)
store.sync()

def wait_for(predicate, timeout_s=12.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.005)
    raise RuntimeError("timed out waiting for child UI state")

def close_window(window):
    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline:
        if window.close():
            app.processEvents()
            app.processEvents()
            return
        app.processEvents()
        time.sleep(0.005)
    raise RuntimeError("timed out closing child window")

window = ProductionClusterApp(layout)
wait_for(lambda: window._storage_usage_thread is None)
root = Path(os.environ["CLUSTERLENS_RESTART_FIXTURE_ROOT"])
root.mkdir(parents=True, exist_ok=True)
window.source_pane.set_active_roots((str(root),))
window.set_active_workspace("faces")
wait_for(lambda: window.faces_pane is not None)
if os.environ["CLUSTERLENS_RESTART_PHASE"] == "write":
    window.faces_pane.activate_people_section("find")
    window.faces_pane._set_face_walkthrough_visible(False)
    window.faces_pane._set_expander_state(
        window.faces_pane.face_find_options_toggle,
        window.faces_pane.face_find_options_panel,
        True,
    )
    close_window(window)
    print("PEOPLE_STATE_WRITE_OK")
else:
    assert window.faces_pane._current_people_section() == "find"
    assert window.faces_pane.face_walkthrough_panel.isHidden()
    assert window.faces_pane.face_find_options_toggle.isChecked()
    close_window(window)
    print("PEOPLE_STATE_READ_OK")
'''
        with TemporaryDirectory() as tmp:
            environment = os.environ.copy()
            environment.update(
                {
                    "CLUSTERLENS_RUNTIME_ROOT": str(Path(tmp) / "runtime"),
                    "IMAGE_CLUSTERING_APP_DIR": str(Path(tmp) / "runtime"),
                    "CLUSTERLENS_RESTART_FIXTURE_ROOT": str(Path(tmp) / "photos"),
                    "QT_QPA_PLATFORM": "offscreen",
                    "XDG_CONFIG_HOME": str(Path(tmp) / "settings"),
                    "PYTHONPYCACHEPREFIX": str(Path(tmp) / "pycache"),
                    "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT))),
                }
            )
            for phase, marker in (("write", "PEOPLE_STATE_WRITE_OK"), ("read", "PEOPLE_STATE_READ_OK")):
                environment["CLUSTERLENS_RESTART_PHASE"] = phase
                completed = subprocess.run(
                    [sys.executable, "-c", child_code],
                    cwd=ROOT,
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                self.assertEqual(
                    0,
                    completed.returncode,
                    msg=f"{phase} child failed\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
                )
                self.assertIn(marker, completed.stdout)

    def test_workspace_shortcuts_match_the_four_visible_destinations(self):
        from apps.pyqt_production.app import ProductionClusterApp

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"IMAGE_CLUSTERING_APP_DIR": tmp}, clear=False):
            settings_mod._RUNTIME_BASE_DIR = None
            window = ProductionClusterApp(activate_runtime_root("UiUxShortcutMapTest"))
            self.addCleanup(self._close_widget, window)
            self._wait_for(lambda: window._storage_usage_thread is None)
            window.show()
            shortcuts = {shortcut.key().toString(): shortcut for shortcut in window._shell_shortcuts}
            for sequence, button in (
                ("Ctrl+2", window.organize_workspace_button),
                ("Ctrl+3", window.people_workspace_button),
                ("Ctrl+4", window.tools_workspace_button),
                ("Ctrl+1", window.library_workspace_button),
            ):
                shortcuts[sequence].activated.emit()
                APP.processEvents()
                self.assertTrue(button.isChecked())
            shortcuts["Ctrl+F"].activated.emit()
            APP.processEvents()
            self.assertTrue(window.library_workspace_button.isChecked())
            self.assertEqual("All Photos", window.workspace_subnav.tabText(window.workspace_subnav.currentIndex()))
            self.assertIs(window.library_pane.search_field, window.focusWidget())
            self._close_widget(window)
            APP.processEvents()

    def test_primary_shell_controls_stay_reachable_at_supported_breakpoints(self):
        from apps.pyqt_production.app import ProductionClusterApp

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"IMAGE_CLUSTERING_APP_DIR": tmp}, clear=False):
            settings_mod._RUNTIME_BASE_DIR = None
            window = ProductionClusterApp(activate_runtime_root("UiUxResponsiveShellTest"))
            self.addCleanup(self._close_widget, window)
            self._wait_for(lambda: window._storage_usage_thread is None)
            window.show()
            breakpoint_widths = {}
            for width, height in ((1280, 720), (1366, 768), (1440, 900), (1920, 1080)):
                window.apply_screen_geometry_constraints((width, height))
                window.resize(width, height)
                APP.processEvents()
                breakpoint_widths[width] = window._layout_widths()["workspace"]
                self.assertLessEqual(window.minimumWidth(), width)
                self.assertLessEqual(window.minimumHeight(), height)
                self.assertGreaterEqual(window.workspace_stack.width(), 720)
                for control in (
                    window.library_workspace_button,
                    window.organize_workspace_button,
                    window.people_workspace_button,
                    window.tools_workspace_button,
                    window.jobs_widget,
                    window.settings_button,
                    window.edit_roots_button,
                    window.workspace_subnav,
                ):
                    top_left = control.mapTo(window.centralWidget(), control.rect().topLeft())
                    bottom_right = control.mapTo(window.centralWidget(), control.rect().bottomRight())
                    self.assertGreaterEqual(top_left.x(), 0, control.objectName() or control.__class__.__name__)
                    self.assertGreaterEqual(top_left.y(), 0, control.objectName() or control.__class__.__name__)
                    self.assertLess(bottom_right.x(), window.centralWidget().width(), control.objectName() or control.__class__.__name__)
                    self.assertLess(bottom_right.y(), window.centralWidget().height(), control.objectName() or control.__class__.__name__)
            self.assertEqual(720, breakpoint_widths[1280])
            self.assertEqual(900, breakpoint_widths[1440])
            self.assertEqual(1040, breakpoint_widths[1920])
            self._close_widget(window)
            APP.processEvents()

    def test_primary_shell_remains_reachable_at_200_percent_text_scale(self):
        from apps.pyqt_production.app import ProductionClusterApp

        store = QSettings(PRODUCTION_QSETTINGS_ORG, PRODUCTION_QSETTINGS_APP)
        store.setValue("appearance/text_scale", 200)
        store.sync()
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"IMAGE_CLUSTERING_APP_DIR": tmp}, clear=False):
            settings_mod._RUNTIME_BASE_DIR = None
            window = ProductionClusterApp(activate_runtime_root("UiUxLargeTextShellTest"))
            self.addCleanup(self._close_widget, window)
            window.apply_screen_geometry_constraints((1280, 720))
            window.resize(1280, 720)
            window.show()
            APP.processEvents()
            try:
                self.assertLessEqual(window.minimumWidth(), 1280)
                self.assertLessEqual(window.minimumHeight(), 720)
                for control in (
                    window.library_workspace_button,
                    window.organize_workspace_button,
                    window.people_workspace_button,
                    window.tools_workspace_button,
                    window.jobs_widget.jobs_btn,
                    window.settings_button,
                ):
                    top_left = control.mapTo(window.centralWidget(), control.rect().topLeft())
                    bottom_right = control.mapTo(window.centralWidget(), control.rect().bottomRight())
                    self.assertGreaterEqual(top_left.x(), 0, control.accessibleName() or control.text())
                    self.assertLess(bottom_right.x(), window.centralWidget().width(), control.accessibleName() or control.text())
                    self.assertGreaterEqual(
                        control.height(),
                        control.fontMetrics().height() + 8,
                        control.accessibleName() or control.text(),
                    )
            finally:
                if window.theme_manager is not None:
                    window.theme_manager.set_text_scale(100, persist=False)
                self._close_widget(window)

    def test_photo_folder_controls_share_the_workspace_navigation_row(self):
        from apps.pyqt_production.app import ProductionClusterApp

        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Pictures"
            folder.mkdir()
            window = ProductionClusterApp(activate_runtime_root("CompactPhotoFoldersTest"))
            try:
                window.theme_manager.set_text_scale(100, persist=False)
                window.apply_screen_geometry_constraints((1662, 900))
                window.resize(1662, 900)
                window.source_pane.set_active_roots((str(folder),))
                window.set_active_workspace("library")
                window.show()
                APP.processEvents()

                row = window.workspace_subnav_row
                self.assertEqual("Pictures", window.scope_summary_label.text())
                self.assertEqual(str(folder), window.scope_summary_label.toolTip())
                for control in (window.scope_summary_label, window.add_folder_button, window.edit_roots_button):
                    self.assertTrue(control.isVisible())
                    self.assertEqual(window.workspace_subnav.y(), control.mapTo(row, control.rect().topLeft()).y())
            finally:
                self._close_widget(window)

    def test_performance_profile_badge_reflects_active_mode_and_opens_settings(self):
        from apps.pyqt_production.app import ProductionClusterApp
        from scripts.verify_ui_redesign import _clipped_controls

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"IMAGE_CLUSTERING_APP_DIR": tmp}, clear=False):
            settings_mod._RUNTIME_BASE_DIR = None
            window = ProductionClusterApp(activate_runtime_root("UiUxPerformanceBadgeTest"))
            try:
                window.apply_screen_geometry_constraints((1280, 720))
                window.resize(1280, 720)
                window.show()
                badge = window.performance_badge
                header = window.scope_strip
                for scale in (100, 200):
                    window.theme_manager.set_text_scale(scale, persist=False)
                    for profile, label in (
                        ("small_machine", "Small machine"),
                        ("low_memory", "Low memory"),
                        ("max_speed", "Maximum speed"),
                    ):
                        with self.subTest(scale=scale, profile=profile):
                            window.settings_store.setValue("performance/profile", profile)
                            window._apply_workspace_preferences()
                            APP.processEvents()
                            self.assertTrue(badge.isVisible())
                            self.assertEqual(label, badge.text())
                            self.assertIn(label, badge.accessibleName())
                            self.assertLess(badge.mapTo(header, badge.rect().bottomRight()).x(), header.width())
                            self.assertEqual([], _clipped_controls(header))
                with patch.object(window, "open_settings_dialog") as open_settings:
                    badge.click()
                    open_settings.assert_called_once_with("Performance")
                window.settings_store.setValue("performance/profile", "balanced")
                window._apply_workspace_preferences()
                self.assertTrue(badge.isHidden())
            finally:
                window.theme_manager.set_text_scale(100, persist=False)
                self._close_widget(window)

    def test_custom_resource_budgets_round_trip_and_update_scheduler(self):
        from apps.pyqt_production.app import ProductionClusterApp

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"IMAGE_CLUSTERING_APP_DIR": tmp}, clear=False):
            settings_mod._RUNTIME_BASE_DIR = None
            window = ProductionClusterApp(activate_runtime_root("UiUxCustomBudgetTest"))
            try:
                with patch.object(window, "_apply_custom_cpu_limit"), patch.object(window, "_begin_startup_readiness_check"):
                    window._apply_settings_values({
                        "performance/profile": "custom",
                        "performance/custom_ram_mib": 3072,
                        "performance/custom_cpu_slots": 2,
                        "performance/custom_jobs": 1,
                        "performance/custom_thumbnail_mib": 128,
                        "performance/custom_embedding_mib": 384,
                    })
                    self.assertEqual("Custom", window.performance_badge.text())
                    self.assertIn("3,072 MiB", window.performance_badge.toolTip())
                    self.assertEqual(1, window.work_coordinator.cpu_capacity)
                    self.assertEqual("cpu", window._build_request().preferred_execution_mode)
                    environment = window.session_controller._worker_environment()
                    self.assertEqual("3072", environment.value("CLUSTERLENS_WORKER_RAM_MIB"))
                    self.assertEqual("384", environment.value("CLUSTERLENS_WORKER_EMBEDDING_MIB"))
                    dialog = window._create_settings_dialog()
                    try:
                        self.assertFalse(dialog.custom_budget_group.isHidden())
                        self.assertEqual(128, dialog.values()["performance/custom_thumbnail_mib"])
                    finally:
                        dialog.close()
                    window._apply_settings_values({"performance/profile": "balanced"})
                    self.assertTrue(window.performance_badge.isHidden())
                    self.assertEqual(4, window.work_coordinator.cpu_capacity)
            finally:
                self._close_widget(window)

    def test_repeated_text_scale_reflow_preserves_people_route_focus_and_input(self):
        from apps.pyqt_production.app import ProductionClusterApp

        store = QSettings(PRODUCTION_QSETTINGS_ORG, PRODUCTION_QSETTINGS_APP)
        store.setValue("appearance/text_scale", 100)
        store.sync()
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"IMAGE_CLUSTERING_APP_DIR": tmp}, clear=False):
            settings_mod._RUNTIME_BASE_DIR = None
            window = ProductionClusterApp(activate_runtime_root("UiUxRepeatedTextScaleTest"))
            self.addCleanup(self._close_widget, window)
            self._wait_for(lambda: window._storage_usage_thread is None)
            window.source_pane.set_active_roots((tmp,))
            window._build_faces_workspace_widget()
            window._pending_people_section = "find"
            window.set_active_workspace("faces")
            window.apply_screen_geometry_constraints((1280, 720))
            window.resize(1280, 720)
            window.show()
            APP.processEvents()
            pane = window.faces_pane
            self.assertIsNotNone(pane)
            pane.face_query_path.setText("/fixture/a-very-long-query-photo-name.jpg")
            pane.face_query_path.setFocus()
            APP.processEvents()

            try:
                for scale in (200, 125, 150, 100, 200):
                    with self.subTest(scale=scale):
                        window.theme_manager.set_text_scale(scale, persist=False)
                        APP.processEvents()
                        APP.processEvents()
                        self.assertEqual("faces", window._active_workspace)
                        self.assertEqual("find", pane._current_people_section())
                        self.assertEqual(
                            "/fixture/a-very-long-query-photo-name.jpg",
                            pane.face_query_path.text(),
                        )
                        self.assertIs(pane.face_query_path, window.focusWidget())
                        self.assertLessEqual(window.minimumWidth(), 1280)
                        self.assertLessEqual(window.minimumHeight(), 720)
                        overflow = [
                            (
                                child.objectName(),
                                child.__class__.__name__,
                                child.minimumSizeHint().width(),
                                child.width(),
                            )
                            for child in pane.sidebar_content_panel.findChildren(QWidget)
                            if child.isVisibleTo(pane)
                            and child.minimumSizeHint().width() > pane.sidebar_scroll.viewport().width()
                        ]
                        self.assertEqual(0, pane.sidebar_scroll.horizontalScrollBar().maximum(), overflow[:12])
            finally:
                window.theme_manager.set_text_scale(100, persist=False)
                self._close_widget(window)

    def test_settings_cancel_restores_live_appearance_preview_without_persisting(self):
        from apps.pyqt_production.app import ProductionClusterApp

        class PreviewDialog(QObject):
            appearance_preview_requested = pyqtSignal(str, str, int)
            runtime_rescanned = pyqtSignal()
            DialogCode = QDialog.DialogCode

            def __init__(self, manager, focus_thief) -> None:
                super().__init__()
                self.manager = manager
                self.focus_thief = focus_thief
                self.preview_observed = None

            def exec(self):
                self.appearance_preview_requested.emit("light", "middle_gray", 150)
                APP.processEvents()
                self.preview_observed = (
                    self.manager.theme_preference,
                    self.manager.viewer_backdrop,
                    self.manager.text_scale,
                )
                self.focus_thief.setFocus(Qt.FocusReason.OtherFocusReason)
                return self.DialogCode.Rejected

            @staticmethod
            def face_model_inventory_changed() -> bool:
                return False

        store = QSettings(PRODUCTION_QSETTINGS_ORG, PRODUCTION_QSETTINGS_APP)
        store.setValue("appearance/theme", "dark")
        store.setValue("appearance/viewer_backdrop", "black")
        store.setValue("appearance/text_scale", 125)
        store.sync()
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"IMAGE_CLUSTERING_APP_DIR": tmp}, clear=False):
            settings_mod._RUNTIME_BASE_DIR = None
            window = ProductionClusterApp(activate_runtime_root("UiUxAppearancePreviewTest"))
            self.addCleanup(self._close_widget, window)
            self._wait_for(lambda: window._storage_usage_thread is None)
            window.show()
            window.settings_button.setFocus(Qt.FocusReason.OtherFocusReason)
            APP.processEvents()
            dialog = PreviewDialog(window.theme_manager, window.library_workspace_button)

            with patch.object(window, "_create_settings_dialog", return_value=dialog):
                window.open_settings_dialog()

            self.assertEqual(("light", "middle_gray", 150), dialog.preview_observed)
            self.assertEqual("dark", window.theme_manager.theme_preference)
            self.assertEqual("black", window.theme_manager.viewer_backdrop)
            self.assertEqual(125, window.theme_manager.text_scale)
            self.assertEqual("dark", store.value("appearance/theme"))
            self.assertEqual("black", store.value("appearance/viewer_backdrop"))
            self.assertEqual(125, int(store.value("appearance/text_scale")))
            self.assertIs(window.settings_button, window.focusWidget())

    def test_sources_tree_space_toggles_root_until_apply(self):
        from ui.mode_panes import SourcePane

        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "photos"
            source.mkdir()
            pane = SourcePane()
            pane.resize(320, 480)
            pane.show()
            pane.begin_edit()
            tree = pane.file_tree
            model = pane.file_model
            tree.setRootIndex(model.setRootPath(tmp))
            self._wait_for(lambda: model.index(str(source)).isValid())
            tree.setCurrentIndex(model.index(str(source)))
            tree.setFocus()

            QTest.keyClick(tree, Qt.Key.Key_Space)
            self.assertTrue(pane.has_dirty_draft)
            self.assertEqual((), pane.active_roots)
            QTest.mouseClick(pane.apply_draft_button, Qt.MouseButton.LeftButton)
            self.assertEqual((str(source),), pane.active_roots)

            pane.begin_edit()
            QTest.keyClick(tree, Qt.Key.Key_Space)
            self.assertTrue(pane.has_dirty_draft)
            self.assertEqual((str(source),), pane.active_roots)
            QTest.mouseClick(pane.apply_draft_button, Qt.MouseButton.LeftButton)
            self.assertEqual((), pane.active_roots)

    def test_apply_shows_photos_before_index_is_ready(self):
        from threading import Event

        from PIL import Image
        from apps.pyqt_production.app import ProductionClusterApp
        from app.services.library_catalog import CatalogQuery

        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "photos"
            source.mkdir()
            photo = source / "20261201_120000.jpg"
            Image.new("RGB", (8, 8)).save(photo)
            window = ProductionClusterApp(activate_runtime_root("UiUxFolderWorkflowTest"))
            self.addCleanup(self._close_widget, window)
            pane = window.library_pane
            release_index = Event()
            index_started = Event()
            index = pane.catalog.index_discovered_folder

            def delayed_index(*args, **kwargs):
                index_started.set()
                if not release_index.wait(timeout=8):
                    raise AssertionError("Timed out waiting for the test to release indexing")
                return index(*args, **kwargs)

            with patch.object(pane.catalog, "index_discovered_folder", side_effect=delayed_index) as worker:
                try:
                    window.source_pane.begin_edit()
                    window.source_pane.add_active_root(str(source))
                    self.assertFalse(worker.called)
                    window.source_pane.discard_draft()
                    self.assertFalse(worker.called)
                    window.source_pane.begin_edit()
                    window.source_pane.add_active_root(str(source))
                    window.source_pane.apply_draft()
                    self._wait_for(index_started.is_set, timeout_s=8)
                    self.assertTrue(pane._all_photos_active())
                    self.assertEqual([str(photo)], pane.gallery.images)
                    self.assertEqual(0, pane.catalog.query_assets(CatalogQuery()).total_count)
                    window.source_pane.begin_edit()
                    window.source_pane.apply_draft()
                    self.assertEqual(1, worker.call_count)
                    release_index.set()
                    self._wait_for(lambda: pane._folder_status.get(str(source)) == "Ready", timeout_s=8)
                    self.assertEqual(1, pane.catalog.query_assets(CatalogQuery()).total_count)
                    pane.pause_folder_index(str(source))
                    self.assertEqual([str(source)], window.settings_store.value("library/paused_index_folders", type=list))
                    self.assertEqual(1, pane.catalog.query_assets(CatalogQuery()).total_count)
                    self.assertEqual([str(photo)], pane.gallery.images)
                    worker.side_effect = OSError("Fixture index is unavailable")
                    pane.resume_folder_index(str(source))
                    self._wait_for(lambda: pane._folder_status.get(str(source), "").startswith("Folder unavailable"))
                    self.assertIn("folder is unavailable", pane.status_label.text())
                    self.assertTrue(photo.is_file())
                finally:
                    release_index.set()
                    self._close_widget(window)

    def test_restored_folders_browse_read_only_and_index_on_normal_launch(self):
        from PIL import Image
        from apps.pyqt_production.app import ProductionClusterApp
        from app.services.library_catalog import CatalogQuery

        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "existing-photos"
            folder.mkdir()
            photo = folder / "existing.jpg"
            Image.new("RGB", (8, 8)).save(photo)
            store = QSettings(PRODUCTION_QSETTINGS_ORG, PRODUCTION_QSETTINGS_APP)
            store.setValue("workspace/active_roots", json.dumps([str(folder)]))
            store.setValue("safety/read_only_mode", True)
            store.sync()

            for read_only, expected_open_count in ((True, 0), (False, 1)):
                with self.subTest(read_only=read_only):
                    store.setValue("safety/read_only_mode", read_only)
                    store.sync()
                    window = ProductionClusterApp(activate_runtime_root("UiUxRestoredFolderTest"))
                    try:
                        pane = window.library_pane
                        status = "Read-only browsing" if read_only else "Ready"
                        self._wait_for(lambda: pane._folder_status.get(str(folder)) == status, timeout_s=8)
                        self.assertEqual([str(photo)], pane.gallery.images)
                        self.assertEqual(expected_open_count, pane.catalog.query_assets(CatalogQuery()).total_count)
                    finally:
                        self._close_widget(window)

    def test_shared_roots_manager_combines_scope_and_library_state(self):
        from apps.pyqt_production.app import ProductionClusterApp

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"IMAGE_CLUSTERING_APP_DIR": tmp}, clear=False):
            settings_mod._RUNTIME_BASE_DIR = None
            source = Path(tmp) / "photos"
            source.mkdir()
            window = ProductionClusterApp(activate_runtime_root("UiUxRootsManagerTest"))
            self.addCleanup(self._close_widget, window)
            self._wait_for(lambda: window._storage_usage_thread is None)
            self.assertTrue(
                Path(window.library_pane.catalog.db_path).is_relative_to(Path(self._runtime_root_fixture.name)),
                window.library_pane.catalog.db_path,
            )
            window.source_pane.set_active_roots([str(source)])
            self._wait_for(lambda: window.library_pane._folder_status.get(str(source)) == "Ready")
            self._wait_for(lambda: window.library_pane._catalog_snapshot_job is None)
            window.set_active_workspace("library")
            window._edit_active_roots()
            window.show()
            APP.processEvents()

            self.assertTrue(window.source_pane.isVisible())
            self.assertTrue(window.library_pane.root_list.isHidden())
            window.source_pane.tabs.setCurrentIndex(1)
            self.assertEqual(1, window.source_pane.active_roots_list.count())
            item = window.source_pane.active_roots_list.item(0)
            self.assertIn("Selected", item.text())
            self.assertIn("0 indexed", item.text())
            self.assertFalse(bool(item.flags() & Qt.ItemFlag.ItemIsUserCheckable))
            window.source_pane.active_roots_list.setCurrentItem(item)
            APP.processEvents()
            self.assertEqual("Resume folder indexing", window.source_pane.library_root_action_button.accessibleName())
            self.assertTrue(window.source_pane.reveal_root_button.isEnabled())
            self.assertTrue(window.source_pane.pause_library_root_button.isEnabled())
            window.source_pane.set_library_root_job_state(str(source), "refreshing")
            APP.processEvents()
            self.assertIn("refreshing", window.source_pane.active_roots_list.currentItem().text())
            self.assertTrue(window.source_pane.pause_library_root_button.isEnabled())
            self.assertEqual("Storage", window.source_pane.storage_action.text())
            window.source_pane.tabs.setCurrentIndex(0)
            window.source_pane.add_active_root(str(Path(tmp) / "draft-only"))
            self.assertTrue(window.source_pane.has_dirty_draft)
            self.assertFalse(window.source_pane.library_root_action_button.isEnabled())
            self._close_widget(window)
            APP.processEvents()

    def test_cleanup_duplicate_actions_flow_and_only_show_review_controls_for_a_group(self):
        from app.path_scope import PathScope
        from app.services.duplicate_review import DuplicateCandidate, DuplicateGroup
        from app.services.library_catalog import CatalogQuery
        from ui.library_pane import LibraryPane

        pane = LibraryPane(lambda: PathScope.from_paths(("/photos",)), lambda: None)
        self.addCleanup(self._close_widget, pane)
        scan_flow = pane.duplicate_scan_actions.layout()
        selection_flow = pane.duplicate_selection_actions.layout()
        self.assertEqual(3, scan_flow.count())
        self.assertEqual(4, selection_flow.count())
        self.assertTrue(pane.duplicate_selection_actions.isHidden())
        self.assertIn("No photos in this view", pane.batch_selection_label.text())
        self.assertEqual("Preview selected group for Trash…", pane.trash_selected_group_button.text())
        self.assertEqual("Review all duplicate and burst groups for Trash…", pane.trash_all_groups_button.text())
        search_index = next(i for i in range(pane.tabs.count()) if pane.tabs.tabText(i) == "Search")
        pane.tabs.setCurrentIndex(search_index)
        pane._active_query = CatalogQuery(text="not-found")
        self.assertIn("No indexed photos match these search filters", pane._empty_index_message("ready"))
        pane._folder_status["/photos"] = "Indexing paused"
        self.assertIn("Indexing is paused", pane._empty_index_message("ready"))
        pane._folder_status.clear()
        self.assertGreater(scan_flow.heightForWidth(240), scan_flow.heightForWidth(1600))
        for action_surface in (
            pane.batch_tool_actions,
            pane.recovery_actions,
            pane.people_review_actions,
        ):
            self.assertGreater(
                action_surface.layout().heightForWidth(220),
                action_surface.layout().heightForWidth(1600),
            )

        candidate = DuplicateCandidate("/photos/other.jpg", "", 1, 1, 1)
        group = DuplicateGroup(
            group_id="fixture",
            kind="exact",
            keeper_path="/photos/keeper.jpg",
            members=(DuplicateCandidate("/photos/keeper.jpg", "", 1, 1, 1), candidate),
            summary="Fixture duplicate group",
            review_keys=("fixture",),
        )
        pane._duplicate_groups = [group]
        pane.duplicate_list.addItem("Hash duplicates · 2 photos")
        pane.duplicate_list.item(0).setData(Qt.ItemDataRole.UserRole, 0)
        pane.duplicate_list.setCurrentRow(0)
        APP.processEvents()
        self.assertFalse(pane.duplicate_selection_actions.isHidden())
        self.assertIn("highest pixel count", pane.duplicate_detail.text())
        self.assertIn("Compare the side-by-side thumbnails", pane.duplicate_detail.text())
        self.assertTrue(pane.open_duplicate_group_button.isEnabled())
        self.assertTrue(pane.not_duplicate_button.isEnabled())
        self.assertEqual(
            ["/photos/keeper.jpg", "/photos/other.jpg"],
            pane.duplicate_preview_gallery._model.all_paths(),  # noqa: SLF001 - verifies the virtual review model
        )
        self.assertIn("keeper suggestion first", pane.duplicate_preview_heading.text())
        self.assertEqual(
            "Selected duplicate group photo preview",
            pane.duplicate_preview_gallery.table.accessibleName(),
        )
        opened: list[tuple[list[str], str]] = []
        pane.open_in_gallery_requested.connect(lambda paths, title: opened.append((paths, title)))
        pane.open_duplicate_group_button.click()
        self.assertEqual(
            [(["/photos/keeper.jpg", "/photos/other.jpg"], "Hash duplicate review: keeper.jpg")],
            opened,
        )
        def no_candidates(**options):
            options["embedding_coverage_callback"](0, 3)
            return []

        with patch.object(pane.duplicate_service, "build_groups", side_effect=no_candidates):
            for kinds, text in (
                (("exact", "near"), "No matching duplicates found"),
                (("burst",), "No bursts found"),
            ):
                pane.find_duplicates(kinds)
                self._wait_for(lambda: pane._duplicate_job is None)
                self.assertIn(text, pane.status_label.text())
                self.assertIn("Saved model data available for 0 of 3 photos", pane.status_label.text())
                self.assertEqual(0, pane.duplicate_list.count())
                self.assertTrue(pane.duplicate_selection_actions.isHidden())

    def test_manual_group_description_saves_without_writing_source_photo(self):
        from tempfile import TemporaryDirectory

        from app.path_scope import PathScope
        from ui.library_pane import LibraryPane

        with TemporaryDirectory() as tmp:
            photo = Path(tmp) / "photo.jpg"
            photo.write_bytes(b"generated local test photo bytes")
            original = photo.read_bytes()
            pane = LibraryPane(lambda: PathScope.from_paths((tmp,)), lambda: None)
            self.addCleanup(self._close_widget, pane)
            pane._read_only_mode = True

            pane.show_cluster_description("fixture-cluster", [str(photo)])
            self.assertEqual("Cluster Context", pane.tabs.tabText(pane.tabs.currentIndex()))
            self._wait_for(lambda: "Loading any saved" not in pane.manual_context_status.text())
            self.assertIn("No manual description", pane.manual_context_status.text())
            pane.manual_context_title.setText("Weekend walk")
            pane.manual_context_description.setPlainText("A short walk beside the river.")
            self.assertTrue(pane.save_manual_context_button.isEnabled())
            pane.save_manual_context_button.click()
            self._wait_for(lambda: pane.manual_context_status.text().startswith("Saved “Weekend walk”"))

            cache_key = pane._manual_context_cache_key("fixture-cluster", (str(photo),))
            record = pane.catalog.load_cluster_context(cache_key)
            self.assertIsNotNone(record)
            self.assertEqual("manual", record.status)
            self.assertEqual("A short walk beside the river.", record.description)
            self.assertEqual(original, photo.read_bytes())

            pane.manual_context_title.clear()
            pane.manual_context_description.clear()
            pane.show_cluster_description("fixture-cluster", [str(photo)])
            self._wait_for(lambda: pane.manual_context_title.text() == "Weekend walk")
            self.assertEqual("A short walk beside the river.", pane.manual_context_description.toPlainText())

    def test_manual_description_load_does_not_steal_focus_from_provider_controls(self):
        from threading import Event
        from tempfile import TemporaryDirectory

        from app.path_scope import PathScope
        from ui.library_pane import LibraryPane

        with TemporaryDirectory() as tmp:
            pane = LibraryPane(lambda: PathScope.from_paths((tmp,)), lambda: None)
            self.addCleanup(self._close_widget, pane)
            pane.show()
            APP.processEvents()
            load_started = Event()
            release_load = Event()

            def delayed_load(_cache_key):
                load_started.set()
                if not release_load.wait(3):
                    raise TimeoutError("test did not release the manual description load")
                return None

            with patch.object(pane.catalog, "load_cluster_context", side_effect=delayed_load):
                pane.show_cluster_description("fixture-cluster", [str(Path(tmp) / "photo.jpg")])
                self.assertTrue(load_started.wait(3))
                self.assertIs(APP.focusWidget(), pane.manual_context_title)
                pane.context_scroll.ensureWidgetVisible(pane.context_provider)
                pane.context_provider.setFocus(Qt.FocusReason.OtherFocusReason)
                APP.processEvents()
                self.assertIs(APP.focusWidget(), pane.context_provider)
                release_load.set()
                self._wait_for(lambda: pane.manual_context_status.text().startswith("No manual description"))
                self.assertIs(APP.focusWidget(), pane.context_provider)

    def test_cluster_context_provider_fields_remain_in_tab_order_after_scroll(self):
        from tempfile import TemporaryDirectory

        from app.path_scope import PathScope
        from ui.library_pane import LibraryPane

        with TemporaryDirectory() as tmp:
            pane = LibraryPane(lambda: PathScope.from_paths((tmp,)), lambda: None)
            self.addCleanup(self._close_widget, pane)
            pane.resize(1280, 720)
            pane.show()
            pane.tabs.setCurrentWidget(pane.context_page)
            APP.processEvents()
            pane.context_scroll.verticalScrollBar().setValue(pane.context_scroll.verticalScrollBar().maximum())
            pane.context_scroll.ensureWidgetVisible(pane.context_provider)
            APP.processEvents()

            pane.context_provider.setFocus(Qt.FocusReason.OtherFocusReason)
            APP.processEvents()
            self.assertIs(APP.focusWidget(), pane.context_provider)
            QTest.keyClick(pane.context_provider, Qt.Key.Key_Tab)
            APP.processEvents()
            self.assertIs(APP.focusWidget(), pane.context_model)
            QTest.keyClick(pane.context_model, Qt.Key.Key_Tab)
            APP.processEvents()
            self.assertIs(APP.focusWidget(), pane.context_endpoint)

    def test_duplicate_jobs_have_scope_bound_view_and_retry_actions(self):
        from app.path_scope import PathScope
        from app.services.duplicate_review import DuplicateCandidate, DuplicateGroup
        from ui.job_manager import JobManager
        from ui.library_pane import LibraryPane

        manager = JobManager()
        active_scope = [PathScope.from_paths(("/photos",))]
        pane = LibraryPane(
            lambda: active_scope[0],
            lambda: None,
            job_manager=manager,
        )
        self.addCleanup(self._close_widget, pane)
        self._wait_for(lambda: pane._catalog_snapshot_job is None)
        candidate = DuplicateCandidate("/photos/other.jpg", "", 10, 10, 10)
        group = DuplicateGroup(
            group_id="job-result",
            kind="exact",
            keeper_path="/photos/keeper.jpg",
            members=(DuplicateCandidate("/photos/keeper.jpg", "", 20, 20, 20), candidate),
            summary="Identical file bytes (SHA-256)",
            review_keys=("fixture",),
        )
        opened: list[bool] = []
        pane.duplicate_results_requested.connect(lambda: opened.append(True))

        with patch.object(pane.duplicate_service, "build_groups", return_value=[group]):
            pane.find_duplicates(("exact",))
            self._wait_for(lambda: pane._duplicate_job is None and bool(pane._duplicate_groups))
        scan = next(job for job in manager.history(50) if job.label == "Finding Hash duplicate")
        self.assertEqual("View results", scan.action_label)
        scan.action_fn()
        self.assertEqual([True], opened)

        stale_action = scan.action_fn
        with patch.object(pane.duplicate_service, "build_groups", return_value=[]):
            pane.find_duplicates(("exact",))
            self.assertEqual("", scan.action_label)
            stale_action()
            self.assertEqual([True], opened)
            self._wait_for(lambda: pane._duplicate_job is None)

        with patch.object(
            pane.duplicate_service,
            "build_groups",
            side_effect=[RuntimeError("fixture scan failure"), [group]],
        ) as build_groups:
            pane.find_duplicates(("exact",))
            self._wait_for(lambda: pane._duplicate_job is None)
            failed = next(job for job in manager.history(50) if job.label == "Finding Hash duplicate" and job.status == "failed")
            self.assertEqual("Retry duplicate scan", failed.action_label)
            failed.action_fn()
            self._wait_for(lambda: pane._duplicate_job is None and bool(pane._duplicate_groups))
            self.assertEqual(2, build_groups.call_count)
            self.assertEqual(("exact",), build_groups.call_args_list[1].kwargs["kinds"])

        retry_job = next(job for job in manager.history(50) if job.label == "Finding Hash duplicate" and job.status == "finished" and job.action_label == "View results")
        retry_action = retry_job.action_fn
        active_scope[0] = PathScope()
        pane.active_scope_changed()
        retry_action()
        self.assertEqual([True], opened)

        pane._duplicate_groups = [group]
        with (
            patch(
                "ui.library_pane._DuplicateTrashPreviewDialog",
                return_value=SimpleNamespace(
                    exec=lambda: QDialog.DialogCode.Accepted,
                    selected_paths=lambda: [candidate.image_path],
                ),
            ),
            patch.object(
                pane.gallery.action_service,
                "move_to_trash",
                return_value=SimpleNamespace(
                    changed_paths=[(candidate.image_path, "/trash/other.jpg")],
                    operation_id="fixture-trash-operation",
                ),
            ),
            patch.object(pane, "invalidate_recent_recovery") as invalidate_recovery,
        ):
            pane.trash_duplicate_kind("exact")
            self._wait_for(
                lambda: any(
                    job.label == "Trashing Hash duplicate Candidates" and job.status == "finished"
                    for job in manager.history(50)
                )
            )
            invalidate_recovery.assert_called_once()
            self.assertEqual([], pane._duplicate_groups)
        self.assertTrue(pane.shutdown_jobs(timeout_ms=5000))

    def test_face_detect_actions_wrap_even_when_refresh_actions_are_disabled(self):
        from ui.search_pane import SearchPane

        pane = SearchPane(enabled_tabs=["Face Library"], external_results=False)
        self.addCleanup(self._close_widget, pane)
        pane.face_refresh_faces_button.setEnabled(False)
        pane.face_auto_clean_button.setEnabled(False)
        flow = pane.face_scan_actions_grid

        self.assertEqual(8, flow.count())
        self.assertGreater(flow.heightForWidth(280), flow.heightForWidth(1600))
        self.assertFalse(pane.face_refresh_faces_button.isEnabled())
        self.assertFalse(pane.face_auto_clean_button.isEnabled())
        for index in range(flow.count()):
            button = flow.itemAt(index).widget()
            self.assertTrue(button.toolTip(), button.text())

    def test_library_search_filters_are_disclosed_and_build_a_catalog_query(self):
        from app.path_scope import PathScope
        from ui.library_pane import LibraryPane

        pane = LibraryPane(lambda: PathScope.from_paths(("/photos",)), lambda: None)
        self.addCleanup(self._close_widget, pane)
        pane.tabs.setCurrentIndex(pane.tabs.indexOf(pane.search_page))
        pane.search_advanced_toggle.setChecked(True)
        pane.search_start.setText("2024-01-01")
        pane.search_end.setText("2024-12-31")
        pane.search_camera.setText("Fixture Camera")
        pane.search_folder.setText("/photos/trip")
        pane.search_file_ext.setText(".jpg")
        pane._load_assets = lambda *, reset: None  # type: ignore[method-assign]

        pane.run_search()

        self.assertFalse(pane.search_advanced_filters.isHidden())
        self.assertEqual("2024-01-01", pane._active_query.start_at)
        self.assertEqual("2024-12-31", pane._active_query.end_at)
        self.assertEqual("Fixture Camera", pane._active_query.camera)
        self.assertEqual("/photos/trip", pane._active_query.folder)
        self.assertEqual(".jpg", pane._active_query.file_ext)

    def test_gallery_action_flow_wraps_before_it_elides_actions(self):
        from ui.gallery_pane import GalleryPane

        pane = GalleryPane()
        self.addCleanup(self._close_widget, pane)
        self.assertGreater(pane.action_bar.heightForWidth(420), pane.action_bar.heightForWidth(1400))

    def test_faces_basic_mode_is_human_only_and_hides_technical_administration(self):
        from apps.pyqt_production.app import ProductionClusterApp

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"IMAGE_CLUSTERING_APP_DIR": tmp}, clear=False):
            settings_mod._RUNTIME_BASE_DIR = None
            window = ProductionClusterApp(activate_runtime_root("UiUxFacesBasicTest"))
            self.addCleanup(self._close_widget, window)
            self._wait_for(lambda: window._storage_usage_thread is None)
            window.show()
            window.set_active_workspace("faces")
            self._wait_for(lambda: window.faces_pane is not None)
            pane = window.faces_pane
            pane.set_ui_mode("basic")
            pane.tabs.setCurrentIndex(pane.tab_labels().index("Folder Review"))
            APP.processEvents()

            self.assertEqual(("human",), pane.supported_face_modes)
            self.assertEqual(["All Faces", "Folder Review", "Face Search", "Identities"], pane.tab_labels())
            self.assertTrue(pane.tabs.tabBar().isHidden())
            self.assertEqual(
                ["All Faces", "Detect", "Find", "Manage"],
                [pane.task_navigation.tabText(index) for index in range(pane.task_navigation.count())],
            )
            self.assertTrue(pane.face_library_tabs.tabBar().isTabVisible(1))
            for name in (
                "face_settings_group",
                "face_identity_management_group",
                "face_identity_danger_group",
                "face_delete_db_button",
                "face_purge_data_button",
            ):
                self.assertFalse(getattr(pane, name).isVisibleTo(pane), name)
            for name in (
                "face_db_scope_field",
                "face_upload_to_global_button",
                "face_database_path_label",
                "face_review_source_summary",
                "face_model_status_dashboard_label",
            ):
                self.assertFalse(hasattr(pane, name), name)
            self.assertTrue(pane.face_pipeline_summary_group.isVisibleTo(pane))
            self.assertTrue(pane.face_choose_pipeline_button.isVisibleTo(pane))
            self.assertTrue(pane.face_model_settings_button.isVisibleTo(pane))
            self.assertRegex(pane.face_model_summary_label.text(), r" — (CPU|GPU)$")
            self.assertTrue(pane.face_scan_button.isVisibleTo(pane))
            self.assertNotIn("dog", pane.face_mode_combo.currentText().casefold())
            self.assertNotIn("cat", pane.face_mode_combo.currentText().casefold())
            self._close_widget(window)
            APP.processEvents()

    def test_settings_categories_keep_recovery_human_readable_and_release_gates_out(self):
        from apps.pyqt_production.settings_dialog import ProductionSettingsDialog
        from app.services.cache_maintenance import CacheClearResult
        from infra.runtime import RuntimeCapabilityService

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"IMAGE_CLUSTERING_APP_DIR": tmp}, clear=False):
            settings_mod._RUNTIME_BASE_DIR = None
            layout = activate_runtime_root("UiUxSettingsTest")
            store = QSettings("ClusterLensTests", "UiUxSettingsTest")
            with patch.object(ProductionSettingsDialog, "refresh_runtime_diagnostics"), patch.object(
                ProductionSettingsDialog, "refresh_cache_usage"
            ), patch.object(ProductionSettingsDialog, "refresh_model_inventory"), patch.object(
                ProductionSettingsDialog, "refresh_operation_journal"
            ), patch.object(ProductionSettingsDialog, "refresh_log_viewer"):
                dialog = ProductionSettingsDialog(
                    store,
                    RuntimeCapabilityService(),
                    runtime_layout=layout,
                    support_metadata_provider=lambda: {},
                )
            self.addCleanup(self._close_widget, dialog)

            self.assertEqual("system", dialog.application_theme.currentData())
            self.assertEqual("adaptive_neutral", dialog.viewer_backdrop.currentData())
            self.assertEqual(100, dialog.text_scale.currentData())
            dialog.application_theme.setCurrentIndex(dialog.application_theme.findData("light"))
            dialog.viewer_backdrop.setCurrentIndex(dialog.viewer_backdrop.findData("middle_gray"))
            dialog.text_scale.setCurrentIndex(dialog.text_scale.findData(150))
            self.assertEqual("light", dialog.values()["appearance/theme"])
            self.assertEqual("middle_gray", dialog.values()["appearance/viewer_backdrop"])
            self.assertEqual(150, dialog.values()["appearance/text_scale"])
            self.assertIn("Text: 150%", dialog.appearance_summary.text())

            self.assertEqual(
                ["General", "Sources", "Compute", "Storage", "Advanced", "About"],
                [dialog.tabs.tabText(index) for index in range(dialog.tabs.count())],
            )
            for action_surface in (dialog.model_actions, dialog.storage_actions, dialog.journal_actions):
                self.assertGreater(
                    action_surface.layout().heightForWidth(300),
                    action_surface.layout().heightForWidth(1800),
                )
            self.assertEqual(
                Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
                dialog.settings_section_tabs["Storage"][2].horizontalScrollBarPolicy(),
            )
            self.assertEqual(
                Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
                dialog.settings_section_tabs["Safety & Recovery"][2].horizontalScrollBarPolicy(),
            )
            for section in ("General", "Sources & Library", "Performance", "Updates", "Support"):
                self.assertEqual(
                    Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
                    dialog.settings_section_tabs[section][2].horizontalScrollBarPolicy(),
                    section,
                )
            for action_surface in (
                dialog.support_actions_row,
                dialog.support_log_actions_row,
                dialog.about_actions_row,
            ):
                self.assertEqual("ResponsiveFlowLayout", action_surface.layout().__class__.__name__)
            self.assertGreater(
                dialog.support_actions_row.layout().heightForWidth(300),
                dialog.support_actions_row.layout().heightForWidth(1800),
            )
            self.assertFalse(hasattr(dialog, "run_release_gates_button"))
            safety = dialog.tabs.widget(3)
            safety_buttons = [button.text() for button in safety.findChildren(QPushButton)]
            self.assertNotIn("Open Journal", safety_buttons)
            self.assertIn("Restore (skip conflicts)", safety_buttons)
            self.assertIn("Restore with unique names", safety_buttons)
            self.assertEqual(
                "Incomplete Data Home backups",
                dialog.data_home_backup_recovery_combo.accessibleName(),
            )
            dialog.data_home_manager = SimpleNamespace()
            dialog._set_data_home_backup_recovery_entries(
                (
                    {
                        "status": "failed",
                        "backup_root": "/backups/incomplete",
                        "journal_path": "/runtime/support/data_home_backups/incomplete.json",
                    },
                    {
                        "status": "published",
                        "backup_root": "/backups/published",
                        "journal_path": "/runtime/support/data_home_backups/published.json",
                    },
                )
            )
            self.assertTrue(dialog.discard_backup_staging_button.isEnabled())
            self.assertEqual("Discard Staged Backup", dialog.discard_backup_staging_button.text())
            dialog.data_home_backup_recovery_combo.setCurrentIndex(1)
            APP.processEvents()
            self.assertEqual("Finalize Published Backup", dialog.discard_backup_staging_button.text())
            dialog.data_home_manager = None
            dialog.clear_rebuildable_caches = lambda **_kwargs: CacheClearResult(
                cleared_targets=("cluster_results/",),
                freed_bytes=4096,
                failures=("cluster_results/: cleanup paused",),
                completion_survives_cancellation=True,
                retry_targets=("cluster_results/",),
            )
            dialog.can_clear_rebuildable_caches = lambda: True
            with patch("apps.pyqt_production.settings_dialog.confirmBox", return_value=True), patch(
                "apps.pyqt_production.settings_dialog.errorBox"
            ), patch("apps.pyqt_production.settings_dialog.infoBox"), patch.object(
                dialog, "refresh_cache_usage"
            ):
                dialog._clear_rebuildable_caches()
                self._wait_for(lambda: dialog._cache_clear_thread is None)
            self.assertIn("cleanup is still pending for cluster_results/", dialog.cache_status_label.text())
            self.assertIn("again to retry", dialog.cache_status_label.text())
            support = dialog.tabs.widget(4)
            self.assertIn("Open operation journal", [button.text() for button in support.findChildren(QPushButton)])
            face_models = dialog.tabs.widget(2)
            model_buttons = [button.text() for button in face_models.findChildren(QPushButton)]
            self.assertIn("Install Selected Face Pack", model_buttons)
            self.assertIn("Delete Installed Face Component", model_buttons)
            self.assertIn("Clear Face Download Cache", model_buttons)
            self.assertIn("Choose Face Model Folder", model_buttons)
            self.assertGreaterEqual(dialog.face_model_pack_combo.count(), 8)
            self.assertEqual("latest_gpu", dialog.face_model_pack_combo.currentData())
            self.assertIn("SCRFD 10G + ArcFace R100", dialog.face_model_pack_combo.currentText())
            dialog.settings_search.setText("SCRFD")
            APP.processEvents()
            self.assertEqual("Compute", dialog.tabs.tabText(dialog.tabs.currentIndex()))
            dialog.resize(724, 580)
            self.assertTrue(dialog.select_section("Clustering Models"))
            dialog.show()
            APP.processEvents()
            clustering_models = dialog.settings_section_tabs["Clustering Models"][2]
            self.assertEqual("models_scroll_area", clustering_models.objectName())
            self.assertEqual(Qt.ScrollBarPolicy.ScrollBarAlwaysOff, clustering_models.horizontalScrollBarPolicy())
            self.assertGreaterEqual(clustering_models.verticalScrollBar().maximum(), 0)
            dialog.close()
            APP.processEvents()

    def test_identity_model_pages_and_filters_one_hundred_thousand_rows_within_budget(self):
        model = PagedListEntryModel(page_size=50)
        items = [ListEntry(f"Person {index:06d}", payload=index) for index in range(100_000)]
        model.set_source_items(items)
        self.assertEqual(50, model.rowCount())
        self.assertTrue(model.canFetchMore())

        started = time.perf_counter()
        model.set_filter_text("099999")
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.assertLessEqual(elapsed_ms, 100.0)
        self.assertEqual(1, model.total_count)
        self.assertEqual(1, model.rowCount())

    def test_operation_journal_model_pages_without_resetting_selection(self):
        from apps.pyqt_production.settings_dialog import OperationJournalTableModel
        from PyQt6.QtWidgets import QTableView

        model = OperationJournalTableModel(page_size=50)
        model.set_entries([{"operation_id": str(index), "operation": "move"} for index in range(125)])
        view = QTableView()
        view.setModel(model)
        selection = view.selectionModel()
        selection.select(model.index(4, 0), QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
        selected_id = model.data(selection.selectedRows()[0], Qt.ItemDataRole.UserRole)["operation_id"]

        model.fetchMore()
        self.assertEqual(100, model.rowCount())
        self.assertEqual(selected_id, model.data(selection.selectedRows()[0], Qt.ItemDataRole.UserRole)["operation_id"])
        view.close()

    def test_required_icons_render_at_multiple_logical_sizes(self):
        for name in ("workspace", "folder", "search", "scan", "settings", "jobs", "health", "recovery", "restore", "warning", "delete"):
            icon = themed_icon(name)
            self.assertFalse(icon.isNull(), name)
            for size in (16, 24, 32, 48):
                pixmap = icon.pixmap(size, size)
                self.assertFalse(pixmap.isNull(), f"{name}@{size}")


if __name__ == "__main__":
    unittest.main()
