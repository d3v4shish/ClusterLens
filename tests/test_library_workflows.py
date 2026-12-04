from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest.mock import patch

from PIL import Image
from PyQt6.QtCore import QItemSelectionModel, Qt
from PyQt6.QtWidgets import QApplication, QDialog, QLabel

from app.path_scope import PathScope
from app.services.duplicate_review import DuplicateCandidate, DuplicateGroup
from app.services.library_catalog import CatalogQuery, LibraryCatalogService
from ui.library_pane import LibraryPane, _DuplicateTrashPreviewDialog
from ui.photo_inspector_dialog import PhotoInspectorDialog


APP = QApplication.instance() or QApplication([])


def _group(group_id: str, kind: str, keeper: str, members: tuple[str, ...]) -> DuplicateGroup:
    candidates = tuple(DuplicateCandidate(path, "", 10, 10, 100) for path in members)
    return DuplicateGroup(group_id, kind, keeper, candidates, f"Fixture {kind} signal", (group_id,))


def _make_pane(tmp_path: Path) -> LibraryPane:
    return LibraryPane(
        lambda: PathScope.from_paths(("/photos",)),
        lambda: None,
        catalog=LibraryCatalogService(db_path=str(tmp_path / "library.sqlite3")),
    )


def _wait_for(predicate):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        APP.processEvents()
        if predicate():
            return
        sleep(0.01)
    assert predicate()


def test_saved_search_intersects_active_folders_without_rewriting_saved_scope(tmp_path):
    catalog = LibraryCatalogService(db_path=tmp_path / "library.sqlite3")
    parent = tmp_path / "photos"
    first, second = parent / "first", parent / "second"
    photos = [str(folder / "portrait.jpg") for folder in (first, second)]
    for path in photos:
        Path(path).parent.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(path)
    root = catalog.register_root(parent)
    catalog.scan_root(root.root_id)
    saved = catalog.save_smart_album("Portraits", CatalogQuery(text="portrait", scope_paths=(str(parent),)))
    scope = PathScope((str(first),))
    pane = LibraryPane(lambda: scope, lambda: None, catalog=catalog)
    try:
        pane._open_saved_search(saved)
        _wait_for(lambda: pane.gallery.images == photos[:1] and pane._search_matches == 1)
        assert "1 match" in pane.search_coverage_label.text()
        assert "1 photo indexed" in pane.search_coverage_label.text()

        pane.search_camera.setText("Fuji")
        with patch("ui.library_pane.confirmBox", return_value=True):
            pane._update_saved_search()
        _wait_for(lambda: catalog.get_smart_album(saved.album_id).query["camera"] == "Fuji")
        assert catalog.get_smart_album(saved.album_id).query["scope_paths"] == [str(parent)]
        pane.search_camera.clear()
        pane.run_search()
        _wait_for(lambda: pane._search_matches == 1)

        scope = PathScope()
        pane.active_scope_changed(clear_stale=True)
        assert pane.gallery.images == []
        scope = PathScope((str(second),))
        pane.active_scope_changed()
        _wait_for(lambda: pane.gallery.images == photos[1:])
        assert catalog.get_smart_album(saved.album_id).query["scope_paths"] == [str(parent)]
    finally:
        pane.shutdown_jobs(timeout_ms=5000)
        pane.close()


def test_search_offers_contextual_index_and_filter_actions(tmp_path):
    pane = _make_pane(tmp_path)
    try:
        pane.set_surface_group("library", "search")
        pane._folder_status["/photos"] = "Indexing paused"
        pane._update_index_status()
        assert pane.search_index_action.text() == "Resume indexing"
        with patch.object(pane, "resume_folder_index") as resume:
            pane.search_index_action.click()
            resume.assert_called_once_with("/photos")
        pane._folder_status["/photos"] = "Indexing failed · Refresh to retry"
        pane._update_index_status()
        with patch.object(pane, "refresh_root_path") as retry:
            pane.search_index_action.click()
            retry.assert_called_once_with("/photos")
        pane._folder_status["/photos"] = "Unavailable"
        pane._update_index_status()
        shown = []
        pane.manage_folders_requested.connect(lambda: shown.append(True))
        pane.search_index_action.click()
        assert shown == [True]
        pane._folder_status["/photos"] = "Ready"
        pane.search_camera.setText("missing")
        pane._active_query = pane._search_form_query()
        pane._search_matches = 0
        pane._update_index_status()
        assert not pane.clear_search_filters_button.isHidden()
        pane.clear_search_filters_button.click()
        assert pane.search_camera.text() == ""
    finally:
        pane.shutdown_jobs(timeout_ms=5000)
        pane.close()


def test_timeline_refreshes_only_the_photo_with_a_saved_capture_time(tmp_path):
    catalog = LibraryCatalogService(db_path=tmp_path / "library.sqlite3")
    folder = tmp_path / "photos"
    folder.mkdir()
    edited, other = folder / "edited.jpg", folder / "other.jpg"
    for path in (edited, other):
        Image.new("RGB", (8, 8)).save(path)
    root = catalog.register_root(folder)
    catalog.scan_root(root.root_id)
    pane = LibraryPane(lambda: PathScope((str(folder),)), lambda: None, catalog=catalog)
    try:
        pane.set_surface_group("library", "timeline")
        _wait_for(lambda: pane._timeline_total == 2)
        assert pane.timeline_advanced_toggle.text() == "Date rules"
        assert pane.timeline_advanced_body.isHidden()
        pane.metadata_changed.connect(pane.refresh_changed_photo_metadata)

        def save_in_inspector(dialog):
            try:
                dialog.metadata_captured_at_input.setText("2006-02-03 10:20:30")
                dialog._save_metadata_sidecar()
                _wait_for(lambda: pane._timeline is not None and any(year.year == 2006 for year in pane._timeline.years))
            finally:
                dialog.close()

        with patch.object(catalog, "_read_asset", wraps=catalog._read_asset) as read, patch.object(
            PhotoInspectorDialog, "exec", save_in_inspector,
        ):
            pane.timeline_gallery._inspect_paths([str(edited)])
            assert [call.args[0] for call in read.call_args_list] == [str(edited)]
        assert catalog.get_asset(edited).root_id == root.root_id
        assert catalog.get_asset(edited).captured_at.startswith("2006-02-03")
    finally:
        pane.shutdown_jobs(timeout_ms=5000)
        pane.close()


def test_library_search_toolbar_is_shared_and_search_submission_runs_once(tmp_path):
    pane = _make_pane(tmp_path)
    try:
        pane.set_surface_group("library", "all_photos")
        assert not pane.search_toolbar.isHidden()
        assert "Albums" not in [pane.tabs.tabText(i) for i in range(pane.tabs.count())]
        assert pane.saved_searches_button.text() == "Saved searches"

        pane.search_field.setText("portrait")
        pane.search_camera.setText("Fuji")
        with patch("ui.library_pane.QInputDialog.getText", return_value=("Portraits", True)), patch.object(
            pane, "_start_job", side_effect=lambda label, run, done: run(None, None)
        ), patch.object(pane.catalog, "save_smart_album") as saved:
            pane._populate_saved_searches_menu()
            pane.saved_searches_menu.actions()[0].trigger()
            name, query = saved.call_args.args
            assert (name, query.text, query.camera, query.scope_paths) == ("Portraits", "portrait", "Fuji", ("/photos",))

        submissions: list[bool] = []
        loads: list[bool] = []
        pane.search_submitted.connect(lambda: submissions.append(True))
        pane._load_assets = lambda *, reset: loads.append(reset)
        pane._folder_status["/photos"] = "Indexing metadata…"
        pane._update_index_status()
        pane._submit_search()
        APP.processEvents()

        assert submissions == [True]
        assert loads == [True]
        assert "may be incomplete" in pane.search_coverage_label.text()
        assert pane.tabs.tabText(pane.tabs.currentIndex()) == "Search"
    finally:
        pane.shutdown_jobs(timeout_ms=5000)
        pane.close()
        APP.processEvents()


def test_selected_group_trash_is_scoped_and_global_keepers_are_protected(tmp_path):
    pane = _make_pane(tmp_path)
    try:
        keeper_one, keeper_two = "/photos/keeper-one.jpg", "/photos/keeper-two.jpg"
        candidate_one, candidate_two = "/photos/candidate-one.jpg", "/photos/candidate-two.jpg"
        first = _group("exact-one", "exact", keeper_one, (keeper_one, candidate_one, keeper_two))
        second = _group("near-two", "near", keeper_two, (keeper_two, candidate_two))
        pane._duplicate_groups = [first, second]
        pane.duplicate_list.addItem("Exact · selected")
        pane.duplicate_list.item(0).setData(Qt.ItemDataRole.UserRole, 0)
        pane.duplicate_list.setCurrentRow(0)

        assert pane._duplicate_candidate_paths("exact", group=first) == [candidate_one]
        assert pane._duplicate_candidate_paths() == [candidate_one, candidate_two]
        observed: dict[str, object] = {}

        class Dialog:
            def __init__(self, kind, paths, _parent, *, scope_label):
                observed.update(kind=kind, paths=list(paths), scope=scope_label)

            def exec(self):
                return QDialog.DialogCode.Rejected

        with patch("ui.library_pane._DuplicateTrashPreviewDialog", Dialog):
            pane.trash_selected_duplicate_candidates()
        assert observed["paths"] == [candidate_one]
        assert "selected hash duplicate group" in observed["scope"]
    finally:
        pane.shutdown_jobs(timeout_ms=5000)
        pane.close()
        APP.processEvents()


def test_trash_preview_starts_unchecked_and_names_bulk_scope(tmp_path):
    pane = _make_pane(tmp_path)
    preview = _DuplicateTrashPreviewDialog(
        "Similar photo", ["/photos/candidate.jpg"], pane,
        scope_label="all duplicate and burst groups",
    )
    try:
        assert "all duplicate and burst groups" in preview.windowTitle()
        assert preview.candidates.item(0).checkState() == Qt.CheckState.Unchecked
        assert preview.selected_paths() == []
        assert any("every proposed keeper" in label.text().lower() for label in preview.findChildren(QLabel))
    finally:
        preview.close()
        pane.shutdown_jobs(timeout_ms=5000)
        pane.close()
        APP.processEvents()


def test_batch_target_tracks_selection_and_move_preview_destination(tmp_path):
    pane = _make_pane(tmp_path)
    try:
        pane.tabs.blockSignals(True)
        pane.tabs.setCurrentIndex(pane.tabs.indexOf(pane.all_photos_page))
        pane.tabs.blockSignals(False)
        paths = ("/photos/one.jpg", "/photos/two.jpg", "/photos/three.jpg")
        pane.gallery.images = list(paths)
        pane.gallery.model.set_images(list(paths))
        pane._update_batch_selection_status()
        target = pane._library_batch_action_target()
        assert target.paths == paths
        assert pane.copy_selected_button.text() == "Copy (3)…"

        selection = pane.gallery.list_view.selectionModel()
        selection.select(pane.gallery.model.index(1, 0), QItemSelectionModel.SelectionFlag.ClearAndSelect)
        selected_target = pane._library_batch_action_target()
        assert selected_target.paths == (paths[1],)
        assert pane.copy_selected_button.text() == "Copy (1)…"

        captured: list[tuple[object, ...]] = []
        with (
            patch("ui.gallery_pane.QFileDialog.getExistingDirectory", return_value="/destination"),
            patch.object(
                pane.gallery,
                "_confirm_write_operation",
                side_effect=lambda *args, **kwargs: captured.append((args[2], args[3], kwargs["destination"])) or True,
            ),
            patch.object(pane.gallery, "_start_action_job"),
        ):
            pane._invoke_library_batch_action(pane.gallery.slotMoveSelected)
        assert captured == [(selected_target, [paths[1]], "/destination")]

        pane.tabs.setCurrentIndex(pane.tabs.indexOf(pane.batch_tools_page))
        pane._load_assets = lambda *, reset: None
        pane.load_all_photos()
        assert pane.tabs.currentWidget() is pane.batch_tools_page
    finally:
        pane.shutdown_jobs(timeout_ms=5000)
        pane.close()
        APP.processEvents()
