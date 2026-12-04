from __future__ import annotations

from queue import Empty, PriorityQueue
from pathlib import Path
from threading import Event, Lock
from time import perf_counter

from PyQt6.QtCore import QEvent, QItemSelectionModel, QUrl, QSize, Qt, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QDesktopServices, QGuiApplication, QImage, QImageReader
from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListView, QMenu, QPlainTextEdit, QProgressBar, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from app.selection import SelectionTarget
from app.services.gallery_actions import CLUSTERLENS_TRASH_DIR_NAME, GalleryActionService, RenamePreviewItem
from app.services.image_tags import ImageTagService
from app.services.photo_metadata import MetadataSidecarService
from app.services.thumbnails import ThumbnailService
from infra.logging_config import get_logger
from infra.qt_diagnostics import append_qt_diagnostic
from infra.settings import get_settings

from .error_mbox import ExifMetadataDialog, ImageTagsDialog, confirmBox, errorBox, infoBox
from .gallery_model import GalleryImageModel, GalleryItemDelegate
from .photo_inspector_dialog import PhotoInspectorDialog
from .async_job import AsyncJob, start_job_in_thread, wait_for_thread_shutdown
from .common import ResponsiveFlowLayout, build_help_inline
from .count_copy import counted, showing, thumbnail_progress
from .icons import apply_icon, themed_icon
from .theme import COLORS, get_theme_manager
from .work_coordinator import JobSpec, WorkCoordinator

LOGGER = get_logger(__name__)

MAX_PENDING_UI_ITEMS_PER_FLUSH = 24
MAX_VISIBLE_THUMBNAIL_REQUESTS_PER_CYCLE = 48
MAX_PREFETCH_THUMBNAIL_REQUESTS_PER_CYCLE = 24


GALLERY_HELP = {
    "current_group": (
        "Show which photo set gallery actions will use when nothing is explicitly selected.\n"
        "In clustering mode this is usually the selected cluster from the right pane.\n"
        "Explicitly selected photos override the current group for metadata and file actions."
    ),
    "select_current_group": (
        "Check or uncheck every image in the current group.\n"
        "The current group is usually the selected cluster in clustering mode.\n"
        "Use this when you want gallery actions to target the whole cluster quickly."
    ),
    "write_exif": (
        "Write EXIF metadata to selected photos, or to the current group if nothing is selected.\n"
        "Selected photos take priority when both targets exist.\n"
        "This does not change clustering directly, but the files themselves are updated."
    ),
    "tags": (
        "Edit image tags for selected photos, or for the current group if nothing is selected.\n"
        "Selected photos take priority when both targets exist.\n"
        "In clustering mode the current group is usually the selected cluster.\n"
        "Use Tag selected photos when you do not want this group fallback.\n"
        "The local tag database is authoritative, and EXIF mirroring is optional."
    ),
    "tags_selected_only": (
        "Edit image tags only for explicitly selected gallery tiles.\n"
        "Highlighted tiles are used first; checked tiles are used if nothing is highlighted.\n"
        "This action never falls back to the current cluster, so it is safer for small manual edits."
    ),
    "metadata_menu": (
        "Metadata tools for the current gallery target.\n"
        "Use Tag selected photos for small manual edits; this menu contains broader metadata actions for the resolved target."
    ),
    "file_ops_menu": (
        "Copy, move, or send selected photos to ClusterLens Trash, or use the current group if nothing is selected.\n"
        "Destructive actions stay separated from the primary photo action row."
    ),
    "more_menu": (
        "Less frequent gallery utilities: copy paths, export paths, and retry failed thumbnails.\n"
        "These actions use the same checked-images-first target rules unless the action says otherwise."
    ),
    "open_folder": (
        "Open the containing folder for selected photos, or for the current group if nothing is selected.\n"
        "Selected photos take priority.\n"
        "If the selection spans multiple folders, the app opens a limited number and reports the rest."
    ),
    "copy_paths": (
        "Copy paths for selected photos, or for the current group if nothing is selected.\n"
        "Selected photos take priority.\n"
        "Paths are copied as newline-separated text so they can be pasted into editors or scripts."
    ),
    "export_paths": (
        "Export paths for selected photos, or for the current group if nothing is selected.\n"
        "Selected photos take priority.\n"
        "The export writes one absolute path per line to a text file."
    ),
    "copy_selection": (
        "Copy selected photos, or the current group if nothing is selected.\n"
        "Selected photos take priority.\n"
        "Copied files inherit image tags inside the app's tag database."
    ),
    "move_selection": (
        "Move selected photos, or the current group if nothing is selected.\n"
        "Selected photos take priority.\n"
        "Moved files keep their image tags by updating the tag database paths."
    ),
    "rename_selection": (
        "Preview an in-place batch rename before any file is changed.\n"
        "The template keeps each original extension and supports {stem}, {index}, {date}, {year}, {month}, and {day}.\n"
        "Any collision blocks the whole operation. Completed renames are available from Safety & Recovery."
    ),
    "delete_selection": (
        "Move selected photos to ClusterLens Trash, or use the current group if nothing is selected.\n"
        "Selected photos take priority.\n"
        "Use this carefully because the whole selected cluster can become the current group."
    ),
    "retry_failed": (
        "Retry thumbnail loading for visible images that previously failed.\n"
        "This only affects gallery preview loading, not tags or clustering data.\n"
        "Use it after temporary IO errors or when files become available again."
    ),
}


class BatchRenameDialog(QDialog):
    """A deliberately small, review-first surface for source filename edits."""

    def __init__(self, image_paths: list[str], parent=None) -> None:
        super().__init__(parent)
        self._image_paths = list(image_paths)
        self.setWindowTitle("Preview batch rename")
        self.setModal(True)
        self.resize(720, 500)
        layout = QVBoxLayout(self)
        note = QLabel(
            "Template creates the filename before its existing extension. "
            "Use {stem}, {index}, {date}, {year}, {month}, or {day}; date fields use the file modification date here. "
            "For example: {date}_{index:04d}_{stem}.",
            self,
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        self.template_input = QLineEdit("{date}_{index:04d}_{stem}", self)
        self.template_input.setAccessibleName("Batch rename template")
        self.template_input.setToolTip(GALLERY_HELP["rename_selection"])
        self.template_input.textChanged.connect(self._refresh_preview)
        layout.addWidget(self.template_input)
        self.summary_label = QLabel("", self)
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)
        self.preview_text = QPlainTextEdit(self)
        self.preview_text.setReadOnly(True)
        self.preview_text.setAccessibleName("Batch rename preview")
        layout.addWidget(self.preview_text, stretch=1)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel, self)
        self.apply_button = self.buttons.addButton("Rename files", QDialogButtonBox.ButtonRole.AcceptRole)
        self.apply_button.setToolTip("Apply only this complete, collision-free preview. Every completed rename is journaled for Recovery.")
        self.buttons.rejected.connect(self.reject)
        self.apply_button.clicked.connect(self.accept)
        layout.addWidget(self.buttons)
        self._preview: list[RenamePreviewItem] = []
        self._refresh_preview()

    @property
    def preview(self) -> list[RenamePreviewItem]:
        return list(self._preview)

    @property
    def template(self) -> str:
        return self.template_input.text().strip()

    def _refresh_preview(self) -> None:
        self._preview = GalleryActionService.preview_renames(self._image_paths, self.template_input.text())
        ready = [item for item in self._preview if item.is_ready]
        blocked = [item for item in self._preview if not item.is_ready]
        self.summary_label.setText(
            f"{len(ready)} of {len(self._preview)} files are ready. "
            + ("Fix every blocked row before renaming." if blocked else "Review the targets, then confirm to start a cancellable job.")
        )
        rows = []
        for item in self._preview:
            source = Path(item.source_path).name or item.source_path
            target = Path(item.target_path).name if item.target_path else "—"
            suffix = f"  [BLOCKED: {item.reason}]" if item.reason else ""
            rows.append(f"{source}  →  {target}{suffix}")
        self.preview_text.setPlainText("\n".join(rows))
        self.apply_button.setEnabled(bool(ready) and not blocked)


class ThumbnailRequestQueue:
    def __init__(self) -> None:
        self._stop = Event()
        self._queue: PriorityQueue[tuple[int, int, int]] = PriorityQueue()
        self._lock = Lock()
        self._desired_priority: dict[int, int] = {}
        self._inflight: set[tuple[int, int]] = set()
        self._seq = 0
        self._generation = 0
        self._images: list[str] = []
        self._image_size = 0

    def cancel(self) -> None:
        self._stop.set()

    def configure(self, generation: int, images: list[str], image_size: int) -> None:
        with self._lock:
            self._generation = int(generation)
            self._images = list(images)
            self._image_size = int(image_size)
            self._desired_priority.clear()
            self._inflight.clear()
            self._seq = 0
        self.clear_queue()

    def clear_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                break

    def enqueue(self, indexes: list[int], *, priority: int) -> None:
        if not indexes:
            return
        priority = int(priority)
        with self._lock:
            for index in indexes:
                index = int(index)
                if index < 0:
                    continue
                existing = self._desired_priority.get(index)
                if existing is not None and existing <= priority:
                    continue
                self._desired_priority[index] = priority
                self._seq += 1
                self._queue.put((priority, self._seq, index))

    def retain_indexes(self, indexes: set[int]) -> set[int]:
        """Discard queued work that cannot paint in the current viewport.

        Image decoding is not safely interruptible once a worker has started,
        so active requests are retained until completion.  Queued work is cheap
        to invalidate and must never hold back a newly visible tile.
        """
        allowed = {int(index) for index in indexes if int(index) >= 0}
        with self._lock:
            dropped = {index for index in self._desired_priority if index not in allowed}
            for index in dropped:
                self._desired_priority.pop(index, None)
            return dropped

    def complete(self, generation: int, index: int) -> None:
        with self._lock:
            self._inflight.discard((int(generation), int(index)))

    def is_inflight(self, index: int) -> bool:
        with self._lock:
            return (int(self._generation), int(index)) in self._inflight

    def get_next(self, timeout_s: float = 0.2) -> tuple[int, int, str, int] | None:
        if self._stop.is_set():
            return None
        try:
            priority, _seq, index = self._queue.get(timeout=timeout_s)
        except Empty:
            return None
        with self._lock:
            if self._stop.is_set():
                return None
            desired = self._desired_priority.get(index)
            generation = self._generation
            images = self._images
            image_size = self._image_size
            if desired != priority:
                # Stale request; a newer priority was queued.
                return None
            self._desired_priority.pop(index, None)
            self._inflight.add((generation, index))
        if index >= len(images):
            return None
        return generation, index, images[index], image_size


class ImageLoaderThread(QThread):
    image_loaded = pyqtSignal(int, int, str, object)
    image_failed = pyqtSignal(int, int, str, str)

    def __init__(self, request_queue: ThumbnailRequestQueue, thumbnail_service: ThumbnailService, parent=None):
        super().__init__(parent)
        self.request_queue = request_queue
        self.thumbnail_service = thumbnail_service
        self.setObjectName(f"ImageLoaderThread:{id(self):x}")

    def run(self):
        append_qt_diagnostic(f"[ThreadStart] {self.objectName()}")
        while True:
            item = self.request_queue.get_next(timeout_s=0.2)
            if item is None:
                if self.request_queue._stop.is_set():  # noqa: SLF001
                    append_qt_diagnostic(f"[ThreadFinish] {self.objectName()} stopped=True")
                    return
                continue
            generation, index, image_path, image_size = item
            try:
                qimage = self.thumbnail_service.load_qimage(image_path, image_size)
                if qimage.isNull():
                    raise ValueError("QImage decode returned null")
                self.image_loaded.emit(generation, index, image_path, qimage)
            except Exception as exc:
                self.image_failed.emit(generation, index, image_path, str(exc))
            finally:
                self.request_queue.complete(generation, index)


class GalleryPane(QWidget):
    first_paint_ready = pyqtSignal(int)
    image_selected = pyqtSignal(str)
    add_to_review_requested = pyqtSignal(list)
    remove_from_review_requested = pyqtSignal(list)
    paths_removed = pyqtSignal(list)
    paths_renamed = pyqtSignal(list)
    metadata_changed = pyqtSignal(list)
    recoverable_operation_completed = pyqtSignal(str)
    visible_paths_changed = pyqtSignal(list)
    empty_select_folder_requested = pyqtSignal()
    empty_run_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = get_settings()
        self.job_manager = None
        self.work_coordinator: WorkCoordinator | None = None
        self.job_origin = "Photos"
        self.image_size = self.settings.thumbnail_size
        self.max_thumbnail_workers = int(self.settings.max_thumbnail_workers)
        self.thumbnail_prefetch_rows = int(self.settings.thumbnail_prefetch_rows)
        self.images: list[str] = []
        self.request_generation = 0
        self._last_visible_paths: tuple[str, ...] = ()
        self.loader_queue = ThumbnailRequestQueue()
        self.loader_threads: list[ImageLoaderThread] = []
        self._retained_loader_threads: list[ImageLoaderThread] = []
        self._active_action_thread = None
        self._active_action_job = None
        self._retained_action_refs: list[tuple[object | None, object | None]] = []
        self._action_thread_jobs: dict[object, object | None] = {}
        self._active_action_job_id: int | None = None
        self.loaded_indexes: set[int] = set()
        self.failed_indexes: set[int] = set()
        self.pending_indexes: set[int] = set()
        self._active_thumbnail_indexes: set[int] = set()
        self._last_viewport_first_row: int | None = None
        self.pending_ui_items: list[tuple[int, str, QImage]] = []
        self.thumbnail_service = ThumbnailService(qimage_cache_size=self.settings.thumbnail_cache_size)
        self.action_service = GalleryActionService()
        self.read_only_mode = False
        self.image_tag_service: ImageTagService | None = None
        self.first_paint_start = 0.0
        self.first_paint_emitted = False
        self.membership_context: dict[str, dict[str, dict[str, object]]] = {}
        self.metrics_context: dict[str, dict[str, object]] = {}
        self.inspector_context_provider = None  # optional callable(path) -> dict
        self.inspector_display_mode = "advanced"
        self.face_edit_service_provider = None
        # Optional production-shell hook used when face services are lazy.
        # Signature: (image_path, on_ready, on_failed) -> None.
        self.face_edit_request_handler = None
        self.face_edit_saved_callback = None
        self.face_draft_provider = None
        self.face_draft_updated_callback = None
        self.face_box_drag_enabled_provider = None
        self.face_box_move_callback = None
        self.face_remove_all_callback = None
        self.face_reset_draft_callback = None
        self.face_auto_clean_callback = None
        self.action_target_provider = None
        self._action_target_override: SelectionTarget | None = None
        self.context_menu_action_provider = None
        self.metadata_service = None
        self.image_tag_service = None
        self.review_action_mode = "add"
        self._face_box_drag_state = None
        self.main_layout = QVBoxLayout(self)
        # Advanced Organize can leave this gallery a narrow centre column
        # between the controls and comparison panes. A flow preserves every
        # action label by using a second row instead of Qt eliding text.
        self.action_bar = ResponsiveFlowLayout(spacing=6)
        self.status_label = QLabel("")
        self.progress_bar = QProgressBar()
        self.model = GalleryImageModel(self)
        self.delegate = GalleryItemDelegate(self.image_size, self)
        self.delegate.copy_requested.connect(self._copy_image_to_clipboard)
        self._item_spacing = 12
        self.refresh_timer = QTimer(self)
        self.refresh_timer.setSingleShot(True)
        self.refresh_timer.timeout.connect(self.load_visible_images)
        self.flush_timer = QTimer(self)
        self.flush_timer.setSingleShot(True)
        self.flush_timer.timeout.connect(self.flush_pending_ui_items)
        self._shutting_down = False
        self._build_ui()

    def _build_ui(self):
        self.target_hint_label = QLabel("Group: visible photos")
        self.select_group_button = QPushButton("Select current group")
        self.selected_tags_button = QPushButton("Tag selected photos")
        self.open_folder_button = QPushButton("Reveal folder")
        self.actions_menu_button = QPushButton("More actions")

        self.metadata_menu = QMenu("Metadata", self)
        self.file_ops_menu = QMenu("File actions", self)
        self.more_menu = QMenu("Utilities", self)
        self.actions_menu = QMenu(self.actions_menu_button)
        self.actions_menu_button.setMenu(self.actions_menu)
        self.action_bar.addWidget(
            build_help_inline(
                self.target_hint_label,
                GALLERY_HELP["current_group"],
                help_key="current_group",
            )
        )
        self.action_bar.addWidget(build_help_inline(self.select_group_button, GALLERY_HELP["select_current_group"], help_key="select_current_group"))
        self.action_bar.addWidget(build_help_inline(self.selected_tags_button, GALLERY_HELP["tags_selected_only"], help_key="tags_selected_only"))
        self.action_bar.addWidget(build_help_inline(self.open_folder_button, GALLERY_HELP["open_folder"], help_key="open_folder"))
        self.action_bar.addWidget(build_help_inline(self.actions_menu_button, GALLERY_HELP["more_menu"], help_key="more_menu"))
        self.main_layout.addLayout(self.action_bar)

        self.empty_state = QWidget(self)
        self.empty_state.setObjectName("galleryEmptyState")
        self.empty_state.setAccessibleName("Empty gallery")
        empty_layout = QVBoxLayout(self.empty_state)
        empty_layout.setContentsMargins(32, 32, 32, 32)
        empty_layout.setSpacing(10)
        empty_layout.addStretch(1)
        self.empty_state_title = QLabel("No photos to show")
        self.empty_state_title.setProperty("role", "section")
        self.empty_state_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_state_description = QLabel("Choose a folder to begin.")
        self.empty_state_description.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_state_description.setWordWrap(True)
        self.empty_state_description.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        self._sync_empty_state_description_height()
        empty_actions = QHBoxLayout()
        empty_actions.addStretch(1)
        self.empty_select_folder_button = QPushButton("Choose folder")
        self.empty_select_folder_button.setProperty("kind", "primary")
        self.empty_run_button = QPushButton("Organize photos")
        apply_icon(self.empty_select_folder_button, "folder")
        apply_icon(self.empty_run_button, "scan")
        self.empty_select_folder_button.clicked.connect(self.empty_select_folder_requested.emit)
        self.empty_run_button.clicked.connect(self.empty_run_requested.emit)
        empty_actions.addWidget(self.empty_select_folder_button)
        empty_actions.addWidget(self.empty_run_button)
        empty_actions.addStretch(1)
        empty_layout.addWidget(self.empty_state_title)
        empty_layout.addWidget(self.empty_state_description)
        empty_layout.addLayout(empty_actions)
        empty_layout.addStretch(1)
        self.main_layout.addWidget(self.empty_state, stretch=1)

        self.list_view = QListView()
        self.list_view.setAccessibleName("Photo results")
        self.list_view.setAccessibleDescription("Photo tiles. Use arrow keys to move, Space to select, and Enter to open the inspector.")
        self.list_view.setModel(self.model)
        self.list_view.setItemDelegate(self.delegate)
        self.list_view.setViewMode(QListView.ViewMode.IconMode)
        self.list_view.setLayoutMode(QListView.LayoutMode.Batched)
        self.list_view.setBatchSize(24)
        self.list_view.setResizeMode(QListView.ResizeMode.Adjust)
        self.list_view.setMovement(QListView.Movement.Static)
        self.list_view.setUniformItemSizes(True)
        self.list_view.setSpacing(self._item_spacing)
        self.list_view.setGridSize(QSize(self.delegate.card_width + self._item_spacing, self.delegate.card_height + self._item_spacing))
        self.list_view.setSelectionMode(QListView.SelectionMode.ExtendedSelection)
        self.list_view.selectionModel().selectionChanged.connect(lambda *_args: self.refresh_selection_target_hint())
        self.list_view.clicked.connect(self.on_item_clicked)
        self.list_view.doubleClicked.connect(self.on_item_double_clicked)
        self.list_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list_view.customContextMenuRequested.connect(self.on_context_menu)
        self.list_view.viewport().installEventFilter(self)
        self.list_view.verticalScrollBar().valueChanged.connect(self.schedule_visible_refresh)
        self.list_view.horizontalScrollBar().valueChanged.connect(self.schedule_visible_refresh)
        self.main_layout.addWidget(self.list_view)
        self.list_view.hide()

        self.status_label.setWordWrap(True)
        self.main_layout.addWidget(self.status_label)
        self.progress_bar.hide()
        self.main_layout.addWidget(self.progress_bar)

        self.select_group_button.clicked.connect(self.select_current_group)
        self.selected_tags_button.clicked.connect(self.slotEditSelectedOnlyTags)
        self.open_folder_button.clicked.connect(self.slotOpenSelectedFolders)
        self.write_exif_action = self._add_menu_action(self.metadata_menu, "Write EXIF to current target", GALLERY_HELP["write_exif"], self.slotAddExif)
        self.tags_checked_group_action = self._add_menu_action(self.metadata_menu, "Tag current target", GALLERY_HELP["tags"], self.slotEditTags)
        self.export_sidecars_action = self._add_menu_action(self.metadata_menu, "Export sidecars", GALLERY_HELP["metadata_menu"], self.slotExportMetadataSidecars)
        self.import_sidecars_action = self._add_menu_action(self.metadata_menu, "Import sidecars", GALLERY_HELP["metadata_menu"], self.slotImportMetadataSidecars)
        self.copy_selection_action = self._add_menu_action(self.file_ops_menu, "Copy current target", GALLERY_HELP["copy_selection"], self.slotCopySelected)
        self.move_selection_action = self._add_menu_action(self.file_ops_menu, "Move current target", GALLERY_HELP["move_selection"], self.slotMoveSelected)
        self.rename_selection_action = self._add_menu_action(self.file_ops_menu, "Preview batch rename for current target", GALLERY_HELP["rename_selection"], self.slotPreviewBatchRename)
        self.delete_selection_action = self._add_menu_action(self.file_ops_menu, "Move current target to ClusterLens Trash", GALLERY_HELP["delete_selection"], self.slotDeleteSelect)
        self._refresh_theme_icons()
        theme_manager = get_theme_manager()
        if theme_manager is not None:
            theme_manager.theme_changed.connect(self._refresh_theme_icons)
        self.copy_paths_action = self._add_menu_action(self.more_menu, "Copy paths", GALLERY_HELP["copy_paths"], self.slotCopySelectedPaths)
        self.export_paths_action = self._add_menu_action(self.more_menu, "Export paths", GALLERY_HELP["export_paths"], self.slotExportSelectedPaths)
        self.retry_failed_action = self._add_menu_action(self.more_menu, "Retry failed thumbnails", GALLERY_HELP["retry_failed"], self.retry_failed_visible)
        self.actions_menu.addMenu(self.metadata_menu)
        self.actions_menu.addMenu(self.file_ops_menu)
        for action in self.more_menu.actions():
            self.actions_menu.addAction(action)
        self._group_action_widgets = [
            self.target_hint_label,
            self.select_group_button,
        ]
        self._metadata_action_widgets = [
            self.selected_tags_button,
        ]
        self._file_action_widgets = [
            self.open_folder_button,
            self.actions_menu_button,
        ]
        self._busy_action_widgets = [
            self.select_group_button,
            self.selected_tags_button,
            self.open_folder_button,
            self.actions_menu_button,
        ]
        self._mutation_widgets = [
            self.selected_tags_button,
        ]
        self._mutation_actions = [
            self.write_exif_action,
            self.tags_checked_group_action,
            self.copy_selection_action,
            self.move_selection_action,
            self.rename_selection_action,
            self.delete_selection_action,
            self.import_sidecars_action,
        ]
        self._base_mutation_tooltips = {widget: widget.toolTip() or "" for widget in self._mutation_widgets}
        self._apply_read_only_state()

    def set_empty_state(
        self,
        title: str,
        description: str,
        *,
        show_select_folder: bool = False,
        show_run: bool = False,
    ) -> None:
        self.empty_state_title.setText(str(title or "No photos to show"))
        self.empty_state_description.setText(str(description or ""))
        self.empty_select_folder_button.setVisible(bool(show_select_folder))
        self.empty_run_button.setVisible(bool(show_run))
        if not self.images:
            self.empty_state.show()

    @staticmethod
    def _add_menu_action(menu: QMenu, text: str, tooltip: str, callback):
        action = menu.addAction(text)
        action.setToolTip(str(tooltip or ""))
        action.setStatusTip(str(tooltip or "").splitlines()[0] if tooltip else "")
        action.triggered.connect(lambda _checked=False, cb=callback: cb())
        return action

    def _refresh_theme_icons(self, *_args) -> None:
        if hasattr(self, "delete_selection_action"):
            self.delete_selection_action.setIcon(themed_icon("delete", color=COLORS["danger_text"]))

    def on_context_menu(self, pos) -> None:
        index = self.list_view.indexAt(pos)
        if not index.isValid():
            return
        selection_model = self.list_view.selectionModel()
        if selection_model is not None and not selection_model.isSelected(index):
            self.list_view.setCurrentIndex(index)
            selection_model.select(
                index,
                QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows,
            )
        image_path = index.data(self.model.PathRole)
        if not image_path:
            return
        inspector_context = self._inspector_context_for_path(str(image_path))
        can_request_face_edit = bool(
            not self.read_only_mode
            and (
                self._active_face_edit_service() is not None
                or callable(self.face_edit_request_handler)
            )
        )
        can_edit_faces = bool(can_request_face_edit and self._active_face_edit_service() is not None)
        can_remove_all_faces = bool(can_edit_faces and callable(self.face_remove_all_callback))
        can_reset_face_draft = bool(can_edit_faces and callable(self.face_reset_draft_callback))
        can_auto_clean_faces = bool(can_edit_faces and callable(self.face_auto_clean_callback))
        menu = QMenu(self)
        open_inspector = menu.addAction("Open Inspector")
        edit_faces = menu.addAction("Edit Face Regions") if can_request_face_edit else None
        auto_clean_faces = menu.addAction("Auto-Clean This Image") if can_auto_clean_faces else None
        remove_all_faces = menu.addAction("Remove All Face Boxes From This Image") if can_remove_all_faces else None
        reset_face_draft = menu.addAction("Reset Face Draft For This Image") if can_reset_face_draft else None
        open_folder = menu.addAction("Open Containing Folder")
        copy_path = menu.addAction("Copy Path")
        copy_paths_action = menu.addAction("Copy Paths (Selection)")
        export_paths_action = menu.addAction("Export Paths (Selection)")
        copy_image = menu.addAction("Copy Image")
        review_action = None
        if self.review_action_mode == "remove":
            review_action = menu.addAction("Remove From Review")
        elif self.review_action_mode == "add":
            review_action = menu.addAction("Add To Review")
        context_callbacks: dict[object, object] = {}
        if callable(self.context_menu_action_provider):
            try:
                extra_actions = self.context_menu_action_provider(str(image_path)) or []
            except Exception:
                LOGGER.exception("Gallery context-menu action provider failed image_path=%s", image_path)
                extra_actions = []
            for item in extra_actions:
                try:
                    text, tooltip, callback, enabled = item
                except (TypeError, ValueError):
                    continue
                if not callable(callback):
                    continue
                extra_action = self._add_menu_action(menu, str(text), str(tooltip), lambda: None)
                extra_action.setEnabled(bool(enabled))
                context_callbacks[extra_action] = callback
        menu.addSeparator()
        move_to_trash = menu.addAction("Move to ClusterLens Trash (selection)")
        move_to_dir = menu.addAction("Move To... (Selection)")
        rename_selection = menu.addAction("Preview Batch Rename (Selection)")
        move_to_trash.setEnabled(not self.read_only_mode)
        move_to_dir.setEnabled(not self.read_only_mode)
        rename_selection.setEnabled(not self.read_only_mode)
        action = menu.exec(self.list_view.viewport().mapToGlobal(pos))
        if action in context_callbacks:
            context_callbacks[action]()
        elif action == open_inspector:
            self.on_item_double_clicked(index)
        elif edit_faces is not None and action == edit_faces:
            self._request_face_edit(index)
        elif auto_clean_faces is not None and action == auto_clean_faces:
            try:
                self.face_auto_clean_callback(str(image_path))
            except Exception:
                LOGGER.exception("Gallery auto-clean face boxes failed image_path=%s", image_path)
        elif remove_all_faces is not None and action == remove_all_faces:
            try:
                self.face_remove_all_callback(str(image_path))
            except Exception:
                LOGGER.exception("Gallery remove-all face boxes failed image_path=%s", image_path)
        elif reset_face_draft is not None and action == reset_face_draft:
            try:
                self.face_reset_draft_callback(str(image_path))
            except Exception:
                LOGGER.exception("Gallery reset face draft failed image_path=%s", image_path)
        elif action == open_folder:
            try:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(str(image_path)).parent)))
            except Exception:
                pass
        elif action == copy_path:
            try:
                QGuiApplication.clipboard().setText(str(image_path))
            except Exception:
                pass
        elif action == copy_paths_action:
            self.slotCopySelectedPaths()
        elif action == export_paths_action:
            self.slotExportSelectedPaths()
        elif action == copy_image:
            try:
                img = QImage(str(image_path))
                if not img.isNull():
                    QGuiApplication.clipboard().setImage(img)
            except Exception:
                pass
        elif review_action is not None and action == review_action:
            selected = self.model.checked_paths() or [str(image_path)]
            if self.review_action_mode == "remove":
                self.remove_from_review_requested.emit(selected)
            else:
                self.add_to_review_requested.emit(selected)
        elif action == move_to_trash:
            self.slotDeleteSelect()
        elif action == move_to_dir:
            self.slotMoveSelected()
        elif action == rename_selection:
            self.slotPreviewBatchRename()

    def select_current_group(self) -> None:
        target = self.current_group_target()
        if target is None or not target.paths:
            self.status_label.setText("No group is available for selection.")
            return
        checked = set(self.model.checked_paths())
        group_paths = set(target.paths)
        if group_paths.issubset(checked):
            self.model.set_checked_paths(checked - group_paths)
            self.status_label.setText(f"Unselected {len(target.paths)} images from {target.label}.")
            return
        self.model.set_checked_paths(checked | group_paths)
        self.status_label.setText(f"Selected {len(target.paths)} images from {target.label}.")

    def retry_failed_visible(self) -> None:
        visible, _prefetch = self._visible_and_prefetch_indexes()
        retried = 0
        for index in visible:
            if index in self.failed_indexes:
                self.failed_indexes.discard(index)
                self.model.set_loading(index)
                retried += 1
        if retried:
            self.status_label.setText(f"Retrying {retried} failed thumbnails...")
            self.schedule_visible_refresh()

    def _set_action_busy(self, busy: bool, status: str = "") -> None:
        for button in getattr(self, "_busy_action_widgets", []):
            try:
                button.setEnabled(not busy)
            except Exception:
                pass
        if busy:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.show()
        else:
            self.progress_bar.hide()
        if status:
            self.status_label.setText(status)

    def configure_jobs(
        self,
        job_manager,
        work_coordinator: WorkCoordinator | None = None,
        *,
        origin: str = "Photos",
    ) -> None:
        self.job_manager = job_manager
        self.work_coordinator = work_coordinator
        self.job_origin = str(origin or "Photos")

    def _start_action_job(
        self,
        label: str,
        fn,
        on_completed,
        *,
        source_reads: tuple[str, ...] = (),
        source_writes: tuple[str, ...] = (),
        data_home_read: bool = False,
        data_home_write: bool = False,
    ) -> None:
        if self._active_action_job is not None:
            try:
                if self._active_action_thread is None or self._active_action_thread.isRunning():
                    errorBox("Busy", "Another gallery operation is already running.")
                    return
            except RuntimeError:
                self._active_action_thread = None
                self._active_action_job = None
                self._active_action_job_id = None

        job = AsyncJob(fn)
        job.progress.connect(self._on_action_progress)
        job_id: int | None = None
        coordinated = self.work_coordinator is not None
        spec = JobSpec(
            label,
            origin=self.job_origin,
            io_bound=True,
            source_reads=source_reads,
            source_writes=source_writes,
            data_home_read=data_home_read,
            data_home_write=data_home_write,
        )
        if self.job_manager is not None and not coordinated:
            job_id = self.job_manager.register_job(label, cancel_fn=job.cancel, origin=self.job_origin)
            self._active_action_job_id = job_id
            job.progress.connect(
                lambda value, text, job_id=job_id: self.job_manager.update(
                    job_id,
                    progress=value,
                    text=text,
                )
            )

        def _finish(status: str, error: str = "") -> None:
            if self.job_manager is not None and job_id is not None and not coordinated:
                self.job_manager.finish(job_id, status=status, error=error)
            if self._active_action_job_id == job_id:
                self._active_action_job_id = None
            if self._active_action_job is job and self._active_action_thread is None:
                self._active_action_job = None

        def _on_failed(message: str) -> None:
            self._set_action_busy(False)
            _finish("failed", message)
            errorBox(f"{label} failed", message)

        def _on_cancelled() -> None:
            self._set_action_busy(False, "Cancelled.")
            _finish("cancelled")

        def _on_completed(result) -> None:
            self._set_action_busy(False)
            # Allow cooperative-cancel jobs to report partial completion.
            if getattr(result, "cancelled", False):
                _finish("cancelled")
            else:
                _finish("finished")
            on_completed(result)

        job.failed.connect(_on_failed)
        job.cancelled.connect(_on_cancelled)
        job.completed.connect(_on_completed)
        self._active_action_job = job
        self._set_action_busy(True, f"{label} queued...")

        def _launch(_use_cpu_fallback: bool = False) -> None:
            thread = start_job_in_thread(job)
            self._action_thread_jobs[thread] = job
            thread.finished.connect(
                lambda thread=thread: self._on_action_thread_finished(thread),
                Qt.ConnectionType.QueuedConnection,
            )
            self._active_action_thread = thread
            self._set_action_busy(True, f"{label} running...")

        if self.work_coordinator is not None:
            job_id = self.work_coordinator.submit_async_job(spec, job, _launch)
            state = self.job_manager.get(job_id) if self.job_manager is not None else None
            if state is not None and state.status in {"queued", "running", "cancelling"}:
                self._active_action_job_id = job_id
        else:
            _launch()
        if self.job_manager is not None and self._active_action_job_id is not None:
            state = self.job_manager.get(self._active_action_job_id)
            if state is not None and state.status == "running":
                self.job_manager.update(self._active_action_job_id, progress=None, text="Running")

    def _on_action_progress(self, value: int, text: str) -> None:
        try:
            if int(value) < 0:
                self.progress_bar.setRange(0, 0)
            else:
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(max(0, min(100, int(value))))
        except Exception:
            pass
        if text:
            try:
                self.status_label.setText(str(text))
            except Exception:
                pass

    def _summarize_action_result(self, result, *, verb: str, target_label: str, changed_label: str = "changed") -> str:
        changed = list(getattr(result, "changed_paths", []))
        affected = list(getattr(result, "affected_paths", []))
        failures = list(getattr(result, "failures", []))
        success_count = len(changed) if changed else len(affected)
        audit_log_path = str(getattr(result, "audit_log_path", "") or "")
        journal_path = str(getattr(result, "journal_path", "") or "")
        lines = [
            f"{verb} {success_count} item(s) from {target_label}.",
            f"Successful {changed_label}: {success_count}",
            f"Failures: {len(failures)}",
        ]
        if journal_path:
            lines.append(f"Operation journal: {journal_path}")
        if audit_log_path:
            lines.append(f"Audit log: {audit_log_path}")
        if failures:
            lines.append("")
            lines.append("First failures:")
            lines.extend(str(failure) for failure in failures[:8])
        return "\n".join(lines)

    def _show_action_result(self, title: str, result, *, verb: str, target_label: str, changed_label: str = "changed") -> None:
        failures = list(getattr(result, "failures", []))
        summary = self._summarize_action_result(result, verb=verb, target_label=target_label, changed_label=changed_label)
        self.status_label.setText(summary.splitlines()[0] if summary else title)
        operation_id = getattr(result, "operation_id", "")
        if operation_id and getattr(result, "changed_paths", ()) and getattr(result, "operation", "") in {"delete_to_trash", "move", "rename"}:
            self.recoverable_operation_completed.emit(operation_id)
        if failures:
            errorBox(f"{title} completed with errors", summary)
        else:
            infoBox(title, summary)

    def slotDeleteSelect(self):
        if not self._require_write_enabled("move photos to ClusterLens Trash"):
            return
        target = self._selection_for_actions()
        if target is None:
            return
        source_paths = target.as_list()
        if not self._confirm_write_operation(
            "Move photos to ClusterLens Trash?",
            "Move to the local ClusterLens Trash folder",
            target,
            source_paths,
            destination=f"{CLUSTERLENS_TRASH_DIR_NAME} beside each source folder",
            recoverability="Recoverable from Safety & Recovery while the moved files remain available.",
        ):
            self.status_label.setText("Move to ClusterLens Trash cancelled.")
            return

        def _run(progress, cancel_check):
            return self.action_service.move_to_trash(source_paths, progress_callback=progress, cancel_check=cancel_check)

        def _done(result) -> None:
            if self.image_tag_service is not None:
                try:
                    self.image_tag_service.sync_moved_paths(list(getattr(result, "changed_paths", [])))
                except Exception:
                    pass
            moved = {src for src, _dst in getattr(result, "changed_paths", [])}
            if moved:
                self.remove_images(list(moved))
                self.paths_removed.emit(sorted(moved))
            self._show_action_result(
                "Move to ClusterLens Trash complete",
                result,
                verb="Moved",
                target_label=target.label,
                changed_label="ClusterLens Trash moves",
            )

        trash_directories = tuple(
            str(Path(path).parent / CLUSTERLENS_TRASH_DIR_NAME) for path in source_paths
        )
        self._start_action_job(
            "Moving images to ClusterLens Trash",
            _run,
            _done,
            source_writes=tuple(source_paths) + trash_directories,
            data_home_write=self.image_tag_service is not None,
        )

    def slotMoveSelected(self):
        if not self._require_write_enabled("move photos"):
            return
        target = self._selection_for_actions()
        if target is None:
            return
        destination = QFileDialog.getExistingDirectory(self, "Move Selected Images")
        if not destination:
            return
        source_paths = target.as_list()
        if not self._confirm_write_operation(
            "Move photos?",
            "Move",
            target,
            source_paths,
            destination=destination,
            recoverability="Journaled and recoverable when destination files remain available and original paths are free.",
        ):
            self.status_label.setText("Move cancelled.")
            return

        def _run(progress, cancel_check):
            return self.action_service.move_to_directory(
                source_paths,
                destination,
                progress_callback=progress,
                cancel_check=cancel_check,
            )

        def _done(result) -> None:
            if self.image_tag_service is not None:
                try:
                    self.image_tag_service.sync_moved_paths(list(getattr(result, "changed_paths", [])))
                except Exception:
                    pass
            moved = {src for src, _dst in getattr(result, "changed_paths", [])}
            if moved:
                self.remove_images(list(moved))
                self.paths_removed.emit(sorted(moved))
            self._show_action_result("Move complete", result, verb="Moved", target_label=target.label, changed_label="moves")

        self._start_action_job(
            "Moving images",
            _run,
            _done,
            source_writes=tuple(source_paths) + (str(destination),),
            data_home_write=self.image_tag_service is not None,
        )

    def slotPreviewBatchRename(self) -> None:
        if not self._require_write_enabled("rename photo files"):
            return
        target = self._selection_for_actions()
        if target is None:
            return
        source_paths = target.as_list()
        dialog = BatchRenameDialog(source_paths, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            self.status_label.setText("Batch rename cancelled. No files were changed.")
            return
        preview = dialog.preview
        if not preview or any(not item.is_ready for item in preview):
            self.status_label.setText("Batch rename preview is no longer safe. No files were changed.")
            return
        if not self._confirm_write_operation(
            "Rename photo files?",
            f"Rename with template: {dialog.template}",
            target,
            source_paths,
            destination="Same folders; filenames only",
            recoverability="Each completed rename is journaled and can be restored from Safety & Recovery while the renamed file remains available.",
        ):
            self.status_label.setText("Batch rename cancelled. No files were changed.")
            return

        def _run(progress, cancel_check):
            # Rebuild immediately before mutation so a file created after the
            # user inspected the preview becomes a visible blocked result.
            refreshed = self.action_service.preview_renames(source_paths, dialog.template)
            return self.action_service.rename_files(refreshed, progress_callback=progress, cancel_check=cancel_check)

        def _done(result) -> None:
            changed = list(getattr(result, "changed_paths", []))
            if self.image_tag_service is not None and changed:
                try:
                    self.image_tag_service.sync_moved_paths(changed)
                except Exception:
                    LOGGER.exception("Could not update tag paths after batch rename")
            if changed:
                replacements = {str(source): str(destination) for source, destination in changed}
                self.update_gallery_with_options(
                    images=[replacements.get(str(path), str(path)) for path in self.images],
                    clear_pixmaps=True,
                    reset_scroll=False,
                )
                self.paths_renamed.emit(changed)
            self._show_action_result("Batch rename complete", result, verb="Renamed", target_label=target.label, changed_label="renames")

        self._start_action_job(
            "Renaming photo files",
            _run,
            _done,
            source_writes=tuple(source_paths) + tuple(item.target_path for item in preview),
            data_home_write=self.image_tag_service is not None,
        )

    def slotAddExif(self):
        if not self._require_write_enabled("write EXIF metadata"):
            return
        dialog = ExifMetadataDialog(self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        key, value = dialog.get_pair()
        if not key or not value:
            self.status_label.setText("EXIF write cancelled.")
            return
        target = self._selection_for_actions()
        if target is None:
            return
        source_paths = target.as_list()
        if not self._confirm_write_operation(
            "Write EXIF metadata?",
            f"Write EXIF field {key}",
            target,
            source_paths,
            recoverability="The operation is journaled, but in-place metadata edits are not automatically restorable.",
        ):
            self.status_label.setText("EXIF write cancelled.")
            return

        def _run(progress, cancel_check):
            return self.action_service.write_exif_metadata_pairs(
                source_paths,
                key,
                value,
                progress_callback=progress,
                cancel_check=cancel_check,
            )

        def _done(result) -> None:
            failures = getattr(result, "failures", [])
            affected_paths = list(getattr(result, "affected_paths", []))
            if affected_paths:
                self.metadata_changed.emit(affected_paths)
            if failures:
                self._show_action_result("EXIF write", result, verb="Updated EXIF for", target_label=target.label, changed_label="metadata writes")
            else:
                self._show_action_result("EXIF updated", result, verb="Updated EXIF for", target_label=target.label, changed_label="metadata writes")

        self._start_action_job(
            "Writing EXIF",
            _run,
            _done,
            source_writes=tuple(source_paths),
        )

    def slotEditTags(self) -> None:
        target = self._selection_for_actions()
        if target is None:
            return
        self._edit_tags_for_target(target)

    def slotEditSelectedOnlyTags(self) -> None:
        target = self._selection_for_explicit_gallery_actions()
        if target is None:
            return
        self._edit_tags_for_target(target)

    def _edit_tags_for_target(self, target: SelectionTarget) -> None:
        if not self._require_write_enabled("edit tags"):
            return
        if self.image_tag_service is None:
            errorBox("Tags unavailable", "Image tag service is not configured.")
            return
        dialog = ImageTagsDialog(self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        mode, raw_tags, mirror_to_exif = dialog.values()
        tags = self.image_tag_service.parse_tag_text(raw_tags)
        if not tags:
            self.status_label.setText("Tag edit cancelled.")
            return
        source_paths = target.as_list()
        add_tags = tags if mode.casefold() == "add" else []
        remove_tags = tags if mode.casefold() == "remove" else []
        if not self._confirm_write_operation(
            "Update photo tags?",
            "Add tags" if add_tags else "Remove tags",
            target,
            source_paths,
            recoverability="Database changes are audited. EXIF changes are not automatically restorable.",
            details=[f"Tags: {', '.join(tags)}", f"Mirror to EXIF: {'yes' if mirror_to_exif else 'no'}"],
        ):
            self.status_label.setText("Tag update cancelled.")
            return

        def _run(progress, cancel_check):
            return self.image_tag_service.apply_tag_edit(
                source_paths,
                add_tags=add_tags,
                remove_tags=remove_tags,
                mirror_to_exif=mirror_to_exif,
                progress_callback=progress,
                cancel_check=cancel_check,
            )

        def _done(result) -> None:
            failures = getattr(result, "failures", [])
            affected_paths = list(getattr(result, "affected_paths", []))
            if affected_paths:
                self.metadata_changed.emit(affected_paths)
            if failures:
                errorBox("Tag update failed (some files)", "\n".join(failures[:8]))
            else:
                verb = "Added" if mode.casefold() == "add" else "Removed"
                infoBox("Tags updated", f"{verb} {', '.join(tags)} for {len(affected_paths)} images from {target.label}.")

        self._start_action_job(
            "Updating image tags",
            _run,
            _done,
            source_writes=tuple(source_paths) if mirror_to_exif else (),
            data_home_write=True,
        )

    def slotExportMetadataSidecars(self) -> None:
        target = self._selection_for_actions()
        if target is None:
            return
        if self.image_tag_service is None:
            errorBox("Sidecar export unavailable", "Image tag service is not configured.")
            return
        output_dir = QFileDialog.getExistingDirectory(self, "Export Metadata Sidecars")
        if not output_dir:
            self.status_label.setText("Sidecar export cancelled.")
            return
        paths = target.as_list()
        if not self._confirm_write_operation(
            "Export metadata sidecars?",
            "Export XMP sidecars",
            target,
            paths,
            destination=output_dir,
            recoverability="Sidecars are separate files; source photos and embedded metadata are unchanged. Existing sidecars are updated while retaining photo edits.",
        ):
            self.status_label.setText("Sidecar export cancelled. No files were changed.")
            return

        def _run(progress, cancel_check):
            _ = cancel_check
            progress(0, "Exporting metadata sidecars...")
            service = MetadataSidecarService(tag_service=self.image_tag_service)
            written = service.export_sidecars(paths, output_dir=output_dir)
            progress(100, "Metadata sidecar export complete.")
            return written

        def _done(written) -> None:
            count = len(dict(written or {}))
            self.status_label.setText(f"Exported {count} metadata sidecar file(s).")
            infoBox("Sidecar export complete", f"Exported {count} sidecar file(s) to:\n{output_dir}")

        self._start_action_job(
            "Exporting metadata sidecars",
            _run,
            _done,
            source_writes=(str(output_dir),),
            data_home_read=True,
        )

    def slotImportMetadataSidecars(self) -> None:
        if not self._require_write_enabled("import metadata sidecars"):
            return
        if self.image_tag_service is None:
            errorBox("Sidecar import unavailable", "Image tag service is not configured.")
            return
        sidecar_paths, _selected_filter = QFileDialog.getOpenFileNames(
            self,
            "Import Metadata Sidecars",
            "",
            "ClusterLens Sidecars (*.clusterlens.json *.json)",
        )
        if not sidecar_paths:
            self.status_label.setText("Sidecar import cancelled.")
            return
        listed = [str(path) for path in sidecar_paths]
        shown = listed[:12]
        detail = "\n".join(shown)
        if len(listed) > len(shown):
            detail += f"\n… and {len(listed) - len(shown)} more sidecar file(s)"
        if not confirmBox(
            "Import selected metadata sidecars?",
            f"Sidecar files: {len(listed)}\n\n{detail}\n\n"
            "Imported tags are added to the local tag database. Source photos and embedded metadata are unchanged. Continue?",
            parent=self,
        ):
            self.status_label.setText("Sidecar import cancelled. No metadata was changed.")
            return

        def _run(progress, cancel_check):
            _ = cancel_check
            progress(0, "Importing metadata sidecars...")
            service = MetadataSidecarService(tag_service=self.image_tag_service)
            imported = service.import_sidecars(sidecar_paths, mirror_to_exif=False)
            progress(100, "Metadata sidecar import complete.")
            return imported

        def _done(imported) -> None:
            paths = list(dict(imported or {}).keys())
            if paths:
                self.metadata_changed.emit(paths)
            self.status_label.setText(f"Imported {len(paths)} metadata sidecar file(s).")
            infoBox("Sidecar import complete", f"Imported metadata for {len(paths)} image(s).")

        self._start_action_job(
            "Importing metadata sidecars",
            _run,
            _done,
            source_reads=tuple(str(path) for path in sidecar_paths),
            data_home_write=True,
        )

    def slotOpenSelectedFolders(self) -> None:
        target = self._selection_for_actions()
        if target is None:
            return
        folders: list[str] = []
        seen: set[str] = set()
        for image_path in target.as_list():
            normalized = str(Path(str(image_path)).parent)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            folders.append(normalized)
        if not folders:
            self.status_label.setText("No containing folders are available for the current selection.")
            return
        max_open = 8
        failures: list[str] = []
        opened = 0
        for folder in folders[:max_open]:
            try:
                if QDesktopServices.openUrl(QUrl.fromLocalFile(folder)):
                    opened += 1
                else:
                    failures.append(folder)
            except Exception:
                failures.append(folder)
        skipped = max(0, len(folders) - max_open)
        if opened:
            message = f"Opened {opened} folder(s) for {target.label}."
            if skipped:
                message += f" Skipped {skipped} additional folder(s) to avoid opening too many windows."
            self.status_label.setText(message)
        if failures:
            errorBox("Open folder failed", "\n".join(failures[:8]))

    def slotCopySelectedPaths(self) -> None:
        target = self._selection_for_actions()
        if target is None:
            return
        source_paths = target.as_list()
        try:
            QGuiApplication.clipboard().setText("\n".join(source_paths))
            self.status_label.setText(f"Copied {len(source_paths)} path(s) from {target.label} to the clipboard.")
        except Exception as exc:
            errorBox("Copy paths failed", str(exc))

    def slotExportSelectedPaths(self) -> None:
        target = self._selection_for_actions()
        if target is None:
            return
        export_path, _selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export Image Paths",
            "",
            "Text Files (*.txt);;All Files (*)",
        )
        if not export_path:
            self.status_label.setText("Path export cancelled.")
            return
        source_paths = target.as_list()

        def _run(progress, cancel_check):
            progress(-1, "Writing selected image paths…")
            _ = cancel_check
            Path(export_path).write_text("\n".join(source_paths) + "\n", encoding="utf-8")
            progress(100, "Path export complete")
            return len(source_paths)

        def _done(count: int) -> None:
            self.status_label.setText(f"Exported {len(source_paths)} path(s) from {target.label}.")
            infoBox("Path export complete", f"Exported {int(count)} path(s) to:\n{export_path}")

        self._start_action_job(
            "Exporting image paths",
            _run,
            _done,
            source_writes=(str(export_path),),
        )

    def slotCopySelected(self) -> None:
        if not self._require_write_enabled("copy photos"):
            return
        target = self._selection_for_actions()
        if target is None:
            return
        destination = QFileDialog.getExistingDirectory(self, "Copy Selected Images")
        if not destination:
            return
        source_paths = target.as_list()
        if not self._confirm_write_operation(
            "Copy photos?",
            "Copy",
            target,
            source_paths,
            destination=destination,
            recoverability="Original files are unchanged. Created copies are recorded in the operation journal.",
        ):
            self.status_label.setText("Copy cancelled.")
            return

        def _run(progress, cancel_check):
            return self.action_service.copy_to_directory(
                source_paths,
                destination,
                progress_callback=progress,
                cancel_check=cancel_check,
            )

        def _done(result) -> None:
            if self.image_tag_service is not None:
                try:
                    self.image_tag_service.clone_tags_for_copies(list(getattr(result, "changed_paths", [])))
                except Exception:
                    pass
            failures = getattr(result, "failures", [])
            copied = getattr(result, "changed_paths", [])
            _ = copied
            self._show_action_result("Copy complete", result, verb="Copied", target_label=target.label, changed_label="copies")

        self._start_action_job(
            "Copying images",
            _run,
            _done,
            source_reads=tuple(source_paths),
            source_writes=(str(destination),),
            data_home_write=self.image_tag_service is not None,
        )

    def update_gallery(self, images=None):
        return self.update_gallery_with_options(images=images, clear_pixmaps=True, reset_scroll=True)

    def update_gallery_with_options(self, images=None, *, clear_pixmaps: bool = True, reset_scroll: bool = True) -> None:
        if self._shutting_down:
            return
        next_images = list(images) if images is not None else list(self.images)
        reuse_existing = (
            next_images == list(self.images)
            and next_images == self.model.image_paths()
            and not clear_pixmaps
            and not reset_scroll
        )
        if images is not None:
            self.images = next_images
        if reuse_existing:
            self.refresh_selection_target_hint()
            if not self.images:
                self.status_label.setText("No images in the current selection.")
                self.empty_state.show()
                self.list_view.hide()
            return
        if self._last_visible_paths:
            self._last_visible_paths = ()
            self.visible_paths_changed.emit([])
        self.model.set_images(self.images)
        self.reset_gallery_state(clear_pixmaps=clear_pixmaps, reset_scroll=reset_scroll)
        self.refresh_selection_target_hint()
        if not self.images:
            self.status_label.setText("No images in the current selection.")
            self.empty_state.show()
            self.list_view.hide()
            return
        self.empty_state.hide()
        self.list_view.show()
        self.first_paint_start = perf_counter()
        self.first_paint_emitted = False
        self.status_label.setText(f"Publishing {counted(len(self.images), 'photo')}…")
        self._ensure_loader()
        self.loader_queue.configure(self.request_generation, self.images, self.image_size)
        self.schedule_visible_refresh()

    def apply_view_preferences(
        self,
        *,
        thumbnail_size: int | None = None,
        worker_count: int | None = None,
        prefetch_rows: int | None = None,
        pixmap_cache_size: int | None = None,
        qimage_cache_size: int | None = None,
    ) -> None:
        if thumbnail_size is not None and int(thumbnail_size) != self.image_size:
            self.image_size = int(thumbnail_size)
            self.delegate = GalleryItemDelegate(self.image_size, self)
            self.delegate.copy_requested.connect(self._copy_image_to_clipboard)
            self.list_view.setItemDelegate(self.delegate)
            self.list_view.setGridSize(QSize(self.delegate.card_width + self._item_spacing, self.delegate.card_height + self._item_spacing))
        if worker_count is not None:
            self.max_thumbnail_workers = max(1, int(worker_count))
        if prefetch_rows is not None:
            self.thumbnail_prefetch_rows = max(0, int(prefetch_rows))
        cache_size = qimage_cache_size if qimage_cache_size is not None else pixmap_cache_size
        if cache_size is not None:
            self.thumbnail_service.set_qimage_cache_size(int(cache_size))
            evicted = self.model.set_image_cache_capacity(int(cache_size))
            self.loaded_indexes.difference_update(evicted)
        if self.images:
            self.update_gallery_with_options(images=self.images, clear_pixmaps=True, reset_scroll=False)

    def set_action_visibility(
        self,
        *,
        show_actions: bool,
        show_metadata_actions: bool,
        show_file_actions: bool,
    ) -> None:
        visible = bool(show_actions)
        for widget in self._group_action_widgets:
            widget.setVisible(visible)
        for widget in self._metadata_action_widgets:
            widget.setVisible(visible and bool(show_metadata_actions))
        for widget in self._file_action_widgets:
            widget.setVisible(visible and bool(show_file_actions))
        self.metadata_menu.menuAction().setVisible(visible and bool(show_metadata_actions))
        self.file_ops_menu.menuAction().setVisible(visible and bool(show_file_actions))
        self.actions_menu_button.setVisible(visible and bool(show_metadata_actions or show_file_actions))
        self._apply_read_only_state()

    def set_action_bar_visible(self, visible: bool) -> None:
        self.set_action_visibility(
            show_actions=bool(visible),
            show_metadata_actions=bool(visible),
            show_file_actions=bool(visible),
        )

    def set_read_only_mode(self, enabled: bool) -> None:
        self.read_only_mode = bool(enabled)
        self._apply_read_only_state()
        if self.read_only_mode:
            self.status_label.setText(
                "Read-only mode is on. File, tag, face-editing, and EXIF changes are disabled."
            )

    def _apply_read_only_state(self) -> None:
        enabled = not bool(getattr(self, "read_only_mode", False))
        for widget in getattr(self, "_mutation_widgets", []):
            widget.setEnabled(enabled)
        for action in getattr(self, "_mutation_actions", []):
            action.setEnabled(enabled)
        note = "Disabled while read-only mode is on."
        for widget in getattr(self, "_mutation_widgets", []):
            base = getattr(self, "_base_mutation_tooltips", {}).get(widget, widget.toolTip() or "")
            widget.setToolTip(f"{base}\n\n{note}" if (base and not enabled) else (note if not enabled else base))
        self._update_action_enabled_state()

    def _require_write_enabled(self, action_label: str) -> bool:
        if not self.read_only_mode:
            return True
        message = f"Read-only mode is on. Turn it off in Settings > Safety & Recovery to {action_label}."
        self.status_label.setText(message)
        errorBox("Read-only mode", message)
        return False

    def _confirm_write_operation(
        self,
        title: str,
        operation: str,
        target: SelectionTarget,
        source_paths: list[str],
        *,
        destination: str = "",
        recoverability: str,
        details: list[str] | None = None,
    ) -> bool:
        lines = [
            f"Action: {operation}",
            f"Target: {target.label}",
            f"Photos affected: {len(source_paths)}",
        ]
        if destination:
            lines.append(f"Destination: {destination}")
        if details:
            lines.extend(str(item) for item in details if str(item).strip())
        lines.extend(["", f"Recovery: {recoverability}", "", "Continue?"])
        return bool(confirmBox(title, "\n".join(lines), parent=self))

    def set_thumbnail_memory_limits(self, *, cache_bytes: int | None, source_pixels: int | None) -> None:
        self.thumbnail_service.set_memory_limits(cache_bytes=cache_bytes, source_pixels=source_pixels)

    def clear_memory_caches(self, *, reload_visible: bool = True) -> None:
        if self._shutting_down:
            return
        self.cancel_loader()
        self.thumbnail_service.clear_memory_cache()
        self.model.clear_pixmaps()
        self.loaded_indexes.clear()
        self.pending_indexes.clear()
        self.pending_ui_items.clear()
        if self.images:
            if reload_visible:
                self.status_label.setText("Photo caches cleared. Reloading visible thumbnails...")
                self.schedule_visible_refresh()
            else:
                self.status_label.setText("Photo caches cleared.")

    def invalidate_image_paths(self, image_paths: list[str] | set[str] | tuple[str, ...], *, reload_visible: bool = True) -> None:
        if self._shutting_down:
            return
        targets = {str(path) for path in image_paths if str(path)}
        if not targets:
            return
        self.thumbnail_service.invalidate_paths(targets, sizes=[self.image_size])
        changed_rows = self.model.clear_pixmaps_for_paths(targets)
        if not changed_rows:
            return
        changed_set = {int(row) for row in changed_rows}
        self.loaded_indexes.difference_update(changed_set)
        self.failed_indexes.difference_update(changed_set)
        self.pending_indexes.difference_update(changed_set)
        self.pending_ui_items = [item for item in self.pending_ui_items if int(item[0]) not in changed_set]
        if reload_visible:
            self.status_label.setText("Reloading updated thumbnails...")
            self.schedule_visible_refresh()

    def remove_images(self, image_paths: list[str]) -> None:
        removed = {str(path) for path in image_paths if path}
        if not removed:
            return
        self.request_generation += 1
        self.pending_indexes.clear()
        self.pending_ui_items.clear()
        self._active_thumbnail_indexes.clear()
        cached_rows = self.model.remove_paths(removed)
        self.images = self.model.image_paths()
        self.loaded_indexes = set(cached_rows)
        self.failed_indexes = self.model.failed_rows()
        self.loader_queue.configure(self.request_generation, self.images, self.image_size)
        self.schedule_visible_refresh()
        self.refresh_selection_target_hint()

    def append_images(self, image_paths: list[str]) -> None:
        if not image_paths:
            return
        was_empty = not self.images
        existing = set(self.images)
        appended = [path for path in image_paths if path and path not in existing]
        if not appended:
            return
        self.images.extend(appended)
        self.model.append_images(appended)
        if was_empty:
            # Large result sets are published in batches.  The initial reset to
            # an empty model shows the empty-state overlay, so the first batch
            # must perform the same empty -> populated transition as a regular
            # gallery update.
            self.empty_state.hide()
            self.list_view.show()
            self.first_paint_start = perf_counter()
            self.first_paint_emitted = False
        self.loader_queue.configure(self.request_generation, self.images, self.image_size)
        self.refresh_selection_target_hint()
        self.status_label.setText(f"Publishing {counted(len(self.images), 'photo')}…")
        self._ensure_loader()
        self.schedule_visible_refresh()

    def reset_gallery_state(self, clear_pixmaps: bool, reset_scroll: bool):
        self.request_generation += 1
        if self.loader_queue:
            self.loader_queue.clear_queue()
        self.loaded_indexes.clear()
        self.failed_indexes.clear()
        self.pending_indexes.clear()
        self._active_thumbnail_indexes.clear()
        self.pending_ui_items.clear()
        if reset_scroll:
            self.list_view.scrollToTop()
            self.list_view.verticalScrollBar().setValue(0)
            self.list_view.horizontalScrollBar().setValue(0)

    def set_membership_context(self, membership_by_image, metrics_by_backend) -> None:
        self.membership_context = membership_by_image or {}
        self.metrics_context = metrics_by_backend or {}

    def set_action_target_provider(self, provider) -> None:
        self.action_target_provider = provider
        self.refresh_selection_target_hint()

    def run_action_for_target(self, target: SelectionTarget, callback) -> None:
        """Invoke a Gallery action against one caller-resolved immutable target.

        The override only lasts until the callback captures its target. This
        lets an embedded workspace route batch actions through Gallery's
        existing dialogs and jobs without accidentally falling back to a
        stale gallery selection.
        """
        if not isinstance(target, SelectionTarget) or not target.paths or not callable(callback):
            return
        previous = self._action_target_override
        self._action_target_override = target
        try:
            callback()
        finally:
            self._action_target_override = previous

    def set_context_menu_action_provider(self, provider) -> None:
        """Set an optional provider for workspace-specific right-click actions."""

        self.context_menu_action_provider = provider

    def set_inspector_display_mode(self, mode: str) -> None:
        self.inspector_display_mode = "advanced" if str(mode).strip().lower() == "advanced" else "basic"

    def current_group_target(self) -> SelectionTarget | None:
        if callable(self.action_target_provider):
            try:
                target = self.action_target_provider()
            except Exception:
                target = None
            if isinstance(target, SelectionTarget) and target.paths:
                return target
        if not self.images:
            return None
        return SelectionTarget(paths=tuple(self.images), kind="gallery", label="Visible Images")

    def refresh_selection_target_hint(self) -> None:
        target = self.current_group_target()
        if target is None:
            self.target_hint_label.setText("Group: none")
            self._update_action_enabled_state()
            return
        self.target_hint_label.setText(f"Group: {target.label} ({len(target.paths)})")
        self.select_group_button.setText(f"Select current group ({len(target.paths)})")
        self._update_action_enabled_state()

    def _update_action_enabled_state(self) -> None:
        target = self.current_group_target()
        has_target = target is not None
        explicit_count = len(self._selected_gallery_paths() or self.model.checked_paths())
        target_count = len(target.paths) if target is not None else 0
        self.selected_tags_button.setText(f"Tag selected photos ({explicit_count})")
        self.open_folder_button.setText(f"Reveal folder ({target_count})")
        self.actions_menu_button.setText(f"More actions ({target_count})")
        action_target_count = explicit_count or target_count
        for action, label in (
            (self.write_exif_action, "Write EXIF to current target"),
            (self.tags_checked_group_action, "Tag current target"),
            (self.copy_selection_action, "Copy current target"),
            (self.move_selection_action, "Move current target"),
            (self.rename_selection_action, "Preview batch rename for current target"),
            (self.delete_selection_action, "Move current target to ClusterLens Trash"),
            (self.copy_paths_action, "Copy paths"),
            (self.export_paths_action, "Export paths"),
        ):
            action.setText(f"{label} ({action_target_count})")
            is_mutation = action in getattr(self, "_mutation_actions", [])
            action.setEnabled(bool(has_target and not (is_mutation and self.read_only_mode)))
        self.retry_failed_action.setText(f"Retry failed thumbnails ({len(self.failed_indexes)})")
        self.retry_failed_action.setEnabled(bool(self.failed_indexes))
        for widget in (
            self.select_group_button,
            self.selected_tags_button,
            self.open_folder_button,
            self.actions_menu_button,
        ):
            mutation = widget in getattr(self, "_mutation_widgets", [])
            requires_explicit = widget is self.selected_tags_button
            widget.setEnabled(bool(has_target and (not requires_explicit or explicit_count > 0) and not (mutation and self.read_only_mode)))

    def _selection_for_actions(self) -> SelectionTarget | None:
        if self._action_target_override is not None:
            return self._action_target_override
        checked = tuple(self.model.checked_paths())
        if checked:
            return SelectionTarget(paths=checked, kind="selected_images", label=f"Selected photos ({len(checked)})")
        target = self.current_group_target()
        if target is None or not target.paths:
            self.status_label.setText("Select photos or a cluster first.")
            return None
        return target

    def _selection_for_explicit_gallery_actions(self) -> SelectionTarget | None:
        selected = tuple(self._selected_gallery_paths())
        if selected:
            return SelectionTarget(paths=selected, kind="selected_gallery_images", label=f"Selected Photos ({len(selected)})")
        checked = tuple(self.model.checked_paths())
        if checked:
            return SelectionTarget(paths=checked, kind="selected_images", label=f"Selected photos ({len(checked)})")
        self.status_label.setText("Select or check one or more photos first. This tag action will not use the current cluster.")
        return None

    def _selected_gallery_paths(self) -> list[str]:
        selection_model = self.list_view.selectionModel()
        if selection_model is None:
            return []
        selected_indexes = sorted(
            [index for index in selection_model.selectedIndexes() if index.isValid()],
            key=lambda index: index.row(),
        )
        paths: list[str] = []
        seen: set[str] = set()
        for index in selected_indexes:
            image_path = str(index.data(self.model.PathRole) or "")
            if not image_path or image_path in seen:
                continue
            seen.add(image_path)
            paths.append(image_path)
        return paths

    def on_item_clicked(self, index) -> None:
        image_path = index.data(self.model.PathRole)
        if image_path:
            self.image_selected.emit(image_path)

    def on_item_double_clicked(self, index) -> None:
        self._open_inspector(index)

    def _inspector_context_for_path(self, path: str) -> dict[str, object]:
        ctx: dict[str, object] = {"membership": self.membership_context.get(path, {})}
        extra = self.inspector_context_provider(path) if callable(self.inspector_context_provider) else None
        if isinstance(extra, dict):
            ctx.update(extra)
        return ctx

    def _active_face_edit_service(self):
        if callable(self.face_edit_service_provider):
            try:
                return self.face_edit_service_provider()
            except Exception:
                return None
        return None

    def _request_face_edit(self, index) -> None:
        """Open the face editor now, or prepare its lazy service first."""

        image_path = str(index.data(self.model.PathRole) or "")
        if not image_path or self.read_only_mode:
            return
        if self._active_face_edit_service() is not None:
            self._open_inspector(index, allow_face_edit=True)
            return
        handler = self.face_edit_request_handler
        if not callable(handler):
            self.status_label.setText("Face tools are unavailable. Open Faces or Names to configure a face model.")
            return

        def _ready() -> None:
            self._open_inspector_for_path(image_path, allow_face_edit=True)

        def _failed(message: str) -> None:
            self.status_label.setText(f"Face tools could not be prepared: {str(message or 'unknown error')}")

        self.status_label.setText("Preparing face tools for this photo…")
        try:
            handler(image_path, _ready, _failed)
        except Exception as exc:
            _failed(str(exc))

    def _open_inspector_for_path(self, image_path: str, *, allow_face_edit: bool) -> None:
        try:
            row = list(self.images).index(str(image_path))
        except ValueError:
            return
        index = self.model.index(row, 0)
        if index.isValid():
            self._open_inspector(index, allow_face_edit=allow_face_edit)

    def open_photos(
        self,
        paths: list[str] | tuple[str, ...],
        context_provider=None,
        *,
        focus_path: str = "",
        allow_face_edit: bool | None = None,
    ) -> None:
        """Open an exact photo set in the shared Inspector without changing workspace state.

        ``context_provider`` supplies source-specific face or tag context for
        each path. The source workspace and its current selection remain
        mounted while the modal Inspector is open.
        """

        image_paths = list(dict.fromkeys(str(path) for path in paths if str(path or "").strip()))
        if not image_paths:
            return
        focus = str(focus_path or "")
        start_index = image_paths.index(focus) if focus in image_paths else 0
        provider = context_provider if callable(context_provider) else self._inspector_context_for_path
        edit_enabled = bool(not self.read_only_mode and (allow_face_edit is True or allow_face_edit is None))
        dialog = PhotoInspectorDialog(
            image_path=None,
            image_paths=image_paths,
            start_index=start_index,
            context={"metrics_by_backend": self.metrics_context},
            context_provider=provider,
            metadata_service=self.metadata_service,
            display_mode=self.inspector_display_mode,
            face_service=self._active_face_edit_service(),
            allow_face_edit=edit_enabled,
            face_draft_provider=self.face_draft_provider,
            face_draft_updated_callback=self.face_draft_updated_callback,
            face_edit_saved_callback=self.face_edit_saved_callback,
            face_auto_clean_callback=self.face_auto_clean_callback,
            allow_metadata_edit=not self.read_only_mode,
            allow_file_rename=not self.read_only_mode,
            rename_current_callback=self._rename_from_inspector,
            job_manager=self.job_manager,
            work_coordinator=self.work_coordinator,
            source_pixel_limit=self.thumbnail_service.source_pixel_limit,
            parent=self,
        )
        dialog.metadata_changed.connect(self.metadata_changed)
        dialog.exec()

    def _rename_from_inspector(self, image_path: str) -> None:
        path = str(image_path or "").strip()
        if not path:
            return
        original = self.action_target_provider
        target = SelectionTarget(paths=(path,), kind="photo_inspector", label="This photo")
        self.set_action_target_provider(lambda: target)
        try:
            self.slotPreviewBatchRename()
        finally:
            self.set_action_target_provider(original)

    def _open_inspector(self, index, *, allow_face_edit: bool | None = None) -> None:
        image_path = index.data(self.model.PathRole)
        if not image_path:
            return
        row = int(index.row())
        face_service = self._active_face_edit_service()
        current_context = self._inspector_context_for_path(str(image_path))
        edit_enabled = bool(not self.read_only_mode and (allow_face_edit is True or allow_face_edit is None))

        dialog = PhotoInspectorDialog(
            image_path=None,
            image_paths=list(self.images),
            start_index=row,
            context={"metrics_by_backend": self.metrics_context},
            context_provider=self._inspector_context_for_path,
            metadata_service=self.metadata_service,
            display_mode=self.inspector_display_mode,
            face_service=face_service,
            allow_face_edit=edit_enabled,
            face_draft_provider=self.face_draft_provider,
            face_draft_updated_callback=self.face_draft_updated_callback,
            face_edit_saved_callback=self.face_edit_saved_callback,
            face_auto_clean_callback=self.face_auto_clean_callback,
            allow_metadata_edit=not self.read_only_mode,
            allow_file_rename=not self.read_only_mode,
            rename_current_callback=self._rename_from_inspector,
            job_manager=self.job_manager,
            work_coordinator=self.work_coordinator,
            source_pixel_limit=self.thumbnail_service.source_pixel_limit,
            parent=self,
        )
        dialog.metadata_changed.connect(self.metadata_changed)
        dialog.exec()

    def eventFilter(self, watched, event):
        if watched is self.list_view.viewport() and event.type() == QEvent.Type.KeyPress:
            index = self.list_view.currentIndex()
            if event.key() == Qt.Key.Key_Space and index.isValid():
                current = index.data(Qt.ItemDataRole.CheckStateRole)
                next_state = Qt.CheckState.Unchecked if current == Qt.CheckState.Checked else Qt.CheckState.Checked
                self.model.setData(index, next_state, Qt.ItemDataRole.CheckStateRole)
                self.refresh_selection_target_hint()
                event.accept()
                return True
            if event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter} and index.isValid():
                self.on_item_double_clicked(index)
                event.accept()
                return True
        if watched is self.list_view.viewport() and self._face_box_drag_enabled():
            if event.type() == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                drag_state = self._face_box_drag_hit_state(event.position())
                if drag_state is not None:
                    self._face_box_drag_state = drag_state
                    self.list_view.setCurrentIndex(drag_state["index"])
                    self.on_item_clicked(drag_state["index"])
                    event.accept()
                    return True
            elif event.type() == QEvent.Type.MouseMove and self._face_box_drag_state is not None:
                normalized_point = self._normalized_view_point(event.position(), self._face_box_drag_state["pixmap_rect"])
                if normalized_point is not None:
                    moved_box = self._move_normalized_face_box(
                        self._face_box_drag_state["box"],
                        self._face_box_drag_state["origin"],
                        normalized_point,
                    )
                    if moved_box is not None:
                        self._face_box_drag_state["current_box"] = moved_box
                        self._face_box_drag_state["started"] = True
                        preview_boxes = list(self._face_box_drag_state["all_boxes"])
                        preview_boxes[int(self._face_box_drag_state["box_index"])] = moved_box
                        self.model.set_preview_face_boxes(self._face_box_drag_state["path"], preview_boxes)
                    event.accept()
                    return True
            elif event.type() == QEvent.Type.MouseButtonRelease and self._face_box_drag_state is not None:
                drag_state = dict(self._face_box_drag_state)
                self._face_box_drag_state = None
                self.model.clear_preview_face_boxes(str(drag_state.get("path") or ""))
                if (
                    bool(drag_state.get("started"))
                    and callable(self.face_box_move_callback)
                    and drag_state.get("current_box") is not None
                ):
                    self.face_box_move_callback(
                        str(drag_state.get("path") or ""),
                        int(drag_state.get("box_index") or 0),
                        tuple(float(value) for value in drag_state["current_box"]),
                    )
                event.accept()
                return True
        return super().eventFilter(watched, event)

    def _face_box_drag_enabled(self) -> bool:
        if callable(self.face_box_drag_enabled_provider):
            try:
                return bool(self.face_box_drag_enabled_provider())
            except Exception:
                return False
        return False

    def _face_box_drag_hit_state(self, position):
        index = self.list_view.indexAt(position.toPoint())
        if not index.isValid():
            return None
        pixmap_rect = self._pixmap_rect_for_index(index)
        if pixmap_rect is None:
            return None
        normalized_point = self._normalized_view_point(position, pixmap_rect)
        if normalized_point is None:
            return None
        face_boxes = tuple(index.data(self.model.FaceBoxesRole) or ())
        hit_index = None
        for box_index in range(len(face_boxes) - 1, -1, -1):
            box = face_boxes[box_index]
            if float(box[0]) <= normalized_point[0] <= float(box[2]) and float(box[1]) <= normalized_point[1] <= float(box[3]):
                hit_index = box_index
                break
        if hit_index is None:
            return None
        image_path = str(index.data(self.model.PathRole) or "")
        if not image_path:
            return None
        return {
            "index": index,
            "path": image_path,
            "box_index": int(hit_index),
            "box": tuple(float(value) for value in face_boxes[hit_index]),
            "all_boxes": tuple(tuple(float(value) for value in box) for box in face_boxes),
            "current_box": tuple(float(value) for value in face_boxes[hit_index]),
            "started": False,
            "origin": normalized_point,
            "pixmap_rect": pixmap_rect,
        }

    def _pixmap_rect_for_index(self, index):
        image = index.data(self.model.PixmapRole)
        if not isinstance(image, QImage) or image.isNull():
            return None
        slot_rect = self.delegate.image_slot_rect_for(self.list_view.visualRect(index))
        return self.delegate.draw_rect_for_image(image, slot_rect)

    @staticmethod
    def _normalized_view_point(position, pixmap_rect):
        x = float(position.x())
        y = float(position.y())
        if x < pixmap_rect.x() or y < pixmap_rect.y():
            return None
        if x > pixmap_rect.x() + pixmap_rect.width() or y > pixmap_rect.y() + pixmap_rect.height():
            return None
        return (
            max(0.0, min(1.0, (x - pixmap_rect.x()) / max(1.0, float(pixmap_rect.width())))),
            max(0.0, min(1.0, (y - pixmap_rect.y()) / max(1.0, float(pixmap_rect.height())))),
        )

    @staticmethod
    def _move_normalized_face_box(box, origin, point):
        x1, y1, x2, y2 = [float(value) for value in box]
        delta_x = float(point[0]) - float(origin[0])
        delta_y = float(point[1]) - float(origin[1])
        width = max(0.001, x2 - x1)
        height = max(0.001, y2 - y1)
        next_x1 = max(0.0, min(1.0 - width, x1 + delta_x))
        next_y1 = max(0.0, min(1.0 - height, y1 + delta_y))
        return (
            next_x1,
            next_y1,
            next_x1 + width,
            next_y1 + height,
        )

    def cancel_loader(self, *, timeout_ms: int = 2500):
        self.refresh_timer.stop()
        self.flush_timer.stop()
        append_qt_diagnostic(f"[Gallery] cancel_loader thread_count={len(self.loader_threads)}")
        deadline_s = perf_counter() + (max(0, int(timeout_ms)) / 1000.0)

        def _thread_timeout_ms(thread) -> int:
            if isinstance(thread, QThread):
                return max(0, int((deadline_s - perf_counter()) * 1000.0))
            return max(0, int(timeout_ms))

        try:
            self.loader_queue.cancel()
        except Exception:
            pass
        for thread in list(self.loader_threads):
            try:
                if thread.isRunning():
                    wait_timeout_ms = _thread_timeout_ms(thread)
                    wait_for_thread_shutdown(thread, timeout_ms=wait_timeout_ms)
                if thread.isRunning():
                    self._retain_loader_thread(thread)
                    append_qt_diagnostic(f"[Gallery] loader_still_running {thread.objectName()}")
                else:
                    append_qt_diagnostic(f"[Gallery] loader_stopped {thread.objectName()}")
            except Exception:
                self._retain_loader_thread(thread)
        self.loader_threads = []

    def shutdown_jobs(self, *, timeout_ms: int = 2500) -> bool:
        self._shutting_down = True
        self.refresh_timer.stop()
        self.flush_timer.stop()
        self.pending_indexes.clear()
        self.pending_ui_items.clear()
        ready_to_close = True
        deadline_s = perf_counter() + (max(0, int(timeout_ms)) / 1000.0)

        def _remaining_timeout_ms() -> int:
            return max(0, int((deadline_s - perf_counter()) * 1000.0))

        def _thread_timeout_ms(thread) -> int:
            if isinstance(thread, QThread):
                return _remaining_timeout_ms()
            return max(0, int(timeout_ms))

        coordinated_action_id = self._active_action_job_id if self.work_coordinator is not None else None
        if coordinated_action_id is not None:
            self.work_coordinator.cancel(coordinated_action_id)
        action_pairs: list[tuple[object | None, object | None]] = []
        seen_action_threads: set[int] = set()
        for job, thread in [(self._active_action_job, self._active_action_thread), *self._retained_action_refs]:
            if thread is None:
                continue
            thread_id = id(thread)
            if thread_id in seen_action_threads:
                continue
            seen_action_threads.add(thread_id)
            action_pairs.append((job, thread))
        for job, thread in action_pairs:
            if job is not None and coordinated_action_id is None:
                try:
                    job.cancel()
                except Exception:
                    pass
            if self._thread_is_running(thread):
                wait_timeout_ms = _thread_timeout_ms(thread)
                ready_to_close = wait_for_thread_shutdown(thread, timeout_ms=wait_timeout_ms) and ready_to_close
        if ready_to_close:
            if coordinated_action_id is not None and self.work_coordinator is not None:
                self.work_coordinator.finish(coordinated_action_id, status="cancelled")
            self._active_action_job_id = None
            self._active_action_thread = None
            self._active_action_job = None
            self._retained_action_refs = []
            self._action_thread_jobs = {}
        self.cancel_loader(timeout_ms=_remaining_timeout_ms())
        for thread in list(self._retained_loader_threads):
            if self._thread_is_running(thread):
                wait_timeout_ms = _thread_timeout_ms(thread)
                ready_to_close = wait_for_thread_shutdown(thread, timeout_ms=wait_timeout_ms) and ready_to_close
        self._retained_loader_threads = [
            thread for thread in self._retained_loader_threads if self._thread_is_running(thread)
        ]
        if self.loader_threads or self._retained_loader_threads:
            ready_to_close = False
        return ready_to_close

    @staticmethod
    def _thread_is_running(thread) -> bool:
        if thread is None:
            return False
        try:
            return bool(thread.isRunning())
        except Exception:
            return False

    def _retain_action_refs(self, job: object | None, thread: object | None) -> None:
        if not self._thread_is_running(thread):
            return
        if any(existing_thread is thread for _existing_job, existing_thread in self._retained_action_refs):
            return
        self._retained_action_refs.append((job, thread))

    def _release_action_refs(self, job: object | None, thread: object | None) -> None:
        self._action_thread_jobs.pop(thread, None)
        self._retained_action_refs = [
            (existing_job, existing_thread)
            for existing_job, existing_thread in self._retained_action_refs
            if existing_thread is not thread
        ]
        if self._active_action_thread is thread:
            self._active_action_thread = None
            if self._active_action_job is job:
                self._active_action_job = None

    def _on_action_thread_finished(self, thread=None) -> None:
        if thread is None:
            return
        self._release_action_refs(self._action_thread_jobs.get(thread), thread)

    def _retain_loader_thread(self, thread: ImageLoaderThread) -> None:
        if not self._thread_is_running(thread):
            return
        if any(existing is thread for existing in self._retained_loader_threads):
            return
        self._retained_loader_threads.append(thread)

    def _release_loader_thread(self, thread: ImageLoaderThread) -> None:
        self.loader_threads = [existing for existing in self.loader_threads if existing is not thread]
        self._retained_loader_threads = [existing for existing in self._retained_loader_threads if existing is not thread]

    def _on_loader_thread_finished(self, thread=None) -> None:
        if thread is None:
            return
        self._release_loader_thread(thread)

    def _ensure_loader(self) -> None:
        if self._shutting_down:
            return
        desired = max(1, int(self.max_thumbnail_workers))
        running = [thread for thread in self.loader_threads if thread.isRunning()]
        if len(running) == desired and len(running) == len(self.loader_threads):
            return
        # Restart pool.
        self.cancel_loader()
        self.loader_queue = ThumbnailRequestQueue()
        self.loader_threads = []
        for _ in range(desired):
            thread = ImageLoaderThread(self.loader_queue, self.thumbnail_service, self)
            thread.image_loaded.connect(
                self.queueImageForGallery,
                Qt.ConnectionType.QueuedConnection,
            )
            thread.image_failed.connect(
                self.onImageLoadFailed,
                Qt.ConnectionType.QueuedConnection,
            )
            thread.finished.connect(
                lambda thread=thread: self._on_loader_thread_finished(thread),
                Qt.ConnectionType.QueuedConnection,
            )
            thread.start()
            self.loader_threads.append(thread)

    def schedule_visible_refresh(self):
        if self._shutting_down:
            return
        self.refresh_timer.start(self.settings.gallery_flush_interval_ms)

    def _emit_visible_paths(self, visible_indexes: list[int]) -> None:
        next_paths = tuple(
            str(self.images[index])
            for index in list(visible_indexes or [])
            if 0 <= int(index) < len(self.images) and str(self.images[index] or "").strip()
        )
        if next_paths == self._last_visible_paths:
            return
        self._last_visible_paths = next_paths
        self.visible_paths_changed.emit(list(next_paths))

    def _visible_and_prefetch_indexes(self) -> tuple[list[int], list[int]]:
        total = len(self.images)
        if total == 0:
            return [], []
        grid = self.list_view.gridSize()
        cell_w = max(1, int(grid.width()))
        cell_h = max(1, int(grid.height()))
        viewport = self.list_view.viewport().rect()
        cols = max(1, int(viewport.width() // cell_w))
        total_rows = (total + cols - 1) // cols
        first_row = max(0, int(self.list_view.verticalScrollBar().value() // cell_h))
        visible_row_count = max(1, int(viewport.height() // cell_h) + 2)
        prefetch_rows = max(0, int(self.thumbnail_prefetch_rows))

        visible_start = min(total_rows - 1, first_row)
        visible_end = min(total_rows - 1, first_row + visible_row_count)
        prefetch_start = max(0, visible_start - prefetch_rows)
        prefetch_end = min(total_rows - 1, visible_end + prefetch_rows)

        def row_to_indexes(row: int) -> list[int]:
            start_index = row * cols
            end_index = min(total - 1, (row + 1) * cols - 1)
            if end_index < start_index:
                return []
            return list(range(start_index, end_index + 1))

        visible: list[int] = []
        for row in range(visible_start, visible_end + 1):
            visible.extend(row_to_indexes(row))

        # The row estimate bounds the work.  Qt owns the final layout, so use
        # its visual rectangles to keep the critical lane to tiles actually on
        # screen and order them from the viewport centre outward.
        viewport_center = viewport.center()
        exact_visible: list[tuple[int, int]] = []
        for index in visible:
            rect = self.list_view.visualRect(self.model.index(index, 0))
            if rect.isValid() and rect.intersects(viewport):
                distance = abs(rect.center().x() - viewport_center.x()) + abs(rect.center().y() - viewport_center.y())
                exact_visible.append((distance, index))
        if exact_visible:
            visible = [index for _distance, index in sorted(exact_visible)]

        before: list[int] = []
        for row in range(prefetch_start, visible_start):
            before.extend(row_to_indexes(row))
        after: list[int] = []
        for row in range(visible_end + 1, prefetch_end + 1):
            after.extend(row_to_indexes(row))
        # Predict only after the entire viewport.  Directional prefetch makes
        # fast scrolling feel immediate without decoding a second screen first.
        moving_down = self._last_viewport_first_row is None or first_row >= self._last_viewport_first_row
        self._last_viewport_first_row = first_row
        prefetch = (after + before) if moving_down else (before + after)
        return visible, prefetch

    def load_visible_images(self):
        if self._shutting_down:
            return
        visible_indexes, prefetch_indexes = self._visible_and_prefetch_indexes()
        self._emit_visible_paths(visible_indexes)
        self._active_thumbnail_indexes = set(visible_indexes).union(prefetch_indexes)
        dropped = self.loader_queue.retain_indexes(self._active_thumbnail_indexes)
        self.pending_indexes.difference_update(dropped)
        evicted = self.model.evict_images_except(self._active_thumbnail_indexes)
        self.loaded_indexes.difference_update(evicted)
        if not visible_indexes and not prefetch_indexes:
            self.update_status()
            return
        visible_missing = [
            index
            for index in visible_indexes
            if index not in self.loaded_indexes and index not in self.failed_indexes and not self.loader_queue.is_inflight(index)
        ]
        prefetch_missing = [
            index
            for index in prefetch_indexes
            if index not in self.loaded_indexes
            and index not in self.failed_indexes
            and index not in self.pending_indexes
            and not self.loader_queue.is_inflight(index)
        ]
        if not visible_missing and not prefetch_missing:
            self.update_status()
            return
        all_visible_queued = len(visible_missing) <= MAX_VISIBLE_THUMBNAIL_REQUESTS_PER_CYCLE
        visible_missing = visible_missing[:MAX_VISIBLE_THUMBNAIL_REQUESTS_PER_CYCLE]
        # Do not spend a worker slot on look-ahead while another visible tile
        # still has not entered the queue.
        prefetch_missing = (
            prefetch_missing[:MAX_PREFETCH_THUMBNAIL_REQUESTS_PER_CYCLE]
            if all_visible_queued
            else []
        )
        self._ensure_loader()
        self.pending_indexes.update(visible_missing)
        self.pending_indexes.update(prefetch_missing)
        self.update_status()
        # Visible items first, then prefetch.
        self.loader_queue.enqueue(visible_missing, priority=0)
        if prefetch_missing:
            self.loader_queue.enqueue(prefetch_missing, priority=1)

    def queueImageForGallery(self, generation, index, image_path, qimage):
        if self._shutting_down:
            return
        if generation != self.request_generation:
            return
        self.pending_indexes.discard(index)
        if self._active_thumbnail_indexes and index not in self._active_thumbnail_indexes:
            return
        self.pending_ui_items.append((index, image_path, qimage))
        if not self.flush_timer.isActive():
            self.flush_timer.start(self.settings.gallery_flush_interval_ms)

    def onImageLoadFailed(self, generation, index, image_path, message):
        if self._shutting_down:
            return
        if generation != self.request_generation:
            return
        self.pending_indexes.discard(index)
        self.failed_indexes.add(index)
        self.model.set_failed(index, message)
        LOGGER.warning("Thumbnail load failed for %s: %s", image_path, message)
        self.update_status(last_error=f"{image_path}: {message}")

    def flush_pending_ui_items(self):
        if not self.pending_ui_items:
            self.update_status()
            return
        self.pending_ui_items.sort(key=lambda item: item[0])
        batch = self.pending_ui_items[:MAX_PENDING_UI_ITEMS_PER_FLUSH]
        self.pending_ui_items = self.pending_ui_items[MAX_PENDING_UI_ITEMS_PER_FLUSH:]
        for index, image_path, qimage in batch:
            if self._active_thumbnail_indexes and index not in self._active_thumbnail_indexes:
                continue
            evicted = self.model.set_image(index, qimage)
            self.loaded_indexes.difference_update(evicted)
            self.loaded_indexes.add(index)
            if not self.first_paint_emitted:
                self.first_paint_emitted = True
                latency_ms = int((perf_counter() - self.first_paint_start) * 1000)
                self.first_paint_ready.emit(latency_ms)
        self.update_status()
        if self.pending_ui_items:
            if not self.flush_timer.isActive():
                self.flush_timer.start(self.settings.gallery_flush_interval_ms)
            return
        self.schedule_visible_refresh()

    def update_status(self, last_error: str = ""):
        if not self.images:
            self.status_label.setText("No images in selected cluster.")
            return
        active = set(self._active_thumbnail_indexes)
        if not active:
            message = f"{showing(len(self.images), 'photo')}."
            if last_error:
                message += f" Last error: {last_error}"
            self.status_label.setText(message)
            return
        loaded = len(self.loaded_indexes.intersection(active))
        failed = len(self.failed_indexes.intersection(active))
        pending = len(self.pending_indexes.intersection(active)) + sum(
            1 for index, _path, _image in self.pending_ui_items if index in active
        )
        ready = loaded + failed
        if ready >= len(active) and pending == 0:
            message = (
                f"{showing(len(self.images), 'photo')} · "
                f"{thumbnail_progress(loaded, len(active), done=True, qualifier='nearby')}."
            )
        else:
            message = (
                f"{showing(len(self.images), 'photo')} · "
                f"{thumbnail_progress(ready, len(active), qualifier='nearby')}; {pending} pending."
            )
        if failed:
            message += f" Failed nearby: {failed}."
        if last_error:
            message += f" Last error: {last_error}"
        self.status_label.setText(message)

    def _copy_image_to_clipboard(self, image_path: str) -> None:
        path = str(image_path or "").strip()
        if not path:
            return

        def _run(progress, cancel_check):
            progress(-1, f"Preparing {Path(path).name} for the clipboard...")
            if cancel_check():
                raise RuntimeError("Cancelled")
            reader = QImageReader(path)
            reader.setAutoTransform(True)
            image = reader.read()
            if image.isNull():
                raise ValueError(reader.errorString() or "Image decode returned no data.")
            return image

        def _done(image: QImage) -> None:
            if not isinstance(image, QImage) or image.isNull():
                raise ValueError("Image decode returned no data.")
            QGuiApplication.clipboard().setImage(image)
            self.status_label.setText(f"Copied {Path(path).name} to the clipboard.")

        self._start_action_job(
            "Copying image to clipboard",
            _run,
            _done,
            source_reads=(path,),
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.schedule_visible_refresh()

    def _sync_empty_state_description_height(self) -> None:
        if hasattr(self, "empty_state_description"):
            self.empty_state_description.setMinimumHeight(
                self.empty_state_description.fontMetrics().lineSpacing() * 2
            )

    def changeEvent(self, event) -> None:
        result = super().changeEvent(event)
        if event.type() in {QEvent.Type.FontChange, QEvent.Type.StyleChange}:
            self._sync_empty_state_description_height()
        return result

    def closeEvent(self, event) -> None:
        if not self.shutdown_jobs():
            event.ignore()
            return
        return super().closeEvent(event)


