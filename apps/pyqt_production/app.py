from __future__ import annotations

from dataclasses import dataclass, replace
import json
import logging
import os
from pathlib import Path
import shutil
from stat import S_ISREG
import sys
from typing import TYPE_CHECKING
import uuid

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QSignalBlocker, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence, QShortcut
from PyQt6.QtWidgets import QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton, QSplitter, QStackedWidget, QToolButton, QVBoxLayout, QWidget

from apps.pyqt_production.bootstrap import bootstrap_runtime
from apps.pyqt_production.icon_assets import configure_linux_desktop_entry, production_app_icon, production_icon_path
from apps.pyqt_production.identity import PRODUCTION_DISPLAY_NAME, PRODUCTION_QSETTINGS_ORG, production_settings_store
from apps.pyqt_production.model_download_controller import ModelDownloadController
from apps.pyqt_production.session_controller import ClusteringSessionController
from apps.pyqt_production.single_instance import SingleInstanceCoordinator
from apps.pyqt_production.settings_dialog import ProductionSettingsDialog
from apps.pyqt_production.worker_protocol import ProductionClusterRequest
from apps.shared.runtime_migrations import RuntimeMigrationService
from apps.shared.runtime_support import RuntimeLayout, configure_rotating_logging, flush_logging_handlers, install_crash_handlers


RUNTIME_LAYOUT, _REPO_ROOT = bootstrap_runtime()
configure_rotating_logging(RUNTIME_LAYOUT)
install_crash_handlers(RUNTIME_LAYOUT)

from app.selection import SelectionTarget  # noqa: E402
from app.path_scope import PathScope, normalized_path_is_within_scope  # noqa: E402
from app.services.cache_maintenance import CacheClearResult, CacheMaintenanceService, RuntimeStorageSummary  # noqa: E402
from app.services.data_home import DataHomeManager  # noqa: E402
from app.services.discovery import ImageDiscoveryService, photo_root_is_available  # noqa: E402
from app.services.cluster_explanations import ClusterExplanation  # noqa: E402
from app.services.cluster_context import VisionLanguageSettings  # noqa: E402
from app.services.cluster_meanings import ClusterMeaning  # noqa: E402
from app.services.clustering_options import MODEL_DISPLAY_NAMES, model_label, normalize_clustering_backends, normalize_embedding_models  # noqa: E402
from app.services.face_model_installer import FaceModelInstaller  # noqa: E402
from app.services.face_storage_recovery import FaceStorageRemovalService  # noqa: E402
from app.services.model_assets import MODEL_DOWNLOAD_ESTIMATE_MIB, MODEL_SOURCE_LABELS, TEXT_MODEL_ORDER, ModelAssetService, ModelDownloadPlan  # noqa: E402
from app.services.model_downloads import ModelDownloadItem, ModelDownloadService, normalize_model_download_items  # noqa: E402
from app.services.image_tags import ClusterTagSummary, ImageTagService  # noqa: E402
from app.services.saved_searches import SavedSearchService  # noqa: E402
from app.services.photo_metadata import PhotoMetadataService  # noqa: E402
from app.services.library_catalog import LibraryCatalogService  # noqa: E402
from app.services.source_admission import SourceAdmissionPolicy  # noqa: E402
from app.services.startup_readiness import StartupReadinessReport, inspect_startup_readiness  # noqa: E402
from infra.performance import (
    CUSTOM_BUDGET_KEYS,
    CUSTOM_PROFILE,
    ResourceBudgets,
    resource_usage_bytes,
    linux_memory_ceiling_bytes,
    set_active_resource_budgets,
    SMALL_MACHINE_MAX_DECODE_PIXELS,
    SMALL_MACHINE_PROFILE,
    SMALL_MACHINE_THUMBNAIL_BYTES,
    apply_performance_overrides,
    detect_system_resources,
    select_performance_profile,
)  # noqa: E402
from infra.cancel import Cancelled  # noqa: E402
from infra.qt_diagnostics import install_qt_message_handler  # noqa: E402
from infra.runtime import ExecutionPolicy, RuntimeCapabilityService  # noqa: E402
from infra.settings import get_production_settings_registry, get_settings  # noqa: E402
from ui.cluster_pane import ClusterPane  # noqa: E402
from ui.common import KeyboardTabBar, ResponsiveFlowLayout  # noqa: E402
from ui.count_copy import counted  # noqa: E402
from ui.error_mbox import confirmBox, errorBox, infoBox  # noqa: E402
from ui.footer_bar import WorkspaceFooter  # noqa: E402
from ui.gallery_pane import GalleryPane  # noqa: E402
from ui.sectioned_gallery import GallerySection, SectionedGallery  # noqa: E402
from ui.async_job import AsyncJob, defer_async_job_dispose, raise_if_cancelled, start_job_in_thread, wait_for_thread_shutdown  # noqa: E402
from ui.job_manager import JobManager  # noqa: E402
from ui.job_presentation import JobPresentationController  # noqa: E402
from ui.job_widgets import JobIndicatorWidget  # noqa: E402
from ui.work_coordinator import JobSpec, WorkCoordinator  # noqa: E402
from ui.library_pane import LibraryPane, TimelineDatePreferences  # noqa: E402
from ui.mode_panes import ClusteringOptionsPane, SourcePane  # noqa: E402
from ui.recent_folders import RecentFolderHistory  # noqa: E402
from ui.runtime_widgets import RuntimeBadge  # noqa: E402
from ui.tags_pane import TagsPane  # noqa: E402
from ui.icons import apply_icon  # noqa: E402
from ui.theme import COLORS, apply_app_density, install_theme_manager  # noqa: E402


configure_rotating_logging(RUNTIME_LAYOUT, force=True)
LOGGER = logging.getLogger(__name__)
MIN_SUPPORTED_SCREEN_WIDTH = 1280
MIN_SUPPORTED_SCREEN_HEIGHT = 720
COMPACT_LAYOUT_WIDTH = 1440
MEDIUM_LAYOUT_WIDTH = 1680
PACKAGED_LAUNCH_SMOKE_ENV = "CLUSTERLENS_PACKAGED_LAUNCH_SMOKE"
PACKAGED_LAUNCH_REPORT_ENV = "CLUSTERLENS_PACKAGED_LAUNCH_REPORT"
PACKAGED_LAUNCH_SMOKE_SCENARIO = "settings-storage"
PEOPLE_WORKSPACE_STATE_KEY = "workspace/people_state_v1"
LEGACY_PEOPLE_WORKSPACE_STATE_KEY = "workspace/people_state"
PEOPLE_WORKSPACE_STATE_VERSION = 1
# A top-level Qt widget has no QObject parent.  Retain a close-pending window
# while its event-loop-driven cancellation drain owns live worker signals.
_CLOSE_PENDING_WINDOWS: list["ProductionClusterApp"] = []

if TYPE_CHECKING:
    from app.services.face_search import FaceIndexService


_FACE_SEARCH_MODULE = None


def _settings_object(raw: object) -> dict[str, object] | None:
    if isinstance(raw, dict):
        return dict(raw)
    try:
        payload = json.loads(str(raw or ""))
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    return dict(payload) if isinstance(payload, dict) else None


def _decode_people_workspace_state(raw: object) -> dict[str, object]:
    payload = _settings_object(raw)
    if payload is None:
        return {}
    try:
        state_version = int(payload.get("state_version", 0) or 0)
    except (TypeError, ValueError):
        return {}
    return payload if state_version == PEOPLE_WORKSPACE_STATE_VERSION else {}


def _migrate_legacy_people_workspace_state(raw: object) -> dict[str, object]:
    """Migrate the one supported unversioned People workspace schema.

    The predecessor stored lightweight disclosure fields under
    ``workspace/people_state`` and used the old shell route names. Unknown
    fields are intentionally dropped so full result sets or source paths can
    never enter the lightweight settings payload.
    """

    payload = _settings_object(raw)
    if payload is None:
        return {}
    try:
        state_version = int(payload.get("state_version", 0) or 0)
    except (TypeError, ValueError):
        return {}
    if state_version != 0:
        return {}

    route_aliases = {
        "faces": "all_faces",
        "all": "all_faces",
        "all faces": "all_faces",
        "people": "all_faces",
        "review": "unnamed",
        "unlabelled": "unnamed",
        "unlabeled": "unnamed",
        "folder review": "detect",
        "face library": "detect",
        "review & name": "review_name",
        "review && name": "review_name",
        "review_and_name": "review_name",
        "search": "find",
        "manage": "identities",
        "names": "identities",
    }
    route = str(payload.get("active_route", payload.get("route", "")) or "").strip().lower()
    route = route_aliases.get(route, route)
    migrated: dict[str, object] = {"state_version": PEOPLE_WORKSPACE_STATE_VERSION}
    if route in {"all_faces", "unnamed", "detect", "review_name", "find", "identities"}:
        migrated["active_route"] = route

    legacy_aliases = {
        "walkthrough_dismissed": "face_walkthrough_dismissed",
        "find_options_expanded": "face_find_options_expanded",
        "identity_management_expanded": "face_identity_management_expanded",
        "identity_danger_expanded": "face_identity_danger_expanded",
    }
    boolean_keys = {
        "search_only_current_folder",
        "show_tiny_detections",
        "face_search_all_indexed",
        "face_selected_options_expanded",
        "face_find_options_expanded",
        "face_save_options_expanded",
        "face_manage_options_expanded",
        "face_pending_items_expanded",
        "face_people_expanded",
        "face_profile_expanded",
        "face_people_query_expanded",
        "face_walkthrough_dismissed",
        "face_identity_management_expanded",
        "face_identity_danger_expanded",
    }
    for old_key, new_key in legacy_aliases.items():
        if old_key in payload and new_key not in payload:
            payload[new_key] = payload[old_key]
    for key in boolean_keys:
        if isinstance(payload.get(key), bool):
            migrated[key] = payload[key]
    for key in ("face_review_sort", "face_photo_filter"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            migrated[key] = value.strip()
    splitter_sizes = payload.get("splitter_sizes")
    if isinstance(splitter_sizes, (list, tuple)) and len(splitter_sizes) == 2:
        try:
            migrated["splitter_sizes"] = [max(1, int(value)) for value in splitter_sizes]
        except (TypeError, ValueError):
            pass
    return migrated


def _face_search_api():
    global _FACE_SEARCH_MODULE
    if _FACE_SEARCH_MODULE is None:
        from app.services import face_search as face_search_module

        _FACE_SEARCH_MODULE = face_search_module
    return _FACE_SEARCH_MODULE


def _cache_volume_free_bytes(path: str | Path) -> int:
    """Return current free bytes on the managed cache volume, or zero if unknown."""
    candidate = Path(path).expanduser()
    while not candidate.exists() and candidate.parent != candidate:
        candidate = candidate.parent
    try:
        return max(0, int(shutil.disk_usage(candidate).free))
    except OSError:
        return -1


@dataclass(frozen=True)
class ClusterTagContextPayload:
    image_tags_by_path: dict[str, tuple[str, ...]]
    cluster_tag_summaries: dict[str, dict[int, ClusterTagSummary]]
    gallery_extra_context_by_path: dict[str, dict[str, object]]


@dataclass(frozen=True)
class PreparedRunPayload:
    request: ProductionClusterRequest
    run_origin: str
    discovered_count: int
    matched_count: int
    available_memory_bytes: int = 0
    logical_cpu_count: int = 0
    cache_free_bytes: int = -1
    unavailable_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class FacesWorkspacePayload:
    service_cache: dict[tuple[str, str, str, str], object]
    services_global: dict[str, object]
    services_session: dict[str, object]


@dataclass(frozen=True)
class NamesWorkspacePayload:
    service: object
    service_key: tuple[str, str, str, str]


@dataclass(frozen=True)
class PhotoSetRoute:
    """A transient Gallery set opened by another workspace.

    Routes deliberately live only in memory.  Persisting result paths would
    make a restored session point at files the user may have moved or removed.
    """

    source: str
    title: str
    paths: tuple[str, ...]
    return_workspace: str
    context_by_path: dict[str, dict[str, object]]


class ProductionClusterApp(QMainWindow):
    face_storage_cleared = pyqtSignal()
    photo_discovery_batch = pyqtSignal(int, object)
    shutdown_completed = pyqtSignal()

    def __init__(self, runtime_layout: RuntimeLayout, *, small_machine: bool = False):
        super().__init__()
        self._is_shutting_down = False
        self._close_pending = False
        self._close_retry_scheduled = False
        self._packaged_launch_smoke = bool(str(os.environ.get(PACKAGED_LAUNCH_SMOKE_ENV) or "").strip())
        self._unsupported_resolution_active = False
        self._screen_available_width = MIN_SUPPORTED_SCREEN_WIDTH
        self._screen_available_height = MIN_SUPPORTED_SCREEN_HEIGHT
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._mark_shutting_down)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        app_icon = QApplication.windowIcon()
        if app_icon.isNull():
            app_icon = production_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.runtime_layout = runtime_layout
        self.settings = get_settings()
        self.settings_registry = get_production_settings_registry()
        self.settings_store = production_settings_store()
        self._small_machine_override = bool(small_machine)
        self._resource_budgets = self._read_custom_budgets()
        self._original_cpu_affinity = None
        self._limited_cpu_count = None
        self._apply_custom_cpu_limit()
        set_active_resource_budgets(self._resource_budgets)
        self._small_face_probe_requested = False
        self.face_storage_cleared.connect(self._on_face_storage_cleared)
        app_instance = QApplication.instance()
        self.theme_manager = install_theme_manager(app_instance, self.settings_store) if app_instance is not None else None
        self.recent_folder_history = RecentFolderHistory(self.settings_store)
        self.runtime_service = RuntimeCapabilityService()
        self.job_manager = JobManager(self)
        self.work_coordinator = WorkCoordinator(
            self.job_manager,
            self,
            gpu_policy=self._gpu_conflict_policy(),
            cpu_capacity=self._scheduled_cpu_capacity(),
            io_capacity=self._resource_budgets.jobs or (1 if self._small_machine_enabled() else 2),
        )
        self.work_coordinator.gpu_conflict_requested.connect(self._show_gpu_conflict_choice)
        self.work_coordinator.job_finished.connect(self._on_coordinated_process_finished)
        self._gpu_conflict_menus: list[QMenu] = []
        self.system_resources = detect_system_resources()
        self.performance_profile = self._effective_performance_profile()
        self.execution_policy = ExecutionPolicy(
            preferred_mode=self._preferred_execution_mode(),
            reason="Runtime verification starts when accelerated work is requested.",
        )
        self.photo_metadata_service = PhotoMetadataService()
        self.image_tag_service = ImageTagService()
        self.saved_search_service = SavedSearchService()
        self.cache_maintenance_service = CacheMaintenanceService(self.settings)
        self.data_home_manager = DataHomeManager(PRODUCTION_DISPLAY_NAME, runtime_layout.root)
        self.model_asset_service = ModelAssetService(runtime_model_assets_dir=runtime_layout.model_assets_dir)
        self.session_controller = ClusteringSessionController(runtime_layout, self)
        self.session_controller.result_transform = _prepare_clustering_result_payload
        self.session_controller.resource_budgets = self._resource_budgets
        self.session_controller.set_keep_worker_warm(self._keep_worker_warm())
        self.model_download_controller = ModelDownloadController(runtime_layout, self)
        self.cluster_data: dict[str, dict[int, list[str]]] = {}
        self.membership_by_image: dict[str, dict[str, dict[str, object]]] = {}
        self.metrics_by_backend: dict[str, dict[str, object]] = {}
        self.cluster_explanations: dict[str, dict[int, ClusterExplanation]] = {}
        self.cluster_meanings: dict[str, dict[int, ClusterMeaning]] = {}
        self.cluster_tag_summaries: dict[str, dict[int, ClusterTagSummary]] = {}
        self.image_tags_by_path: dict[str, tuple[str, ...]] = {}
        self.gallery_extra_context_by_path: dict[str, dict[str, object]] = {}
        self.last_run_metrics: dict[str, object] = {}
        self.current_run_origin = "folder"
        self.current_tag_filter: tuple[str, ...] = ()
        self.current_tag_match = "Any"
        self._retained_async_refs: list[tuple[object | None, object | None]] = []
        self._coordinated_async_job_ids: dict[AsyncJob, int] = {}
        self._coordinated_process_job_ids: set[int] = set()
        self._startup_maintenance_job = None
        self._startup_maintenance_thread = None
        self._startup_maintenance_complete = False
        self._model_storage_recovery_job = None
        self._model_storage_recovery_thread = None
        self._model_storage_recovery_complete = False
        self._preflight_job = None
        self._preflight_thread = None
        self._preflight_generation = 0
        self._preflight_job_id: int | None = None
        self._tag_context_job = None
        self._tag_context_thread = None
        self._tag_context_job_id: int | None = None
        self._tag_context_generation = 0
        self._storage_usage_job = None
        self._storage_usage_thread = None
        self._storage_usage_generation = 0
        self._storage_clear_job = None
        self._storage_clear_thread = None
        self._post_install_model_job = None
        self._post_install_model_thread = None
        self._download_workspaces = {"organize", "people"}
        self._model_download_job_id: int | None = None
        self._pending_model_download_run: tuple[ProductionClusterRequest, str] | None = None
        self._active_post_install_model_name: str | None = None
        self._faces_init_job = None
        self._faces_init_thread = None
        self._faces_init_job_id: int | None = None
        self._faces_init_scheduled = False
        self._faces_init_generation = 0
        self._faces_reload_pending = False
        self._guided_review_requested = False
        self._managed_person_request = ""
        self._faces_focus_search_pending = False
        self._pending_photo_face_tool_requests: list[tuple[object, object]] = []
        self._last_storage_summary: RuntimeStorageSummary | None = None
        self._active_job_id: int | None = None
        self._large_run_cpu_only_requested = False
        self._clustering_mode = "basic"
        self._faces_mode = "basic"
        self._active_workspace = "clustering"
        self._workspace_sections = {
            "library": self.settings_store.value("workspace/library_section", "all_photos", type=str),
            "organize": "photos",
            "people": "people",
            "tools": self.settings_store.value("workspace/tools_section", "duplicates", type=str),
        }
        if self._workspace_sections["library"] == "albums":
            self._workspace_sections["library"] = "search"
            self.settings_store.setValue("workspace/library_section", "search")
        self._updating_workspace_subnav = False
        self._people_workspace_state = self._load_people_workspace_state()
        restored_people_route = str(self._people_workspace_state.get("active_route", "") or "").strip().lower()
        self._pending_people_section = (
            restored_people_route
            if restored_people_route in {"all_faces", "unnamed", "detect", "review_name", "find", "identities"}
            else "people"
        )
        if self._pending_people_section != "people":
            self._workspace_sections["people"] = self._pending_people_section
        self._gallery_paths: list[str] = []
        self._active_grouping_target: tuple[str, ...] = ()
        self._gallery_snapshot_key = ""
        self._gallery_discovery_generation = 0
        self._gallery_discovery_job = None
        self._gallery_discovery_thread = None
        self._gallery_primary_comparison_key = ""
        self._photo_set_route: PhotoSetRoute | None = None
        self._pending_face_review_paths: tuple[str, ...] = ()
        self._active_cluster_directory = ""
        self._active_cluster_scope_signature = ""
        self._active_cluster_roots: tuple[str, ...] = ()
        self._active_submitted_photo_count = 0
        self._advanced_folder_target = ""
        self._grouping_folder_caption = ""
        self._scope_editor_pinned = False
        self._empty_scope_drawer_dismissed = False
        self._pane_visibility = {"source": True, "controls": True, "details": True}
        self._advanced_pane_visibility = {"source": True, "controls": True, "details": True}
        self._pane_restore_widths = {"source": 250, "controls": 420, "details": 440}
        self._advanced_cluster_splitter_sizes = [1]
        self._face_service_cache: dict[tuple[str, str, str, str], FaceIndexService] = {}
        self.face_services_global = {}
        self.face_services_session = {}
        self.face_service_global = None
        self.face_service_session = None
        self.faces_pane = None
        self.faces_placeholder = None
        self.names_pane = None
        self.names_placeholder = None
        self.tags_pane = None
        self.library_pane = None
        self._library_catalog_refresh_pending = False
        self._tag_suggestion_job = None
        self._tag_suggestion_thread = None
        self._tag_suggestion_job_id: int | None = None
        self._tag_suggestion_generation = 0
        self._faces_session_reset_pending = True
        self._names_init_job = None
        self._names_init_thread = None
        self._names_init_job_id: int | None = None
        self._names_init_scheduled = False
        self._startup_readiness_report: StartupReadinessReport | None = None
        self._startup_readiness_job = None
        self._startup_readiness_thread = None
        self._startup_readiness_job_id: int | None = None
        self._startup_readiness_generation = 0
        self._startup_readiness_error = ""
        self._readiness_clustering_models: tuple[str, ...] = ()
        self._main_gallery_context_overrides: dict[str, dict[str, object]] = {}
        self._startup_check_timer = QTimer(self)
        self._startup_check_timer.setSingleShot(True)
        self._startup_check_timer.timeout.connect(self._post_startup_checks)
        self._clustering_options_readiness_timer = QTimer(self)
        self._clustering_options_readiness_timer.setSingleShot(True)
        self._clustering_options_readiness_timer.timeout.connect(self._check_changed_clustering_models)
        # Own the deferred startup callback so closeEvent can cancel it.  A
        # bare QTimer.singleShot() retains its bound method after a disposable
        # test window has closed, which can start maintenance against a
        # closing/deleted shell on the next event-loop turn.
        self._startup_maintenance_timer = QTimer(self)
        self._startup_maintenance_timer.setSingleShot(True)
        self._startup_maintenance_timer.timeout.connect(self._start_startup_maintenance)
        self._text_scale_reflow_timer = QTimer(self)
        self._text_scale_reflow_timer.setSingleShot(True)
        self._text_scale_reflow_timer.timeout.connect(self._apply_text_scale_reflow)
        self._folder_probe_job = None
        self._folder_probe_thread = None
        self._folder_probe_timer = QTimer(self)
        self._folder_probe_timer.setInterval(2500)
        self._folder_probe_timer.timeout.connect(self._check_photo_folder_availability)
        self._build_ui()
        self._connect_signals()
        self._refresh_recent_folder_menus()
        restored_roots = self._restore_active_roots()
        self.source_pane.set_active_roots(restored_roots)
        restored_folder = str(self.settings_store.value("workspace/selected_folder", "") or "").strip()
        browse_root = restored_folder or self.source_pane.active_scope.primary_root
        self._pending_restored_browse_root = browse_root
        self._update_scope_summary(self.source_pane.active_scope)
        self._apply_workspace_preferences()
        self.runtime_badge.update_runtime(None, None)
        self._apply_safety_state()
        self._apply_startup_workflow_gate()
        self.set_faces_mode(self._preferred_faces_ui_mode())
        self.set_active_workspace(self._preferred_workspace())
        if not self._packaged_launch_smoke:
            self._startup_maintenance_timer.start(0)
            self._startup_check_timer.start(0)

    def _cleanup_runtime_temp_on_startup(self) -> None:
        cleared, failures = self.cache_maintenance_service.clear_runtime_temp_files()
        if cleared:
            LOGGER.info("Cleared startup runtime temp targets: %s", ", ".join(cleared))
        if failures:
            LOGGER.warning("Startup runtime temp cleanup failed: %s", "; ".join(failures))

    def _recover_downloaded_model_storage(self) -> None:
        """Reconcile durable model state before any selector reads it.

        This path is local-only: it may promote an interrupted face install or
        repair a Hugging Face cache reference, but it never starts a download
        during application startup.
        """
        try:
            face_result = FaceModelInstaller(self.settings).recover_managed_models()
            if face_result.promoted_interrupted or face_result.restored:
                LOGGER.info(
                    "Recovered managed face models | promoted=%s restored=%s",
                    list(face_result.promoted_interrupted),
                    list(face_result.restored),
                )
            if face_result.unavailable:
                LOGGER.warning(
                    "Previously installed face models are missing and have no local recovery archive: %s",
                    ", ".join(face_result.unavailable),
                )
            if face_result.failures:
                LOGGER.warning("Face-model recovery completed with failures: %s", "; ".join(face_result.failures))
        except Exception:
            LOGGER.exception("Face-model startup recovery failed")
        try:
            clustering_result = ModelDownloadService(self.settings).recover_cached_models()
            if clustering_result.repaired_revisions:
                LOGGER.info(
                    "Recovered clustering model cache references: %s",
                    ", ".join(clustering_result.repaired_revisions),
                )
        except Exception:
            LOGGER.exception("Clustering-model startup recovery failed")

    def _run_runtime_migrations(self) -> None:
        try:
            result = RuntimeMigrationService(self.runtime_layout).run()
        except Exception:
            LOGGER.exception("Runtime migration failed")
            return
        if result.actions:
            LOGGER.info(
                "Runtime migrations applied | previous=%s current=%s actions=%s",
                result.previous_version,
                result.current_version,
                ", ".join(result.actions),
            )
        if result.failures:
            LOGGER.warning("Runtime migration completed with failures: %s", "; ".join(result.failures))

    def _start_startup_maintenance(self) -> None:
        """Finish the lightweight local-state work needed to open a workspace."""
        if self._is_shutting_down or self._close_pending or self._startup_maintenance_complete:
            return
        if self._startup_maintenance_job is not None:
            return
        file_operation_recovery = self.gallery_pane.action_service

        def _run(progress, cancel_check):
            progress(-1, "Migrating local workspace…")
            raise_if_cancelled(cancel_check)
            self._run_runtime_migrations()
            progress(-1, "Recovering interrupted face-library changes…")
            raise_if_cancelled(cancel_check)
            face_recovery = FaceStorageRemovalService(self.settings.cache_dir).recover_incomplete()
            if face_recovery.restored_operations:
                LOGGER.warning(
                    "Restored interrupted face-library removals: %s",
                    ", ".join(face_recovery.restored_operations),
                )
            if face_recovery.failures:
                LOGGER.warning(
                    "Face-library recovery completed with failures: %s",
                    "; ".join(face_recovery.failures),
                )
            progress(-1, "Reconciling interrupted file operations…")
            raise_if_cancelled(cancel_check)
            file_recovery = file_operation_recovery.recover_incomplete_operations()
            if file_recovery.get("recovered_operations"):
                LOGGER.warning(
                    "Reconciled interrupted file operations: %s",
                    ", ".join(file_recovery["recovered_operations"]),
                )
            if file_recovery.get("ambiguous_files") or file_recovery.get("failures"):
                LOGGER.warning(
                    "File-operation recovery needs review | ambiguous=%s failures=%s",
                    len(file_recovery.get("ambiguous_files", ())),
                    "; ".join(file_recovery.get("failures", ())),
                )
            progress(-1, "Cleaning local temporary files…")
            raise_if_cancelled(cancel_check)
            self._cleanup_runtime_temp_on_startup()
            restored_browse_root = str(self._pending_restored_browse_root or "").strip()
            if restored_browse_root and not Path(restored_browse_root).is_dir():
                restored_browse_root = ""
            progress(100, "Local workspace ready")
            return restored_browse_root

        job = AsyncJob(_run)
        self._startup_maintenance_job = job
        thread_holder: dict[str, object | None] = {"thread": None}

        def _cleanup() -> None:
            thread = thread_holder["thread"]
            if self._startup_maintenance_job is job:
                self._startup_maintenance_job = None
            if self._startup_maintenance_thread is thread:
                self._startup_maintenance_thread = None
            self._release_async_refs(job, thread)

        def _completed(restored_browse_root) -> None:
            if (
                self._is_shutting_down
                or self._close_pending
                or not self._can_update_widget(getattr(self, "clustering_pane", None))
            ):
                self.job_manager.finish(job_id, status="cancelled")
                _cleanup()
                return
            self._startup_maintenance_complete = True
            if str(restored_browse_root or "").strip():
                self.source_pane.set_selected_directory(str(restored_browse_root), activate_scope=False)
            self.job_manager.finish(job_id, status="finished")
            _cleanup()
            self._refresh_footer_storage_usage()
            self._start_model_storage_recovery()
            if self._resource_budgets.thumbnail_mib:
                self._queue_thumbnail_budget_prune()
            if self._active_workspace == "names" and self.names_pane is None:
                self._start_names_workspace_load()
            elif self._active_workspace == "faces" and self.faces_pane is None:
                self._start_faces_workspace_load()

        def _failed(message: str) -> None:
            # Individual recovery helpers log their own recoverable failures;
            # an unexpected one must still leave the main app usable.
            if (
                self._is_shutting_down
                or self._close_pending
                or not self._can_update_widget(getattr(self, "clustering_pane", None))
            ):
                self.job_manager.finish(job_id, status="cancelled")
                _cleanup()
                return
            self._startup_maintenance_complete = True
            self.job_manager.finish(job_id, status="failed", error=str(message))
            _cleanup()
            self._refresh_footer_storage_usage()
            self._start_model_storage_recovery()
            if self._can_update_widget(getattr(self, "footer_bar", None)):
                self.footer_bar.set_status(f"Startup maintenance needs attention: {message}")
            self._finish_pending_photo_face_tool_requests(
                error=f"Local workspace preparation failed: {message}"
            )

        def _cancelled() -> None:
            self.job_manager.finish(job_id, status="cancelled")
            _cleanup()
            if self._is_shutting_down or self._close_pending:
                return
            self._finish_pending_photo_face_tool_requests(
                error="Local workspace preparation was cancelled."
            )

        job.completed.connect(_completed)
        job.failed.connect(_failed)
        job.cancelled.connect(_cancelled)

        def _launch(_use_cpu_fallback: bool = False) -> None:
            thread = start_job_in_thread(job)
            thread_holder["thread"] = thread
            self._startup_maintenance_thread = thread
            self._retain_async_refs(job, thread)

        job_id = self._submit_app_async_job(
            job,
            JobSpec(
                "Preparing local workspace",
                origin="Startup",
                io_bound=True,
                data_home_write=True,
            ),
            _launch,
        )

    def _start_model_storage_recovery(self) -> None:
        """Reconcile local model caches without delaying the People shell.

        This work may walk sizable local Hugging Face and face-model trees.
        It remains a visible cancellable Job, while workspace construction only
        needs runtime migration and temporary-file cleanup to have completed.
        Model-dependent actions still wait for the readiness check started at
        the end of this recovery.
        """

        if self._is_shutting_down or self._close_pending or self._model_storage_recovery_complete:
            return
        if self._model_storage_recovery_job is not None:
            return

        def _run(progress, cancel_check):
            progress(-1, "Reconciling local model storage…")
            raise_if_cancelled(cancel_check)
            self._recover_downloaded_model_storage()
            raise_if_cancelled(cancel_check)
            progress(100, "Local model storage ready")
            return None

        job = AsyncJob(_run)
        self._model_storage_recovery_job = job
        thread_holder: dict[str, object | None] = {"thread": None}

        def _cleanup() -> None:
            thread = thread_holder["thread"]
            if self._model_storage_recovery_job is job:
                self._model_storage_recovery_job = None
            if self._model_storage_recovery_thread is thread:
                self._model_storage_recovery_thread = None
            self._release_async_refs(job, thread)

        def _finish(status: str, error: str = "") -> None:
            if self._is_shutting_down or self._close_pending:
                self.job_manager.finish(job_id, status="cancelled")
                _cleanup()
                return
            if status == "cancelled":
                self.job_manager.finish(job_id, status="cancelled")
                _cleanup()
                self._refresh_footer_storage_usage()
                return
            self._model_storage_recovery_complete = True
            self.job_manager.finish(job_id, status=status, error=error)
            _cleanup()
            self._refresh_footer_storage_usage()
            self._begin_startup_readiness_check()

        job.completed.connect(lambda _result: _finish("finished"))
        job.failed.connect(lambda message: _finish("failed", str(message)))
        job.cancelled.connect(lambda: _finish("cancelled"))

        def _launch(_use_cpu_fallback: bool = False) -> None:
            thread = start_job_in_thread(job)
            thread_holder["thread"] = thread
            self._model_storage_recovery_thread = thread
            self._retain_async_refs(job, thread)

        job_id = self._submit_app_async_job(
            job,
            JobSpec(
                "Reconciling local model storage",
                origin="Startup",
                io_bound=True,
                data_home_write=True,
                model_cache_write=True,
            ),
            _launch,
        )

    def _build_ui(self) -> None:
        self.setWindowTitle(PRODUCTION_DISPLAY_NAME)
        self.resize(1600, 900)
        self.setMinimumSize(1280, 720)
        central = QWidget(self)
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addWidget(self._build_toolbar())

        self.scope_strip = QWidget(central)
        self.workspace_subnav_row = self.scope_strip
        subnav_layout = ResponsiveFlowLayout(self.workspace_subnav_row, spacing=8)
        self.scope_summary_label = QLabel("No active roots", self.scope_strip)
        self.scope_summary_label.setObjectName("workspaceScopeSummary")
        self.scope_summary_label.setAccessibleName("Current photo folders")
        self.scope_summary_label.setToolTip("Shared photo-root scope for Library, Organize, People, and Tools. Active roots include all descendants.")
        self.scope_summary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.add_folder_button = QPushButton("Add folder…", self.scope_strip)
        self.add_folder_button.setToolTip("Include another photo folder in all four workspaces.")
        self.add_folder_button.clicked.connect(self._add_photo_folder)
        self.edit_roots_button = QPushButton("Manage folders", self.scope_strip)
        self.scope_summary_label.setMinimumHeight(self.edit_roots_button.sizeHint().height())
        self.edit_roots_button.setToolTip("Choose folders and manage their local indexes.")
        self.edit_roots_button.clicked.connect(self._edit_active_roots)
        self.locate_photo_folder_button = QPushButton("Locate folder…", self.scope_strip)
        self.locate_photo_folder_button.clicked.connect(lambda: self._locate_missing_photo_folder())
        self.locate_photo_folder_button.hide()
        self._unavailable_photo_roots: tuple[str, ...] = ()
        self._latest_photo_discovery_job_id: int | None = None
        self._last_recovery_operation_id = ""
        self.recover_operation_button = QPushButton("Recover last operation", self.scope_strip)
        self.recover_operation_button.clicked.connect(
            lambda: self.open_settings_dialog("Safety & Recovery", operation_id=self._last_recovery_operation_id)
        )
        self.recover_operation_button.hide()
        self.performance_badge = QPushButton(self.scope_strip)
        self.performance_badge.setObjectName("performanceProfileBadge")
        self.performance_badge.installEventFilter(self)
        self.performance_badge.setProperty("kind", "secondary")
        self.performance_badge.clicked.connect(lambda: self.open_settings_dialog("Performance"))
        self.performance_badge.hide()
        self.workspace_subnav = KeyboardTabBar(self.workspace_subnav_row)
        self.workspace_subnav.setObjectName("workspaceSubnavigation")
        self.workspace_subnav.setAccessibleName("Current workspace sections")
        self.workspace_subnav.setExpanding(False)
        self.workspace_subnav.setDrawBase(False)
        self.workspace_subnav.currentChanged.connect(self._on_workspace_subnav_changed)
        subnav_layout.addWidget(self.workspace_subnav)
        self.organize_options_button.setToolTip("Open Organize task options, including grouping algorithms and model settings.")
        self.people_options = QToolButton(self.workspace_subnav_row)
        self.people_options.setText("Options")
        self.people_options.setAccessibleName("People options")
        self.people_options.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.people_options_menu = QMenu(self.people_options)
        self.people_options_menu.aboutToShow.connect(self._populate_people_options)
        self.people_options.setMenu(self.people_options_menu)
        self.people_options.hide()
        subnav_layout.addWidget(self.people_options)
        for control in (
            self.scope_summary_label, self.locate_photo_folder_button, self.add_folder_button,
            self.edit_roots_button, self.performance_badge, self.recover_operation_button,
        ):
            subnav_layout.addWidget(control)
        self.workspace_subnav.tabBarClicked.connect(self._open_current_main_tab)
        for key in (Qt.Key.Key_Return, Qt.Key.Key_Space):
            shortcut = QShortcut(QKeySequence(key), self.workspace_subnav)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(lambda: self._open_current_main_tab(self.workspace_subnav.currentIndex()))
        QWidget.setTabOrder(self.workspace_subnav, self.people_options)
        layout.addWidget(self.workspace_subnav_row)

        self.workflow_notice = QWidget(central)
        self.workflow_notice.setObjectName("workflowReadinessNotice")
        workflow_notice_layout = QVBoxLayout(self.workflow_notice)
        workflow_notice_layout.setContentsMargins(8, 0, 8, 0)
        self.workflow_notice_label = QLabel(self.workflow_notice)
        self.workflow_notice_label.setObjectName("workflowNoticeMessage")
        self.workflow_notice_label.setWordWrap(True)
        self.workflow_notice_label.setTextFormat(Qt.TextFormat.PlainText)
        self.workflow_notice_actions = QWidget(self.workflow_notice)
        self.workflow_notice_actions_layout = ResponsiveFlowLayout(self.workflow_notice_actions, spacing=6)
        self.workflow_notice_button = QPushButton(self.workflow_notice)
        self.workflow_notice_button.clicked.connect(self._open_workflow_readiness_action)
        self.workflow_notice_actions_layout.addWidget(self.workflow_notice_button)
        self.face_download_button = QPushButton("Download face models…", self.workflow_notice)
        self.face_download_button.clicked.connect(lambda: self._open_face_model_settings_for_pending_detect("install_recommended_faces"))
        self.face_files_button = QPushButton("Use existing models…", self.workflow_notice)
        self.face_files_button.clicked.connect(lambda: self._open_face_model_settings_for_pending_detect("choose_face_models"))
        for button in (self.face_download_button, self.face_files_button):
            button.hide()
            self.workflow_notice_actions_layout.addWidget(button)
        workflow_notice_layout.addWidget(self.workflow_notice_label)
        workflow_notice_layout.addWidget(self.workflow_notice_actions)
        self.workflow_notice.hide()
        layout.addWidget(self.workflow_notice)
        self.task_download_row = QWidget(central)
        download_layout = QHBoxLayout(self.task_download_row)
        download_layout.setContentsMargins(8, 0, 8, 0)
        self.task_download_label = QLabel(self.task_download_row)
        self.task_download_progress = QProgressBar(self.task_download_row)
        self.task_download_progress.setAccessibleName("Model download progress")
        download_layout.addWidget(self.task_download_label)
        download_layout.addWidget(self.task_download_progress, stretch=1)
        self.task_download_row.hide()
        layout.addWidget(self.task_download_row)

        from apps.pyqt_production.people_workflow import PeopleWorkflow

        self.people_workflow = PeopleWorkflow(self)
        layout.addWidget(self.people_workflow)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(6)
        layout.addWidget(self.main_splitter, stretch=1)

        self.source_pane = SourcePane(self)
        self.source_pane.setMinimumWidth(240)
        self.source_pane.setMaximumWidth(360)
        self.source_pane.set_data_home_summary(
            str(self.runtime_layout.root),
            detail="Indexes, previews, models, recovery, backups, and reports",
        )

        self.workspace_stack = QStackedWidget(self)
        self.empty_scope_panel = self._build_empty_scope_panel()
        self.clustering_workspace = QWidget(self.workspace_stack)
        clustering_layout = QVBoxLayout(self.clustering_workspace)
        clustering_layout.setContentsMargins(0, 0, 0, 0)
        clustering_layout.setSpacing(6)

        self.clustering_splitter = QSplitter(Qt.Orientation.Horizontal, self.clustering_workspace)
        self.clustering_splitter.setChildrenCollapsible(False)
        self.clustering_splitter.setHandleWidth(6)
        clustering_layout.addWidget(self.clustering_splitter, stretch=1)

        self.clustering_pane = ClusteringOptionsPane(self, option_scope="production")
        self.clustering_pane.run_actions_row.hide()
        self.gallery_pane = GalleryPane(self)
        self.gallery_pane.configure_jobs(self.job_manager, self.work_coordinator, origin="Organize")
        self.cluster_pane = ClusterPane(self)
        self.cluster_pane.configure_jobs(self.job_manager, self.work_coordinator)

        self.gallery_pane.job_manager = self.job_manager
        self.gallery_pane.metadata_service = self.photo_metadata_service
        self.gallery_pane.image_tag_service = self.image_tag_service
        self.gallery_pane.set_inspector_display_mode("basic")
        self.gallery_pane.set_read_only_mode(self._read_only_mode())
        self.gallery_pane.set_action_target_provider(self.cluster_pane.current_selection_target)
        self.gallery_pane.inspector_context_provider = self._main_gallery_context_for_path
        self.gallery_pane.face_edit_service_provider = lambda: self.face_service_global
        self.gallery_pane.face_edit_request_handler = self._request_photo_face_tools
        self.gallery_pane.face_edit_saved_callback = self._on_main_gallery_face_labels_changed
        self.gallery_pane.set_empty_state(
            "Start clustering your photos",
            "Choose a folder, then run clustering to organize its photos into visual groups.",
            show_select_folder=True,
            show_run=True,
        )
        self.gallery_pane.empty_run_button.setEnabled(False)
        self.clustering_pane.setMinimumWidth(380)
        self.clustering_pane.setMaximumWidth(460)
        self.gallery_pane.setMinimumWidth(760)
        self.cluster_pane.setMinimumWidth(440)
        self.cluster_pane.setMaximumWidth(680)

        self.cluster_right_splitter = QSplitter(Qt.Orientation.Vertical, self.clustering_workspace)
        self.cluster_right_splitter.setChildrenCollapsible(False)
        self.cluster_right_splitter.setHandleWidth(4)
        self.cluster_right_splitter.addWidget(self.cluster_pane)
        self.cluster_right_splitter.setStretchFactor(0, 1)

        self.clustering_splitter.addWidget(self.clustering_pane)
        self.clustering_splitter.addWidget(self.cluster_right_splitter)
        self.clustering_splitter.setStretchFactor(0, 3)
        self.clustering_splitter.setStretchFactor(1, 8)
        self.clustering_splitter.setStretchFactor(2, 3)

        # Basic Clustering owns the photo-first gallery. Advanced Clustering
        # keeps its comparison-oriented GalleryPane in the same middle slot,
        # so every photo route has one predictable destination.
        self.clustering_gallery_stack = QStackedWidget(self.clustering_workspace)
        self.clustering_gallery_stack.setObjectName("clusteringGalleryStack")
        self.photo_gallery = SectionedGallery(self.clustering_gallery_stack, compact_toolbar=True)
        self.photo_gallery.set_job_manager(
            self.job_manager,
            origin="Organize",
            work_coordinator=self.work_coordinator,
        )
        self.photo_gallery._actions.metadata_service = self.photo_metadata_service
        self.photo_gallery._actions.image_tag_service = self.image_tag_service
        self.photo_gallery.face_service_provider = lambda: self.face_service_global
        self.photo_gallery.inspector_context_provider = self._photo_gallery_context_for_path
        self.photo_gallery.face_edit_request_handler = self._request_photo_face_tools
        self.photo_gallery.face_edit_saved_callback = self._on_main_gallery_face_labels_changed
        self.photo_gallery.set_read_only_mode(self._read_only_mode())
        self.clustering_gallery_stack.addWidget(self.photo_gallery)
        self.clustering_gallery_stack.addWidget(self.gallery_pane)
        self.clustering_splitter.insertWidget(1, self.clustering_gallery_stack)

        toolbar = self.photo_gallery.toolbar_widget
        toolbar_layout = toolbar.layout()
        self.organize_view_button = QToolButton(toolbar)
        self.organize_view_button.setText("View")
        self.organize_view_button.setAccessibleName("Organize view options")
        self.organize_view_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.organize_view_menu = QMenu(self.organize_view_button)
        self.organize_view_button.setMenu(self.organize_view_menu)
        self.expand_groups_action = self.organize_view_menu.addAction("Expand all", self.photo_gallery.expand_all_sections)
        self.collapse_groups_action = self.organize_view_menu.addAction("Collapse all", self.photo_gallery.collapse_all_sections)
        self.organize_view_separator = self.organize_view_menu.addSeparator()
        self.organize_groups_action = self.organize_view_menu.addAction("Show group list")
        self.organize_groups_action.triggered.connect(
            lambda: self._set_pane_visible("details", not self._pane_visibility["details"])
        )
        self.organize_basic_action = self.organize_view_menu.addAction("Basic view", lambda: self.set_clustering_mode("basic"))
        self.organize_folder_label = QLabel(toolbar)
        self.organize_folder_label.setMaximumWidth(200)
        self.organize_folder_picker = QComboBox(toolbar)
        self.organize_folder_picker.setAccessibleName("Folders to group")
        self.organize_folder_picker.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.organize_folder_picker.setMinimumContentsLength(len("All selected folders"))
        self.organize_folder_picker.currentIndexChanged.connect(self._choose_organize_folder_target)
        self.advanced_group_button = QPushButton("Group photos", toolbar)
        self.advanced_group_button.setProperty("kind", "primary")
        self.advanced_group_button.clicked.connect(self.run_clustering)
        for widget in (
            self.organize_view_button, self.organize_options_button, self.organize_folder_label,
            self.organize_folder_picker, self.advanced_group_button, self.photo_gallery.organize_button,
        ):
            toolbar_layout.addWidget(widget)
        self.photo_gallery._set_group_bar_focus_order()
        self.photo_gallery.organize_button.setProperty("kind", "primary")
        self.photo_gallery.table.model().modelReset.connect(self._sync_organize_view_menu)
        clustering_layout.insertWidget(0, toolbar)

        self.faces_placeholder = self._build_faces_placeholder()
        self.names_placeholder = self._build_names_placeholder()
        self.tags_pane = TagsPane(
            self.image_tag_service,
            self._available_photo_scope,
            self.workspace_stack,
            job_manager=self.job_manager,
            work_coordinator=self.work_coordinator,
        )
        self.tags_pane.gallery.metadata_service = self.photo_metadata_service
        self.tags_pane.set_read_only_mode(self._read_only_mode())
        self.library_pane = LibraryPane(
            self._available_photo_scope,
            lambda: self.face_service_global,
            self.workspace_stack,
            catalog=LibraryCatalogService(source_admission_policy=self._source_admission_policy()),
            job_manager=self.job_manager,
            work_coordinator=self.work_coordinator,
            context_settings_provider=self._library_context_settings,
            context_settings_changed=self._save_library_context_settings,
            timeline_date_preferences_provider=self._library_timeline_date_preferences,
            timeline_date_preferences_changed=self._save_library_timeline_date_preferences,
            index_settings=self.settings_store,
        )
        self.library_pane.context_auto.setChecked(self._library_auto_context_enabled())
        self.library_pane.configure_photo_tools(
            metadata_service=self.photo_metadata_service,
            image_tag_service=self.image_tag_service,
            face_service_provider=lambda: self.face_service_global,
            face_edit_request_handler=self._request_photo_face_tools,
            face_edit_saved_callback=self._on_main_gallery_face_labels_changed,
            inspector_context_provider=self._gallery_context_for_path,
        )
        self.library_pane.set_read_only_mode(self._read_only_mode())

        self.workspace_stack.addWidget(self.empty_scope_panel)
        self.workspace_stack.addWidget(self.clustering_workspace)
        self.workspace_stack.addWidget(self.faces_placeholder)
        self.workspace_stack.addWidget(self.names_placeholder)
        self.workspace_stack.addWidget(self.tags_pane)
        self.workspace_stack.addWidget(self.library_pane)
        self.workspace_stack.setMinimumWidth(1040)

        self.main_splitter.addWidget(self.source_pane)
        self.main_splitter.addWidget(self.workspace_stack)
        self.main_splitter.setStretchFactor(0, 2)
        self.main_splitter.setStretchFactor(1, 11)

        self.footer_bar = WorkspaceFooter(self)
        self.job_presentation = JobPresentationController(self.job_manager, self.footer_bar, self)
        layout.addWidget(self.footer_bar)
        self.statusBar().hide()
        self.set_clustering_mode("basic")

    def _build_empty_scope_panel(self) -> QWidget:
        """Build the one safe first-run surface shared by every workspace."""

        panel = QWidget(self.workspace_stack)
        panel.setObjectName("noActiveRootsPanel")
        panel.setAccessibleName("No active photo roots")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(32, 32, 32, 32)
        panel_layout.setSpacing(10)
        panel_layout.addStretch(1)
        title = QLabel("Choose a photo folder to get started", panel)
        title.setObjectName("noActiveRootsTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        detail = QLabel(
            "ClusterLens shows your photos from the folder you choose, including its subfolders.",
            panel,
        )
        detail.setObjectName("noActiveRootsDetail")
        detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        detail.setWordWrap(True)
        self.empty_scope_edit_roots_button = QPushButton("Choose photo folder…", panel)
        self.empty_scope_edit_roots_button.setObjectName("noActiveRootsEditButton")
        self.empty_scope_edit_roots_button.setAccessibleName("Edit active photo roots")
        self.empty_scope_edit_roots_button.setToolTip(
            "Choose photo folders for browsing and local metadata indexing."
        )
        self.empty_scope_edit_roots_button.setProperty("kind", "primary")
        self.empty_scope_edit_roots_button.clicked.connect(self._choose_first_photo_folder)
        manage_folders = QPushButton("Manage folders…", panel)
        manage_folders.clicked.connect(self._edit_active_roots)
        panel_layout.addWidget(title)
        panel_layout.addWidget(detail)
        panel_layout.addWidget(self.empty_scope_edit_roots_button, alignment=Qt.AlignmentFlag.AlignCenter)
        panel_layout.addWidget(manage_folders, alignment=Qt.AlignmentFlag.AlignCenter)
        panel_layout.addStretch(1)
        return panel

    def _build_faces_placeholder(self) -> QWidget:
        panel = QWidget(self.workspace_stack)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)
        layout.addStretch(1)
        self.faces_placeholder_title = QLabel("People · Unnamed")
        self.faces_placeholder_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.faces_placeholder_title.setObjectName("facesLazyTitle")
        self.faces_placeholder_detail = QLabel("Face review and similarity tools load only when you open this section.")
        self.faces_placeholder_detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.faces_placeholder_detail.setWordWrap(True)
        self.faces_placeholder_button = QPushButton("Load face tools")
        self.faces_placeholder_button.setMinimumWidth(180)
        self.faces_placeholder_button.clicked.connect(self._start_faces_workspace_load)
        layout.addWidget(self.faces_placeholder_title)
        layout.addWidget(self.faces_placeholder_detail)
        layout.addWidget(self.faces_placeholder_button, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addStretch(1)
        return panel

    def _build_names_placeholder(self) -> QWidget:
        panel = QWidget(self.workspace_stack)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)
        layout.addStretch(1)
        self.names_placeholder_title = QLabel("People")
        self.names_placeholder_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.names_placeholder_title.setObjectName("namesLazyTitle")
        self.names_placeholder_detail = QLabel("Opening saved people and their exact photos…")
        self.names_placeholder_detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.names_placeholder_detail.setWordWrap(True)
        self.names_placeholder_button = QPushButton("Load people")
        self.names_placeholder_button.setMinimumWidth(180)
        self.names_placeholder_button.clicked.connect(self._start_names_workspace_load)
        layout.addWidget(self.names_placeholder_title)
        layout.addWidget(self.names_placeholder_detail)
        layout.addWidget(self.names_placeholder_button, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addStretch(1)
        return panel

    def show_unsupported_resolution_view(self, screen_geometry: tuple[int, int]) -> None:
        # The placeholder is about to be deleted.  Invalidate and cancel its
        # worker first so a queued completion cannot touch replaced widgets.
        self._unsupported_resolution_active = True
        self._cancel_faces_workspace_load()
        width, height = screen_geometry
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(32, 32, 32, 32)
        layout.setSpacing(12)
        layout.addStretch(1)
        title = QLabel("Unsupported display resolution")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setObjectName("unsupportedResolutionTitle")
        detail = QLabel(
            f"ClusterLens requires a logical display of at least {MIN_SUPPORTED_SCREEN_WIDTH}x{MIN_SUPPORTED_SCREEN_HEIGHT} "
            "in either landscape or portrait orientation. "
            f"This display reports {int(width)}x{int(height)}."
        )
        detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        detail.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(detail)
        layout.addStretch(1)
        self.setCentralWidget(panel)
        self.setMinimumSize(640, 480)

    def _ensure_faces_workspace(self):
        if self._unsupported_resolution_active:
            return None
        if self.faces_pane is not None:
            return self.faces_pane

        # Keep the first window construction lightweight even when Faces is
        # the saved workspace.  The placeholder paints first; model/runtime
        # discovery begins on the next event-loop turn and remains cancellable.
        if (
            not self._packaged_launch_smoke
            and not self._faces_init_scheduled
            and self._faces_init_job is None
        ):
            self._faces_init_scheduled = True
            generation = self._faces_init_generation
            QTimer.singleShot(0, lambda: self._start_faces_workspace_load(generation))
        return self.faces_placeholder

    def _cancel_faces_workspace_load(self) -> None:
        """Invalidate a lazy Faces load and notify pending Photos requests."""

        self._faces_init_generation += 1
        self._faces_init_scheduled = False
        job = self._faces_init_job
        if job is not None:
            self._cancel_app_async_job(job)
        self._finish_pending_photo_face_tool_requests(error="Face tool preparation was cancelled.")

    def _request_photo_face_tools(self, image_path: str, on_ready, on_failed) -> None:
        """Prepare the global face service for a direct Photos edit request."""

        if self._is_shutting_down or self._unsupported_resolution_active:
            on_failed("The application is closing or the display is unsupported.")
            return
        if self._read_only_mode():
            on_failed("Face editing is disabled by read-only safety mode.")
            return
        report = self._startup_readiness_report
        if report is not None and not report.face_ready:
            on_failed(report.face_message)
            return
        if self._startup_readiness_error:
            on_failed(self._startup_readiness_error)
            return
        if self.face_service_global is not None:
            on_ready()
            return
        self._pending_photo_face_tool_requests.append((on_ready, on_failed))
        self.footer_bar.set_status(f"Preparing face tools for {Path(str(image_path)).name}…")
        self._set_activity("Preparing face tools…")
        if report is None and self._startup_readiness_job is not None:
            # The local-only readiness job is already visible in Jobs. Wait
            # for it instead of racing a model/service construction.
            return
        if not self._startup_maintenance_complete:
            self._start_startup_maintenance()
            return
        if not self._model_storage_recovery_complete:
            self._start_model_storage_recovery()
            return
        # Names opens the same durable global face service. Do not construct
        # it twice when that workspace is already loading.
        if self._names_init_job is not None:
            return
        if self._faces_init_job is None:
            self._start_faces_workspace_load()

    def _finish_pending_photo_face_tool_requests(self, *, error: str = "") -> None:
        pending = list(self._pending_photo_face_tool_requests)
        self._pending_photo_face_tool_requests.clear()
        for on_ready, on_failed in pending:
            try:
                if error:
                    on_failed(error)
                else:
                    on_ready()
            except Exception:
                LOGGER.exception("Photo face-tools callback failed")

    def _ensure_names_workspace(self):
        if self.names_pane is not None:
            return self.names_pane
        if (
            not self._packaged_launch_smoke
            and not self._names_init_scheduled
            and not self._thread_is_running(self._names_init_thread)
        ):
            self._names_init_scheduled = True
            QTimer.singleShot(0, self._start_names_workspace_load)
        return self.names_placeholder

    def _start_names_workspace_load(self) -> None:
        self._names_init_scheduled = False
        if self._is_shutting_down or self._close_pending:
            return
        if not self._startup_maintenance_complete:
            if self._can_update_widget(getattr(self, "names_placeholder_detail", None)):
                self.names_placeholder_detail.setText("Preparing local workspace before opening saved names…")
            self._start_startup_maintenance()
            return
        if self.names_pane is not None and self.face_service_global is not None:
            return
        if self._thread_is_running(self._names_init_thread):
            return

        model_root = str(self.settings_registry.get(self.settings_store, "faces/model_root", "") or "").strip()
        configured_detector = str(
            self.settings_registry.get(self.settings_store, "faces/default_detector/human") or ""
        ).strip()
        configured_embedder = str(
            self.settings_registry.get(self.settings_store, "faces/default_embedder/human") or ""
        ).strip()
        detector_score = float(
            self.settings_registry.get(self.settings_store, "faces/detector_score_threshold/human")
        )
        max_detections = max(
            1,
            int(self.settings_registry.get(self.settings_store, "faces/max_detections/human", 50)),
        )
        cache_dir = Path(self.settings.cache_dir)
        performance_profile = self.performance_profile
        execution_policy = self.execution_policy
        runtime_service = self.runtime_service
        source_admission_policy = self._source_admission_policy()
        if self._can_update_widget(getattr(self, "names_placeholder_detail", None)):
            self.names_placeholder_detail.setText("Opening the saved global face-label database…")
        if self._can_update_widget(getattr(self, "names_placeholder_button", None)):
            self.names_placeholder_button.setEnabled(False)

        def _run(progress, cancel_check):
            progress(-1, "Opening saved face labels…")
            face_search = _face_search_api()
            mode = "human"
            detector, embedder = ("scrfd_500m_kps", "mobilefacenet_arcface") if performance_profile.name == SMALL_MACHINE_PROFILE else face_search.resolve_ready_face_pipeline_ids(
                model_root,
                mode,
                configured_detector or face_search.DEFAULT_HUMAN_FACE_DETECTOR_ID,
                configured_embedder or face_search.DEFAULT_HUMAN_FACE_EMBEDDER_ID,
                saved_cache_dir=cache_dir,
            )
            raise_if_cancelled(cancel_check)
            if detector == face_search.BUILTIN_HUMAN_DETECTOR_ID and embedder == face_search.BUILTIN_HUMAN_EMBEDDER_ID:
                db_path = cache_dir / "face_search_index.db"
            else:
                db_path = cache_dir / f"face_search_human_{detector}__{embedder}.db"
            service = face_search.FaceIndexService(
                mode=mode,
                execution_policy=execution_policy,
                runtime_service=runtime_service,
                model_root=model_root,
                detector_id=detector,
                embedder_id=embedder,
                detector_score_threshold=detector_score,
                detector_max_detections=max_detections,
                performance_profile=performance_profile,
                db_path=db_path,
                store_names_locally=True,
                discovery_service=ImageDiscoveryService(admission_policy=source_admission_policy),
            )
            raise_if_cancelled(cancel_check)
            return NamesWorkspacePayload(
                service=service,
                service_key=("global", mode, detector, embedder),
            )

        job = AsyncJob(_run)
        self._names_init_job = job
        job.progress.connect(
            lambda _value, text: self.names_placeholder_detail.setText(str(text))
            if self._can_update_widget(getattr(self, "names_placeholder_detail", None))
            else None
        )

        def _finish(status: str, error: str = "") -> None:
            if self._names_init_job_id is not None:
                self.job_manager.finish(self._names_init_job_id, status=status, error=error)
            self._names_init_job_id = None

        def _completed(payload) -> None:
            if self._is_shutting_down or not isinstance(payload, NamesWorkspacePayload):
                _finish("cancelled")
                return
            self._face_service_cache[payload.service_key] = payload.service
            self.face_services_global = {"human": payload.service}
            self.face_service_global = payload.service
            if self.names_pane is None:
                self._build_names_workspace_widget()
            else:
                self.names_pane.refresh_names()
            self.people_workflow.invalidate_saved_counts()
            _finish("finished")
            if self._pending_photo_face_tool_requests:
                report = self._startup_readiness_report
                if report is not None:
                    self._finish_pending_photo_face_tool_requests(
                        error="" if report.face_ready else report.face_message
                    )
                elif self._startup_readiness_error:
                    self._finish_pending_photo_face_tool_requests(error=self._startup_readiness_error)
                elif self._startup_readiness_job is None:
                    self._begin_startup_readiness_check()

        def _failed(message: str) -> None:
            text = str(message or "").strip()
            _finish("cancelled" if text.casefold() == "cancelled" else "failed", text)
            if self._pending_photo_face_tool_requests and self._faces_init_job is None:
                self._finish_pending_photo_face_tool_requests(
                    error=text or "Face tools could not be prepared."
                )
            if self._can_update_widget(getattr(self, "names_placeholder_detail", None)):
                self.names_placeholder_detail.setText(f"Saved people could not open: {text}")
                self.names_placeholder_button.setText("Retry People")
                self.names_placeholder_button.setEnabled(True)

        def _cancelled() -> None:
            _finish("cancelled")
            if self._pending_photo_face_tool_requests and self._faces_init_job is None:
                self._finish_pending_photo_face_tool_requests(error="Face tools loading was cancelled.")
            if self._can_update_widget(getattr(self, "names_placeholder_detail", None)):
                self.names_placeholder_detail.setText("Saved people loading was cancelled.")
                self.names_placeholder_button.setEnabled(True)

        job.completed.connect(_completed)
        job.failed.connect(_failed)
        job.cancelled.connect(_cancelled)
        thread_holder: dict[str, object | None] = {"thread": None}

        def _cleanup() -> None:
            thread = thread_holder["thread"]
            self._release_async_refs(job, thread)
            if self._names_init_thread is thread:
                self._names_init_thread = None
            if self._names_init_job is job:
                self._names_init_job = None

        def _launch(_use_cpu_fallback: bool = False) -> None:
            thread = start_job_in_thread(job)
            thread_holder["thread"] = thread
            self._names_init_thread = thread
            self._retain_async_refs(job, thread)
            thread.finished.connect(_cleanup, Qt.ConnectionType.QueuedConnection)

        self._names_init_job_id = self._submit_app_async_job(
            job,
            JobSpec(
                "Opening saved people",
                origin="People",
                io_bound=True,
                data_home_write=True,
                model_cache_read=True,
            ),
            _launch,
        )
        job.cancelled.connect(lambda: _cleanup() if thread_holder["thread"] is None else None)

    def _start_faces_workspace_load(
        self,
        expected_generation: int | None = None,
        *,
        reload_existing: bool = False,
    ) -> None:
        self._faces_init_scheduled = False
        if expected_generation is not None and expected_generation != self._faces_init_generation:
            return
        if (
            (self.faces_pane is not None and not reload_existing)
            or self._is_shutting_down
            or self._unsupported_resolution_active
            or (self._active_workspace != "faces" and not self._pending_photo_face_tool_requests and not reload_existing)
        ):
            return
        if not self._startup_maintenance_complete:
            if self._can_update_widget(getattr(self, "faces_placeholder_detail", None)):
                self.faces_placeholder_detail.setText("Preparing the local People workspace…")
            self._start_startup_maintenance()
            return
        if self._faces_init_job is not None:
            return

        load_generation = self._faces_init_generation

        model_root = str(self.settings_registry.get(self.settings_store, "faces/model_root", "") or "").strip()
        configured_detector = str(
            self.settings_registry.get(self.settings_store, "faces/default_detector/human") or ""
        ).strip()
        configured_embedder = str(
            self.settings_registry.get(self.settings_store, "faces/default_embedder/human") or ""
        ).strip()
        detector_score = float(
            self.settings_registry.get(self.settings_store, "faces/detector_score_threshold/human")
        )
        max_detections = max(
            1,
            int(self.settings_registry.get(self.settings_store, "faces/max_detections/human", 50)),
        )
        # Runtime probing can import CUDA providers and take seconds on some
        # hosts.  The People shell only opens local databases; model-dependent
        # Detect/Find actions stay disabled until the separate readiness Job
        # has completed its authoritative runtime probe.
        execution_policy = self.execution_policy
        runtime_service = self.runtime_service
        reset_face_session = bool(self._faces_session_reset_pending)
        cache_dir = Path(self.settings.cache_dir)
        performance_profile = self.performance_profile
        source_admission_policy = self._source_admission_policy()
        if getattr(self, "faces_placeholder_detail", None) is not None:
            self.faces_placeholder_detail.setText("Checking runtime and opening the saved face library…")
        if getattr(self, "faces_placeholder_button", None) is not None:
            self.faces_placeholder_button.setEnabled(False)

        def _run(progress, cancel_check):
            progress(-1, "Opening face databases…")
            face_search = _face_search_api()
            mode = "human"
            detector, embedder = ("scrfd_500m_kps", "mobilefacenet_arcface") if performance_profile.name == SMALL_MACHINE_PROFILE else face_search.resolve_ready_face_pipeline_ids(
                model_root,
                mode,
                configured_detector or face_search.DEFAULT_HUMAN_FACE_DETECTOR_ID,
                configured_embedder or face_search.DEFAULT_HUMAN_FACE_EMBEDDER_ID,
                saved_cache_dir=cache_dir,
            )
            if reset_face_session:
                for path in cache_dir.glob("face_search*_session*.db*"):
                    raise_if_cancelled(cancel_check)
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        continue

            def _db_path(scope: str) -> Path:
                if detector == face_search.BUILTIN_HUMAN_DETECTOR_ID and embedder == face_search.BUILTIN_HUMAN_EMBEDDER_ID:
                    return cache_dir / ("face_search_session.db" if scope == "session" else "face_search_index.db")
                suffix = "_session" if scope == "session" else ""
                slug = f"{detector}__{embedder}"
                return cache_dir / f"face_search_human_{slug}{suffix}.db"

            service_cache: dict[tuple[str, str, str, str], object] = {}
            services: dict[str, object] = {}
            for scope in ("global", "session"):
                raise_if_cancelled(cancel_check)
                service = face_search.FaceIndexService(
                    mode=mode,
                    execution_policy=execution_policy,
                    runtime_service=runtime_service,
                    model_root=model_root,
                    detector_id=detector,
                    embedder_id=embedder,
                    detector_score_threshold=detector_score,
                    detector_max_detections=max_detections,
                    performance_profile=performance_profile,
                    db_path=_db_path(scope),
                    store_names_locally=True,
                    discovery_service=ImageDiscoveryService(admission_policy=source_admission_policy),
                )
                service_cache[(scope, mode, detector, embedder)] = service
                services[scope] = service
            return FacesWorkspacePayload(
                service_cache=service_cache,
                services_global={mode: services["global"]},
                services_session={mode: services["session"]},
            )

        job = AsyncJob(_run)
        self._faces_init_job = job
        job.progress.connect(
            lambda _value, text: self.faces_placeholder_detail.setText(str(text))
            if self._can_update_widget(getattr(self, "faces_placeholder_detail", None))
            else None
        )

        def _finish(status: str, error: str = "") -> None:
            if self._faces_init_job_id is not None:
                self.job_manager.finish(self._faces_init_job_id, status=status, error=error)
            self._faces_init_job_id = None

        def _completed(payload) -> None:
            if (
                self._is_shutting_down
                or self._unsupported_resolution_active
                or load_generation != self._faces_init_generation
                or (
                    self._active_workspace != "faces"
                    and not self._pending_photo_face_tool_requests
                    and not reload_existing
                )
                or not isinstance(payload, FacesWorkspacePayload)
            ):
                _finish("cancelled")
                self._finish_pending_photo_face_tool_requests(error="Face tools were cancelled before they were ready.")
                return
            self._face_service_cache = dict(payload.service_cache)
            self.face_services_global = dict(payload.services_global)
            self.face_services_session = dict(payload.services_session)
            self.face_service_global = self.face_services_global["human"]
            self.face_service_session = self.face_services_session["human"]
            self._faces_session_reset_pending = False
            if self._active_workspace == "faces" and self.faces_pane is None:
                self._build_faces_workspace_widget()
            elif self.faces_pane is not None:
                self.faces_pane.setEnabled(True)
                self.faces_pane.face_service_global = self.face_service_global
                self.faces_pane.face_service_session = self.face_service_session
                self.faces_pane.set_face_services(
                    face_services_global=self.face_services_global,
                    face_services_session=self.face_services_session,
                    refresh=False,
                )
                self.faces_pane.set_face_service_provider(self._face_service_for_pipeline)
                self.faces_pane.configure_face_pipeline_options(
                    self._face_model_root(),
                    self._preferred_face_pipeline_defaults(),
                    refresh=False,
                )
                self.faces_pane.set_active_face_mode("human", refresh=True)
                if self.names_pane is not None:
                    self.names_pane.refresh_names()
            _finish("finished")
            self.footer_bar.set_status("Face tools are ready.")
            self._set_activity("Ready")
            self._finish_pending_photo_face_tool_requests()

        def _failed(message: str) -> None:
            text = str(message or "").strip()
            _finish("cancelled" if text.casefold() == "cancelled" else "failed", text)
            self._finish_pending_photo_face_tool_requests(error=text or "Face tools could not be prepared.")
            if self._can_update_widget(getattr(self, "faces_placeholder_detail", None)):
                self.faces_placeholder_detail.setText(f"People tools could not open: {text}")
                self.faces_placeholder_button.setText("Retry People")
                self.faces_placeholder_button.setEnabled(True)
            if reload_existing and self._can_update_widget(self.faces_pane):
                self.faces_pane.setEnabled(True)
                self.footer_bar.set_status(f"People settings reload failed: {text}")

        def _cancelled() -> None:
            _finish("cancelled")
            self._finish_pending_photo_face_tool_requests(error="Face tools loading was cancelled.")
            if self._can_update_widget(getattr(self, "faces_placeholder_detail", None)):
                self.faces_placeholder_detail.setText("People tools loading was cancelled.")
                self.faces_placeholder_button.setEnabled(True)
            if reload_existing and self._can_update_widget(self.faces_pane):
                self.faces_pane.setEnabled(True)
                self.footer_bar.set_status("People settings reload cancelled; previous services remain active.")

        job.completed.connect(_completed)
        job.failed.connect(_failed)
        job.cancelled.connect(_cancelled)
        thread_holder: dict[str, object | None] = {"thread": None}

        def _cleanup() -> None:
            thread = thread_holder["thread"]
            self._release_async_refs(job, thread)
            if self._faces_init_thread is thread:
                self._faces_init_thread = None
            if self._faces_init_job is job:
                self._faces_init_job = None
            if self._faces_reload_pending and self.faces_pane is not None and not self._is_shutting_down:
                self._faces_reload_pending = False
                QTimer.singleShot(0, lambda: self._start_faces_workspace_load(reload_existing=True))
                return
            if (
                self._active_workspace == "faces"
                and self.faces_pane is None
                and not self._is_shutting_down
                and not self._unsupported_resolution_active
            ):
                self._ensure_faces_workspace()

        def _launch(_use_cpu_fallback: bool = False) -> None:
            thread = start_job_in_thread(job)
            thread_holder["thread"] = thread
            self._faces_init_thread = thread
            self._retain_async_refs(job, thread)
            thread.finished.connect(_cleanup, Qt.ConnectionType.QueuedConnection)

        self._faces_init_job_id = self._submit_app_async_job(
            job,
            JobSpec(
                "Reloading People tools" if reload_existing else "Opening People tools",
                origin="People",
                io_bound=True,
                data_home_write=True,
                model_cache_read=True,
            ),
            _launch,
        )
        job.cancelled.connect(lambda: _cleanup() if thread_holder["thread"] is None else None)

    def _build_faces_workspace_widget(self) -> None:
        if self.faces_pane is not None or self._is_shutting_down or self._unsupported_resolution_active:
            return

        from ui.search_pane import SearchPane
        pane = SearchPane(
            self.workspace_stack,
            face_service_global=self.face_service_global,
            face_service_session=self.face_service_session,
            face_services_global=self.face_services_global,
            face_services_session=self.face_services_session,
            enabled_tabs=["All Faces", "Folder Review", "Face Search", "Identities"],
            saved_search_service=self.saved_search_service,
            supported_face_modes=["human"],
            initial_people_section=self._pending_people_section,
        )
        pane.set_face_service_provider(self._face_service_for_pipeline)
        pane.people_scan_requested = self.people_workflow.request_scan
        maintenance = pane.face_identity_management_body.layout()
        reconnect_button = QPushButton("Reconnect saved library…")
        reconnect_button.clicked.connect(self.people_workflow._choose_saved_library)
        maintenance.insertWidget(0, reconnect_button)
        storage_button = QPushButton("Storage and backup…")
        storage_button.clicked.connect(lambda: self.open_settings_dialog("Storage"))
        maintenance.insertWidget(1, storage_button)
        pane.task_navigation.hide()
        pane.current_directory_provider = lambda: self._available_photo_scope().primary_root
        pane.current_scope_roots_provider = lambda: self._available_photo_scope().roots
        pane.clustering_filter_state_provider = self._current_clustering_filter_state
        pane.use_onnx_provider = lambda: bool(self.clustering_pane.onnx_checkbox.isChecked())
        pane.configure_jobs(self.job_manager, self.work_coordinator)
        pane.results_gallery.configure_jobs(self.job_manager, self.work_coordinator, origin="People")
        pane.results_gallery.metadata_service = self.photo_metadata_service
        pane.results_gallery.image_tag_service = self.image_tag_service
        pane.configure_face_pipeline_options(
            self._face_model_root(),
            self._preferred_face_pipeline_defaults(),
            refresh=False,
        )
        pane.set_active_face_mode("human", refresh=False)
        report = self._startup_readiness_report
        pane.set_startup_readiness(
            bool(report is not None and report.face_ready),
            report.face_message if report is not None else "Checking CUDA and downloaded face models…",
        )
        pane.set_read_only_mode(self._read_only_mode())
        if self._available_photo_scope().primary_root:
            pane.face_folder_path.setText(self._available_photo_scope().primary_root)
        pane.setMinimumWidth(self._layout_widths()["faces"])
        pane.apply_workspace_state(self._people_workspace_state)
        self.faces_pane = pane
        self.faces_pane.set_people_workspace_active(self._active_workspace == "faces")
        self._connect_faces_signals(pane)
        self._apply_workspace_preferences()
        self._apply_safety_state()

        placeholder = self.faces_placeholder
        placeholder_index = self.workspace_stack.indexOf(placeholder) if placeholder is not None else -1
        if placeholder_index >= 0:
            self.workspace_stack.insertWidget(placeholder_index, pane)
            self.workspace_stack.removeWidget(placeholder)
            placeholder.deleteLater()
            self.faces_placeholder = None
        else:
            self.workspace_stack.addWidget(pane)
        if self._active_workspace == "faces":
            self.workspace_stack.setCurrentWidget(pane)
            self._apply_people_section()
        pane.reflow_for_text_scale()
        if self._faces_focus_search_pending:
            self._faces_focus_search_pending = False
            target = getattr(pane, "face_identity_search", None) or getattr(pane, "face_query_path", None)
            if target is not None:
                target.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def _build_names_workspace_widget(self) -> None:
        if self.names_pane is not None or self._is_shutting_down:
            return

        from ui.names_pane import NamesPane

        pane = NamesPane(
            lambda: self.face_service_global,
            self.workspace_stack,
            job_manager=self.job_manager,
            work_coordinator=self.work_coordinator,
            active_scope_provider=self._available_photo_scope,
        )
        pane.gallery.configure_jobs(self.job_manager, self.work_coordinator, origin="People")
        pane.gallery.metadata_service = self.photo_metadata_service
        pane.gallery.image_tag_service = self.image_tag_service
        pane.set_read_only_mode(self._read_only_mode())
        pane.setMinimumWidth(self._layout_widths()["faces"])
        self.names_pane = pane
        pane.manage_person_requested.connect(self._manage_saved_person)
        pane.write_face_names_requested = self.people_workflow.write_names_to_photos
        pane.face_labels_changed.connect(self._on_names_face_labels_changed)
        pane.open_in_gallery_requested.connect(self._open_named_photos_in_gallery)
        pane.open_similar_faces_in_gallery_requested.connect(self._open_names_similar_faces_in_gallery)
        if self.faces_pane is not None:
            self.faces_pane.face_labels_changed.connect(pane.refresh_names)
        self._apply_workspace_preferences()

        placeholder = self.names_placeholder
        placeholder_index = self.workspace_stack.indexOf(placeholder) if placeholder is not None else -1
        if placeholder_index >= 0:
            self.workspace_stack.insertWidget(placeholder_index, pane)
            self.workspace_stack.removeWidget(placeholder)
            placeholder.deleteLater()
            self.names_placeholder = None
        else:
            self.workspace_stack.addWidget(pane)
        if self._active_workspace == "names":
            self.workspace_stack.setCurrentWidget(pane)
            pane.refresh_names()

    def _on_names_face_labels_changed(self) -> None:
        """Invalidate Faces after an exact Names label edit.

        The visible People task updates now; inactive tasks stay lazy rather
        than each opening a full review and album query for the same change.
        """

        self.people_workflow.invalidate_saved_counts()
        if self.faces_pane is not None:
            self.faces_pane._invalidate_face_data(reason="labels changed in Names")

    def _on_main_gallery_face_labels_changed(self, image_path: str) -> None:
        """Refresh durable-name views after a Photos inspector face edit."""

        path = str(image_path or "")
        if path:
            self.photo_gallery.metadata_changed.emit([path])
            self.gallery_pane.metadata_changed.emit([path])
            self.footer_bar.set_status(f"Saved face edits for {Path(path).name}.")
        if self.names_pane is not None:
            self.names_pane.refresh_names()
        self._on_names_face_labels_changed()

    def _photo_gallery_context_for_path(self, path: str) -> dict[str, object]:
        """Combine normal photo context with the active route's face context."""

        context = self._gallery_context_for_path(str(path))
        route = self._photo_set_route
        if route is not None:
            route_context = route.context_by_path.get(str(path))
            if isinstance(route_context, dict):
                context.update(route_context)
            context["photo_set_route"] = {
                "source": route.source,
                "title": route.title,
            }
        return context

    def _connect_faces_signals(self, pane) -> None:
        pane.open_in_gallery_requested.connect(self._open_face_results_in_main_gallery)
        pane.append_to_gallery_requested.connect(self._append_face_results_to_main_gallery)
        pane.saved_clustering_filter_requested.connect(self._run_saved_clustering_filter)
        pane.open_face_model_settings_requested.connect(self._open_face_model_settings_for_pending_detect)
        pane.face_labels_changed.connect(self.people_workflow.invalidate_saved_counts)
        pane.manage_person_requested.connect(self._manage_saved_person)
        pane.face_pipeline_controls_requested.connect(self._show_face_pipeline_controls)
        pane.face_pipeline_applied.connect(self._on_face_pipeline_applied)
        pane.install_face_model_requested.connect(self._request_face_model_download)
        pane.source_folder_changed.connect(self._set_shared_source_folder)
        if self.names_pane is not None:
            pane.face_labels_changed.connect(self.names_pane.refresh_names)
        pane.recent_folder_remove_requested.connect(self._remove_recent_folder)
        pane.recent_folders_clear_requested.connect(self._clear_recent_folders)
        pane.people_section_changed.connect(self._sync_people_section_from_pane)
        pane.set_recent_directories(self.recent_folder_history.paths())
        self._apply_pending_photo_face_review(pane)

    def _sync_people_section_from_pane(self, section: str) -> None:
        """Reflect nested People navigation without replaying its action."""

        route = str(section or "").strip().lower()
        if route not in {"all_faces", "unnamed", "detect", "review_name", "find", "identities"}:
            return
        self._pending_people_section = route
        self._workspace_sections["people"] = route
        if self._workspace_group(self._active_workspace) != "people":
            return
        self._configure_workspace_subnav()

    def _open_face_model_settings_for_pending_detect(self, model_action: str = "") -> None:
        """Open face setup and discard a blocked Detect intent if setup was cancelled unchanged."""

        accepted_or_changed = (self.open_settings_dialog("Face Models", model_action=model_action)
                               if model_action else self.open_settings_dialog("Face Models"))
        if self.faces_pane is not None:
            self.faces_pane.finish_face_model_settings(allow_resume=accepted_or_changed)

    def _show_face_pipeline_controls(self) -> None:
        self.set_active_workspace("faces")
        pane = self._ensure_faces_workspace()
        pane.open_face_pipeline_dialog()
        self.footer_bar.set_status("Face pipeline editor opened.")

    def _set_shared_source_folder(self, directory: str) -> None:
        directory = str(directory or "").strip()
        if directory:
            self.source_pane.set_selected_directory(directory, activate_scope=False)
            self.source_pane.set_active_roots([directory])

    def _refresh_recent_folder_menus(self) -> None:
        paths = self.recent_folder_history.paths()
        self.source_pane.set_recent_directories(paths)
        if self.faces_pane is not None:
            self.faces_pane.set_recent_directories(paths)

    def _remove_recent_folder(self, directory: str) -> None:
        if self.recent_folder_history.remove(directory):
            self._refresh_recent_folder_menus()

    def _clear_recent_folders(self) -> None:
        if self.recent_folder_history.clear():
            self._refresh_recent_folder_menus()

    def _build_toolbar(self) -> QWidget:
        bar = QWidget(self)
        bar.setObjectName("applicationHeader")
        bar.setAccessibleName("Application header")
        row = QHBoxLayout(bar)
        row.setContentsMargins(8, 5, 8, 5)
        row.setSpacing(8)

        self.feature_label = QLabel(PRODUCTION_DISPLAY_NAME)
        self.feature_label.setProperty("role", "section")
        self.feature_label.setAccessibleName("ClusterLens")
        self.library_workspace_button = QPushButton("Library")
        self.library_workspace_button.setCheckable(True)
        self.library_workspace_button.setProperty("nav", True)
        self.library_workspace_button.setAccessibleName("Open Library workspace")
        self.library_workspace_button.setToolTip("Browse the timeline, all photos, search, and saved albums.")
        apply_icon(self.library_workspace_button, "folder")
        self.library_workspace_button.clicked.connect(lambda: self.set_active_workspace("library"))
        self.organize_workspace_button = QPushButton("Organize")
        self.organize_workspace_button.setCheckable(True)
        self.organize_workspace_button.setProperty("nav", True)
        self.organize_workspace_button.setAccessibleName("Open Organize workspace")
        self.organize_workspace_button.setToolTip("Organize photos, tags, and generated cluster context.")
        apply_icon(self.organize_workspace_button, "scan")
        self.organize_workspace_button.clicked.connect(lambda: self.set_active_workspace("organize"))
        self.people_workspace_button = QPushButton("People")
        self.people_workspace_button.setCheckable(True)
        self.people_workspace_button.setProperty("nav", True)
        self.people_workspace_button.setAccessibleName("Open People workspace")
        self.people_workspace_button.setToolTip("Browse named people, review unnamed faces, and find a face.")
        apply_icon(self.people_workspace_button, "faces")
        self.people_workspace_button.clicked.connect(lambda: self.set_active_workspace("people"))
        self.tools_workspace_button = QPushButton("Tools")
        self.tools_workspace_button.setCheckable(True)
        self.tools_workspace_button.setProperty("nav", True)
        self.tools_workspace_button.setAccessibleName("Open Tools workspace")
        self.tools_workspace_button.setToolTip("Review duplicates, batch rename or edit metadata, and open recovery controls.")
        apply_icon(self.tools_workspace_button, "settings")
        self.tools_workspace_button.clicked.connect(lambda: self.set_active_workspace("tools"))
        # Stable attribute aliases keep integrations using the old route
        # names functional while only the four user-facing destinations are
        # exposed in the header.
        self.clustering_workspace_button = self.organize_workspace_button
        self.faces_workspace_button = self.people_workspace_button
        self.names_workspace_button = self.people_workspace_button
        self.tags_workspace_button = self.organize_workspace_button
        self.current_folder_label = QLabel("No folder selected")
        self.current_folder_label.setAccessibleName("Current folder")
        self.current_folder_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.activity_label = self.current_folder_label

        self.mode_selector = QComboBox(self)
        self.mode_selector.addItem("Basic", "basic")
        self.mode_selector.addItem("Advanced", "advanced")
        self.mode_selector.setAccessibleName("Workspace mode")
        self.mode_selector.currentIndexChanged.connect(self._on_mode_selector_changed)
        self.mode_selector.hide()
        self.organize_options_button = QPushButton("Options", self)
        self.organize_options_button.setAccessibleName("Organize task options")
        self.organize_options_button.clicked.connect(self._toggle_organize_options)

        self.source_toggle = QPushButton("Folders")
        self.source_toggle.setCheckable(True)
        self.source_toggle.setChecked(True)
        self.source_toggle.setProperty("paneToggle", True)
        self.source_toggle.toggled.connect(lambda checked: self._set_pane_visible("source", checked))
        self.controls_toggle = QPushButton("Controls")
        self.controls_toggle.setCheckable(True)
        self.controls_toggle.setChecked(True)
        self.controls_toggle.setProperty("paneToggle", True)
        self.controls_toggle.toggled.connect(lambda checked: self._set_pane_visible("controls", checked))
        self.details_toggle = QPushButton("Compare")
        self.details_toggle.setCheckable(True)
        self.details_toggle.setChecked(True)
        self.details_toggle.setProperty("paneToggle", True)
        self.details_toggle.toggled.connect(lambda checked: self._set_pane_visible("details", checked))
        self.view_menu = QMenu("View", self)
        self.source_view_action = self.view_menu.addAction("Show folders")
        self.source_view_action.setCheckable(True)
        self.source_view_action.setChecked(True)
        self.source_view_action.toggled.connect(lambda checked: self._set_pane_visible("source", checked))
        self.view_button = QToolButton(self)
        self.view_button.setText("View")
        self.view_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.view_button.setMenu(self.view_menu)
        self.view_button.setAccessibleName("Open view options")
        self.view_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        apply_icon(self.view_button, "reveal")

        self.basic_mode_button = QPushButton("Basic")
        self.basic_mode_button.setCheckable(True)
        self.basic_mode_button.clicked.connect(lambda: self.set_active_workspace_mode("basic"))
        self.advanced_mode_button = QPushButton("Advanced")
        self.advanced_mode_button.setCheckable(True)
        self.advanced_mode_button.clicked.connect(lambda: self.set_active_workspace_mode("advanced"))
        self.runtime_badge = RuntimeBadge(self)
        self.health_badge = QLabel("Health: checking")
        self.health_badge.hide()
        self.jobs_widget = JobIndicatorWidget(self.job_manager, self)
        self.settings_button = QPushButton("Settings")
        self.settings_button.setAccessibleName("Open Settings")
        self.settings_button.setToolTip("Open Settings (Ctrl+,)")
        apply_icon(self.settings_button, "settings")
        self.settings_button.clicked.connect(self.open_settings_dialog)

        row.addWidget(self.feature_label)
        row.addWidget(self.library_workspace_button)
        row.addWidget(self.organize_workspace_button)
        row.addWidget(self.people_workspace_button)
        row.addWidget(self.tools_workspace_button)
        row.addStretch(1)
        row.addWidget(self.view_button)
        row.addWidget(self.jobs_widget)
        row.addWidget(self.runtime_badge)
        row.addWidget(self.settings_button)
        for legacy_widget in (
            self.source_toggle,
            self.controls_toggle,
            self.details_toggle,
            self.basic_mode_button,
            self.advanced_mode_button,
        ):
            legacy_widget.hide()
        self.current_folder_label.hide()
        QWidget.setTabOrder(self.library_workspace_button, self.organize_workspace_button)
        QWidget.setTabOrder(self.organize_workspace_button, self.people_workspace_button)
        QWidget.setTabOrder(self.people_workspace_button, self.tools_workspace_button)
        QWidget.setTabOrder(self.tools_workspace_button, self.view_button)
        QWidget.setTabOrder(self.view_button, self.jobs_widget.jobs_btn)
        QWidget.setTabOrder(self.jobs_widget.jobs_btn, self.runtime_badge)
        QWidget.setTabOrder(self.runtime_badge, self.settings_button)
        return bar

    def _on_mode_selector_changed(self, _index: int) -> None:
        mode = str(self.mode_selector.currentData() or "basic")
        self.set_active_workspace_mode(mode)

    def _connect_signals(self) -> None:
        if self.theme_manager is not None:
            self.theme_manager.text_scale_changed.connect(self._queue_text_scale_reflow)
            self.theme_manager.theme_changed.connect(lambda _theme: self._update_workflow_readiness_notice())
        self.source_pane.scope_changed.connect(self._on_active_scope_changed)
        self.photo_discovery_batch.connect(self._append_discovered_photos)
        self.library_pane.search_submitted.connect(self._reflect_library_search)
        self.library_pane.manage_folders_requested.connect(self._edit_active_roots)
        self.library_pane.folder_refresh_requested.connect(lambda: self._load_gallery_scope(self.source_pane.active_scope))
        self.source_pane.data_home_requested.connect(lambda: self.open_settings_dialog("Storage"))
        self.source_pane.recent_folder_remove_requested.connect(self._remove_recent_folder)
        self.source_pane.recent_folders_clear_requested.connect(self._clear_recent_folders)
        self.source_pane.run_requested.connect(self.run_clustering)
        self.source_pane.cancel_requested.connect(self.cancel_clustering)
        self.source_pane.close_edit_requested.connect(self._request_close_source_pane)
        self.source_pane.draft_applied.connect(self._close_applied_source_pane)
        # Compatibility for older shortcut/action integrations that ask the
        # pane to hide directly. The visible Close control uses the staged
        # Apply/Discard review signal above.
        self.source_pane.hide_requested.connect(self._hide_source_pane)
        self.clustering_pane.run_requested.connect(self.run_clustering)
        self.clustering_pane.state_changed.connect(self._on_clustering_options_changed)
        for checkbox in self.clustering_pane.embedding_checkboxes.values():
            checkbox.clicked.connect(self._on_clustering_options_changed)
        self.clustering_pane.cancel_requested.connect(self.cancel_clustering)
        self.clustering_pane.hide_requested.connect(lambda: self._set_pane_visible("controls", False))
        self.cluster_pane.cluster_selected.connect(self.update_gallery)
        self.cluster_pane.recluster_requested.connect(self.recluster_selected_cluster)
        self.cluster_pane.open_in_gallery_requested.connect(self._open_selected_cluster_in_gallery)
        self.cluster_pane.hide_requested.connect(lambda: self._set_pane_visible("details", False))
        self.cluster_pane.selection_target_changed.connect(self._on_cluster_selection_target_changed)
        self.gallery_pane.first_paint_ready.connect(self._on_gallery_first_paint)
        self.gallery_pane.image_selected.connect(self._on_image_selected)
        self.gallery_pane.empty_select_folder_requested.connect(self._focus_folder_picker)
        self.gallery_pane.empty_run_requested.connect(self.run_clustering)
        self.runtime_badge.clicked.connect(self._open_runtime_status_details)
        self.gallery_pane.paths_removed.connect(self._on_gallery_paths_removed)
        self.gallery_pane.paths_renamed.connect(self._on_gallery_paths_renamed)
        self.gallery_pane.metadata_changed.connect(self._on_gallery_metadata_changed)
        self.photo_gallery.organize_requested.connect(self.run_gallery_organize)
        self.photo_gallery.cancel_grouping_button.clicked.connect(self.cancel_clustering)
        self.photo_gallery.describe_group_requested.connect(self._show_group_description_editor)
        self.photo_gallery.group_selection_changed.connect(self._on_pending_organize_selection_changed)
        self.photo_gallery.analyze_requested.connect(self._analyze_photo_set_in_clustering)
        self.photo_gallery.review_faces_requested.connect(self._review_photo_set_in_faces)
        self.photo_gallery.return_to_folder_requested.connect(self._return_to_folder_photo_gallery)
        self.photo_gallery.return_to_source_requested.connect(self._return_to_photo_set_source)
        self.photo_gallery.paths_removed.connect(self._on_gallery_paths_removed)
        self.photo_gallery.paths_renamed.connect(self._on_gallery_paths_renamed)
        self.photo_gallery.metadata_changed.connect(self._on_gallery_metadata_changed)
        self.tags_pane.run_tag_filter_requested.connect(self._run_tag_filter_from_tags_workspace)
        self.tags_pane.generate_suggestions_requested.connect(self.generate_cluster_tag_suggestions)
        self.tags_pane.apply_suggestions_requested.connect(self.apply_cluster_tag_suggestions)
        self.tags_pane.metadata_changed.connect(self._on_gallery_metadata_changed)
        self.tags_pane.open_in_gallery_requested.connect(self._open_tagged_photos_in_gallery)
        self.library_pane.metadata_changed.connect(self._on_gallery_metadata_changed)
        self.library_pane.paths_removed.connect(self._on_gallery_paths_removed)
        self.library_pane.paths_renamed.connect(self._on_gallery_paths_renamed)
        self.library_pane.open_in_gallery_requested.connect(self._open_library_photos_in_gallery)
        self.library_pane.settings_requested.connect(self.open_settings_dialog)
        self.library_pane.duplicate_results_requested.connect(self._open_duplicate_results)
        self.library_pane.recovery_requested.connect(lambda operation_id: self.open_settings_dialog("Safety & Recovery", operation_id=operation_id))
        for gallery in (self.gallery_pane, self.photo_gallery, self.library_pane.gallery, self.library_pane.timeline_gallery, self.tags_pane.gallery):
            gallery.recoverable_operation_completed.connect(self._offer_operation_recovery)
        self.library_pane.roots_changed.connect(self.source_pane.set_library_root_states)
        self.library_pane.root_job_state_changed.connect(self.source_pane.set_library_root_job_state)
        self.library_pane.root_indexed_count_changed.connect(self.source_pane.set_root_indexed_count)
        self.source_pane.register_library_root_requested.connect(self.library_pane.resume_folder_index)
        self.source_pane.refresh_library_root_requested.connect(self.library_pane.refresh_root_path)
        self.source_pane.pause_library_root_requested.connect(self.library_pane.pause_folder_index)
        self.source_pane.remove_library_root_requested.connect(self.library_pane.remove_root_path)
        self.source_pane.add_root_requested.connect(self._add_photo_folder)
        self.source_pane.locate_root_requested.connect(self._locate_missing_photo_folder)
        self.source_pane.set_library_root_enabled_requested.connect(self.library_pane.set_root_path_enabled)
        self.library_pane.refresh_roots()
        self.footer_bar.clear_storage_requested.connect(self._request_runtime_storage_clear)
        self.session_controller.started.connect(self._on_clustering_started)
        self.session_controller.progress.connect(self._on_clustering_progress)
        self.session_controller.completed.connect(self._on_clustering_completed)
        self.session_controller.failed.connect(self._on_clustering_failed)
        self.session_controller.cancelled.connect(self._on_clustering_cancelled)
        self.session_controller.running_changed.connect(self._set_running_state)
        for signal in (self.job_manager.job_added, self.job_manager.job_updated, self.job_manager.job_finished):
            signal.connect(self._update_task_download_progress)
        self.model_download_controller.started.connect(self._on_model_download_started)
        self.model_download_controller.progress.connect(self._on_model_download_progress)
        self.model_download_controller.completed.connect(self._on_model_download_completed)
        self.model_download_controller.failed.connect(self._on_model_download_failed)
        self.model_download_controller.cancelled.connect(self._on_model_download_cancelled)
        self._install_shell_shortcuts()

    def _install_shell_shortcuts(self) -> None:
        self._shell_shortcuts: list[QShortcut] = []
        shortcuts = (
            ("Ctrl+1", lambda: self.set_active_workspace("library")),
            ("Ctrl+2", lambda: self.set_active_workspace("organize")),
            ("Ctrl+3", lambda: self.set_active_workspace("people")),
            ("Ctrl+4", lambda: self.set_active_workspace("tools")),
            ("Ctrl+J", self._open_jobs_dialog),
            ("Ctrl+,", self.open_settings_dialog),
            ("Ctrl+O", self._focus_folder_picker),
            ("Ctrl+F", self._focus_workspace_search),
            ("Ctrl+R", self.run_clustering),
            ("Esc", self.cancel_active_work),
            ("F1", self._show_keyboard_help),
        )
        for sequence, handler in shortcuts:
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(handler)
            self._shell_shortcuts.append(shortcut)

    def _focus_folder_picker(self) -> None:
        self._set_pane_visible("source", True)
        self.source_pane.file_tree.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def _reflect_library_search(self) -> None:
        if self._active_workspace == "library":
            self._workspace_sections["library"] = "search"
            self.settings_store.setValue("workspace/library_section", "search")
            self._configure_workspace_subnav()

    def _focus_workspace_search(self) -> None:
        if self._active_workspace != "library":
            self.set_active_workspace("library")
        self._reflect_library_search()
        self.library_pane.select_surface_section("search")
        self.library_pane.search_field.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def _open_jobs_dialog(self) -> None:
        """Keep the Jobs surface reachable without relying on footer focus."""

        opener = getattr(self.jobs_widget, "_open_jobs_dialog", None)
        if callable(opener):
            opener()

    def _show_keyboard_help(self) -> None:
        infoBox(
            "Keyboard shortcuts",
            "Ctrl+1 Library\nCtrl+2 Organize\nCtrl+3 People\nCtrl+4 Tools\nCtrl+J Jobs\nCtrl+O Choose folder\nCtrl+F Library search\nCtrl+R Organize photos\nEsc Cancel active work\nCtrl+, Settings\nF1 Help",
        )

    def _open_runtime_status_details(self) -> None:
        focus_return = QApplication.focusWidget()
        dialog = ProductionSettingsDialog(
            self.settings_store,
            self.runtime_service,
            describe_rebuildable_caches=self.cache_maintenance_service.describe_rebuildable_caches,
            describe_generated_storage=self._describe_generated_storage,
            clear_rebuildable_caches=self._clear_rebuildable_caches,
            clear_library_catalog=self._clear_library_catalog,
            clear_runtime_temp_files=self._clear_runtime_temp_files,
            clear_face_storage=self._clear_face_storage,
            clear_model_caches=self._clear_model_caches,
            clear_logs=self._clear_logs,
            clear_runtime_reports=self._clear_runtime_reports,
            clear_model_assets=self._clear_model_assets,
            can_clear_rebuildable_caches=lambda: not self._background_runtime_work_active(),
            data_home_manager=self.data_home_manager,
            active_source_roots_provider=lambda: tuple(self.source_pane.active_scope.roots),
            runtime_layout=self.runtime_layout,
            support_metadata_provider=self._support_metadata,
            model_download_controller=self.model_download_controller,
            job_manager=self.job_manager,
            work_coordinator=self.work_coordinator,
            parent=self,
        )
        appearance_snapshot = self._connect_settings_appearance_preview(dialog)
        dialog.runtime_rescanned.connect(self._begin_startup_readiness_check)
        dialog.select_section("Support")
        if dialog.exec() == dialog.DialogCode.Accepted:
            self._apply_settings_values(dialog.values())
        else:
            self._restore_settings_appearance(appearance_snapshot)
        self._refresh_workspace_ui()
        self._restore_focus_after_dialog(focus_return, self.runtime_badge)

    def _preferred_execution_mode(self) -> str:
        if self._small_machine_enabled():
            return "cpu"
        return str(self.settings_registry.get(self.settings_store, "runtime/preferred_mode", self.settings.preferred_execution_mode))

    def _source_admission_policy(self) -> SourceAdmissionPolicy:
        """Snapshot global source filters on the Qt thread before starting work."""

        return SourceAdmissionPolicy.from_settings_store(self.settings_store)

    def _gpu_conflict_policy(self) -> str:
        return str(self.settings_registry.get(self.settings_store, "runtime/gpu_conflict_policy", "ask") or "ask")

    def _show_gpu_conflict_choice(self, job_id: int, label: str) -> None:
        """Offer an asynchronous resource choice without nesting the event loop."""
        menu = QMenu(self)
        menu.setTitle("GPU is busy")
        queue_action = menu.addAction("Queue for GPU")
        cpu_action = menu.addAction("Run on CPU for now")
        cancel_action = menu.addAction("Cancel this job")
        queue_action.setToolTip("Keep this job queued until the active GPU job reaches a safe checkpoint.")
        cpu_action.setToolTip("Run this independent job with the CPU fallback. Jobs will record the fallback.")
        cancel_action.setToolTip("Cancel before this job starts; no work has been performed.")
        queue_action.triggered.connect(lambda: self.work_coordinator.resolve_gpu_conflict(job_id, "queue"))
        cpu_action.triggered.connect(lambda: self.work_coordinator.resolve_gpu_conflict(job_id, "cpu"))
        cancel_action.triggered.connect(lambda: self.work_coordinator.resolve_gpu_conflict(job_id, "cancel"))

        def _discard() -> None:
            if menu in self._gpu_conflict_menus:
                self._gpu_conflict_menus.remove(menu)
            menu.deleteLater()

        menu.aboutToHide.connect(_discard)
        self._gpu_conflict_menus.append(menu)
        self.footer_bar.set_status(f"GPU is busy for {label}. Choose Queue, CPU fallback, or Cancel in Jobs.")
        menu.popup(self.mapToGlobal(self.rect().center()))

    def _small_machine_enabled(self) -> bool:
        return self._preferred_performance_profile() == SMALL_MACHINE_PROFILE

    def _selected_performance_preset(self) -> str:
        if self._small_machine_override:
            return SMALL_MACHINE_PROFILE
        return str(self.settings_registry.get(self.settings_store, "performance/profile", self.settings.default_performance_profile))

    def _read_custom_budgets(self) -> ResourceBudgets:
        if self._selected_performance_preset() != CUSTOM_PROFILE:
            return ResourceBudgets()
        return ResourceBudgets(*(int(self.settings_registry.get(self.settings_store, f"performance/{key}")) for key in CUSTOM_BUDGET_KEYS))

    def _apply_custom_cpu_limit(self) -> None:
        """Limit desktop threads and future workers to CPUs allowed by Linux."""
        requested = self._resource_budgets.cpu_slots
        if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
            return
        if not requested and self._original_cpu_affinity is None:
            return
        try:
            if self._original_cpu_affinity is None:
                self._original_cpu_affinity = os.sched_getaffinity(0)
            original = self._original_cpu_affinity
            cpus = set(sorted(original)[:requested]) if requested else original
            os.sched_setaffinity(0, cpus)
            for task in Path("/proc/self/task").iterdir():
                try:
                    os.sched_setaffinity(int(task.name), cpus)
                except ProcessLookupError:
                    continue
            self._limited_cpu_count = len(os.sched_getaffinity(0)) if requested else None
            if not requested:
                self._original_cpu_affinity = None
        except OSError:
            self._limited_cpu_count = None

    def _scheduled_cpu_capacity(self) -> int:
        budgets = self._resource_budgets
        if budgets.jobs:
            available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
            return min(budgets.cpu_slots, budgets.jobs, available)
        return 1 if self._small_machine_enabled() else 4

    def _preferred_performance_profile(self) -> str:
        preset = self._selected_performance_preset()
        return SMALL_MACHINE_PROFILE if preset == CUSTOM_PROFILE else preset

    def _effective_performance_profile(self):
        base = select_performance_profile(self._preferred_performance_profile(), self.system_resources)
        return apply_performance_overrides(
            base,
            cpu_batch_size=int(self.settings_registry.get(self.settings_store, "performance/batch_size_cpu", base.cpu_batch_size)),
            gpu_batch_size=int(self.settings_registry.get(self.settings_store, "performance/batch_size_gpu", base.gpu_batch_size)),
            embedding_preprocess_workers=int(
                self.settings_registry.get(
                    self.settings_store,
                    "performance/decode_workers",
                    base.embedding_preprocess_workers,
                )
            ),
            thumbnail_workers=int(self.settings_registry.get(self.settings_store, "gallery/thumbnail_workers", base.thumbnail_workers)),
            thumbnail_prefetch_rows=int(
                self.settings_registry.get(self.settings_store, "gallery/prefetch_rows", base.thumbnail_prefetch_rows)
            ),
            vram_headroom_mb=int(
                self.settings_registry.get(self.settings_store, "performance/vram_headroom_mb", base.vram_headroom_mb)
            ),
        )

    def _preferred_workspace(self) -> str:
        saved = str(self.settings_registry.get(self.settings_store, "workspace/default_view", "library") or "").strip().lower()
        # A saved standalone Gallery tab predates the Library-first shell.
        # Migration is intentionally only at startup: explicit old API routes
        # still open Basic Clustering's photo surface.
        if saved in {"gallery", "photos", "photo gallery"}:
            return "library"
        return self._normalize_workspace_id(saved)

    def _load_people_workspace_state(self) -> dict[str, object]:
        raw = self.settings_store.value(PEOPLE_WORKSPACE_STATE_KEY, "")
        if str(raw or "").strip() or isinstance(raw, dict):
            return _decode_people_workspace_state(raw)

        legacy_raw = self.settings_store.value(LEGACY_PEOPLE_WORKSPACE_STATE_KEY, "")
        migrated = _migrate_legacy_people_workspace_state(legacy_raw)
        if not migrated:
            return {}
        try:
            self.settings_store.setValue(
                PEOPLE_WORKSPACE_STATE_KEY,
                json.dumps(migrated, sort_keys=True),
            )
            self.settings_store.remove(LEGACY_PEOPLE_WORKSPACE_STATE_KEY)
            self.settings_store.sync()
        except (AttributeError, OSError, RuntimeError):
            # The migrated in-memory state is still safe to use when settings
            # are temporarily read-only; persistence can be retried at close.
            pass
        return migrated

    def _preferred_faces_ui_mode(self) -> str:
        return self._normalize_ui_mode(str(self.settings_registry.get(self.settings_store, "workspace/faces_mode", "basic")))

    def _preferred_face_mode(self) -> str:
        return "human"

    def _face_model_root(self) -> str:
        return str(self.settings_registry.get(self.settings_store, "faces/model_root", "") or "").strip()

    def _preferred_face_detector(self, mode: str) -> str:
        return self._preferred_face_pipeline_ids(mode)[0]

    def _preferred_face_embedder(self, mode: str) -> str:
        return self._preferred_face_pipeline_ids(mode)[1]

    def _preferred_face_pipeline_request_ids(self, mode: str) -> tuple[str, str]:
        if self._small_machine_enabled() and mode == "human":
            return ("scrfd_500m_kps", "mobilefacenet_arcface")
        face_search = _face_search_api()
        mode_id = face_search.normalize_face_mode(mode)
        configured_detector = str(
            self.settings_registry.get(self.settings_store, f"faces/default_detector/{mode_id}") or ""
        ).strip()
        configured_embedder = str(
            self.settings_registry.get(self.settings_store, f"faces/default_embedder/{mode_id}") or ""
        ).strip()
        if mode_id == "human":
            configured_detector = configured_detector or face_search.DEFAULT_HUMAN_FACE_DETECTOR_ID
            configured_embedder = configured_embedder or face_search.DEFAULT_HUMAN_FACE_EMBEDDER_ID
        return (
            face_search.normalize_face_component_id(configured_detector),
            face_search.normalize_face_component_id(configured_embedder),
        )

    def _preferred_face_pipeline_ids(self, mode: str) -> tuple[str, str]:
        face_search = _face_search_api()
        mode_id = face_search.normalize_face_mode(mode)
        configured_detector, configured_embedder = self._preferred_face_pipeline_request_ids(mode_id)
        if self._small_machine_enabled() and mode_id == "human":
            return configured_detector, configured_embedder
        return face_search.resolve_ready_face_pipeline_ids(
            self._face_model_root(),
            mode_id,
            configured_detector,
            configured_embedder,
            saved_cache_dir=Path(self.settings.cache_dir),
        )

    def _preferred_face_detector_score_threshold(self, mode: str) -> float:
        face_search = _face_search_api()
        mode_id = face_search.normalize_face_mode(mode)
        return float(
            self.settings_registry.get(
                self.settings_store,
                f"faces/detector_score_threshold/{mode_id}",
                None,
            )
        )

    def _preferred_face_max_detections(self, mode: str) -> int:
        face_search = _face_search_api()
        mode_id = face_search.normalize_face_mode(mode)
        return max(
            1,
            int(
                self.settings_registry.get(
                    self.settings_store,
                    f"faces/max_detections/{mode_id}",
                    face_search.DEFAULT_FACE_MAX_DETECTIONS,
                )
            ),
        )

    def _preferred_face_pipeline_defaults(self) -> dict[str, dict[str, object]]:
        defaults: dict[str, dict[str, object]] = {}
        for mode in ("human",):
            preferred_detector_id, preferred_embedder_id = self._preferred_face_pipeline_request_ids(mode)
            detector_id, embedder_id = self._preferred_face_pipeline_ids(mode)
            defaults[mode] = {
                "detector_id": detector_id,
                "embedder_id": embedder_id,
                "preferred_detector_id": preferred_detector_id,
                "preferred_embedder_id": preferred_embedder_id,
                "score_threshold": self._preferred_face_detector_score_threshold(mode),
                "max_detections": self._preferred_face_max_detections(mode),
            }
            raw_preferences = str(
                self.settings_registry.get(self.settings_store, f"faces/pipeline_preferences/{mode}", "") or ""
            ).strip()
            if raw_preferences:
                try:
                    saved_preferences = json.loads(raw_preferences)
                except (TypeError, ValueError):
                    saved_preferences = None
                if isinstance(saved_preferences, dict):
                    defaults[mode].update({str(key): value for key, value in saved_preferences.items()})
        return defaults

    def _persist_face_pipeline_defaults(self, preferences_by_mode: dict[str, object]) -> None:
        for raw_mode, raw_preferences in dict(preferences_by_mode or {}).items():
            mode = _face_search_api().normalize_face_mode(str(raw_mode))
            if mode != "human" or not isinstance(raw_preferences, dict):
                continue
            preferences = {str(key): value for key, value in raw_preferences.items()}
            detector_id = str(preferences.get("detector_id") or "").strip()
            embedder_id = str(preferences.get("embedder_id") or "").strip()
            if detector_id:
                self.settings_registry.set(self.settings_store, f"faces/default_detector/{mode}", detector_id)
            if embedder_id:
                self.settings_registry.set(self.settings_store, f"faces/default_embedder/{mode}", embedder_id)
            self.settings_registry.set(
                self.settings_store,
                f"faces/detector_score_threshold/{mode}",
                float(preferences.get("score_threshold", 0.35) or 0.0),
            )
            self.settings_registry.set(
                self.settings_store,
                f"faces/max_detections/{mode}",
                max(1, int(preferences.get("max_detections", 50) or 50)),
            )
            self.settings_registry.set(
                self.settings_store,
                f"faces/pipeline_preferences/{mode}",
                json.dumps(preferences, ensure_ascii=False, sort_keys=True),
            )
        self.settings_store.sync()

    def _on_face_pipeline_applied(self, preferences_by_mode: dict[str, object]) -> None:
        self._persist_face_pipeline_defaults(preferences_by_mode)
        self._reload_face_services_from_settings()

    def _keep_worker_warm(self) -> bool:
        if self._small_machine_enabled():
            return False
        return bool(self.settings_registry.get(self.settings_store, "performance/keep_worker_warm", False))

    def _offline_model_downloads(self) -> bool:
        return bool(self.settings_registry.get(self.settings_store, "models/offline_mode", bool(getattr(sys, "frozen", False))))

    def _read_only_mode(self) -> bool:
        return bool(self.settings_registry.get(self.settings_store, "safety/read_only_mode", False))

    def _library_context_settings(self) -> VisionLanguageSettings:
        provider = str(self.settings_registry.get(self.settings_store, "library/vision_provider", "ollama") or "ollama")
        model = str(self.settings_registry.get(self.settings_store, "library/vision_model", "") or "")
        endpoint = str(self.settings_registry.get(self.settings_store, "library/vision_endpoint", "http://127.0.0.1:11434") or "")
        key_environment = str(
            self.settings_registry.get(
                self.settings_store,
                "library/vision_api_key_environment",
                "CLUSTERLENS_LLM_API_KEY",
            )
            or "CLUSTERLENS_LLM_API_KEY"
        )
        return VisionLanguageSettings(
            provider=provider,
            ollama_url=endpoint if provider == "ollama" else "http://127.0.0.1:11434",
            ollama_model=model if provider == "ollama" else "",
            openai_url=endpoint if provider == "openai-compatible" else "",
            openai_model=model if provider == "openai-compatible" else "",
            api_key_environment=key_environment,
            remote_consent=False,
        )

    def _library_auto_context_enabled(self) -> bool:
        return not self._small_machine_enabled() and bool(
            self.settings_registry.get(self.settings_store, "library/auto_cluster_context", False)
        )

    def _save_library_context_settings(self, settings: VisionLanguageSettings, auto_enabled: bool) -> None:
        self.settings_registry.set(self.settings_store, "library/vision_provider", settings.provider)
        self.settings_registry.set(self.settings_store, "library/vision_model", settings.model)
        endpoint = settings.ollama_url if settings.provider == "ollama" else settings.openai_url
        self.settings_registry.set(self.settings_store, "library/vision_endpoint", endpoint)
        self.settings_registry.set(self.settings_store, "library/vision_api_key_environment", settings.api_key_environment)
        self.settings_registry.set(self.settings_store, "library/auto_cluster_context", bool(auto_enabled))
        self.settings_store.sync()

    def _library_timeline_date_preferences(self) -> TimelineDatePreferences:
        policy = str(
            self.settings_registry.get(self.settings_store, "library/timeline_date_policy", "datetime_original_then_metadata")
            or "metadata_or_filename"
        )
        raw_patterns = str(
            self.settings_registry.get(self.settings_store, "library/timeline_filename_patterns", "") or ""
        )
        raw_epoch_heuristic = bool(
            self.settings_registry.get(self.settings_store, "library/timeline_raw_epoch_heuristic", False)
        )
        grouping = str(
            self.settings_registry.get(self.settings_store, "library/timeline_grouping", "year_month")
            or "year_month"
        )
        return TimelineDatePreferences(
            policy,
            tuple(line.strip() for line in raw_patterns.splitlines() if line.strip()),
            raw_epoch_heuristic,
            grouping,
        )

    def _save_library_timeline_date_preferences(self, preferences: TimelineDatePreferences) -> None:
        self.settings_registry.set(self.settings_store, "library/timeline_date_policy", str(preferences.date_policy))
        self.settings_registry.set(self.settings_store, "library/timeline_filename_patterns", "\n".join(preferences.filename_patterns))
        self.settings_registry.set(self.settings_store, "library/timeline_raw_epoch_heuristic", bool(preferences.raw_epoch_heuristic))
        self.settings_registry.set(self.settings_store, "library/timeline_grouping", str(preferences.grouping))
        self.settings_store.sync()

    @staticmethod
    def _normalize_workspace_id(value: str) -> str:
        text = str(value or "").strip().lower()
        if text in {"gallery", "photos", "photo gallery", "clustering", "organize"}:
            # Gallery was folded into Basic Clustering. Keep explicit legacy
            # programmatic routes working; startup migration happens above.
            return "clustering"
        if text in {"faces", "face_search", "face search"}:
            return "faces"
        if text in {"names", "people", "saved names"}:
            return "names"
        if text in {"tags", "tag", "tag manager"}:
            return "tags"
        if text in {"cluster_context", "cluster context", "context"}:
            return "cluster_context"
        if text in {"people_cleanup", "people cleanup"}:
            return "people_cleanup"
        if text in {"tools", "cleanup", "duplicates", "recovery"}:
            return "tools"
        if text in {"library", "archive", "photo library"}:
            return "library"
        return "library"

    @staticmethod
    def _workspace_group(workspace_id: str) -> str:
        if workspace_id in {"clustering", "tags", "cluster_context"}:
            return "organize"
        if workspace_id in {"faces", "names", "people_cleanup"}:
            return "people"
        if workspace_id == "tools":
            return "tools"
        return "library"

    def _configure_workspace_subnav(self) -> None:
        if not hasattr(self, "workspace_subnav"):
            return
        group = self._workspace_group(self._active_workspace)
        sections = {
            "library": (
                ("All Photos", "all_photos"),
                ("Timeline", "timeline"),
                ("Search", "search"),
            ),
            "organize": (
                ("Photos", "photos"),
                ("Tags", "tags"),
                ("Descriptions", "context"),
            ),
            "people": (
                ("People", "people"),
                ("Review", "review_name"),
                ("Find", "find"),
            ),
            "tools": (
                ("Duplicates", "duplicates"),
                ("Rename && Metadata", "rename"),
                ("Recovery", "recovery"),
            ),
        }
        active = self._workspace_sections.get(group, sections[group][0][1])
        primary = self._people_main_tab(active) if group == "people" else active
        self.people_options.setVisible(group == "people" and not self.source_pane.active_scope.is_empty)
        self.workspace_subnav.blockSignals(True)
        try:
            while self.workspace_subnav.count():
                self.workspace_subnav.removeTab(0)
            selected_index = 0
            for index, (label, key) in enumerate(sections[group]):
                self.workspace_subnav.addTab(label)
                self.workspace_subnav.setTabData(index, key)
                if key == primary:
                    selected_index = index
            self.workspace_subnav.setCurrentIndex(selected_index)
        finally:
            self.workspace_subnav.blockSignals(False)

    @staticmethod
    def _people_main_tab(route: str) -> str:
        """Map saved and contextual routes to their visible People tab."""
        if route in {"review", "review_name", "detect"}:
            return "review_name"
        return "find" if route == "find" else "people"

    def _open_current_main_tab(self, index: int) -> None:
        """Activate the main People route when a contextual tool is open."""
        if index != self.workspace_subnav.currentIndex():
            return
        route = self.workspace_subnav.tabData(index)
        group = self._workspace_group(self._active_workspace)
        if group == "people" and route:
            current = self._workspace_sections["people"]
            open_review = route == "review_name" and self.faces_pane is not None and not self.faces_pane._guided_face_review_active
            if current != route or open_review:
                self._activate_people_task(route)

    def _manage_saved_person(self, person: str) -> None:
        self._managed_person_request = person
        self._activate_people_task("identities")

    def _populate_people_options(self) -> None:
        """Keep secondary actions accessible from the current People view."""
        menu = self.people_options_menu
        menu.clear()
        current = self._people_main_tab(self._workspace_sections["people"])
        routes = {
            "people": (("All faces", "all_faces"), ("Unnamed faces", "unnamed"), ("Manage people", "identities")),
            "review_name": (("Review unnamed faces", "review_name"), ("Review name suggestions", "review"),
                            ("Inspect detections", "detect")),
        }
        for label, route in routes.get(current, ()):
            menu.addAction(label).triggered.connect(lambda _checked=False, key=route: self._activate_people_task(key))
        if menu.actions():
            menu.addSeparator()
        workflow = self.people_workflow
        menu.addAction("Scan for faces…", workflow.request_scan).setEnabled(
            workflow._scan_job is None and not self._read_only_mode())
        if workflow._eligible_scope().roots and workflow._scan_job is None:
            menu.addAction("Pause automatic scans", workflow._pause_automatic)
        menu.addAction("Face model settings…", lambda: self.open_settings_dialog("Face Models"))
        if self.faces_pane is not None:
            menu.addAction("Detection and recognition options…", self._show_face_pipeline_controls)
        menu.addAction("Reconnect saved library…", workflow._choose_saved_library).setEnabled(
            workflow._reconnect_job is None and not self._read_only_mode())

    def _activate_people_task(self, section: str) -> None:
        self._guided_review_requested = section == "review_name"
        self._workspace_sections["people"] = section
        self._pending_people_section = section
        if section == "people":
            self.set_active_workspace("names")
        elif section == "review":
            self.set_active_workspace("people_cleanup")
        else:
            self.set_active_workspace("faces")

    def _on_workspace_subnav_changed(self, index: int) -> None:
        if self._updating_workspace_subnav or index < 0:
            return
        section = str(self.workspace_subnav.tabData(index) or "")
        group = self._workspace_group(self._active_workspace)
        if not section:
            return
        self._workspace_sections[group] = section
        if group == "library":
            self.settings_store.setValue("workspace/library_section", section)
        self._updating_workspace_subnav = True
        try:
            if group == "library":
                self.set_active_workspace("library")
            elif group == "organize":
                if section == "tags":
                    self.set_active_workspace("tags")
                elif section == "context":
                    self.set_active_workspace("cluster_context")
                else:
                    self.set_active_workspace("clustering")
            elif group == "people":
                self._activate_people_task(section)
            else:
                self.set_active_workspace("tools")
                self.library_pane.set_surface_group("tools", section)
        finally:
            self._updating_workspace_subnav = False

    def _apply_people_section(self) -> None:
        pane = self.faces_pane
        if pane is None:
            return
        # The Faces pane owns tab activation and lazy loading.  Calling the
        # old show helpers followed by ensure_current_faces_tab_loaded() made
        # one People navigation publish the same album twice (once from the
        # QTabWidget signal and once directly here).
        requested = self._pending_people_section
        pane.activate_people_section(requested)
        if self._guided_review_requested and requested == "review_name":
            self._guided_review_requested = False
            pane.start_guided_face_review()
        if self._managed_person_request and self._pending_people_section == "identities":
            person, self._managed_person_request = self._managed_person_request, ""
            pane.focus_managed_person(person)

    @staticmethod
    def _normalize_ui_mode(mode: str) -> str:
        return "advanced" if str(mode or "").strip().lower() == "advanced" else "basic"

    @staticmethod
    def _face_pipeline_slug(detector_id: str, embedder_id: str) -> str:
        face_search = _face_search_api()
        detector = face_search.normalize_face_component_id(detector_id, "detector")
        embedder = face_search.normalize_face_component_id(embedder_id, "embedder")
        return f"{detector}__{embedder}"

    def _face_db_path_for_pipeline(self, scope: str, mode: str, detector_id: str, embedder_id: str) -> Path:
        face_search = _face_search_api()
        scope_id = "session" if str(scope or "").strip().lower() == "session" else "global"
        mode_id = "human"
        detector = face_search.normalize_face_component_id(detector_id, face_search.default_face_detector_id(self._face_model_root(), mode_id))
        embedder = face_search.normalize_face_component_id(embedder_id, face_search.default_face_embedder_id(self._face_model_root(), mode_id))
        if mode_id == "human" and detector == face_search.BUILTIN_HUMAN_DETECTOR_ID and embedder == face_search.BUILTIN_HUMAN_EMBEDDER_ID:
            return self.settings.cache_dir / ("face_search_session.db" if scope_id == "session" else "face_search_index.db")
        scope_suffix = "_session" if scope_id == "session" else ""
        pipeline_slug = self._face_pipeline_slug(detector, embedder)
        return self.settings.cache_dir / f"face_search_{mode_id}_{pipeline_slug}{scope_suffix}.db"

    def _face_service_for_pipeline(
        self,
        scope: str,
        mode: str,
        detector_id: str,
        embedder_id: str,
    ) -> FaceIndexService:
        face_search = _face_search_api()
        scope_id = "session" if str(scope or "").strip().lower() == "session" else "global"
        mode_id = "human"
        requested_detector = face_search.normalize_face_component_id(
            detector_id,
            face_search.default_face_detector_id(self._face_model_root(), mode_id),
        )
        requested_embedder = face_search.normalize_face_component_id(
            embedder_id,
            face_search.default_face_embedder_id(self._face_model_root(), mode_id),
        )
        key = (scope_id, mode_id, requested_detector, requested_embedder)
        service = self._face_service_cache.get(key)
        if service is None:
            service = self.face_service_session if scope_id == "session" else self.face_service_global
            if service is None:
                raise RuntimeError("Face services are still being prepared in the background.")
            LOGGER.info(
                "Using the current face service while the requested pipeline is prepared in the background."
            )
        return service

    def _apply_workspace_preferences(self) -> None:
        thumbnail_size = int(self.settings_registry.get(self.settings_store, "gallery/thumbnail_size", self.settings.thumbnail_size))
        compact_density = bool(self.settings_registry.get(self.settings_store, "workspace/dense_ui", self.settings.default_dense_ui))
        app = QApplication.instance()
        if app is not None:
            apply_app_density(app, compact_density)
        power_user_mode = bool(self.settings_registry.get(self.settings_store, "workspace/power_user_mode", False))
        self.setProperty("powerUserMode", power_user_mode)
        if power_user_mode:
            self.set_clustering_mode("advanced")
            self.set_faces_mode("advanced")
        self.performance_profile = self._effective_performance_profile()
        profile_label = {
            CUSTOM_PROFILE: "Custom",
            SMALL_MACHINE_PROFILE: "Small machine",
            "low_memory": "Low memory",
            "max_speed": "Maximum speed",
        }.get(self._selected_performance_preset(), "")
        self.performance_badge.setText(profile_label)
        self.performance_badge.setAccessibleName(f"Performance mode: {profile_label}. Open Performance settings.")
        self._update_performance_badge_tooltip()
        self.performance_badge.setVisible(bool(profile_label))
        self._sync_scope_strip_visibility()
        small_machine = self.performance_profile.name == SMALL_MACHINE_PROFILE
        if small_machine:
            thumbnail_size = min(256, thumbnail_size)
        seen_face_services: set[int] = set()
        for service in tuple(getattr(self, "_face_service_cache", {}).values()):
            if id(service) in seen_face_services:
                continue
            seen_face_services.add(id(service))
            configure = getattr(service, "configure_index_performance", None)
            if callable(configure):
                configure(self.performance_profile)
        self.gallery_pane.apply_view_preferences(
            thumbnail_size=thumbnail_size,
            worker_count=self.performance_profile.thumbnail_workers,
            prefetch_rows=self.performance_profile.thumbnail_prefetch_rows,
            pixmap_cache_size=self.performance_profile.pixmap_cache_size,
            qimage_cache_size=self.performance_profile.qimage_cache_size,
        )
        self.photo_gallery.set_view_preferences(
            thumbnail_size=thumbnail_size,
            cache_size=self.performance_profile.qimage_cache_size,
            worker_count=1 if small_machine else 2,
        )
        if self.faces_pane is not None:
            self.faces_pane.results_gallery.apply_view_preferences(
                thumbnail_size=thumbnail_size,
                worker_count=self.performance_profile.thumbnail_workers,
                prefetch_rows=self.performance_profile.thumbnail_prefetch_rows,
                pixmap_cache_size=self.performance_profile.pixmap_cache_size,
                qimage_cache_size=self.performance_profile.qimage_cache_size,
            )
            self.faces_pane.apply_face_tile_preferences(
                worker_count=self.performance_profile.thumbnail_workers,
                cache_size=self.performance_profile.pixmap_cache_size,
            )
        if self.names_pane is not None:
            self.names_pane.gallery.apply_view_preferences(
                thumbnail_size=thumbnail_size,
                worker_count=self.performance_profile.thumbnail_workers,
                prefetch_rows=self.performance_profile.thumbnail_prefetch_rows,
                pixmap_cache_size=self.performance_profile.pixmap_cache_size,
                qimage_cache_size=self.performance_profile.qimage_cache_size,
            )
        if self.tags_pane is not None:
            self.tags_pane.gallery.apply_view_preferences(
                thumbnail_size=thumbnail_size,
                worker_count=self.performance_profile.thumbnail_workers,
                prefetch_rows=self.performance_profile.thumbnail_prefetch_rows,
                pixmap_cache_size=self.performance_profile.pixmap_cache_size,
                qimage_cache_size=self.performance_profile.qimage_cache_size,
            )
        if self.library_pane is not None:
            self.library_pane.set_small_machine_paging(small_machine)
            self.library_pane.apply_view_preferences(
                thumbnail_size=thumbnail_size,
                worker_count=self.performance_profile.thumbnail_workers,
                prefetch_rows=self.performance_profile.thumbnail_prefetch_rows,
                pixmap_cache_size=self.performance_profile.pixmap_cache_size,
                qimage_cache_size=self.performance_profile.qimage_cache_size,
            )
        for gallery in (*self.findChildren(GalleryPane), *self.findChildren(SectionedGallery)):
            gallery.set_thumbnail_memory_limits(
                cache_bytes=(
                    min(SMALL_MACHINE_THUMBNAIL_BYTES, self._resource_budgets.ram_mib * 1024**2 // 128)
                    if self._resource_budgets.ram_mib else SMALL_MACHINE_THUMBNAIL_BYTES if small_machine else None
                ),
                source_pixels=SMALL_MACHINE_MAX_DECODE_PIXELS if small_machine else None,
            )
        self.runtime_badge.setVisible(bool(self.settings_registry.get(self.settings_store, "runtime/show_badge", self.settings.show_runtime_badge)))
        self._reflow_main_splitter(force=False)

    def _update_performance_badge_tooltip(self) -> None:
        label = self.performance_badge.text()
        detail = f"{label} performance mode is active. Open Performance settings."
        limits = self._resource_budgets
        if limits.ram_mib:
            usage = resource_usage_bytes(os.getpid())
            measured = f"{usage // 1024**2:,} / " if usage is not None else ""
            cpu = counted(self._limited_cpu_count, "CPU core") if self._limited_cpu_count else counted(limits.cpu_slots, "CPU work slot")
            detail += f"\nManaged RAM: {measured}{limits.ram_mib:,} MiB · {cpu} · {counted(limits.jobs, 'job')}"
            ceiling = linux_memory_ceiling_bytes()
            if ceiling is not None:
                detail += f"\nLinux cgroup ceiling: {ceiling // 1024**2:,} MiB"
        self.performance_badge.setToolTip(detail)

    def eventFilter(self, watched, event):
        if watched is getattr(self, "performance_badge", None) and event.type() == QEvent.Type.ToolTip:
            self._update_performance_badge_tooltip()
        return super().eventFilter(watched, event)

    def _sync_mode_buttons(self) -> None:
        active_mode = self._clustering_mode if self._active_workspace == "clustering" else self._faces_mode
        for key, button in {"basic": self.basic_mode_button, "advanced": self.advanced_mode_button}.items():
            button.blockSignals(True)
            button.setChecked(active_mode == key)
            button.blockSignals(False)
        if hasattr(self, "mode_selector"):
            target_index = self.mode_selector.findData(active_mode)
            if target_index >= 0:
                self.mode_selector.blockSignals(True)
                self.mode_selector.setCurrentIndex(target_index)
                self.mode_selector.blockSignals(False)

    def _sync_workspace_buttons(self) -> None:
        active_group = self._workspace_group(self._active_workspace)
        for key, button in {
            "library": self.library_workspace_button,
            "organize": self.organize_workspace_button,
            "people": self.people_workspace_button,
            "tools": self.tools_workspace_button,
        }.items():
            button.blockSignals(True)
            button.setChecked(active_group == key)
            button.blockSignals(False)

    def _source_pane_visible(self) -> bool:
        # Roots is an on-demand editor even before a first root exists. The
        # Library empty state and its header action provide discovery without
        # permanently consuming the photo workspace with a source rail.
        return bool(self._scope_editor_pinned)

    def _edit_active_roots(self) -> None:
        self._scope_editor_pinned = True
        self._empty_scope_drawer_dismissed = False
        self.source_pane.begin_edit()
        self.source_pane.tabs.setCurrentIndex(1)
        self._reflow_main_splitter(force=True)
        self.source_pane.active_roots_list.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.footer_bar.set_status("Choose photo folders, then Apply to browse and start indexing.")

    def _photo_folder_picker_start(self) -> str:
        candidates = (
            self.source_pane.selected_directory, *self.source_pane.active_roots,
            *self.recent_folder_history.paths(), Path.home() / "Pictures", Path.home(),
        )
        for folder in candidates:
            if folder and str(folder) not in self._unavailable_photo_roots and Path(folder).is_dir():
                return str(folder)
        return str(Path.home())

    def _add_photo_folder(self) -> None:
        """Stage an additional folder in the shared folder manager."""
        if self.source_pane.active_scope.is_empty and not self.source_pane.has_dirty_draft:
            self._choose_first_photo_folder()
            return
        folder = QFileDialog.getExistingDirectory(self, "Add photo folder", self._photo_folder_picker_start())
        if folder:
            self._edit_active_roots()
            self.source_pane.add_active_root(folder)
            self.source_pane.set_selected_directory(folder, activate_scope=False)
            self.source_pane.select_root(folder)

    def _choose_first_photo_folder(self) -> None:
        """Open a chosen folder directly in Library without a second Apply step."""
        folder = QFileDialog.getExistingDirectory(self, "Choose photo folder", self._photo_folder_picker_start())
        if not folder:
            return
        self._workspace_sections["library"] = "all_photos"
        self.settings_store.setValue("workspace/library_section", "all_photos")
        self.set_active_workspace("library")
        self.source_pane.set_active_roots([folder])
        self.source_pane.set_selected_directory(folder, activate_scope=False)
        if self.source_pane.is_editing:
            self._hide_source_pane()

    def _show_unavailable_photo_roots(self, roots: tuple[str, ...]) -> None:
        self._unavailable_photo_roots = roots
        self.source_pane.set_unavailable_roots(roots)
        self.locate_photo_folder_button.setVisible(bool(roots))
        self._update_scope_summary(self.source_pane.active_scope)
        self._sync_organize_folder_picker()
        if roots:
            summary = (
                f"Folder unavailable · {Path(roots[0]).name or roots[0]}"
                if len(roots) == 1 else f"{len(roots)} folders unavailable"
            )
            self._set_scope_header_text(summary, "Unavailable folders\n" + "\n".join(roots))

    def _locate_missing_photo_folder(self, missing: str | None = None) -> None:
        """Stage a replacement for one unavailable folder, preserving the other selections."""
        if not self._unavailable_photo_roots:
            return
        self._edit_active_roots()
        if missing is None and len(self._unavailable_photo_roots) > 1:
            self.source_pane.select_root(self._unavailable_photo_roots[0])
            return
        missing = missing or self._unavailable_photo_roots[0]
        if missing not in self._unavailable_photo_roots:
            return
        replacement = QFileDialog.getExistingDirectory(
            self, f"Locate {Path(missing).name or missing}", self._photo_folder_picker_start()
        )
        if not replacement:
            return
        if replacement == missing:
            self._check_photo_folder_availability()
        else:
            self.source_pane.stage_replacement(missing, replacement)
            self.source_pane.select_root(replacement)

    def _hide_source_pane(self) -> None:
        if self.source_pane.has_dirty_draft:
            self._request_close_source_pane()
            return
        if self.source_pane.is_editing:
            self.source_pane.discard_draft()
        self._finish_hiding_source_pane()

    def _request_close_source_pane(self) -> None:
        if not self.source_pane.has_dirty_draft:
            self._hide_source_pane()
            return
        focus_return = QApplication.focusWidget()
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Question)
        dialog.setWindowTitle("Unapplied source changes")
        dialog.setText("Apply the staged source changes before closing Roots?")
        dialog.setInformativeText("The current workspace scope has not changed yet.")
        apply_button = dialog.addButton("Apply", QMessageBox.ButtonRole.AcceptRole)
        discard_button = dialog.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        dialog.addButton("Continue editing", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(apply_button)
        dialog.exec()
        if dialog.clickedButton() is apply_button:
            self.source_pane.apply_draft()
        elif dialog.clickedButton() is discard_button:
            self.source_pane.discard_draft()
            self._finish_hiding_source_pane()
        fallback = self.edit_roots_button if self.source_pane.isHidden() else self.source_pane.hide_button
        self._restore_focus_after_dialog(focus_return, fallback)

    def _close_applied_source_pane(self) -> None:
        self._finish_hiding_source_pane()

    def _finish_hiding_source_pane(self) -> None:
        self._scope_editor_pinned = False
        if self.source_pane.active_scope.is_empty:
            self._empty_scope_drawer_dismissed = True
        self._advanced_pane_visibility["source"] = False
        self._pane_visibility["source"] = False
        self._sync_pane_toggle_buttons()
        self._reflow_main_splitter(force=True)

    def _refresh_workspace_ui(self) -> None:
        is_clustering = self._active_workspace == "clustering"
        is_faces = self._active_workspace == "faces"
        is_names = self._active_workspace == "names"
        is_tags = self._active_workspace == "tags"
        is_library = self._active_workspace == "library"
        is_context = self._active_workspace == "cluster_context"
        is_people_cleanup = self._active_workspace == "people_cleanup"
        is_tools = self._active_workspace == "tools"
        scope_is_empty = self.source_pane.active_scope.is_empty
        recovery_open = is_tools and self._workspace_sections["tools"] == "recovery"
        faces_pane = self._ensure_faces_workspace() if is_faces and not scope_is_empty else None
        names_pane = self._ensure_names_workspace() if is_names else None
        if scope_is_empty and not recovery_open and not is_names:
            self.workspace_stack.setCurrentWidget(self.empty_scope_panel)
        elif is_names:
            self.workspace_stack.setCurrentWidget(names_pane)
        elif is_tags:
            self.workspace_stack.setCurrentWidget(self.tags_pane)
            if self.tags_pane.inventory_model.rowCount() == 0:
                self.tags_pane.refresh()
        elif is_library:
            self.workspace_stack.setCurrentWidget(self.library_pane)
            self.library_pane.set_surface_group("library", self._workspace_sections["library"])
            if self._library_catalog_refresh_pending:
                self._library_catalog_refresh_pending = False
                self.library_pane.invalidate_catalog_view()
            self.library_pane.ensure_timeline_loaded()
        elif is_context:
            self.workspace_stack.setCurrentWidget(self.library_pane)
            self.library_pane.set_surface_group("context", "context")
        elif is_people_cleanup:
            self.workspace_stack.setCurrentWidget(self.library_pane)
            self.library_pane.set_surface_group("people", "review")
        elif is_tools:
            self.workspace_stack.setCurrentWidget(self.library_pane)
            self.library_pane.set_surface_group("tools", self._workspace_sections["tools"])
        else:
            self.workspace_stack.setCurrentWidget(self.clustering_workspace if is_clustering else faces_pane)
        self._sync_advanced_organize_controls()
        if is_faces and self.faces_pane is not None and not scope_is_empty:
            self._apply_people_section()
        if self.faces_pane is not None and not scope_is_empty:
            self.faces_pane.set_ui_mode(self._faces_mode)
        self.source_pane.set_basic_mode(
            is_clustering and self._clustering_mode == "basic",
            running=self.session_controller.is_running(),
        )
        self.source_toggle.setVisible(False)
        self.controls_toggle.setVisible(False)
        self.details_toggle.setVisible(False)
        self.feature_label.setText(PRODUCTION_DISPLAY_NAME)
        self.source_view_action.setVisible(
            not scope_is_empty and ((is_faces) or (is_clustering and self._clustering_mode == "advanced"))
        )
        self.mode_selector.hide()
        self.organize_options_button.setVisible(not scope_is_empty and is_clustering)
        self.view_button.setVisible(not scope_is_empty and is_faces)
        self.add_folder_button.setVisible(not scope_is_empty)
        self.edit_roots_button.setVisible(not scope_is_empty)
        self._configure_workspace_subnav()
        self.workspace_subnav.setVisible(not scope_is_empty or is_tools)
        self.scope_summary_label.setVisible(not scope_is_empty)
        self._sync_scope_strip_visibility()
        self._update_workflow_readiness_notice()
        self.people_workflow.refresh_view()
        self._update_task_download_progress()
        if hasattr(self, "job_presentation"):
            origins = {
                "library": ("Library", "Photo folders"),
                "organize": ("Organize",),
                "people": ("People",),
                "tools": ("Tools",),
            }
            self.job_presentation.set_origins(*origins[self._workspace_group(self._active_workspace)])
        if scope_is_empty and not recovery_open and hasattr(self, "footer_bar"):
            self.footer_bar.set_status("Choose a photo folder to begin.")
        self._sync_mode_buttons()
        self._sync_workspace_buttons()
        self._sync_pane_toggle_buttons()
        self._reflow_main_splitter(force=True)

    def set_active_workspace(self, workspace_id: str) -> None:
        target = self._normalize_workspace_id(workspace_id)
        if target == "clustering":
            self._workspace_sections["organize"] = "photos"
        elif target == "tags":
            self._workspace_sections["organize"] = "tags"
        elif target == "cluster_context":
            self._workspace_sections["organize"] = "context"
        elif target == "names":
            self._workspace_sections["people"] = "people"
        elif target == "people_cleanup":
            self._workspace_sections["people"] = "review"
        elif target == "faces":
            self._workspace_sections["people"] = (
                self._pending_people_section
                if self._pending_people_section in {"all_faces", "unnamed", "detect", "review_name", "find", "identities"}
                else "unnamed"
            )
        if self._active_workspace == "faces" and target != "faces":
            self._pending_face_review_paths = ()
            self._guided_review_requested = False
            self._managed_person_request = ""
            self._cancel_faces_workspace_load()
        self._active_workspace = target
        if self.faces_pane is not None:
            self.faces_pane.set_people_workspace_active(target == "faces")
        self.settings_store.setValue("workspace/default_view", self._active_workspace)
        if target == "tools":
            self.settings_store.setValue("workspace/tools_section", self._workspace_sections["tools"])
        self._refresh_workspace_ui()
        if self._small_machine_enabled() and self._workspace_group(target) == "people" and not self._small_face_probe_requested:
            self._small_face_probe_requested = True
            if self._startup_maintenance_complete:
                self._begin_startup_readiness_check()

    def set_active_workspace_mode(self, mode: str) -> None:
        if self._active_workspace in {"names", "tags", "library"}:
            return
        if self._active_workspace == "faces":
            self.set_faces_mode(mode)
            return
        self.set_clustering_mode(mode)

    def set_faces_mode(self, mode: str) -> None:
        self._faces_mode = self._normalize_ui_mode(mode)
        self.settings_store.setValue("workspace/faces_mode", self._faces_mode)
        if self.faces_pane is not None:
            self.faces_pane.set_ui_mode(self._faces_mode)
        if self._active_workspace == "faces":
            self._refresh_workspace_ui()
        else:
            self._sync_mode_buttons()

    def _selected_startup_clustering_models(self) -> tuple[str, ...]:
        if self._small_machine_enabled():
            return ("fast_preview",)
        return tuple(
            normalize_embedding_models(
                self.clustering_pane.selected_embedding_models(),
                default_model=self.settings.default_model,
                scope="production",
            )
        )

    def _begin_startup_readiness_check(
        self, *, clustering_models: tuple[str, ...] | None = None
    ) -> None:
        """Check local runtime/model readiness without downloading or loading inference models."""

        if self._is_shutting_down or self._close_pending:
            return
        if not self._startup_maintenance_complete:
            self._start_startup_maintenance()
            return
        if not self._model_storage_recovery_complete:
            self._start_model_storage_recovery()
            return
        clustering_models = tuple(clustering_models or self._selected_startup_clustering_models())
        self._readiness_clustering_models = clustering_models
        previous_job = self._startup_readiness_job
        if previous_job is not None:
            self._cancel_app_async_job(previous_job)
        self._startup_readiness_generation += 1
        generation = self._startup_readiness_generation
        self._startup_readiness_report = None
        self._startup_readiness_error = ""
        if self._can_update_widget(getattr(self, "runtime_badge", None)):
            self.runtime_badge.update_runtime(None, None)
        self._apply_startup_workflow_gate()
        face_detector, face_embedder = self._preferred_face_pipeline_request_ids("human")
        small_machine = self._small_machine_enabled()
        check_face = self._small_face_probe_requested
        preferred_mode = self._preferred_execution_mode()
        face_model_root = self._face_model_root()
        face_cache_dir = Path(self.settings.cache_dir)

        def _run(progress, cancel_check):
            progress(-1, "Checking CUDA and downloaded models…")
            raise_if_cancelled(cancel_check)
            report = inspect_startup_readiness(
                self.runtime_service,
                self.model_asset_service,
                preferred_execution_mode=preferred_mode,
                clustering_models=clustering_models,
                face_model_root=face_model_root,
                face_detector_id=face_detector,
                face_embedder_id=face_embedder,
                face_cache_dir=face_cache_dir,
                **({"small_machine": True, "check_face": check_face} if small_machine else {}),
            )
            raise_if_cancelled(cancel_check)
            return report

        job = AsyncJob(_run)
        self._startup_readiness_job = job
        thread_holder: dict[str, object | None] = {"thread": None}

        def _finish(status: str, error: str = "") -> None:
            self.job_manager.finish(job_id, status=status, error=error)
            if self._startup_readiness_job_id == job_id:
                self._startup_readiness_job_id = None

        def _cleanup() -> None:
            thread = thread_holder.get("thread")
            if self._startup_readiness_job is job:
                self._startup_readiness_job = None
            if self._startup_readiness_thread is thread:
                self._startup_readiness_thread = None
            self._release_async_refs(job, thread)

        def _completed(report: object) -> None:
            if (
                self._is_shutting_down
                or generation != self._startup_readiness_generation
                or not self._can_update_widget(getattr(self, "runtime_badge", None))
                or not self._can_update_widget(getattr(self, "footer_bar", None))
            ):
                _finish("cancelled")
                _cleanup()
                return
            if not isinstance(report, StartupReadinessReport):
                _failed("The readiness check returned an invalid result.")
                return
            self._startup_readiness_report = report
            self._startup_readiness_error = ""
            self.execution_policy = report.execution_policy
            self.runtime_badge.update_runtime(report.capabilities, report.execution_policy)
            self._apply_startup_workflow_gate()
            self._resume_pending_organize_if_ready()
            self.people_workflow.maybe_scan()
            self.people_workflow.refresh_view()
            if self._pending_photo_face_tool_requests:
                if report.face_ready:
                    if self._names_init_job is None:
                        self._start_faces_workspace_load()
                else:
                    self._finish_pending_photo_face_tool_requests(error=report.face_message)
            # The notice and Jobs can publish readiness without overwriting
            # the footer's most recent user-visible workspace action.
            _finish("finished")
            _cleanup()

        def _failed(message: str) -> None:
            if (
                self._is_shutting_down
                or generation != self._startup_readiness_generation
                or not self._can_update_widget(getattr(self, "footer_bar", None))
            ):
                _finish("cancelled")
                _cleanup()
                return
            text = str(message or "Readiness check failed.").strip()
            self._startup_readiness_error = text
            if self._can_update_widget(getattr(self, "runtime_badge", None)):
                self.runtime_badge.set_runtime_failure(text)
            self._apply_startup_workflow_gate()
            self._finish_pending_photo_face_tool_requests(error=text)
            _finish("failed", text)
            _cleanup()

        def _cancelled() -> None:
            if (
                generation == self._startup_readiness_generation
                and not self._is_shutting_down
                and self._can_update_widget(getattr(self, "runtime_badge", None))
            ):
                self._startup_readiness_error = "Runtime readiness check was cancelled. Rescan GPU Resources in Settings to retry."
                self.runtime_badge.set_runtime_failure(self._startup_readiness_error)
                self._apply_startup_workflow_gate()
            _finish("cancelled")
            _cleanup()

        job.completed.connect(_completed)
        job.failed.connect(_failed)
        job.cancelled.connect(_cancelled)

        def _launch(_use_cpu_fallback: bool = False) -> None:
            thread = start_job_in_thread(job)
            thread_holder["thread"] = thread
            self._startup_readiness_thread = thread
            self._retain_async_refs(job, thread)

        job_id = self._submit_app_async_job(
            job,
            JobSpec(
                "Checking runtime readiness",
                origin="Startup",
                io_bound=True,
                data_home_read=True,
                model_cache_read=True,
            ),
            _launch,
        )
        self._startup_readiness_job_id = job_id

    def _update_workflow_readiness_notice(self) -> None:
        """Show the active model-dependent workflow's status and recovery action."""

        if self._is_shutting_down or self._close_pending:
            return
        report = self._startup_readiness_report
        workspace = self._active_workspace
        message = ""
        action = ""
        section = ""
        state = ""
        needs_face_runtime = workspace == "faces" and self._pending_people_section in {"detect", "find"}
        if not self.source_pane.active_scope.is_empty and (workspace == "clustering" or needs_face_runtime):
            workflow = "Organize" if workspace == "clustering" else "face detection and search"
            if report is None:
                if self._startup_readiness_error:
                    message = f"The runtime and model check for {workflow} stopped. {self._startup_readiness_error}"
                    action = "Retry check"
                    state = "error"
                else:
                    message = f"Checking the runtime and installed models for {workflow}…"
            else:
                ready = report.clustering_ready if workspace == "clustering" else report.face_ready
                models = getattr(report, "clustering_models", ())
                if workspace == "clustering" and self._clustering_mode == "basic" and models:
                    ready = ready or models[0] in getattr(report, "clustering_ready_models", ())
                if not ready:
                    state = "error"
                    reason = report.clustering_message if workspace == "clustering" else report.face_message
                    blocker = "Organize is unavailable." if workspace == "clustering" else "Face detection and search are unavailable."
                    message = f"{blocker} {reason}"
                    if report.execution_policy.cuda_required_unavailable:
                        section, action = "Performance", "Compute settings"
                    elif workspace == "clustering":
                        section, action = "Clustering Models", "Install / choose model"
                    else:
                        section, action = "Face Models", "Face models"
                elif workspace == "clustering" and len(self._gallery_paths) == 1 and self._photo_set_route is None:
                    message = "Organize needs at least two photos."
                elif workspace == "clustering" and self._small_machine_enabled():
                    message = "Small machine · Fast Preview on CPU"
        pending_organize = getattr(self, "_pending_organize_request", None)
        pending_model_choice = (
            workspace == "clustering" and pending_organize is not None and report is not None
            and not self._grouping_model_is_ready(pending_organize)
            and not report.execution_policy.cuda_required_unavailable
        )
        if workspace == "clustering" and pending_organize is not None:
            count = len(pending_organize.source_paths or ())
            prefix = f"Grouping {count:,} photos is waiting."
            if report is None or section == "Performance":
                message = f"{prefix} {message}"
            elif pending_model_choice:
                names = ", ".join(MODEL_DISPLAY_NAMES.get(name, name) for name in pending_organize.embedding_models)
                message = f"{prefix} {names} is unavailable."
                estimate = MODEL_DOWNLOAD_ESTIMATE_MIB.get(pending_organize.embedding_models[0])
                if estimate and not self._offline_model_downloads() and not self._read_only_mode():
                    message += f" Download size about {estimate:,} MiB."
            else:
                message = f"Preparing to group {count:,} photos…"
        if workspace == "clustering" and self._pending_model_download_run is not None:
            message = action = section = state = ""
        self.workflow_notice_label.setText(message)
        notice_style = f"color: {COLORS['danger_text']}; font-weight: 700;" if state == "error" else ""
        if self.workflow_notice_label.styleSheet() != notice_style:
            self.workflow_notice_label.setStyleSheet(notice_style)
        self.workflow_notice_button.setText(action)
        self.workflow_notice_button.setProperty("settingsSection", section)
        self.workflow_notice_button.setVisible(bool(action))
        self.workflow_notice.setVisible(bool(message))
        if pending_organize is not None:
            cancel_button = getattr(self, "cancel_pending_organize_button", None)
            if cancel_button is None:
                cancel_button = QPushButton("Cancel grouping request", self.workflow_notice)
                cancel_button.setAccessibleName("Cancel pending Organize request")
                cancel_button.clicked.connect(self._cancel_pending_organize_request)
                self.cancel_pending_organize_button = cancel_button
                self.workflow_notice_actions_layout.addWidget(cancel_button)
            cancel_button.setVisible(workspace == "clustering")
        elif getattr(self, "cancel_pending_organize_button", None) is not None:
            self.cancel_pending_organize_button.hide()
        organize_models = tuple(
            str(model).strip().lower()
            for model in (
                pending_organize.embedding_models
                if pending_organize is not None
                else (getattr(report, "clustering_models", ()) if report is not None else ())
            )
            if str(model).strip()
        )
        show_siglip_choices = bool(
            workspace == "clustering"
            and message
            and not (report is not None and report.execution_policy.cuda_required_unavailable)
            and "siglip" in organize_models
            and report is not None
            and not report.clustering_ready
        )
        if show_siglip_choices:
            self.workflow_notice_button.hide()
            import_button = getattr(self, "use_existing_siglip_button", None)
            if import_button is None:
                import_button = QPushButton("Use existing SigLIP", self.workflow_notice)
                import_button.setToolTip("Import a pinned SigLIP snapshot from a local Hugging Face cache without network access.")
                import_button.clicked.connect(
                    lambda: self.open_settings_dialog("Clustering Models", model_action="import_siglip")
                )
                self.use_existing_siglip_button = import_button
                self.workflow_notice_actions_layout.addWidget(import_button)
            download_button = getattr(self, "download_siglip_button", None)
            if download_button is None:
                download_button = QPushButton("Download SigLIP", self.workflow_notice)
                download_button.setToolTip("Download and verify pinned SigLIP files. ClusterLens asks before network access.")
                download_button.clicked.connect(
                    lambda: self.open_settings_dialog("Clustering Models", model_action="download_siglip")
                )
                self.download_siglip_button = download_button
                self.workflow_notice_actions_layout.addWidget(download_button)
            import_button.setVisible(True)
            download_button.setVisible(True)
        else:
            self.workflow_notice_button.setVisible(bool(action))
            if getattr(self, "use_existing_siglip_button", None) is not None:
                self.use_existing_siglip_button.hide()
            if getattr(self, "download_siglip_button", None) is not None:
                self.download_siglip_button.hide()
        download_and_group = getattr(self, "download_and_group_button", None)
        use_installed = getattr(self, "use_installed_grouping_model_button", None)
        if pending_model_choice and download_and_group is None:
            download_and_group = QPushButton("Download and group", self.workflow_notice)
            download_and_group.clicked.connect(lambda: self._continue_pending_grouping(download_approved=True))
            self.workflow_notice_actions_layout.addWidget(download_and_group)
            self.download_and_group_button = download_and_group
            use_installed = QPushButton("Use installed model", self.workflow_notice)
            use_installed.clicked.connect(lambda: self._continue_pending_grouping(use_fallback=True))
            self.workflow_notice_actions_layout.addWidget(use_installed)
            self.use_installed_grouping_model_button = use_installed
        if download_and_group is not None:
            can_download = bool(
                pending_model_choice and not self._small_machine_enabled()
                and not self._offline_model_downloads() and not self._read_only_mode()
            )
            fallback = self._installed_grouping_fallback() if pending_model_choice else None
            download_and_group.setVisible(can_download)
            if can_download:
                names = ", ".join(MODEL_DISPLAY_NAMES.get(name, name) for name in pending_organize.embedding_models)
                download_and_group.setToolTip(f"Download {names} into the shared model cache and group the same photos.")
            use_installed.setVisible(bool(fallback))
            if fallback:
                use_installed.setToolTip(f"Group the selected photos with {MODEL_DISPLAY_NAMES.get(fallback, fallback)} for this run.")
            if can_download and getattr(self, "download_siglip_button", None) is not None:
                self.download_siglip_button.hide()
        show_face_choices = needs_face_runtime and section == "Face Models"
        self.face_files_button.setVisible(show_face_choices)
        self.face_download_button.setVisible(show_face_choices and not self._read_only_mode())
        if show_face_choices:
            self.workflow_notice_button.hide()

    def _cancel_pending_organize_request(self) -> None:
        if getattr(self, "_pending_organize_request", None) is None:
            return
        self._pending_organize_request = None
        self._pending_organize_scope_signature = ""
        self.footer_bar.set_status("Grouping request cancelled.")
        self._apply_startup_workflow_gate()

    def _on_pending_organize_selection_changed(self) -> None:
        paths = self.photo_gallery.selected_or_all_paths()
        self.photo_gallery.organize_button.setEnabled(len(paths) >= 2 and not self._run_request_active())
        request = getattr(self, "_pending_organize_request", None)
        if request is None:
            return
        current_paths = set(self._unique_photo_paths(paths))
        captured_paths = set(self._unique_photo_paths(request.source_paths or ()))
        if current_paths != captured_paths:
            self._cancel_pending_organize_request()

    def _open_workflow_readiness_action(self) -> None:
        section = self.workflow_notice_button.property("settingsSection")
        if section:
            self.open_settings_dialog(str(section))
        elif self._startup_readiness_error and str(self.workflow_notice_button.text()).startswith("Retry"):
            self._begin_startup_readiness_check()
        else:
            self._begin_startup_readiness_check()

    def _resume_pending_organize_if_ready(self) -> None:
        """Continue the captured Organize request after local model readiness succeeds."""
        request = getattr(self, "_pending_organize_request", None)
        report = self._startup_readiness_report
        if request is None or report is None or not self._grouping_model_is_ready(request) or self._run_request_active():
            return
        if getattr(self, "_pending_organize_scope_signature", "") != self._available_photo_scope().signature:
            self._cancel_pending_organize_request()
            return
        current_paths = self._unique_photo_paths(self.photo_gallery.selected_or_all_paths())
        captured_paths = self._unique_photo_paths(request.source_paths or ())
        if set(current_paths) != set(captured_paths):
            self._cancel_pending_organize_request()
            return
        if str(request.preferred_execution_mode or "auto").strip().lower() != self._preferred_execution_mode().strip().lower():
            self._cancel_pending_organize_request()
            return
        captured_models = tuple(str(model).strip().lower() for model in request.embedding_models or () if str(model).strip())
        report_models = set(str(model).strip().lower() for model in report.clustering_models)
        if not set(captured_models).issubset(report_models):
            self._begin_startup_readiness_check(clustering_models=captured_models)
            return
        self._pending_organize_request = None
        self._pending_organize_scope_signature = ""
        self.footer_bar.set_status(
            f"Model ready. Continuing Organize for the same {len(request.source_paths or ())} selected photo(s)…"
        )
        self._start_request_preflight(request)

    def _grouping_model_is_ready(self, request: ProductionClusterRequest) -> bool:
        report = self._startup_readiness_report
        if report is None or report.execution_policy.cuda_required_unavailable:
            return False
        return bool(report.clustering_ready or set(request.embedding_models).issubset(
            getattr(report, "clustering_ready_models", ()),
        ))

    def _installed_grouping_fallback(self) -> str | None:
        report = self._startup_readiness_report
        if report is None:
            return None
        return next(iter(getattr(report, "clustering_ready_models", ())), None) or getattr(report, "grouping_fallback_model", None)

    def _continue_pending_grouping(self, *, download_approved: bool = False, use_fallback: bool = False) -> None:
        request = getattr(self, "_pending_organize_request", None)
        if request is None or self._run_request_active():
            return
        if self._pending_organize_scope_signature != self._available_photo_scope().signature:
            self._cancel_pending_organize_request()
            return
        if download_approved and (self._offline_model_downloads() or self._read_only_mode() or self._small_machine_enabled()):
            return
        if use_fallback:
            model = self._installed_grouping_fallback()
            if not model:
                return
            request = replace(request, embedding_models=[model])
        self._pending_organize_request = None
        self._pending_organize_scope_signature = ""
        self._update_workflow_readiness_notice()
        self._start_request_preflight(request, download_approved=download_approved)

    def _apply_startup_workflow_gate(self) -> None:
        """Keep model-dependent workflows disabled until local readiness is known."""

        if self._is_shutting_down or self._close_pending:
            return

        report = self._startup_readiness_report
        clustering_ready = bool(report is not None and report.clustering_ready)
        face_ready = bool(report is not None and report.face_ready)
        pending = report is None
        run_in_progress = self._run_request_active()
        clustering_tip = (
            self._startup_readiness_error
            if self._startup_readiness_error
            else (
                "Checking CUDA and downloaded clustering models…"
                if pending
                else (report.clustering_message if report is not None else "Runtime readiness is unavailable.")
            )
        )
        for button in (
            getattr(self.source_pane, "basic_run_button", None),
            getattr(self.clustering_pane, "cluster_button", None),
            self.advanced_group_button,
            getattr(self.gallery_pane, "empty_run_button", None),
            getattr(getattr(self, "photo_gallery", None), "organize_button", None),
        ):
            if not self._can_update_widget(button):
                continue
            can_run = clustering_ready and not run_in_progress
            if button is self.advanced_group_button:
                can_run = can_run and not self._organize_folder_scope().is_empty
            elif button is self.gallery_pane.empty_run_button:
                can_run = can_run and not self._available_photo_scope().is_empty
            elif button is getattr(getattr(self, "photo_gallery", None), "organize_button", None):
                selected = self.photo_gallery.selected_or_all_paths() or self._gallery_paths
                can_run = not run_in_progress and len(selected) >= 2
            button.setEnabled(can_run)
            button.setToolTip(
                clustering_tip if not clustering_ready
                else "Group the chosen folders with the current Advanced settings." if button is self.advanced_group_button
                else "Group the selected photos, or all photos in this view, with the selected local model."
            )
        if self._can_update_widget(self.faces_pane):
            self.faces_pane.set_startup_readiness(
                face_ready,
                report.face_message
                if report is not None
                else (self._startup_readiness_error or "Checking CUDA and downloaded face models…"),
            )
        elif self._can_update_widget(getattr(self, "faces_placeholder_detail", None)):
            if pending:
                self.faces_placeholder_detail.setText(
                    self._startup_readiness_error or "Checking CUDA and downloaded face models…"
                )
            elif not face_ready:
                self.faces_placeholder_detail.setText(
                    f"Face model setup is required before scanning or searching. {report.face_message}"
                )
            else:
                self.faces_placeholder_detail.setText("Face indexing, search, review, and identity tools are ready to load.")
        self._update_workflow_readiness_notice()
        self._refresh_health_badge()

    def _on_clustering_options_changed(self) -> None:
        self._clustering_options_readiness_timer.start(0)

    def _check_changed_clustering_models(self) -> None:
        """Refresh readiness when a preset or model checkbox changes the model set."""
        models = self._selected_startup_clustering_models()
        if models != self._readiness_clustering_models:
            self._begin_startup_readiness_check(clustering_models=models)

    def _clustering_ready_for_action(self) -> bool:
        report = self._startup_readiness_report
        if report is not None and report.clustering_ready:
            return True
        message = (
            "ClusterLens is still checking CUDA and downloaded clustering models."
            if report is None
            else report.clustering_message
        )
        errorBox("Organize is not ready", message)
        return False

    def _build_request(self, *, source_paths: list[str] | None = None) -> ProductionClusterRequest:
        scope = self._available_photo_scope()
        small_machine = self._small_machine_enabled()
        similarity_modes = self.clustering_pane.selected_similarity_modes()
        embedding_models = normalize_embedding_models(
            self.clustering_pane.selected_embedding_models(),
            default_model=self.settings.default_model,
            scope="production",
        )
        clustering_backends = normalize_clustering_backends(
            self.clustering_pane.selected_clustering_backends(),
            scope="production",
        )
        if small_machine:
            similarity_modes = ["semantic"]
            embedding_models = ["fast_preview"]
            clustering_backends = ["cosine-kmeans"]
        return ProductionClusterRequest(
            directory=scope.primary_root,
            embedding_models=embedding_models,
            num_clusters=int(self.clustering_pane.cluster_spinbox.value()),
            clustering_backends=clustering_backends,
            recursive=bool(self.clustering_pane.recursive_checkbox.isChecked()),
            similarity_mode=similarity_modes[0],
            similarity_modes=similarity_modes,
            outlier_policy=self.clustering_pane.outlier_combobox.currentText(),
            use_onnx=small_machine or self.clustering_pane.onnx_checkbox.isChecked(),
            reuse_result_cache=bool(self.clustering_pane.result_cache_checkbox.isChecked()),
            use_embedding_cache_lookup=small_machine or self.clustering_pane.embedding_cache_lookup_checkbox.isChecked(),
            source_roots=list(scope.roots),
            source_paths=source_paths,
            performance_profile=self._preferred_performance_profile(),
            batch_size_cpu=int(self.performance_profile.cpu_batch_size),
            batch_size_gpu=int(self.performance_profile.gpu_batch_size),
            preprocess_workers=int(self.performance_profile.embedding_preprocess_workers),
            vram_headroom_mb=int(self.performance_profile.vram_headroom_mb),
            preferred_execution_mode=self._preferred_execution_mode(),
            tag_filter=self.tags_pane.selected_filter_tags() if self.tags_pane is not None else [],
            tag_match=self.tags_pane.selected_match_mode() if self.tags_pane is not None else "Any",
            generate_cluster_meanings=False,
            generate_cluster_explanations=not small_machine,
            cluster_meaning_model="auto",
            backend_options_by_backend=self.clustering_pane.backend_options_by_backend(),
        )

    def _confirm_large_folder_if_needed(
        self,
        request: ProductionClusterRequest,
        *,
        available_memory_bytes: int = 0,
        logical_cpu_count: int = 0,
        cache_free_bytes: int = -1,
    ) -> bool:
        # Discovery is deliberately completed by the cancellable preflight job.
        # Never enumerate the source folder from this UI-thread confirmation.
        estimated = len(request.source_paths or ())
        self._large_run_cpu_only_requested = False
        available_bytes = int(available_memory_bytes or self.system_resources.available_memory_bytes or 0)
        free_cache_bytes = int(cache_free_bytes)
        constrained = bool(
            (available_bytes and available_bytes < 768 * 1024**2)
            or (free_cache_bytes >= 0 and free_cache_bytes < 1024**3)
        )
        if estimated < 50_000 and not constrained:
            return True
        cpu_only = request.preferred_execution_mode == "cpu" or getattr(self.execution_policy, "effective_mode", "") == "cpu"
        device = " on CPU" if cpu_only else ""
        message = f"Group {counted(estimated, 'photo')}{device}?"
        resources = []
        if available_bytes:
            resources.append(f"Available memory {available_bytes / 1024**3:.1f} GiB")
        if free_cache_bytes >= 0:
            resources.append(f"Free cache space {free_cache_bytes / 1024**3:.1f} GiB")
        if logical_cpu_count:
            resources.append(f"Logical CPUs {logical_cpu_count}")
        resources.extend((f"Performance profile {self._preferred_performance_profile()}", str(self.settings.cache_dir)))
        reason = "Available memory or cache space is low." if constrained else "This is a large selection."
        explanation = reason + " Grouping can take a long time. Choosing fewer photos reduces the work."
        choice = self._choose_large_run_mode(message, explanation, "\n".join(resources), cpu_only=cpu_only)
        self._large_run_cpu_only_requested = choice == "cpu"
        if choice == "subset":
            QTimer.singleShot(0, self._choose_grouping_subset)
        return choice in {"continue", "cpu"}

    def _choose_grouping_subset(self) -> None:
        """Return to the gallery for an explicit smaller grouping target."""
        if self._is_shutting_down or self._close_pending:
            return
        self.set_clustering_mode("basic")
        self.set_active_workspace("clustering")
        self.photo_gallery.table.setFocus(Qt.FocusReason.OtherFocusReason)
        self.photo_gallery.set_status("Select fewer photos, then use the grouping button.")

    def _choose_large_run_mode(self, message: str, explanation: str, details: str, *, cpu_only: bool) -> str:
        """Choose a device for this run, reduce the target, or defer grouping."""
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setWindowTitle("Group photos")
        dialog.setText(message)
        dialog.setInformativeText(explanation)
        dialog.setDetailedText(details)
        continue_button = dialog.addButton("Group on CPU" if cpu_only else "Group photos", QMessageBox.ButtonRole.AcceptRole)
        cpu_button = None if cpu_only else dialog.addButton("Use CPU for this run", QMessageBox.ButtonRole.ActionRole)
        subset_button = dialog.addButton("Choose fewer photos", QMessageBox.ButtonRole.ActionRole)
        cancel_button = dialog.addButton("Not now", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(cancel_button)
        dialog.exec()
        clicked = dialog.clickedButton()
        if clicked is subset_button:
            return "subset"
        if (cpu_button is not None and clicked is cpu_button) or (cpu_only and clicked is continue_button):
            return "cpu"
        return "continue" if clicked is continue_button else "cancel"

    def _request_for_confirmed_large_run(self, request: ProductionClusterRequest) -> ProductionClusterRequest:
        """Apply the user's per-run CPU choice without changing saved runtime settings."""

        if not self._large_run_cpu_only_requested:
            return request
        return replace(request, preferred_execution_mode="cpu")

    def run_clustering(self, *, tag_filtered: bool = False) -> None:
        is_organize = self._active_workspace == "clustering" and not tag_filtered
        advanced_folder_run = is_organize and self._clustering_mode == "advanced"
        folder_scope = self._organize_folder_scope() if advanced_folder_run else self._available_photo_scope()
        if folder_scope.is_empty:
            if advanced_folder_run and self._advanced_folder_target:
                self.photo_gallery.set_grouping_stage("Folder unavailable. Choose a folder to group.")
            self.footer_bar.set_status("Choose an available photo folder to group photos.")
            return
        if is_organize and not advanced_folder_run:
            self.run_gallery_organize()
            return
        if not self._clustering_ready_for_action():
            return
        if self._run_request_active():
            errorBox("Busy", "A production clustering run is already active.")
            return
        if self._storage_clear_job is not None:
            errorBox("Busy", "Wait for storage cleanup to finish before starting a new clustering run.")
            return
        try:
            request = replace(
                self._build_request(),
                directory=folder_scope.primary_root,
                source_roots=list(folder_scope.roots),
            )
            if not tag_filtered:
                request = replace(request, tag_filter=[], tag_match="Any")
        except Exception as exc:
            LOGGER.exception("Failed to build clustering request")
            errorBox("Organize could not start", str(exc))
            return
        self._start_request_preflight(request)

    def recluster_selected_cluster(self) -> None:
        if not self._clustering_ready_for_action():
            return
        if self._run_request_active():
            errorBox("Busy", "A production clustering run is already active.")
            return
        if self._storage_clear_job is not None:
            errorBox("Busy", "Wait for storage cleanup to finish before starting a new clustering run.")
            return
        target = self.cluster_pane.current_selection_target()
        if target is None or len(target.paths) < 2:
            errorBox("Select a cluster", "Choose a cluster with at least two images first.")
            return
        request = self._build_request(source_paths=list(target.paths))
        request = self._prepare_request_model_downloads(request)
        if request is None:
            return
        if not self._start_request_with_assets(request, run_origin="recluster"):
            errorBox("Busy", "A production clustering run is already active.")

    def _prepare_request_model_downloads(self, request: ProductionClusterRequest) -> ProductionClusterRequest | None:
        if request.performance_profile == SMALL_MACHINE_PROFILE:
            if self.model_asset_service.find_bundle("fast_preview") is None:
                self.photo_gallery.set_status("Small machine needs the Fast Preview CPU ONNX asset. Open Clustering Models to locate model assets.")
                return None
            return replace(request, allow_model_downloads=False, use_onnx=True)
        plan = self.model_asset_service.build_download_plan(
            request.embedding_models,
            generate_cluster_meanings=bool(request.generate_cluster_meanings),
            requested_meaning_model=request.cluster_meaning_model,
        )
        if not plan.requires_download:
            use_bundled_onnx = any(self.model_asset_service.find_bundle(model_name) is not None for model_name in request.embedding_models)
            return replace(request, allow_model_downloads=False, use_onnx=bool(request.use_onnx or use_bundled_onnx))

        if self._offline_model_downloads():
            LOGGER.info("Offline model mode is enabled; using bundled/local fallback for missing models: %s", plan.unavailable_items)
            self.footer_bar.set_status("Offline model mode enabled. Using bundled/local fallback.")
            self._set_activity("Offline model fallback")
        elif confirmBox("Model download required", self._model_download_prompt_text(plan), parent=self):
            self.footer_bar.set_status("Model download approved. It will appear in Jobs and can be cancelled safely.")
            self._set_activity("Model download approved")
            return replace(request, allow_model_downloads=True)

        safe_models = list(plan.runnable_without_download)
        fallback_model = plan.bundled_fallback_model
        if not safe_models and fallback_model:
            safe_models = [fallback_model]
        if not safe_models:
            errorBox(
                "No bundled fallback model",
                (
                    "The selected run needs model files that are not bundled and no bundled fallback model was found.\n\n"
                    "Allow the download, or package at least the Fast Preview ONNX bundle with the final binary."
                ),
            )
            return None

        disabled_meanings = bool(request.generate_cluster_meanings and plan.meaning_requires_download)
        fallback_request = replace(
            request,
            embedding_models=safe_models,
            use_onnx=True,
            allow_model_downloads=False,
            generate_cluster_meanings=bool(request.generate_cluster_meanings and not disabled_meanings),
        )
        status = f"Download declined. Running with bundled/local model(s): {', '.join(safe_models)}."
        if disabled_meanings:
            status += " Advanced Cluster Meaning naming is disabled for this run."
        self.footer_bar.set_status(status)
        self._set_activity("Using bundled/local fallback")
        LOGGER.info(
            "Model downloads declined; requested=%s fallback=%s disabled_meanings=%s missing=%s",
            request.embedding_models,
            safe_models,
            disabled_meanings,
            plan.unavailable_items,
        )
        return fallback_request

    def _model_download_prompt_text(self, plan: ModelDownloadPlan) -> str:
        lines = [
            "The selected run needs model files that are not bundled with this build.",
            f"Requested models: {', '.join(plan.requested_models)}",
            "",
            "Required downloads:",
        ]
        for item in self._model_download_items_for_plan(plan):
            source = MODEL_SOURCE_LABELS.get(item.model_name, "external model weights")
            asset_kind = "image weights + text tokenizer" if item.require_text else "image weights"
            lines.append(f"- {item.model_name} ({asset_kind}): {source}")
        lines.extend(
            [
                "",
                f"Download location: {self.settings.cache_dir}",
                "If you choose No, the app will run only with already local or bundled model assets.",
            ]
        )
        if plan.runnable_without_download:
            lines.append(f"Available without download: {', '.join(plan.runnable_without_download)}")
        if plan.bundled_fallback_model:
            lines.append(f"Bundled fallback: {model_label(plan.bundled_fallback_model)}")
        else:
            lines.append("Bundled fallback: none found")
        lines.append("Downloads are deduplicated, resumable in the shared cache, visible in Jobs, and cancellable.")
        lines.append("Fallback policy: declining uses available local/bundled models and disables unavailable advanced naming.")
        lines.append("")
        lines.append("Allow the download now?")
        return "\n".join(lines)

    @staticmethod
    def _model_download_items_for_plan(plan: ModelDownloadPlan) -> tuple[ModelDownloadItem, ...]:
        items = [ModelDownloadItem(model_name, False) for model_name in plan.models_requiring_download]
        if plan.meaning_requires_download and plan.meaning_model:
            items.append(ModelDownloadItem(plan.meaning_model, True))
        return normalize_model_download_items(items)

    def cancel_clustering(self) -> None:
        if self._preflight_job is not None:
            self._cancel_request_preflight()
            return
        if self._model_download_job_id is not None:
            self.work_coordinator.cancel(self._model_download_job_id)
            return
        if self._active_job_id is not None:
            self.work_coordinator.cancel(self._active_job_id)
            return
        self.session_controller.cancel()

    def cancel_active_work(self) -> None:
        """Cancel the most recent visible foreground Job before clustering."""

        active = self.job_manager.most_recent_active(foreground_only=True)
        if active is not None and active.cancellable:
            self.job_manager.cancel(active.job_id)
            return
        self.cancel_clustering()

    def _start_request_with_assets(self, request: ProductionClusterRequest, *, run_origin: str) -> bool:
        if not request.allow_model_downloads:
            return self._start_request(request, run_origin=run_origin)

        plan = self.model_asset_service.build_download_plan(
            request.embedding_models,
            generate_cluster_meanings=bool(request.generate_cluster_meanings),
            requested_meaning_model=request.cluster_meaning_model,
        )
        items = self._model_download_items_for_plan(plan)
        if not items:
            return self._start_request(replace(request, allow_model_downloads=False), run_origin=run_origin)
        if self._model_download_job_id is not None or self.model_download_controller.is_running():
            return False

        # Network access and model initialization are deliberately completed in
        # a separate killable process. The clustering worker itself is offline.
        self._pending_model_download_run = (replace(request, allow_model_downloads=False), str(run_origin))
        self._set_running_state(True)
        if self._queue_model_download(items):
            return True
        self._pending_model_download_run = None
        self._set_running_state(False)
        return False

    def _start_request(self, request: ProductionClusterRequest, *, run_origin: str) -> bool:
        # Runtime/provider probing is owned by the cancellable Startup
        # readiness job.  Starting a run consumes that immutable snapshot and
        # must never import Torch/ONNX or create a provider on the Qt thread.
        report = self._startup_readiness_report
        policy = getattr(report, "execution_policy", None) or self.execution_policy
        requested_mode = str(request.preferred_execution_mode or "auto").strip().lower()
        if (
            str(getattr(policy, "preferred_mode", "auto") or "auto").strip().lower() != requested_mode
            and requested_mode != "cpu"
        ):
            message = "Runtime settings changed. Wait for the background readiness check, then retry."
            self.footer_bar.set_status(message)
            self._set_activity("Runtime checking…")
            self._begin_startup_readiness_check()
            return False
        self.execution_policy = policy
        if policy.cuda_required_unavailable and requested_mode != "cpu":
            message = policy.error or policy.reason or "CUDA was requested, but no compatible CUDA runtime is available."
            self.footer_bar.set_status(message)
            self._set_activity("CUDA unavailable")
            errorBox("CUDA unavailable", message)
            return False
        self.current_run_origin = str(run_origin or "folder")
        self._active_grouping_target = tuple(request.source_paths or ()) if request.automatic_grouping else ()
        self._update_workflow_readiness_notice()
        self._active_cluster_directory = str(request.directory or "")
        self._active_cluster_roots = tuple(request.source_roots or ())
        self._active_submitted_photo_count = len(request.source_paths or ())
        self._grouping_folder_caption = (
            self._folder_run_caption(self._active_cluster_roots) if self.current_run_origin == "folder" else ""
        )
        self._active_cluster_scope_signature = (
            PathScope.from_paths(request.source_roots, resolve_symlinks=False).signature
            if request.source_roots
            else ""
        )
        self.current_tag_filter = tuple(request.tag_filter)
        self.current_tag_match = request.tag_match or "Any"
        self._cancel_cluster_tag_context_refresh()
        self._main_gallery_context_overrides = {}
        self.cluster_data = {}
        self.membership_by_image = {}
        self.metrics_by_backend = {}
        self.cluster_explanations = {}
        self.cluster_meanings = {}
        self.cluster_tag_summaries = {}
        self.image_tags_by_path = {}
        self.gallery_extra_context_by_path = {}
        self.last_run_metrics = {}
        self.cluster_pane.update_clusters(
            {},
            membership_by_image={},
            metrics_by_backend={},
            cluster_summaries={},
            cluster_explanations={},
            cluster_meanings={},
        )
        self.gallery_pane.set_membership_context({}, {})
        self.gallery_pane.update_gallery([])
        self._sync_advanced_organize_controls()
        self.gallery_pane.inspector_context_provider = self._main_gallery_context_for_path
        self.footer_bar.set_metrics("")
        self.footer_bar.set_status("Preparing clustering run...")
        self._set_activity("Preparing clustering run...")
        source_reads = tuple(request.source_paths or request.source_roots or ([request.directory] if request.directory else ()))
        preferred_mode = str(request.preferred_execution_mode or "auto").strip().lower()
        uses_gpu = preferred_mode != "cpu" and policy.uses_cuda

        def _start(job_id: int, use_cpu_fallback: bool) -> None:
            self._coordinated_process_job_ids.add(job_id)
            self._active_job_id = job_id
            started_request = replace(request, preferred_execution_mode="cpu") if use_cpu_fallback else request
            if not self.session_controller.start(started_request):
                self._active_job_id = None
                self.work_coordinator.finish(
                    job_id,
                    status="failed",
                    error="The clustering worker could not start.",
                )

        job_id = self.work_coordinator.submit(
            JobSpec(
                "Organizing photos",
                origin="Organize",
                uses_gpu=uses_gpu,
                cpu_fallback=uses_gpu and preferred_mode == "auto",
                source_reads=source_reads,
                data_home_write=True,
                model_cache_read=True,
            ),
            _start,
            cancel=self.session_controller.cancel,
        )
        state = self.job_manager.get(job_id)
        accepted = state is not None and state.status in {"queued", "running", "cancelling"}
        if accepted:
            self._coordinated_process_job_ids.add(job_id)
            self._active_job_id = job_id
            self._set_running_state(True)
        else:
            self._coordinated_process_job_ids.discard(job_id)
            self._active_job_id = None
        return accepted

    def _run_request_active(self) -> bool:
        return (
            self.session_controller.is_running()
            or self._active_job_id is not None
            or self._preflight_job is not None
            or self._model_download_job_id is not None
            or self.model_download_controller.is_running()
        )

    def _background_runtime_work_active(self) -> bool:
        return any(
            (
                self._run_request_active(),
                self._tag_context_job is not None,
                self._storage_usage_job is not None,
                self._storage_clear_job is not None,
                self.model_download_controller.is_running(),
            )
        )

    def _update_footer_storage_state(self) -> None:
        if not self._can_update_widget(getattr(self, "footer_bar", None)):
            return
        reason = (
            "Unavailable while clustering, tag refresh, or another background runtime task is active."
            if self._background_runtime_work_active()
            else ""
        )
        self.footer_bar.set_clear_storage_enabled(not self._background_runtime_work_active(), reason=reason)

    def _start_request_preflight(
        self, request: ProductionClusterRequest, *, download_approved: bool = False, resources_confirmed: bool = False,
    ) -> None:
        self._cancel_request_preflight()
        self._update_workflow_readiness_notice()
        self._preflight_generation += 1
        generation = self._preflight_generation
        scope_signature = self._available_photo_scope().signature
        self._set_running_state(True)
        self._grouping_folder_caption = (
            self._folder_run_caption(request.source_roots) if not request.automatic_grouping and not request.tag_filter else ""
        )
        self.footer_bar.set_status("Scanning selected photo folders…")
        self._show_grouping_progress("Checking photos…", -1)
        if self._active_workspace == "clustering":
            self._set_activity("Preparing clustering run...")
        self._update_footer_storage_state()
        request_copy = replace(request)
        source_admission_policy = self._source_admission_policy()

        def _run(progress, cancel_check):
            from app.services.discovery import ImageDiscoveryService
            from app.services.embedding_index import EmbeddingIndexService

            if request_copy.automatic_grouping:
                paths = tuple(dict.fromkeys(request_copy.source_paths or ()))
                if len(paths) < 2:
                    raise ValueError("Choose at least two photos before grouping.")
                scope = PathScope.from_paths(request_copy.source_roots)
                fingerprints = []
                unavailable = []
                for index, path in enumerate(paths, start=1):
                    raise_if_cancelled(cancel_check)
                    try:
                        stat_result = Path(path).stat() if scope.contains(path) else None
                        if stat_result is None or not S_ISREG(stat_result.st_mode):
                            unavailable.append(path)
                        elif source_admission_policy.decide(path, stat_result=stat_result).admitted:
                            fingerprints.append((path, int(stat_result.st_mtime_ns), int(stat_result.st_size)))
                        else:
                            unavailable.append(path)
                    except OSError:
                        unavailable.append(path)
                    if index == len(paths) or index % 128 == 0:
                        progress(index * 100 // len(paths), f"Checked {index:,} of {len(paths):,} photos")
                resources = detect_system_resources()
                return PreparedRunPayload(
                    request=replace(
                        request_copy, source_paths=[entry[0] for entry in fingerprints],
                        source_fingerprints=fingerprints,
                        source_snapshot_key=EmbeddingIndexService.build_snapshot_key_from_fingerprints(sorted(fingerprints)),
                    ),
                    run_origin="gallery", discovered_count=len(paths), matched_count=len(fingerprints),
                    available_memory_bytes=resources.available_memory_bytes, logical_cpu_count=resources.logical_cpu_count,
                    cache_free_bytes=_cache_volume_free_bytes(self.settings.cache_dir), unavailable_paths=tuple(unavailable),
                )
            progress(-1, "Scanning active roots...")
            discovery_service = ImageDiscoveryService(admission_policy=source_admission_policy)
            if request_copy.source_roots:
                discovered = discovery_service.discover_roots_result(
                    list(request_copy.source_roots),
                    recursive=bool(request_copy.recursive),
                    progress_callback=progress,
                    cancel_check=cancel_check,
                )
            else:
                discovered = discovery_service.discover_result(
                    request_copy.directory,
                    recursive=bool(request_copy.recursive),
                    progress_callback=progress,
                    cancel_check=cancel_check,
                )
            raise_if_cancelled(cancel_check)
            if discovered.unavailable_roots:
                names = ", ".join(Path(root).name or root for root in discovered.unavailable_roots)
                raise ValueError(f"Folder unavailable · {names}. Choose an available folder and try again.")
            discovered_count = int(discovered.image_count)
            preflight_resources = detect_system_resources()
            if discovered_count == 0:
                raise ValueError("No images were discovered in the active roots.")
            progress(10, f"Active-root scan complete: {discovered_count} image(s) discovered.")

            if not request_copy.tag_filter:
                requested_paths = tuple(request_copy.source_paths or ())
                source_paths = list(discovered.paths)
                source_fingerprints = list(discovered.fingerprints)
                if requested_paths:
                    requested_set = set(requested_paths)
                    source_paths = [path for path in discovered.paths if path in requested_set]
                    source_fingerprints = [fingerprint for fingerprint in discovered.fingerprints if fingerprint[0] in requested_set]
                    if len(source_paths) != len(requested_set):
                        raise ValueError(
                            "One or more selected photos are no longer available in the active roots. "
                            "Refresh the folder, review the selection, and try again."
                        )
                    if len(source_paths) < 2:
                        raise ValueError("Select at least two available photos before organizing.")
                snapshot_key = (
                    EmbeddingIndexService.build_snapshot_key_from_fingerprints(source_fingerprints)
                    if requested_paths
                    else discovered.snapshot_key
                )
                return PreparedRunPayload(
                    request=replace(
                        request_copy,
                        source_paths=source_paths,
                        source_fingerprints=source_fingerprints,
                        source_snapshot_key=snapshot_key,
                    ),
                    run_origin="gallery" if requested_paths else "folder",
                    discovered_count=discovered_count,
                    matched_count=len(source_paths),
                    available_memory_bytes=preflight_resources.available_memory_bytes,
                    logical_cpu_count=preflight_resources.logical_cpu_count,
                    cache_free_bytes=_cache_volume_free_bytes(self.settings.cache_dir),
                )

            def _tag_progress(value: int, status: str) -> None:
                mapped = 10 + int(max(0, min(100, value)) * 0.65)
                progress(mapped, status)

            tags_by_path = self.image_tag_service.load_tags_for_paths(
                list(discovered.paths),
                progress_callback=_tag_progress,
                cancel_check=cancel_check,
            )

            def _filter_progress(value: int, status: str) -> None:
                mapped = 75 + int(max(0, min(100, value)) * 0.25)
                progress(mapped, status)

            source_paths = self.image_tag_service.select_paths_by_tags(
                list(discovered.paths),
                request_copy.tag_filter,
                request_copy.tag_match,
                tags_by_path=tags_by_path,
                progress_callback=_filter_progress,
                cancel_check=cancel_check,
            )
            matched_count = len(source_paths)
            if matched_count < 2:
                raise ValueError("Not enough tagged images match the current tag filter.")
            progress(100, f"Tag filter ready: {matched_count} of {discovered_count} image(s) matched.")
            source_set = set(source_paths)
            source_fingerprints = [
                fingerprint for fingerprint in discovered.fingerprints if fingerprint[0] in source_set
            ]
            snapshot_key = EmbeddingIndexService.build_snapshot_key_from_fingerprints(source_fingerprints)
            return PreparedRunPayload(
                request=replace(
                    request_copy,
                    source_paths=source_paths,
                    source_fingerprints=source_fingerprints,
                    source_snapshot_key=snapshot_key,
                ),
                run_origin="tag_filter",
                discovered_count=discovered_count,
                matched_count=matched_count,
                available_memory_bytes=preflight_resources.available_memory_bytes,
                logical_cpu_count=preflight_resources.logical_cpu_count,
                cache_free_bytes=_cache_volume_free_bytes(self.settings.cache_dir),
            )

        job = AsyncJob(_run)
        self._preflight_job = job
        thread_holder: dict[str, object | None] = {"thread": None}

        def _current_generation() -> bool:
            return generation == self._preflight_generation

        def _cleanup() -> None:
            thread = thread_holder.get("thread")
            if thread is not None:
                self._release_async_refs(job, thread)
            if self._preflight_thread is thread:
                self._preflight_thread = None
            if self._preflight_job is job:
                self._preflight_job = None
            self._update_footer_storage_state()

        def _done(payload: object) -> None:
            if not _current_generation() or not isinstance(payload, PreparedRunPayload):
                _cleanup()
                return
            preflight_job_id = self._preflight_job_id
            self._preflight_job_id = None
            if preflight_job_id is not None:
                self.job_manager.finish(preflight_job_id, status="finished")
            if payload.unavailable_paths and not self._confirm_remaining_grouping_photos(payload):
                self.photo_gallery.set_grouping_stage("Grouping stopped. Some selected photos are unavailable.")
                self._set_running_state(False)
                _cleanup()
                return
            if not resources_confirmed and not self._confirm_large_folder_if_needed(
                payload.request,
                available_memory_bytes=payload.available_memory_bytes,
                logical_cpu_count=payload.logical_cpu_count,
                cache_free_bytes=payload.cache_free_bytes,
            ):
                self.footer_bar.set_status("Organizing was cancelled before analysis.")
                self.photo_gallery.set_grouping_stage("Grouping cancelled.")
                self._set_activity("Cancelled")
                self._set_running_state(False)
                _cleanup()
                return
            run_cpu_only = self._large_run_cpu_only_requested
            selected_request = self._request_for_confirmed_large_run(payload.request)
            self._large_run_cpu_only_requested = False
            current_scope = self._available_photo_scope()
            if (
                selected_request.automatic_grouping and scope_signature != current_scope.signature
                or not set(selected_request.source_roots).issubset(current_scope.roots)
            ):
                self.photo_gallery.set_grouping_stage("A grouping folder is unavailable. Choose photos and group again.")
                self._set_running_state(False)
                _cleanup()
                return
            prepared_request = (
                replace(selected_request, allow_model_downloads=True)
                if download_approved else self._prepare_request_model_downloads(selected_request)
            )
            if prepared_request is None:
                self._set_running_state(False)
                _cleanup()
                return
            if payload.run_origin == "tag_filter":
                self.footer_bar.set_status(
                    f"Tag filter ready: {payload.matched_count} of {payload.discovered_count} image(s) matched. Starting clustering..."
                )
            else:
                self.footer_bar.set_status(
                    f"Folder ready: {payload.discovered_count} image(s). Starting clustering..."
                )
            if run_cpu_only:
                self.footer_bar.set_status("Starting this run CPU only; CUDA and VRAM will not be used.")
            self._set_activity("Starting worker...")
            started = self._start_request_with_assets(prepared_request, run_origin=payload.run_origin)
            if not started:
                self.footer_bar.set_status("Organizing could not start because another run is active.")
                self.photo_gallery.set_grouping_stage("Grouping could not start. See Jobs for details.")
                self._set_activity("Idle")
                self._set_running_state(False)
            _cleanup()

        def _failed(message: str) -> None:
            if not _current_generation():
                _cleanup()
                return
            preflight_job_id = self._preflight_job_id
            self._preflight_job_id = None
            if preflight_job_id is not None:
                self.job_manager.finish(preflight_job_id, status="failed", error=message)
            self.footer_bar.set_status(f"Organizing could not start: {message}")
            self.photo_gallery.set_grouping_stage(f"Grouping could not start. {message}")
            self._set_activity("Preflight failed")
            self._set_running_state(False)
            if not request_copy.automatic_grouping and not message.startswith("Folder unavailable"):
                errorBox("Organize could not start", message)
            _cleanup()

        def _cancelled() -> None:
            if not _current_generation():
                _cleanup()
                return
            preflight_job_id = self._preflight_job_id
            self._preflight_job_id = None
            if preflight_job_id is not None:
                self.job_manager.finish(preflight_job_id, status="cancelled")
            self.footer_bar.set_status("Clustering preparation cancelled.")
            self._show_grouping_cancelled(request_copy.source_roots)
            self._set_activity("Cancelled")
            self._set_running_state(False)
            _cleanup()

        def _progress(value: int, status: str) -> None:
            if _current_generation():
                self._on_preflight_progress(self._preflight_job_id, value, status)

        job.progress.connect(_progress)
        job.completed.connect(_done)
        job.failed.connect(_failed)
        job.cancelled.connect(_cancelled)
        def _launch(_use_cpu_fallback: bool = False) -> None:
            thread = start_job_in_thread(job)
            thread_holder["thread"] = thread
            self._preflight_thread = thread
            self._retain_async_refs(job, thread)

        self._preflight_job_id = self._submit_app_async_job(
            job,
            JobSpec(
                "Preparing photo organization",
                origin="Organize",
                io_bound=True,
                source_reads=tuple(request_copy.source_roots or ([request_copy.directory] if request_copy.directory else ())),
                data_home_read=bool(request_copy.tag_filter),
            ),
            _launch,
        )
        self._update_footer_storage_state()

    def _cancel_request_preflight(self) -> None:
        job = self._preflight_job
        thread = self._preflight_thread
        self._retain_async_refs(job, thread)
        self._preflight_job = None
        self._preflight_thread = None
        if job is None:
            return
        self._cancel_app_async_job(job)
        self._update_footer_storage_state()

    @staticmethod
    def _folder_run_caption(roots: list[str] | tuple[str, ...]) -> str:
        if len(roots) == 1:
            return Path(roots[0]).name or roots[0]
        return counted(len(roots), "folder") if roots else ""

    def _show_grouping_progress(self, stage: str, progress: int) -> None:
        caption = self._grouping_folder_caption
        self.photo_gallery.set_grouping_stage(f"{caption} · {stage}" if caption else stage, progress)

    def _on_preflight_progress(self, job_id: int | None, value: int, status: str) -> None:
        self._show_grouping_progress("Checking photos…", value)
        if self._active_workspace == "clustering":
            self._set_activity(status)
        if job_id is not None:
            self.job_manager.update(job_id, progress=value, text=status)

    def _confirm_remaining_grouping_photos(self, payload: PreparedRunPayload) -> bool:
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Selected photos unavailable")
        dialog.setText(
            f"{counted(len(payload.unavailable_paths), 'photo')} unavailable. "
            f"{counted(payload.matched_count, 'photo')} ready to group."
        )
        dialog.setInformativeText("Photos may have moved, been deleted, or been excluded by source filters.")
        paths = list(payload.unavailable_paths[:40])
        if len(payload.unavailable_paths) > len(paths):
            paths.append(f"… and {len(payload.unavailable_paths) - len(paths):,} more")
        dialog.setDetailedText("\n".join(paths))
        cancel = dialog.addButton("Cancel" if payload.matched_count >= 2 else "Close", QMessageBox.ButtonRole.RejectRole)
        proceed = None
        if payload.matched_count >= 2:
            proceed = dialog.addButton(f"Group the remaining {payload.matched_count:,}", QMessageBox.ButtonRole.AcceptRole)
        dialog.setDefaultButton(cancel)
        dialog.exec()
        return proceed is not None and dialog.clickedButton() is proceed

    def _restore_active_roots(self) -> tuple[str, ...]:
        raw_value = self.settings_store.value("workspace/active_roots", None)
        roots: list[str] = []
        if isinstance(raw_value, (list, tuple)):
            roots = [str(value) for value in raw_value if str(value or "").strip()]
        elif str(raw_value or "").strip():
            try:
                payload = json.loads(str(raw_value))
                if isinstance(payload, list):
                    roots = [str(value) for value in payload if str(value or "").strip()]
            except (TypeError, ValueError):
                roots = [str(raw_value)]
        if not roots:
            legacy = str(self.settings_store.value("workspace/selected_folder", "") or "").strip()
            if legacy:
                roots = [legacy]
        return PathScope.from_paths(roots, resolve_symlinks=False).roots

    def _update_scope_summary(self, scope: PathScope) -> None:
        if scope.is_empty:
            text = "No folder selected"
            tooltip = "Choose one or more photo folders to browse and search."
        elif len(scope.roots) == 1:
            text = Path(scope.primary_root).name or scope.primary_root
            tooltip = scope.primary_root
        else:
            text = counted(len(scope.roots), "folder")
            tooltip = "\n".join(scope.roots)
        self._set_scope_header_text(text, tooltip)
        self.current_folder_label.setText(text)
        self.current_folder_label.setToolTip(tooltip)
        self.footer_bar.set_selected_folder(text)

    def _set_scope_header_text(self, text: str, tooltip: str) -> None:
        metrics = self.scope_summary_label.fontMetrics()
        width = metrics.horizontalAdvance("Folder unavailable · MMMMMMMMMM")
        self.scope_summary_label.setText(metrics.elidedText(text, Qt.TextElideMode.ElideRight, width))
        self.scope_summary_label.setToolTip(tooltip)

    def _sync_scope_strip_visibility(self) -> None:
        self.workspace_subnav_row.setVisible(any(
            not control.isHidden() for control in (
                self.workspace_subnav, self.scope_summary_label, self.performance_badge, self.recover_operation_button,
            )
        ))

    def _on_directory_changed(self, directory: str) -> None:
        """Compatibility entry point for older callers that set one folder."""

        self.source_pane.set_active_roots([directory] if str(directory or "").strip() else ())

    def _on_active_scope_changed(self, value: object) -> None:
        scope = value if isinstance(value, PathScope) else PathScope.from_paths(value if isinstance(value, (list, tuple, set)) else ())
        if scope.roots and self._workspace_group(self._active_workspace) == "library" and not self._restore_active_roots():
            self._workspace_sections["library"] = "all_photos"
            self.settings_store.setValue("workspace/library_section", "all_photos")
        self.settings_store.setValue("workspace/active_roots", json.dumps(list(scope.roots)))
        self.settings_store.setValue("workspace/selected_folder", scope.primary_root)
        changed_history = False
        for root in scope.roots:
            changed_history = self.recent_folder_history.record_verified(root) or changed_history
        if changed_history:
            self._refresh_recent_folder_menus()
        self._show_unavailable_photo_roots(tuple(root for root in self._unavailable_photo_roots if root in scope.roots))
        if scope.is_empty or self._packaged_launch_smoke:
            self._folder_probe_timer.stop()
        else:
            self._folder_probe_timer.start()
        self._invalidate_photo_scope_views()
        self._load_gallery_scope(scope)
        self._apply_startup_workflow_gate()
        self._refresh_workspace_ui()

    def _available_photo_scope(self) -> PathScope:
        """Return the current scope used by photo queries and workflows."""
        active = self.source_pane.active_scope
        return PathScope(tuple(root for root in active.roots if root not in self._unavailable_photo_roots))

    def _invalidate_photo_scope_views(self, *, clear_stale: bool = False) -> None:
        self._pending_face_review_paths = ()
        self._guided_review_requested = False
        self._managed_person_request = ""
        self._photo_set_route = None
        self._cancel_pending_organize_request()
        self.photo_gallery.set_grouping_stage("")
        self.photo_gallery.set_photo_set_route()
        if self.faces_pane is not None:
            self.faces_pane.active_scope_changed()
        if self.names_pane is not None:
            self.names_pane.active_scope_changed()
        if self.tags_pane is not None and self._active_workspace == "tags":
            self.tags_pane.refresh()
        if self.library_pane is not None:
            self.library_pane.active_scope_changed(clear_stale=clear_stale)
        self.people_workflow.scope_changed(self._available_photo_scope())

    def _check_photo_folder_availability(self) -> None:
        """Probe directory access off the UI thread, with one check in flight."""
        scope = self.source_pane.active_scope
        if self._is_shutting_down or scope.is_empty or self._folder_probe_job is not None:
            return
        generation = self._gallery_discovery_generation

        def _run(_progress, cancel):
            unavailable = []
            for root in scope.roots:
                raise_if_cancelled(cancel)
                if not photo_root_is_available(root):
                    unavailable.append(root)
            return tuple(unavailable)

        def cleanup(*_args):
            self._folder_probe_job = None
            self._folder_probe_thread = None

        def publish(roots):
            if self._is_shutting_down or generation != self._gallery_discovery_generation:
                return
            if roots != self._unavailable_photo_roots:
                self._apply_photo_folder_availability(roots)

        job = AsyncJob(_run)
        self._folder_probe_job = job
        job.completed.connect(publish)
        job.completed.connect(cleanup)
        job.failed.connect(cleanup)
        job.cancelled.connect(cleanup)
        # A blocked photo workload must not delay detection of a disconnected source.
        thread = start_job_in_thread(job)
        self._folder_probe_thread = thread
        self._retain_async_refs(job, thread)
        thread.finished.connect(lambda: self._release_async_refs(job, thread))

    def _apply_photo_folder_availability(self, roots: tuple[str, ...], *, rediscover: bool = True) -> None:
        """Clear stale derived views and cancel work when selected folders disconnect."""
        newly_unavailable = tuple(root for root in roots if root not in self._unavailable_photo_roots)
        self._show_unavailable_photo_roots(roots)
        available = self._available_photo_scope()
        retained = tuple(
            path for path in self._gallery_paths
            if any(normalized_path_is_within_scope(path, root) for root in available.roots)
        )
        if newly_unavailable:
            self.work_coordinator.cancel_for_unavailable_sources(
                newly_unavailable, skip_job_id=self._latest_photo_discovery_job_id,
            )
            self._cancel_request_preflight()
            self._cancel_pending_organize_request()
            self._pending_model_download_run = None
            self._cancel_cluster_tag_context_refresh()
            self.cluster_data = {}
            self.membership_by_image = {}
            self.metrics_by_backend = {}
            self.cluster_explanations = {}
            self.cluster_meanings = {}
            self.cluster_tag_summaries = {}
            self.cluster_pane.update_clusters({})
            self.gallery_pane.set_membership_context({}, {})
            self.gallery_pane.update_gallery([])
            self._main_gallery_context_overrides = {}
        self._invalidate_photo_scope_views(clear_stale=bool(newly_unavailable))
        if self._advanced_folder_target in newly_unavailable:
            name = Path(self._advanced_folder_target).name
            self.photo_gallery.set_grouping_stage(f"Folder unavailable · {name}. Choose a folder to group.")
        self._sync_advanced_organize_controls()
        self._apply_startup_workflow_gate()
        if rediscover:
            self._load_gallery_scope(self.source_pane.active_scope, retained_paths=retained, preserve_index_jobs=True)

    def _load_gallery_folder(self, directory: str) -> None:
        """Compatibility wrapper for focused legacy callers/tests."""

        self._load_gallery_scope(PathScope.from_paths([directory], resolve_symlinks=False))

    def _load_gallery_scope(
        self, scope: PathScope, *, retained_paths: tuple[str, ...] = (), preserve_index_jobs: bool = False,
    ) -> None:
        """Discover the active-root union in a worker without blocking Qt."""
        self._gallery_discovery_generation += 1
        generation = self._gallery_discovery_generation
        if self._latest_photo_discovery_job_id is not None:
            self.job_manager.set_action(self._latest_photo_discovery_job_id)
            self._latest_photo_discovery_job_id = None
        previous = self._gallery_discovery_job
        if previous is not None:
            self._cancel_app_async_job(previous)
        self._gallery_paths = list(retained_paths)
        self._gallery_snapshot_key = ""
        self.source_pane.set_root_discovery_counts({})
        self.library_pane.begin_folder_discovery(
            scope, retained_paths=retained_paths, unavailable_roots=self._unavailable_photo_roots,
            preserve_index_jobs=preserve_index_jobs,
        )
        if scope.is_empty:
            self.photo_gallery.set_empty_state("Choose active roots to show their photos.")
            return
        if retained_paths:
            self.photo_gallery.set_sections(
                [GallerySection("all", retained_paths, kind="all", title="Available photos")],
                status=counted(len(retained_paths), "photo"),
            )
        else:
            self.photo_gallery.set_loading_state(f"Finding photos in {len(scope.roots)} active root(s)…")
        source_admission_policy = self._source_admission_policy()

        def _run(progress, cancel_check):
            from app.services.discovery import ImageDiscoveryService

            result = ImageDiscoveryService(admission_policy=source_admission_policy).discover_roots_result(
                list(scope.roots),
                recursive=True,
                progress_callback=progress,
                cancel_check=cancel_check,
                on_photo_batch=lambda paths: self.photo_discovery_batch.emit(generation, paths),
            )
            sections: list[GallerySection] = []
            for root in scope.roots:
                root_scope = PathScope.from_paths([root])
                paths: list[str] = []
                for index, path in enumerate(result.paths):
                    if index % 256 == 0:
                        raise_if_cancelled(cancel_check)
                    if root_scope.contains(path):
                        paths.append(path)
                if paths:
                    sections.append(
                        GallerySection(f"root:{root}", tuple(paths), kind="all", title=Path(root).name or root)
                    )
            admitted = {path for section in sections for path in section.paths}
            return replace(
                result, paths=tuple(path for path in result.paths if path in admitted),
                fingerprints=tuple(record for record in result.fingerprints if record[0] in admitted),
            ), tuple(sections)

        job = AsyncJob(_run)
        self._gallery_discovery_job = job
        thread_holder: dict[str, object | None] = {"thread": None}

        def _cleanup() -> None:
            thread = thread_holder["thread"]
            self._release_async_refs(job, thread)
            if self._gallery_discovery_thread is thread:
                self._gallery_discovery_thread = None
            if self._gallery_discovery_job is job:
                self._gallery_discovery_job = None

        discovery_job_id: int | None = None

        def _finished(payload) -> None:
            if generation != self._gallery_discovery_generation or self._is_shutting_down:
                return
            result, sections = payload
            if result.unavailable_roots != self._unavailable_photo_roots:
                self._apply_photo_folder_availability(result.unavailable_roots, rediscover=False)
            counts = dict.fromkeys(scope.roots, 0)
            counts.update((section.section_id.removeprefix("root:"), len(section.paths)) for section in sections)
            self.source_pane.set_root_discovery_counts(counts)
            if discovery_job_id is not None:
                if result.unavailable_roots:
                    self.job_manager.set_action(discovery_job_id, "Locate folder…", self._locate_missing_photo_folder)
                else:
                    self.job_manager.set_action(discovery_job_id, "View photos", self._open_discovered_photos)
            self.library_pane.finish_folder_discovery(scope, result)
            self._gallery_paths = list(getattr(result, "paths", ()) or ())
            self._gallery_snapshot_key = str(getattr(result, "snapshot_key", "") or "")
            self.people_workflow.discovered(self._available_photo_scope(), tuple(self._gallery_paths))
            filtered_count = int(getattr(result, "filtered_count", 0) or 0)
            if not self._gallery_paths:
                message = "No supported photos were found in the active roots."
                if result.unavailable_roots:
                    message = "Reconnect the missing photo folder or choose Locate folder to continue."
                elif filtered_count:
                    message += f" {filtered_count} file(s) were excluded by the active source filters."
                self.photo_gallery.set_empty_state(message, can_organize=False)
                self._apply_startup_workflow_gate()
                return
            self.photo_gallery.set_sections(
                list(sections) or [GallerySection("all", tuple(self._gallery_paths), kind="all", title="All photos")],
                status=(
                    counted(len(self._gallery_paths), "photo")
                    + (f" · {filtered_count:,} excluded by filters" if filtered_count else "")
                ),
            )
            self._apply_startup_workflow_gate()

        def _failed(message: str) -> None:
            if generation == self._gallery_discovery_generation and not self._is_shutting_down:
                self.photo_gallery.set_empty_state(f"Could not read the active roots: {message}")
                self.library_pane.fail_folder_discovery(f"Could not read photo folders: {message}")
                if discovery_job_id is not None:
                    self.job_manager.set_action(discovery_job_id, "Retry discovery", lambda: self._load_gallery_scope(scope))

        def _cancelled() -> None:
            self._pause_photo_discovery(generation)
            if discovery_job_id is not None and generation == self._gallery_discovery_generation and not self._is_shutting_down:
                self.job_manager.set_action(discovery_job_id, "Resume discovery", lambda: self._load_gallery_scope(scope))

        job.completed.connect(_finished)
        job.completed.connect(lambda _result: _cleanup())
        job.failed.connect(_failed)
        job.failed.connect(lambda _message: _cleanup())
        job.cancelled.connect(_cleanup)
        job.cancelled.connect(_cancelled)

        def _launch(_use_cpu_fallback: bool = False) -> None:
            thread = start_job_in_thread(job)
            thread_holder["thread"] = thread
            self._gallery_discovery_thread = thread
            self._retain_async_refs(job, thread)

        discovery_job_id = self._submit_app_async_job(
            job,
            JobSpec(
                "Finding active-root photos",
                origin="Photo folders",
                io_bound=True,
                source_reads=tuple(scope.roots),
            ),
            _launch,
        )
        self._latest_photo_discovery_job_id = discovery_job_id

    def _open_discovered_photos(self) -> None:
        self._workspace_sections["library"] = "all_photos"
        self.settings_store.setValue("workspace/library_section", "all_photos")
        self.set_active_workspace("library")

    def _append_discovered_photos(self, generation: int, paths: tuple[str, ...]) -> None:
        if generation == self._gallery_discovery_generation and not self._is_shutting_down:
            available = self._available_photo_scope()
            self.library_pane.append_discovered_photos(tuple(
                path for path in paths if not self._unavailable_photo_roots or any(
                    normalized_path_is_within_scope(path, root) for root in available.roots
                )
            ))

    def _pause_photo_discovery(self, generation: int) -> None:
        if generation == self._gallery_discovery_generation and not self._is_shutting_down:
            self.library_pane.fail_folder_discovery("Photo discovery stopped · Refresh to resume")

    @staticmethod
    def _unique_photo_paths(paths: list[str] | tuple[str, ...]) -> list[str]:
        return list(dict.fromkeys(str(path) for path in paths if str(path or "").strip()))

    def _open_photo_set_route(
        self,
        paths: list[str] | tuple[str, ...],
        *,
        source: str,
        title: str,
        return_workspace: str,
        context_by_path: dict[str, dict[str, object]] | None = None,
        append: bool = False,
    ) -> None:
        """Publish a bounded, transient Gallery route from another workspace."""

        route_paths = self._unique_photo_paths(paths)
        if append and self._photo_set_route is not None:
            route_paths = self._unique_photo_paths([*self._photo_set_route.paths, *route_paths])
        if not route_paths:
            return
        route_context = {
            str(path): dict(context)
            for path, context in dict(context_by_path or {}).items()
            if str(path or "").strip() and isinstance(context, dict)
        }
        if append and self._photo_set_route is not None:
            route_context = {**self._photo_set_route.context_by_path, **route_context}
        route = PhotoSetRoute(
            source=str(source or "Photos"),
            title=str(title or "Photo set"),
            paths=tuple(route_paths),
            return_workspace=str(return_workspace or "clustering"),
            context_by_path=route_context,
        )
        self._photo_set_route = route
        self.photo_gallery.inspector_context_provider = self._photo_gallery_context_for_path
        self.photo_gallery.set_photo_set_route(
            title=f"{route.title} · {len(route.paths)} photos",
            source=route.return_workspace,
            can_return=route.return_workspace != "clustering",
            can_review_faces=True,
        )
        self.photo_gallery.set_sections(
            [GallerySection("route", route.paths, kind="photos", title=route.title)],
            status=f"From {route.source}",
        )
        self.set_clustering_mode("basic")
        self.set_active_workspace("clustering")
        self.footer_bar.set_status(f"Opened {len(route.paths)} photo(s) from {route.source} in Organize.")
        self._set_activity(f"Photo route: {route.source}")

    def _return_to_folder_photo_gallery(self) -> None:
        """Drop only session routing; the selected-folder gallery remains durable."""

        self._photo_set_route = None
        self.photo_gallery.set_grouping_stage("")
        self._update_workflow_readiness_notice()
        self.photo_gallery.set_photo_set_route()
        if self._clustering_mode == "advanced":
            self.gallery_pane.update_gallery([])
            self._sync_advanced_organize_controls()
        if not self._gallery_paths:
            self.photo_gallery.set_empty_state("Choose a folder to show its photos.")
        else:
            self.photo_gallery.set_sections(
                [GallerySection("all", tuple(self._gallery_paths), kind="all", title="All photos")],
                status=counted(len(self._gallery_paths), "folder photo"),
            )
        self.footer_bar.set_status("Returned to selected-folder photos.")

    def _return_to_photo_set_source(self, workspace_id: str) -> None:
        target = self._normalize_workspace_id(workspace_id)
        if target == "clustering":
            return
        self.set_active_workspace(target)
        self.footer_bar.set_status("Returned to the workspace that opened this photo set.")

    def _analyze_photo_set_in_clustering(self, paths: list[str]) -> None:
        selected_paths = self._unique_photo_paths(paths)
        if len(selected_paths) < 2:
            errorBox("More photos needed", "Select at least two photos before analyzing this photo set.")
            return
        if not self._clustering_ready_for_action() or self._run_request_active():
            return
        request = self._build_request()
        request = replace(
            request,
            source_paths=selected_paths,
            tag_filter=[],
            generate_cluster_meanings=False,
            generate_cluster_explanations=False,
        )
        self.set_active_workspace("clustering")
        self.footer_bar.set_status(f"Preparing {len(selected_paths)} selected photo(s) for organizing…")
        self._start_request_preflight(request)

    def _show_group_description_editor(self, cluster_key: str, paths: list[str]) -> None:
        """Open the manual description editor for this exact displayed result group."""
        members = self._unique_photo_paths(paths)
        normalized_key = str(cluster_key or "").strip()
        if not normalized_key or not members or self.library_pane is None:
            return
        self.set_active_workspace("cluster_context")
        self.library_pane.show_cluster_description(normalized_key, members)
        self.footer_bar.set_status(f"Editing the description for this {len(members)}-photo group.")

    def _review_photo_set_in_faces(self, paths: list[str]) -> None:
        selected_paths = tuple(self._unique_photo_paths(paths))
        if not selected_paths:
            return
        # This is only a review hand-off.  SearchPane displays the explicit
        # scope and waits for its Detect Faces action before indexing anything.
        self._pending_face_review_paths = selected_paths
        self._pending_people_section = "detect"
        self._workspace_sections["people"] = "detect"
        self.set_active_workspace("faces")
        if self.faces_pane is not None:
            self._apply_pending_photo_face_review(self.faces_pane)
        self.footer_bar.set_status(f"{len(selected_paths)} photo(s) are ready in People. Choose Detect to start indexing.")

    def _apply_pending_photo_face_review(self, pane) -> None:
        paths = tuple(self._pending_face_review_paths)
        if not paths or pane is None:
            return
        setter = getattr(pane, "set_explicit_review_scope_paths", None)
        if not callable(setter):
            return
        setter(list(paths))
        self._pending_face_review_paths = ()

    def run_gallery_organize(self) -> None:
        if self._run_request_active():
            errorBox("Busy", "Wait for the active clustering run to finish before organizing this gallery.")
            return
        selected_paths = self.photo_gallery.selected_or_all_paths() or self._gallery_paths
        if len(selected_paths) < 2:
            errorBox("More photos needed", "Select at least two photos, or clear the selection to organize the current view.")
            return
        request = self._build_request()
        models = list(request.embedding_models or [])
        backends = list(request.clustering_backends or [])
        modes = list(request.similarity_modes or [request.similarity_mode])
        request = replace(
            request,
            embedding_models=models[:1],
            automatic_grouping=True,
            outlier_policy="basic_similarity",
            clustering_backends=backends[:1],
            similarity_modes=modes[:1],
            similarity_mode=modes[0] if modes else request.similarity_mode,
            tag_filter=[],
            source_paths=list(selected_paths),
            generate_cluster_meanings=False,
            generate_cluster_explanations=False,
        )
        if not self._grouping_model_is_ready(request):
            self._pending_organize_request = request
            self._pending_organize_scope_signature = self._available_photo_scope().signature
            self._update_workflow_readiness_notice()
            if self._startup_readiness_report is None:
                self.footer_bar.set_status(
                    f"Saved this {len(selected_paths)}-photo grouping request. It will continue after the local model check is ready."
                )
            else:
                self.footer_bar.set_status(
                    f"Saved this {len(selected_paths)}-photo grouping request. Install the selected model or choose an installed model to continue."
                )
            return
        self._gallery_primary_comparison_key = "::".join(
            (request.embedding_models[0], request.similarity_mode, request.clustering_backends[0])
        )
        self.footer_bar.set_status("Organizing photos with the current primary clustering settings...")
        self._start_request_preflight(request)

    def _gallery_sections_from_clusters(self) -> list[GallerySection]:
        if not self.cluster_data:
            return [] if self._active_grouping_target else [GallerySection("all", tuple(self._gallery_paths), kind="all", title="All photos")]
        comparison_key = self._gallery_primary_comparison_key
        if comparison_key not in self.cluster_data:
            comparison_key = next(iter(self.cluster_data))
        clusters = self.cluster_data.get(comparison_key, {})
        gallery_paths = set(self._active_grouping_target or self._gallery_paths)
        ordered = sorted(
            ((int(cluster_id), [path for path in paths if path in gallery_paths]) for cluster_id, paths in clusters.items()),
            key=lambda item: (item[0] == -1, -len(item[1]), item[0]),
        )
        sections: list[GallerySection] = []
        used: set[str] = set()
        for cluster_id, paths in ordered:
            if not paths:
                continue
            used.update(paths)
            summary = self.cluster_tag_summaries.get(comparison_key, {}).get(cluster_id)
            group_tags = tuple(
                str(tag).strip()
                for tag, _count in (summary.top_tags[:5] if summary is not None else ())
                if str(tag).strip()
            )
            meaning = self.cluster_meanings.get(comparison_key, {}).get(cluster_id)
            suggested_labels = tuple(
                label.label.strip()
                for label in (meaning.labels[:3] if meaning is not None and meaning.status == "ok" else ())
                if label.label.strip()
            )
            explanation = self.cluster_explanations.get(comparison_key, {}).get(cluster_id)
            details: list[str] = []
            if group_tags:
                details.append(
                    "Existing photo tags in this group: "
                    + ", ".join(f"{tag} ({count})" for tag, count in summary.top_tags[:5])
                )
            if suggested_labels:
                confidence = meaning.confidence if meaning is not None else ""
                details.append(
                    "Suggested visual labels"
                    + (f" ({confidence.lower()} confidence)" if confidence else "")
                    + ": "
                    + ", ".join(suggested_labels)
                )
            if explanation is not None:
                quality = explanation.cluster_quality_score
                if quality is not None:
                    details.append(f"Cluster quality score: {quality:.3f}")
                if explanation.representative_images_note:
                    details.append(explanation.representative_images_note)
            title = "Photo group"
            if cluster_id == -1:
                title = "Ungrouped photos" if self._active_grouping_target else "Other photos"
            sections.append(
                GallerySection(
                    section_id=f"cluster:{comparison_key}:{cluster_id}",
                    paths=tuple(paths),
                    kind="other" if cluster_id == -1 else "photos",
                    title=title + (f" · {', '.join(suggested_labels[:2])}" if suggested_labels else ""),
                    description="\n".join(details),
                    tags=group_tags,
                )
            )
        if self._active_grouping_target:
            return sections
        remaining = [path for path in self._gallery_paths if path not in used]
        if remaining:
            sections.append(GallerySection("other:unassigned", tuple(remaining), kind="other", title="Other photos"))
        return sections or [GallerySection("all", tuple(self._gallery_paths), kind="all", title="All photos")]

    def _queue_model_download(self, items: tuple[ModelDownloadItem, ...] | list[ModelDownloadItem]) -> bool:
        """Admit a model acquisition before creating its worker process."""

        if self._model_download_job_id is not None or self.model_download_controller.is_running():
            return False
        requested_items = tuple(items)
        self._set_download_workspaces([item.key for item in requested_items])

        def _start(job_id: int, _use_cpu_fallback: bool) -> None:
            self._coordinated_process_job_ids.add(job_id)
            self._model_download_job_id = job_id
            if not self.model_download_controller.start(requested_items):
                self._model_download_job_id = None
                self.work_coordinator.finish(
                    job_id,
                    status="failed",
                    error="The model download worker could not start.",
                )

        job_id = self.work_coordinator.submit(
            JobSpec(
                "Downloading model assets",
                origin="Models",
                io_bound=True,
                data_home_write=True,
                model_cache_write=True,
            ),
            _start,
            cancel=self.model_download_controller.cancel,
        )
        state = self.job_manager.get(job_id)
        if state is None or state.status not in {"queued", "running", "cancelling"}:
            self._coordinated_process_job_ids.discard(job_id)
            self._model_download_job_id = None
            return False
        self._coordinated_process_job_ids.add(job_id)
        self._model_download_job_id = job_id
        self._update_footer_storage_state()
        return True

    def _update_task_download_progress(self, changed_job_id=None) -> None:
        """Show active model acquisition on the workspace that uses those models."""
        group = self._workspace_group(self._active_workspace)
        if group == "organize" and self._pending_model_download_run is not None:
            self.task_download_row.hide()
            return
        settings_downloads = {"Installing face inference pack": "people", "Installing model": "organize"}

        def belongs(job):
            return ((job.origin == "Models" and group in self._download_workspaces)
                    or (job.origin == "Settings" and settings_downloads.get(job.label) == group))

        if changed_job_id is not None:
            changed = self.job_manager.get(changed_job_id)
            if changed is None or not belongs(changed):
                return
        job = next((item for item in reversed(self.job_manager.active_jobs()) if belongs(item)), None)
        bar = self.task_download_progress
        self.task_download_row.setVisible(job is not None)
        if job is None:
            return
        models = "face models" if group == "people" else "grouping models"
        verb = "Installing" if job.origin == "Settings" else "Downloading"
        title = f"{verb} {models}"
        self.task_download_label.setText(title)
        known = job.progress is not None
        bar.setRange(0, 100 if known else 0)
        if known:
            bar.setValue(job.progress)
        bar.setFormat("%p%")
        bar.setToolTip(job.text or job.label)
        bar.setAccessibleDescription(f"{title}. {job.text or job.label}")

    def _set_download_workspaces(self, item_keys) -> None:
        keys = [str(item).split(":text=", 1)[0].lower() for item in item_keys]
        self._download_workspaces = {"people" if key == "facenet" else "organize" for key in keys}
        if self._pending_model_download_run is not None:
            self._download_workspaces.add("organize")

    def _on_model_download_started(self, item_keys: tuple) -> None:
        self._set_download_workspaces(item_keys)
        self._update_task_download_progress()
        job_id = self._model_download_job_id
        if job_id is None:
            job_id = self.job_manager.register_job(
                "Downloading model assets",
                cancel_fn=self.model_download_controller.cancel,
                origin="Models",
            )
            self._model_download_job_id = job_id
        item_text = ", ".join(str(item).split(":text=", 1)[0] for item in item_keys)
        status = f"Downloading model assets: {item_text}" if item_text else "Downloading model assets"
        self.job_manager.update(job_id, progress=-1, text="Cache lookup and download starting")
        self.footer_bar.set_status(status)
        self._set_activity("Downloading model assets...")
        if self._pending_model_download_run is not None:
            self._show_grouping_progress("Downloading grouping model…", -1)
            self._update_workflow_readiness_notice()
        self._update_footer_storage_state()

    def _on_model_download_progress(self, value: int, status: str) -> None:
        self.footer_bar.set_status(status)
        self._set_activity(status)
        if self._model_download_job_id is not None:
            self.job_manager.update(self._model_download_job_id, progress=value, text=status)
        if self._pending_model_download_run is not None:
            self._show_grouping_progress("Downloading grouping model…", value)

    def _finish_model_download_job(self, status: str, *, error: str = "", cache_text: str = "") -> None:
        job_id = self._model_download_job_id
        self._model_download_job_id = None
        if job_id is None:
            return
        if cache_text:
            self.job_manager.update(
                job_id,
                progress=100 if status == "finished" else -1,
                text=cache_text,
                cache_status=cache_text,
            )
        if job_id in self._coordinated_process_job_ids:
            self.work_coordinator.finish(job_id, status=status, error=error)
        else:
            self.job_manager.finish(job_id, status=status, error=error, cache_status=cache_text)

    def _on_model_download_completed(self, result: dict) -> None:
        requested = tuple(str(item) for item in result.get("requested") or ())
        downloaded = tuple(str(item) for item in result.get("downloaded") or ())
        reused = tuple(str(item) for item in result.get("reused") or ())
        cache_parts = []
        if downloaded:
            cache_parts.append(f"downloaded {len(downloaded)}")
        if reused:
            cache_parts.append(f"reused {len(reused)} cached")
        cache_text = "Cache ready" + (f" ({', '.join(cache_parts)})" if cache_parts else "")
        self._finish_model_download_job("finished", cache_text=cache_text)
        self.footer_bar.set_status(f"{cache_text}.")
        self._set_activity("Model cache ready")

        pending_run = self._pending_model_download_run
        self._pending_model_download_run = None
        post_install_name = self._active_post_install_model_name
        self._active_post_install_model_name = None
        self._refresh_footer_storage_usage()
        if self._is_shutting_down:
            return
        if any(item.split(":text=", 1)[0] == "facenet" for item in requested):
            self._reload_face_services_from_settings()
        self._begin_startup_readiness_check()
        if pending_run is not None:
            request, run_origin = pending_run
            verification = self.model_asset_service.build_download_plan(
                request.embedding_models,
                generate_cluster_meanings=bool(request.generate_cluster_meanings),
                requested_meaning_model=request.cluster_meaning_model,
            )
            if verification.requires_download:
                missing = ", ".join(verification.unavailable_items)
                message = f"Model download finished, but the local readiness check still reports missing assets: {missing}."
                self._set_running_state(False)
                self.photo_gallery.set_status("Grouping models are still unavailable.")
                self.footer_bar.set_status(message)
                self._set_activity("Model verification failed")
                errorBox("Model verification failed", message)
                return
            if not set(request.source_roots).issubset(self._available_photo_scope().roots):
                self.photo_gallery.set_grouping_stage("Model ready. A grouping folder is unavailable. Choose a folder and try again.")
                self._set_running_state(False)
                return
            if request.automatic_grouping or run_origin == "folder":
                # Recheck the captured input after a potentially long download.
                self._start_request_preflight(
                    replace(request, source_paths=None) if run_origin == "folder" else request,
                    resources_confirmed=True,
                )
                return
            self.footer_bar.set_status("Model cache verified. Starting clustering...")
            self._set_activity("Starting clustering worker...")
            if not self._start_request(replace(request, allow_model_downloads=False), run_origin=run_origin):
                self._set_running_state(False)
                self.photo_gallery.set_status("Grouping could not start.")
                errorBox("Organize could not start", "The model cache is ready, but the organization worker could not start.")
            return
        if post_install_name:
            infoBox("Model downloaded", f"{model_label(post_install_name)} is ready in the shared runtime cache.")

    def _on_model_download_failed(self, message: str) -> None:
        pending_run = self._pending_model_download_run
        post_install_name = self._active_post_install_model_name
        self._pending_model_download_run = None
        self._active_post_install_model_name = None
        if self.faces_pane is not None:
            self.faces_pane.cancel_pending_face_scan()
        self._finish_model_download_job("failed", error=message)
        self.footer_bar.set_status(f"Model download failed: {message}")
        self._set_activity("Model download failed")
        if pending_run is not None:
            self._set_running_state(False)
            self.photo_gallery.set_grouping_stage(f"Grouping model download failed. {message}")
        self._refresh_footer_storage_usage()
        if not self._is_shutting_down and (pending_run is not None or post_install_name):
            errorBox("Model download failed", message)

    def _on_model_download_cancelled(self) -> None:
        pending_run = self._pending_model_download_run
        self._pending_model_download_run = None
        self._active_post_install_model_name = None
        if self.faces_pane is not None:
            self.faces_pane.cancel_pending_face_scan()
        self._finish_model_download_job("cancelled", cache_text="Cancelled; completed and partial cache files are retained")
        self.footer_bar.set_status("Model download cancelled. Cached files will be reused on retry.")
        self._set_activity("Model download cancelled")
        if pending_run is not None:
            self._set_running_state(False)
            self.photo_gallery.set_grouping_stage("Grouping model download cancelled. Cached files will be reused.")
        self._refresh_footer_storage_usage()

    def _on_clustering_started(self) -> None:
        if self._active_job_id is None:
            self._active_job_id = self.job_manager.register_job(
                "Organizing photos", cancel_fn=self.session_controller.cancel, origin="Organize"
            )
        self.footer_bar.set_status("Organizing photos started.")
        self._show_grouping_progress("Analyzing similarity…", -1)
        if self._active_workspace == "clustering":
            self._set_activity("Organizing photos…")
        self._update_footer_storage_state()

    def _on_clustering_progress(self, value: int, status: str) -> None:
        stage = "Checking photos" if value < 0 else "Analyzing similarity" if value < 70 else "Building groups"
        self._show_grouping_progress(f"{stage}…", value)
        if self._active_workspace == "clustering":
            self._set_activity(status)
        job_id = getattr(self, "_active_job_id", None)
        if job_id is not None:
            self.job_manager.update(job_id, progress=value, text=status)

    def _on_clustering_completed(self, payload: dict) -> None:
        if (
            not set(self._active_cluster_roots).issubset(self._available_photo_scope().roots)
            or (self._active_grouping_target and self._active_cluster_scope_signature
                and self._active_cluster_scope_signature != self._available_photo_scope().signature)
        ):
            self._on_clustering_cancelled()
            return
        self.photo_gallery.set_organize_status("")
        self.footer_bar.set_status("Photo organization finished.")
        job_id = getattr(self, "_active_job_id", None)
        prepared = payload.get("_prepared") if isinstance(payload.get("_prepared"), dict) else None
        if prepared is None:
            prepared = _prepare_clustering_result_payload(payload)["_prepared"]
        self.cluster_data = prepared["cluster_data"]
        self.membership_by_image = prepared["membership_by_image"]
        self.metrics_by_backend = prepared["metrics_by_backend"]
        fallback_reasons = list(
            dict.fromkeys(
                str(metrics.get("compute_fallback_reason") or "").strip()
                for metrics in self.metrics_by_backend.values()
                if str(metrics.get("compute_fallback_reason") or "").strip()
            )
        )
        fallback_notice = f" CPU fallback: {'; '.join(fallback_reasons)}" if fallback_reasons else ""
        skipped_parts = []
        for key, reason in (("skipped_decode", "could not be decoded"), ("skipped_oversize", "exceeded 25 megapixels")):
            count = int(prepared["metrics"].get(key, 0) or 0)
            if count:
                skipped_parts.append(f"{counted(count, 'photo')} {reason}")
        skipped_note = f" Skipped {', '.join(skipped_parts)}." if skipped_parts else ""
        if skipped_note:
            self.photo_gallery.set_organize_status(skipped_note.strip())
        summary = skipped_note.strip()
        self.cluster_explanations = prepared["cluster_explanations"]
        self.cluster_meanings = prepared["cluster_meanings"]
        self.last_run_metrics = prepared["metrics"]
        self.last_run_metrics["run_origin"] = self.current_run_origin
        self.last_run_metrics["tag_match"] = self.current_tag_match
        if fallback_reasons:
            self.last_run_metrics["compute_fallback_reason"] = "; ".join(fallback_reasons)
        if self.current_tag_filter:
            self.last_run_metrics["tag_filter"] = ", ".join(self.current_tag_filter)
        self.cluster_tag_summaries = prepared["cluster_tag_summaries"]
        self.cluster_pane.update_clusters(
            self.cluster_data,
            membership_by_image=self.membership_by_image,
            metrics_by_backend=self.metrics_by_backend,
            cluster_summaries=self.cluster_tag_summaries,
            cluster_explanations=self.cluster_explanations,
            cluster_meanings=self.cluster_meanings,
        )
        self.gallery_pane.set_membership_context(self.membership_by_image, self.metrics_by_backend)
        group_count = 0
        grouped_photo_count = 0
        ungrouped_photo_count = 0
        if (
            self._clustering_mode == "basic"
            and (self._gallery_paths or self._active_grouping_target)
            and self._active_cluster_scope_signature == self._available_photo_scope().signature
        ):
            sections = self._gallery_sections_from_clusters()
            group_count = sum(section.kind == "photos" for section in sections)
            grouped_photo_count = sum(len(section.paths) for section in sections if section.kind == "photos")
            ungrouped_photo_count = sum(len(section.paths) for section in sections if section.kind == "other")
            if sections:
                self.photo_gallery.set_sections(
                    sections,
                    status=counted(group_count, "photo group") if group_count else "No photo groups found.",
                )
            else:
                self.photo_gallery.set_empty_state("None of the submitted photos could be analyzed.")
            self.photo_gallery.back_to_folder_button.show()
        if group_count == 0 and grouped_photo_count == 0 and ungrouped_photo_count == 0 and self.cluster_data:
            count_key = self._gallery_primary_comparison_key
            if count_key not in self.cluster_data:
                count_key = next(iter(self.cluster_data))
            result_clusters = self.cluster_data.get(count_key, {})
            group_count = sum(bool(paths) for cluster_id, paths in result_clusters.items() if int(cluster_id) != -1)
            grouped_photo_count = sum(
                len(paths) for cluster_id, paths in result_clusters.items() if int(cluster_id) != -1
            )
            ungrouped_photo_count = len(result_clusters.get(-1, result_clusters.get("-1", ())))
        submitted = self._active_submitted_photo_count or len(self._active_grouping_target)
        skipped = max(0, submitted - grouped_photo_count - ungrouped_photo_count)
        outcome = counted(group_count, "group") if group_count else "No groups found"
        visible_summary = outcome
        if group_count:
            visible_summary += f" · {grouped_photo_count:,} grouped"
        if ungrouped_photo_count:
            visible_summary += f" · {ungrouped_photo_count:,} ungrouped"
        if skipped:
            visible_summary += f" · {skipped:,} skipped"
        job_outcome = f"{grouped_photo_count:,} grouped in {outcome}" if group_count else outcome
        summary = f"{submitted:,} submitted · {job_outcome} · {ungrouped_photo_count:,} ungrouped · {skipped:,} skipped"
        if skipped_parts:
            summary += f" ({', '.join(skipped_parts)})"
        self.photo_gallery.set_organize_status("")
        if self._grouping_folder_caption:
            visible_summary = f"{self._grouping_folder_caption} · {visible_summary}"
        self.photo_gallery.set_grouping_stage(visible_summary)
        self.photo_gallery.grouping_detail.setToolTip(summary)
        if job_id is not None:
            self._active_job_id = None
            cache_status = f"CPU fallback: {'; '.join(fallback_reasons)}" if fallback_reasons else ""
            self.job_manager.update(job_id, progress=100, text=summary or None, cache_status=cache_status)
            if job_id in self._coordinated_process_job_ids:
                self.work_coordinator.finish(job_id, status="finished")
            else:
                self.job_manager.finish(job_id, status="finished", cache_status=cache_status)
        self._update_workflow_readiness_notice()
        if self._active_workspace == "clustering" and self._clustering_mode == "basic":
            self._reflow_main_splitter(force=True)
        self.gallery_pane.inspector_context_provider = self._main_gallery_context_for_path
        self.clustering_pane.update_metrics(self.last_run_metrics)
        self.footer_bar.set_metrics(self.clustering_pane._last_metrics_text)
        default_selection = self.cluster_pane.select_default_cluster()
        if default_selection is not None:
            comparison_key, cluster_id = default_selection
            warm_note = " Worker kept warm for the next run." if self.session_controller.is_worker_warm() else ""
            result_note = (
                f"Grouping finished: {grouped_photo_count} photos in {group_count} groups; "
                f"{ungrouped_photo_count} ungrouped. "
            )
            self.footer_bar.set_status(f"{result_note}Showing {comparison_key} / group {cluster_id}.{skipped_note}{fallback_notice}{warm_note}")
            self.update_gallery(comparison_key, cluster_id)
        else:
            warm_note = " Worker kept warm for the next run." if self.session_controller.is_worker_warm() else ""
            self.footer_bar.set_status(
                f"Grouping finished: {grouped_photo_count} photos in {group_count} groups; "
                f"{ungrouped_photo_count} ungrouped.{skipped_note}{fallback_notice}{warm_note}"
            )
            self._sync_advanced_organize_controls()
        self._set_activity("Refreshing tag summaries...")
        self._start_cluster_tag_context_refresh()
        if self.library_pane is not None:
            self.library_pane.describe_completed_clusters(self.cluster_data)
        self._refresh_footer_storage_usage()

    def _on_clustering_failed(self, message: str) -> None:
        paused = message.startswith(("Grouping paused to free memory.", "Grouping paused because the embedding cache"))
        self.footer_bar.set_status(message if paused else f"Photo organization failed: {message}")
        self.photo_gallery.set_organize_status(message if paused else "")
        self.photo_gallery.set_grouping_stage(message if paused else f"Grouping failed. {message}")
        if self._active_workspace == "clustering":
            self._set_activity("Paused" if paused else "Failed")
        job_id = getattr(self, "_active_job_id", None)
        if job_id is not None:
            self._active_job_id = None
            if job_id in self._coordinated_process_job_ids:
                self.work_coordinator.finish(job_id, status="failed", error=message)
            else:
                self.job_manager.finish(job_id, status="failed", error=message)
        self._refresh_footer_storage_usage()
        if not paused and not self._active_grouping_target:
            errorBox("Organize failed", message)

    def _show_grouping_cancelled(self, roots: list[str] | tuple[str, ...]) -> None:
        missing_roots = set(roots) - set(self._available_photo_scope().roots)
        if missing_roots:
            names = ", ".join(Path(root).name or root for root in sorted(missing_roots))
            self.photo_gallery.set_grouping_stage(f"Folder unavailable · {names}. Choose a folder to group.")
        else:
            self.photo_gallery.set_grouping_stage("Grouping cancelled.")

    def _on_clustering_cancelled(self) -> None:
        self.footer_bar.set_status("Photo organization cancelled.")
        self.photo_gallery.set_organize_status("")
        self._show_grouping_cancelled(self._active_cluster_roots)
        job_id = getattr(self, "_active_job_id", None)
        if job_id is not None:
            self._active_job_id = None
            if job_id in self._coordinated_process_job_ids:
                self.work_coordinator.finish(job_id, status="cancelled")
            else:
                self.job_manager.finish(job_id, status="cancelled")
        self.last_run_metrics = {
            "status": "cancelled",
            "run_origin": self.current_run_origin,
            "tag_match": self.current_tag_match,
        }
        if self._active_workspace == "clustering":
            self._set_activity("Cancelled")
        self._refresh_footer_storage_usage()

    def _set_running_state(self, running: bool) -> None:
        self.clustering_pane.set_running(running)
        if hasattr(self, "organize_folder_picker"):
            self.organize_folder_picker.setEnabled(not running)
            if running:
                self.advanced_group_button.setEnabled(False)
        self.source_pane.set_running(running)
        if hasattr(self, "photo_gallery"):
            self.photo_gallery.back_to_folder_button.setEnabled(not running)
            if not running:
                self.photo_gallery.set_organize_status("")
                if not self.photo_gallery.grouping_progress.isHidden():
                    self.photo_gallery.set_grouping_stage("")
            self.photo_gallery.organize_button.setEnabled(
                (not running)
                and len(self.photo_gallery.selected_or_all_paths()) >= 2
            )
        if not running:
            self._apply_startup_workflow_gate()
        self._update_footer_storage_state()

    def update_gallery(self, comparison_key: str, cluster_id: int) -> None:
        images = list(self.cluster_data.get(comparison_key, {}).get(int(cluster_id), []))
        self._set_activity(f"Showing {comparison_key} / cluster {cluster_id}")
        self.gallery_pane.update_gallery(images)
        self._sync_advanced_organize_controls()

    def _on_image_selected(self, image_path: str) -> None:
        self.cluster_pane.update_membership(image_path, self.membership_by_image, self.metrics_by_backend)
        self.cluster_pane.highlight_membership(image_path)

    def _on_gallery_first_paint(self, latency_ms: int) -> None:
        self.last_run_metrics["gallery_first_paint_ms"] = int(latency_ms)
        self.footer_bar.set_metrics(self.clustering_pane.update_metrics(self.last_run_metrics))

    def _on_gallery_paths_removed(self, paths: list[str]) -> None:
        removed = {str(path) for path in paths if path}
        if not removed:
            return
        self.library_pane.update_discovered_paths(dict.fromkeys(removed, ""))
        self._gallery_paths = [path for path in self._gallery_paths if path not in removed]
        route = self._photo_set_route
        if route is not None:
            remaining_route_paths = tuple(path for path in route.paths if path not in removed)
            remaining_context = {
                path: context
                for path, context in route.context_by_path.items()
                if path not in removed
            }
            self._photo_set_route = replace(
                route,
                paths=remaining_route_paths,
                context_by_path=remaining_context,
            ) if remaining_route_paths else None
            if not remaining_route_paths:
                self.photo_gallery.set_photo_set_route()
        self._main_gallery_context_overrides = {
            image_path: context
            for image_path, context in self._main_gallery_context_overrides.items()
            if image_path not in removed
        }
        self.footer_bar.set_status(f"Refreshing cluster context after removing {len(removed)} image(s)...")
        self._set_activity("Refreshing after file operation...")
        self.cluster_data = {
            comparison_key: {
                cluster_id: [path for path in image_paths if path not in removed]
                for cluster_id, image_paths in clusters.items()
                if [path for path in image_paths if path not in removed]
            }
            for comparison_key, clusters in self.cluster_data.items()
        }
        self.membership_by_image = {
            image_path: payload
            for image_path, payload in self.membership_by_image.items()
            if image_path not in removed
        }
        self.cluster_explanations = {}
        self.cluster_meanings = {}
        self.cluster_pane.update_clusters(
            self.cluster_data,
            membership_by_image=self.membership_by_image,
            metrics_by_backend=self.metrics_by_backend,
            cluster_summaries=self.cluster_tag_summaries,
            cluster_explanations=self.cluster_explanations,
            cluster_meanings=self.cluster_meanings,
            preserve_selection=True,
        )
        self._start_cluster_tag_context_refresh()
        current_target = self.cluster_pane.current_selection_target()
        if current_target is not None:
            self.gallery_pane.update_gallery_with_options(
                images=current_target.as_list(),
                clear_pixmaps=False,
                reset_scroll=False,
            )

    def _on_gallery_paths_renamed(self, changed_paths: list[tuple[str, str]]) -> None:
        """Keep every in-memory workspace reference coherent after a journaled rename."""
        replacements = {
            str(source): str(target)
            for source, target in changed_paths
            if str(source).strip() and str(target).strip() and str(source) != str(target)
        }
        if not replacements:
            return
        self.library_pane.update_discovered_paths(replacements)
        self._gallery_paths = [replacements.get(path, path) for path in self._gallery_paths]
        route = self._photo_set_route
        if route is not None:
            self._photo_set_route = replace(
                route,
                paths=tuple(replacements.get(path, path) for path in route.paths),
                context_by_path={
                    replacements.get(path, path): context
                    for path, context in route.context_by_path.items()
                },
            )
        self._main_gallery_context_overrides = {
            replacements.get(path, path): context
            for path, context in self._main_gallery_context_overrides.items()
        }
        self.cluster_data = {
            comparison_key: {
                cluster_id: [replacements.get(path, path) for path in image_paths]
                for cluster_id, image_paths in clusters.items()
            }
            for comparison_key, clusters in self.cluster_data.items()
        }
        self.membership_by_image = {
            replacements.get(path, path): payload
            for path, payload in self.membership_by_image.items()
        }
        self.image_tags_by_path = {
            replacements.get(path, path): payload
            for path, payload in self.image_tags_by_path.items()
        }
        self.cluster_explanations = {}
        self.cluster_meanings = {}
        self.cluster_pane.update_clusters(
            self.cluster_data,
            membership_by_image=self.membership_by_image,
            metrics_by_backend=self.metrics_by_backend,
            cluster_summaries=self.cluster_tag_summaries,
            cluster_explanations=self.cluster_explanations,
            cluster_meanings=self.cluster_meanings,
            preserve_selection=True,
        )
        current_target = self.cluster_pane.current_selection_target()
        if current_target is not None:
            self.gallery_pane.update_gallery_with_options(
                images=current_target.as_list(),
                clear_pixmaps=True,
                reset_scroll=False,
            )
        self.footer_bar.set_status(f"Renamed {len(replacements)} photo(s); in-memory workspace references were updated.")
        self._set_activity("Refreshing after batch rename...")
        self._start_cluster_tag_context_refresh()

    def _on_gallery_metadata_changed(self, paths: list[str]) -> None:
        self.library_pane.refresh_changed_photo_metadata(paths)
        changed = {str(path) for path in paths if path}
        route = self._photo_set_route
        if route is not None and changed.intersection(route.paths):
            self.photo_gallery.set_status(
                f"Metadata changed for {len(changed.intersection(route.paths))} routed photo(s). Source views are refreshing."
            )
        self.footer_bar.set_status("Refreshing cluster context after metadata changes...")
        self._set_activity("Refreshing after metadata change...")
        self.cluster_pane.update_clusters(
            self.cluster_data,
            membership_by_image=self.membership_by_image,
            metrics_by_backend=self.metrics_by_backend,
            cluster_summaries=self.cluster_tag_summaries,
            cluster_explanations=self.cluster_explanations,
            cluster_meanings=self.cluster_meanings,
            preserve_selection=True,
        )
        self._start_cluster_tag_context_refresh()

    def set_clustering_mode(self, mode: str) -> None:
        normalized = "advanced" if str(mode).strip().lower() == "advanced" else "basic"
        previous_mode = self._clustering_mode
        if previous_mode == "advanced" and normalized != previous_mode:
            self._advanced_pane_visibility = dict(self._pane_visibility)
            self._advanced_cluster_splitter_sizes = [int(value) for value in self.cluster_right_splitter.sizes()]
        self._clustering_mode = normalized
        if normalized == "advanced":
            self._pane_visibility = dict(self._advanced_pane_visibility)
            if self._advanced_cluster_splitter_sizes:
                self.cluster_right_splitter.setSizes(self._advanced_cluster_splitter_sizes)
        else:
            self._pane_visibility = {"source": True, "controls": False, "details": True}
            self.cluster_right_splitter.setSizes([1])
        self.cluster_pane.set_basic_mode(normalized == "basic")
        self.gallery_pane.set_inspector_display_mode(normalized)
        self._apply_gallery_action_visibility()
        self._apply_safety_state()
        self.source_pane.set_basic_mode(normalized == "basic", running=self.session_controller.is_running())
        if self._active_workspace == "clustering":
            self._refresh_workspace_ui()
            self._set_activity(f"Organize switched to {normalized.title()} mode")
        else:
            self._sync_mode_buttons()
            self._sync_pane_toggle_buttons()

    def _toggle_organize_options(self) -> None:
        """Route between the photo-first Organize view and its existing advanced options pane."""

        if self._clustering_mode == "advanced":
            self._set_pane_visible("controls", not self._pane_visibility["controls"])
        else:
            self.set_clustering_mode("advanced")
            self._set_pane_visible("controls", True)

    def _organize_folder_scope(self) -> PathScope:
        """Resolve the Advanced picker without broadening an unavailable choice."""
        available = self._available_photo_scope()
        target = self._advanced_folder_target
        if not target:
            return available
        return PathScope((target,)) if target in available.roots else PathScope()

    def _choose_organize_folder_target(self) -> None:
        previous = self._advanced_folder_target
        self._advanced_folder_target = self.organize_folder_picker.currentData() or ""
        if previous and previous not in self._available_photo_scope().roots:
            self.photo_gallery.set_grouping_stage("")
        self._sync_organize_folder_picker()
        self._apply_startup_workflow_gate()

    def _sync_organize_folder_picker(self) -> None:
        roots = self._available_photo_scope().roots
        target = self._advanced_folder_target
        target_unavailable = bool(target and target not in roots)
        picker = self.organize_folder_picker
        choices = [("All selected folders", "")]
        names = [Path(root).name or root for root in roots]
        choices.extend((name if names.count(name) == 1 else root, root) for name, root in zip(names, roots))
        if target_unavailable:
            choices.append((f"{Path(target).name or target} (unavailable)", target))
        if choices != [(picker.itemText(index), picker.itemData(index)) for index in range(picker.count())]:
            with QSignalBlocker(picker):
                picker.clear()
                for label, root in choices:
                    picker.addItem(label, root)
                    picker.setItemData(picker.count() - 1, root, Qt.ItemDataRole.ToolTipRole)
                picker.setCurrentIndex(picker.findData(target))
        picker.setToolTip(target or "Group all available selected folders")
        in_advanced = self._active_workspace == "clustering" and self._clustering_mode == "advanced"
        has_picker = len(roots) > 1 or target_unavailable
        picker.setVisible(in_advanced and has_picker)
        if len(roots) == 1:
            name = Path(roots[0]).name or roots[0]
            self.organize_folder_label.setText(self.organize_folder_label.fontMetrics().elidedText(
                name, Qt.TextElideMode.ElideRight, self.organize_folder_label.maximumWidth()
            ))
            self.organize_folder_label.setToolTip(roots[0])
        self.organize_folder_label.setVisible(in_advanced and len(roots) == 1 and not has_picker)

    def _sync_organize_view_menu(self) -> None:
        advanced = self._clustering_mode == "advanced"
        showing_sections = self.clustering_gallery_stack.currentWidget() is self.photo_gallery
        can_expand = showing_sections and self.photo_gallery.table.model().rowCount() > 0
        self.expand_groups_action.setVisible(can_expand)
        self.collapse_groups_action.setVisible(can_expand)
        self.organize_view_separator.setVisible(can_expand and advanced)
        self.organize_basic_action.setVisible(advanced)
        self.organize_groups_action.setVisible(advanced and any(self.cluster_data.values()))
        self.organize_groups_action.setText("Hide group list" if self._pane_visibility["details"] else "Show group list")
        self.organize_view_button.setVisible(advanced or can_expand)

    def _sync_advanced_organize_controls(self) -> None:
        """Keep the active grouping command available outside both sidebars."""
        advanced = self._active_workspace == "clustering" and self._clustering_mode == "advanced"
        self.advanced_group_button.setVisible(advanced)
        self.photo_gallery.organize_button.setVisible(not advanced)
        self._sync_organize_folder_picker()
        if self._active_workspace == "clustering":
            has_results = bool(self.gallery_pane.images and self.cluster_data)
            self.clustering_gallery_stack.setCurrentWidget(self.gallery_pane if advanced and has_results else self.photo_gallery)
            if advanced:
                self.photo_gallery.back_to_folder_button.setVisible(has_results or bool(self._photo_set_route))
                show_details = self._pane_visibility["details"] and any(self.cluster_data.values())
                if self.cluster_right_splitter.isHidden() == show_details:
                    self._reflow_main_splitter(force=True)
        self._sync_organize_view_menu()

    def _remember_visible_pane_widths(self) -> None:
        widths = self._layout_widths()
        main_sizes = self.main_splitter.sizes()
        if len(main_sizes) >= 2 and self.source_pane.isVisible() and int(main_sizes[0]) > 0:
            self._pane_restore_widths["source"] = max(widths["source"], int(main_sizes[0]))
        cluster_sizes = self.clustering_splitter.sizes()
        if len(cluster_sizes) != 3:
            return
        if self.clustering_pane.isVisible() and int(cluster_sizes[0]) > 0:
            self._pane_restore_widths["controls"] = max(widths["controls"], int(cluster_sizes[0]))
        if self.cluster_right_splitter.isVisible() and int(cluster_sizes[2]) > 0:
            self._pane_restore_widths["details"] = max(widths["details"], int(cluster_sizes[2]))

    def _sync_pane_toggle_buttons(self) -> None:
        mapping = {
            "source": (self.source_toggle, self._source_pane_visible()),
            "controls": (self.controls_toggle, bool(self._advanced_pane_visibility["controls"])),
            "details": (self.details_toggle, bool(self._advanced_pane_visibility["details"])),
        }
        for _key, (button, checked) in mapping.items():
            button.blockSignals(True)
            button.setChecked(bool(checked))
            button.blockSignals(False)
        self.source_view_action.blockSignals(True)
        self.source_view_action.setChecked(mapping["source"][1])
        self.source_view_action.blockSignals(False)

    def _set_pane_visible(self, pane_key: str, visible: bool) -> None:
        visible = bool(visible)
        if pane_key == "source":
            if visible:
                self._edit_active_roots()
            else:
                self._hide_source_pane()
            return
        if self._active_workspace != "clustering" or self._clustering_mode != "advanced":
            return
        if self._pane_visibility.get(pane_key) == visible:
            self._sync_pane_toggle_buttons()
            return
        self._pane_visibility[pane_key] = visible
        self._advanced_pane_visibility[pane_key] = visible
        self._sync_pane_toggle_buttons()
        self._sync_advanced_organize_controls()
        self._reflow_main_splitter(force=True)
        if pane_key == "controls" and not visible:
            self.organize_options_button.setFocus(Qt.FocusReason.OtherFocusReason)

    def _reflow_main_splitter(self, *, force: bool = False) -> None:
        _ = force
        self._remember_visible_pane_widths()
        widths = self._layout_widths()
        total_width = max(widths["window"], int(self.width() or self._screen_available_width or widths["window"]))
        source_visible = self._source_pane_visible()
        if source_visible:
            self.source_pane.begin_edit()
        source = min(widths["source_max"], max(widths["source"], int(self._pane_restore_widths["source"]))) if source_visible else 0
        workspace = max(widths["workspace"], total_width - source - 24)
        if source_visible and source + workspace + 24 > total_width:
            source = max(widths["source"], total_width - workspace - 24)
        self.source_pane.setVisible(source_visible)
        self.main_splitter.setSizes([source, workspace])
        if self._clustering_mode == "basic":
            controls = 0
            has_cluster_details = bool(self.cluster_data)
            details = (
                min(widths["details_max"], max(widths["details"], int(self._pane_restore_widths["details"])))
                if has_cluster_details
                else 0
            )
            gallery = max(widths["gallery"], workspace - details - 18)
            if gallery + details > workspace:
                details = max(widths["details"], workspace - widths["gallery"])
                gallery = max(widths["gallery"], workspace - details)
            self.clustering_pane.setVisible(False)
            self.cluster_right_splitter.setVisible(has_cluster_details)
            self.clustering_splitter.setSizes([controls, gallery, details])
            return

        controls = min(widths["controls_max"], max(widths["controls"], int(self._pane_restore_widths["controls"]))) if self._pane_visibility["controls"] else 0
        show_details = self._pane_visibility["details"] and any(self.cluster_data.values())
        details = min(widths["details_max"], max(widths["details"], int(self._pane_restore_widths["details"]))) if show_details else 0
        gallery = max(widths["gallery"], workspace - controls - details - 18)
        visible_side_total = controls + details
        if gallery + visible_side_total > workspace:
            remaining_for_sides = max(0, workspace - widths["gallery"])
            if controls and details:
                controls = max(widths["controls"], min(controls, int(remaining_for_sides * 0.55)))
                details = max(widths["details"], remaining_for_sides - controls)
            elif controls:
                controls = max(widths["controls"], remaining_for_sides)
            elif details:
                details = max(widths["details"], remaining_for_sides)
            gallery = max(widths["gallery"], workspace - controls - details)
        self.clustering_pane.setVisible(self._pane_visibility["controls"])
        self.cluster_right_splitter.setVisible(show_details)
        self.clustering_splitter.setSizes([controls, gallery, details])

    def apply_screen_geometry_constraints(self, available_size: tuple[int, int]) -> None:
        width, height = available_size
        self._screen_available_width = max(1, int(width))
        self._screen_available_height = max(1, int(height))
        widths = self._layout_widths()
        self._apply_header_responsive_state()
        min_height = min(900, max(720, self._screen_available_height))
        self.setMinimumSize(widths["window"], min_height)
        self.source_pane.setMinimumWidth(widths["source"])
        self.source_pane.setMaximumWidth(widths["source_max"])
        self.clustering_pane.setMinimumWidth(widths["controls"])
        self.clustering_pane.setMaximumWidth(widths["controls_max"])
        self.gallery_pane.setMinimumWidth(widths["gallery"])
        self.cluster_pane.setMinimumWidth(widths["details"])
        self.cluster_pane.setMaximumWidth(widths["details_max"])
        self.workspace_stack.setMinimumWidth(widths["workspace"])
        self.current_folder_label.setMinimumWidth(widths["activity"])
        if self.faces_pane is not None:
            self.faces_pane.setMinimumWidth(widths["faces"])
        if self.names_pane is not None:
            self.names_pane.setMinimumWidth(widths["faces"])
        if self.library_pane is not None:
            self.library_pane.setMinimumWidth(widths["faces"])
        self._reflow_main_splitter(force=True)

    def _apply_header_responsive_state(self) -> None:
        scale = int(self.theme_manager.text_scale) if self.theme_manager is not None else 100
        compact = self._screen_available_width < COMPACT_LAYOUT_WIDTH or scale >= 150
        self.jobs_widget.set_compact(compact)
        self.runtime_badge.set_compact(compact)
        self.feature_label.setVisible(not (self._screen_available_width <= 1280 and scale >= 150))
        self.scope_summary_label.setMinimumHeight(self.edit_roots_button.sizeHint().height())

    def _queue_text_scale_reflow(self, _text_scale: int) -> None:
        if not self._is_shutting_down:
            self._text_scale_reflow_timer.start(0)

    def _apply_text_scale_reflow(self) -> None:
        if self._is_shutting_down:
            return
        central = self.centralWidget()
        if central is not None:
            central.updateGeometry()
            for child in central.findChildren(QWidget):
                child.updateGeometry()
            layout = central.layout()
            if layout is not None:
                layout.invalidate()
                layout.activate()
        if self.faces_pane is not None:
            self.faces_pane.reflow_for_text_scale()
        self._apply_header_responsive_state()
        self.apply_screen_geometry_constraints(
            (self._screen_available_width, self._screen_available_height)
        )

    def _layout_widths(self) -> dict[str, int]:
        # Give the on-demand manager enough width for its actions at large text sizes.
        scale = int(self.theme_manager.text_scale) if self.theme_manager is not None else 100
        folder_width = 440 if scale >= 150 else 300
        screen_width = int(self._screen_available_width or MIN_SUPPORTED_SCREEN_WIDTH)
        compact = int(self._screen_available_width or MIN_SUPPORTED_SCREEN_WIDTH) < COMPACT_LAYOUT_WIDTH
        if compact:
            return {
                "window": min(COMPACT_LAYOUT_WIDTH, max(800, int(self._screen_available_width or 1080))),
                "source": max(240, min(folder_width, screen_width - 744)),
                "source_max": max(280, folder_width + 40),
                "workspace": 720,
                "controls": 240,
                "controls_max": 320,
                "gallery": 340,
                "details": 200,
                "details_max": 300,
                "faces": 720,
                "activity": 120,
                "health": 100,
            }
        medium = int(self._screen_available_width or MIN_SUPPORTED_SCREEN_WIDTH) < MEDIUM_LAYOUT_WIDTH
        if medium:
            return {
                "window": 1440,
                "source": max(280, min(folder_width, screen_width - 924)),
                "source_max": max(320, folder_width + 40),
                "workspace": 900,
                "controls": 300,
                "controls_max": 380,
                "gallery": 520,
                "details": 300,
                "details_max": 440,
                "faces": 900,
                "activity": 180,
                "health": 110,
            }
        return {
            "window": 1440,
            "source": max(320, min(folder_width, screen_width - 1064)),
            "source_max": max(360, folder_width + 40),
            "workspace": 1040,
            "controls": 380,
            "controls_max": 460,
            "gallery": 760,
            "details": 440,
            "details_max": 680,
            "faces": 1040,
            "activity": 280,
            "health": 130,
        }

    def _apply_gallery_action_visibility(self) -> None:
        if self._clustering_mode == "advanced":
            self.gallery_pane.set_action_visibility(
                show_actions=True,
                show_metadata_actions=True,
                show_file_actions=True,
            )
            return
        self.gallery_pane.set_action_visibility(
            show_actions=True,
            show_metadata_actions=False,
            show_file_actions=True,
        )

    def _apply_safety_state(self) -> None:
        read_only = self._read_only_mode()
        self.gallery_pane.set_read_only_mode(read_only)
        if hasattr(self, "photo_gallery"):
            self.photo_gallery.set_read_only_mode(read_only)
        if self.tags_pane is not None:
            self.tags_pane.set_read_only_mode(read_only)
        if self.faces_pane is not None:
            self.faces_pane.set_read_only_mode(read_only)
        if self.names_pane is not None:
            self.names_pane.set_read_only_mode(read_only)
        if self.library_pane is not None:
            self.library_pane.set_read_only_mode(read_only)
        self.source_pane.set_read_only_mode(read_only)
        self._refresh_health_badge()

    def _apply_runtime_status(self) -> None:
        self.performance_profile = self._effective_performance_profile()
        # Applying Settings only invalidates the snapshot.  The caller starts
        # the coordinated readiness job after the remaining settings/services
        # are updated, keeping imports and provider probes off the Qt thread.
        self.execution_policy = ExecutionPolicy(
            preferred_mode=self._preferred_execution_mode(),
            reason="Runtime readiness is being refreshed in the background.",
        )
        self._startup_readiness_report = None
        self._startup_readiness_error = ""
        self.runtime_badge.update_runtime(None, None)
        if self.faces_pane is not None:
            self.faces_pane.reset_similarity_execution_services()
        self._refresh_health_badge()

    def open_tag_manager(self) -> None:
        self.set_active_workspace("tags")
        if self.tags_pane is not None:
            self.tags_pane.refresh()

    def _on_cluster_selection_target_changed(self, _target: SelectionTarget | None) -> None:
        self.gallery_pane.refresh_selection_target_hint()
        self._refresh_tags_suggestion_state()
        if self.library_pane is not None:
            target = _target
            if target is None:
                self.library_pane.set_selected_cluster("", ())
            else:
                comparison_key = str(target.source_context.get("comparison_key") or target.source_context.get("backend") or "cluster")
                try:
                    cluster_id = int(target.source_context.get("cluster_id", -1) or -1)
                except (TypeError, ValueError):
                    cluster_id = -1
                self.library_pane.set_selected_cluster(f"{comparison_key}:{cluster_id}", target.as_list())

    @staticmethod
    def _cluster_selection_identity(target: SelectionTarget | None) -> tuple[str, int, tuple[str, ...]] | None:
        if target is None:
            return None
        comparison_key = str(target.source_context.get("comparison_key") or target.source_context.get("backend") or "")
        try:
            cluster_id = int(target.source_context.get("cluster_id", -1))
        except (TypeError, ValueError):
            cluster_id = -1
        return comparison_key, cluster_id, tuple(sorted(str(path) for path in target.as_list()))

    def _refresh_tags_suggestion_state(self) -> None:
        if self.tags_pane is None:
            return
        tags, target = self._selected_cluster_meaning_tags()
        running = self._tag_suggestion_job is not None
        if target is None:
            self.tags_pane.set_cluster_suggestion_state(
                "Group context: select a result group to see its saved tags, generated labels, and description.",
                can_generate=False,
                can_apply=False,
            )
            return
        comparison_key = str(target.source_context.get("comparison_key") or target.source_context.get("backend") or "")
        try:
            cluster_id = int(target.source_context.get("cluster_id", -1))
        except (TypeError, ValueError):
            cluster_id = -1
        summary = self.cluster_tag_summaries.get(comparison_key, {}).get(cluster_id)
        explanation = self.cluster_explanations.get(comparison_key, {}).get(cluster_id)
        context_lines: list[str] = []
        if summary is not None and summary.top_tags:
            context_lines.append(
                "Saved tags: " + ", ".join(f"{tag} ({count})" for tag, count in summary.top_tags[:5])
            )
        if explanation is not None:
            if explanation.representative_images_note:
                context_lines.append(explanation.representative_images_note)
            if explanation.cluster_quality_score is not None:
                context_lines.append(f"Cluster quality: {explanation.cluster_quality_score:.3f}")
        if tags:
            context_lines.append("Suggested tags: " + ", ".join(tags))
        elif not running:
            context_lines.append("Suggested tags are not available yet; choose Generate suggestions to create them.")
        context = " | ".join(context_lines)
        if running:
            self.tags_pane.set_cluster_suggestion_state(
                f"{target.label} · generating suggestions…", can_generate=False, can_apply=False
            )
            return
        if tags:
            self.tags_pane.set_cluster_suggestion_state(
                f"{target.label} — {context}", can_generate=True, can_apply=True
            )
            return
        self.tags_pane.set_cluster_suggestion_state(
            f"{target.label} — {context}", can_generate=True, can_apply=False
        )

    def _run_tag_filter_from_tags_workspace(self, tags: list[str], match: str) -> None:
        if self.tags_pane is not None:
            self.tags_pane.set_filter(tags, match)
        self.set_active_workspace("clustering")
        self.run_clustering(tag_filtered=True)

    def generate_cluster_tag_suggestions(self) -> None:
        if self._tag_suggestion_job is not None:
            self.footer_bar.set_status("Cluster tag suggestions are already being generated.")
            return
        target = self.cluster_pane.current_selection_target()
        selection_identity = self._cluster_selection_identity(target)
        if target is None or selection_identity is None:
            errorBox("Select a cluster", "Select a cluster before generating tag suggestions.")
            return
        comparison_key, cluster_id, source_paths = selection_identity
        if not source_paths:
            errorBox("Empty cluster", "The selected cluster does not contain any photos to inspect.")
            return
        self._tag_suggestion_generation += 1
        generation = self._tag_suggestion_generation
        selected_models = list(self.clustering_pane.selected_embedding_models())
        use_onnx = bool(self.clustering_pane.onnx_checkbox.isChecked())
        use_embedding_cache_lookup = bool(self.clustering_pane.embedding_cache_lookup_checkbox.isChecked())
        profile = self.performance_profile
        preferred_mode = self._preferred_execution_mode()
        snapshot_key = self._gallery_snapshot_key or f"selection:{comparison_key}:{cluster_id}:{len(source_paths)}"

        def _run(progress, cancel_check):
            from app.services.cluster_meanings import ClusterMeaningService
            from ml.embeddings import EmbeddingService, ModelManager

            runtime_service = RuntimeCapabilityService()
            execution_policy = runtime_service.select_policy(preferred_mode)
            if execution_policy.cuda_required_unavailable:
                raise RuntimeError(execution_policy.error or execution_policy.reason)
            progress(2, "Preparing the selected cluster for tag suggestions…")
            fingerprints: dict[str, tuple[int, int]] = {}
            for index, image_path in enumerate(source_paths, start=1):
                raise_if_cancelled(cancel_check)
                try:
                    stat = Path(image_path).stat()
                    fingerprints[image_path] = (int(stat.st_mtime_ns), int(stat.st_size))
                except OSError:
                    continue
                if index == len(source_paths) or index % 20 == 0:
                    progress(min(12, int(index * 12 / len(source_paths))), "Checking selected photo versions…")
            model_manager = ModelManager(
                use_onnx=use_onnx,
                execution_policy=execution_policy,
                runtime_service=runtime_service,
                performance_profile=profile,
                allow_model_downloads=False,
            )
            embedding_service = EmbeddingService(model_manager=model_manager, performance_profile=profile)
            return ClusterMeaningService().generate(
                clusters_by_key={comparison_key: {cluster_id: list(source_paths)}},
                all_image_paths=list(source_paths),
                snapshot_key=snapshot_key,
                path_fingerprints=fingerprints,
                embedding_service=embedding_service,
                selected_models=selected_models,
                requested_model="auto",
                use_embedding_cache_lookup=use_embedding_cache_lookup,
                progress_callback=progress,
                cancel_check=cancel_check,
            )

        job = AsyncJob(_run)
        self._tag_suggestion_job = job
        thread_holder: dict[str, object] = {}
        self._refresh_tags_suggestion_state()

        def _finish(status: str, error: str = "") -> None:
            self.job_manager.finish(job_id, status=status, error=error)
            if self._tag_suggestion_job is job:
                self._tag_suggestion_job = None
                self._tag_suggestion_job_id = None

        def _cleanup() -> None:
            thread = thread_holder.get("thread")
            self._release_async_refs(job, thread)
            if self._tag_suggestion_thread is thread:
                self._tag_suggestion_thread = None
            self._refresh_tags_suggestion_state()

        def _done(result) -> None:
            _finish("finished")
            meanings, _metrics = result
            meaning = meanings.get(comparison_key, {}).get(cluster_id)
            if generation != self._tag_suggestion_generation or self._cluster_selection_identity(self.cluster_pane.current_selection_target()) != selection_identity:
                self.footer_bar.set_status("Generated tag suggestions were discarded because the selected cluster changed.")
                return
            if meaning is not None:
                self.cluster_meanings.setdefault(comparison_key, {})[cluster_id] = meaning
                self.cluster_pane.update_clusters(
                    self.cluster_data,
                    membership_by_image=self.membership_by_image,
                    metrics_by_backend=self.metrics_by_backend,
                    cluster_summaries=self.cluster_tag_summaries,
                    cluster_explanations=self.cluster_explanations,
                    cluster_meanings=self.cluster_meanings,
                    preserve_selection=True,
                )
            self.footer_bar.set_status("Cluster tag suggestions are ready." if meaning and meaning.status == "ok" else "No usable tag suggestions were available for this cluster.")

        def _failed(message: str) -> None:
            _finish("failed", str(message))
            self.footer_bar.set_status(f"Cluster tag suggestion generation failed: {message}")
            errorBox("Tag suggestions failed", str(message))

        def _cancelled() -> None:
            _finish("cancelled")
            self.footer_bar.set_status("Cluster tag suggestion generation cancelled.")

        job.progress.connect(lambda value, text: self.job_manager.update(job_id, progress=value, text=text))
        job.progress.connect(lambda _value, text: self._set_activity(text))
        job.completed.connect(_done)
        job.completed.connect(lambda _result: _cleanup())
        job.failed.connect(_failed)
        job.failed.connect(lambda _message: _cleanup())
        job.cancelled.connect(_cancelled)
        job.cancelled.connect(_cleanup)
        def _launch(_use_cpu_fallback: bool = False) -> None:
            thread = start_job_in_thread(job)
            thread_holder["thread"] = thread
            self._tag_suggestion_thread = thread
            self._retain_async_refs(job, thread)

        job_id = self._submit_app_async_job(
            job,
            JobSpec(
                "Generating group tag suggestions",
                origin="Organize",
                uses_gpu=preferred_mode != "cpu",
                source_reads=tuple(source_paths),
                data_home_write=use_embedding_cache_lookup,
                model_cache_read=True,
            ),
            _launch,
        )
        self._tag_suggestion_job_id = job_id

    def _selected_cluster_meaning_tags(self) -> tuple[list[str], SelectionTarget | None]:
        target = self.cluster_pane.current_selection_target()
        if target is None:
            return [], None
        comparison_key = str(target.source_context.get("comparison_key") or target.source_context.get("backend") or "")
        try:
            cluster_id = int(target.source_context.get("cluster_id", -1))
        except Exception:
            cluster_id = -1
        meaning = self.cluster_meanings.get(comparison_key, {}).get(cluster_id)
        if meaning is None or meaning.status != "ok" or not meaning.labels:
            return [], target
        tags: list[str] = []
        seen: set[str] = set()
        for label in meaning.labels[:3]:
            display_tag = self.image_tag_service.clean_display_tag(label.label)
            normalized = self.image_tag_service.normalize_tag(display_tag)
            if not display_tag or not normalized or normalized in seen:
                continue
            seen.add(normalized)
            tags.append(display_tag)
        return tags, target

    def apply_cluster_tag_suggestions(self) -> None:
        if self._read_only_mode():
            self.footer_bar.set_status("Read-only safety mode is enabled. Suggested tag writes are disabled.")
            self._set_activity("Read-only mode")
            return
        tags, target = self._selected_cluster_meaning_tags()
        if target is None:
            errorBox("Select a cluster", "Select a cluster before applying suggested tags.")
            return
        if not tags:
            errorBox("No tag suggestions", "Cluster Meaning has no model labels available for the selected cluster.")
            return
        message = (
            f"Apply suggested tag(s) {', '.join(tags)} to {target.count} image(s) from {target.label}?\n\n"
            "These are model-derived guesses and will be written to the app tag database only, not EXIF."
        )
        if not confirmBox("Apply suggested tags", message, parent=self):
            return
        source_paths = target.as_list()

        def _run(progress, cancel_check):
            return self.image_tag_service.apply_tag_edit(
                source_paths,
                add_tags=tags,
                mirror_to_exif=False,
                progress_callback=progress,
                cancel_check=cancel_check,
            )

        def _done(result) -> None:
            failures = list(getattr(result, "failures", []))
            affected_paths = list(getattr(result, "affected_paths", []))
            self._set_activity("Ready")
            if affected_paths:
                self._on_gallery_metadata_changed(affected_paths)
                if self.tags_pane is not None:
                    self.tags_pane.refresh()
            if failures:
                errorBox("Suggested tags partly failed", "\n".join(failures[:8]))
                return
            infoBox("Suggested tags applied", f"Added {', '.join(tags)} to {len(affected_paths)} image(s).")

        job = AsyncJob(_run)
        thread_holder: dict[str, object] = {}

        def _cleanup() -> None:
            thread = thread_holder.get("thread")
            self._release_async_refs(job, thread)

        job.progress.connect(
            lambda value, status: self.job_manager.update(
                suggested_tags_job_id,
                progress=value,
                text=status,
            )
        )
        job.progress.connect(lambda _value, status: self._set_activity(status))

        def _completed(result) -> None:
            failures = list(getattr(result, "failures", []))
            if failures:
                self.job_manager.finish(
                    suggested_tags_job_id,
                    status="failed",
                    error="; ".join(str(item) for item in failures[:8]),
                )
            else:
                self.job_manager.finish(suggested_tags_job_id, status="finished")
            _done(result)

        def _failed(message: str) -> None:
            self.job_manager.finish(suggested_tags_job_id, status="failed", error=message)
            errorBox("Suggested tags failed", message)

        def _cancelled() -> None:
            self.job_manager.finish(suggested_tags_job_id, status="cancelled")
            self.footer_bar.set_status("Suggested tag update cancelled.")

        job.completed.connect(_completed)
        job.completed.connect(lambda _result: _cleanup())
        job.failed.connect(_failed)
        job.failed.connect(lambda _message: _cleanup())
        job.cancelled.connect(_cancelled)
        job.cancelled.connect(_cleanup)
        def _launch(_use_cpu_fallback: bool = False) -> None:
            thread = start_job_in_thread(job)
            thread_holder["thread"] = thread
            self._retain_async_refs(job, thread)

        suggested_tags_job_id = self._submit_app_async_job(
            job,
            JobSpec(
                "Applying suggested tags",
                origin="Organize",
                io_bound=True,
                source_reads=tuple(source_paths),
                data_home_write=True,
            ),
            _launch,
        )

    def _create_settings_dialog(self, *, parent=None) -> ProductionSettingsDialog:
        return ProductionSettingsDialog(
            self.settings_store,
            self.runtime_service,
            describe_rebuildable_caches=self.cache_maintenance_service.describe_rebuildable_caches,
            describe_generated_storage=self._describe_generated_storage,
            clear_rebuildable_caches=self._clear_rebuildable_caches,
            clear_library_catalog=self._clear_library_catalog,
            clear_runtime_temp_files=self._clear_runtime_temp_files,
            clear_face_storage=self._clear_face_storage,
            clear_model_caches=self._clear_model_caches,
            clear_logs=self._clear_logs,
            clear_runtime_reports=self._clear_runtime_reports,
            clear_model_assets=self._clear_model_assets,
            can_clear_rebuildable_caches=lambda: not self._background_runtime_work_active(),
            data_home_manager=self.data_home_manager,
            active_source_roots_provider=lambda: tuple(self.source_pane.active_scope.roots),
            runtime_layout=self.runtime_layout,
            support_metadata_provider=self._support_metadata,
            model_download_controller=self.model_download_controller,
            job_manager=self.job_manager,
            work_coordinator=self.work_coordinator,
            auto_refresh=not self._packaged_launch_smoke,
            parent=self if parent is None else parent,
        )

    def _offer_operation_recovery(self, operation_id: str) -> None:
        """Keep the latest completed file operation accessible from any workspace."""
        self._last_recovery_operation_id = operation_id
        self.recover_operation_button.show()
        self._sync_scope_strip_visibility()
        self.library_pane.invalidate_recent_recovery()

    def _open_duplicate_results(self) -> None:
        self._workspace_sections["tools"] = "duplicates"
        self.set_active_workspace("tools")

    def open_settings_dialog(
        self,
        initial_tab: str | None = None,
        *,
        operation_id: str = "",
        model_action: str = "",
    ) -> bool:
        focus_return = QApplication.focusWidget()
        dialog = self._create_settings_dialog(parent=self)
        if operation_id:
            dialog.focus_recovery_operation(operation_id)
        appearance_snapshot = self._connect_settings_appearance_preview(dialog)
        dialog.runtime_rescanned.connect(self._begin_startup_readiness_check)
        if initial_tab:
            aliases = {
                "models": "Clustering Models",
                "face models": "Face Models",
            }
            target_tab = aliases.get(str(initial_tab).casefold(), str(initial_tab))
            dialog.select_section(target_tab)
        if model_action == "import_siglip":
            dialog.request_siglip_import()
        elif model_action == "download_siglip":
            dialog.request_model_download("siglip")
        elif model_action == "choose_face_models":
            dialog._choose_external_face_model_root()
        elif model_action == "install_recommended_faces":
            pack = "edge" if self._small_machine_enabled() else "recommended"
            dialog.face_model_pack_combo.setCurrentIndex(dialog.face_model_pack_combo.findData(pack))
            QTimer.singleShot(0, dialog._install_selected_face_model_pack)
        dialog_result = dialog.exec()
        face_models_changed = bool(dialog.face_model_inventory_changed())
        if dialog_result != dialog.DialogCode.Accepted:
            self._restore_settings_appearance(appearance_snapshot)
            if face_models_changed:
                self._reload_face_services_from_settings()
                self._begin_startup_readiness_check()
            self._refresh_workspace_ui()
            self._restore_focus_after_dialog(focus_return, self.settings_button)
            return bool(face_models_changed)
        self._apply_settings_values(dialog.values())
        self.footer_bar.set_status("Production settings updated.")
        self._set_activity("Settings updated")
        self._refresh_footer_storage_usage()
        self._refresh_workspace_ui()
        self._restore_focus_after_dialog(focus_return, self.settings_button)
        return True

    def _restore_focus_after_dialog(self, target: QWidget | None, fallback: QWidget) -> None:
        """Return keyboard users to the control that opened a modal surface."""

        candidate = target
        try:
            usable = bool(
                candidate is not None
                and not sip.isdeleted(candidate)
                and candidate.isEnabled()
                and candidate.isVisibleTo(self)
            )
        except RuntimeError:
            usable = False
        if not usable:
            candidate = fallback
        try:
            if candidate is not None and not sip.isdeleted(candidate) and candidate.isEnabled():
                candidate.setFocus(Qt.FocusReason.OtherFocusReason)
        except RuntimeError:
            return

    def _connect_settings_appearance_preview(
        self,
        dialog: ProductionSettingsDialog,
    ) -> tuple[str, str, int] | None:
        manager = self.theme_manager
        if manager is None:
            return None
        snapshot = (
            str(manager.theme_preference),
            str(manager.viewer_backdrop),
            int(manager.text_scale),
        )
        dialog.appearance_preview_requested.connect(self._preview_settings_appearance)
        return snapshot

    def _preview_settings_appearance(self, theme: str, backdrop: str, text_scale: int) -> None:
        manager = self.theme_manager
        if manager is None:
            return
        manager.set_text_scale(text_scale, persist=False)
        manager.set_preferences(theme, backdrop, persist=False)

    def _restore_settings_appearance(self, snapshot: tuple[str, str, int] | None) -> None:
        manager = self.theme_manager
        if manager is None or snapshot is None:
            return
        theme, backdrop, text_scale = snapshot
        manager.set_text_scale(text_scale, persist=False)
        manager.set_preferences(theme, backdrop, persist=False)

    def _queue_thumbnail_budget_prune(self) -> None:
        """Bring the derived preview store toward a newly selected disk budget."""
        service = self.gallery_pane.thumbnail_service
        budget = self._resource_budgets.thumbnail_mib

        def run(progress, cancelled):
            if not cancelled() and self._resource_budgets.thumbnail_mib == budget:
                progress(-1, "Removing older rebuildable thumbnails…")
                service.prune_cache()

        job = AsyncJob(run)

        def _launch(_use_cpu):
            thread = start_job_in_thread(job)
            self._retain_async_refs(job, thread)
            thread.finished.connect(lambda: self._release_async_refs(job, thread))
            thread.finished.connect(lambda: defer_async_job_dispose(job))

        self._submit_app_async_job(job, JobSpec(
            "Applying thumbnail cache budget", origin="Storage", foreground=False,
            io_bound=True, data_home_write=True,
        ), _launch)

    def _apply_settings_values(self, values: dict[str, object]) -> None:
        previous_thumbnail_budget = self._resource_budgets.thumbnail_mib
        previous_source_policy = self._source_admission_policy()
        for key, value in self.settings_registry.validate_values(values).items():
            self.settings_registry.set(self.settings_store, key, value)
        self.settings_store.sync()
        self._resource_budgets = self._read_custom_budgets()
        self._apply_custom_cpu_limit()
        set_active_resource_budgets(self._resource_budgets)
        self.session_controller.resource_budgets = self._resource_budgets
        if self.theme_manager is not None:
            self.theme_manager.configure(self.settings_store)
        self._small_face_probe_requested = self._workspace_group(self._active_workspace) == "people"
        self._apply_runtime_status()
        self.work_coordinator.gpu_policy = self._gpu_conflict_policy()
        self.work_coordinator.set_capacities(
            cpu=self._scheduled_cpu_capacity(),
            io=self._resource_budgets.jobs or (1 if self._small_machine_enabled() else 2),
        )
        self._apply_workspace_preferences()
        if self._resource_budgets.thumbnail_mib and self._resource_budgets.thumbnail_mib != previous_thumbnail_budget:
            self._queue_thumbnail_budget_prune()
        self._apply_safety_state()
        self.session_controller.set_keep_worker_warm(self._keep_worker_warm())
        self._reload_face_services_from_settings()
        self._begin_startup_readiness_check()
        current_source_policy = self._source_admission_policy()
        if current_source_policy != previous_source_policy:
            if self.library_pane is not None:
                self.library_pane.catalog.set_source_admission_policy(current_source_policy)
            self._load_gallery_scope(self.source_pane.active_scope)

    def _reload_face_services_from_settings(self) -> None:
        if self.faces_pane is None:
            self._face_service_cache = {}
            self.face_services_global = {}
            self.face_services_session = {}
            self.face_service_global = None
            self.face_service_session = None
            if self.names_pane is not None:
                self.names_pane.status_label.setText("Face settings changed. Reload People to use the selected pipeline.")
                self.names_pane.refresh_button.setEnabled(False)
                self._start_names_workspace_load()
            return
        self._cancel_faces_workspace_load()
        self.faces_pane.setEnabled(False)
        self.footer_bar.set_status("Reloading People services for the updated settings…")
        if self._faces_init_job is not None:
            self._faces_reload_pending = True
            return
        self._start_faces_workspace_load(reload_existing=True)

    def _post_startup_checks(self) -> None:
        if self._is_shutting_down or self._close_pending or not self.isVisible():
            return
        if not self.settings_store.value("setup/completed", False, bool):
            self.settings_store.setValue("setup/completed", True)
        self._maybe_show_last_crash_notice()
        self._refresh_health_badge()
        self._begin_startup_readiness_check()

    def _request_face_model_download(self, model_name: str) -> None:
        model_name = str(model_name or "facenet").strip().lower()
        require_text = model_name in TEXT_MODEL_ORDER
        if self.model_asset_service.model_available_without_download(model_name, require_text=require_text):
            self._reload_face_services_from_settings()
            self.footer_bar.set_status(f"{model_label(model_name)} is already available locally. Scan again to continue.")
            return
        if self._model_download_job_id is not None or self.model_download_controller.is_running():
            infoBox(
                "Model download already running",
                "Another model download is active. Open Jobs to monitor or cancel it, then scan again.",
            )
            return
        if not confirmBox(
            "Install face model?",
            (
                f"Face scanning needs {model_label(model_name)} model files.\n\n"
                f"Download location: {self.settings.cache_dir}\n\n"
                "The download is checksum-verified, shared across runs, resumable from the cache, "
                "visible in Jobs, and cancellable.\n\n"
                "Install it now?"
            ),
            parent=self,
        ):
            self.footer_bar.set_status("Face-model installation cancelled. No download was started.")
            if self.faces_pane is not None:
                self.faces_pane.cancel_pending_face_scan()
            return
        self._active_post_install_model_name = model_name
        if not self._queue_model_download([ModelDownloadItem(model_name, require_text=require_text)]):
            self._active_post_install_model_name = None
            if self.faces_pane is not None:
                self.faces_pane.cancel_pending_face_scan()
            errorBox("Model download could not start", "Open Settings > Face Models and try the installation again.")

    def _maybe_show_last_crash_notice(self) -> None:
        app = QApplication.instance()
        if app is not None and str(app.platformName() or "").strip().lower() == "offscreen":
            return
        crash_path = self.runtime_layout.last_crash_json
        if not crash_path.exists():
            return
        try:
            crash_mtime = str(int(crash_path.stat().st_mtime))
        except OSError:
            crash_mtime = "unknown"
        last_seen = self.settings_store.value("diagnostics/last_seen_crash_mtime", "", str)
        if last_seen == crash_mtime:
            return
        self.settings_store.setValue("diagnostics/last_seen_crash_mtime", crash_mtime)
        self.settings_store.sync()
        infoBox(
            "Previous crash report found",
            (
                "The previous production run wrote a crash record. "
                "Open Settings > Support to view it or export a support bundle.\n\n"
                f"Crash record: {crash_path}"
            ),
        )

    def _clear_rebuildable_caches(self, *, progress_callback=None, cancel_check=None):
        before = self.cache_maintenance_service.describe_rebuildable_caches(cancel_check=cancel_check)
        raise_if_cancelled(cancel_check)
        cleared_targets, failures = self._clear_embedding_cache(cancel_check=cancel_check)
        cancelled_after_commit = False
        try:
            disk_cleared, disk_failures = self.cache_maintenance_service.clear_rebuildable_disk_targets(
                exclude={"embeddings.sqlite3"},
                progress_callback=progress_callback,
                cancel_check=cancel_check,
            )
            cleared_targets.extend(disk_cleared)
            failures.extend(disk_failures)
            raise_if_cancelled(cancel_check)
        except Cancelled:
            if not cleared_targets:
                raise
            cancelled_after_commit = True
            failures.append(
                "Cancellation arrived after a cache target committed; completed removals are retained and any staged cleanup can be retried."
            )
        retry_targets = self.cache_maintenance_service.pending_rebuildable_cleanup_targets()
        after = self.cache_maintenance_service.describe_rebuildable_caches(cancel_check=None)
        return CacheClearResult(
            cleared_targets=tuple(cleared_targets),
            freed_bytes=max(0, int(before.total_bytes - after.total_bytes)),
            failures=tuple(failures),
            completion_survives_cancellation=cancelled_after_commit or bool(retry_targets),
            retry_targets=retry_targets,
        )

    def _describe_generated_storage(self, *, progress_callback=None, cancel_check=None):
        return self.cache_maintenance_service.describe_generated_storage(
            config_location=str(self.settings_store.fileName() or "platform defaults"),
            runtime_layout=self.runtime_layout,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )

    def _clear_generated_storage_categories(self, categories: tuple[str, ...], *, progress_callback=None, cancel_check=None):
        before = self._describe_generated_storage(cancel_check=cancel_check)
        cleared_targets: list[str] = []
        failures: list[str] = []
        total = max(1, len(categories))
        for index, category in enumerate(categories):
            raise_if_cancelled(cancel_check)

            def _progress(value: int, text: str, *, _index: int = index) -> None:
                if progress_callback:
                    progress_callback(int((_index * 100 + max(0, min(100, int(value)))) / total), text)

            cleared, category_failures = self.cache_maintenance_service.clear_generated_storage_category(
                category,
                runtime_layout=self.runtime_layout,
                progress_callback=_progress,
                cancel_check=cancel_check,
            )
            cleared_targets.extend(cleared)
            failures.extend(category_failures)
        raise_if_cancelled(cancel_check)
        after = self._describe_generated_storage(cancel_check=cancel_check)
        freed_bytes = sum(
            max(0, int(before.target_bytes.get(category, 0)) - int(after.target_bytes.get(category, 0)))
            for category in categories
        )
        return CacheClearResult(
            cleared_targets=tuple(cleared_targets),
            freed_bytes=freed_bytes,
            failures=tuple(failures),
        )

    def _clear_runtime_temp_files(self, *, progress_callback=None, cancel_check=None):
        return self._clear_generated_storage_categories(
            ("temp_files",), progress_callback=progress_callback, cancel_check=cancel_check
        )

    def _clear_library_catalog(self, *, progress_callback=None, cancel_check=None):
        if self.library_pane is None:
            return CacheClearResult((), 0, ("Library workspace is unavailable.",))
        catalog = self.library_pane.catalog
        before = catalog.catalog_storage_bytes()
        catalog.clear_library_cache(
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )
        after = catalog.catalog_storage_bytes()
        # The dialog owns the worker. Refresh the Qt view on the next normal
        # workspace update rather than touching widgets from that worker.
        self._library_catalog_refresh_pending = True
        return CacheClearResult(
            cleared_targets=("library_catalog",),
            freed_bytes=max(0, int(before - after)),
            failures=(),
        )

    def _clear_face_storage(self, *, progress_callback=None, cancel_check=None):
        before = self._describe_generated_storage(cancel_check=cancel_check)
        if progress_callback:
            progress_callback(0, "Clearing recoverable face-library storage")
        cleared, failures = self.cache_maintenance_service.clear_face_storage_targets(
            cancel_check=cancel_check,
        )
        # Once the first database commits, the service deliberately completes
        # the small managed batch.  Do not reinterpret a late Cancel click as
        # if no files changed.
        after = self._describe_generated_storage(cancel_check=None)
        self.face_storage_cleared.emit()
        freed_bytes = sum(
            max(0, int(before.target_bytes.get(category, 0)) - int(after.target_bytes.get(category, 0)))
            for category in ("face_databases", "ann_files")
        )
        return CacheClearResult(
            cleared_targets=tuple(cleared),
            freed_bytes=freed_bytes,
            failures=tuple(failures),
            completion_survives_cancellation=True,
        )

    def _on_face_storage_cleared(self) -> None:
        seen: set[int] = set()
        services = [
            *tuple(getattr(self, "_face_service_cache", {}).values()),
            *tuple(getattr(self, "face_services_global", {}).values()),
            *tuple(getattr(self, "face_services_session", {}).values()),
            self.face_service_global,
            self.face_service_session,
        ]
        for service in services:
            if service is None or id(service) in seen:
                continue
            seen.add(id(service))
            release = getattr(service, "release_storage_caches", None)
            if callable(release):
                release()
        if self._can_update_widget(self.faces_pane):
            self.faces_pane._invalidate_face_storage_views()
            self.faces_pane._refresh_face_db_usage_label()
        if self._can_update_widget(self.names_pane):
            self.names_pane.refresh_names()

    def _clear_model_caches(self, *, progress_callback=None, cancel_check=None):
        return self._clear_generated_storage_categories(
            ("model_caches",), progress_callback=progress_callback, cancel_check=cancel_check
        )

    def _clear_logs(self, *, progress_callback=None, cancel_check=None):
        return self._clear_generated_storage_categories(
            ("logs",), progress_callback=progress_callback, cancel_check=cancel_check
        )

    def _clear_runtime_reports(self, *, progress_callback=None, cancel_check=None):
        return self._clear_generated_storage_categories(
            ("crash_reports", "support_bundles", "benchmarks"),
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )

    def _clear_model_assets(self, *, progress_callback=None, cancel_check=None):
        return self._clear_generated_storage_categories(
            ("model_assets",), progress_callback=progress_callback, cancel_check=cancel_check
        )

    def _clear_embedding_cache(self, *, cancel_check=None) -> tuple[list[str], list[str]]:
        db_path = Path(self.settings.embedding_cache_db)
        removed, bundle_failures = self.cache_maintenance_service.clear_sqlite_cache_bundle(
            db_path,
            cancel_check=cancel_check,
        )
        failures = list(bundle_failures)
        try:
            self.settings.cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            failures.append(f"cache_dir: {exc}")
        if failures:
            return (["embeddings.sqlite3"] if removed else []), failures
        return ["embeddings.sqlite3"], []

    @staticmethod
    def _format_bytes(size_bytes: int) -> str:
        size = float(max(0, int(size_bytes)))
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if size < 1024.0 or unit == "TB":
                return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
            size /= 1024.0
        return f"{int(size_bytes)} B"

    def _set_footer_storage_summary(self, summary: RuntimeStorageSummary) -> None:
        if not self._can_update_widget(getattr(self, "footer_bar", None)):
            return
        self._last_storage_summary = summary
        text = f"Storage: {self._format_bytes(summary.total_bytes)}"
        lines = [f"Runtime root: {summary.runtime_root}", ""]
        labels = {
            "rebuildable_caches": "Rebuildable caches",
            "runtime_temp_files": "Runtime temp files",
            "tag_database": "Tag database",
            "other_cache_data": "Other cache data",
            "logs": "Logs",
            "crash_reports": "Crash reports",
            "benchmarks": "Benchmarks",
            "support_bundles": "Support bundles",
            "model_assets": "Model assets",
        }
        for key, label in labels.items():
            lines.append(f"{label}: {self._format_bytes(summary.target_bytes.get(key, 0))}")
        lines.append("")
        lines.append("Clear rebuildable data removes caches, temporary files, support bundles, and benchmark artifacts.")
        lines.append("Tags, logs, crash records, and model assets are preserved.")
        self.footer_bar.set_storage_usage(text, tooltip="\n".join(lines))

    def _refresh_footer_storage_usage(self) -> None:
        if self._is_shutting_down or not self._can_update_widget(getattr(self, "footer_bar", None)):
            return
        if self._storage_clear_job is not None:
            return
        if self._storage_usage_job is not None:
            return
        self._storage_usage_generation += 1
        generation = self._storage_usage_generation
        self.footer_bar.set_storage_usage("Storage: scanning...", tooltip="Scanning runtime storage usage...")
        self._update_footer_storage_state()

        def _run(progress, cancel_check):
            raise_if_cancelled(cancel_check)
            return self.cache_maintenance_service.describe_runtime_storage(
                self.runtime_layout,
                progress_callback=progress,
                cancel_check=cancel_check,
            )

        job = AsyncJob(_run)
        self._storage_usage_job = job
        thread_holder: dict[str, object | None] = {"thread": None}

        def _current_generation() -> bool:
            return generation == self._storage_usage_generation

        def _cleanup() -> None:
            thread = thread_holder.get("thread")
            if thread is not None:
                self._release_async_refs(job, thread)
            if self._storage_usage_thread is thread:
                self._storage_usage_thread = None
            if self._storage_usage_job is job:
                self._storage_usage_job = None
            self._update_footer_storage_state()

        def _done(payload: object) -> None:
            if self._is_shutting_down:
                _cleanup()
                return
            if _current_generation() and isinstance(payload, RuntimeStorageSummary):
                self._set_footer_storage_summary(payload)
            _cleanup()

        def _failed(message: str) -> None:
            if self._is_shutting_down:
                _cleanup()
                return
            if _current_generation() and self._can_update_widget(getattr(self, "footer_bar", None)):
                self.footer_bar.set_storage_usage("Storage: unavailable", tooltip=f"Storage refresh failed: {message}")
                LOGGER.warning("Footer storage refresh failed: %s", message)
            _cleanup()

        job.completed.connect(_done)
        job.failed.connect(_failed)
        job.cancelled.connect(_cleanup)

        def _launch(_use_cpu_fallback: bool = False) -> None:
            thread = start_job_in_thread(job)
            thread_holder["thread"] = thread
            self._storage_usage_thread = thread
            self._retain_async_refs(job, thread)

        self._submit_app_async_job(
            job,
            JobSpec(
                "Scanning runtime storage",
                origin="Storage",
                foreground=False,
                io_bound=True,
                data_home_read=True,
            ),
            _launch,
        )
        self._update_footer_storage_state()

    def _request_runtime_storage_clear(self) -> None:
        if self._background_runtime_work_active():
            self.footer_bar.set_status("Wait for background work to finish before clearing caches.")
            self._set_activity("Busy")
            self._update_footer_storage_state()
            return
        summary = self._last_storage_summary
        current_usage_text = self._format_bytes(summary.total_bytes) if summary is not None else "still scanning"
        if not confirmBox(
            "Clear caches and generated runtime data",
            (
                "This clears rebuildable caches, runtime temp files, support bundles, benchmark artifacts, and in-memory gallery caches.\n\n"
                f"Current runtime storage: {current_usage_text}.\n"
                "Tag data, logs, crash records, and model assets are preserved."
            ),
            parent=self,
        ):
            return
        self.gallery_pane.clear_memory_caches(reload_visible=False)
        self.footer_bar.set_status("Clearing caches and generated runtime data...")
        self._set_activity("Clearing caches...")
        self._update_footer_storage_state()

        def _run(progress, cancel_check):
            progress(-1, "Clearing caches and generated runtime data...")
            before = self.cache_maintenance_service.describe_runtime_storage(
                self.runtime_layout,
                cancel_check=cancel_check,
            )
            raise_if_cancelled(cancel_check)
            cleared_targets, failures = self._clear_embedding_cache(cancel_check=cancel_check)
            cancelled_after_commit = False
            try:
                disk_cleared, disk_failures = self.cache_maintenance_service.clear_runtime_cleanup_targets(
                    self.runtime_layout,
                    exclude={"embeddings.sqlite3"},
                    progress_callback=progress,
                    cancel_check=cancel_check,
                )
                cleared_targets.extend(disk_cleared)
                failures.extend(disk_failures)
                raise_if_cancelled(cancel_check)
            except Cancelled:
                if not cleared_targets:
                    raise
                cancelled_after_commit = True
                failures.append(
                    "Cancellation arrived after a cache target committed; completed removals are retained and staged cleanup can be retried."
                )
            retry_targets = self.cache_maintenance_service.pending_rebuildable_cleanup_targets()
            after = self.cache_maintenance_service.describe_runtime_storage(
                self.runtime_layout,
                cancel_check=None,
            )
            return CacheClearResult(
                cleared_targets=tuple(cleared_targets),
                freed_bytes=max(0, int(before.total_bytes - after.total_bytes)),
                failures=tuple(failures),
                completion_survives_cancellation=cancelled_after_commit or bool(retry_targets),
                retry_targets=retry_targets,
            )

        job = AsyncJob(_run)
        self._storage_clear_job = job
        thread_holder: dict[str, object | None] = {"thread": None}

        def _cleanup() -> None:
            thread = thread_holder.get("thread")
            if thread is not None:
                self._release_async_refs(job, thread)
            if self._storage_clear_thread is thread:
                self._storage_clear_thread = None
            if self._storage_clear_job is job:
                self._storage_clear_job = None
            self._update_footer_storage_state()
            self._refresh_footer_storage_usage()

        def _done(result: object) -> None:
            if isinstance(result, CacheClearResult):
                if result.failures:
                    self.job_manager.finish(
                        storage_clear_job_id,
                        status="failed",
                        error="; ".join(result.failures[:8]),
                    )
                else:
                    self.job_manager.finish(storage_clear_job_id, status="finished")
                self.footer_bar.set_status(
                    f"Cleared {len(result.cleared_targets)} targets and freed {self._format_bytes(result.freed_bytes)}."
                )
                if result.retry_targets:
                    self.footer_bar.set_status(
                        "Cache files were detached safely; cleanup is still pending for "
                        + ", ".join(result.retry_targets)
                        + ". Run Clear again to retry."
                    )
                self._set_activity("Caches cleared")
                if result.failures:
                    LOGGER.warning("Runtime cache clear completed with errors: %s", "; ".join(result.failures))
            else:
                self.job_manager.finish(storage_clear_job_id, status="finished")
                self.footer_bar.set_status("Caches cleared.")
                self._set_activity("Caches cleared")
            if self.gallery_pane.images:
                self.gallery_pane.schedule_visible_refresh()
            _cleanup()

        def _failed(message: str) -> None:
            self.job_manager.finish(storage_clear_job_id, status="failed", error=message)
            self.footer_bar.set_status(f"Cache clear failed: {message}")
            self._set_activity("Cache clear failed")
            errorBox("Cache clear failed", message)
            _cleanup()

        def _cancelled() -> None:
            self.job_manager.finish(storage_clear_job_id, status="cancelled")
            self.footer_bar.set_status("Cache clear cancelled. Already removed rebuildable files remain removed.")
            self._set_activity("Cache clear cancelled")
            _cleanup()

        job.progress.connect(
            lambda value, status: self.job_manager.update(
                storage_clear_job_id,
                progress=value,
                text=status,
            )
        )
        job.progress.connect(lambda _value, status: self._set_activity(status))
        job.completed.connect(_done)
        job.failed.connect(_failed)
        job.cancelled.connect(_cancelled)
        def _launch(_use_cpu_fallback: bool = False) -> None:
            thread = start_job_in_thread(job)
            thread_holder["thread"] = thread
            self._storage_clear_thread = thread
            self._retain_async_refs(job, thread)

        storage_clear_job_id = self._submit_app_async_job(
            job,
            JobSpec(
                "Clearing runtime caches",
                origin="Storage",
                io_bound=True,
                data_home_write=True,
            ),
            _launch,
        )
        self._update_footer_storage_state()

    def _support_metadata(self) -> dict[str, object]:
        return {
            "workspace": self._active_workspace,
            "mode": self._clustering_mode,
            "faces_mode": self._faces_mode,
            "active_roots": list(self.source_pane.active_scope.roots),
            "last_run_metrics": self.last_run_metrics,
            "runtime": self.runtime_service.diagnostics(self._preferred_execution_mode()),
            "runtime_root": str(self.runtime_layout.root),
            "logs_dir": str(self.runtime_layout.logs_dir),
            "cache_dir": str(self.runtime_layout.cache_dir),
            "runtime_storage_bytes": getattr(self._last_storage_summary, "total_bytes", 0),
            "offline_model_downloads": self._offline_model_downloads(),
            "read_only_mode": self._read_only_mode(),
            "model_inventory": [item.__dict__ for item in self.model_asset_service.model_inventory(self.clustering_pane.selected_embedding_models())],
            "current_run_origin": self.current_run_origin,
            "current_tag_filter": list(self.current_tag_filter),
            "current_tag_match": self.current_tag_match,
        }

    def _capture_face_context(self, paths: list[str]) -> dict[str, dict[str, object]]:
        if self.faces_pane is None:
            return {}
        return {
            str(path): dict(context)
            for path in paths
            if str(path or "").strip()
            for context in [self.faces_pane.context_for_path(str(path))]
            if isinstance(context, dict) and context
        }

    def _current_clustering_filter_state(self) -> dict[str, object]:
        return {
            "tags": self.tags_pane.selected_filter_tags() if self.tags_pane is not None else [],
            "tag_match": self.tags_pane.selected_match_mode() if self.tags_pane is not None else "Any",
        }

    def _run_saved_clustering_filter(self, payload: dict) -> None:
        tags = payload.get("tags", payload.get("tag_filter", [])) if isinstance(payload, dict) else []
        if isinstance(tags, str):
            tag_values = [tag.strip() for tag in tags.split(",") if tag.strip()]
        else:
            tag_values = [str(tag).strip() for tag in list(tags or []) if str(tag).strip()]
        if not tag_values:
            errorBox("Saved clustering filter is empty", "The saved clustering filter does not contain any tags.")
            return
        tag_match = str((payload or {}).get("tag_match") or (payload or {}).get("match") or "Any").strip().lower()
        if self.tags_pane is not None:
            self.tags_pane.set_filter(tag_values, "All" if tag_match == "all" else "Any")
        self.set_active_workspace("clustering")
        self.run_clustering(tag_filtered=True)

    def _open_face_results_in_main_gallery(self, paths: list[str]) -> None:
        ordered_paths = list(dict.fromkeys(str(path) for path in paths if str(path or "").strip()))
        if not ordered_paths:
            return
        self._open_photos_in_shared_viewer(
            ordered_paths,
            self._capture_face_context(ordered_paths),
            source="People",
        )

    def _append_face_results_to_main_gallery(self, paths: list[str]) -> None:
        ordered_paths = list(dict.fromkeys(str(path) for path in paths if str(path or "").strip()))
        if not ordered_paths:
            return
        self._open_photo_set_route(
            ordered_paths,
            source="Faces results",
            title="Face results",
            return_workspace="faces",
            context_by_path=self._capture_face_context(ordered_paths),
            append=True,
        )

    def _open_named_photos_in_gallery(self, paths: list[str], name: str) -> None:
        person_name = str(name or "").strip()
        ordered_paths = self._unique_photo_paths(paths)
        if not ordered_paths:
            return
        self._open_photos_in_shared_viewer(
            ordered_paths,
            {
                str(path): {"named_face": {"person_name": person_name}}
                for path in ordered_paths
            },
            source="People",
        )

    def _open_names_similar_faces_in_gallery(
        self,
        paths: list[str],
        name: str,
        context_by_path: dict[str, dict[str, object]],
    ) -> None:
        person_name = str(name or "").strip()
        ordered_paths = self._unique_photo_paths(paths)
        if not ordered_paths or not person_name:
            return
        self._open_photos_in_shared_viewer(
            ordered_paths,
            {str(path): dict(context_by_path.get(str(path), {}) or {}) for path in ordered_paths},
            source="People",
        )

    def _open_tagged_photos_in_gallery(self, paths: list[str], tag: str) -> None:
        tag_name = str(tag or "").strip()
        ordered_paths = self._unique_photo_paths(paths)
        if not ordered_paths:
            return
        self._open_photos_in_shared_viewer(
            ordered_paths,
            {str(path): {"tag_route": {"tag": tag_name}} for path in ordered_paths},
            source="Tags",
        )

    def _open_library_photos_in_gallery(self, paths: list[str], source: str) -> None:
        route_source = str(source or "Library").strip() or "Library"
        ordered_paths = self._unique_photo_paths(paths)
        if not ordered_paths:
            return
        self._open_photos_in_shared_viewer(
            ordered_paths,
            {str(path): {"library_route": {"source": route_source}} for path in ordered_paths},
            source="Library",
        )

    def _open_photos_in_shared_viewer(
        self,
        paths: list[str],
        source_context_by_path: dict[str, dict[str, object]],
        *,
        source: str,
    ) -> None:
        """Open a source workspace's exact result set in the shared Inspector."""

        ordered_paths = self._unique_photo_paths(paths)
        if not ordered_paths:
            return

        def _context_for_path(path: str) -> dict[str, object]:
            context = self._gallery_context_for_path(str(path))
            extra = source_context_by_path.get(str(path))
            if isinstance(extra, dict):
                context.update(extra)
            return context

        self.photo_gallery.open_photos(ordered_paths, _context_for_path)
        self.footer_bar.set_status(f"Viewed {len(ordered_paths)} photo(s) from {source}.")
        self._set_activity(f"Photo viewer · {source}")

    def _open_selected_cluster_in_gallery(self, target: SelectionTarget | None) -> None:
        if target is None:
            return
        context = dict(target.source_context or {})
        self._open_photo_set_route(
            list(target.paths),
            source=f"Clustering · {target.label}",
            title=target.label,
            return_workspace="clustering",
            context_by_path={str(path): {"cluster_route": context} for path in target.paths},
        )

    def _main_gallery_context_for_path(self, path: str) -> dict[str, object]:
        context = self._gallery_context_for_path(path)
        override = self._main_gallery_context_overrides.get(path)
        if isinstance(override, dict):
            context.update(override)
        return context

    def _gallery_context_for_path(self, path: str) -> dict[str, object]:
        context: dict[str, object] = {
            "membership": self.membership_by_image.get(path, {}),
            "tags": list(self.image_tags_by_path.get(path, ())),
        }
        extra = self.gallery_extra_context_by_path.get(path)
        if isinstance(extra, dict):
            context.update(extra)
        return context

    def _set_activity(self, text: str) -> None:
        if self._close_pending or not self._can_update_widget(getattr(self, "footer_bar", None)):
            return
        normalized = str(text or "").strip() or "Idle"
        self.footer_bar.set_status(normalized)

    def _refresh_health_badge(self) -> None:
        if self._is_shutting_down or not self._can_update_widget(getattr(self, "runtime_badge", None)):
            return
        issues: list[str] = []
        notes: list[str] = [
            f"Runtime root: {self.runtime_layout.root}",
            f"App log: {self.runtime_layout.app_log}",
            f"Audit log: {self.gallery_pane.action_service.audit_log_path if hasattr(self, 'gallery_pane') else ''}",
        ]
        if self._offline_model_downloads():
            notes.append("Model policy: offline/fallback mode")
        else:
            notes.append("Model policy: prompt before downloads")
        if self._read_only_mode():
            notes.append("Data safety: read-only mode enabled")
        # Model inventory is proportional filesystem work and belongs to the
        # readiness/Settings workers. The frequently refreshed header consumes
        # only their immutable state instead of scanning bundle directories.
        report = self._startup_readiness_report
        if report is not None:
            for workflow, ready, message in (
                ("Organize", report.clustering_ready, report.clustering_message),
                ("People detection and search", report.face_ready, report.face_message),
            ):
                (notes if ready else issues).append(f"{workflow}: {message}")
        elif self._startup_readiness_error:
            issues.append(f"Model readiness check failed: {self._startup_readiness_error}")
        else:
            notes.append("Model readiness: checking in background")
        if self.runtime_layout.last_crash_json.exists():
            issues.append("Crash report present")
            notes.append(f"Last crash: {self.runtime_layout.last_crash_json}")
        if issues:
            notes.extend(["", "Application health notes:"])
            notes.extend(f"- {issue}" for issue in issues)
            self.runtime_badge.set_health("warning", notes)
        else:
            self.runtime_badge.set_health("ok", notes)

    @staticmethod
    def _thread_is_running(thread) -> bool:
        if thread is None:
            return False
        try:
            return bool(thread.isRunning())
        except Exception:
            return False

    @staticmethod
    def _qt_object_alive(widget: object | None) -> bool:
        if widget is None:
            return False
        try:
            return not bool(sip.isdeleted(widget))
        except Exception:
            return True

    def _can_update_widget(self, widget: object | None) -> bool:
        return not self._is_shutting_down and not self._close_pending and self._qt_object_alive(widget)

    @staticmethod
    def _wait_for_thread(thread, timeout_ms: int = 2500) -> bool:
        return wait_for_thread_shutdown(thread, timeout_ms=timeout_ms)

    def _retain_async_refs(self, job: object | None, thread: object | None) -> None:
        if not self._thread_is_running(thread):
            return
        if any(existing_thread is thread for _existing_job, existing_thread in self._retained_async_refs):
            return
        self._retained_async_refs.append((job, thread))

    def _release_async_refs(self, job: object | None, thread: object | None) -> None:
        self._retained_async_refs = [
            (existing_job, existing_thread)
            for existing_job, existing_thread in self._retained_async_refs
            if existing_thread is not thread
        ]
        if self._tag_context_thread is thread:
            self._tag_context_thread = None
            if self._tag_context_job is job:
                self._tag_context_job = None

    def _submit_app_async_job(self, job: AsyncJob, spec: JobSpec, starter) -> int:
        """Admit one shell-owned AsyncJob before its worker thread exists."""

        def _terminal_cleanup(*_args) -> None:
            self._coordinated_async_job_ids.pop(job, None)

        job.completed.connect(_terminal_cleanup)
        job.failed.connect(_terminal_cleanup)
        job.cancelled.connect(_terminal_cleanup)
        job_id = self.work_coordinator.submit_async_job(spec, job, starter)
        state = self.job_manager.get(job_id)
        if state is not None and state.status in {"queued", "running", "cancelling"}:
            self._coordinated_async_job_ids[job] = job_id
        return job_id

    def _cancel_app_async_job(self, job: AsyncJob | None) -> None:
        if job is None:
            return
        job_id = self._coordinated_async_job_ids.get(job)
        if job_id is not None:
            self.work_coordinator.cancel(job_id)
            return
        try:
            job.cancel()
        except Exception:
            pass

    def _on_coordinated_process_finished(self, job_id: int, status: str) -> None:
        """Unwind a process request cancelled or rejected before process start."""

        job_id = int(job_id)
        if job_id not in self._coordinated_process_job_ids:
            return
        self._coordinated_process_job_ids.discard(job_id)
        if self._model_download_job_id == job_id and not self.model_download_controller.is_running():
            self._model_download_job_id = None
            self._pending_model_download_run = None
            self._active_post_install_model_name = None
            if status == "cancelled":
                self.footer_bar.set_status("Model download cancelled before it started.")
                self._set_activity("Model download cancelled")
            else:
                self.footer_bar.set_status("The model download could not start.")
                self._set_activity("Model download failed")
            self._set_running_state(False)
        if self._active_job_id == job_id and not self.session_controller.is_running():
            self._active_job_id = None
            self.last_run_metrics = {
                "status": "cancelled" if status == "cancelled" else "failed",
                "run_origin": self.current_run_origin,
                "tag_match": self.current_tag_match,
            }
            self.footer_bar.set_status(
                "Photo organization cancelled before it started."
                if status == "cancelled"
                else "Photo organization could not start."
            )
            self._set_activity("Cancelled" if status == "cancelled" else "Failed")
            self._set_running_state(False)
        self._update_footer_storage_state()

    def _cancel_cluster_tag_context_refresh(self) -> None:
        job = self._tag_context_job
        thread = self._tag_context_thread
        self._retain_async_refs(job, thread)
        self._tag_context_job = None
        self._tag_context_thread = None
        self._tag_context_job_id = None
        if job is None:
            return
        self._tag_context_generation += 1
        self._cancel_app_async_job(job)
        self._update_footer_storage_state()

    def _start_cluster_tag_context_refresh(self) -> None:
        snapshot = {
            str(comparison_key): {
                int(cluster_id): tuple(str(path) for path in image_paths if str(path or "").strip())
                for cluster_id, image_paths in clusters.items()
            }
            for comparison_key, clusters in self.cluster_data.items()
        }
        if not snapshot:
            self.image_tags_by_path = {}
            self.cluster_tag_summaries = {}
            self.gallery_extra_context_by_path = {}
            self._set_activity("Ready")
            self._update_footer_storage_state()
            return

        self._cancel_cluster_tag_context_refresh()
        self._tag_context_generation += 1
        generation = self._tag_context_generation
        run_origin = self.current_run_origin
        tag_filter = tuple(self.current_tag_filter)
        tag_match = self.current_tag_match or "Any"
        resource_paths = tuple(
            dict.fromkeys(
                str(image_path)
                for clusters in snapshot.values()
                for image_paths in clusters.values()
                for image_path in image_paths
                if str(image_path or "").strip()
            )
        )

        def _run(progress, cancel_check):
            all_paths = list(resource_paths)

            def _tag_progress(value: int, status: str) -> None:
                progress(min(80, max(0, int(value * 0.8))), status)

            tags_by_path = self.image_tag_service.load_tags_for_paths(
                all_paths,
                progress_callback=_tag_progress,
                cancel_check=cancel_check,
            )
            progress(80, "Refreshing cluster summaries...")
            total_clusters = max(1, sum(len(clusters) for clusters in snapshot.values()))
            processed = 0
            cluster_tag_summaries: dict[str, dict[int, ClusterTagSummary]] = {}
            for comparison_key, clusters in snapshot.items():
                cluster_tag_summaries[comparison_key] = {}
                for cluster_id, image_paths in clusters.items():
                    raise_if_cancelled(cancel_check)
                    cluster_tag_summaries[comparison_key][int(cluster_id)] = self.image_tag_service.summarize_paths(
                        list(image_paths),
                        tags_by_path=tags_by_path,
                    )
                    processed += 1
                    progress(80 + int(processed * 20 / total_clusters), f"Refreshing cluster summaries {processed}/{total_clusters}")

            gallery_extra_context_by_path = {
                image_path: _build_gallery_context(
                    image_tags=tags_by_path.get(image_path, ()),
                    run_origin=run_origin,
                    tag_filter=tag_filter,
                    tag_match=tag_match,
                )
                for image_path in all_paths
            }
            return ClusterTagContextPayload(
                image_tags_by_path=tags_by_path,
                cluster_tag_summaries=cluster_tag_summaries,
                gallery_extra_context_by_path=gallery_extra_context_by_path,
            )

        job = AsyncJob(_run)
        self._tag_context_job = job
        self._set_activity("Refreshing cluster tag context...")
        thread_holder: dict[str, object | None] = {"thread": None}

        def _current_generation() -> bool:
            return generation == self._tag_context_generation

        def _finish_job(status: str, error: str = "") -> None:
            self.job_manager.finish(job_id, status=status, error=error)
            if self._tag_context_job_id == job_id:
                self._tag_context_job_id = None

        def _done(payload: object) -> None:
            _finish_job("finished")
            if not _current_generation() or not isinstance(payload, ClusterTagContextPayload):
                return
            self.image_tags_by_path = dict(payload.image_tags_by_path)
            self.cluster_tag_summaries = {
                comparison_key: dict(summaries)
                for comparison_key, summaries in payload.cluster_tag_summaries.items()
            }
            self.gallery_extra_context_by_path = {
                image_path: dict(context)
                for image_path, context in payload.gallery_extra_context_by_path.items()
            }
            self.cluster_pane.update_clusters(
                self.cluster_data,
                self.membership_by_image,
                self.metrics_by_backend,
                self.cluster_tag_summaries,
                self.cluster_explanations,
                self.cluster_meanings,
                preserve_selection=True,
            )
            self.footer_bar.set_status("Cluster context ready.")
            self._set_activity("Ready")
            self._refresh_footer_storage_usage()

        def _failed(message: str) -> None:
            _finish_job("failed", message)
            if not _current_generation():
                return
            self.footer_bar.set_status(f"Cluster context refresh failed: {message}")
            self._set_activity("Cluster context refresh failed")
            LOGGER.warning("Production tag-context refresh failed: %s", message)

        def _cancelled() -> None:
            _finish_job("cancelled")
            if not _current_generation():
                return
            self.footer_bar.set_status("Cluster context refresh cancelled.")
            self._set_activity("Ready")

        def _cleanup() -> None:
            thread = thread_holder.get("thread")
            if thread is not None:
                self._release_async_refs(job, thread)
            if self._tag_context_thread is thread:
                self._tag_context_thread = None
            if self._tag_context_job is job:
                self._tag_context_job = None
            self._update_footer_storage_state()

        job.progress.connect(lambda _value, status: self._set_activity(status))
        job.completed.connect(_done)
        job.completed.connect(lambda _payload: _cleanup())
        job.failed.connect(_failed)
        job.failed.connect(lambda _message: _cleanup())
        job.cancelled.connect(_cancelled)
        job.cancelled.connect(lambda: _cleanup())
        def _launch(_use_cpu_fallback: bool = False) -> None:
            thread = start_job_in_thread(job)
            thread_holder["thread"] = thread
            self._tag_context_thread = thread
            self._retain_async_refs(job, thread)

        job_id = self._submit_app_async_job(
            job,
            JobSpec(
                "Refreshing cluster tag context",
                origin="Organize",
                foreground=False,
                io_bound=True,
                source_reads=resource_paths,
                data_home_read=True,
            ),
            _launch,
        )
        self._tag_context_job_id = job_id
        self._update_footer_storage_state()

    def closeEvent(self, event) -> None:
        # Mark shutdown before cancelling or waiting. Worker completion signals
        # may already be queued on the GUI thread; their handlers must see the
        # guard before this window (and its footer) can be deleted.
        self._close_pending = True
        self._is_shutting_down = True
        self.job_presentation.shutdown()
        self.jobs_widget.shutdown()
        self._startup_check_timer.stop()
        self._startup_maintenance_timer.stop()
        self._clustering_options_readiness_timer.stop()
        self._folder_probe_timer.stop()
        self._pending_model_download_run = None
        self._active_post_install_model_name = None
        self._cancel_faces_workspace_load()
        self._cancel_request_preflight()
        self._cancel_cluster_tag_context_refresh()
        if self._model_download_job_id is not None:
            self.work_coordinator.cancel(self._model_download_job_id)
        if self._active_job_id is not None:
            self.work_coordinator.cancel(self._active_job_id)
        runtime_jobs = (
            (self._startup_maintenance_job, self._startup_maintenance_thread),
            (self._model_storage_recovery_job, self._model_storage_recovery_thread),
            (self._storage_usage_job, self._storage_usage_thread),
            (self._storage_clear_job, self._storage_clear_thread),
            (self._post_install_model_job, self._post_install_model_thread),
            (self._startup_readiness_job, self._startup_readiness_thread),
            (self._faces_init_job, self._faces_init_thread),
            (self._names_init_job, self._names_init_thread),
            (self._tag_suggestion_job, self._tag_suggestion_thread),
            (self._gallery_discovery_job, self._gallery_discovery_thread),
            (self._folder_probe_job, self._folder_probe_thread),
        )
        for job, thread in runtime_jobs:
            if job is None:
                continue
            self._retain_async_refs(job, thread)
            self._cancel_app_async_job(job)
        self._storage_usage_job = None
        self._storage_usage_thread = None
        self._startup_maintenance_job = None
        self._startup_maintenance_thread = None
        self._model_storage_recovery_job = None
        self._model_storage_recovery_thread = None
        self._storage_clear_job = None
        self._storage_clear_thread = None
        self._post_install_model_job = None
        self._post_install_model_thread = None
        self._startup_readiness_job = None
        self._startup_readiness_thread = None
        self._startup_readiness_job_id = None
        self._faces_init_job = None
        self._faces_init_thread = None
        self._names_init_job = None
        self._names_init_thread = None
        self._tag_suggestion_job = None
        self._tag_suggestion_thread = None
        self._tag_suggestion_job_id = None
        self._preflight_job = None
        self._preflight_thread = None
        # Tests create a disposable runtime root per case.  Their teardown
        # releases that root immediately after close(), so it must drain the
        # same event-driven workers deterministically.  Interactive closes
        # remain non-blocking and retry from the event loop below.
        drain_timeout_ms = 2500 if bool(os.environ.get("PYTEST_CURRENT_TEST")) else 0
        # Closing is a cancellation/drain state machine.  Never wait for a
        # worker on Qt's event loop: a queued completion needs that same loop
        # to run before the following close attempt can succeed.
        ready_to_close = self._wait_for_thread(self._tag_context_thread, drain_timeout_ms)
        retained_jobs = list(self._retained_async_refs)
        retained_while_running: list[tuple[object | None, object | None]] = []
        for job, thread in retained_jobs:
            if job is not None:
                self._cancel_app_async_job(job)
            thread_ready = self._wait_for_thread(thread, drain_timeout_ms)
            ready_to_close = thread_ready and ready_to_close
            if not thread_ready:
                retained_while_running.append((job, thread))
        if not retained_while_running:
            for job, thread in (*runtime_jobs, *retained_jobs):
                if isinstance(job, AsyncJob):
                    defer_async_job_dispose(job)
                try:
                    if getattr(thread, "_job", None) is job:
                        thread._job = None
                except (AttributeError, RuntimeError):
                    pass
        self._retained_async_refs = retained_while_running
        ready_to_close = self.model_download_controller.shutdown(drain_timeout_ms) and ready_to_close
        ready_to_close = self.session_controller.shutdown(drain_timeout_ms) and ready_to_close
        try:
            ready_to_close = self.gallery_pane.shutdown_jobs(timeout_ms=drain_timeout_ms) and ready_to_close
        except Exception:
            ready_to_close = False
        try:
            ready_to_close = self.photo_gallery.shutdown_jobs(timeout_ms=drain_timeout_ms) and ready_to_close
        except Exception:
            ready_to_close = False
        if self.faces_pane is not None:
            try:
                ready_to_close = self.faces_pane.shutdown_jobs(timeout_ms=drain_timeout_ms) and ready_to_close
            except Exception:
                ready_to_close = False
        if self.names_pane is not None:
            try:
                ready_to_close = self.names_pane.shutdown_jobs(timeout_ms=drain_timeout_ms) and ready_to_close
            except Exception:
                ready_to_close = False
        if self.tags_pane is not None:
            try:
                ready_to_close = self.tags_pane.shutdown_jobs(timeout_ms=drain_timeout_ms) and ready_to_close
            except Exception:
                ready_to_close = False
        if self.library_pane is not None:
            try:
                ready_to_close = self.library_pane.shutdown_jobs(timeout_ms=drain_timeout_ms) and ready_to_close
            except Exception:
                ready_to_close = False
        try:
            ready_to_close = self.cluster_pane.shutdown_jobs(timeout_ms=drain_timeout_ms) and ready_to_close
        except Exception:
            ready_to_close = False
        if not ready_to_close:
            if self._can_update_widget(getattr(self, "footer_bar", None)):
                self.footer_bar.set_status("Waiting for background work to stop before closing.")
            self._set_activity("Stopping background work...")
            if not self._close_retry_scheduled:
                self._close_retry_scheduled = True

                def _retry_close() -> None:
                    self._close_retry_scheduled = False
                    if sip.isdeleted(self):
                        try:
                            _CLOSE_PENDING_WINDOWS.remove(self)
                        except ValueError:
                            pass
                        return
                    if self._close_pending:
                        self.close()

                QTimer.singleShot(50, _retry_close)
            if self not in _CLOSE_PENDING_WINDOWS:
                _CLOSE_PENDING_WINDOWS.append(self)
            self.hide()
            event.ignore()
            return
        try:
            _CLOSE_PENDING_WINDOWS.remove(self)
        except ValueError:
            pass
        self.settings_store.setValue("workspace/default_view", self._active_workspace)
        self.settings_store.setValue("workspace/faces_mode", self._faces_mode)
        if self.faces_pane is not None:
            self.settings_store.setValue(
                PEOPLE_WORKSPACE_STATE_KEY,
                json.dumps(self.faces_pane.export_workspace_state(), sort_keys=True),
            )
        self.settings_store.sync()
        super().closeEvent(event)
        if event.isAccepted():
            if self._resource_budgets.ram_mib:
                self._resource_budgets = ResourceBudgets()
                set_active_resource_budgets(self._resource_budgets)
                self._apply_custom_cpu_limit()
            self.shutdown_completed.emit()

    def _mark_shutting_down(self) -> None:
        self._is_shutting_down = True
        self._pending_model_download_run = None
        self._active_post_install_model_name = None
        if self._model_download_job_id is not None:
            self.work_coordinator.cancel(self._model_download_job_id)
        else:
            try:
                self.model_download_controller.cancel()
            except Exception:
                pass
        if self._active_job_id is not None:
            self.work_coordinator.cancel(self._active_job_id)
        for timer_name in (
            "_startup_check_timer", "_startup_maintenance_timer", "_clustering_options_readiness_timer", "_post_install_timer",
        ):
            timer = getattr(self, timer_name, None)
            if timer is None:
                continue
            try:
                timer.stop()
            except Exception:
                pass
        for generation_name in (
            "_preflight_generation",
            "_tag_context_generation",
            "_storage_usage_generation",
            "_faces_init_generation",
            "_startup_readiness_generation",
        ):
            if hasattr(self, generation_name):
                try:
                    setattr(self, generation_name, int(getattr(self, generation_name)) + 1)
                except Exception:
                    pass
        for job_name in (
            "_preflight_job",
            "_tag_context_job",
            "_storage_usage_job",
            "_storage_clear_job",
            "_post_install_model_job",
            "_startup_readiness_job",
            "_model_storage_recovery_job",
            "_faces_init_job",
            "_names_init_job",
            "_gallery_discovery_job",
        ):
            job = getattr(self, job_name, None)
            if job is None:
                continue
            self._cancel_app_async_job(job)
        self._finish_pending_photo_face_tool_requests(error="The application is closing.")


def _restore_cluster_dict(raw: dict[str, object]) -> dict[str, dict[int, list[str]]]:
    restored: dict[str, dict[int, list[str]]] = {}
    for comparison_key, clusters in raw.items():
        restored[str(comparison_key)] = {
            int(cluster_id): [str(path) for path in image_paths]
            for cluster_id, image_paths in dict(clusters).items()
        }
    return restored


def _prepare_clustering_result_payload(payload: dict[str, object]) -> dict[str, object]:
    """Normalize a potentially large worker result before its bounded Qt commit."""

    return {
        "_prepared": {
            "cluster_data": _restore_cluster_dict(dict(payload.get("clusters_by_key") or {})),
            "membership_by_image": _restore_membership(dict(payload.get("membership_by_image") or {})),
            "metrics_by_backend": {
                str(key): dict(value)
                for key, value in dict(payload.get("metrics_by_key") or {}).items()
            },
            "cluster_explanations": _restore_cluster_explanations(
                dict(payload.get("cluster_explanations_by_key") or {})
            ),
            "cluster_meanings": _restore_cluster_meanings(
                dict(payload.get("cluster_meanings_by_key") or {})
            ),
            "metrics": dict(payload.get("metrics") or {}),
            "cluster_tag_summaries": _restore_cluster_summaries(
                dict(payload.get("cluster_summaries") or {})
            ),
        }
    }


def _restore_membership(raw: dict[str, object]) -> dict[str, dict[str, dict[str, object]]]:
    return {
        str(image_path): {str(key): dict(value) for key, value in dict(membership).items()}
        for image_path, membership in dict(raw).items()
    }


def _restore_cluster_summaries(raw: dict[str, object]) -> dict[str, dict[int, ClusterTagSummary]]:
    restored: dict[str, dict[int, ClusterTagSummary]] = {}
    for comparison_key, summaries in dict(raw).items():
        restored[str(comparison_key)] = {
            int(cluster_id): ClusterTagSummary(
                tag_counts=dict(context.get("tag_counts") or {}),
                top_tags=tuple((str(tag), int(count)) for tag, count in list(context.get("top_tags") or [])),
                tagged_image_count=int(context.get("tagged_image_count", 0) or 0),
                unique_tag_count=int(context.get("unique_tag_count", 0) or 0),
            )
            for cluster_id, context in dict(summaries).items()
        }
    return restored


def _restore_cluster_explanations(raw: dict[str, object]) -> dict[str, dict[int, ClusterExplanation]]:
    restored: dict[str, dict[int, ClusterExplanation]] = {}
    for comparison_key, explanations in dict(raw).items():
        restored[str(comparison_key)] = {
            int(cluster_id): ClusterExplanation.from_context(dict(context))
            for cluster_id, context in dict(explanations).items()
        }
    return restored


def _restore_cluster_meanings(raw: dict[str, object]) -> dict[str, dict[int, ClusterMeaning]]:
    restored: dict[str, dict[int, ClusterMeaning]] = {}
    for comparison_key, meanings in dict(raw).items():
        restored[str(comparison_key)] = {
            int(cluster_id): ClusterMeaning.from_context(dict(context))
            for cluster_id, context in dict(meanings).items()
        }
    return restored


def _build_gallery_context(
    *,
    image_tags: tuple[str, ...],
    run_origin: str,
    tag_filter: tuple[str, ...],
    tag_match: str,
) -> dict[str, object]:
    context: dict[str, object] = {"tags": list(image_tags)}
    if run_origin:
        context["run_origin"] = run_origin
    if tag_filter:
        context["tag_filter"] = list(tag_filter)
        context["tag_match"] = tag_match or "Any"
    return context


def run(*, new_instance: bool = False, small_machine: bool = False) -> int:
    configure_rotating_logging(RUNTIME_LAYOUT, force=True)
    startup_id = uuid.uuid4().hex[:8]
    LOGGER.info(
        "startup begin | id=%s pid=%s executable=%s cwd=%s runtime_root=%s app_log=%s",
        startup_id,
        os.getpid(),
        sys.executable,
        Path.cwd(),
        RUNTIME_LAYOUT.root,
        RUNTIME_LAYOUT.app_log,
    )
    flush_logging_handlers()
    try:
        app = QApplication.instance() or QApplication([])
        app.setApplicationName(PRODUCTION_DISPLAY_NAME)
        app.setApplicationDisplayName(PRODUCTION_DISPLAY_NAME)
        app.setOrganizationName(PRODUCTION_QSETTINGS_ORG)
        smoke_scenario = str(os.environ.get(PACKAGED_LAUNCH_SMOKE_ENV) or "").strip()
        coordinator = None
        platform_name = str(app.platformName() or "").lower()
        if not new_instance and not smoke_scenario and platform_name not in {"offscreen", "minimal"}:
            coordinator = SingleInstanceCoordinator(RUNTIME_LAYOUT.root, app)
            if not coordinator.acquire_or_handoff(lambda: _activate_existing_window(app)):
                LOGGER.info("startup delegated to existing instance | id=%s", startup_id)
                return 0
        desktop_entry_path = configure_linux_desktop_entry(app, executable_path=Path(sys.executable))
        icon_path = production_icon_path()
        app_icon = production_app_icon()
        if app_icon.isNull():
            LOGGER.warning("app icon unavailable | id=%s expected=%s", startup_id, icon_path or "apps/pyqt_production/assets/app_icon.png")
        else:
            app.setWindowIcon(app_icon)
            LOGGER.info("app icon applied | id=%s path=%s", startup_id, icon_path)
        if desktop_entry_path is not None:
            LOGGER.info("linux desktop entry ready | id=%s path=%s", startup_id, desktop_entry_path)
        LOGGER.info(
            "qt application ready | id=%s app_instance=%s primary_screen=%s",
            startup_id,
            id(app),
            _screen_summary(QApplication.primaryScreen()),
        )
        install_qt_message_handler()
        LOGGER.info("qt diagnostics installed | id=%s log=%s", startup_id, RUNTIME_LAYOUT.qt_diagnostics_log)
        theme_manager = install_theme_manager(app, production_settings_store())
        LOGGER.info(
            "theme applied | id=%s preference=%s resolved=%s viewer_backdrop=%s",
            startup_id,
            theme_manager.theme_preference,
            theme_manager.resolved_theme,
            theme_manager.viewer_backdrop,
        )
        window = ProductionClusterApp(RUNTIME_LAYOUT, small_machine=True) if small_machine else ProductionClusterApp(RUNTIME_LAYOUT)
        # A close that hid the window while workers drained may finish without
        # Qt emitting lastWindowClosed for a second time.
        window.shutdown_completed.connect(app.quit, Qt.ConnectionType.QueuedConnection)
        if coordinator is not None:
            coordinator.set_activation_handler(lambda: _activate_window(window))
            app.aboutToQuit.connect(coordinator.close)
        if smoke_scenario:
            # The launch verifier always supplies an isolated runtime root. Do
            # not let the first-run modal race its noninteractive smoke path.
            window.settings_store.setValue("setup/completed", True)
            window.settings_store.sync()
        LOGGER.info("window constructed | id=%s title=%s", startup_id, window.windowTitle())
        _show_main_window_on_screen(window)
        LOGGER.info(
            "window shown | id=%s visible=%s maximized=%s geometry=%s frame=%s screen=%s",
            startup_id,
            window.isVisible(),
            window.isMaximized(),
            window.geometry().getRect(),
            window.frameGeometry().getRect(),
            _screen_summary(window.screen()),
        )
        if smoke_scenario:
            QTimer.singleShot(
                0,
                lambda: _complete_packaged_launch_smoke(
                    app,
                    window,
                    scenario=smoke_scenario,
                    report_path=str(os.environ.get(PACKAGED_LAUNCH_REPORT_ENV) or ""),
                ),
            )
        LOGGER.info("event loop entered | id=%s", startup_id)
        flush_logging_handlers()
        exit_code = int(app.exec())
        LOGGER.info("event loop exited | id=%s exit_code=%s", startup_id, exit_code)
        return exit_code
    except Exception:
        LOGGER.exception("startup failed | id=%s", startup_id)
        raise
    finally:
        flush_logging_handlers()


def _activate_window(window: QMainWindow) -> None:
    """Make a handoff target visible without changing its workspace state."""

    if window.isMinimized():
        window.showNormal()
    elif not window.isVisible():
        window.show()
    window.raise_()
    window.activateWindow()


def _activate_existing_window(app: QApplication) -> None:
    for widget in app.topLevelWidgets():
        if isinstance(widget, QMainWindow) and widget.isVisible():
            _activate_window(widget)
            return


def _complete_packaged_launch_smoke(
    app: QApplication,
    window: ProductionClusterApp,
    *,
    scenario: str,
    report_path: str,
) -> None:
    """Write isolated packaged-launch evidence then end the verifier process."""
    destination = Path(report_path).expanduser().resolve() if report_path else None
    dialog = None
    checks: dict[str, bool] = {}
    error = ""
    try:
        if scenario != PACKAGED_LAUNCH_SMOKE_SCENARIO:
            raise ValueError(f"unsupported packaged-launch smoke scenario: {scenario}")
        if destination is None:
            raise ValueError(f"{PACKAGED_LAUNCH_REPORT_ENV} is required for packaged launch smoke")
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite packaged-launch report: {destination}")
        dialog = window._create_settings_dialog(parent=window)
        dialog.show()
        app.processEvents()
        expected_categories = set(
            window.cache_maintenance_service.generated_storage_targets(runtime_layout=window.runtime_layout)
        )
        generated_categories = set()
        try:
            generated_categories = set(
                window.cache_maintenance_service.describe_generated_storage(runtime_layout=window.runtime_layout).target_bytes
            )
        except OSError:
            generated_categories = set()
        checks = {
            "frozen_executable": bool(getattr(sys, "frozen", False)),
            "window_icon": not app.windowIcon().isNull(),
            "settings_dialog_visible": bool(dialog.isVisible()),
            "storage_tab": _select_settings_storage_section(dialog),
            "generated_storage_controls": all(
                getattr(dialog, attribute, None) is not None
                for attribute in (
                    "refresh_cache_usage_button",
                    "clear_cache_button",
                    "clear_runtime_temp_button",
                    "clear_face_storage_button",
                    "clear_model_caches_button",
                    "clear_logs_button",
                    "clear_runtime_reports_button",
                    "clear_model_assets_button",
                )
            ),
            "generated_storage_categories_match_service": generated_categories == expected_categories,
        }
    except Exception as exc:
        error = str(exc)
        LOGGER.exception("packaged launch smoke failed")
    finally:
        if destination is not None and not destination.exists():
            payload = {
                "report_version": "1",
                "scenario": f"packaged-launch-{scenario}",
                "validation": "PASS" if checks and all(checks.values()) and not error else "FAIL",
                "checks": checks,
                "error": error,
            }
            try:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            except OSError:
                LOGGER.exception("could not write packaged launch smoke report")
        if dialog is not None:
            dialog.close()
        # This verifier process owns an isolated runtime and exits immediately.
        # Do not route it through the interactive close retry path, whose
        # contract is to wait for user-visible background work to finish.
        window.hide()
        app.quit()


def _select_settings_storage_section(dialog) -> bool:
    """Select and verify the stable Storage destination without copy coupling."""

    section = getattr(dialog, "settings_section_tabs", {}).get("Storage")
    if section is None or not dialog.select_section("Storage"):
        return False
    top_index, nested, page = section
    if dialog.tabs.currentIndex() != top_index:
        return False
    return nested is None or nested.currentWidget() is page


def _show_main_window_on_screen(window: ProductionClusterApp) -> None:
    """Open the production shell on a visible desktop area.

    Windows can restore Qt top-level windows with negative coordinates after
    monitor changes. For a production app, hidden/off-screen startup is a
    launch failure, so prefer a maximized on-screen window and re-check once
    the event loop has processed native placement.
    """
    screen = QApplication.primaryScreen()
    if screen is not None:
        available = screen.availableGeometry()
        logical = screen.geometry()
        if not _screen_geometry_supported(logical):
            window.show_unsupported_resolution_view((int(logical.width()), int(logical.height())))
        else:
            window.apply_screen_geometry_constraints((int(available.width()), int(available.height())))
        target_width = min(max(1440, int(available.width() * 0.96)), available.width())
        target_height = min(max(900, int(available.height() * 0.96)), available.height())
        window.resize(target_width, target_height)
        window.move(available.left(), available.top())

    window.showMaximized()
    window.raise_()
    window.activateWindow()
    _ensure_window_visible(window)
    _schedule_window_visibility_check(window, 0)
    _schedule_window_visibility_check(window, 250)


def _schedule_window_visibility_check(window: ProductionClusterApp, delay_ms: int) -> None:
    timers = getattr(window, "_visibility_recheck_timers", None)
    if not isinstance(timers, list):
        timers = []
        setattr(window, "_visibility_recheck_timers", timers)
    timer = QTimer(window)
    timer.setSingleShot(True)

    def _run(timer_ref=timer) -> None:
        try:
            _ensure_window_visible(window)
        finally:
            try:
                timers.remove(timer_ref)
            except ValueError:
                pass
            timer_ref.deleteLater()

    timer.timeout.connect(_run)
    timers.append(timer)
    timer.start(max(int(delay_ms), 0))


def _ensure_window_visible(window: ProductionClusterApp) -> None:
    if window.isMaximized() or window.isFullScreen():
        return
    screen = window.screen() or QApplication.primaryScreen()
    if screen is None:
        return
    available = screen.availableGeometry()
    frame = window.frameGeometry()
    if available.contains(frame.center()) and frame.top() >= available.top():
        return
    window.move(available.left(), available.top())
    LOGGER.warning(
        "Repositioned production window onto visible desktop: screen=%s frame=%s",
        available.getRect(),
        window.frameGeometry().getRect(),
    )


def _screen_geometry_supported(geometry) -> bool:
    if geometry is None:
        return True
    try:
        width = int(geometry.width())
        height = int(geometry.height())
        long_edge = max(width, height)
        short_edge = min(width, height)
        return long_edge >= max(MIN_SUPPORTED_SCREEN_WIDTH, MIN_SUPPORTED_SCREEN_HEIGHT) and short_edge >= min(
            MIN_SUPPORTED_SCREEN_WIDTH,
            MIN_SUPPORTED_SCREEN_HEIGHT,
        )
    except Exception:
        return True


def _screen_summary(screen: object | None) -> str:
    if screen is None:
        return "none"
    name = getattr(screen, "name", lambda: "")()
    available = getattr(screen, "availableGeometry", lambda: None)()
    if available is None:
        return str(name or "unknown")
    return f"{name or 'unknown'} available={available.getRect()}"


if __name__ == "__main__":
    raise SystemExit(run())
