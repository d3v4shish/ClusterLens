"""Local-only runtime and model readiness checks for the desktop shell.

The check is designed for a background job after Qt is visible.  It neither
constructs inference models nor downloads assets, so it can truthfully gate
actions without creating hidden network or GPU work during startup.
"""

from __future__ import annotations

from pathlib import Path

from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.services.clustering_options import MODEL_DISPLAY_NAMES, PRODUCTION_MODEL_ORDER
from infra.runtime import ExecutionPolicy, RuntimeCapabilities, RuntimeCapabilityService

if TYPE_CHECKING:
    from app.services.model_assets import ModelAssetService


@dataclass(frozen=True)
class StartupReadinessReport:
    """Readiness state derived solely from installed local resources."""

    execution_policy: ExecutionPolicy
    capabilities: RuntimeCapabilities
    clustering_models: tuple[str, ...]
    clustering_ready: bool
    clustering_message: str
    face_detector_id: str
    face_embedder_id: str
    face_ready: bool
    face_message: str
    clustering_ready_models: tuple[str, ...] = ()
    grouping_fallback_model: str | None = None


def inspect_startup_readiness(
    runtime_service: RuntimeCapabilityService,
    model_asset_service: "ModelAssetService",
    *,
    preferred_execution_mode: str,
    clustering_models: tuple[str, ...] | list[str],
    face_model_root: str,
    face_detector_id: str,
    face_embedder_id: str,
    face_cache_dir: Path | None = None,
    small_machine: bool = False,
    check_face: bool = True,
) -> StartupReadinessReport:
    """Inspect CUDA and installed assets without mutating local state."""

    policy = runtime_service.select_policy(preferred_execution_mode, refresh=True)
    capabilities = runtime_service.detect_cpu_onnx() if small_machine else runtime_service.detect()
    normalized_models = tuple(str(model).strip().lower() for model in clustering_models if str(model).strip())

    if policy.cuda_required_unavailable:
        runtime_message = policy.error or policy.reason or "CUDA was requested but is unavailable."
        return StartupReadinessReport(
            execution_policy=policy,
            capabilities=capabilities,
            clustering_models=normalized_models,
            clustering_ready=False,
            clustering_message=runtime_message,
            face_detector_id=str(face_detector_id or ""),
            face_embedder_id=str(face_embedder_id or ""),
            face_ready=False,
            face_message=runtime_message,
        )

    missing_models = [
        model
        for model in normalized_models
        if not (
            capabilities.has_onnx_cpu and model_asset_service.find_bundle(model) is not None
            if small_machine else model_asset_service.model_available_without_download(model)
        )
    ]
    ready_models = tuple(model for model in normalized_models if model not in missing_models)
    fallback = None
    if missing_models and not small_machine:
        can_run_bundle = capabilities.has_onnx_cuda if policy.preferred_mode == "cuda" else (
            capabilities.has_onnx_cpu or capabilities.has_onnx_cuda
        )
        can_run_weights = capabilities.torch_cuda_available if policy.preferred_mode == "cuda" else bool(capabilities.torch_version)
        for candidate in PRODUCTION_MODEL_ORDER:
            if candidate not in normalized_models and model_asset_service.model_available_without_download(candidate):
                compatible = can_run_bundle if model_asset_service.find_bundle(candidate) is not None else can_run_weights
                if compatible:
                    fallback = candidate
                    break
    if not normalized_models:
        clustering_ready = False
        clustering_message = "Select an embedding model in Clustering."
    elif missing_models:
        clustering_ready = False
        clustering_message = (
            "Missing clustering model" + ("s" if len(missing_models) > 1 else "") + ": "
            + ", ".join(MODEL_DISPLAY_NAMES.get(model, model) for model in missing_models)
            + (
                ". Small machine needs the Fast Preview CPU ONNX asset and ONNX Runtime. "
                "Open Settings > Clustering Models to locate assets."
                if small_machine else ". Open Settings > Clustering Models to install."
            )
        )
    else:
        clustering_ready = True
        runtime_label = "CUDA" if policy.uses_cuda else "CPU"
        clustering_message = f"{runtime_label} and clustering models are ready."

    if not check_face:
        return StartupReadinessReport(
            policy, capabilities, normalized_models, clustering_ready, clustering_message,
            face_detector_id, face_embedder_id, False, "Open People to check the Edge face models.",
            ready_models, fallback,
        )

    # Optional face dependencies remain inside this worker-only path.  Shell
    # construction can therefore stay light and responsive.
    from app.services import face_search

    detector_id, embedder_id = (face_detector_id, face_embedder_id) if small_machine else face_search.resolve_ready_face_pipeline_ids(
        face_model_root,
        "human",
        face_detector_id,
        face_embedder_id,
        saved_cache_dir=face_cache_dir,
    )
    try:
        detector = face_search.resolve_face_detector_bundle(face_model_root, "human", detector_id)
        embedder = face_search.resolve_face_embedder_bundle(face_model_root, "human", embedder_id)
    except Exception as exc:
        face_ready = False
        face_message = f"Face pipeline could not be resolved: {exc}"
    else:
        detector_ready = bool(detector.available)
        embedder_ready = bool(embedder.available)
        if detector.source_kind == "builtin":
            detector_ready = True
        elif detector.backend_family == "yunet":
            detector_ready = detector_ready and face_search.cv2 is not None and hasattr(face_search.cv2, "FaceDetectorYN")
        else:
            detector_ready = detector_ready and face_search.ort is not None
        if embedder.source_kind == "builtin":
            embedder_ready = embedder_ready and model_asset_service.model_available_without_download("facenet")
        else:
            embedder_ready = embedder_ready and face_search.ort is not None
        face_ready = bool(detector_ready and embedder_ready)
        if face_ready:
            face_message = f"Face pipeline ready: {detector.display_name} + {embedder.display_name}."
        else:
            unavailable: list[str] = []
            if not detector_ready:
                unavailable.append(detector.availability_message or f"{detector.display_name} is unavailable")
            if not embedder_ready:
                if embedder.source_kind == "builtin":
                    unavailable.append("FaceNet weights are not installed")
                else:
                    unavailable.append(embedder.availability_message or f"{embedder.display_name} is unavailable")
            face_message = "; ".join(unavailable) + ". Install missing face models in Settings > Face Models."

    return StartupReadinessReport(
        execution_policy=policy,
        capabilities=capabilities,
        clustering_models=normalized_models,
        clustering_ready=clustering_ready,
        clustering_message=clustering_message,
        face_detector_id=str(detector_id),
        face_embedder_id=str(embedder_id),
        face_ready=face_ready,
        face_message=face_message,
        clustering_ready_models=ready_models,
        grouping_fallback_model=fallback,
    )
