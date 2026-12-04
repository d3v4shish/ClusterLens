import gc
import hashlib
import io
import json
import os
import sqlite3
import shutil
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image
from PyQt6.QtGui import QColor
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from app.services.cache_maintenance import CacheMaintenanceService
from app.services.face_model_installer import FaceModelInstaller
from app.services import face_model_installer as face_model_installer_module
from app.services.cluster_meanings import ClusterMeaningCacheService, ClusterMeaningService
from app.services.clustering_pipeline import ClusteringPipelineService, ClusteringRequest
from app.services.discovery import DiscoveryResult, ImageDiscoveryService
from app.services.source_admission import SourceAdmissionPolicy, is_thumbnail_like_path
from app.services import face_search as face_search_module
from app.services.embedding_index import EmbeddingIndexService
from app.services import embedding_index as embedding_index_module
from app.services.face_search import (
    BUILTIN_HUMAN_DETECTOR_ID,
    BUILTIN_HUMAN_EMBEDDER_ID,
    EditableFaceInput,
    FaceDetectionService,
    FaceIndexPerformanceConfig,
    SMALL_MACHINE_FACE_SEARCH_BATCH_ROWS,
    FaceIndexRecord,
    IndexedFaceRecord,
    FaceIndexService,
    FaceLabelAssignment,
    FaceLabelRequest,
    face_cluster_backend_choices,
    face_detector_choices,
    face_embedder_choices,
    inspect_animal_face_bundle,
    resolve_face_detector_bundle,
    resolve_face_embedder_bundle,
)
from app.services.gallery_actions import GalleryActionService
from app.services import gallery_actions as gallery_actions_module
from app.services.image_tags import ImageTagService
from app.services.model_assets import HF_MODEL_REVISIONS, ModelAssetService, sha256_file
from app.services.model_downloads import ModelDownloadItem, ModelDownloadService, normalize_model_download_items
from app.services.onnx_models import OnnxModelService
from app.services.perceptual_hash import PerceptualHashIndexService
from app.services.performance_dashboard import PerformanceDashboardService
from app.services.photo_metadata import MetadataSidecarService, PhotoEditDraft, PhotoEditService, PhotoMetadataService
from app.services import photo_metadata as photo_metadata_module
from app.services.result_cache import ResultCacheService
from app.services.saved_searches import SavedSearchService
from app.services.similarity_graph import SimilarityGraphService
from app.services.similarity_search import GlobalImageIndexService, SearchResult, SimilaritySearchRequest, SimilaritySearchService
from app.services.thumbnails import ThumbnailService
from infra.cache import CacheService
from infra.cancel import Cancelled
from infra.performance import select_performance_profile
from infra.runtime import ExecutionPolicy, RuntimeCapabilities, RuntimeCapabilityService
from ml.clustering import ClusteringService
from ml.embeddings import EmbeddingService, ModelManager
from ml.vector_compute import VectorComputeInfo, VectorComputeService


class FakeEmbeddingService:
    def __init__(self):
        self.use_cache_lookup_values = []

    def embed_paths(self, image_paths, model_name, progress_callback=None, use_onnx=False, use_cache_lookup=True, path_fingerprints=None):
        _ = path_fingerprints
        self.use_cache_lookup_values.append(bool(use_cache_lookup))
        vectors = []
        for index, image_path in enumerate(image_paths):
            vectors.append((image_path, np.asarray([1.0, 0.0], dtype=np.float32) if index < 2 else np.asarray([0.0, 1.0], dtype=np.float32)))
        return vectors, {
            "cache_hits": 0,
            "cache_misses": len(vectors),
            "batch_size": 2,
            "model_device": "cpu",
            "amp_enabled": False,
            "embedding_backend": "torch",
            "cache_lookup_time_s": 0.0,
            "preprocess_time_s": 0.0,
            "inference_time_s": 0.0,
            "embedding_cache_lookup": "enabled" if use_cache_lookup else "disabled",
        }


class FakeClusteringService:
    def __init__(self):
        self.prepare_calls = 0
        self.cluster_calls = []
        self._delegate = ClusteringService()

    def prepare_matrix(self, embeddings, pca_dim=None, similarity_mode="semantic"):
        self.prepare_calls += 1
        return np.asarray(embeddings, dtype=np.float32)

    def cluster_prepared(
        self,
        embeddings,
        num_clusters,
        backend="cosine-kmeans",
        outlier_policy="assign",
        performance_profile=None,
        backend_options=None,
    ):
        _ = performance_profile
        self.cluster_calls.append({"backend": backend, "backend_options": dict(backend_options or {})})
        if backend == "graph":
            return {10: [0, 1], 11: [2, 3]}, {"backend": backend, "cluster_quality_score": 0.91, "outlier_count": 0}
        return {0: [0, 1], 1: [2, 3]}, {"backend": backend, "cluster_quality_score": 0.83, "outlier_count": 0}

    def build_cluster_explanations(self, metric_matrix, clusters, *, cluster_quality_score=None, prepared_info=None):
        return self._delegate.build_cluster_explanations(
            metric_matrix,
            clusters,
            cluster_quality_score=cluster_quality_score,
            prepared_info=prepared_info,
        )


class FakeDiscoveryService:
    def __init__(self, paths):
        self.paths = paths

    def discover(self, directory, recursive=True):
        return list(self.paths)

    def discover_result(self, directory, recursive=True, progress_callback=None, cancel_check=None):
        _ = (directory, recursive, progress_callback)
        if callable(cancel_check) and cancel_check():
            raise Cancelled()
        snapshot = EmbeddingIndexService.build_snapshot_key(list(self.paths))
        fingerprints = ImageDiscoveryService.collect_fingerprints(list(self.paths))
        return DiscoveryResult(paths=tuple(self.paths), snapshot_key=snapshot, image_count=len(self.paths), fingerprints=fingerprints)

    @staticmethod
    def collect_fingerprints(image_paths):
        return ImageDiscoveryService.collect_fingerprints(list(image_paths))


class FakeFace:
    def __init__(self, image_path):
        self.image_path = image_path
        self.bbox = (0, 0, 36, 36)
        self.confidence = 0.99
        self.crop = Image.new("RGB", (36, 36), (255, 255, 255))


class FakeFaceDetectionService:
    def detect_query_face(self, image_path, query_bbox=None):
        return FakeFace(image_path)

    def detect_faces(self, image_path):
        return [FakeFace(image_path)]


class FakeFaceEmbeddingService:
    def embed_faces(self, face_crops):
        return np.asarray([[1.0, 0.0, 0.0] for _ in face_crops], dtype=np.float32)


class FakeQueryEmbeddingService:
    def embed_paths(self, image_paths, model_name, progress_callback=None, use_onnx=False, use_cache_lookup=True, path_fingerprints=None):
        _ = (progress_callback, use_onnx, use_cache_lookup, path_fingerprints)
        return [(image_paths[0], np.asarray([1.0, 0.0], dtype=np.float32))], {}

    def embed_text(self, query_text, model_name, use_onnx=False):
        return np.asarray([1.0, 0.0], dtype=np.float32)


class FakeClusterMeaningEmbeddingService:
    def __init__(self):
        self.embed_paths_calls = 0
        self.embed_text_calls = 0
        self.embed_texts_calls = 0

    def embed_paths(self, image_paths, model_name, use_onnx=False, progress_callback=None, use_cache_lookup=True, path_fingerprints=None):
        _ = (use_onnx, use_cache_lookup, path_fingerprints)
        self.embed_paths_calls += 1
        vectors = []
        for image_path in image_paths:
            text = str(image_path).lower()
            if "beach" in text or "ocean" in text:
                vector = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
            elif "city" in text:
                vector = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
            else:
                vector = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
            vectors.append((image_path, vector))
        if progress_callback:
            progress_callback(len(vectors), max(1, len(vectors)), f"embedded {model_name}")
        return vectors, {"cache_hits": 0, "cache_misses": len(vectors)}

    def embed_text(self, query_text, model_name="clip", use_onnx=False):
        _ = (model_name, use_onnx)
        self.embed_text_calls += 1
        prompt = str(query_text).lower()
        if "beach" in prompt or "ocean" in prompt or "sea" in prompt:
            return np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
        if "city" in prompt or "building" in prompt or "architecture" in prompt:
            return np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
        return np.asarray([0.0, 0.0, 1.0], dtype=np.float32)

    def embed_texts(self, query_texts, model_name="clip", use_onnx=False):
        self.embed_texts_calls += 1
        return [self.embed_text(query_text, model_name=model_name, use_onnx=use_onnx) for query_text in query_texts]


class FakeClusterMeaningService:
    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        clusters_by_key = kwargs["clusters_by_key"]
        return (
            {
                comparison_key: {
                    int(cluster_id): SimpleNamespace(
                        cluster_id=int(cluster_id),
                        as_context=lambda cluster_id=cluster_id: {
                            "cluster_id": int(cluster_id),
                            "labels": [],
                            "confidence": "Unavailable",
                            "status": "unavailable",
                        },
                    )
                    for cluster_id in clusters
                }
                for comparison_key, clusters in clusters_by_key.items()
            },
            {"cluster_meaning_status": "ok", "cluster_meaning_model": "clip"},
        )


class AlwaysHitResultCacheService:
    def __init__(self, paths):
        self.paths = list(paths)
        self.load_calls = []
        self.save_calls = []

    def build_result_key(self, **kwargs):
        return json.dumps(kwargs, sort_keys=True)

    def load(self, result_key):
        self.load_calls.append(result_key)
        return (
            {0: self.paths[:2], 1: self.paths[2:]},
            {
                "clustering_time_s": 0.456,
                "cluster_quality_score": 0.73,
                "similarity_space": "cached semantic/cosine space",
                "input_dimension": 4,
                "prepared_dimension": 2,
                "pca_components": 2,
            },
        )

    def save(self, result_key, clustered_images, metrics):
        self.save_calls.append((result_key, clustered_images, metrics))


class ServiceTests(unittest.TestCase):
    def test_discovery_is_recursive_and_case_insensitive(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nested").mkdir()
            (root / "a.JPG").write_bytes(b"x")
            (root / "nested" / "b.png").write_bytes(b"y")
            paths = ImageDiscoveryService().discover(str(root), recursive=True)
            self.assertIn(str(root / "a.JPG"), paths)
            self.assertIn(str(root / "nested" / "b.png"), paths)

    def test_discovery_reports_scan_progress(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nested").mkdir()
            (root / "a.jpg").write_bytes(b"x")
            (root / "nested" / "b.png").write_bytes(b"y")
            events: list[tuple[int, str]] = []

            result = ImageDiscoveryService().discover_result(
                str(root),
                recursive=True,
                progress_callback=lambda value, status: events.append((value, status)),
            )

            self.assertEqual(2, result.image_count)
            self.assertTrue(events)
            self.assertIn("Scanning folder", events[0][1])
            self.assertIn("Folder scan complete: 2 image(s) discovered.", events[-1][1])

    def test_discovery_source_filters_exclude_thumbnail_names_small_files_and_small_dimensions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "photo.jpg").write_bytes(b"x" * 4096)
            (root / "photo_thumb.jpg").write_bytes(b"x" * 4096)
            (root / "tiny.jpg").write_bytes(b"x")

            size_filtered = ImageDiscoveryService(
                admission_policy=SourceAdmissionPolicy(ignore_thumbnail_like=True, minimum_file_size_bytes=1024)
            ).discover_result(str(root))

            self.assertEqual((str(root / "photo.jpg"),), size_filtered.paths)
            self.assertEqual(2, size_filtered.filtered_count)

            Image.new("RGB", (120, 80), (30, 70, 120)).save(root / "large.png")
            Image.new("RGB", (40, 80), (30, 70, 120)).save(root / "small.png")
            dimension_filtered = ImageDiscoveryService(
                admission_policy=SourceAdmissionPolicy(minimum_width=100, minimum_height=60)
            ).discover_result(str(root))

            self.assertIn(str(root / "large.png"), dimension_filtered.paths)
            self.assertNotIn(str(root / "small.png"), dimension_filtered.paths)
            self.assertGreaterEqual(dimension_filtered.filtered_count, 1)

    def test_thumbnail_filter_accepts_compact_dimension_names_without_false_positive_substrings(self):
        self.assertTrue(is_thumbnail_like_path("/photos/thumbnail320.jpg"))
        self.assertTrue(is_thumbnail_like_path("/photos/thumb300x200.png"))
        self.assertFalse(is_thumbnail_like_path("/photos/thumbprint.jpg"))
        self.assertFalse(is_thumbnail_like_path("/photos/thumbnailist.jpg"))

    def test_discovery_honors_cancel_check(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nested").mkdir()
            (root / "a.jpg").write_bytes(b"x")
            (root / "nested" / "b.png").write_bytes(b"y")
            cancel_requested = {"value": False}

            def progress(_value, _status):
                cancel_requested["value"] = True

            with self.assertRaises(Cancelled):
                ImageDiscoveryService().discover_result(
                    str(root),
                    recursive=True,
                    progress_callback=progress,
                    cancel_check=lambda: bool(cancel_requested["value"]),
                )

    def test_discovery_follows_symlinked_directories_with_visible_paths(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "outside-target"
            target.mkdir()
            (target / "linked.jpg").write_bytes(b"x")
            os.symlink(target, root / "linked")

            result = ImageDiscoveryService().discover_result(str(root), recursive=True)

            self.assertEqual(1, result.image_count)
            self.assertTrue(result.complete)
            self.assertEqual([str(root / "linked" / "linked.jpg")], list(result.paths))

    def test_discovery_avoids_symlink_cycles(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested = root / "nested"
            nested.mkdir()
            (nested / "photo.jpg").write_bytes(b"x")
            os.symlink(root, nested / "loop")

            result = ImageDiscoveryService().discover_result(str(root), recursive=True)

            self.assertEqual(1, result.image_count)
            self.assertTrue(result.complete)
            self.assertEqual([str(nested / "photo.jpg")], list(result.paths))

    def test_discovery_marks_incomplete_when_child_directory_is_unreadable(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            readable = root / "readable"
            blocked = root / "blocked"
            readable.mkdir()
            blocked.mkdir()
            (readable / "photo.jpg").write_bytes(b"x")
            (blocked / "secret.jpg").write_bytes(b"y")
            blocked.chmod(0)
            try:
                result = ImageDiscoveryService().discover_result(str(root), recursive=True)
            finally:
                blocked.chmod(0o755)

            self.assertEqual(1, result.image_count)
            self.assertFalse(result.complete)
            self.assertGreaterEqual(result.warning_count, 1)
            self.assertEqual([str(readable / "photo.jpg")], list(result.paths))

    def test_cache_roundtrip(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "image.jpg"
            image_path.write_bytes(b"123")
            cache = CacheService()
            key = cache.build_embedding_key(str(image_path), "model", "signature")
            vector = np.array([1.0, 2.0, 3.0], dtype=np.float32)
            cache.put_embedding(key, str(image_path), "model", vector)
            loaded = cache.get_embedding(key)
            self.assertTrue(np.allclose(vector, loaded))

    def test_cache_service_clear_memory_cache_empties_lru(self):
        cache = CacheService()
        cache._remember("alpha", np.asarray([1.0, 2.0], dtype=np.float32))
        self.assertTrue(cache._memory_cache)
        cache.clear_memory_cache()
        self.assertEqual({}, dict(cache._memory_cache))

    def test_saved_searches_persist_rename_and_delete_required_categories(self):
        with TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "saved_searches.json"
            service = SavedSearchService(store_path)

            clustering = service.save_search(
                "Family tags",
                "clustering_filter",
                {"tags": ["family", "selfie"], "tag_match": "All"},
            )
            face_query = service.save_search(
                "Alice unknown",
                "face_query",
                {"query": 'person:"Alice" unknown:true', "include_hidden": False},
            )
            people = service.save_search("Alice and Bob", "people_together", {"names": ["Alice", "Bob"]})
            hidden_queue = service.save_search(
                "Hidden queue",
                "hidden_faces",
                {"query": "hidden:true", "include_hidden": True},
            )
            unknown_queue = service.save_search("Unknown queue", "unknown_people", {"mode": "unknown"})

            reloaded = SavedSearchService(store_path)
            by_id = {record.search_id: record for record in reloaded.list_searches()}
            self.assertEqual({"family", "selfie"}, set(by_id[clustering.search_id].payload["tags"]))
            self.assertEqual('person:"Alice" unknown:true', by_id[face_query.search_id].payload["query"])
            self.assertEqual(["Alice", "Bob"], by_id[people.search_id].payload["names"])
            self.assertTrue(by_id[hidden_queue.search_id].payload["include_hidden"])
            self.assertEqual("unknown", by_id[unknown_queue.search_id].payload["mode"])

            renamed = reloaded.rename_search(face_query.search_id, "Alice review")
            self.assertEqual("Alice review", renamed.name)
            self.assertTrue(reloaded.delete_search(people.search_id))
            final_records = {record.search_id: record for record in SavedSearchService(store_path).list_searches()}
            self.assertIn(face_query.search_id, final_records)
            self.assertEqual("Alice review", final_records[face_query.search_id].name)
            self.assertNotIn(people.search_id, final_records)

    def test_saved_searches_serialize_competing_edits_and_preserve_failed_files(self):
        with TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "saved_searches.json"
            first = SavedSearchService(store_path)
            second = SavedSearchService(store_path)
            gate = Barrier(3)

            def _save(service, name):
                gate.wait()
                return service.save_search(name, "unknown_people", {"mode": "unknown"})

            with ThreadPoolExecutor(max_workers=2) as pool:
                left = pool.submit(_save, first, "Left")
                right = pool.submit(_save, second, "Right")
                gate.wait()
                left.result()
                right.result()

            self.assertEqual(
                {"Left", "Right"},
                {record.name for record in SavedSearchService(store_path).list_searches()},
            )

            before = store_path.read_bytes()
            record = first.list_searches()[0]
            with patch(
                "app.services.saved_searches.atomic_write_text",
                side_effect=OSError("disk full"),
            ):
                with self.assertRaisesRegex(OSError, "disk full"):
                    first.rename_search(record.search_id, "Not committed")
            self.assertEqual(before, store_path.read_bytes())

            store_path.write_text("{not json", encoding="utf-8")
            malformed = store_path.read_bytes()
            with self.assertRaisesRegex(ValueError, "unreadable"):
                first.list_searches()
            with self.assertRaisesRegex(ValueError, "unreadable"):
                first.save_search("Must not overwrite", "unknown_people", {})
            self.assertEqual(malformed, store_path.read_bytes())

    def test_thumbnail_service_can_bound_cache_bytes_and_reject_large_sources(self):
        with TemporaryDirectory() as tmp:
            first = Path(tmp) / "small-a.png"
            second = Path(tmp) / "small-b.png"
            oversized = Path(tmp) / "oversized.png"
            Image.new("RGB", (32, 32), "red").save(first)
            Image.new("RGB", (32, 32), "blue").save(second)
            Image.new("RGB", (64, 64), "green").save(oversized)
            service = ThumbnailService()
            service.set_memory_limits(cache_bytes=32 * 32 * 4, source_pixels=32 * 32)
            self.assertFalse(service.load_qimage(str(first), 32).isNull())
            self.assertFalse(service.load_qimage(str(second), 32).isNull())
            self.assertEqual([(str(second), 32)], list(service._qimage_cache))
            with self.assertRaisesRegex(ValueError, "Small machine decode limit"):
                service.load_qimage(str(oversized), 32)

    def test_thumbnail_service_clear_memory_cache_empties_qimage_cache(self):
        service = ThumbnailService()
        service._qimage_cache[("a.jpg", 128)] = service._qimage_cache.get(("a.jpg", 128)) or None
        service.clear_memory_cache()
        self.assertEqual({}, dict(service._qimage_cache))

    def test_thumbnail_service_contact_sheet_returns_image_for_valid_paths(self):
        with TemporaryDirectory() as tmp:
            paths = []
            for index in range(4):
                image_path = Path(tmp) / f"thumb_{index}.png"
                Image.new("RGB", (40, 40), (index * 40, 80, 120)).save(image_path)
                paths.append(str(image_path))
            service = ThumbnailService()
            sheet = service.build_contact_sheet_qimage(paths, (180, 180))
            self.assertFalse(sheet.isNull())
            self.assertEqual(180, sheet.width())
            self.assertEqual(180, sheet.height())

    def test_thumbnail_service_contact_sheet_handles_empty_and_unreadable_paths(self):
        service = ThumbnailService()
        empty = service.build_contact_sheet_qimage([], 128)
        self.assertFalse(empty.isNull())
        with TemporaryDirectory() as tmp:
            valid_image = Path(tmp) / "valid.png"
            invalid_image = Path(tmp) / "invalid.png"
            Image.new("RGB", (40, 40), (50, 100, 150)).save(valid_image)
            invalid_image.write_text("not an image", encoding="utf-8")
            sheet = service.build_contact_sheet_qimage([str(invalid_image), str(valid_image)], (160, 160))
            self.assertFalse(sheet.isNull())
            self.assertEqual(160, sheet.width())
            self.assertEqual(160, sheet.height())

    def test_thumbnail_service_respects_exif_orientation(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "rotated.jpg"
            image = Image.new("RGB", (100, 60), (40, 80, 120))
            exif = image.getexif()
            exif[274] = 6
            image.save(image_path, exif=exif)

            service = ThumbnailService()
            thumb_path = service.ensure_thumbnail(str(image_path), 80)

            with Image.open(thumb_path) as thumb:
                self.assertEqual((80, 80), thumb.size)
                alpha_bounds = thumb.getchannel("A").getbbox()
                self.assertEqual(0, thumb.getpixel((5, 40))[3])

            self.assertEqual((16, 0, 64, 80), alpha_bounds)

    def test_thumbnail_service_load_qimage_fallback_respects_exif_orientation(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "rotated-fallback.jpg"
            image = Image.new("RGB", (100, 60), (40, 80, 120))
            exif = image.getexif()
            exif[274] = 6
            image.save(image_path, exif=exif)

            service = ThumbnailService()
            thumb_path = service.thumbnail_path(str(image_path), 80)
            thumb_path.parent.mkdir(parents=True, exist_ok=True)
            thumb_path.write_bytes(b"not-an-image")

            thumb = service.load_qimage(str(image_path), 80)

            self.assertFalse(thumb.isNull())
            self.assertEqual(80, thumb.width())
            self.assertEqual(80, thumb.height())
            self.assertNotEqual(QColor("#FFFFFF"), thumb.pixelColor(40, 5))
            self.assertEqual(0, thumb.pixelColor(5, 40).alpha())

    def test_thumbnail_service_load_qimage_cache_miss_avoids_disk_thumbnail_generation(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "cache-miss.jpg"
            Image.new("RGB", (160, 100), (40, 80, 120)).save(image_path)

            service = ThumbnailService()
            with patch.object(service, "ensure_thumbnail", side_effect=AssertionError("ensure_thumbnail should not run")):
                thumb = service.load_qimage(str(image_path), 80)

            self.assertFalse(thumb.isNull())
            self.assertEqual(80, thumb.width())
            self.assertEqual(80, thumb.height())

    @staticmethod
    def _thumbnail_service_for_cache(cache_dir: Path, *, max_bytes: int = 1024 * 1024) -> ThumbnailService:
        service = ThumbnailService()
        service.settings = SimpleNamespace(
            thumbnail_cache_dir=cache_dir,
            thumbnail_cache_max_bytes=max_bytes,
        )
        return service

    @staticmethod
    def _thumbnail_index_paths(service: ThumbnailService) -> set[str]:
        connection = service._connect_disk_index()
        try:
            return {
                str(path)
                for (path,) in connection.execute("SELECT cache_path FROM thumbnail_cache_entries")
            }
        finally:
            connection.close()

    def test_thumbnail_index_rebuilds_after_missing_and_corrupt_database(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.png"
            Image.new("RGB", (40, 40), (30, 60, 90)).save(source)

            for cache_name, corrupt in (("missing", False), ("corrupt", True)):
                cache_dir = root / cache_name
                original = self._thumbnail_service_for_cache(cache_dir)
                thumbnail = original.ensure_thumbnail(str(source), 48)
                index_path = original._disk_index_path()
                for path in (index_path, Path(f"{index_path}-wal"), Path(f"{index_path}-shm")):
                    path.unlink(missing_ok=True)
                if corrupt:
                    index_path.write_bytes(b"not a sqlite database")

                repaired = self._thumbnail_service_for_cache(cache_dir)
                repaired.prune_cache()

                self.assertTrue(thumbnail.exists())
                self.assertTrue(index_path.exists())
                self.assertEqual({str(thumbnail)}, self._thumbnail_index_paths(repaired))

    def test_thumbnail_index_reconciles_orphans_and_prunes_interrupted_cache_writes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.png"
            Image.new("RGB", (40, 40), (120, 60, 30)).save(source)
            cache_dir = root / "thumbnails"
            original = self._thumbnail_service_for_cache(cache_dir)
            original_thumbnail = original.ensure_thumbnail(str(source), 48)
            orphan = cache_dir / "interrupted-write.webp"
            Image.new("RGB", (48, 48), (60, 120, 30)).save(orphan, format="WEBP")

            recovered = self._thumbnail_service_for_cache(cache_dir, max_bytes=1024 * 1024)
            self.assertEqual({str(original_thumbnail), str(orphan)}, self._thumbnail_index_paths(recovered))

            recovered.settings.thumbnail_cache_max_bytes = 0
            recovered.prune_cache()

            self.assertEqual([], list(cache_dir.glob("*.webp")))
            self.assertEqual(set(), self._thumbnail_index_paths(recovered))

    def test_thumbnail_index_reconciliation_rejects_symlinked_cache_entries(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "thumbnails"
            cache_dir.mkdir()
            external = root / "outside.webp"
            Image.new("RGB", (16, 16), (30, 60, 90)).save(external, format="WEBP")
            symlink = cache_dir / "outside-link.webp"
            try:
                symlink.symlink_to(external)
            except OSError as error:
                self.skipTest(f"Symlinks are unavailable for this test: {error}")

            service = self._thumbnail_service_for_cache(cache_dir)

            self.assertEqual(set(), self._thumbnail_index_paths(service))
            self.assertTrue(external.exists())
            self.assertTrue(symlink.is_symlink())

    def test_thumbnail_index_reconciliation_is_shared_by_services_for_one_cache_directory(self):
        with TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "thumbnails"
            cache_dir.mkdir()
            Image.new("RGB", (16, 16), (30, 60, 90)).save(cache_dir / "interrupted-write.webp", format="WEBP")
            first = self._thumbnail_service_for_cache(cache_dir)
            second = self._thumbnail_service_for_cache(cache_dir)
            calls: list[ThumbnailService] = []
            original = ThumbnailService._reconcile_disk_index

            def _reconcile(service: ThumbnailService, connection) -> None:
                calls.append(service)
                original(service, connection)

            with patch.object(
                ThumbnailService,
                "_reconcile_disk_index",
                autospec=True,
                side_effect=_reconcile,
            ):
                first_connection = first._connect_disk_index()
                first_connection.close()
                second_connection = second._connect_disk_index()
                second_connection.close()

            self.assertEqual([first], calls)
            self.assertEqual({str(cache_dir / "interrupted-write.webp")}, self._thumbnail_index_paths(second))

    def test_thumbnail_index_concurrent_readers_keep_valid_cached_thumbnail_usable(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.png"
            Image.new("RGB", (80, 48), (30, 90, 150)).save(source)
            cache_dir = root / "thumbnails"
            writer = self._thumbnail_service_for_cache(cache_dir)
            thumbnail = writer.ensure_thumbnail(str(source), 64)

            def _read_cached_thumbnail(_index: int) -> bool:
                reader = self._thumbnail_service_for_cache(cache_dir)
                for _ in range(8):
                    image = reader.load_qimage(str(source), 64)
                    if image.isNull():
                        return False
                return True

            with ThreadPoolExecutor(max_workers=4) as executor:
                results = list(executor.map(_read_cached_thumbnail, range(8)))

            self.assertEqual([True] * 8, results)
            self.assertTrue(thumbnail.exists())
            self.assertEqual({str(thumbnail)}, self._thumbnail_index_paths(writer))

    def test_clustering_service_builds_cluster_explanations_for_cohesive_clusters(self):
        service = ClusteringService()
        matrix = np.asarray(
            [
                [1.0, 0.0],
                [0.98, 0.02],
                [0.0, 1.0],
                [0.05, 0.95],
            ],
            dtype=np.float32,
        )
        matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        explanations = service.build_cluster_explanations(
            matrix,
            {0: [0, 1], 1: [2, 3]},
            cluster_quality_score=0.82,
        )

        self.assertEqual(2, explanations[0].cluster_size)
        self.assertFalse(explanations[0].is_outlier)
        self.assertGreater(explanations[0].cohesion_mean or 0.0, 0.9)
        self.assertEqual(1, explanations[0].nearest_cluster_id)
        self.assertIsNotNone(explanations[0].separation_margin)
        self.assertEqual(0.82, explanations[0].cluster_quality_score)

    def test_clustering_service_uses_cuda_vector_backend_from_execution_policy(self):
        policy = ExecutionPolicy(
            preferred_mode="auto",
            effective_mode="cuda",
            torch_device="cuda",
            onnx_provider="CUDAExecutionProvider",
        )
        service = ClusteringService(execution_policy=policy)
        matrix = np.asarray(
            [[1.0, 0.0], [0.98, 0.02], [0.0, 1.0], [0.02, 0.98]],
            dtype=np.float32,
        )
        with patch.object(
            service.vector_compute,
            "kmeans_labels",
            return_value=(
                np.asarray([0, 0, 1, 1], dtype=np.int32),
                VectorComputeInfo("cuda", "torch-cuda-kmeans"),
            ),
        ) as gpu_kmeans, patch.object(
            service.vector_compute,
            "silhouette_score",
            return_value=(0.75, VectorComputeInfo("cuda", "torch-cuda-silhouette")),
        ):
            clusters, metrics = service.cluster_prepared(
                matrix,
                2,
                backend="cosine-kmeans",
                outlier_policy="assign",
                backend_options={"n_init": 7, "max_iter": 123, "seed": 9},
            )

        self.assertEqual({0, 1}, set(clusters))
        self.assertEqual("cuda", metrics["compute_device"])
        self.assertEqual("torch-cuda-kmeans", metrics["compute_implementation"])
        self.assertEqual("cuda", metrics["quality_compute_device"])
        gpu_kmeans.assert_called_once()
        self.assertEqual(
            {"seed": 9, "max_iter": 123, "n_init": 7},
            gpu_kmeans.call_args.kwargs,
        )
        self.assertEqual(
            {"n_init": 7, "max_iter": 123, "seed": 9},
            metrics["backend_options"],
        )

    def test_vector_compute_uses_cuml_hdbscan_and_forwards_options(self):
        policy = ExecutionPolicy(preferred_mode="cuda", effective_mode="cuda", torch_device="cuda")
        service = VectorComputeService(policy)
        captured: dict[str, object] = {}

        class _FakeCumlHdbscan:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def fit_predict(self, matrix):
                captured["c_contiguous"] = bool(matrix.flags.c_contiguous)
                return np.asarray([0, 0, 1, 1], dtype=np.int32)

        matrix = np.asfortranarray(
            np.asarray([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]], dtype=np.float32)
        )
        with patch("ml.vector_compute._load_cuml_hdbscan", return_value=_FakeCumlHdbscan), patch.object(
            service,
            "_verified_cuda_torch",
            return_value=object(),
        ), patch.object(service, "_release_cuda_cache"):
            labels, info = service.hdbscan_labels(
                matrix,
                min_cluster_size=3,
                min_samples=2,
                cluster_selection_epsilon=0.125,
                allow_single_cluster=True,
            )

        np.testing.assert_array_equal(labels, np.asarray([0, 0, 1, 1], dtype=np.int32))
        self.assertEqual("cuda", info.device)
        self.assertEqual("cuml-hdbscan", info.implementation)
        self.assertEqual(3, captured["min_cluster_size"])
        self.assertEqual(2, captured["min_samples"])
        self.assertAlmostEqual(0.125, float(captured["cluster_selection_epsilon"]), places=6)
        self.assertTrue(captured["allow_single_cluster"])
        self.assertTrue(captured["c_contiguous"])

    def test_clustering_hdbscan_reports_cuda_failure_and_uses_native_cpu(self):
        policy = ExecutionPolicy(preferred_mode="auto", effective_mode="cuda", torch_device="cuda")
        service = ClusteringService(execution_policy=policy)
        fallback = VectorComputeInfo(
            "cpu",
            "hdbscan-native",
            "CUDA HDBSCAN failed; using the vectorized CPU fallback: fixture failure",
        )

        class _FakeNativeHdbscan:
            def __init__(self, **_kwargs):
                pass

            def fit_predict(self, _matrix):
                return np.asarray([0, 0, 1, 1], dtype=np.int32)

        with patch.object(service.vector_compute, "hdbscan_labels", return_value=(None, fallback)), patch(
            "ml.clustering.hdbscan",
            SimpleNamespace(HDBSCAN=_FakeNativeHdbscan),
        ), patch.object(
            service.vector_compute,
            "silhouette_score",
            return_value=(None, VectorComputeInfo("cpu", "sklearn-silhouette")),
        ):
            _clusters, metrics = service.cluster_prepared(
                np.asarray([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]], dtype=np.float32),
                2,
                backend="hdbscan",
                outlier_policy="keep",
            )

        self.assertEqual("cpu", metrics["compute_device"])
        self.assertEqual("hdbscan-native", metrics["compute_implementation"])
        self.assertIn("fixture failure", metrics["compute_fallback_reason"])

    def test_clustering_hdbscan_blocks_unavailable_provider_when_cuda_is_explicit(self):
        policy = ExecutionPolicy(preferred_mode="cuda", effective_mode="cuda", torch_device="cuda")
        service = ClusteringService(execution_policy=policy)
        fallback = VectorComputeInfo("cpu", "hdbscan-native", "cuML HDBSCAN is unavailable: fixture failure")

        with patch.object(service.vector_compute, "hdbscan_labels", return_value=(None, fallback)):
            with self.assertRaisesRegex(RuntimeError, "choose Auto/CPU"):
                service.cluster_prepared(
                    np.asarray([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]], dtype=np.float32),
                    2,
                    backend="hdbscan",
                    outlier_policy="keep",
                )

    def test_clustering_service_reports_operation_level_cuda_fallback(self):
        policy = ExecutionPolicy(preferred_mode="auto", effective_mode="cuda", torch_device="cuda")
        service = ClusteringService(execution_policy=policy)
        matrix = np.asarray(
            [[1.0, 0.0], [0.98, 0.02], [0.0, 1.0], [0.02, 0.98]],
            dtype=np.float32,
        )
        fallback = VectorComputeInfo(
            "cpu",
            "sklearn-native-kmeans",
            "CUDA cosine K-means failed; using the vectorized CPU fallback: test failure",
        )
        with patch.object(service.vector_compute, "kmeans_labels", return_value=(None, fallback)), patch.object(
            service.vector_compute,
            "silhouette_score",
            return_value=(None, VectorComputeInfo("cpu", "sklearn-silhouette", fallback.fallback_reason)),
        ):
            _clusters, metrics = service.cluster_prepared(
                matrix,
                2,
                backend="cosine-kmeans",
                outlier_policy="assign",
            )

        self.assertEqual("cpu", metrics["compute_device"])
        self.assertEqual("sklearn-kmeans", metrics["compute_implementation"])
        self.assertIn("test failure", metrics["compute_fallback_reason"])

    def test_semantic_preparation_uses_cuda_pca_when_policy_allows_it(self):
        policy = ExecutionPolicy(preferred_mode="auto", effective_mode="cuda", torch_device="cuda")
        service = ClusteringService(execution_policy=policy)
        matrix = np.arange(24, dtype=np.float32).reshape(6, 4)
        projected = np.asarray(
            [[1.0, 0.0], [0.8, 0.2], [0.6, 0.4], [0.4, 0.6], [0.2, 0.8], [0.0, 1.0]],
            dtype=np.float32,
        )
        with patch.object(
            service.vector_compute,
            "pca_project",
            return_value=(projected, VectorComputeInfo("cuda", "torch-cuda-svd-pca")),
        ) as gpu_pca:
            prepared, info = service.prepare_matrix_with_info(matrix, pca_dim=2, similarity_mode="semantic")

        self.assertEqual((6, 2), prepared.shape)
        self.assertEqual("cuda", info.compute_device)
        self.assertEqual("torch-cuda-svd-pca", info.compute_implementation)
        gpu_pca.assert_called_once()

    def test_cpu_dense_scoring_is_contiguous_batched_blas(self):
        service = VectorComputeService(ExecutionPolicy(preferred_mode="cpu", effective_mode="cpu"))
        matrix = np.asfortranarray(
            np.asarray([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=np.float32)
        )
        scores, info = service.cosine_scores(matrix, np.asarray([1.0, 0.0], dtype=np.float32))

        np.testing.assert_allclose(scores, np.asarray([1.0, 0.5, 0.0], dtype=np.float32))
        self.assertEqual("cpu", info.device)
        self.assertEqual("numpy-blas-matmul", info.implementation)
        normalized_scores, _normalized_info = service.cosine_scores(
            np.asarray([[2.0, 0.0], [0.0, 4.0]], dtype=np.float32),
            np.asarray([3.0, 0.0], dtype=np.float32),
            normalize=True,
        )
        np.testing.assert_allclose(normalized_scores, np.asarray([1.0, 0.0], dtype=np.float32))

    def test_dense_scoring_falls_back_if_cuda_disappears_after_selection(self):
        policy = ExecutionPolicy(preferred_mode="auto", effective_mode="cuda", torch_device="cuda")
        service = VectorComputeService(policy)
        with patch.object(service, "_verified_cuda_torch", side_effect=RuntimeError("device removed")):
            scores, info = service.cosine_scores(
                np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
                np.asarray([1.0, 0.0], dtype=np.float32),
            )

        np.testing.assert_allclose(scores, np.asarray([1.0, 0.0], dtype=np.float32))
        self.assertEqual("cpu", info.device)
        self.assertIn("device removed", info.fallback_reason)

    def test_clustering_service_cluster_explanations_handle_single_cluster_and_outliers(self):
        service = ClusteringService()
        matrix = np.asarray(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )
        matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        single_cluster = service.build_cluster_explanations(matrix[:2], {0: [0, 1]})
        self.assertIsNone(single_cluster[0].nearest_cluster_id)
        self.assertIsNone(single_cluster[0].separation_margin)

        with_outlier = service.build_cluster_explanations(matrix, {0: [0, 1], -1: [2]})
        self.assertTrue(with_outlier[-1].is_outlier)
        self.assertIsNone(with_outlier[-1].cohesion_mean)
        self.assertEqual(1, with_outlier[-1].cluster_size)

    def test_clustering_service_prepares_distinct_semantic_and_cosine_spaces(self):
        service = ClusteringService()
        matrix = np.asarray(
            [
                [1.0, 0.2, 0.1, 0.0, 0.5],
                [0.9, 0.1, 0.3, 0.2, 0.4],
                [0.1, 1.0, 0.2, 0.5, 0.0],
                [0.2, 0.8, 0.4, 0.3, 0.1],
                [0.0, 0.3, 1.0, 0.4, 0.7],
                [0.3, 0.4, 0.9, 0.2, 0.6],
            ],
            dtype=np.float32,
        )

        semantic, semantic_info = service.prepare_matrix_with_info(matrix, pca_dim=2, similarity_mode="semantic")
        cosine, cosine_info = service.prepare_matrix_with_info(matrix, pca_dim=2, similarity_mode="cosine")

        self.assertEqual((6, 2), semantic.shape)
        self.assertEqual((6, 5), cosine.shape)
        self.assertEqual(2, semantic_info.pca_components)
        self.assertIsNone(cosine_info.pca_components)
        self.assertIn("semantic projection", semantic_info.space_label)
        self.assertIn("cosine full vector", cosine_info.space_label)
        np.testing.assert_allclose(np.linalg.norm(semantic, axis=1), np.ones(6), atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(cosine, axis=1), np.ones(6), atol=1e-5)

    def test_clustering_service_semantic_projection_falls_back_for_tiny_inputs(self):
        service = ClusteringService()
        matrix = np.asarray(
            [
                [1.0, 0.0, 0.2, 0.1],
                [0.9, 0.1, 0.3, 0.0],
                [0.0, 1.0, 0.4, 0.2],
            ],
            dtype=np.float32,
        )

        semantic, semantic_info = service.prepare_matrix_with_info(matrix, pca_dim=2, similarity_mode="semantic")

        self.assertEqual((3, 4), semantic.shape)
        self.assertIsNone(semantic_info.pca_components)
        self.assertIn("fallback", semantic_info.space_label)
        np.testing.assert_allclose(np.linalg.norm(semantic, axis=1), np.ones(3), atol=1e-5)

    def test_cluster_meaning_service_ranks_model_labels_and_filename_terms(self):
        with TemporaryDirectory() as tmp:
            cache = ClusterMeaningCacheService(Path(tmp) / "meanings")
            service = ClusterMeaningService(cache)
            embeddings = FakeClusterMeaningEmbeddingService()
            clusters = {"dino::semantic::hdbscan": {3: ["beach_trip_001.jpg", "ocean_day_002.jpg"]}}

            meanings, metrics = service.generate(
                clusters_by_key=clusters,
                all_image_paths=["beach_trip_001.jpg", "ocean_day_002.jpg"],
                snapshot_key="snapshot",
                path_fingerprints={},
                embedding_service=embeddings,
                selected_models=["dino"],
                requested_model="auto",
            )

            meaning = meanings["dino::semantic::hdbscan"][3]
            self.assertEqual("ok", meaning.status)
            self.assertEqual("clip", meaning.explanation_model)
            self.assertIn(meaning.labels[0].label, {"beach", "ocean"})
            self.assertIn(("trip", 1), meaning.filename_terms)
            self.assertEqual("ok", metrics["cluster_meaning_status"])
            self.assertEqual(1, embeddings.embed_texts_calls)

    def test_cluster_meaning_service_uses_disk_cache_on_repeat(self):
        with TemporaryDirectory() as tmp:
            cache = ClusterMeaningCacheService(Path(tmp) / "meanings")
            service = ClusterMeaningService(cache)
            first_embeddings = FakeClusterMeaningEmbeddingService()
            clusters = {"clip::semantic::graph": {1: ["city_walk_001.jpg"]}}
            common = {
                "clusters_by_key": clusters,
                "all_image_paths": ["city_walk_001.jpg"],
                "snapshot_key": "snapshot",
                "path_fingerprints": {},
                "selected_models": ["clip"],
                "requested_model": "auto",
            }

            service.generate(embedding_service=first_embeddings, **common)
            second_embeddings = FakeClusterMeaningEmbeddingService()
            meanings, metrics = service.generate(embedding_service=second_embeddings, **common)

            self.assertEqual(0, second_embeddings.embed_paths_calls)
            self.assertEqual("cached", metrics["cluster_meaning_status"])
            self.assertEqual("city", meanings["clip::semantic::graph"][1].labels[0].label)

    def test_cluster_meaning_service_auto_prefers_openclip_when_selected(self):
        with TemporaryDirectory() as tmp:
            cache = ClusterMeaningCacheService(Path(tmp) / "meanings")
            service = ClusterMeaningService(cache)
            embeddings = FakeClusterMeaningEmbeddingService()
            clusters = {"openclip::semantic::graph": {2: ["city_walk_001.jpg"]}}

            meanings, metrics = service.generate(
                clusters_by_key=clusters,
                all_image_paths=["city_walk_001.jpg"],
                snapshot_key="snapshot",
                path_fingerprints={},
                embedding_service=embeddings,
                selected_models=["openclip"],
                requested_model="auto",
            )

            self.assertEqual("openclip", meanings["openclip::semantic::graph"][2].explanation_model)
            self.assertEqual("openclip", metrics["cluster_meaning_model"])

    def test_gallery_move_generates_unique_targets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_dir = root / "source"
            source_dir.mkdir()
            file_a = source_dir / "image.jpg"
            file_b = source_dir / "copy.jpg"
            file_a.write_bytes(b"a")
            file_b.write_bytes(b"b")
            target_dir = root / "target"
            action_service = GalleryActionService()
            first = action_service.move_to_directory([str(file_a)], str(target_dir))
            second = action_service.move_to_directory([str(file_b)], str(target_dir))
            self.assertEqual(1, len(first.changed_paths))
            self.assertEqual(1, len(second.changed_paths))
            self.assertTrue(Path(first.changed_paths[0][1]).exists())
            self.assertTrue(Path(second.changed_paths[0][1]).exists())

            # Best-effort cleanup on Windows where filesystem locks can be flaky.
            try:
                import shutil
                import time
                for _ in range(5):
                    try:
                        shutil.rmtree(str(target_dir))
                        break
                    except OSError:
                        time.sleep(0.05)
            except Exception:
                pass

    def test_gallery_copy_generates_unique_targets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_dir = root / "source"
            source_dir.mkdir()
            file_a = source_dir / "image.jpg"
            file_b = source_dir / "image_copy.jpg"
            file_a.write_bytes(b"a")
            file_b.write_bytes(b"b")
            target_dir = root / "target"
            action_service = GalleryActionService()
            first = action_service.copy_to_directory([str(file_a)], str(target_dir))
            second = action_service.copy_to_directory([str(file_b)], str(target_dir))
            self.assertEqual(1, len(first.changed_paths))
            self.assertEqual(1, len(second.changed_paths))
            self.assertTrue(Path(first.changed_paths[0][1]).exists())
            self.assertTrue(Path(second.changed_paths[0][1]).exists())

            # Best-effort cleanup on Windows where filesystem locks can be flaky.
            try:
                import shutil
                import time
                for _ in range(5):
                    try:
                        shutil.rmtree(str(target_dir))
                        break
                    except OSError:
                        time.sleep(0.05)
            except Exception:
                pass

    def test_gallery_file_operations_write_audit_and_cleanup_temp_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.jpg"
            source.write_bytes(b"image-bytes")
            target_dir = root / "target"
            audit_log = root / "logs" / "file_operations.jsonl"
            action_service = GalleryActionService(audit_log_path=audit_log, temp_dir=root / "cache" / "tmp" / "file_ops")

            result = action_service.copy_to_directory([str(source)], str(target_dir))

            self.assertEqual("copy", result.operation)
            self.assertFalse(result.failures)
            self.assertEqual(1, len(result.changed_paths))
            copied_path = Path(result.changed_paths[0][1])
            self.assertTrue(copied_path.exists())
            self.assertEqual(source.read_bytes(), copied_path.read_bytes())
            self.assertEqual([], list(target_dir.glob("*.ic_tmp*")))
            self.assertTrue(audit_log.exists())
            self.assertTrue(Path(result.journal_path).exists())
            audit = json.loads(audit_log.read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual(result.operation_id, audit["operation_id"])
            self.assertEqual("copy", audit["operation"])
            self.assertEqual(1, audit["requested_count"])
            self.assertEqual(0, audit["failure_count"])
            entries = action_service.read_audit_entries(limit=10)
            self.assertEqual("copy", entries[-1]["operation"])
            self.assertEqual("not_applicable", entries[-1]["recovery_status"])
            with sqlite3.connect(result.journal_path) as db:
                status, recovery = db.execute("select status, recovery_status from operation_files").fetchone()
            self.assertEqual("completed", status)
            self.assertEqual("not_applicable", recovery)

    def test_gallery_file_operation_audit_records_missing_sources(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit_log = root / "logs" / "file_operations.jsonl"
            action_service = GalleryActionService(audit_log_path=audit_log, temp_dir=root / "cache" / "tmp" / "file_ops")

            result = action_service.copy_to_directory([str(root / "missing.jpg")], str(root / "target"))

            self.assertEqual(1, len(result.failures))
            self.assertIn("source file does not exist", result.failures[0])
            self.assertTrue(Path(result.journal_path).exists())
            audit = json.loads(audit_log.read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual(1, audit["failure_count"])
            self.assertIn("missing.jpg", audit["failures"][0])
            entries = action_service.read_audit_entries(limit=10)
            self.assertEqual(1, entries[-1]["failure_count"])

    def test_gallery_mutation_stops_when_per_file_journal_intent_is_unavailable(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.jpg"
            source.write_bytes(b"original")
            service = GalleryActionService(
                audit_log_path=root / "logs" / "operations.jsonl",
                journal_path=root / "logs" / "operations.sqlite3",
                temp_dir=root / "tmp",
            )

            with patch.object(service, "_record_journal_file", return_value=None):
                result = service.move_to_directory([str(source)], str(root / "target"))

            self.assertTrue(source.exists())
            self.assertEqual(b"original", source.read_bytes())
            self.assertEqual([], result.changed_paths)
            self.assertEqual([], list((root / "target").glob("*")))

    def test_gallery_restart_reconciles_and_restores_committed_file_moves(self):
        class _ProcessExit(BaseException):
            pass

        for operation in ("move", "trash", "rename"):
            with self.subTest(operation=operation), TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "source.jpg"
                source.write_bytes(b"original")
                audit = root / "logs" / "operations.jsonl"
                journal = root / "logs" / "operations.sqlite3"
                service = GalleryActionService(audit_log_path=audit, journal_path=journal, temp_dir=root / "tmp")
                original_update = service._update_journal_file

                def _crash_after_move(file_entry_id, result, *, status, target_path="", error=""):
                    if status == "completed":
                        raise _ProcessExit(operation)
                    return original_update(
                        file_entry_id,
                        result,
                        status=status,
                        target_path=target_path,
                        error=error,
                    )

                with patch.object(service, "_update_journal_file", side_effect=_crash_after_move):
                    with self.assertRaises(_ProcessExit):
                        if operation == "move":
                            service.move_to_directory([str(source)], str(root / "destination"))
                        elif operation == "trash":
                            service.move_to_trash([str(source)])
                        else:
                            preview = service.preview_renames([str(source)], "renamed_{index}")
                            service.rename_files(preview)

                self.assertFalse(source.exists())
                restarted = GalleryActionService(audit_log_path=audit, journal_path=journal, temp_dir=root / "tmp")
                first = restarted.recover_incomplete_operations()
                second = restarted.recover_incomplete_operations()
                self.assertEqual(1, len(first["recovered_operations"]))
                self.assertEqual((), first["ambiguous_files"])
                self.assertEqual((), second["recovered_operations"])
                entry = restarted.read_audit_entries(limit=10)[-1]
                self.assertTrue(entry["completed"])
                self.assertEqual("restorable", entry["recovery_status"])
                changed_paths = [tuple(pair) for pair in entry["changed_paths"]]
                self.assertEqual(1, len(changed_paths))
                current = Path(changed_paths[0][1])
                self.assertEqual(b"original", current.read_bytes())

                restored = restarted.restore_changed_paths(changed_paths)
                self.assertFalse(restored.failures)
                self.assertEqual(b"original", source.read_bytes())
                self.assertFalse(current.exists())

    def test_gallery_interrupted_copy_is_reconciled_without_deleting_source(self):
        class _ProcessExit(BaseException):
            pass

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.jpg"
            source.write_bytes(b"original")
            audit = root / "logs" / "operations.jsonl"
            journal = root / "logs" / "operations.sqlite3"
            service = GalleryActionService(audit_log_path=audit, journal_path=journal, temp_dir=root / "tmp")
            original_update = service._update_journal_file

            def _crash_after_copy(file_entry_id, result, *, status, target_path="", error=""):
                if status == "completed":
                    raise _ProcessExit()
                return original_update(
                    file_entry_id,
                    result,
                    status=status,
                    target_path=target_path,
                    error=error,
                )

            with patch.object(service, "_update_journal_file", side_effect=_crash_after_copy):
                with self.assertRaises(_ProcessExit):
                    service.copy_to_directory([str(source)], str(root / "destination"))

            restarted = GalleryActionService(audit_log_path=audit, journal_path=journal, temp_dir=root / "tmp")
            report = restarted.recover_incomplete_operations()
            entry = restarted.read_audit_entries(limit=10)[-1]
            self.assertEqual(1, len(report["recovered_operations"]))
            self.assertTrue(source.exists())
            copied = Path(entry["changed_paths"][0][1])
            self.assertEqual(source.read_bytes(), copied.read_bytes())
            self.assertEqual("not_applicable", entry["recovery_status"])

    def test_exif_rewrite_publish_failure_preserves_original_and_cleans_staging(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "photo.jpg"
            Image.new("RGB", (32, 32), (100, 120, 140)).save(image_path)
            original = image_path.read_bytes()
            service = GalleryActionService(temp_dir=root / "tmp")

            with patch.object(gallery_actions_module.os, "replace", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    service.write_exif_comment(str(image_path), "new comment")

            self.assertEqual(original, image_path.read_bytes())
            self.assertEqual([], list(root.glob("*.ic_tmp*")))

    def test_exif_metadata_pair_writes_and_replaces_user_comment_key(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "photo.jpg"
            Image.new("RGB", (32, 32), (100, 120, 140)).save(image_path)
            action_service = GalleryActionService()
            action_service.write_exif_metadata_pair(str(image_path), "xyz", "test")
            action_service.write_exif_metadata_pair(str(image_path), "xyz", "updated")
            with Image.open(image_path) as image:
                comment = str(image.getexif().get(37510, ""))
            self.assertIn("xyz: updated", comment)
            self.assertNotIn("xyz: test", comment)

    def test_exif_metadata_pair_preserves_existing_plain_text_and_other_keys(self):
        service = GalleryActionService()
        merged = service.merge_comment_metadata("plain text\nalpha: one", "xyz", "test")
        self.assertIn("plain text", merged)
        self.assertIn("alpha: one", merged)
        self.assertIn("xyz: test", merged)

    def test_photo_edit_draft_is_reversible_and_does_not_rewrite_source(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "photo.jpg"
            Image.new("RGB", (32, 32), (100, 120, 140)).save(image_path)
            original = image_path.read_bytes()
            service = PhotoEditService()
            draft = PhotoEditDraft(
                title="Summer trip",
                description="At the lake",
                rating=5,
                tags=("family", "travel"),
                creator="Ada",
                custom_fields={"event": "holiday"},
            )

            sidecar = service.save_draft(image_path, draft)

            self.assertTrue(Path(sidecar).is_file())
            self.assertEqual(original, image_path.read_bytes())
            self.assertEqual(draft, service.load_draft(image_path))

            class _TagService:
                def load_tags_for_paths(self, paths, import_missing_exif=False):
                    _ = import_missing_exif
                    return {str(path): ("family",) for path in paths}

            MetadataSidecarService(tag_service=_TagService()).export_sidecars([str(image_path)])
            self.assertEqual(draft, service.load_draft(image_path))

    def test_photo_edit_sidecar_preserves_prior_or_malformed_data_on_write_failure(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "photo.jpg"
            image_path.write_bytes(b"source-photo")
            sidecar = root / "photo.jpg.clusterlens.json"
            service = PhotoEditService()
            draft = PhotoEditDraft(title="New title")

            sidecar.write_text('{"version": 2, "keep": true}', encoding="utf-8")
            before = sidecar.read_bytes()
            with patch.object(photo_metadata_module, "atomic_write_text", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    service.save_draft(image_path, draft)
            self.assertEqual(before, sidecar.read_bytes())
            self.assertEqual(b"source-photo", image_path.read_bytes())

            sidecar.write_text("{malformed", encoding="utf-8")
            malformed = sidecar.read_bytes()
            with self.assertRaisesRegex(ValueError, "not overwritten"):
                service.save_draft(image_path, draft)
            self.assertEqual(malformed, sidecar.read_bytes())

    def test_photo_metadata_reads_standard_exif_date_and_time_fields(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "dated-photo.jpg"
            exif = Image.Exif()
            exif[306] = "2024:05:07 08:00:00"  # DateTime
            exif[36867] = "2024:05:06 12:34:56"  # DateTimeOriginal
            exif[36868] = "2024:05:06 12:35:00"  # DateTimeDigitized
            exif[36881] = "+05:30"  # OffsetTimeOriginal
            Image.new("RGB", (32, 32), (100, 120, 140)).save(image_path, exif=exif)

            metadata = PhotoMetadataService().get_metadata(str(image_path), include_hashes=False)

            self.assertEqual("2024:05:07 08:00:00", metadata.exif["DateTime"])
            self.assertEqual("2024:05:06 12:34:56", metadata.exif["DateTimeOriginal"])
            self.assertEqual("2024:05:06 12:35:00", metadata.exif["DateTimeDigitized"])
            self.assertEqual("+05:30", metadata.exif["OffsetTimeOriginal"])

    def test_exif_draft_embeds_supported_fields_and_preserves_custom_comment_data(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "photo.jpg"
            Image.new("RGB", (32, 32), (100, 120, 140)).save(image_path)
            service = GalleryActionService(
                audit_log_path=root / "logs" / "operations.jsonl",
                journal_path=root / "logs" / "operations.sqlite3",
                temp_dir=root / "tmp",
            )

            result = service.write_exif_drafts(
                [str(image_path)],
                PhotoEditDraft(
                    title="Lake",
                    description="Sunset",
                    creator="Ada",
                    captured_at="2026-09-16T14:30:00",
                    tags=("travel",),
                    custom_fields={"event": "holiday"},
                ).as_payload(),
            )

            self.assertFalse(result.failures)
            self.assertEqual([str(image_path)], result.affected_paths)
            with Image.open(image_path) as image:
                exif = image.getexif()
                self.assertEqual("Sunset", exif.get(270))
                self.assertEqual("Ada", exif.get(315))
                self.assertEqual("2026:09:16 14:30:00", exif.get(36867))
                self.assertIn("ic_event: holiday", str(exif.get(37510, "")))

    def test_image_tags_add_remove_and_match_case_insensitively(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_a = root / "a.jpg"
            image_b = root / "b.jpg"
            for image_path in [image_a, image_b]:
                Image.new("RGB", (32, 32), (100, 120, 140)).save(image_path)
            service = ImageTagService(db_path=root / "image_tags.sqlite3")
            service.apply_tag_edit([str(image_a)], add_tags=["Selfie", "Family"], mirror_to_exif=False)
            service.apply_tag_edit([str(image_b)], add_tags=["selfie", "Group", "GROUP"], mirror_to_exif=False)
            service.apply_tag_edit([str(image_a)], remove_tags=["family"], mirror_to_exif=False)
            tags_by_path = service.load_tags_for_paths([str(image_a), str(image_b)])
            self.assertEqual(("Selfie",), tags_by_path[str(image_a)])
            self.assertEqual(("Group", "selfie"), tags_by_path[str(image_b)])
            any_matches = service.select_paths_by_tags([str(image_a), str(image_b)], ["SELFIE"], "Any")
            self.assertEqual([str(image_a), str(image_b)], any_matches)
            all_matches = service.select_paths_by_tags([str(image_a), str(image_b)], ["selfie", "group"], "All")
            self.assertEqual([str(image_b)], all_matches)

    def test_image_tags_preserves_a_corrupt_database_and_starts_empty(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "tags.sqlite3"
            db_path.write_bytes(b"not a sqlite database")

            service = ImageTagService(db_path=db_path)

            backups = list(root.glob("tags.sqlite3.corrupt-*"))
            self.assertEqual(1, len(backups))
            self.assertEqual(b"not a sqlite database", backups[0].read_bytes())
            self.assertTrue(db_path.read_bytes().startswith(b"SQLite format 3\x00"))
            self.assertEqual({}, service.load_tags_for_paths([]))

    def test_image_tags_exif_roundtrip_preserves_other_comment_keys(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "photo.jpg"
            Image.new("RGB", (32, 32), (100, 120, 140)).save(image_path)
            action_service = GalleryActionService()
            action_service.write_exif_metadata_pair(str(image_path), "xyz", "one")
            service = ImageTagService(db_path=Path(tmp) / "tags.sqlite3")
            result = service.apply_tag_edit([str(image_path)], add_tags=["family", "selfie"], mirror_to_exif=True)
            self.assertFalse(result.failures)
            payload = action_service.read_exif_metadata_value(str(image_path), "ic_tags")
            self.assertEqual('["family", "selfie"]', payload)
            comment = action_service.read_exif_metadata_value(str(image_path), "xyz")
            self.assertEqual("one", comment)
            self.assertEqual(("family", "selfie"), service.load_tags_for_paths([str(image_path)])[str(image_path)])

    def test_image_tags_lazy_import_uses_exif_then_prefers_db(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "photo.jpg"
            Image.new("RGB", (32, 32), (100, 120, 140)).save(image_path)
            action_service = GalleryActionService()
            action_service.write_exif_metadata_pair(str(image_path), "ic_tags", '["travel", "portrait"]')
            service = ImageTagService(db_path=Path(tmp) / "tags.sqlite3")
            self.assertEqual(("portrait", "travel"), service.load_tags_for_paths([str(image_path)])[str(image_path)])
            service.apply_tag_edit(
                [str(image_path)],
                add_tags=["db_only"],
                remove_tags=["travel"],
                mirror_to_exif=False,
            )
            self.assertEqual(("db_only", "portrait"), service.load_tags_for_paths([str(image_path)])[str(image_path)])

    def test_image_tags_prune_stale_records_when_file_changes(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "photo.jpg"
            Image.new("RGB", (32, 32), (100, 120, 140)).save(image_path)
            service = ImageTagService(db_path=Path(tmp) / "tags.sqlite3")
            service.apply_tag_edit([str(image_path)], add_tags=["family"], mirror_to_exif=False)
            Image.new("RGB", (48, 48), (10, 20, 30)).save(image_path)
            self.assertEqual((), service.load_tags_for_paths([str(image_path)])[str(image_path)])

    def test_image_tags_skip_unreadable_images_during_exif_import(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid_image = root / "valid.jpg"
            broken_image = root / "broken.jpg"
            Image.new("RGB", (32, 32), (100, 120, 140)).save(valid_image)
            broken_image.write_text("not an image", encoding="utf-8")
            action_service = GalleryActionService()
            action_service.write_exif_metadata_pair(str(valid_image), "ic_tags", '["family"]')
            service = ImageTagService(db_path=root / "tags.sqlite3", action_service=action_service)

            tags_by_path = service.load_tags_for_paths([str(valid_image), str(broken_image)])

            self.assertEqual(("family",), tags_by_path[str(valid_image)])
            self.assertEqual((), tags_by_path[str(broken_image)])
            self.assertEqual([str(valid_image)], service.select_paths_by_tags([str(valid_image), str(broken_image)], ["family"], "Any"))

    def test_image_tags_move_and_copy_helpers_preserve_tags(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_source = root / "source.jpg"
            image_copy = root / "copy.jpg"
            image_moved = root / "moved.jpg"
            Image.new("RGB", (32, 32), (100, 120, 140)).save(image_source)
            service = ImageTagService(db_path=root / "tags.sqlite3")
            service.apply_tag_edit([str(image_source)], add_tags=["family", "priority"], mirror_to_exif=False)
            shutil.copy2(str(image_source), str(image_copy))
            service.clone_tags_for_copies([(str(image_source), str(image_copy))])
            shutil.move(str(image_source), str(image_moved))
            service.sync_moved_paths([(str(image_source), str(image_moved))])
            self.assertEqual(("family", "priority"), service.load_tags_for_paths([str(image_copy)])[str(image_copy)])
            tags_by_path = service.load_tags_for_paths([str(image_source), str(image_moved)])
            self.assertEqual((), tags_by_path[str(image_source)])
            self.assertEqual(("family", "priority"), tags_by_path[str(image_moved)])

    def test_image_tags_summarize_cluster_counts_images_per_tag(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_a = root / "a.jpg"
            image_b = root / "b.jpg"
            image_c = root / "c.jpg"
            for image_path in [image_a, image_b, image_c]:
                Image.new("RGB", (32, 32), (100, 120, 140)).save(image_path)
            service = ImageTagService(db_path=root / "tags.sqlite3")
            service.apply_tag_edit([str(image_a)], add_tags=["selfie", "family"], mirror_to_exif=False)
            service.apply_tag_edit([str(image_b)], add_tags=["selfie"], mirror_to_exif=False)
            summary = service.summarize_paths([str(image_a), str(image_b), str(image_c)])
            self.assertEqual(2, summary.tagged_image_count)
            self.assertEqual(2, summary.unique_tag_count)
            self.assertEqual((("selfie", 2), ("family", 1)), summary.top_tags)

    def test_image_tags_inventory_rename_merge_and_delete(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_a = root / "a.jpg"
            image_b = root / "b.jpg"
            Image.new("RGB", (32, 32), (100, 120, 140)).save(image_a)
            Image.new("RGB", (32, 32), (80, 90, 100)).save(image_b)
            service = ImageTagService(db_path=root / "tags.sqlite3")
            service.apply_tag_edit([str(image_a)], add_tags=["Beach"], mirror_to_exif=False)
            service.apply_tag_edit([str(image_b)], add_tags=["Ocean"], mirror_to_exif=False)

            inventory = service.list_tag_inventory()
            self.assertEqual(["Beach", "Ocean"], [item.display_tag for item in inventory])

            self.assertEqual(1, service.rename_tag("Beach", "Ocean"))
            tags_by_path = service.load_tags_for_paths([str(image_a), str(image_b)], import_missing_exif=False)
            self.assertEqual(("Ocean",), tags_by_path[str(image_a)])
            self.assertEqual(("Ocean",), tags_by_path[str(image_b)])
            inventory = service.list_tag_inventory()
            self.assertEqual([("Ocean", 2)], [(item.display_tag, item.image_count) for item in inventory])

            self.assertEqual(2, service.delete_tag("Ocean"))
            self.assertEqual([], service.list_tag_inventory())

    def test_image_tag_query_pages_are_scoped_ordered_and_media_free(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "first"
            second = root / "second"
            first.mkdir()
            second.mkdir()
            image_a = first / "a.jpg"
            image_b = first / "b.jpg"
            image_c = second / "c.jpg"
            for image_path in (image_a, image_b, image_c):
                Image.new("RGB", (24, 24), (10, 20, 30)).save(image_path)
            service = ImageTagService(db_path=root / "tags.sqlite3")
            service.apply_tag_edit([str(image_a), str(image_b)], add_tags=["Beach"], mirror_to_exif=False)
            service.apply_tag_edit([str(image_a)], add_tags=["Percent%Tag"], mirror_to_exif=False)
            service.apply_tag_edit([str(image_c)], add_tags=["City"], mirror_to_exif=False)

            page = service.query_tag_inventory(scope_path=first, limit=1, offset=0)
            self.assertEqual(2, page.total_count)
            self.assertEqual(["Beach"], [item.display_tag for item in page.items])
            self.assertEqual((('user', 2),), page.items[0].sources)
            second_page = service.query_tag_inventory(scope_path=first, limit=1, offset=1)
            self.assertEqual(["Percent%Tag"], [item.display_tag for item in second_page.items])
            followup_page = service.query_tag_inventory(scope_path=first, limit=1, offset=1, include_total=False)
            self.assertIsNone(followup_page.total_count)
            self.assertEqual(["Percent%Tag"], [item.display_tag for item in followup_page.items])
            self.assertEqual(
                ["Percent%Tag"],
                [item.display_tag for item in service.query_tag_inventory(query="%", scope_path=first).items],
            )
            paths = service.query_tagged_paths("beach", scope_path=first, limit=1)
            self.assertEqual(2, paths.total_count)
            self.assertEqual((str(image_a),), paths.paths)
            self.assertIsNone(service.query_tagged_paths("beach", scope_path=first, limit=1, offset=1, include_total=False).total_count)
            self.assertEqual((), service.query_tagged_paths("beach", scope_path=second).paths)

    def test_metadata_sidecar_round_trip_preserves_source_images_by_default(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "photo.jpg"
            Image.new("RGB", (32, 32), (10, 20, 30)).save(image_path)
            image_key = str(image_path)
            source_tags = ImageTagService(db_path=root / "source_tags.sqlite3")
            source_tags.apply_tag_edit([image_key], add_tags=["family", "favorite"], mirror_to_exif=False)
            before_bytes = image_path.read_bytes()
            before_mtime = image_path.stat().st_mtime_ns
            sidecar_dir = root / "sidecars"

            service = MetadataSidecarService(tag_service=source_tags)
            written = service.export_sidecars(
                [image_key],
                output_dir=sidecar_dir,
                ratings={image_key: 5},
                captions={image_key: "At the beach"},
                people={image_key: [{"person_name": "Alice", "face_index": 0}]},
                profile_refs={image_key: [{"person_name": "Alice", "profile_id": "Alice"}]},
            )

            sidecar_path = Path(written[image_key])
            payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
            self.assertEqual(1, payload["version"])
            self.assertEqual(image_key, payload["image_path"])
            self.assertEqual(["family", "favorite"], payload["tags"])
            self.assertEqual(5, payload["rating"])
            self.assertEqual("At the beach", payload["caption"])
            self.assertEqual([{"person_name": "Alice", "face_index": 0}], payload["people_labels"])
            self.assertEqual([{"person_name": "Alice", "profile_id": "Alice"}], payload["profile_refs"])

            imported_tags = ImageTagService(db_path=root / "imported_tags.sqlite3")
            imported = MetadataSidecarService(tag_service=imported_tags).import_sidecars([str(sidecar_path)])

            self.assertEqual(["family", "favorite"], imported[image_key]["tags"])
            self.assertEqual(5, imported[image_key]["rating"])
            self.assertEqual("At the beach", imported[image_key]["caption"])
            self.assertEqual(
                ("family", "favorite"),
                imported_tags.load_tags_for_paths([image_key], import_missing_exif=False)[image_key],
            )
            self.assertEqual(before_bytes, image_path.read_bytes())
            self.assertEqual(before_mtime, image_path.stat().st_mtime_ns)

    def test_performance_dashboard_snapshot_normalizes_job_and_pipeline_metrics(self):
        service = PerformanceDashboardService()
        snapshot = service.snapshot(
            {
                "model_load_time_s": 0.42,
                "cache_hits": 7,
                "cache_misses": 3,
                "skipped_unchanged": 11,
                "detector_calls": 5,
                "embedder_calls": 4,
                "ann_state": "stale",
            },
            jobs=[
                {"label": "Indexing faces", "status": "running"},
                {"label": "Searching images", "status": "cancelling"},
            ],
        )

        self.assertEqual("loaded", snapshot.model_load_state)
        self.assertEqual(7, snapshot.cache_hits)
        self.assertEqual(3, snapshot.cache_misses)
        self.assertEqual(11, snapshot.skipped_unchanged)
        self.assertEqual(5, snapshot.detector_calls)
        self.assertEqual(4, snapshot.embedder_calls)
        self.assertEqual("stale", snapshot.ann_state)
        self.assertEqual("cancelling", snapshot.cancellation_status)
        self.assertEqual(("Indexing faces", "Searching images"), snapshot.active_job_labels)
        self.assertIn("Cache: 7 hit/3 miss", snapshot.to_text())
        self.assertIn("ANN: stale", snapshot.to_text())

    def test_embedding_index_snapshot_changes_when_file_changes(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "image.jpg"
            image_path.write_bytes(b"123")
            first_key = EmbeddingIndexService.build_snapshot_key([str(image_path)])
            image_path.write_bytes(b"123456")
            second_key = EmbeddingIndexService.build_snapshot_key([str(image_path)])
            self.assertNotEqual(first_key, second_key)

    def test_embedding_index_reuses_existing_artifacts_for_same_snapshot(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = Path(tmp) / "image.jpg"
            image_path.write_bytes(b"123")
            index = EmbeddingIndexService()
            index.index_dir = root / "embedding_indexes"
            index.index_dir.mkdir(parents=True)
            snapshot = EmbeddingIndexService.build_snapshot_key([str(image_path)])
            embeddings = [(str(image_path), np.asarray([0.1, 0.2], dtype=np.float32))]
            _paths, reused = index.ensure_index(snapshot, "clip", embeddings)
            self.assertFalse(reused)
            _paths, reused = index.ensure_index(snapshot, "clip", embeddings)
            self.assertTrue(reused)

    def test_embedding_index_invalidates_by_model_revision_and_repairs_corruption(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "image.jpg"
            image_path.write_bytes(b"123")
            index = EmbeddingIndexService()
            index.index_dir = root / "embedding_indexes"
            index.index_dir.mkdir(parents=True)
            snapshot = EmbeddingIndexService.build_snapshot_key([str(image_path)])
            embeddings = [(str(image_path), np.asarray([0.1, 0.2], dtype=np.float32))]

            revision_one_paths, reused = index.ensure_index(
                snapshot,
                "clip",
                embeddings,
                embedding_signature="clip:revision-one",
            )
            self.assertFalse(reused)
            _same_paths, reused = index.ensure_index(
                snapshot, "clip", embeddings, embedding_signature="clip:revision-one"
            )
            self.assertTrue(reused)
            revision_two_paths, reused = index.ensure_index(
                snapshot, "clip", embeddings, embedding_signature="clip:revision-two"
            )
            self.assertFalse(reused)
            self.assertNotEqual(revision_one_paths["vector_path"], revision_two_paths["vector_path"])
            Path(revision_one_paths["path_map_path"]).write_text("{broken", encoding="utf-8")
            _repaired_paths, reused = index.ensure_index(
                snapshot, "clip", embeddings, embedding_signature="clip:revision-one"
            )
            self.assertFalse(reused)
            self.assertEqual([str(image_path)], json.loads(Path(revision_one_paths["path_map_path"]).read_text(encoding="utf-8")))
            with Path(revision_one_paths["vector_path"]).open("wb") as handle:
                np.save(handle, np.asarray([[0.1, 0.2, 0.3]], dtype=np.float32), allow_pickle=False)
            _dimension_repaired_paths, reused = index.ensure_index(
                snapshot, "clip", embeddings, embedding_signature="clip:revision-one"
            )
            self.assertFalse(reused)
            repaired = np.load(revision_one_paths["vector_path"], allow_pickle=False)
            self.assertEqual((1, 2), repaired.shape)

    def test_embedding_index_rejects_interrupted_generation_until_commit_manifest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "image.jpg"
            image_path.write_bytes(b"123")
            index = EmbeddingIndexService()
            index.index_dir = root / "embedding_indexes"
            index.index_dir.mkdir(parents=True)
            snapshot = EmbeddingIndexService.build_snapshot_key([str(image_path)])
            original = [(str(image_path), np.asarray([0.1, 0.2], dtype=np.float32))]
            replacement = [(str(image_path), np.asarray([0.8, 0.9], dtype=np.float32))]
            paths, reused = index.ensure_index(snapshot, "clip", original)
            self.assertFalse(reused)
            original_atomic_write = embedding_index_module.atomic_write_text

            def _fail_manifest(path, payload, **kwargs):
                if Path(path).name.endswith(".manifest.json"):
                    raise OSError("disk full at commit manifest")
                return original_atomic_write(path, payload, **kwargs)

            with patch.object(embedding_index_module, "atomic_write_text", side_effect=_fail_manifest):
                with self.assertRaisesRegex(OSError, "commit manifest"):
                    index.save_index(snapshot, "clip", replacement)
            self.assertFalse(Path(paths["manifest_path"]).exists())

            repaired, reused = index.ensure_index(snapshot, "clip", replacement)
            self.assertFalse(reused)
            _same, reused = index.ensure_index(snapshot, "clip", replacement)
            self.assertTrue(reused)
            matrix = np.load(repaired["vector_path"], allow_pickle=False)
            np.testing.assert_allclose(matrix, np.asarray([[0.8, 0.9]], dtype=np.float32))

    def test_result_cache_roundtrip(self):
        with TemporaryDirectory() as tmp:
            service = ResultCacheService()
            service.cache_dir = Path(tmp)
            result_key = service.build_result_key(
                snapshot_key="abc",
                embedding_model="clip",
                similarity_mode="semantic",
                clustering_backend="cosine-kmeans",
                num_clusters=3,
                outlier_policy="assign",
                use_onnx=False,
            )
            clusters = {0: ["a.jpg"], 1: ["b.jpg"]}
            metrics = {"cluster_quality_score": 0.5}
            service.save(result_key, clusters, metrics)
            loaded = service.load(result_key)
            self.assertIsNotNone(loaded)
            loaded_clusters, loaded_metrics = loaded
            self.assertEqual(clusters, loaded_clusters)
            self.assertEqual(metrics["cluster_quality_score"], loaded_metrics["cluster_quality_score"])

            (service.cache_dir / f"{result_key}.json").write_text("{truncated", encoding="utf-8")
            self.assertIsNone(service.load(result_key))

            (service.cache_dir / f"{result_key}.json").write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "clusters": {"0": "not-a-path-list"},
                        "metrics": {},
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNone(service.load(result_key))

    def test_result_cache_key_includes_similarity_space_version(self):
        service = ResultCacheService()
        common = {
            "snapshot_key": "abc",
            "embedding_model": "clip",
            "similarity_mode": "semantic",
            "clustering_backend": "cosine-kmeans",
            "num_clusters": 3,
            "outlier_policy": "assign",
            "use_onnx": False,
        }
        current_key = service.build_result_key(**common)
        old_key = service.build_result_key(**common, similarity_space_version="old-semantic-cosine")
        revised_key = service.build_result_key(**common, embedding_signature="clip:revision-two")
        gpu_key = service.build_result_key(**common, compute_signature="vector-compute-v1:cuda")
        tuned_key = service.build_result_key(
            **common,
            backend_options={"n_init": 5, "max_iter": 120, "seed": 42},
        )
        self.assertNotEqual(current_key, old_key)
        self.assertNotEqual(current_key, revised_key)
        self.assertNotEqual(current_key, gpu_key)
        self.assertNotEqual(current_key, tuned_key)

    def test_cache_maintenance_clears_only_rebuildable_targets_and_recreates_directories(self):
        with TemporaryDirectory() as tmp:
            cache_root = Path(tmp) / "cache"
            cache_root.mkdir(parents=True, exist_ok=True)
            thumbnails_dir = cache_root / "thumbnails"
            targets = {
                "embeddings.sqlite3": cache_root / "embeddings.sqlite3",
                "cluster_results/": cache_root / "cluster_results",
                "cluster_meanings/": cache_root / "cluster_meanings",
                "embedding_indexes/": cache_root / "embedding_indexes",
                "thumbnails/": thumbnails_dir,
                "onnx_models/": cache_root / "onnx_models",
                "tmp/": cache_root / "tmp",
            }
            excluded_files = [
                cache_root / "image_tags.sqlite3",
                cache_root / "face_search_index.db",
                cache_root / "face_search_session.db",
                cache_root / "global_image_search.db",
                cache_root / "global_image_search_session.db",
                cache_root / "perceptual_hashes.db",
                cache_root / "perceptual_hashes_session.db",
            ]
            excluded_dirs = [cache_root / "face_model_assets", cache_root / "huggingface", cache_root / "torch"]
            for name, path in targets.items():
                if name.endswith("/"):
                    path.mkdir(parents=True, exist_ok=True)
                    (path / "payload.bin").write_bytes(b"1234")
                else:
                    path.write_bytes(b"1234")
            for path in excluded_files:
                path.write_bytes(b"keep")
            for path in excluded_dirs:
                path.mkdir(parents=True, exist_ok=True)
                (path / "keep.bin").write_bytes(b"keep")

            settings = SimpleNamespace(
                cache_dir=cache_root,
                embedding_cache_db=cache_root / "embeddings.sqlite3",
                thumbnail_cache_dir=thumbnails_dir,
            )
            service = CacheMaintenanceService(settings=settings)
            summary = service.describe_rebuildable_caches()
            self.assertGreater(summary.total_bytes, 0)

            cleared, failures = service.clear_rebuildable_disk_targets()

            self.assertEqual(set(targets.keys()), set(cleared))
            self.assertEqual((), failures)
            self.assertFalse((cache_root / "embeddings.sqlite3").exists())
            for directory_name in ("cluster_results/", "cluster_meanings/", "embedding_indexes/", "thumbnails/", "onnx_models/", "tmp/"):
                path = targets[directory_name]
                self.assertTrue(path.exists())
                self.assertEqual([], list(path.iterdir()))
            for path in excluded_files:
                self.assertTrue(path.exists())
            for path in excluded_dirs:
                self.assertTrue((path / "keep.bin").exists())

    def test_large_cache_directory_clear_recovers_every_atomic_detach_boundary(self):
        class _ProcessExit(BaseException):
            pass

        for boundary, source_exists in (
            ("before_detach", True),
            ("after_detach", False),
            ("after_recreate", True),
        ):
            with self.subTest(boundary=boundary), TemporaryDirectory() as tmp:
                cache_root = Path(tmp) / "cache"
                target = cache_root / "cluster_results"
                target.mkdir(parents=True)
                (target / "payload.bin").write_bytes(b"derived")
                settings = SimpleNamespace(
                    cache_dir=cache_root,
                    embedding_cache_db=cache_root / "embeddings.sqlite3",
                    thumbnail_cache_dir=cache_root / "thumbnails",
                )
                service = CacheMaintenanceService(settings=settings)
                excluded = set(service.rebuildable_targets()) - {"cluster_results/"}

                def _exit_at_checkpoint(name: str, _source: Path, _staging: Path) -> None:
                    if name == boundary:
                        raise _ProcessExit(name)

                service._cache_directory_clear_checkpoint = _exit_at_checkpoint  # type: ignore[method-assign]
                with self.assertRaises(_ProcessExit):
                    service.clear_rebuildable_disk_targets(exclude=excluded)

                staging = service._cache_clear_staging_path(target)
                self.assertEqual(source_exists, target.exists())
                self.assertEqual(boundary != "before_detach", staging.exists())
                if boundary == "before_detach":
                    self.assertEqual(b"derived", (target / "payload.bin").read_bytes())
                    continue

                recovered = CacheMaintenanceService(settings=settings)
                self.assertEqual(("cluster_results/",), recovered.pending_rebuildable_cleanup_targets())
                cleared, failures = recovered.clear_rebuildable_disk_targets(exclude=excluded)
                self.assertEqual(("cluster_results/",), cleared)
                self.assertEqual((), failures)
                self.assertTrue(target.is_dir())
                self.assertEqual([], list(target.iterdir()))
                self.assertFalse(staging.exists())
                self.assertEqual((), recovered.pending_rebuildable_cleanup_targets())

    def test_large_cache_directory_cancel_and_delete_failure_report_retry_state(self):
        for failure_kind in ("cancel", "permission"):
            with self.subTest(failure_kind=failure_kind), TemporaryDirectory() as tmp:
                cache_root = Path(tmp) / "cache"
                target = cache_root / "cluster_results"
                target.mkdir(parents=True)
                for index in range(8):
                    (target / f"payload-{index}.bin").write_bytes(b"derived")
                settings = SimpleNamespace(
                    cache_dir=cache_root,
                    embedding_cache_db=cache_root / "embeddings.sqlite3",
                    thumbnail_cache_dir=cache_root / "thumbnails",
                )
                service = CacheMaintenanceService(settings=settings)
                excluded = set(service.rebuildable_targets()) - {"cluster_results/"}
                detached = False

                def _checkpoint(name: str, _source: Path, _staging: Path) -> None:
                    nonlocal detached
                    if name == "after_recreate":
                        detached = True

                service._cache_directory_clear_checkpoint = _checkpoint  # type: ignore[method-assign]
                if failure_kind == "cancel":
                    cancel_check = lambda: detached
                    patcher = patch.object(service, "_remove_target", wraps=service._remove_target)
                else:
                    cancel_check = None
                    original_remove = service._remove_target

                    def _deny_staging(path: Path, *, cancel_check=None):
                        if path == service._cache_clear_staging_path(target):
                            raise PermissionError("locked staging fixture")
                        return original_remove(path, cancel_check=cancel_check)

                    patcher = patch.object(service, "_remove_target", side_effect=_deny_staging)

                with patcher:
                    cleared, failures = service.clear_rebuildable_disk_targets(
                        exclude=excluded,
                        cancel_check=cancel_check,
                    )

                self.assertEqual(("cluster_results/",), cleared)
                self.assertTrue(failures)
                self.assertEqual(("cluster_results/",), service.pending_rebuildable_cleanup_targets())
                self.assertTrue(target.is_dir())
                self.assertEqual([], list(target.iterdir()))

                retry_service = CacheMaintenanceService(settings=settings)
                retry_cleared, retry_failures = retry_service.clear_rebuildable_disk_targets(exclude=excluded)
                self.assertEqual(("cluster_results/",), retry_cleared)
                self.assertEqual((), retry_failures)
                self.assertEqual((), retry_service.pending_rebuildable_cleanup_targets())

    def test_large_cache_directory_clear_refuses_an_unsafe_staging_symlink(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_root = root / "cache"
            target = cache_root / "cluster_results"
            outside = root / "outside"
            target.mkdir(parents=True)
            outside.mkdir()
            (target / "payload.bin").write_bytes(b"derived")
            (outside / "keep.bin").write_bytes(b"unrelated")
            settings = SimpleNamespace(
                cache_dir=cache_root,
                embedding_cache_db=cache_root / "embeddings.sqlite3",
                thumbnail_cache_dir=cache_root / "thumbnails",
            )
            service = CacheMaintenanceService(settings=settings)
            service._cache_clear_staging_path(target).symlink_to(outside, target_is_directory=True)
            excluded = set(service.rebuildable_targets()) - {"cluster_results/"}

            cleared, failures = service.clear_rebuildable_disk_targets(exclude=excluded)

            self.assertEqual((), cleared)
            self.assertTrue(any("unsafe pending cache cleanup path" in failure for failure in failures))
            self.assertEqual(b"derived", (target / "payload.bin").read_bytes())
            self.assertEqual(b"unrelated", (outside / "keep.bin").read_bytes())

    def test_sqlite_cache_clear_is_coherent_across_cancel_and_process_exit_boundaries(self):
        class _ProcessExit(BaseException):
            pass

        for boundary, main_exists in (("before_remove_main", True), ("after_remove_main", False)):
            with self.subTest(boundary=boundary), TemporaryDirectory() as tmp:
                root = Path(tmp)
                database = root / "embeddings.sqlite3"
                connection = sqlite3.connect(database)
                connection.execute("PRAGMA journal_mode=WAL;")
                connection.execute("CREATE TABLE cached(value TEXT)")
                connection.execute("INSERT INTO cached(value) VALUES ('ready')")
                connection.commit()
                connection.close()
                settings = SimpleNamespace(cache_dir=root, base_dir=root)
                service = CacheMaintenanceService(settings=settings)

                def _exit_at_checkpoint(name: str, _database: Path) -> None:
                    if name == boundary:
                        raise _ProcessExit(name)

                service._sqlite_cache_clear_checkpoint = _exit_at_checkpoint  # type: ignore[method-assign]
                with self.assertRaises(_ProcessExit):
                    service.clear_sqlite_cache_bundle(database)

                self.assertEqual(main_exists, database.exists())
                if main_exists:
                    reopened = sqlite3.connect(database)
                    try:
                        self.assertEqual("ready", reopened.execute("SELECT value FROM cached").fetchone()[0])
                    finally:
                        reopened.close()
                self.assertFalse(database.with_name(database.name + "-wal").exists())
                self.assertFalse(database.with_name(database.name + "-shm").exists())

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            database = root / "embeddings.sqlite3"
            connection = sqlite3.connect(database)
            connection.execute("CREATE TABLE cached(value TEXT)")
            connection.execute("INSERT INTO cached(value) VALUES ('ready')")
            connection.commit()
            connection.close()
            service = CacheMaintenanceService(settings=SimpleNamespace(cache_dir=root, base_dir=root))
            checks = 0

            def _cancel_before_main() -> bool:
                nonlocal checks
                checks += 1
                return checks >= 4

            with self.assertRaises(Cancelled):
                service.clear_sqlite_cache_bundle(database, cancel_check=_cancel_before_main)
            reopened = sqlite3.connect(database)
            try:
                self.assertEqual("ready", reopened.execute("SELECT value FROM cached").fetchone()[0])
            finally:
                reopened.close()

    def test_sqlite_cache_clear_permission_failure_preserves_the_main_database(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            database = root / "embeddings.sqlite3"
            connection = sqlite3.connect(database)
            connection.execute("CREATE TABLE cached(value TEXT)")
            connection.execute("INSERT INTO cached(value) VALUES ('ready')")
            connection.commit()
            connection.close()
            service = CacheMaintenanceService(settings=SimpleNamespace(cache_dir=root, base_dir=root))
            original_unlink = Path.unlink

            def _deny_main(path: Path, *args, **kwargs):
                if path == database:
                    raise PermissionError("read-only fixture")
                return original_unlink(path, *args, **kwargs)

            with patch.object(Path, "unlink", _deny_main):
                removed, failures = service.clear_sqlite_cache_bundle(database)

            self.assertFalse(removed)
            self.assertTrue(database.exists())
            self.assertTrue(any("read-only fixture" in failure for failure in failures))
            reopened = sqlite3.connect(database)
            try:
                self.assertEqual("ready", reopened.execute("SELECT value FROM cached").fetchone()[0])
            finally:
                reopened.close()

    def test_cache_maintenance_reports_runtime_temp_files_separately(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_root = root / "cache"
            tmp_dir = cache_root / "tmp"
            tmp_dir.mkdir(parents=True)
            (tmp_dir / "leftover.tmp").write_bytes(b"temp")
            (cache_root / "embeddings.sqlite3").write_bytes(b"embed")
            tag_db = cache_root / "image_tags.sqlite3"
            tag_db.write_bytes(b"tags")
            runtime_layout = SimpleNamespace(
                root=root,
                logs_dir=root / "logs",
                crash_dir=root / "crash",
                benchmarks_dir=root / "benchmarks",
                support_dir=root / "support",
                model_assets_dir=root / "model_assets",
            )
            for path in (
                runtime_layout.logs_dir,
                runtime_layout.crash_dir,
                runtime_layout.benchmarks_dir,
                runtime_layout.support_dir,
                runtime_layout.model_assets_dir,
            ):
                path.mkdir(parents=True, exist_ok=True)
            settings = SimpleNamespace(
                cache_dir=cache_root,
                embedding_cache_db=cache_root / "embeddings.sqlite3",
                thumbnail_cache_dir=cache_root / "thumbnails",
                image_tags_db=tag_db,
            )

            summary = CacheMaintenanceService(settings=settings).describe_runtime_storage(runtime_layout)

            self.assertEqual(4, summary.target_bytes["runtime_temp_files"])
            self.assertEqual(4, summary.target_bytes["tag_database"])
            self.assertGreaterEqual(summary.target_bytes["rebuildable_caches"], 5)

    def test_cache_maintenance_can_clear_only_runtime_temp_files(self):
        with TemporaryDirectory() as tmp:
            cache_root = Path(tmp) / "cache"
            tmp_dir = cache_root / "tmp"
            thumbnails_dir = cache_root / "thumbnails"
            partial_dir = cache_root / "huggingface" / "hub" / "models--demo"
            tmp_dir.mkdir(parents=True)
            thumbnails_dir.mkdir(parents=True)
            partial_dir.mkdir(parents=True)
            (tmp_dir / "leftover.tmp").write_bytes(b"temp")
            (thumbnails_dir / "thumb.bin").write_bytes(b"keep")
            (partial_dir / "download.incomplete").write_bytes(b"partial")
            settings = SimpleNamespace(
                cache_dir=cache_root,
                embedding_cache_db=cache_root / "embeddings.sqlite3",
                thumbnail_cache_dir=thumbnails_dir,
            )

            cleared, failures = CacheMaintenanceService(settings=settings).clear_runtime_temp_files()

            self.assertIn("tmp/", cleared)
            self.assertEqual((), failures)
            self.assertTrue(tmp_dir.exists())
            self.assertEqual([], list(tmp_dir.iterdir()))
            self.assertTrue((thumbnails_dir / "thumb.bin").exists())
            self.assertTrue((partial_dir / "download.incomplete").exists())

    def test_cache_maintenance_reports_generated_storage_categories(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_root = root / "cache"
            log_dir = root / "logs"
            thumbnails_dir = cache_root / "thumbnails"
            for path in (
                log_dir,
                thumbnails_dir,
                cache_root / "cluster_results",
                cache_root / "cluster_meanings",
                cache_root / "embedding_indexes",
                cache_root / "face_model_assets",
                cache_root / "huggingface",
                cache_root / "tmp",
            ):
                path.mkdir(parents=True, exist_ok=True)
                (path / "payload.bin").write_bytes(b"1234")
            embedding_db = cache_root / "embeddings.sqlite3"
            embedding_db.write_bytes(b"embed")
            face_db = cache_root / "face_search_human.db"
            face_db.write_bytes(b"faces")
            ann_file = cache_root / "face_search_human.db.faiss"
            ann_file.write_bytes(b"ann")
            settings = SimpleNamespace(
                base_dir=root,
                cache_dir=cache_root,
                log_dir=log_dir,
                embedding_cache_db=embedding_db,
                thumbnail_cache_dir=thumbnails_dir,
            )

            summary = CacheMaintenanceService(settings=settings).describe_generated_storage(
                config_location=str(root / "settings.ini")
            )

            self.assertEqual(str(root), summary.runtime_root)
            self.assertEqual(str(root / "settings.ini"), summary.config_location)
            for key in ("logs", "thumbnails", "rebuildable_caches", "face_databases", "ann_files", "model_caches", "temp_files"):
                self.assertIn(key, summary.target_bytes)
                self.assertIn(key, summary.target_paths)
                self.assertGreater(summary.target_bytes[key], 0)
            self.assertIn(str(face_db), summary.target_paths["face_databases"])
            self.assertIn(str(ann_file), summary.target_paths["ann_files"])

    def test_cache_maintenance_clears_generated_storage_categories(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_root = root / "cache"
            log_dir = root / "logs"
            thumbnails_dir = cache_root / "thumbnails"
            temp_dir = cache_root / "tmp"
            model_dirs = [
                cache_root / "face_model_assets",
                cache_root / "face_model_downloads",
                cache_root / "onnx_models",
                cache_root / "huggingface",
                cache_root / "torch",
            ]
            for path in [log_dir, thumbnails_dir, temp_dir, *model_dirs]:
                path.mkdir(parents=True, exist_ok=True)
                (path / "payload.bin").write_bytes(b"1234")
            (log_dir / "file_operations.sqlite3").write_bytes(b"journal")
            (log_dir / "file_operations.jsonl").write_bytes(b"journal")
            partial_dir = cache_root / "huggingface" / "hub" / "models--demo"
            partial_dir.mkdir(parents=True, exist_ok=True)
            (partial_dir / "download.incomplete").write_bytes(b"partial")
            face_db = cache_root / "face_search_human.db"
            face_db.write_bytes(b"faces")
            ann_file = cache_root / "face_search_human.db.faiss"
            ann_file.write_bytes(b"ann")
            embedding_db = cache_root / "embeddings.sqlite3"
            embedding_db.write_bytes(b"embed")
            settings = SimpleNamespace(
                base_dir=root,
                cache_dir=cache_root,
                log_dir=log_dir,
                embedding_cache_db=embedding_db,
                thumbnail_cache_dir=thumbnails_dir,
            )
            service = CacheMaintenanceService(settings=settings)

            cleared_faces, face_failures = service.clear_face_storage_targets()
            self.assertEqual((), face_failures)
            self.assertFalse(face_db.exists())
            self.assertFalse(ann_file.exists())
            self.assertTrue(any("face_search_human.db" in item for item in cleared_faces))

            cleared_models, model_failures = service.clear_model_cache_targets()
            self.assertEqual((), model_failures)
            self.assertTrue((cache_root / "face_model_assets").exists())
            self.assertTrue((cache_root / "face_model_downloads").exists())
            self.assertTrue((cache_root / "onnx_models").exists())
            self.assertFalse((cache_root / "huggingface").exists())
            self.assertFalse((cache_root / "torch").exists())
            self.assertTrue(cleared_models)

            cleared_logs, log_failures = service.clear_log_files()
            self.assertEqual((), log_failures)
            self.assertTrue(log_dir.exists())
            self.assertEqual(
                {"file_operations.sqlite3", "file_operations.jsonl"},
                {path.name for path in log_dir.iterdir()},
            )
            self.assertTrue(cleared_logs)

            cleared_temp, temp_failures = service.clear_runtime_temp_files()
            self.assertEqual((), temp_failures)
            self.assertIn("tmp/", cleared_temp)
            self.assertTrue(temp_dir.exists())
            self.assertEqual([], list(temp_dir.iterdir()))

    def test_cache_maintenance_category_clear_keeps_unselected_and_durable_storage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_root = root / "cache"
            log_dir = root / "logs"
            thumbnail_dir = cache_root / "thumbnails"
            cluster_dir = cache_root / "cluster_results"
            crash_dir = root / "crash"
            for directory in (log_dir, thumbnail_dir, cluster_dir, crash_dir):
                directory.mkdir(parents=True, exist_ok=True)
            (thumbnail_dir / "thumb.webp").write_bytes(b"thumbnail")
            (cluster_dir / "cluster.json").write_bytes(b"cluster")
            (log_dir / "app.log").write_bytes(b"log")
            (log_dir / "file_operations.sqlite3").write_bytes(b"recovery journal")
            (crash_dir / "last_crash.json").write_bytes(b"crash")
            embedding_db = cache_root / "embeddings.sqlite3"
            embedding_db.write_bytes(b"embedding")
            tags_db = cache_root / "image_tags.sqlite3"
            tags_db.write_bytes(b"tags")
            settings = SimpleNamespace(
                base_dir=root,
                cache_dir=cache_root,
                log_dir=log_dir,
                embedding_cache_db=embedding_db,
                thumbnail_cache_dir=thumbnail_dir,
                image_tags_db=tags_db,
            )
            runtime_layout = SimpleNamespace(
                root=root,
                crash_dir=crash_dir,
                support_dir=root / "support",
                benchmarks_dir=root / "benchmarks",
                model_assets_dir=root / "model_assets",
            )
            service = CacheMaintenanceService(settings=settings)

            summary = service.describe_generated_storage(runtime_layout=runtime_layout)
            self.assertEqual(str(root), summary.runtime_root)
            self.assertIn("crash_reports", summary.target_bytes)
            self.assertGreater(summary.target_bytes["crash_reports"], 0)

            cleared, failures = service.clear_generated_storage_category(
                "rebuildable_caches", runtime_layout=runtime_layout
            )
            self.assertEqual((), failures)
            self.assertTrue(cleared)
            self.assertFalse(embedding_db.exists())
            self.assertFalse((cluster_dir / "cluster.json").exists())
            self.assertTrue((thumbnail_dir / "thumb.webp").exists())
            self.assertTrue(tags_db.exists())
            self.assertTrue((log_dir / "file_operations.sqlite3").exists())

            cleared_logs, log_failures = service.clear_generated_storage_category("logs", runtime_layout=runtime_layout)
            self.assertEqual((), log_failures)
            self.assertTrue(cleared_logs)
            self.assertFalse((log_dir / "app.log").exists())
            self.assertTrue((log_dir / "file_operations.sqlite3").exists())

            cleared_crashes, crash_failures = service.clear_generated_storage_category(
                "crash_reports", runtime_layout=runtime_layout
            )
            self.assertEqual((), crash_failures)
            self.assertTrue(cleared_crashes)
            self.assertTrue(crash_dir.exists())
            self.assertEqual([], list(crash_dir.iterdir()))

    def test_model_asset_service_detects_bundled_fallback_for_missing_download_model(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets_root = root / "model_assets"
            fast_preview = assets_root / "fast_preview"
            fast_preview.mkdir(parents=True)
            model_path = fast_preview / "model.onnx"
            model_path.write_bytes(b"onnx")
            (fast_preview / "metadata.json").write_text(
                json.dumps(
                    {
                        "model_name": "fast_preview",
                        "input_size": [224, 224],
                        "signature": "fast_preview:224x224:torchvision:onnx=True",
                        "sha256": sha256_file(model_path),
                    }
                ),
                encoding="utf-8",
            )
            settings = SimpleNamespace(cache_dir=root / "cache", base_dir=root)
            service = ModelAssetService(runtime_model_assets_dir=assets_root, settings=settings, extra_roots=())

            plan = service.build_download_plan(
                ["dino"],
                generate_cluster_meanings=False,
                requested_meaning_model="auto",
            )

            self.assertTrue(plan.requires_download)
            self.assertEqual(("dino",), plan.models_requiring_download)
            self.assertEqual("fast_preview", plan.bundled_fallback_model)
            self.assertIn("fast_preview", plan.bundled_models)

    def test_model_asset_service_validates_packaged_sha256(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets_root = root / "model_assets"
            model_dir = assets_root / "fast_preview"
            model_dir.mkdir(parents=True)
            model_path = model_dir / "model.onnx"
            model_path.write_bytes(b"onnx")
            (model_dir / "metadata.json").write_text(
                json.dumps(
                    {
                        "model_name": "fast_preview",
                        "input_size": [224, 224],
                        "signature": "fast_preview:224x224:torchvision:onnx=True",
                        "sha256": sha256_file(model_path),
                    }
                ),
                encoding="utf-8",
            )
            settings = SimpleNamespace(cache_dir=root / "cache", base_dir=root)
            service = ModelAssetService(runtime_model_assets_dir=assets_root, settings=settings, extra_roots=())

            bundle = service.find_bundle("fast_preview")
            self.assertIsNotNone(bundle)
            self.assertEqual(("fast_preview",), service.bundled_model_names())

            model_path.write_bytes(b"changed")
            self.assertIsNone(service.find_bundle("fast_preview"))
            inventory = service.model_inventory(["fast_preview"])
            self.assertEqual("invalid", inventory[0].validation_status)
            self.assertFalse(inventory[0].available_without_download)

    def test_model_asset_service_flags_advanced_meaning_sidecar_download(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = SimpleNamespace(cache_dir=root / "cache", base_dir=root)
            service = ModelAssetService(settings=settings, extra_roots=())

            plan = service.build_download_plan(
                ["dino"],
                generate_cluster_meanings=True,
                requested_meaning_model="auto",
            )

            self.assertTrue(plan.requires_download)
            self.assertEqual("clip", plan.meaning_model)
            self.assertTrue(plan.meaning_requires_download)
            self.assertIn("clip (advanced cluster naming sidecar)", plan.unavailable_items)

    def test_model_asset_service_requires_complete_hf_snapshot_for_offline_use(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = SimpleNamespace(cache_dir=root / "cache", base_dir=root)
            service = ModelAssetService(settings=settings, extra_roots=())
            repo_dir = root / "cache" / "huggingface" / "hub" / "models--apple--mobileclip_s0_timm"
            (repo_dir / "refs").mkdir(parents=True)
            (repo_dir / "refs" / "main").write_text("snapshot-id", encoding="utf-8")

            self.assertFalse(service.local_cache_present("mobileclip"))

            snapshot_dir = repo_dir / "snapshots" / "snapshot-id"
            snapshot_dir.mkdir(parents=True)
            (snapshot_dir / "config.json").write_text("{}", encoding="utf-8")
            (snapshot_dir / "model.safetensors").write_text("weights", encoding="utf-8")

            self.assertTrue(service.local_cache_present("mobileclip"))
            self.assertTrue(service.model_available_without_download("mobileclip"))

    def test_model_asset_service_separates_siglip_image_and_text_cache_readiness(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = SimpleNamespace(cache_dir=root / "cache", base_dir=root)
            service = ModelAssetService(settings=settings, extra_roots=())

            missing_plan = service.build_download_plan(
                ["siglip"],
                generate_cluster_meanings=True,
                requested_meaning_model="auto",
            )
            self.assertEqual(("siglip",), missing_plan.unavailable_items)

            snapshot_dir = (
                root
                / "cache"
                / "huggingface"
                / "hub"
                / "models--google--siglip-base-patch16-224"
                / "snapshots"
                / "snapshot-id"
            )
            snapshot_dir.mkdir(parents=True)
            for filename in ("config.json", "preprocessor_config.json", "model.safetensors"):
                (snapshot_dir / filename).write_text("cached", encoding="utf-8")

            self.assertTrue(service.local_cache_present("siglip"))
            self.assertFalse(service.local_cache_present("siglip", require_text=True))
            image_plan = service.build_download_plan(
                ["siglip"],
                generate_cluster_meanings=False,
                requested_meaning_model="auto",
            )
            self.assertFalse(image_plan.requires_download)

            naming_plan = service.build_download_plan(
                ["siglip"],
                generate_cluster_meanings=True,
                requested_meaning_model="auto",
            )
            self.assertEqual((), naming_plan.models_requiring_download)
            self.assertTrue(naming_plan.meaning_requires_download)
            self.assertEqual(("siglip (advanced cluster naming sidecar)",), naming_plan.unavailable_items)

            (snapshot_dir / "spiece.model").write_text("tokenizer", encoding="utf-8")
            self.assertTrue(service.local_cache_present("siglip", require_text=True))

    def test_model_asset_service_imports_only_pinned_local_siglip_snapshot_atomically(self):
        from app.services import model_assets

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = SimpleNamespace(cache_dir=root / "managed", base_dir=root)
            service = ModelAssetService(settings=settings, extra_roots=())
            revision = HF_MODEL_REVISIONS["siglip"]
            source_repo = root / "source" / "models--google--siglip-base-patch16-224"
            snapshot = source_repo / "snapshots" / revision
            snapshot.mkdir(parents=True)
            weights = b"synthetic pinned weights"
            (snapshot / "model.safetensors").write_bytes(weights)
            for filename, content in (
                ("config.json", b"{}"),
                ("preprocessor_config.json", b"{}"),
                ("tokenizer.json", b"{}"),
                ("spiece.model", b"fixture tokenizer"),
            ):
                (snapshot / filename).write_bytes(content)
            digest = hashlib.sha256(weights).hexdigest()

            with patch.dict(model_assets.HF_MODEL_FILE_SHA256, {"siglip": {"model.safetensors": digest}}):
                published = Path(service.import_local_huggingface_cache(root / "source"))

            self.assertEqual(weights, (published / "model.safetensors").read_bytes())
            self.assertTrue(service.local_cache_present("siglip", require_text=True))
            self.assertEqual(
                published.name,
                (root / "managed/huggingface/hub/models--google--siglip-base-patch16-224/refs/main").read_text(),
            )
            self.assertTrue(snapshot.exists())

            (snapshot / "model.safetensors").write_bytes(b"corrupt")
            with patch.dict(model_assets.HF_MODEL_FILE_SHA256, {"siglip": {"model.safetensors": digest}}):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    service.import_local_huggingface_cache(root / "source")
            self.assertEqual(published.name, (published.parent.parent / "refs/main").read_text())
            complete_plan = service.build_download_plan(
                ["siglip"],
                generate_cluster_meanings=True,
                requested_meaning_model="auto",
            )
            self.assertFalse(complete_plan.requires_download)

    def test_model_asset_service_rejects_clip_assets_split_across_revisions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = SimpleNamespace(cache_dir=root / "cache", base_dir=root)
            service = ModelAssetService(settings=settings, extra_roots=())
            repo_dir = root / "cache" / "huggingface" / "hub" / "models--openai--clip-vit-base-patch32"
            tokenizer_snapshot = repo_dir / "snapshots" / "tokenizer-revision"
            weight_snapshot = repo_dir / "snapshots" / "weight-revision"
            tokenizer_snapshot.mkdir(parents=True)
            weight_snapshot.mkdir(parents=True)
            (repo_dir / "refs").mkdir(parents=True)
            (repo_dir / "refs" / "main").write_text("tokenizer-revision", encoding="utf-8")
            for filename in ("config.json", "preprocessor_config.json", "tokenizer.json"):
                (tokenizer_snapshot / filename).write_text("cached", encoding="utf-8")
            (weight_snapshot / "model.safetensors").write_text("weights", encoding="utf-8")

            self.assertFalse(service.local_cache_present("clip", require_text=True))

            complete_snapshot = repo_dir / "snapshots" / "complete-revision"
            complete_snapshot.mkdir()
            for filename in ("config.json", "preprocessor_config.json", "model.safetensors", "tokenizer.json"):
                (complete_snapshot / filename).write_text("cached", encoding="utf-8")

            self.assertTrue(service.local_cache_present("clip", require_text=True))

    def test_model_asset_service_uses_complete_dino_huggingface_revision(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = SimpleNamespace(cache_dir=root / "cache", base_dir=root)
            service = ModelAssetService(settings=settings, extra_roots=())
            repo_dir = (
                root
                / "cache"
                / "huggingface"
                / "hub"
                / "models--timm--vit_small_patch16_224.dino"
            )
            snapshot_dir = repo_dir / "snapshots" / "dino-revision"
            snapshot_dir.mkdir(parents=True)
            (repo_dir / "refs").mkdir(parents=True)
            (repo_dir / "refs" / "main").write_text("dino-revision", encoding="utf-8")

            self.assertFalse(service.local_cache_present("dino"))
            (snapshot_dir / "model.safetensors").write_bytes(b"")
            self.assertFalse(service.local_cache_present("dino"))
            (snapshot_dir / "model.safetensors").write_bytes(b"weights")

            self.assertTrue(service.local_cache_present("dino"))
            self.assertEqual(
                "hf:models--timm--vit_small_patch16_224.dino:dino-revision",
                service.local_cache_revision("dino"),
            )

    def test_model_download_requests_are_deduplicated_and_upgrade_text_requirement(self):
        normalized = normalize_model_download_items(
            [
                ModelDownloadItem("SigLIP", require_text=False),
                ModelDownloadItem("siglip", require_text=True),
                ModelDownloadItem("DINO", require_text=False),
                ModelDownloadItem("dino", require_text=False),
            ]
        )

        self.assertEqual(
            (
                ModelDownloadItem("siglip", require_text=True),
                ModelDownloadItem("dino", require_text=False),
            ),
            normalized,
        )

    def test_model_download_rechecks_cache_after_acquiring_shared_lease(self):
        class _Assets:
            def __init__(self):
                self.readiness_checks = 0

            @staticmethod
            def local_cache_size(model_name):
                _ = model_name
                return 7

            def model_available_without_download(self, model_name, *, require_text=False):
                _ = (model_name, require_text)
                self.readiness_checks += 1
                return self.readiness_checks >= 2

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = SimpleNamespace(cache_dir=root / "cache", base_dir=root)
            service = ModelDownloadService(settings=settings)
            assets = _Assets()
            service.assets = assets
            with patch.object(
                service,
                "_load_and_verify",
                side_effect=AssertionError("a second process already populated the cache"),
            ):
                result = service.acquire([ModelDownloadItem("siglip", require_text=True)])

            self.assertEqual(("siglip:text=1",), result.requested)
            self.assertEqual((), result.downloaded)
            self.assertEqual(("siglip:text=1",), result.reused)
            self.assertEqual(2, assets.readiness_checks)
            self.assertFalse((root / "cache" / "model_download_locks" / "siglip.lock").exists())

    def test_model_download_reports_activity_until_model_completion_is_verified(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = ModelDownloadService(settings=SimpleNamespace(cache_dir=root / "cache", base_dir=root))
            service.assets = SimpleNamespace(
                local_cache_size=lambda _name: 0,
                model_available_without_download=lambda *_args, **_kwargs: False,
            )
            progress = []
            with patch.object(service, "_load_and_verify", return_value=None):
                result = service.acquire(
                    [ModelDownloadItem("siglip")],
                    progress_callback=lambda value, status: progress.append((value, status)),
                )
            self.assertEqual(("siglip:text=0",), result.downloaded)
            self.assertEqual([-1, 100], [value for value, _status in progress])

    def test_model_download_prepares_a_complete_huggingface_snapshot(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = SimpleNamespace(cache_dir=root / "cache", base_dir=root)
            service = ModelDownloadService(settings=settings)

            with patch("huggingface_hub.snapshot_download") as download:
                service._download_huggingface_snapshot(ModelDownloadItem("clip", require_text=True))

            download.assert_called_once_with(
                repo_id="openai/clip-vit-base-patch32",
                revision=HF_MODEL_REVISIONS["clip"],
                cache_dir=str(root / "cache" / "huggingface" / "hub"),
                allow_patterns=("*.json", "*.txt", "*.model", "*.safetensors"),
            )

    def test_model_download_consolidates_split_clip_revisions_for_offline_use(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = SimpleNamespace(cache_dir=root / "cache", base_dir=root)
            service = ModelDownloadService(settings=settings)
            repo_dir = root / "cache" / "huggingface" / "hub" / "models--openai--clip-vit-base-patch32"
            tokenizer_snapshot = repo_dir / "snapshots" / "tokenizer-revision"
            weight_snapshot = repo_dir / "snapshots" / "weight-revision"
            tokenizer_snapshot.mkdir(parents=True)
            weight_snapshot.mkdir(parents=True)
            (repo_dir / "refs").mkdir(parents=True)
            (repo_dir / "refs" / "main").write_text("tokenizer-revision", encoding="utf-8")
            for filename in ("config.json", "preprocessor_config.json", "tokenizer.json"):
                (tokenizer_snapshot / filename).write_text("cached", encoding="utf-8")
            (weight_snapshot / "model.safetensors").write_text("weights", encoding="utf-8")

            service._consolidate_huggingface_snapshot(ModelDownloadItem("clip", require_text=True))

            current_revision = (repo_dir / "refs" / "main").read_text(encoding="utf-8").strip()
            self.assertTrue(current_revision.startswith("clusterlens-complete-"))
            self.assertTrue((repo_dir / "snapshots" / current_revision / "model.safetensors").is_file())
            self.assertTrue(service.assets.local_cache_present("clip", require_text=True))

    def test_phash_embedding_static_signature_uses_convnext_revision(self):
        manager = object.__new__(ModelManager)
        requested_revisions: list[str] = []
        manager.model_asset_service = SimpleNamespace(
            find_bundle=lambda model_name: None,
            local_cache_revision=lambda model_name: (
                requested_revisions.append(model_name) or "convnext-revision"
            ),
        )

        signature = manager.static_signature("phash_embedding", use_onnx=False)

        self.assertIn("convnext-revision", signature)
        self.assertEqual(["convnext"], requested_revisions)

    def test_similarity_graph_clusters_connected_points(self):
        vectors = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.99, 0.01, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.99, 0.01],
            ],
            dtype=np.float32,
        )
        labels = SimilarityGraphService().graph_cluster(vectors, min_similarity=0.95, min_cluster_size=2, k_neighbors=2)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertNotEqual(labels[0], labels[2])

    def test_similarity_graph_uses_cuda_neighbor_results_when_available(self):
        policy = ExecutionPolicy(preferred_mode="auto", effective_mode="cuda", torch_device="cuda")
        service = SimilarityGraphService(policy)
        vectors = np.asarray(
            [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.01, 0.99]],
            dtype=np.float32,
        )
        distances = np.asarray(
            [[0.0, 0.01], [0.0, 0.01], [0.0, 0.01], [0.0, 0.01]],
            dtype=np.float32,
        )
        indices = np.asarray([[0, 1], [1, 0], [2, 3], [3, 2]], dtype=np.int64)
        with patch.object(
            service.vector_compute,
            "cosine_neighbors",
            return_value=(
                distances,
                indices,
                VectorComputeInfo("cuda", "torch-cuda-chunked-topk"),
            ),
        ):
            labels, info = service.graph_cluster_with_info(
                vectors,
                min_similarity=0.95,
                min_cluster_size=2,
                k_neighbors=2,
            )

        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertNotEqual(labels[0], labels[2])
        self.assertEqual("cuda", info.device)

    def test_phash_dhash_whash_index_returns_exact_match(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "same.png"
            Image.new("RGB", (32, 32), (255, 0, 0)).save(image_path)
            service = PerceptualHashIndexService()
            service.build_index([str(image_path)])
            for hash_backend in ["phash", "dhash", "whash"]:
                matches = service.query_similar(str(image_path), max_distance=0, hash_backend=hash_backend)
                self.assertTrue(any(match.image_path == str(image_path) and match.hash_distance == 0 for match in matches))

    def test_global_image_index_persists_vectors_and_metadata(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "indexed.png"
            Image.new("RGB", (40, 20), (0, 255, 0)).save(image_path)
            service = GlobalImageIndexService()
            service.upsert_embeddings([(str(image_path), np.array([0.1, 0.2, 0.3], dtype=np.float32))], "clip")
            records = service.load_records("clip", filters={"folder": str(image_path.parent)})
            self.assertTrue(any(record.image_path == str(image_path) and record.width == 40 and record.height == 20 for record in records))

    def test_similarity_search_can_limit_results_to_candidate_paths(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_a = root / "a.png"
            image_b = root / "b.png"
            image_c = root / "c.png"
            for image_path in [image_a, image_b, image_c]:
                Image.new("RGB", (24, 24), (10, 20, 30)).save(image_path)
            index = GlobalImageIndexService(db_path=root / "similarity.sqlite3", reset_db=True)
            index.upsert_embeddings(
                [
                    (str(image_a), np.asarray([1.0, 0.0], dtype=np.float32)),
                    (str(image_b), np.asarray([1.0, 0.0], dtype=np.float32)),
                    (str(image_c), np.asarray([0.0, 1.0], dtype=np.float32)),
                ],
                "clip",
            )
            service = SimilaritySearchService(embedding_service=FakeQueryEmbeddingService(), index_service=index)
            results = service.search(
                SimilaritySearchRequest(
                    query_image_path=str(image_a),
                    search_mode="image",
                    top_k=10,
                    min_score=0.5,
                    embedding_model="clip",
                    candidate_paths=[str(image_b), str(image_c)],
                )
            )
            self.assertEqual([str(image_b)], [result.image_path for result in results])
            self.assertEqual("cpu", service.last_search_metrics["compute_device"])
            self.assertEqual("numpy-blas-matmul", service.last_search_metrics["compute_implementation"])
            del service
            del index
            gc.collect()

    def test_duplicate_review_groups_and_export_decisions_do_not_modify_sources(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            query = root / "query.jpg"
            exact = root / "exact.jpg"
            near = root / "near.jpg"
            for path in (query, exact, near):
                Image.new("RGB", (24, 24), (10, 20, 30)).save(path)
            before = {path: path.stat().st_mtime_ns for path in (query, exact, near)}
            results = [
                SearchResult(str(near), 0.87, 4, "clip", "duplicate", {}, hash_distance=4, hash_backend="phash"),
                SearchResult(str(exact), 0.99, 0, "clip", "duplicate", {}, hash_distance=0, hash_backend="phash"),
            ]

            groups = SimilaritySearchService.build_duplicate_review_groups(str(query), results)
            self.assertEqual([str(exact), str(near)], [group.candidate_path for group in groups])
            self.assertTrue(groups[0].exact)
            self.assertFalse(groups[1].exact)

            out_path = root / "duplicate_decisions.json"
            payload = SimilaritySearchService.export_duplicate_decisions(
                [
                    {
                        "keeper_path": str(query),
                        "duplicate_path": str(exact),
                        "action": "trash",
                        "tag": "duplicate",
                        "score": 0.99,
                        "hash_distance": 0,
                    }
                ],
                out_path,
            )
            self.assertEqual("trash", payload["decisions"][0]["action"])
            self.assertFalse(payload["decisions"][0]["source_files_changed"])
            self.assertEqual(payload, json.loads(out_path.read_text(encoding="utf-8")))
            self.assertEqual(before, {path: path.stat().st_mtime_ns for path in (query, exact, near)})

    def test_face_index_can_store_records_cluster_and_propagate_labels(self):
        with TemporaryDirectory() as tmp:
            image_a = Path(tmp) / "person_a.jpg"
            image_b = Path(tmp) / "person_b.jpg"
            Image.new("RGB", (32, 32), (10, 20, 30)).save(image_a)
            Image.new("RGB", (32, 32), (12, 20, 30)).save(image_b)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        image_path=str(image_a),
                        face_index=0,
                        face_bbox=(0, 0, 36, 36),
                        face_confidence=0.99,
                        embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    )
                ],
                mtime_ns=image_a.stat().st_mtime_ns,
                file_size=image_a.stat().st_size,
                assess_quality=False,
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        image_path=str(image_b),
                        face_index=0,
                        face_bbox=(0, 0, 36, 36),
                        face_confidence=0.98,
                        embedding=np.array([0.99, 0.01, 0.0], dtype=np.float32),
                    )
                ],
                mtime_ns=image_b.stat().st_mtime_ns,
                file_size=image_b.stat().st_size,
                assess_quality=False,
            )
            clusters = service.cluster_faces(num_clusters=2, min_face_score=0.9)
            self.assertTrue(clusters)
            service.configure_recognition_options(prototype_quality_min="reject")
            service.label_face_examples(FaceLabelRequest(person_name="Alice", example_image_paths=[str(image_a)], similarity_threshold=0.5))
            assignments = service.auto_propagate_labels()
            self.assertTrue(any(item.person_name == "Alice" and item.image_path == str(image_b) for item in assignments))

    def test_face_cluster_compare_returns_membership_explanations_and_identity_suggestions(self):
        with TemporaryDirectory() as tmp:
            image_a = Path(tmp) / "person_a.jpg"
            image_b = Path(tmp) / "person_b.jpg"
            image_c = Path(tmp) / "person_c.jpg"
            image_d = Path(tmp) / "person_d.jpg"
            for index, image_path in enumerate((image_a, image_b, image_c, image_d)):
                Image.new("RGB", (32, 32), (10 + index, 20, 30)).save(image_path)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            embeddings = [
                np.array([1.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.99, 0.01, 0.0], dtype=np.float32),
                np.array([0.0, 1.0, 0.0], dtype=np.float32),
                np.array([0.01, 0.99, 0.0], dtype=np.float32),
            ]
            for face_index, (image_path, embedding) in enumerate(zip((image_a, image_b, image_c, image_d), embeddings, strict=True)):
                service.save_face_records(
                    [
                        FaceIndexRecord(
                            image_path=str(image_path),
                            face_index=0,
                            face_bbox=(0, 0, 16, 16),
                            face_confidence=0.99,
                            embedding=embedding,
                        )
                    ],
                    mtime_ns=image_path.stat().st_mtime_ns,
                    file_size=image_path.stat().st_size,
                    assess_quality=False,
                )
            service.configure_recognition_options(
                cluster_quality_min="reject",
                prototype_quality_min="reject",
            )
            service.label_indexed_faces("Alice", [(str(image_a), 0), (str(image_b), 0)], similarity_threshold=0.5)
            compare = service.cluster_faces_compare(
                num_clusters=2,
                min_face_score=0.9,
                backends=["cosine-kmeans", "graph"],
                outlier_policy="isolate",
            )
            self.assertEqual(["cosine-kmeans", "graph"], list(compare.clusters_by_key.keys()))
            self.assertIn((str(image_a), 0), compare.membership_by_face_ref)
            self.assertIn("cosine-kmeans", compare.membership_by_face_ref[(str(image_a), 0)])
            self.assertEqual("cosine-kmeans", compare.metrics_by_key["cosine-kmeans"]["requested_backend"])
            self.assertEqual("isolate", compare.metrics_by_key["cosine-kmeans"]["outlier_policy"])
            self.assertTrue(compare.explanations_by_key["cosine-kmeans"])
            self.assertTrue(compare.identity_suggestions_by_key["cosine-kmeans"])

    def test_face_cluster_backend_choices_follow_shared_production_set(self):
        backend_ids = [item_id for item_id, _label in face_cluster_backend_choices()]
        self.assertEqual(["cosine-kmeans", "hdbscan", "graph"], backend_ids)

    def test_face_index_propagates_execution_policy_to_clustering(self):
        policy = ExecutionPolicy(
            preferred_mode="auto",
            effective_mode="cuda",
            torch_device="cuda",
            onnx_provider="CUDAExecutionProvider",
        )
        with TemporaryDirectory() as tmp:
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                execution_policy=policy,
                db_path=Path(tmp) / "faces.sqlite3",
            )

            self.assertIs(policy, service.clustering_service.execution_policy)
            self.assertTrue(service.clustering_service.vector_compute.cuda_enabled)
            self.assertEqual("cosine-kmeans", service._default_cluster_backend())
            self.assertEqual(["cosine-kmeans"], service._normalized_face_cluster_backends(None))

            with patch.object(
                service,
                "_search_by_embedding_bruteforce",
                return_value=[],
            ) as dense_search, patch.object(
                service,
                "_load_ann_index",
                side_effect=AssertionError("CPU FAISS should not run under the CUDA vector policy"),
            ):
                service._search_by_embedding(
                    np.asarray([1.0, 0.0], dtype=np.float32),
                    min_face_score=0.5,
                    top_k=5,
                )

            dense_search.assert_called_once()

    def test_clustering_service_hdbscan_backend_options_are_forwarded(self):
        service = ClusteringService()
        captured: dict[str, object] = {}

        class _FakeHdbscanEstimator:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def fit_predict(self, matrix):
                _ = matrix
                return np.asarray([0, 0, -1], dtype=np.int32)

        with patch("ml.clustering.hdbscan", SimpleNamespace(HDBSCAN=lambda **kwargs: _FakeHdbscanEstimator(**kwargs))):
            service.cluster_prepared(
                np.asarray(
                    [
                        [1.0, 0.0],
                        [0.98, 0.02],
                        [0.0, 1.0],
                    ],
                    dtype=np.float32,
                ),
                num_clusters=3,
                backend="hdbscan",
                outlier_policy="keep",
                backend_options={
                    "min_cluster_size": 6,
                    "min_samples": 3,
                    "cluster_selection_epsilon": 0.18,
                    "allow_single_cluster": True,
                },
            )

        self.assertEqual(6, captured["min_cluster_size"])
        self.assertEqual(3, captured["min_samples"])
        self.assertAlmostEqual(0.18, float(captured["cluster_selection_epsilon"]), places=6)
        self.assertTrue(captured["allow_single_cluster"])
        self.assertEqual("eom", captured["cluster_selection_method"])

    def test_face_detection_rejects_tiny_boxes_and_query_face_uses_visible_detection(self):
        class _FakeDetector:
            def detect(self, _rgb_image):
                return (
                    np.asarray([[0.0, 0.0, 18.0, 18.0], [0.0, 0.0, 42.0, 48.0]], dtype=np.float32),
                    np.asarray([0.99, 0.95], dtype=np.float32),
                )

        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "query.jpg"
            Image.new("RGB", (64, 64), (20, 30, 40)).save(image_path)
            service = FaceDetectionService()
            service._detector = _FakeDetector()

            faces = service.detect_faces(str(image_path))
            self.assertEqual([(0, 0, 42, 48)], [face.bbox for face in faces])

            query_face = service.detect_query_face(str(image_path))
            self.assertIsNotNone(query_face)
            self.assertEqual((0, 0, 42, 48), query_face.bbox)

    def test_face_visibility_filter_hides_tiny_records_when_requested(self):
        with TemporaryDirectory() as tmp:
            image_a = Path(tmp) / "alice_big.jpg"
            image_b = Path(tmp) / "alice_small.jpg"
            image_c = Path(tmp) / "alice_big_2.jpg"
            for image_path in [image_a, image_b, image_c]:
                Image.new("RGB", (64, 64), (10, 20, 30)).save(image_path)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        image_path=str(image_a),
                        face_index=0,
                        face_bbox=(0, 0, 40, 42),
                        face_confidence=0.99,
                        embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    )
                ],
                mtime_ns=image_a.stat().st_mtime_ns,
                file_size=image_a.stat().st_size,
                assess_quality=False,
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        image_path=str(image_b),
                        face_index=0,
                        face_bbox=(0, 0, 20, 20),
                        face_confidence=0.98,
                        embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    )
                ],
                mtime_ns=image_b.stat().st_mtime_ns,
                file_size=image_b.stat().st_size,
                assess_quality=False,
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        image_path=str(image_c),
                        face_index=0,
                        face_bbox=(0, 0, 38, 44),
                        face_confidence=0.97,
                        embedding=np.array([0.99, 0.01, 0.0], dtype=np.float32),
                    )
                ],
                mtime_ns=image_c.stat().st_mtime_ns,
                file_size=image_c.stat().st_size,
                assess_quality=False,
            )
            service.label_indexed_faces(
                "Alice",
                [(str(image_a), 0), (str(image_b), 0), (str(image_c), 0)],
                similarity_threshold=0.5,
            )
            pending = service.load_pending_face_labels(include_tiny_faces=True)
            service.accept_pending_face_labels([assignment.proposal_id for assignment in pending])

            self.assertEqual(3, service.count_indexed_faces(include_tiny_faces=True))
            self.assertEqual(2, service.count_indexed_faces(include_tiny_faces=False))
            self.assertEqual(2, len(service.load_indexed_faces(include_tiny_faces=False, limit=10)))
            self.assertEqual(
                [str(image_a), str(image_c)],
                [result.image_path for result in service.search_by_person_name("Alice", include_tiny_faces=False)],
            )
            self.assertEqual(2, len(service.list_face_labels(include_tiny_faces=False)))

    def test_rescanning_replaces_old_face_rows_when_stricter_detection_finds_only_tiny_boxes(self):
        class _MutableDetector:
            def __init__(self):
                self.boxes = np.asarray([[0.0, 0.0, 40.0, 44.0]], dtype=np.float32)

            def detect(self, _rgb_image):
                return self.boxes, np.asarray([0.99], dtype=np.float32)

        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "rescan.jpg"
            Image.new("RGB", (80, 80), (30, 40, 50)).save(image_path)
            detection_service = FaceDetectionService()
            detection_service._detector = _MutableDetector()
            service = FaceIndexService(
                detection_service=detection_service,
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )

            service.index_paths([str(image_path)])
            self.assertEqual(1, service.count_indexed_faces(include_tiny_faces=True))

            detection_service._detector.boxes = np.asarray([[0.0, 0.0, 18.0, 18.0]], dtype=np.float32)
            service.index_paths([str(image_path)], force=True)
            self.assertEqual(0, service.count_indexed_faces(include_tiny_faces=True))

    def test_index_paths_prefetches_existing_scan_rows_once_for_unchanged_images(self):
        class CountingDetectionService(FakeFaceDetectionService):
            def __init__(self):
                self.detect_calls = 0

            def detect_faces(self, image_path):
                self.detect_calls += 1
                return super().detect_faces(image_path)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_paths: list[str] = []
            for index in range(10):
                image_path = root / f"prefetch-{index}.jpg"
                Image.new("RGB", (48, 48), (index, index, index)).save(image_path)
                image_paths.append(str(image_path))
            detector = CountingDetectionService()
            service = FaceIndexService(
                detection_service=detector,
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
            )
            service.index_paths(image_paths)
            self.assertEqual(10, detector.detect_calls)

            real_connect = service._connect
            connect_calls = 0

            def counted_connect():
                nonlocal connect_calls
                connect_calls += 1
                return real_connect()

            service._connect = counted_connect  # type: ignore[method-assign]
            metrics = service.index_paths(image_paths)

            self.assertEqual(10, metrics["skipped_unchanged"])
            self.assertEqual(10, detector.detect_calls)
            self.assertEqual(1, connect_calls)

    def test_index_paths_batches_embeddings_and_persists_bounded_image_batches(self):
        class RecordingEmbeddingService(FakeFaceEmbeddingService):
            def __init__(self):
                super().__init__()
                self.batch_sizes: list[int] = []

            def embed_faces(self, face_crops):
                self.batch_sizes.append(len(face_crops))
                return super().embed_faces(face_crops)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_paths: list[str] = []
            for index in range(5):
                image_path = root / f"batch-{index}.jpg"
                Image.new("RGB", (48, 48), (index, index, index)).save(image_path)
                image_paths.append(str(image_path))
            embedder = RecordingEmbeddingService()
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=embedder,
                db_path=root / "faces.sqlite3",
                index_performance=FaceIndexPerformanceConfig(
                    decode_workers=2,
                    quality_workers=2,
                    embedding_batch_size=3,
                    write_batch_images=2,
                    max_decoded_images=2,
                ),
            )

            persisted_batches: list[list[str]] = []

            def _on_persisted(paths: list[str]) -> None:
                # The observer runs after the batch transaction commits.
                self.assertGreaterEqual(service.count_indexed_faces(include_tiny_faces=True), len(paths))
                persisted_batches.append(list(paths))

            metrics = service.index_paths(image_paths, on_persisted_batch=_on_persisted)

            self.assertEqual([3, 2], embedder.batch_sizes)
            self.assertEqual(5, metrics["embedded_faces"])
            self.assertEqual(5, metrics["written_images"])
            self.assertEqual(2, metrics["decode_queue_peak"])
            self.assertEqual(5, service.count_indexed_faces(include_tiny_faces=True))
            self.assertEqual(set(image_paths), set(path for batch in persisted_batches for path in batch))
            self.assertTrue(all(1 <= len(batch) <= 2 for batch in persisted_batches))

    def test_face_index_batch_is_atomic_across_process_exit_commit_boundaries(self):
        class _ProcessExit(BaseException):
            pass

        for boundary, expected_faces in (("before_commit", 0), ("after_commit", 1)):
            with self.subTest(boundary=boundary), TemporaryDirectory() as tmp:
                root = Path(tmp)
                image_path = root / f"{boundary}.jpg"
                Image.new("RGB", (48, 48), (20, 30, 40)).save(image_path)
                database = root / "faces.sqlite3"
                service = FaceIndexService(
                    detection_service=FakeFaceDetectionService(),
                    embedding_service=FakeFaceEmbeddingService(),
                    db_path=database,
                )

                def _exit_at_checkpoint(name: str) -> None:
                    if name == boundary:
                        raise _ProcessExit(name)

                service._face_index_write_checkpoint = _exit_at_checkpoint  # type: ignore[method-assign]
                with self.assertRaises(_ProcessExit):
                    service.index_paths([str(image_path)])

                reopened = FaceIndexService(
                    detection_service=FakeFaceDetectionService(),
                    embedding_service=FakeFaceEmbeddingService(),
                    db_path=database,
                )
                self.assertEqual(expected_faces, reopened.count_indexed_faces(include_tiny_faces=True))

    def test_face_index_batch_rolls_back_sqlite_permission_and_disk_full_faults(self):
        faults = (
            sqlite3.OperationalError("attempt to write a readonly database"),
            sqlite3.OperationalError("database or disk is full"),
        )
        for fault in faults:
            with self.subTest(fault=str(fault)), TemporaryDirectory() as tmp:
                root = Path(tmp)
                image_path = root / "fault.jpg"
                Image.new("RGB", (48, 48), (20, 30, 40)).save(image_path)
                database = root / "faces.sqlite3"
                service = FaceIndexService(
                    detection_service=FakeFaceDetectionService(),
                    embedding_service=FakeFaceEmbeddingService(),
                    db_path=database,
                )

                def _fail_before_commit(name: str) -> None:
                    if name == "before_commit":
                        raise fault

                service._face_index_write_checkpoint = _fail_before_commit  # type: ignore[method-assign]
                with self.assertRaisesRegex(sqlite3.OperationalError, str(fault)):
                    service.index_paths([str(image_path)])

                reopened = FaceIndexService(
                    detection_service=FakeFaceDetectionService(),
                    embedding_service=FakeFaceEmbeddingService(),
                    db_path=database,
                )
                self.assertEqual(0, reopened.count_indexed_faces(include_tiny_faces=True))
                with sqlite3.connect(database) as connection:
                    self.assertEqual(("ok",), connection.execute("PRAGMA integrity_check").fetchone())

    def test_face_index_finishes_committed_batch_when_cancel_arrives_after_commit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "late-cancel.jpg"
            Image.new("RGB", (48, 48), (20, 30, 40)).save(image_path)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
            )
            cancelled = False

            def _cancel_after_commit(name: str) -> None:
                nonlocal cancelled
                if name == "after_commit":
                    cancelled = True

            service._face_index_write_checkpoint = _cancel_after_commit  # type: ignore[method-assign]
            result = service.index_paths([str(image_path)], cancel_check=lambda: cancelled)

            self.assertTrue(result.completion_survives_cancellation)
            self.assertEqual(1, result["written_images"])
            self.assertEqual(1, service.count_indexed_faces(include_tiny_faces=True))

    def test_index_paths_cancellation_releases_pending_crops_before_any_batch_write(self):
        class CancellingDetector(FakeFaceDetectionService):
            def __init__(self):
                self.detect_calls = 0
                self.last_face = None

            def detect_faces(self, image_path):
                self.detect_calls += 1
                self.last_face = FakeFace(image_path)
                return [self.last_face]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths: list[str] = []
            for index in range(3):
                path = root / f"cancel-{index}.jpg"
                Image.new("RGB", (48, 48), (index, index, index)).save(path)
                paths.append(str(path))
            detector = CancellingDetector()
            service = FaceIndexService(
                detection_service=detector,
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
                index_performance=FaceIndexPerformanceConfig(
                    decode_workers=2,
                    quality_workers=1,
                    embedding_batch_size=8,
                    write_batch_images=8,
                    max_decoded_images=2,
                ),
            )

            with self.assertRaises(Cancelled):
                service.index_paths(paths, force=True, cancel_check=lambda: detector.detect_calls >= 1)

            self.assertEqual(0, service.count_indexed_faces(include_tiny_faces=True))
            self.assertIsNotNone(detector.last_face)
            with self.assertRaises(ValueError):
                detector.last_face.crop.getbbox()

    def test_face_index_performance_config_respects_gpu_profile_and_decode_bound(self):
        profile = SimpleNamespace(
            logical_cpu_count=16,
            thumbnail_workers=12,
            embedding_preprocess_workers=8,
            gpu_batch_size=32,
            cpu_batch_size=24,
        )
        policy = ExecutionPolicy(
            "auto",
            "cuda",
            "cuda",
            "CUDAExecutionProvider",
            "fixture CUDA policy",
        )

        config = FaceIndexPerformanceConfig.from_performance_profile(profile, policy)

        self.assertEqual(8, config.decode_workers)
        self.assertEqual(4, config.quality_workers)
        self.assertEqual(32, config.embedding_batch_size)
        self.assertEqual(32, config.write_batch_images)
        self.assertEqual(8, config.max_decoded_images)

    def test_face_index_performance_config_bounds_small_machine_cpu_work(self):
        profile = SimpleNamespace(
            name="small_machine",
            logical_cpu_count=2,
            thumbnail_workers=2,
            embedding_preprocess_workers=2,
            cpu_batch_size=8,
        )
        policy = ExecutionPolicy(
            "cpu",
            "cpu",
            "cpu",
            "CPUExecutionProvider",
            "small-machine CPU policy",
        )

        config = FaceIndexPerformanceConfig.from_performance_profile(profile, policy)

        self.assertEqual(
            FaceIndexPerformanceConfig(
                decode_workers=1,
                quality_workers=1,
                embedding_batch_size=1,
                write_batch_images=1,
                max_decoded_images=1,
            ),
            config,
        )

    def test_small_machine_face_decode_rejects_oversize_before_pixel_conversion(self):
        class SourceImage:
            width = 5001
            height = 5000

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        service = object.__new__(FaceIndexService)
        service.small_machine_profile = True
        with patch.object(face_search_module.Image, "open", return_value=SourceImage()), patch.object(
            face_search_module.ImageOps, "exif_transpose", side_effect=AssertionError("must not convert")
        ):
            decoded = service._decode_face_index_image("oversize.jpg", 1, 1)

        self.assertTrue(decoded.too_large)
        self.assertIsNone(decoded.image)

    def test_small_machine_face_scan_stops_at_safe_boundary_under_memory_pressure(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for index in range(3):
                path = root / f"pressure-{index}.jpg"
                Image.new("RGB", (32, 32), (index, 10, 20)).save(path)
                paths.append(str(path))
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
                performance_profile=SimpleNamespace(name="small_machine"),
            )
            with patch.object(face_search_module, "small_machine_memory_pressure", return_value=True):
                metrics = service.index_paths(paths)

            self.assertTrue(metrics["memory_pressure"])
            self.assertEqual(1, metrics["images_done"])
            self.assertEqual(1, service.count_indexed_faces(include_tiny_faces=True))

    def test_small_machine_onnx_session_uses_one_sequential_cpu_thread(self):
        observed = {}

        class Options:
            intra_op_num_threads = 0
            inter_op_num_threads = 0
            execution_mode = None

        class Runtime:
            SessionOptions = Options
            ExecutionMode = SimpleNamespace(ORT_SEQUENTIAL="sequential")

            @staticmethod
            def InferenceSession(path, **kwargs):
                observed.update(path=path, kwargs=kwargs)
                return object()

        with patch.object(face_search_module, "ort", Runtime()):
            face_search_module._create_onnx_session(Path("model.onnx"), ["CPUExecutionProvider"], small_machine=True)

        options = observed["kwargs"]["sess_options"]
        self.assertEqual(1, options.intra_op_num_threads)
        self.assertEqual(1, options.inter_op_num_threads)
        self.assertEqual("sequential", options.execution_mode)

    def test_face_record_stream_supports_bounded_guided_review_pages(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for index in range(3):
                path = root / f"guided-{index}.jpg"
                Image.new("RGB", (32, 32), (index, 30, 40)).save(path)
                paths.append(str(path))
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
                performance_profile=SimpleNamespace(name="small_machine"),
            )
            service.index_paths(paths)

            first_page = service.load_all_records(unlabeled_only=True, limit=2)
            next_page = service.load_all_records(
                unlabeled_only=True,
                after_ref=(first_page[-1].image_path, first_page[-1].face_index),
                limit=2,
            )

            self.assertEqual(2, len(first_page))
            self.assertEqual([paths[2]], [record.image_path for record in next_page])

    def test_small_machine_find_scores_sql_rows_in_bounded_matrix_batches(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "faces.jpg"
            Image.new("RGB", (64, 64), (20, 30, 40)).save(image_path)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
                performance_profile=SimpleNamespace(name="small_machine"),
            )
            records = [
                FaceIndexRecord(
                    str(image_path), index, (0, 0, 32, 32), 0.99,
                    np.asarray([1.0, float(index) / 1000.0, 0.0], dtype=np.float32),
                )
                for index in range(SMALL_MACHINE_FACE_SEARCH_BATCH_ROWS + 3)
            ]
            service.save_face_records(
                records,
                mtime_ns=image_path.stat().st_mtime_ns,
                file_size=image_path.stat().st_size,
                image_width=64,
                image_height=64,
                assess_quality=False,
            )
            vector_compute = service.clustering_service.vector_compute
            original = vector_compute.cosine_scores
            batch_sizes = []

            def track(matrix, query, **kwargs):
                batch_sizes.append(len(matrix))
                return original(matrix, query, **kwargs)

            with patch.object(vector_compute, "cosine_scores", side_effect=track):
                results = service._search_by_embedding(
                    np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
                    min_face_score=0.0,
                    top_k=5,
                    exclude={(str(image_path), 0)},
                )

            self.assertEqual(2, len(batch_sizes))
            self.assertLessEqual(max(batch_sizes), SMALL_MACHINE_FACE_SEARCH_BATCH_ROWS)
            self.assertEqual(5, len(results))

    def test_index_paths_throttles_progress_updates_for_large_skipped_batches(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_paths: list[str] = []
            for index in range(128):
                image_path = root / f"progress-{index}.jpg"
                Image.new("RGB", (24, 24), (index % 255, 10, 20)).save(image_path)
                image_paths.append(str(image_path))
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
            )
            service.set_face_recognition_enabled(False)
            progress_events: list[tuple[int, str]] = []

            metrics = service.index_paths(
                image_paths,
                progress_callback=lambda value, status: progress_events.append((int(value), str(status))),
            )

            self.assertEqual(128, metrics["images_done"])
            self.assertEqual(128, metrics["skipped_recognition_disabled"])
            self.assertLessEqual(len(progress_events), 33)
            self.assertEqual(100, progress_events[-1][0])
            self.assertIn("skipped because face recognition is disabled", progress_events[-1][1])

    def test_save_image_faces_preserves_matching_labels_and_can_clear_one_image(self):
        class _Face:
            def __init__(self, image_path: str, bbox: tuple[int, int, int, int]):
                self.image_path = image_path
                self.bbox = bbox
                self.confidence = 0.95
                self.crop = Image.new("RGB", (max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])), (255, 255, 255))

        class _Detector:
            def detect_query_face(self, image_path, query_bbox=None):
                bbox = tuple(query_bbox or (0, 0, 32, 32))
                return _Face(str(image_path), bbox)

            def detect_faces(self, image_path):
                return [_Face(str(image_path), (0, 0, 32, 32))]

        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "editable.jpg"
            Image.new("RGB", (96, 96), (40, 50, 60)).save(image_path)
            service = FaceIndexService(
                detection_service=_Detector(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        image_path=str(image_path),
                        face_index=0,
                        face_bbox=(0, 0, 32, 32),
                        face_confidence=0.99,
                        embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    )
                ],
                mtime_ns=image_path.stat().st_mtime_ns,
                file_size=image_path.stat().st_size,
            )
            service.configure_recognition_options(prototype_quality_min="reject")
            service.label_indexed_faces("Alice", [(str(image_path), 0)], similarity_threshold=0.5)
            pending = service.load_pending_face_labels(include_tiny_faces=True)
            service.accept_pending_face_labels([assignment.proposal_id for assignment in pending])

            detected = service.detect_faces_for_image(str(image_path))
            self.assertEqual([(0, 0, 32, 32)], [face.bbox for face in detected])

            updated = service.save_image_faces(
                str(image_path),
                [
                    EditableFaceInput(bbox=(0, 0, 32, 32), confidence=0.99),
                    EditableFaceInput(bbox=(36, 8, 72, 48), confidence=0.88),
                ],
                preserve_labels=True,
            )
            self.assertEqual(2, len(updated))
            self.assertEqual("Alice", updated[0].person_name)
            self.assertEqual("", updated[1].person_name)
            self.assertEqual([(0, 0, 32, 32), (36, 8, 72, 48)], [record.face_bbox for record in updated])

            cleared = service.save_image_faces(str(image_path), [], preserve_labels=True)
            self.assertEqual([], cleared)
            self.assertEqual([], service.load_image_faces(str(image_path), include_tiny_faces=True))

    def test_index_paths_persists_face_quality_metadata(self):
        class _Face:
            def __init__(self, image_path: str, bbox: tuple[int, int, int, int], confidence: float):
                self.image_path = image_path
                self.bbox = bbox
                self.confidence = confidence
                width = max(1, bbox[2] - bbox[0])
                height = max(1, bbox[3] - bbox[1])
                pattern = ((np.indices((height, width)).sum(axis=0) % 2) * 255).astype(np.uint8)
                self.crop = Image.fromarray(np.stack([pattern, pattern, pattern], axis=-1), mode="RGB")
                self.landmarks = ()

        class _Detector:
            def detect_faces(self, image_path):
                return [_Face(str(image_path), (0, 0, 32, 36), 0.52)]

        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "quality.jpg"
            checker = ((np.indices((80, 80)).sum(axis=0) % 2) * 255).astype(np.uint8)
            Image.fromarray(np.stack([checker, checker, checker], axis=-1), mode="RGB").save(image_path)
            service = FaceIndexService(
                detection_service=_Detector(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )

            service.index_paths([str(image_path)])

            records = service.load_image_faces(str(image_path), include_tiny_faces=True)
            self.assertEqual(1, len(records))
            self.assertEqual("review", records[0].quality_status)
            self.assertIn("review_confidence", records[0].quality_reasons)

    def test_save_image_faces_persists_quality_metadata(self):
        class _Face:
            def __init__(self, image_path: str, bbox: tuple[int, int, int, int]):
                self.image_path = image_path
                self.bbox = bbox
                self.confidence = 0.25
                self.crop = Image.new("RGB", (max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])), (120, 120, 120))

        class _Detector:
            def detect_query_face(self, image_path, query_bbox=None):
                return _Face(str(image_path), tuple(query_bbox or (0, 0, 20, 20)))

            def detect_faces(self, image_path):
                return [_Face(str(image_path), (0, 0, 20, 20))]

        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "editable-quality.jpg"
            Image.new("RGB", (96, 96), (120, 120, 120)).save(image_path)
            service = FaceIndexService(
                detection_service=_Detector(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )

            saved = service.save_image_faces(
                str(image_path),
                [EditableFaceInput(bbox=(0, 0, 20, 20), confidence=0.25)],
                preserve_labels=True,
            )

            self.assertEqual(1, len(saved))
            self.assertEqual("reject", saved[0].quality_status)
            self.assertIn("low_detector_score", saved[0].quality_reasons)

    def test_load_folder_review_images_backfills_legacy_quality_metadata(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "legacy.jpg"
            checker = ((np.indices((80, 80)).sum(axis=0) % 2) * 255).astype(np.uint8)
            Image.fromarray(np.stack([checker, checker, checker], axis=-1), mode="RGB").save(image_path)
            class _Detector:
                pass
            service = FaceIndexService(
                detection_service=_Detector(),
                embedding_service=FakeFaceEmbeddingService(),
                discovery_service=FakeDiscoveryService([str(image_path)]),
                db_path=root / "faces.sqlite3",
            )

            with sqlite3.connect(str(root / "faces.sqlite3")) as connection:
                connection.execute(
                    """
                    INSERT INTO face_index(
                        image_path, face_index, bbox_json, face_confidence, embedding,
                        quality_status, quality_score, quality_reasons_json, quality_revision,
                        mtime_ns, file_size
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(image_path),
                        0,
                        json.dumps([0, 0, 32, 36]),
                        0.52,
                        np.asarray([1.0, 0.0, 0.0], dtype=np.float32).tobytes(),
                        "clean",
                        1.0,
                        "[]",
                        0,
                        int(image_path.stat().st_mtime_ns),
                        int(image_path.stat().st_size),
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO face_scan_images(image_path, mtime_ns, file_size, face_count, image_width, image_height, indexed_at)
                    VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    """,
                    (
                        str(image_path),
                        int(image_path.stat().st_mtime_ns),
                        int(image_path.stat().st_size),
                        1,
                        80,
                        80,
                    ),
                )

            review = service.load_folder_review_images(str(root), include_tiny_faces=True)

            self.assertEqual(1, len(review))
            self.assertEqual("review", review[0].visible_faces[0].quality_status)
            refreshed = service.load_face_record(str(image_path), 0)
            self.assertIsNotNone(refreshed)
            self.assertEqual("review", refreshed.quality_status)
            self.assertIn("review_confidence", refreshed.quality_reasons)

    def test_load_folder_review_images_migrates_legacy_rotated_face_boxes_to_display_space(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "legacy-rotated.jpg"
            image = Image.new("RGB", (100, 60), (80, 90, 100))
            exif = image.getexif()
            exif[274] = 6
            image.save(image_path, exif=exif)

            class _Detector:
                pass

            service = FaceIndexService(
                detection_service=_Detector(),
                embedding_service=FakeFaceEmbeddingService(),
                discovery_service=FakeDiscoveryService([str(image_path)]),
                db_path=root / "faces.sqlite3",
            )

            with sqlite3.connect(str(root / "faces.sqlite3")) as connection:
                connection.execute(
                    """
                    INSERT INTO face_index(
                        image_path, face_index, bbox_json, face_confidence, embedding,
                        quality_status, quality_score, quality_reasons_json, quality_revision,
                        mtime_ns, file_size
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(image_path),
                        0,
                        json.dumps([0, 0, 20, 10]),
                        0.91,
                        np.asarray([1.0, 0.0, 0.0], dtype=np.float32).tobytes(),
                        "clean",
                        1.0,
                        "[]",
                        0,
                        int(image_path.stat().st_mtime_ns),
                        int(image_path.stat().st_size),
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO face_scan_images(image_path, mtime_ns, file_size, face_count, image_width, image_height, indexed_at)
                    VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    """,
                    (
                        str(image_path),
                        int(image_path.stat().st_mtime_ns),
                        int(image_path.stat().st_size),
                        1,
                        100,
                        60,
                    ),
                )

            review = service.load_folder_review_images(str(root), include_tiny_faces=True)

            self.assertEqual(1, len(review))
            self.assertEqual(60, review[0].image_width)
            self.assertEqual(100, review[0].image_height)
            self.assertEqual((50, 0, 60, 20), tuple(review[0].visible_faces[0].face_bbox))

            refreshed = service.load_face_record(str(image_path), 0)
            self.assertIsNotNone(refreshed)
            self.assertEqual((50, 0, 60, 20), tuple(refreshed.face_bbox))

    def test_detector_policy_rescue_on_no_faces_uses_fallback_detector(self):
        class _Face:
            def __init__(self, image_path: str, bbox: tuple[int, int, int, int], confidence: float = 0.95):
                self.image_path = image_path
                self.bbox = bbox
                self.confidence = confidence
                width = max(1, bbox[2] - bbox[0])
                height = max(1, bbox[3] - bbox[1])
                pattern = ((np.indices((height, width)).sum(axis=0) % 2) * 255).astype(np.uint8)
                self.crop = Image.fromarray(np.stack([pattern, pattern, pattern], axis=-1), mode="RGB")
                self.landmarks = ()

        class _PrimaryDetector:
            detector_id = "primary"
            def detect_faces(self, image_path):
                _ = image_path
                return []

        class _FallbackDetector:
            detector_id = "fallback"
            def detect_faces(self, image_path):
                return [_Face(str(image_path), (0, 0, 40, 44), 0.91)]

        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "cascade.jpg"
            Image.new("RGB", (96, 96), (50, 60, 70)).save(image_path)
            service = FaceIndexService(
                detection_service=_PrimaryDetector(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            service._build_detector_service = lambda detector_id: _FallbackDetector() if detector_id == "fallback" else None
            service.configure_cascade_options(detector_policy="rescue_on_no_faces", fallback_detector_id="fallback")

            faces = service.detect_faces_for_image(str(image_path), include_tiny_faces=True)

            self.assertEqual([(0, 0, 40, 44)], [face.bbox for face in faces])

    def test_search_and_cluster_respect_quality_gates_and_rerank(self):
        with TemporaryDirectory() as tmp:
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        image_path="clean.jpg",
                        face_index=0,
                        face_bbox=(0, 0, 40, 44),
                        face_confidence=0.90,
                        embedding=np.asarray([0.8, 0.2, 0.0], dtype=np.float32),
                        quality_status="clean",
                        quality_score=0.95,
                    ),
                    FaceIndexRecord(
                        image_path="review.jpg",
                        face_index=0,
                        face_bbox=(0, 0, 40, 44),
                        face_confidence=0.90,
                        embedding=np.asarray([0.99, 0.01, 0.0], dtype=np.float32),
                        quality_status="review",
                        quality_score=0.40,
                    ),
                ],
                mtime_ns=1,
                file_size=1,
                image_width=96,
                image_height=96,
                assess_quality=False,
            )
            service._save_person_prototype("Alice", np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32), similarity_threshold=0.2)

            default_results = service.search_by_person_name("Alice", include_tiny_faces=True)
            default_clusters = service.cluster_faces(num_clusters=2, include_tiny_faces=True)

            self.assertEqual(["clean.jpg"], [result.image_path for result in default_results])
            self.assertEqual({}, default_clusters)

            service.configure_recognition_options(
                search_quality_min="review",
                cluster_quality_min="review",
                rerank_policy="quality_score",
                rerank_top_n=2,
            )
            reranked_results = service.search_by_person_name("Alice", include_tiny_faces=True)
            all_clusters = service.cluster_faces(num_clusters=2, include_tiny_faces=True)

            self.assertEqual(["clean.jpg", "review.jpg"], [result.image_path for result in reranked_results])
            self.assertEqual(
                {"clean.jpg", "review.jpg"},
                {member.image_path for members in all_clusters.values() for member in members},
            )

    def test_prototype_quality_gate_and_auto_label_threshold_apply(self):
        with TemporaryDirectory() as tmp:
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        image_path="review.jpg",
                        face_index=0,
                        face_bbox=(0, 0, 40, 44),
                        face_confidence=0.90,
                        embedding=np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
                        quality_status="review",
                        quality_score=0.40,
                    )
                ],
                mtime_ns=1,
                file_size=1,
                image_width=96,
                image_height=96,
                assess_quality=False,
            )

            with self.assertRaisesRegex(ValueError, "prototype quality gate"):
                service.label_indexed_faces("Alice", [("review.jpg", 0)], similarity_threshold=0.5)

            service.configure_recognition_options(prototype_quality_min="review", auto_label_min_score=1.01)
            service.label_indexed_faces("Alice", [("review.jpg", 0)], similarity_threshold=0.5)
            assignments = service.auto_propagate_labels(include_tiny_faces=True)
            self.assertEqual([], assignments)

    def test_person_prototype_faces_can_be_loaded_pinned_removed_and_merged(self):
        with TemporaryDirectory() as tmp:
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        image_path="alice_a.jpg",
                        face_index=0,
                        face_bbox=(0, 0, 40, 44),
                        face_confidence=0.95,
                        embedding=np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
                        quality_status="clean",
                        quality_score=0.95,
                    ),
                    FaceIndexRecord(
                        image_path="alice_b.jpg",
                        face_index=0,
                        face_bbox=(4, 4, 44, 48),
                        face_confidence=0.94,
                        embedding=np.asarray([0.9, 0.1, 0.0], dtype=np.float32),
                        quality_status="clean",
                        quality_score=0.91,
                    ),
                    FaceIndexRecord(
                        image_path="bob.jpg",
                        face_index=0,
                        face_bbox=(8, 8, 48, 52),
                        face_confidence=0.93,
                        embedding=np.asarray([0.0, 1.0, 0.0], dtype=np.float32),
                        quality_status="clean",
                        quality_score=0.89,
                    ),
                ],
                mtime_ns=1,
                file_size=1,
                image_width=96,
                image_height=96,
                assess_quality=False,
            )
            service.label_indexed_faces("Alice", [("alice_a.jpg", 0), ("alice_b.jpg", 0)], similarity_threshold=0.55)
            service.label_indexed_faces("Bob", [("bob.jpg", 0)], similarity_threshold=0.60)

            prototype_faces = service.load_person_prototype_faces("Alice", include_tiny_faces=True)
            self.assertEqual(
                [("alice_a.jpg", 0), ("alice_b.jpg", 0)],
                [(face.image_path, face.face_index) for face in prototype_faces],
            )
            self.assertTrue(prototype_faces[0].pinned)

            service.pin_person_prototype_face("Alice", "alice_b.jpg", 0)
            pinned_faces = service.load_person_prototype_faces("Alice", include_tiny_faces=True)
            self.assertEqual("alice_b.jpg", pinned_faces[0].image_path)
            self.assertTrue(pinned_faces[0].pinned)

            service.remove_person_prototype_face("Alice", "alice_a.jpg", 0)
            remaining_faces = service.load_person_prototype_faces("Alice", include_tiny_faces=True)
            self.assertEqual([("alice_b.jpg", 0)], [(face.image_path, face.face_index) for face in remaining_faces])
            results = service.search_by_person_name("Alice", include_tiny_faces=True)
            self.assertGreaterEqual(len(results), 1)
            self.assertEqual("alice_b.jpg", results[0].image_path)

            service.accept_pending_face_labels([assignment.proposal_id for assignment in service.load_pending_face_labels(include_tiny_faces=True)])
            service.merge_person_identities("Alice", "Bob")
            self.assertIsNone(service.find_person_prototype("Alice"))
            merged_faces = service.load_person_prototype_faces("Bob", include_tiny_faces=True)
            self.assertEqual(
                {"alice_b.jpg", "bob.jpg"},
                {face.image_path for face in merged_faces},
            )
            merged_labels = service.list_face_labels(include_tiny_faces=True)
            self.assertIn(("Bob", "alice_b.jpg"), {(item.person_name, item.image_path) for item in merged_labels})

    def test_identity_duplicate_warnings_flags_similar_saved_prototypes(self):
        with TemporaryDirectory() as tmp:
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            service._save_person_prototype("Alice", np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32), similarity_threshold=0.55)
            service._save_person_prototype("Alicia", np.asarray([[0.99, 0.01, 0.0]], dtype=np.float32), similarity_threshold=0.55)

            warnings = service.identity_duplicate_warnings(similarity_threshold=0.95)

            self.assertIn("Alice", warnings)
            self.assertEqual("Alicia", warnings["Alice"][0][0])

    def test_face_folder_review_distinguishes_detected_no_faces_tiny_hidden_and_not_scanned(self):
        class _Face:
            def __init__(self, image_path: str, bbox: tuple[int, int, int, int]):
                self.image_path = image_path
                self.bbox = bbox
                self.confidence = 0.99
                self.crop = Image.new("RGB", (max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])), (255, 255, 255))

        class _Detector:
            def detect_query_face(self, image_path, query_bbox=None):
                _ = query_bbox
                return _Face(str(image_path), (0, 0, 40, 44))

            def detect_faces(self, image_path):
                name = Path(image_path).name
                if name == "detected.jpg":
                    return [_Face(str(image_path), (0, 0, 40, 44))]
                if name == "tiny.jpg":
                    return [_Face(str(image_path), (0, 0, 20, 20))]
                return []

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            detected = root / "detected.jpg"
            no_faces = root / "no_faces.jpg"
            tiny = root / "tiny.jpg"
            not_scanned = root / "not_scanned.jpg"
            for image_path in [detected, no_faces, tiny, not_scanned]:
                Image.new("RGB", (80, 60), (20, 30, 40)).save(image_path)
            service = FaceIndexService(
                detection_service=_Detector(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
            )

            service.index_paths([str(detected), str(no_faces), str(tiny)])

            scan_records = {record.image_path: record for record in service.load_scan_image_records(folder_prefix=str(root))}
            self.assertEqual({str(detected), str(no_faces), str(tiny)}, set(scan_records))
            self.assertEqual(1, scan_records[str(detected)].face_count)
            self.assertEqual(0, scan_records[str(no_faces)].face_count)
            self.assertEqual(1, scan_records[str(tiny)].face_count)

            review = {item.image_path: item for item in service.load_folder_review_images(str(root), include_tiny_faces=False)}
            self.assertEqual("detected", review[str(detected)].review_status)
            self.assertEqual(1, len(review[str(detected)].visible_faces))
            self.assertEqual("no_faces", review[str(no_faces)].review_status)
            self.assertEqual("tiny_hidden", review[str(tiny)].review_status)
            self.assertEqual(1, review[str(tiny)].hidden_face_count)
            self.assertEqual("not_scanned", review[str(not_scanned)].review_status)

            self.assertEqual(1, service.hide_faces([(str(detected), 0)]))
            self.assertEqual(0, service.hide_faces([(str(detected), 0)]))
            ignored_review = {
                item.image_path: item
                for item in service.load_folder_review_images(str(root), include_tiny_faces=False)
            }
            self.assertEqual("ignored_only", ignored_review[str(detected)].review_status)
            self.assertEqual(1, ignored_review[str(detected)].ignored_face_count)
            self.assertEqual(1, len(ignored_review[str(detected)].ignored_faces))
            self.assertEqual(1, service.unhide_faces([(str(detected), 0)]))
            self.assertEqual(0, service.unhide_faces([(str(detected), 0)]))

    def test_face_folder_review_uses_indexed_paths_when_candidate_snapshot_is_empty(self):
        class _Face:
            def __init__(self, image_path: str, bbox: tuple[int, int, int, int]):
                self.image_path = image_path
                self.bbox = bbox
                self.confidence = 0.99
                self.crop = Image.new("RGB", (max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])), (255, 255, 255))

        class _Detector:
            def detect_query_face(self, image_path, query_bbox=None):
                _ = query_bbox
                return _Face(str(image_path), (0, 0, 40, 44))

            def detect_faces(self, image_path):
                return [_Face(str(image_path), (0, 0, 40, 44))]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            detected = root / "detected.jpg"
            Image.new("RGB", (80, 60), (20, 30, 40)).save(detected)
            service = FaceIndexService(
                detection_service=_Detector(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
            )

            service.index_paths([str(detected)])
            review = service.load_folder_review_images(str(root), candidate_paths=[], include_tiny_faces=True)

            self.assertEqual([str(detected)], [item.image_path for item in review])
            self.assertEqual("detected", review[0].review_status)

    def test_face_folder_review_chunks_large_candidate_path_snapshots(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
            )
            candidate_paths = [str(root / f"image_{index:04d}.jpg") for index in range(1005)]

            review = service.load_folder_review_images(str(root), candidate_paths=candidate_paths, include_tiny_faces=True)

            self.assertEqual(1005, len(review))
            self.assertTrue(all(item.review_status == "not_scanned" for item in review))

    def test_face_folder_review_page_is_bounded_source_ordered_and_reports_next_offset(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
            )
            candidate_paths = [str(root / f"image_{index:04d}.jpg") for index in range(1005)]

            first = service.load_folder_review_image_page(
                str(root), candidate_paths=candidate_paths, offset=0, limit=999
            )
            second = service.load_folder_review_image_page(
                str(root), candidate_paths=candidate_paths, offset=500, limit=500
            )
            last = service.load_folder_review_image_page(
                str(root), candidate_paths=candidate_paths, offset=1000, limit=500
            )

            self.assertEqual(1005, first.total_count)
            self.assertEqual(500, len(first.items))
            self.assertEqual(500, first.next_offset)
            self.assertEqual(candidate_paths[:500], [item.image_path for item in first.items])
            self.assertEqual(candidate_paths[500:1000], [item.image_path for item in second.items])
            self.assertEqual(1000, second.next_offset)
            self.assertEqual(candidate_paths[1000:], [item.image_path for item in last.items])
            self.assertIsNone(last.next_offset)

    def test_face_folder_review_page_reuses_a_scoped_candidate_snapshot(self):
        with TemporaryDirectory() as tmp, TemporaryDirectory() as outside_tmp:
            root = Path(tmp)
            outside = Path(outside_tmp) / "outside.jpg"
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
            )
            candidate_paths = [str(root / f"image_{index:04d}.jpg") for index in range(1005)]
            candidate_paths.append(str(outside))
            normalize_calls: list[str] = []
            original_normalize = service._normalize_path_for_match
            service._normalize_path_for_match = lambda path: (  # type: ignore[method-assign]
                normalize_calls.append(str(path)) or original_normalize(path)
            )

            snapshot = service.prepare_folder_review_candidate_snapshot(
                str(root), candidate_paths=candidate_paths, scope_roots=[str(root)]
            )
            calls_after_prepare = len(normalize_calls)
            first = service.load_folder_review_image_page(
                str(root),
                candidate_paths=candidate_paths,
                scope_roots=[str(root)],
                offset=0,
                limit=500,
                _candidate_snapshot=snapshot,
            )
            second = service.load_folder_review_image_page(
                str(root),
                candidate_paths=candidate_paths,
                scope_roots=[str(root)],
                offset=500,
                limit=500,
                _candidate_snapshot=snapshot,
            )

            self.assertEqual(1005, first.total_count)
            self.assertEqual(1005, second.total_count)
            self.assertEqual(candidate_paths[:500], [item.image_path for item in first.items])
            self.assertEqual(candidate_paths[500:1000], [item.image_path for item in second.items])
            self.assertNotIn(str(outside), snapshot.source_paths)
            self.assertLess(len(normalize_calls) - calls_after_prepare, 16)

    def test_face_folder_review_candidate_snapshot_rejects_a_symlink_scope_escape(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "selected"
            outside = Path(tmp) / "outside"
            root.mkdir()
            outside.mkdir()
            escape = root / "escape"
            try:
                escape.symlink_to(outside, target_is_directory=True)
            except OSError as error:
                self.skipTest(f"Symlinks are unavailable for this test: {error}")
            inside = root / "inside.jpg"
            escaped = escape / "outside.jpg"
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
            )

            snapshot = service.prepare_folder_review_candidate_snapshot(
                str(root),
                candidate_paths=[str(inside), str(escaped)],
                scope_roots=[str(root)],
            )
            page = service.load_folder_review_image_page(
                str(root),
                candidate_paths=[str(inside), str(escaped)],
                scope_roots=[str(root)],
                _candidate_snapshot=snapshot,
            )

            self.assertEqual((str(inside),), snapshot.source_paths)
            self.assertEqual([str(inside)], [item.image_path for item in page.items])

    def test_animal_bundle_status_reports_missing_and_ready_states(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("app.services.face_search.ort", object()):
                ready, message = inspect_animal_face_bundle(root, "dog")
                self.assertFalse(ready)
                self.assertIn("Missing Dog model bundle directory", message)

                bundle_dir = root / "dog"
                bundle_dir.mkdir(parents=True, exist_ok=True)
                (bundle_dir / "detector.onnx").write_bytes(b"detector")
                (bundle_dir / "embedder.onnx").write_bytes(b"embedder")
                (bundle_dir / "metadata.json").write_text(
                    json.dumps(
                        {
                            "display_name": "Dog",
                            "detector": {
                                "input_name": "images",
                                "input_size": [320, 320],
                                "output_boxes_name": "boxes",
                                "output_scores_name": "scores",
                                "mean": [0.0, 0.0, 0.0],
                                "std": [255.0, 255.0, 255.0],
                            },
                            "embedder": {
                                "input_name": "input",
                                "input_size": [160, 160],
                                "output_name": "embedding",
                                "mean": [0.5, 0.5, 0.5],
                                "std": [0.5, 0.5, 0.5],
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                ready, message = inspect_animal_face_bundle(root, "dog")
                self.assertTrue(ready)
                self.assertIn("Dog bundle ready", message)

    def test_face_bundle_discovery_lists_builtin_and_custom_components(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            detector_dir = root / "human" / "detectors" / "yolo_face"
            embedder_dir = root / "human" / "embedders" / "arcface_small"
            detector_dir.mkdir(parents=True, exist_ok=True)
            embedder_dir.mkdir(parents=True, exist_ok=True)
            (detector_dir / "detector.onnx").write_bytes(b"detector")
            (embedder_dir / "embedder.onnx").write_bytes(b"embedder")
            (detector_dir / "metadata.json").write_text(
                json.dumps(
                    {
                        "display_name": "YOLO Face",
                        "backend_family": "yolo",
                        "supported_modes": ["human"],
                        "input_name": "images",
                        "input_size": [320, 320],
                        "output_boxes_name": "boxes",
                        "output_scores_name": "scores",
                        "mean": [0.0, 0.0, 0.0],
                        "std": [255.0, 255.0, 255.0],
                    }
                ),
                encoding="utf-8",
            )
            (embedder_dir / "metadata.json").write_text(
                json.dumps(
                    {
                        "display_name": "ArcFace Small",
                        "supported_modes": ["human"],
                        "input_name": "input",
                        "input_size": [160, 160],
                        "output_name": "embedding",
                        "mean": [0.5, 0.5, 0.5],
                        "std": [0.5, 0.5, 0.5],
                    }
                ),
                encoding="utf-8",
            )

            detector_ids = [item_id for item_id, _label in face_detector_choices(root, "human")]
            embedder_ids = [item_id for item_id, _label in face_embedder_choices(root, "human")]

            self.assertIn(BUILTIN_HUMAN_DETECTOR_ID, detector_ids)
            self.assertIn("yolo_face", detector_ids)
            self.assertIn(BUILTIN_HUMAN_EMBEDDER_ID, embedder_ids)
            self.assertIn("arcface_small", embedder_ids)

    def test_bundled_human_catalog_exposes_curated_models_without_external_root(self):
        detector_ids = [item_id for item_id, _label in face_detector_choices("", "human")]
        embedder_ids = [item_id for item_id, _label in face_embedder_choices("", "human")]

        self.assertIn(BUILTIN_HUMAN_DETECTOR_ID, detector_ids)
        self.assertIn("scrfd_2.5g_kps", detector_ids)
        self.assertIn("yolo5face_n", detector_ids)
        self.assertIn("yunet_2026may", detector_ids)
        self.assertIn("yunet_2023mar", detector_ids)
        self.assertIn("yunet_2023mar_int8bq", detector_ids)
        self.assertIn(BUILTIN_HUMAN_EMBEDDER_ID, embedder_ids)
        self.assertIn("mobilefacenet_arcface", embedder_ids)
        self.assertIn("arcface_r100_glint360k", embedder_ids)
        self.assertIn("arcface_r50", embedder_ids)
        self.assertIn("adaface_r100", embedder_ids)
        self.assertIn("sface_2021dec", embedder_ids)
        self.assertIn("sface_2021dec_int8bq", embedder_ids)
        self.assertEqual("YOLO5Face Nano", resolve_face_detector_bundle("", "human", "yolo5face_n").display_name)
        self.assertEqual("ArcFace R50", resolve_face_embedder_bundle("", "human", "arcface_r50").display_name)

    def test_default_gpu_face_pipeline_activates_only_when_both_components_are_ready(self):
        with TemporaryDirectory() as tmp, patch.object(
            face_search_module,
            "face_model_runtime_root_dir",
            return_value=Path(tmp),
        ), patch.object(ModelAssetService, "local_cache_present", return_value=True):
            desired = (
                face_search_module.DEFAULT_HUMAN_FACE_DETECTOR_ID,
                face_search_module.DEFAULT_HUMAN_FACE_EMBEDDER_ID,
            )
            self.assertEqual("latest_gpu", face_search_module.DEFAULT_HUMAN_FACE_PROFILE_ID)
            self.assertEqual(
                (BUILTIN_HUMAN_DETECTOR_ID, BUILTIN_HUMAN_EMBEDDER_ID),
                face_search_module.resolve_ready_face_pipeline_ids("", "human", *desired),
            )

            catalog_root = Path(__file__).resolve().parents[1] / "face_model_assets" / "human"
            detector_dir = Path(tmp) / "human" / "detectors" / desired[0]
            detector_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(catalog_root / "detectors" / desired[0] / "metadata.json", detector_dir / "metadata.json")
            (detector_dir / "detector.onnx").write_bytes(b"detector")

            # A partial pack never becomes the active pipeline.
            self.assertEqual(
                (BUILTIN_HUMAN_DETECTOR_ID, BUILTIN_HUMAN_EMBEDDER_ID),
                face_search_module.resolve_ready_face_pipeline_ids("", "human", *desired),
            )

            embedder_dir = Path(tmp) / "human" / "embedders" / desired[1]
            embedder_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(catalog_root / "embedders" / desired[1] / "metadata.json", embedder_dir / "metadata.json")
            (embedder_dir / "embedder.onnx").write_bytes(b"embedder")
            self.assertEqual(
                desired,
                face_search_module.resolve_ready_face_pipeline_ids("", "human", *desired),
            )

    def test_missing_bundled_face_models_route_to_managed_installer_without_internal_paths(self):
        with TemporaryDirectory() as tmp, patch.object(
            face_search_module,
            "face_model_runtime_root_dir",
            return_value=Path(tmp) / "managed-face-models",
        ):
            detector = resolve_face_detector_bundle("", "human", "scrfd_10g_kps")
            embedder = resolve_face_embedder_bundle("", "human", "arcface_r100_glint360k")

        self.assertFalse(detector.available)
        self.assertFalse(embedder.available)
        for message in (detector.availability_message, embedder.availability_message):
            self.assertIn("Settings > Face Models", message)
            self.assertIn("managed-face-models", message)
            self.assertNotIn("_internal", message)
            self.assertNotIn("detector.onnx in", message)
            self.assertNotIn("embedder.onnx in", message)

    def test_face_choice_labels_include_cpu_gpu_tags(self):
        detector_labels = {item_id: label for item_id, label in face_detector_choices("", "human")}
        embedder_labels = {item_id: label for item_id, label in face_embedder_choices("", "human")}

        self.assertIn("[CPU/GPU]", detector_labels[BUILTIN_HUMAN_DETECTOR_ID])
        self.assertIn("[GPU]", detector_labels["scrfd_10g_kps"])
        self.assertIn("[CPU/GPU]", detector_labels["scrfd_500m_kps"])
        self.assertIn("[CPU/GPU]", detector_labels["scrfd_2.5g_kps"])
        self.assertIn("[CPU]", detector_labels["yunet_2026may"])
        self.assertIn("[GPU]", embedder_labels["arcface_r100_glint360k"])
        self.assertIn("[CPU/GPU]", embedder_labels[BUILTIN_HUMAN_EMBEDDER_ID])
        self.assertIn("[GPU]", embedder_labels["adaface_r100"])
        self.assertIn("[CPU/GPU]", embedder_labels["arcface_r50"])
        self.assertIn("[CPU/GPU]", embedder_labels["mobilefacenet_arcface"])
        self.assertIn("[CPU]", embedder_labels["sface_2021dec"])
        self.assertIn("[CPU]", embedder_labels["sface_2021dec_int8bq"])

    def test_direct_external_scrfd_and_arcface_files_are_marked_downloaded(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            detector_path = root / "scrfd_10g_gnkps_fp32.onnx"
            embedder_path = root / "glintr100.onnx"
            detector_path.write_bytes(b"detector")
            embedder_path.write_bytes(b"embedder")

            with patch("app.services.face_search.face_model_runtime_root_dir", return_value=root / "managed"):
                detector = resolve_face_detector_bundle(root, "human", "scrfd_10g_kps")
                embedder = resolve_face_embedder_bundle(root, "human", "arcface_r100_glint360k")
                detector_labels = dict(face_detector_choices(root, "human"))
                embedder_labels = dict(face_embedder_choices(root, "human"))

        self.assertTrue(detector.available)
        self.assertTrue(embedder.available)
        self.assertEqual(detector_path, detector.detector_path)
        self.assertEqual(embedder_path, embedder.embedder_path)
        self.assertIn("Downloaded", detector_labels["scrfd_10g_kps"])
        self.assertIn("Downloaded", embedder_labels["arcface_r100_glint360k"])

    def test_nested_external_scrfd_and_arcface_files_are_discovered_without_copying(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "vendor-cache" / "models"
            model_dir.mkdir(parents=True)
            detector_path = model_dir / "custom-scrfd-2.5g-release.onnx"
            embedder_path = model_dir / "custom-arcface-r50-release.onnx"
            detector_path.write_bytes(b"detector")
            embedder_path.write_bytes(b"embedder")

            with patch("app.services.face_search.face_model_runtime_root_dir", return_value=root / "managed"):
                detector = resolve_face_detector_bundle(root, "human", "scrfd_2.5g_kps")
                embedder = resolve_face_embedder_bundle(root, "human", "arcface_r50")

        self.assertTrue(detector.available)
        self.assertTrue(embedder.available)
        self.assertEqual(detector_path, detector.detector_path)
        self.assertEqual(embedder_path, embedder.embedder_path)
        self.assertEqual("external", detector.source_kind)
        self.assertEqual("external", embedder.source_kind)

    def test_selected_face_model_profile_recognizes_latest_gpu_and_opencv_cpu(self):
        self.assertEqual(
            "latest_gpu",
            face_search_module.selected_face_model_profile(
                "human",
                "scrfd_10g_kps",
                "arcface_r100_glint360k",
                score_threshold=0.35,
                max_detections=50,
            ),
        )
        self.assertEqual(
            "opencv_cpu",
            face_search_module.selected_face_model_profile(
                "human",
                "yunet_2026may",
                "sface_2021dec",
                score_threshold=0.35,
                max_detections=50,
            ),
        )

    def test_managed_face_model_root_overrides_metadata_only_catalog(self):
        with TemporaryDirectory() as tmp:
            managed_root = Path(tmp)
            detector_dir = managed_root / "human" / "detectors" / "scrfd_2.5g_kps"
            embedder_dir = managed_root / "human" / "embedders" / "arcface_r50"
            detector_dir.mkdir(parents=True, exist_ok=True)
            embedder_dir.mkdir(parents=True, exist_ok=True)
            bundled_root = Path(__file__).resolve().parents[1] / "face_model_assets"
            shutil.copyfile(
                bundled_root / "human" / "detectors" / "scrfd_2.5g_kps" / "metadata.json",
                detector_dir / "metadata.json",
            )
            shutil.copyfile(
                bundled_root / "human" / "embedders" / "arcface_r50" / "metadata.json",
                embedder_dir / "metadata.json",
            )
            (detector_dir / "detector.onnx").write_bytes(b"detector")
            (embedder_dir / "embedder.onnx").write_bytes(b"embedder")
            with patch("app.services.face_search.face_model_runtime_root_dir", return_value=managed_root):
                detector_bundle = resolve_face_detector_bundle("", "human", "scrfd_2.5g_kps")
                embedder_bundle = resolve_face_embedder_bundle("", "human", "arcface_r50")
            self.assertTrue(detector_bundle.available)
            self.assertEqual("managed", detector_bundle.source_kind)
            self.assertTrue(embedder_bundle.available)
            self.assertEqual("managed", embedder_bundle.source_kind)

    def test_blank_face_model_root_does_not_treat_the_working_directory_as_external_models(self):
        with TemporaryDirectory() as tmp, patch.object(
            face_search_module,
            "face_model_runtime_root_dir",
            return_value=Path(tmp) / "managed",
        ):
            self.assertIsNone(face_search_module.face_model_root_dir(""))
            roots = face_search_module.face_model_candidate_roots("")

        self.assertNotIn("external", [source_kind for source_kind, _path in roots])

    def test_face_model_installer_inventory_reflects_managed_cache(self):
        with TemporaryDirectory() as tmp:
            fake_settings = SimpleNamespace(cache_dir=Path(tmp))
            installer = FaceModelInstaller(settings=fake_settings)
            initial = {item.bundle_id: item for item in installer.inventory()}
            self.assertFalse(initial["scrfd_500m_kps"].installed)
            self.assertFalse(initial["mobilefacenet_arcface"].installed)
            self.assertFalse(initial["arcface_r100_glint360k"].installed)
            self.assertFalse(initial["sface_2021dec"].installed)
            self.assertFalse(initial["scrfd_2.5g_kps"].installed)
            self.assertFalse(initial["yunet_2026may"].installed)
            bundle_dir = installer.bundle_dir("scrfd_2.5g_kps")
            bundle_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(
                Path(__file__).resolve().parents[1] / "face_model_assets" / "human" / "detectors" / "scrfd_2.5g_kps" / "metadata.json",
                bundle_dir / "metadata.json",
            )
            (bundle_dir / "detector.onnx").write_bytes(b"detector")
            yunet_dir = installer.bundle_dir("yunet_2026may")
            yunet_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(
                Path(__file__).resolve().parents[1] / "face_model_assets" / "human" / "detectors" / "yunet_2026may" / "metadata.json",
                yunet_dir / "metadata.json",
            )
            (yunet_dir / "detector.onnx").write_bytes(b"yunet")
            refreshed = {item.bundle_id: item for item in installer.inventory()}
            self.assertTrue(refreshed["scrfd_2.5g_kps"].installed)
            self.assertGreater(refreshed["scrfd_2.5g_kps"].size_bytes, 0)
            self.assertTrue(refreshed["yunet_2026may"].installed)
            self.assertGreater(refreshed["yunet_2026may"].size_bytes, 0)
            restarted = FaceModelInstaller(settings=fake_settings)
            after_restart = {item.bundle_id: item for item in restarted.inventory()}
            self.assertTrue(after_restart["scrfd_2.5g_kps"].installed)
            self.assertTrue(after_restart["yunet_2026may"].installed)

    def test_face_model_installer_recovers_missing_bundle_from_verified_download_cache(self):
        with TemporaryDirectory() as tmp:
            installer = FaceModelInstaller(settings=SimpleNamespace(cache_dir=Path(tmp)))
            payload = b"recoverable-yunet-payload"
            payload_sha = hashlib.sha256(payload).hexdigest()
            cached = installer.download_cache_dir() / f"{payload_sha[:16]}-yunet.onnx"
            cached.write_bytes(payload)
            installer._set_bundle_present("yunet_2026may")

            with patch.object(
                face_model_installer_module,
                "_RECOVERY_RECIPES",
                {"yunet_2026may": ((payload_sha, "yunet.onnx", None),)},
            ), patch("app.services.face_model_installer.urllib.request.urlopen") as urlopen:
                result = installer.recover_managed_models()

            self.assertEqual(("yunet_2026may",), result.restored)
            self.assertEqual((), result.failures)
            self.assertTrue(installer._bundle_installed("yunet_2026may"))
            self.assertTrue((installer.bundle_dir("yunet_2026may") / "detector.onnx").is_file())
            urlopen.assert_not_called()

    def test_face_model_installer_promotes_complete_interrupted_bundle(self):
        with TemporaryDirectory() as tmp:
            installer = FaceModelInstaller(settings=SimpleNamespace(cache_dir=Path(tmp)))
            target = installer.bundle_dir("yunet_2026may")
            staging = target.parent / ".yunet_2026may.test.installing"
            staging.mkdir(parents=True)
            installer._copy_catalog_metadata("yunet_2026may", staging)
            payload = staging / "detector.onnx"
            payload.write_bytes(b"complete-staged-model")
            installer._write_install_record(payload, bundle_id="yunet_2026may")

            result = installer.recover_managed_models()

            self.assertEqual(("yunet_2026may",), result.promoted_interrupted)
            self.assertTrue((target / "detector.onnx").is_file())
            self.assertFalse(staging.exists())

    def test_face_model_promotion_recovers_both_directory_switch_boundaries(self):
        class _ProcessExit(BaseException):
            pass

        for crash_boundary in ("previous_staged", "target_published"):
            with self.subTest(boundary=crash_boundary), TemporaryDirectory() as tmp:
                settings = SimpleNamespace(cache_dir=Path(tmp))
                installer = FaceModelInstaller(settings=settings)
                target = installer.bundle_dir("yunet_2026may")
                target.mkdir(parents=True)
                installer._copy_catalog_metadata("yunet_2026may", target)
                old_payload = target / "detector.onnx"
                old_payload.write_bytes(b"old-verified-model")
                installer._write_install_record(old_payload, bundle_id="yunet_2026may")
                staging = target.parent / ".yunet_2026may.boundary.installing"
                staging.mkdir()
                installer._copy_catalog_metadata("yunet_2026may", staging)
                new_payload = staging / "detector.onnx"
                new_payload.write_bytes(b"new-verified-model")
                installer._write_install_record(new_payload, bundle_id="yunet_2026may")

                def _exit_at(name, *_args):
                    if name == crash_boundary:
                        raise _ProcessExit(name)

                with patch.object(installer, "_promotion_checkpoint", side_effect=_exit_at):
                    with self.assertRaises(_ProcessExit):
                        installer._promote_bundle_directory(staging, target)

                restarted = FaceModelInstaller(settings=settings)
                first = restarted.recover_managed_models()
                second = restarted.recover_managed_models()
                self.assertEqual((), first.failures)
                self.assertEqual((), second.failures)
                self.assertEqual(b"new-verified-model", (target / "detector.onnx").read_bytes())
                self.assertEqual([], list(target.parent.glob(".yunet_2026may.*.previous")))
                self.assertFalse(staging.exists())

    def test_face_model_installer_respects_manual_delete_during_recovery(self):
        with TemporaryDirectory() as tmp:
            installer = FaceModelInstaller(settings=SimpleNamespace(cache_dir=Path(tmp)))
            payload = b"recoverable-yunet-payload"
            payload_sha = hashlib.sha256(payload).hexdigest()
            cached = installer.download_cache_dir() / f"{payload_sha[:16]}-yunet.onnx"
            cached.write_bytes(payload)
            installer._set_bundle_deleted("yunet_2026may")

            with patch.object(
                face_model_installer_module,
                "_RECOVERY_RECIPES",
                {"yunet_2026may": ((payload_sha, "yunet.onnx", None),)},
            ):
                result = installer.recover_managed_models()

            self.assertEqual((), result.restored)
            self.assertFalse(installer.bundle_dir("yunet_2026may").exists())

    def test_face_model_installer_reports_missing_bundle_when_no_local_recovery_source_exists(self):
        with TemporaryDirectory() as tmp:
            installer = FaceModelInstaller(settings=SimpleNamespace(cache_dir=Path(tmp)))
            installer._set_bundle_present("yunet_2026may")

            result = installer.recover_managed_models()

            self.assertEqual((), result.restored)
            self.assertIn("yunet_2026may", result.unavailable)
            self.assertFalse(installer.bundle_dir("yunet_2026may").exists())

    def test_face_model_installer_uses_pyinstaller_bundle_root_for_catalog(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            meipass = root / "_internal"
            source = meipass / "face_model_assets" / "human" / "embedders" / "arcface_r100_glint360k" / "metadata.json"
            source.parent.mkdir(parents=True)
            source.write_text('{"display_name": "Packaged ArcFace"}', encoding="utf-8")
            installer = FaceModelInstaller(settings=SimpleNamespace(cache_dir=root / "cache"))

            with patch.object(sys, "_MEIPASS", str(meipass), create=True):
                self.assertEqual(meipass / "face_model_assets", installer.bundled_catalog_root())
                target = installer.bundle_dir("arcface_r100_glint360k")
                target.mkdir(parents=True)
                installer._copy_catalog_metadata("arcface_r100_glint360k", target)

            self.assertEqual(source.read_text(encoding="utf-8"), (target / "metadata.json").read_text(encoding="utf-8"))

    def test_face_model_installer_rejects_incomplete_payload_only_bundle(self):
        with TemporaryDirectory() as tmp:
            installer = FaceModelInstaller(settings=SimpleNamespace(cache_dir=Path(tmp)))
            bundle_dir = installer.bundle_dir("arcface_r100_glint360k")
            bundle_dir.mkdir(parents=True)
            (bundle_dir / "embedder.onnx").write_bytes(b"embedder")

            self.assertFalse(installer._bundle_installed("arcface_r100_glint360k"))
            inventory = {item.bundle_id: item for item in installer.inventory()}
            self.assertFalse(inventory["arcface_r100_glint360k"].installed)
            self.assertEqual("install required", inventory["arcface_r100_glint360k"].status)

    def test_face_model_installer_install_edge_installs_all_variants(self):
        with TemporaryDirectory() as tmp:
            fake_settings = SimpleNamespace(cache_dir=Path(tmp))
            installer = FaceModelInstaller(settings=fake_settings)
            installed: list[tuple[str, str]] = []

            def fake_download(url, sha256, filename, *, progress=None, cancel_check=None, progress_prefix):
                temp_root = Path(tmp) / f"download-{filename}"
                temp_root.mkdir(parents=True, exist_ok=True)
                payload = temp_root / filename
                payload.write_bytes(f"{url}\n{sha256}\n{filename}".encode("utf-8"))
                return payload, temp_root

            def fake_install(archive_path, *, member_name, bundle_id, output_name):
                _ = archive_path
                installed.append((bundle_id, member_name))
                bundle_dir = installer.bundle_dir(bundle_id)
                bundle_dir.mkdir(parents=True, exist_ok=True)
                (bundle_dir / output_name).write_text(member_name, encoding="utf-8")

            with patch.object(installer, "_download_to_temp", side_effect=fake_download), patch.object(
                installer,
                "_install_zip_member",
                side_effect=fake_install,
            ):
                result = installer.install_edge()

            self.assertEqual(("scrfd_500m_kps", "mobilefacenet_arcface"), result)
            self.assertEqual(
                [
                    ("scrfd_500m_kps", "det_500m.onnx"),
                    ("mobilefacenet_arcface", "w600k_mbf.onnx"),
                ],
                installed,
            )

    def test_face_model_installer_install_yunet_installs_all_variants(self):
        with TemporaryDirectory() as tmp:
            fake_settings = SimpleNamespace(cache_dir=Path(tmp))
            installer = FaceModelInstaller(settings=fake_settings)
            installed: list[str] = []

            def fake_download(url, sha256, filename, *, progress=None, cancel_check=None, progress_prefix):
                temp_root = Path(tmp) / f"download-{filename}"
                temp_root.mkdir(parents=True, exist_ok=True)
                payload = temp_root / filename
                payload.write_bytes(f"{url}\n{sha256}\n{filename}".encode("utf-8"))
                return payload, temp_root

            def fake_install(payload_path, *, bundle_id, output_name):
                installed.append(bundle_id)
                bundle_dir = installer.bundle_dir(bundle_id)
                bundle_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(payload_path, bundle_dir / output_name)

            with patch.object(installer, "_download_to_temp", side_effect=fake_download), patch.object(
                installer,
                "_install_payload_file",
                side_effect=fake_install,
            ):
                result = installer.install_yunet()

            self.assertEqual(("yunet_2026may", "yunet_2023mar", "yunet_2023mar_int8bq"), result)
            self.assertEqual(["yunet_2026may", "yunet_2023mar", "yunet_2023mar_int8bq"], installed)

    def test_face_model_installer_install_accuracy_and_max_accuracy(self):
        with TemporaryDirectory() as tmp:
            fake_settings = SimpleNamespace(cache_dir=Path(tmp))
            installer = FaceModelInstaller(settings=fake_settings)
            installed: list[str] = []

            def fake_download(url, sha256, filename, *, progress=None, cancel_check=None, progress_prefix):
                temp_root = Path(tmp) / f"download-{filename}"
                temp_root.mkdir(parents=True, exist_ok=True)
                payload = temp_root / filename
                payload.write_bytes(f"{url}\n{sha256}\n{filename}\n{progress_prefix}".encode("utf-8"))
                return payload, temp_root

            def fake_install(payload_path, *, bundle_id, output_name):
                installed.append(bundle_id)
                bundle_dir = installer.bundle_dir(bundle_id)
                bundle_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(payload_path, bundle_dir / output_name)
                installer._copy_catalog_metadata(bundle_id, bundle_dir)

            with patch.object(installer, "_download_to_temp", side_effect=fake_download), patch.object(
                installer,
                "_install_payload_file",
                side_effect=fake_install,
            ):
                accuracy = installer.install_accuracy()
                max_accuracy = installer.install_max_accuracy()

            self.assertEqual(("scrfd_10g_kps", "adaface_r100"), accuracy)
            self.assertEqual(("scrfd_34gf_kps", "adaface_r100"), max_accuracy)
            self.assertEqual(
                ["scrfd_10g_kps", "adaface_r100", "scrfd_34gf_kps"],
                installed,
            )

    def test_face_model_download_cache_prevents_duplicate_network_fetch(self):
        class _Response:
            def __init__(self, payload: bytes):
                self._stream = io.BytesIO(payload)
                self.headers = {"Content-Length": str(len(payload))}
                self.status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self, size=-1):
                return self._stream.read(size)

        with TemporaryDirectory() as tmp:
            payload = b"verified face model archive"
            expected_sha = hashlib.sha256(payload).hexdigest()
            installer = FaceModelInstaller(settings=SimpleNamespace(cache_dir=Path(tmp)))
            with patch(
                "app.services.face_model_installer.urllib.request.urlopen",
                return_value=_Response(payload),
            ) as urlopen:
                first_path, first_temp = installer._download_to_temp(
                    "https://example.invalid/model.bin",
                    expected_sha,
                    "model.bin",
                    progress_prefix="Downloading test model",
                )
                second_path, second_temp = installer._download_to_temp(
                    "https://example.invalid/model.bin",
                    expected_sha,
                    "model.bin",
                    progress_prefix="Downloading test model",
                )

            self.assertEqual(payload, first_path.read_bytes())
            self.assertEqual(payload, second_path.read_bytes())
            self.assertEqual(1, urlopen.call_count)
            self.assertTrue(list((Path(tmp) / "face_model_downloads").glob("*.verified.json")))
            shutil.rmtree(first_temp)
            shutil.rmtree(second_temp)

    def test_face_model_download_cache_clear_is_scoped_and_reports_freed_bytes(self):
        with TemporaryDirectory() as tmp:
            cache_root = Path(tmp)
            installer = FaceModelInstaller(settings=SimpleNamespace(cache_dir=cache_root))
            download_cache = installer.download_cache_dir()
            first = download_cache / "archive.bin"
            second = download_cache / "archive.bin.verified.json"
            first.write_bytes(b"archive")
            second.write_bytes(b"metadata")
            installed = installer.bundle_dir("scrfd_500m_kps") / "detector.onnx"
            installed.parent.mkdir(parents=True, exist_ok=True)
            installed.write_bytes(b"installed")

            removed, freed_bytes, failures = installer.clear_download_cache()

            self.assertEqual((), failures)
            self.assertEqual(2, len(removed))
            self.assertEqual(len(b"archive") + len(b"metadata"), freed_bytes)
            self.assertEqual([], list(download_cache.iterdir()))
            self.assertEqual(b"installed", installed.read_bytes())

    def test_model_download_recovery_repairs_stale_huggingface_revision_pointer(self):
        with TemporaryDirectory() as tmp:
            cache_root = Path(tmp) / "cache"
            settings = SimpleNamespace(cache_dir=cache_root, base_dir=Path(tmp))
            service = ModelDownloadService(settings=settings)
            repo_dir = cache_root / "huggingface" / "hub" / "models--openai--clip-vit-base-patch32"
            snapshot = repo_dir / "snapshots" / "complete-local"
            snapshot.mkdir(parents=True)
            for filename in ("config.json", "preprocessor_config.json", "model.safetensors", "tokenizer.json"):
                (snapshot / filename).write_bytes(b"ready")
            refs = repo_dir / "refs"
            refs.mkdir()
            (refs / "main").write_text("missing-revision", encoding="utf-8")

            result = service.recover_cached_models()

            self.assertIn("clip", result.complete_models)
            self.assertEqual(("clip",), result.repaired_revisions)
            self.assertEqual("complete-local", (refs / "main").read_text(encoding="utf-8"))
            self.assertTrue(service.assets.local_cache_present("clip", require_text=True))

    def test_facenet_cache_readiness_rejects_zero_byte_checkpoint(self):
        for relative_dir in (Path("torch/checkpoints"), Path("torch/hub/checkpoints")):
            with self.subTest(relative_dir=relative_dir), TemporaryDirectory() as tmp:
                root = Path(tmp)
                service = ModelAssetService(
                    settings=SimpleNamespace(cache_dir=root / "cache", base_dir=root),
                    extra_roots=(),
                )
                checkpoint = root / "cache" / relative_dir / "20180402-114759-vggface2.pt"
                checkpoint.parent.mkdir(parents=True)
                checkpoint.write_bytes(b"")
                self.assertFalse(service.local_cache_present("facenet"))
                checkpoint.write_bytes(b"weights")
                self.assertTrue(service.local_cache_present("facenet"))

    def test_facenet_pytorch_checkpoint_is_reused_without_a_second_download(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = SimpleNamespace(cache_dir=root / "cache", base_dir=root)
            checkpoint = root / "cache" / "torch" / "checkpoints" / "20180402-114759-vggface2.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"cached-facenet-weights")
            service = ModelDownloadService(settings=settings)

            with patch.object(
                service,
                "_load_and_verify",
                side_effect=AssertionError("the existing facenet-pytorch checkpoint must be reused"),
            ):
                result = service.acquire([ModelDownloadItem("facenet")])

            self.assertEqual((), result.downloaded)
            self.assertEqual(("facenet:text=0",), result.reused)
            self.assertEqual(len(b"cached-facenet-weights"), result.cache_bytes_before)
            self.assertEqual(result.cache_bytes_before, result.cache_bytes_after)

    def test_face_embedder_never_downloads_weights_implicitly(self):
        fake_assets = SimpleNamespace(local_cache_present=lambda _name: False)
        policy = ExecutionPolicy(
            preferred_mode="cpu",
            effective_mode="cpu",
            torch_device="cpu",
            onnx_provider="CPUExecutionProvider",
        )
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=False), patch.object(
            face_search_module,
            "get_settings",
            return_value=SimpleNamespace(cache_dir=Path(tmp)),
        ), patch.object(face_search_module, "ModelAssetService", return_value=fake_assets), patch.object(
            face_search_module,
            "InceptionResnetV1",
        ) as inception:
            service = face_search_module.FaceEmbeddingService(execution_policy=policy)
            self.assertFalse(service.is_ready())
            self.assertIn("Settings > Face Models", service.readiness_message())
            with self.assertRaisesRegex(RuntimeError, "Settings > Face Models"):
                service._get_model()
            inception.assert_not_called()

    def test_face_model_installer_install_latest_gpu_and_sface(self):
        with TemporaryDirectory() as tmp:
            fake_settings = SimpleNamespace(cache_dir=Path(tmp))
            installer = FaceModelInstaller(settings=fake_settings)
            zip_installed: list[tuple[str, str]] = []
            payload_installed: list[str] = []

            def fake_download(url, sha256, filename, *, progress=None, cancel_check=None, progress_prefix):
                temp_root = Path(tmp) / f"download-{filename}"
                temp_root.mkdir(parents=True, exist_ok=True)
                payload = temp_root / filename
                payload.write_bytes(f"{url}\n{sha256}\n{filename}\n{progress_prefix}".encode("utf-8"))
                return payload, temp_root

            def fake_zip_install(archive_path, *, member_name, bundle_id, output_name):
                _ = archive_path
                zip_installed.append((bundle_id, member_name))
                bundle_dir = installer.bundle_dir(bundle_id)
                bundle_dir.mkdir(parents=True, exist_ok=True)
                (bundle_dir / output_name).write_text(member_name, encoding="utf-8")

            def fake_payload_install(payload_path, *, bundle_id, output_name):
                payload_installed.append(bundle_id)
                bundle_dir = installer.bundle_dir(bundle_id)
                bundle_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(payload_path, bundle_dir / output_name)

            with patch.object(installer, "_download_to_temp", side_effect=fake_download), patch.object(
                installer,
                "_install_zip_member",
                side_effect=fake_zip_install,
            ), patch.object(
                installer,
                "_install_payload_file",
                side_effect=fake_payload_install,
            ):
                latest_gpu = installer.install_latest_gpu()
                sface = installer.install_sface()

            self.assertEqual(("scrfd_10g_kps", "arcface_r100_glint360k"), latest_gpu)
            self.assertEqual(
                [
                    ("scrfd_10g_kps", "scrfd_10g_bnkps.onnx"),
                    ("arcface_r100_glint360k", "glintr100.onnx"),
                ],
                zip_installed,
            )
            self.assertEqual(("sface_2021dec", "sface_2021dec_int8bq"), sface)
            self.assertEqual(["sface_2021dec", "sface_2021dec_int8bq"], payload_installed)

    def test_human_service_uses_onnx_path_for_non_builtin_bundles(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            detector_dir = root / "human" / "detectors" / "yolo_face"
            embedder_dir = root / "human" / "embedders" / "arcface_small"
            detector_dir.mkdir(parents=True, exist_ok=True)
            embedder_dir.mkdir(parents=True, exist_ok=True)
            (detector_dir / "detector.onnx").write_bytes(b"detector")
            (embedder_dir / "embedder.onnx").write_bytes(b"embedder")
            (detector_dir / "metadata.json").write_text(
                json.dumps(
                    {
                        "display_name": "YOLO Face",
                        "backend_family": "yolo",
                        "supported_modes": ["human"],
                        "input_name": "images",
                        "input_size": [320, 320],
                        "output_boxes_name": "boxes",
                        "output_scores_name": "scores",
                        "mean": [0.0, 0.0, 0.0],
                        "std": [255.0, 255.0, 255.0],
                    }
                ),
                encoding="utf-8",
            )
            (embedder_dir / "metadata.json").write_text(
                json.dumps(
                    {
                        "display_name": "ArcFace Small",
                        "supported_modes": ["human"],
                        "input_name": "input",
                        "input_size": [112, 112],
                        "output_name": "embedding",
                        "mean": [127.5, 127.5, 127.5],
                        "std": [128.0, 128.0, 128.0],
                    }
                ),
                encoding="utf-8",
            )

            service = FaceIndexService(
                mode="human",
                model_root=root,
                detector_id="yolo_face",
                embedder_id="arcface_small",
                db_path=root / "human_faces.sqlite3",
            )

            self.assertNotIsInstance(service.detection_service, FaceDetectionService)
            self.assertEqual("YOLO Face", getattr(service.detection_service, "display_name", ""))
            self.assertEqual("ArcFace Small", getattr(service.embedding_service, "display_name", ""))

    def test_yunet_detector_backend_uses_opencv_facadetectoryn(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            detector_dir = root / "human" / "detectors" / "yunet_2026may"
            detector_dir.mkdir(parents=True, exist_ok=True)
            bundled_root = Path(__file__).resolve().parents[1] / "face_model_assets"
            shutil.copyfile(
                bundled_root / "human" / "detectors" / "yunet_2026may" / "metadata.json",
                detector_dir / "metadata.json",
            )
            (detector_dir / "detector.onnx").write_bytes(b"detector")
            image_path = root / "face.jpg"
            Image.new("RGB", (128, 128), "white").save(image_path)

            fake_detector = SimpleNamespace(
                setInputSize=lambda *_args, **_kwargs: None,
                detect=lambda _image: (
                    1,
                    np.asarray(
                        [[16.0, 24.0, 48.0, 48.0] + [0.0] * 10 + [0.97]],
                        dtype=np.float32,
                    ),
                ),
            )

            with patch("app.services.face_search.face_model_runtime_root_dir", return_value=root), patch(
                "app.services.face_search.cv2.FaceDetectorYN.create",
                return_value=fake_detector,
            ):
                service = FaceIndexService(
                    discovery_service=FakeDiscoveryService([str(image_path)]),
                    embedding_service=FakeFaceEmbeddingService(),
                    mode="human",
                    model_root="",
                    detector_id="yunet_2026may",
                    embedder_id=BUILTIN_HUMAN_EMBEDDER_ID,
                    db_path=root / "faces.db",
                    reset_db=True,
                )
                metrics = service.index_paths([str(image_path)])

            self.assertEqual("yunet_2026may", service.detector_id)
            self.assertEqual("yunet", service.detection_service.backend_family)
            self.assertEqual(1, metrics["faces_indexed"])

    def test_animal_face_service_reports_not_ready_without_model_root(self):
        with TemporaryDirectory() as tmp:
            service = FaceIndexService(mode="dog", animal_model_root="", db_path=Path(tmp) / "dog_faces.sqlite3")
            self.assertFalse(service.is_ready())
            self.assertIn("Animal face model root is not configured", service.readiness_message())

    def test_face_profiles_persist_and_respect_candidate_scope(self):
        with TemporaryDirectory() as tmp:
            image_a = Path(tmp) / "alice_a.jpg"
            image_b = Path(tmp) / "alice_b.jpg"
            Image.new("RGB", (32, 32), (10, 20, 30)).save(image_a)
            Image.new("RGB", (32, 32), (12, 20, 30)).save(image_b)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            for image_path in [image_a, image_b]:
                service.save_face_records(
                    [
                        FaceIndexRecord(
                            image_path=str(image_path),
                            face_index=0,
                            face_bbox=(0, 0, 16, 16),
                            face_confidence=0.99,
                            embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                        )
                    ],
                    mtime_ns=image_path.stat().st_mtime_ns,
                    file_size=image_path.stat().st_size,
                    assess_quality=False,
                )
            service.label_indexed_faces("Alice", [(str(image_a), 0), (str(image_b), 0)], similarity_threshold=0.5)
            pending = service.load_pending_face_labels(include_tiny_faces=True)
            service.accept_pending_face_labels([assignment.proposal_id for assignment in pending])
            service.save_person_profile(
                "Alice",
                notes="Team lead",
                tags=["family", "priority"],
                cover_face_ref=(str(image_a), 0),
            )
            profiles = service.load_person_profiles(candidate_paths=[str(image_a)], limit=20)
            self.assertEqual(1, len(profiles))
            self.assertEqual("Alice", profiles[0].person_name)
            self.assertEqual("Team lead", profiles[0].notes)
            self.assertEqual(("family", "priority"), profiles[0].tags)
            self.assertEqual(1, profiles[0].visible_face_count)
            scoped_results = service.search_by_person_name("Alice", candidate_paths=[str(image_b)])
            self.assertEqual([str(image_b)], [result.image_path for result in scoped_results])
            del service
            gc.collect()

    def test_deep_name_search_expands_only_through_unlabeled_faces(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed_path = root / "seed.jpg"
            first_path = root / "first.jpg"
            second_path = root / "second.jpg"
            other_path = root / "other.jpg"
            for image_path in (seed_path, first_path, second_path, other_path):
                Image.new("RGB", (48, 48), (20, 30, 40)).save(image_path)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
            )
            vectors = {
                seed_path: np.asarray([1.0, 0.0], dtype=np.float32),
                first_path: np.asarray([0.8, 0.6], dtype=np.float32),
                second_path: np.asarray([0.28, 0.96], dtype=np.float32),
                other_path: np.asarray([0.0, 1.0], dtype=np.float32),
            }
            for image_path, embedding in vectors.items():
                service.save_face_records(
                    [
                        FaceIndexRecord(
                            image_path=str(image_path),
                            face_index=0,
                            face_bbox=(2, 2, 38, 38),
                            face_confidence=0.99,
                            embedding=embedding,
                        )
                    ],
                    mtime_ns=image_path.stat().st_mtime_ns,
                    file_size=image_path.stat().st_size,
                    assess_quality=False,
                )
            service.label_indexed_faces_immediately("Alice", [(str(seed_path), 0)], similarity_threshold=0.75)
            service.label_indexed_faces_immediately("Bob", [(str(other_path), 0)], similarity_threshold=0.75)

            expansion = service.deep_search_by_person_name("Alice", min_score=0.75)

            self.assertEqual({(str(seed_path), 0), (str(first_path), 0), (str(second_path), 0), (str(other_path), 0)}, {
                (match.result.image_path, match.result.face_index) for match in expansion.matches
            })
            self.assertEqual({(str(first_path), 0), (str(second_path), 0)}, set(expansion.unlabeled_refs))
            self.assertGreaterEqual(expansion.round_count, 2)
            self.assertEqual("deep_face_identity_search", service.last_vector_compute_metrics["operation"])

    def test_load_person_profiles_uses_scoped_counts_without_loading_examples(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_a = root / "a.jpg"
            Image.new("RGB", (80, 60), (20, 30, 40)).save(image_a)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        image_path=str(image_a),
                        face_index=0,
                        face_bbox=(0, 0, 16, 16),
                        face_confidence=0.99,
                        embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    )
                ],
                mtime_ns=image_a.stat().st_mtime_ns,
                file_size=image_a.stat().st_size,
                assess_quality=False,
            )
            service.label_indexed_faces("Alice", [(str(image_a), 0)], similarity_threshold=0.5)
            pending = service.load_pending_face_labels(include_tiny_faces=True)
            service.accept_pending_face_labels([assignment.proposal_id for assignment in pending])
            with patch.object(service, "load_profile_examples", side_effect=AssertionError("load_profile_examples should not be called")):
                profiles = service.load_person_profiles(candidate_paths=[str(image_a)], limit=20)
            self.assertEqual(1, len(profiles))
            self.assertEqual(1, profiles[0].visible_face_count)

    def test_runtime_policy_ignores_directml_provider_and_uses_cpu_without_cuda(self):
        service = RuntimeCapabilityService()
        service._cached = RuntimeCapabilities(
            torch_version="2.2.2+cpu",
            torch_cuda_build=False,
            torch_cuda_available=False,
            onnx_available=True,
            onnx_version="1.24.4",
            onnx_providers=("DmlExecutionProvider", "CPUExecutionProvider"),
        )
        with patch.object(service, "_onnx_provider_usable", return_value=True):
            policy = service.select_policy("auto")
        self.assertEqual("cpu", policy.effective_mode)
        self.assertEqual("cpu", policy.torch_device)
        self.assertEqual("CPUExecutionProvider", policy.onnx_provider)

    def test_runtime_diagnostics_refresh_reprobes_capabilities_and_provider(self):
        service = RuntimeCapabilityService()
        capabilities = RuntimeCapabilities(
            torch_version="2.2.2+cu121",
            torch_cuda_build=True,
            torch_cuda_available=True,
            cuda_device_count=1,
            cuda_device_name="Test GPU",
            onnx_available=True,
            onnx_version="1.18.0",
            onnx_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        )

        with patch.object(service, "detect", return_value=capabilities) as detect, patch.object(
            service,
            "_onnx_provider_usable",
            return_value=True,
        ) as provider_probe:
            details = service.diagnostics("auto", refresh=True)

        self.assertEqual("CUDAExecutionProvider", details["policy"].onnx_provider)
        self.assertGreaterEqual(detect.call_count, 2)
        self.assertTrue(all(call.kwargs.get("refresh") is True for call in detect.call_args_list))
        provider_probe.assert_called_once_with("CUDAExecutionProvider", refresh=True)

    def test_runtime_caches_failed_cuml_hdbscan_probe_until_explicit_rescan(self):
        import infra.runtime as runtime_module

        previous = runtime_module._CUML_HDBSCAN_PROBE_CACHE
        runtime_module._CUML_HDBSCAN_PROBE_CACHE = None
        try:
            with patch.object(runtime_module, "_module_available", return_value=True), patch.object(
                runtime_module.importlib,
                "import_module",
                side_effect=RuntimeError("fixture cuML import failure"),
            ) as import_module:
                first = runtime_module.cuml_hdbscan_status()
                second = runtime_module.cuml_hdbscan_status()
                refreshed = runtime_module.cuml_hdbscan_status(refresh=True)

            self.assertFalse(first["available"])
            self.assertEqual(first, second)
            self.assertIn("fixture cuML import failure", str(refreshed["detail"]))
            self.assertEqual(2, import_module.call_count)
        finally:
            runtime_module._CUML_HDBSCAN_PROBE_CACHE = previous

    def test_runtime_policy_cpu_request_does_not_probe_cuda_provider(self):
        service = RuntimeCapabilityService()
        service._cached = RuntimeCapabilities(
            torch_version="2.2.2+cu121",
            torch_cuda_build=True,
            torch_cuda_available=True,
            cuda_device_count=1,
            cuda_device_name="Test GPU",
            onnx_available=True,
            onnx_version="1.24.4",
            onnx_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        )
        with patch.object(
            service,
            "_onnx_provider_usable",
            side_effect=AssertionError("CPU policy must not initialize CUDA"),
        ):
            policy = service.select_policy("cpu")

        self.assertEqual("cpu", policy.effective_mode)
        self.assertEqual("CPUExecutionProvider", policy.onnx_provider)

    def test_runtime_policy_uses_onnx_cuda_when_torch_cuda_is_unavailable(self):
        service = RuntimeCapabilityService()
        service._cached = RuntimeCapabilities(
            torch_version="2.2.2+cpu",
            torch_cuda_build=False,
            torch_cuda_available=False,
            onnx_available=True,
            onnx_version="1.24.4",
            onnx_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        )
        with patch.object(service, "_onnx_provider_usable", return_value=True):
            policy = service.select_policy("auto")
        self.assertEqual("cuda", policy.effective_mode)
        self.assertEqual("cpu", policy.torch_device)
        self.assertEqual("CUDAExecutionProvider", policy.onnx_provider)
        self.assertTrue(policy.uses_onnx_cuda)

    def test_runtime_policy_rejects_unusable_onnx_cuda_provider(self):
        service = RuntimeCapabilityService()
        service._cached = RuntimeCapabilities(
            torch_version="2.2.2+cpu",
            torch_cuda_build=False,
            torch_cuda_available=False,
            onnx_available=True,
            onnx_version="1.24.4",
            onnx_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        )
        with patch.object(service, "_onnx_provider_usable", return_value=False):
            policy = service.select_policy("auto")
        self.assertEqual("cpu", policy.effective_mode)
        self.assertEqual("CPUExecutionProvider", policy.onnx_provider)
        self.assertFalse(policy.uses_onnx_cuda)

    def test_gpu_policy_uses_torch_instead_of_cpu_onnx(self):
        manager = object.__new__(ModelManager)
        manager.execution_policy = ExecutionPolicy(
            preferred_mode="cuda",
            effective_mode="cuda",
            torch_device="cuda",
            onnx_provider="CPUExecutionProvider",
        )
        self.assertFalse(manager._should_attempt_onnx(True))

        manager.execution_policy = ExecutionPolicy(
            preferred_mode="cuda",
            effective_mode="cuda",
            torch_device="cpu",
            onnx_provider="CUDAExecutionProvider",
        )
        self.assertTrue(manager._should_attempt_onnx(True))

        manager.execution_policy = ExecutionPolicy(
            preferred_mode="cpu",
            effective_mode="cpu",
            torch_device="cpu",
            onnx_provider="CPUExecutionProvider",
        )
        self.assertTrue(manager._should_attempt_onnx(True))

    def test_runtime_policy_falls_back_to_cpu_when_cuda_requested_but_unavailable(self):
        service = RuntimeCapabilityService()
        service._cached = RuntimeCapabilities(
            torch_version="2.2.2+cpu",
            torch_cuda_build=False,
            torch_cuda_available=False,
            onnx_available=True,
            onnx_version="1.24.4",
            onnx_providers=("CPUExecutionProvider",),
        )
        policy = service.select_policy("cuda")
        self.assertEqual("cpu", policy.effective_mode)
        self.assertEqual("CPUExecutionProvider", policy.onnx_provider)
        self.assertIn("CUDA requested", policy.reason)
        self.assertTrue(policy.cuda_required_unavailable)
        self.assertIn("explicitly requested", policy.error)

    def test_onnx_model_service_does_not_fall_back_when_cuda_is_explicit(self):
        calls: list[list[str]] = []

        class _FakeOrt:
            def InferenceSession(self, path, providers):
                calls.append(list(providers))
                if providers and providers[0] == "CUDAExecutionProvider":
                    raise RuntimeError("cuda init failed")
                return {"path": path, "providers": list(providers)}

        with TemporaryDirectory() as tmp:
            asset_path = Path(tmp) / "model.onnx"
            asset_path.write_bytes(b"onnx")
            service = OnnxModelService(
                execution_policy=ExecutionPolicy(
                    preferred_mode="cuda",
                    effective_mode="cuda",
                    torch_device="cpu",
                    onnx_provider="CUDAExecutionProvider",
                ),
                runtime_service=RuntimeCapabilityService(),
            )
            with patch("app.services.onnx_models.ort", _FakeOrt()), patch(
                "app.services.onnx_models.preload_onnx_cuda_runtime_libraries",
                return_value=True,
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA was explicitly requested"):
                    service.session_from_asset("fast_preview", asset_path, "CUDAExecutionProvider")
        self.assertEqual([], calls)

    def test_face_onnx_session_creation_falls_back_to_cpu(self):
        calls: list[list[str]] = []

        class _FakeOrt:
            def InferenceSession(self, path, providers):
                calls.append(list(providers))
                if providers and providers[0] == "CUDAExecutionProvider":
                    raise RuntimeError("cuda init failed")
                return {"path": path, "providers": list(providers)}

        with patch.object(face_search_module, "ort", _FakeOrt()):
            session = face_search_module._create_onnx_session(Path("/tmp/model.onnx"), ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertEqual([["CUDAExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]], calls)
        self.assertEqual(["CPUExecutionProvider"], session["providers"])

    def test_face_onnx_session_does_not_fall_back_when_cuda_is_explicit(self):
        calls: list[list[str]] = []

        class _FakeOrt:
            def InferenceSession(self, path, providers):
                _ = path
                calls.append(list(providers))
                raise RuntimeError("cuda init failed")

        with patch.object(face_search_module, "ort", _FakeOrt()):
            with self.assertRaisesRegex(RuntimeError, "cuda init failed"):
                face_search_module._create_onnx_session(
                    Path("/tmp/model.onnx"),
                    ["CUDAExecutionProvider"],
                    allow_cpu_fallback=False,
                )
        self.assertEqual([["CUDAExecutionProvider"]], calls)

    def test_label_indexed_faces_creates_pending_queue_before_acceptance(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "pending.jpg"
            Image.new("RGB", (64, 64), (12, 24, 36)).save(image_path)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        image_path=str(image_path),
                        face_index=0,
                        face_bbox=(0, 0, 32, 32),
                        face_confidence=0.99,
                        embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    )
                ],
                mtime_ns=image_path.stat().st_mtime_ns,
                file_size=image_path.stat().st_size,
                assess_quality=False,
            )
            service.label_indexed_faces("Alice", [(str(image_path), 0)], similarity_threshold=0.5)
            self.assertEqual([], service.list_face_labels())
            pending = service.load_pending_face_labels()
            self.assertEqual(1, len(pending))
            self.assertEqual("manual_selected_faces", pending[0].source)
            accepted = service.accept_pending_face_labels([pending[0].proposal_id])
            self.assertEqual(1, len(accepted))
            labels = service.list_face_labels()
            self.assertEqual(1, len(labels))
            self.assertEqual("Alice", labels[0].person_name)

    def test_label_indexed_faces_immediately_writes_saved_labels_and_clears_pending(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "immediate.jpg"
            Image.new("RGB", (64, 64), (12, 24, 36)).save(image_path)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        image_path=str(image_path),
                        face_index=0,
                        face_bbox=(0, 0, 32, 32),
                        face_confidence=0.99,
                        embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    )
                ],
                mtime_ns=image_path.stat().st_mtime_ns,
                file_size=image_path.stat().st_size,
                assess_quality=False,
            )
            service.label_indexed_faces("Bob", [(str(image_path), 0)], similarity_threshold=0.5)
            self.assertEqual(1, len(service.load_pending_face_labels()))

            person = service.label_indexed_faces_immediately("Alice", [(str(image_path), 0)], similarity_threshold=0.5)

            self.assertEqual("Alice", person.person_name)
            self.assertEqual([], service.load_pending_face_labels())
            labels = service.list_face_labels()
            self.assertEqual(1, len(labels))
            self.assertEqual("Alice", labels[0].person_name)
            refreshed = service.load_face_record(str(image_path), 0)
            self.assertIsNotNone(refreshed)
            self.assertEqual("Alice", refreshed.person_name)

    def test_recover_legacy_manual_labels_promotes_durable_names_and_photo_summaries(self):
        with TemporaryDirectory() as tmp:
            image_a = Path(tmp) / "legacy_a.jpg"
            image_b = Path(tmp) / "legacy_b.jpg"
            Image.new("RGB", (64, 64), (12, 24, 36)).save(image_a)
            Image.new("RGB", (64, 64), (36, 24, 12)).save(image_b)
            db_path = Path(tmp) / "faces.sqlite3"
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=db_path,
            )
            service.save_face_records(
                [
                    FaceIndexRecord(str(image_a), 0, (0, 0, 32, 32), 0.99, np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                    FaceIndexRecord(str(image_a), 1, (32, 0, 64, 32), 0.99, np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                    FaceIndexRecord(str(image_b), 0, (0, 0, 32, 32), 0.99, np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                ],
                mtime_ns=image_a.stat().st_mtime_ns,
                file_size=image_a.stat().st_size,
                assess_quality=False,
            )
            service.label_indexed_faces(
                "Alice",
                [(str(image_a), 0), (str(image_a), 1), (str(image_b), 0)],
                similarity_threshold=0.5,
            )

            reopened = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=db_path,
            )
            recovery = reopened.recover_legacy_manual_face_labels()

            self.assertEqual(3, recovery.promoted_count)
            self.assertEqual(0, recovery.conflict_count)
            self.assertEqual([], reopened.load_pending_face_labels())
            self.assertEqual(
                [("Alice", 3, 2)],
                [(summary.person_name, summary.face_count, summary.photo_count) for summary in reopened.list_named_photo_summaries()],
            )
            self.assertEqual([str(image_a), str(image_b)], reopened.list_named_photo_paths("Alice"))

    def test_selected_image_name_rename_and_unlabel_are_face_scoped_and_persistent(self):
        with TemporaryDirectory() as tmp:
            image_a = Path(tmp) / "mixed_people.jpg"
            image_b = Path(tmp) / "alice_only.jpg"
            Image.new("RGB", (64, 64), (12, 24, 36)).save(image_a)
            Image.new("RGB", (64, 64), (36, 24, 12)).save(image_b)
            db_path = Path(tmp) / "faces.sqlite3"
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=db_path,
            )
            service.save_face_records(
                [
                    FaceIndexRecord(str(image_a), 0, (0, 0, 32, 32), 0.99, np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                    FaceIndexRecord(str(image_a), 1, (32, 0, 64, 32), 0.99, np.array([0.0, 1.0, 0.0], dtype=np.float32)),
                    FaceIndexRecord(str(image_b), 0, (0, 0, 32, 32), 0.99, np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                ],
                mtime_ns=image_a.stat().st_mtime_ns,
                file_size=image_a.stat().st_size,
                assess_quality=False,
            )
            service.label_indexed_faces_immediately("Alice", [(str(image_a), 0), (str(image_b), 0)], similarity_threshold=0.5)

            self.assertEqual(1, service.label_unlabeled_faces_in_images("Bob", [str(image_a), str(image_b)]))
            self.assertEqual(1, service.rename_labeled_faces_in_images("Alice", "Cara", [str(image_a)]))
            self.assertEqual(1, service.unlabel_labeled_faces_in_images("Cara", [str(image_a)]))

            labels = {
                (item.image_path, item.face_index): item.person_name
                for item in service.list_face_labels()
            }
            self.assertEqual(
                {
                    (str(image_a), 1): "Bob",
                    (str(image_b), 0): "Alice",
                },
                labels,
            )
            self.assertEqual([str(image_b)], service.list_named_photo_paths("Alice"))
            self.assertEqual([str(image_a)], service.list_named_photo_paths("Bob"))
            self.assertIsNone(service.find_person_prototype("Cara"))

            reopened = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=db_path,
            )
            self.assertEqual(
                [("Alice", 1, 1), ("Bob", 1, 1)],
                [
                    (summary.person_name, summary.face_count, summary.photo_count)
                    for summary in reopened.list_named_photo_summaries()
                ],
            )
            self.assertEqual(
                {(str(image_a), 1): "Bob", (str(image_b), 0): "Alice"},
                {(item.image_path, item.face_index): item.person_name for item in reopened.list_face_labels()},
            )

    def test_recover_legacy_manual_labels_keeps_conflicting_durable_label(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "legacy_conflict.jpg"
            Image.new("RGB", (64, 64), (12, 24, 36)).save(image_path)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        str(image_path),
                        0,
                        (0, 0, 32, 32),
                        0.99,
                        np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    )
                ],
                mtime_ns=image_path.stat().st_mtime_ns,
                file_size=image_path.stat().st_size,
                assess_quality=False,
            )
            service.label_indexed_faces_immediately("Bob", [(str(image_path), 0)], similarity_threshold=0.5)
            with service._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO pending_face_labels(image_path, face_index, person_name, confidence, source)
                    VALUES (?, ?, ?, ?, 'manual_selected_faces')
                    """,
                    (str(image_path), 0, "Alice", 1.0),
                )

            recovery = service.recover_legacy_manual_face_labels()

            self.assertEqual(0, recovery.promoted_count)
            self.assertEqual(1, recovery.conflict_count)
            self.assertEqual("Bob", service.list_face_labels()[0].person_name)
            self.assertEqual("Alice", service.load_pending_face_labels()[0].person_name)

    def test_accept_pending_face_labels_batch_can_be_undone(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "undo_label.jpg"
            Image.new("RGB", (64, 64), (20, 30, 40)).save(image_path)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        image_path=str(image_path),
                        face_index=0,
                        face_bbox=(0, 0, 32, 32),
                        face_confidence=0.99,
                        embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    )
                ],
                mtime_ns=image_path.stat().st_mtime_ns,
                file_size=image_path.stat().st_size,
            )
            service._queue_face_label_assignments(
                [
                    FaceLabelAssignment(
                        person_name="Bob",
                        image_path=str(image_path),
                        face_index=0,
                        face_bbox=(0, 0, 32, 32),
                        confidence=0.91,
                        source="seed",
                        pending=True,
                    )
                ]
            )
            seed_pending = service.load_pending_face_labels()
            service.accept_pending_face_labels([seed_pending[0].proposal_id])
            self.assertEqual("Bob", service.list_face_labels()[0].person_name)

            service._queue_face_label_assignments(
                [
                    FaceLabelAssignment(
                        person_name="Alice",
                        image_path=str(image_path),
                        face_index=0,
                        face_bbox=(0, 0, 32, 32),
                        confidence=0.97,
                        source="cluster_suggestion",
                        pending=True,
                    )
                ]
            )
            pending = service.load_pending_face_labels()
            self.assertEqual(1, len(pending))
            batch = service.accept_pending_face_labels_batch([pending[0].proposal_id])
            self.assertEqual(1, len(batch.accepted))
            self.assertEqual(1, len(batch.previous_labels))
            self.assertEqual("Alice", service.list_face_labels()[0].person_name)

            restored = service.undo_last_pending_face_acceptance()
            self.assertEqual(1, len(restored))
            self.assertEqual("Bob", service.list_face_labels()[0].person_name)
            pending_after_undo = service.load_pending_face_labels()
            self.assertEqual(1, len(pending_after_undo))
            self.assertEqual("Alice", pending_after_undo[0].person_name)

    def test_face_similarity_search_uses_explicit_faiss_sidecar_build(self):
        with TemporaryDirectory() as tmp:
            image_a = Path(tmp) / "a.jpg"
            image_b = Path(tmp) / "b.jpg"
            Image.new("RGB", (64, 64), (20, 30, 40)).save(image_a)
            Image.new("RGB", (64, 64), (30, 40, 50)).save(image_b)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        image_path=str(image_a),
                        face_index=0,
                        face_bbox=(0, 0, 32, 32),
                        face_confidence=0.99,
                        embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    )
                ],
                mtime_ns=image_a.stat().st_mtime_ns,
                file_size=image_a.stat().st_size,
                assess_quality=False,
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        image_path=str(image_b),
                        face_index=0,
                        face_bbox=(0, 0, 32, 32),
                        face_confidence=0.98,
                        embedding=np.array([0.98, 0.02, 0.0], dtype=np.float32),
                    )
                ],
                mtime_ns=image_b.stat().st_mtime_ns,
                file_size=image_b.stat().st_size,
                assess_quality=False,
            )
            results = service.search_similar_face(str(image_a), 0, top_k=5, min_score=0.1)
            self.assertEqual([str(image_b)], [result.image_path for result in results])
            self.assertFalse(Path(f"{service.db_path}.faiss").exists())
            service.build_ann_index()
            if face_search_module.faiss is not None:
                self.assertTrue(Path(f"{service.db_path}.faiss").exists())
                self.assertTrue(Path(f"{service.db_path}.faiss.json").exists())

    def test_rejected_face_label_correction_suppresses_future_auto_propagation(self):
        with TemporaryDirectory() as tmp:
            image_a = Path(tmp) / "alice_a.jpg"
            image_b = Path(tmp) / "alice_b.jpg"
            Image.new("RGB", (64, 64), (20, 30, 40)).save(image_a)
            Image.new("RGB", (64, 64), (22, 32, 42)).save(image_b)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            for path, embedding in (
                (image_a, np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                (image_b, np.array([0.99, 0.01, 0.0], dtype=np.float32)),
            ):
                service.save_face_records(
                    [FaceIndexRecord(str(path), 0, (0, 0, 36, 36), 0.99, embedding)],
                    mtime_ns=path.stat().st_mtime_ns,
                    file_size=path.stat().st_size,
                    assess_quality=False,
                )
            service.label_indexed_faces("Alice", [(str(image_a), 0)], similarity_threshold=0.5)
            service.accept_pending_face_labels([item.proposal_id for item in service.load_pending_face_labels(include_tiny_faces=True)])

            queued = service.auto_propagate_labels(include_tiny_faces=True)
            self.assertEqual([(str(image_b), 0)], [(item.image_path, item.face_index) for item in queued])
            self.assertEqual(1, service.reject_pending_face_labels([queued[0].proposal_id]))
            self.assertEqual([], service.auto_propagate_labels(include_tiny_faces=True))
            self.assertEqual([], service.load_pending_face_labels(include_tiny_faces=True))
            self.assertEqual(1, len(service.list_rejected_face_label_corrections()))

            service.clear_face_label_corrections()
            queued_again = service.auto_propagate_labels(include_tiny_faces=True)
            self.assertEqual([(str(image_b), 0)], [(item.image_path, item.face_index) for item in queued_again])

    def test_hidden_people_and_faces_persist_and_are_excluded_by_default(self):
        with TemporaryDirectory() as tmp:
            image_a = Path(tmp) / "alice.jpg"
            image_b = Path(tmp) / "bob.jpg"
            Image.new("RGB", (64, 64), (20, 30, 40)).save(image_a)
            Image.new("RGB", (64, 64), (30, 40, 50)).save(image_b)
            db_path = Path(tmp) / "faces.sqlite3"
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=db_path,
            )
            for path, embedding in (
                (image_a, np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                (image_b, np.array([0.0, 1.0, 0.0], dtype=np.float32)),
            ):
                service.save_face_records(
                    [FaceIndexRecord(str(path), 0, (0, 0, 36, 36), 0.99, embedding)],
                    mtime_ns=path.stat().st_mtime_ns,
                    file_size=path.stat().st_size,
                    assess_quality=False,
                )
            service.label_indexed_faces("Alice", [(str(image_a), 0)], similarity_threshold=0.5)
            service.label_indexed_faces("Bob", [(str(image_b), 0)], similarity_threshold=0.5)
            service.accept_pending_face_labels([item.proposal_id for item in service.load_pending_face_labels(include_tiny_faces=True)])
            service.hide_person("Alice")
            service.hide_face(str(image_b), 0)

            self.assertEqual([], service.load_indexed_faces(include_tiny_faces=True))
            hidden_records = service.load_indexed_faces(include_tiny_faces=True, include_hidden=True)
            self.assertEqual({str(image_a), str(image_b)}, {record.image_path for record in hidden_records})
            self.assertTrue(all(record.hidden for record in hidden_records))
            self.assertEqual([], service.load_person_profiles(include_tiny_faces=True))
            self.assertEqual(["Alice", "Bob"], [profile.person_name for profile in service.load_person_profiles(include_tiny_faces=True, include_hidden=True)])
            self.assertEqual(["Bob"], service.list_known_person_names())
            review = {item.image_path: item for item in service.load_folder_review_images(str(Path(tmp)))}
            self.assertEqual("ignored_only", review[str(image_b)].review_status)
            self.assertEqual(1, review[str(image_b)].ignored_face_count)
            self.assertEqual("hidden_person_only", review[str(image_a)].review_status)
            self.assertEqual(0, review[str(image_a)].ignored_face_count)

            reloaded = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=db_path,
            )
            self.assertEqual([], reloaded.load_indexed_faces(include_tiny_faces=True))
            reloaded.unhide_person("Alice")
            reloaded.unhide_face(str(image_b), 0)
            self.assertEqual({str(image_a), str(image_b)}, {record.image_path for record in reloaded.load_indexed_faces(include_tiny_faces=True)})

    def test_person_profile_favorite_cover_birth_date_and_age_persist(self):
        with TemporaryDirectory() as tmp:
            image_a = Path(tmp) / "alice.jpg"
            image_b = Path(tmp) / "bob.jpg"
            Image.new("RGB", (64, 64), (20, 30, 40)).save(image_a)
            Image.new("RGB", (64, 64), (30, 40, 50)).save(image_b)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            for path, name, embedding in (
                (image_a, "Alice", np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                (image_b, "Bob", np.array([0.0, 1.0, 0.0], dtype=np.float32)),
            ):
                service.save_face_records(
                    [FaceIndexRecord(str(path), 0, (0, 0, 36, 36), 0.99, embedding)],
                    mtime_ns=path.stat().st_mtime_ns,
                    file_size=path.stat().st_size,
                    assess_quality=False,
                )
                service.label_indexed_faces(name, [(str(path), 0)], similarity_threshold=0.5)
            service.accept_pending_face_labels([item.proposal_id for item in service.load_pending_face_labels(include_tiny_faces=True)])
            service.save_person_profile(
                "Bob",
                notes="regular",
                tags=[],
                cover_face_ref=(str(image_b), 0),
                favorite=False,
                birth_date="1990-01-01",
            )
            service.save_person_profile(
                "Alice",
                notes="priority",
                tags=["family"],
                cover_face_ref=(str(image_a), 0),
                favorite=True,
                birth_date="2000-01-01",
            )

            profiles = service.load_person_profiles(include_tiny_faces=True)
            self.assertEqual(["Alice", "Bob"], [profile.person_name for profile in profiles])
            self.assertTrue(profiles[0].favorite)
            self.assertEqual("2000-01-01", profiles[0].birth_date)
            self.assertEqual(str(image_a), profiles[0].cover_image_path)
            self.assertEqual(0, profiles[0].cover_face_index)
            self.assertIsNotNone(service.age_at_photo("Alice", str(image_a)))
            self.assertIsNone(service.age_at_photo("Alice", str(Path(tmp) / "missing.jpg")))

    def test_identity_export_import_round_trip_restores_profiles_labels_and_corrections(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_a = root / "alice_a.jpg"
            image_b = root / "alice_b.jpg"
            image_c = root / "hidden_bob.jpg"
            for path in (image_a, image_b, image_c):
                Image.new("RGB", (64, 64), (20, 30, 40)).save(path)
            source = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "source.sqlite3",
            )
            for path, embedding in (
                (image_a, np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                (image_b, np.array([0.98, 0.02, 0.0], dtype=np.float32)),
                (image_c, np.array([0.0, 1.0, 0.0], dtype=np.float32)),
            ):
                source.save_face_records(
                    [FaceIndexRecord(str(path), 0, (0, 0, 36, 36), 0.99, embedding)],
                    mtime_ns=path.stat().st_mtime_ns,
                    file_size=path.stat().st_size,
                    assess_quality=False,
                )
            source.label_indexed_faces("Alice", [(str(image_a), 0)], similarity_threshold=0.81)
            source.label_indexed_faces("Bob", [(str(image_c), 0)], similarity_threshold=0.7)
            source.accept_pending_face_labels([item.proposal_id for item in source.load_pending_face_labels(include_tiny_faces=True)])
            source.save_person_profile(
                "Alice",
                notes="round trip",
                tags=["vip"],
                cover_face_ref=(str(image_a), 0),
                favorite=True,
                birth_date="1999-05-01",
            )
            source.hide_person("Bob")
            source.auto_propagate_labels(include_tiny_faces=True)
            pending = [item for item in source.load_pending_face_labels(include_tiny_faces=True) if item.image_path == str(image_b)]
            source.reject_pending_face_labels([pending[0].proposal_id])

            payload = source.export_identity_data()
            imported = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "imported.sqlite3",
            )
            imported.import_identity_data(payload)

            alice_profile = imported.load_person_profiles(include_tiny_faces=True, include_hidden=True)[0]
            self.assertEqual("Alice", alice_profile.person_name)
            self.assertTrue(alice_profile.favorite)
            self.assertEqual("1999-05-01", alice_profile.birth_date)
            self.assertEqual(str(image_a), alice_profile.cover_image_path)
            self.assertAlmostEqual(0.81, imported.find_person_prototype("Alice").similarity_threshold)
            self.assertEqual([str(image_a), str(image_b)], [result.image_path for result in imported.search_by_person_name("Alice", min_score=0.1, include_tiny_faces=True)])
            self.assertTrue([profile for profile in imported.load_person_profiles(include_hidden=True) if profile.person_name == "Bob" and profile.hidden])
            self.assertEqual(1, len(imported.list_rejected_face_label_corrections()))

    def test_identity_import_preview_merge_replace_and_cancel_semantics(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing_image = root / "existing.jpg"
            imported_image = root / "imported.jpg"
            unrelated_image = root / "unrelated.jpg"
            Image.new("RGB", (64, 64), (20, 30, 40)).save(existing_image)
            Image.new("RGB", (64, 64), (30, 40, 50)).save(imported_image)
            Image.new("RGB", (64, 64), (40, 50, 60)).save(unrelated_image)

            def _seed_service(db_name: str) -> FaceIndexService:
                service = FaceIndexService(
                    detection_service=FakeFaceDetectionService(),
                    embedding_service=FakeFaceEmbeddingService(),
                    db_path=root / db_name,
                )
                service.save_face_records(
                    [FaceIndexRecord(str(existing_image), 0, (0, 0, 36, 36), 0.99, np.array([1.0, 0.0], dtype=np.float32))],
                    mtime_ns=existing_image.stat().st_mtime_ns,
                    file_size=existing_image.stat().st_size,
                    assess_quality=False,
                )
                service.save_face_records(
                    [FaceIndexRecord(str(unrelated_image), 0, (0, 0, 36, 36), 0.98, np.array([0.5, 0.5], dtype=np.float32))],
                    mtime_ns=unrelated_image.stat().st_mtime_ns,
                    file_size=unrelated_image.stat().st_size,
                    assess_quality=False,
                )
                service.label_indexed_faces("Alice", [(str(existing_image), 0)], similarity_threshold=0.5)
                service.label_indexed_faces("Charlie", [(str(unrelated_image), 0)], similarity_threshold=0.5)
                service.accept_pending_face_labels([item.proposal_id for item in service.load_pending_face_labels(include_tiny_faces=True)])
                service.save_person_profile("Alice", notes="old")
                service.save_person_profile("Charlie", notes="unrelated")
                return service

            payload = {
                "version": 1,
                "identities": [
                    {
                        "person_name": "Alice",
                        "notes": "new",
                        "prototype_embedding": [1.0, 0.0],
                        "similarity_threshold": 0.8,
                        "example_count": 1,
                        "prototype_refs": [{"image_path": str(imported_image), "face_index": 0, "pinned": True}],
                    },
                    {
                        "person_name": "Bob",
                        "hidden": True,
                        "prototype_embedding": [0.0, 1.0],
                        "similarity_threshold": 0.7,
                        "example_count": 1,
                    },
                ],
                "face_index": [
                    {
                        "image_path": str(imported_image),
                        "face_index": 0,
                        "bbox": [0, 0, 40, 40],
                        "face_confidence": 0.95,
                        "embedding": [0.0, 1.0],
                        "hidden": True,
                    }
                ],
                "labels": [{"image_path": str(existing_image), "face_index": 0, "person_name": "Bob", "confidence": 0.77}],
                "corrections": [{"image_path": str(imported_image), "face_index": 0, "person_name": "Alice", "source": "test"}],
            }

            merge_service = _seed_service("merge.sqlite3")
            preview = merge_service.preview_identity_import(payload)
            self.assertEqual(2, preview["counts"]["identities"])
            self.assertEqual(1, preview["counts"]["labels"])
            self.assertEqual(3, preview["counts"]["prototypes"])
            self.assertEqual(2, preview["counts"]["hidden_items"])
            self.assertEqual(1, preview["counts"]["corrections"])
            self.assertGreaterEqual(preview["conflict_count"], 2)

            before_cancel = [profile.person_name for profile in merge_service.load_person_profiles(include_hidden=True)]
            self.assertEqual(["Alice", "Charlie"], before_cancel)

            merge_service.import_identity_data(payload, mode="merge")
            merged_profiles = {profile.person_name: profile for profile in merge_service.load_person_profiles(include_hidden=True)}
            self.assertIn("Charlie", merged_profiles)
            self.assertEqual("new", merged_profiles["Alice"].notes)
            self.assertTrue(merged_profiles["Bob"].hidden)

            replace_service = _seed_service("replace.sqlite3")
            replace_service.import_identity_data(payload, mode="replace")
            replaced_profiles = {profile.person_name: profile for profile in replace_service.load_person_profiles(include_hidden=True)}
            self.assertEqual({"Alice", "Bob"}, set(replaced_profiles))
            self.assertNotIn("Charlie", replaced_profiles)

    def test_face_search_query_grammar_filters_faces_people_unknown_and_hidden(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            group = root / "group.jpg"
            unknown = root / "unknown.jpg"
            no_faces = root / "no_faces.jpg"
            for path in (group, unknown, no_faces):
                Image.new("RGB", (80, 80), (20, 30, 40)).save(path)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(str(group), 0, (0, 0, 36, 36), 0.99, np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                    FaceIndexRecord(str(group), 1, (40, 0, 76, 36), 0.98, np.array([0.0, 1.0, 0.0], dtype=np.float32)),
                ],
                mtime_ns=group.stat().st_mtime_ns,
                file_size=group.stat().st_size,
                assess_quality=False,
            )
            service.save_face_records(
                [FaceIndexRecord(str(unknown), 0, (0, 0, 36, 36), 0.97, np.array([0.0, 0.0, 1.0], dtype=np.float32))],
                mtime_ns=unknown.stat().st_mtime_ns,
                file_size=unknown.stat().st_size,
                assess_quality=False,
            )
            service._replace_image_records(str(no_faces), [], mtime_ns=no_faces.stat().st_mtime_ns, file_size=no_faces.stat().st_size)
            service.label_indexed_faces("Alice", [(str(group), 0)], similarity_threshold=0.5)
            service.label_indexed_faces("Bob", [(str(group), 1)], similarity_threshold=0.5)
            service.accept_pending_face_labels([item.proposal_id for item in service.load_pending_face_labels(include_tiny_faces=True)])
            service.hide_face(str(group), 1)

            self.assertEqual([(str(group), 0), (str(unknown), 0)], [(record.image_path, record.face_index) for record in service.search_face_query("faces:true", include_tiny_faces=True)])
            self.assertEqual([(str(no_faces), -1)], [(record.image_path, record.face_index) for record in service.search_face_query("faces:false", include_tiny_faces=True)])
            self.assertEqual([(str(group), 0), (str(group), 1)], [(record.image_path, record.face_index) for record in service.search_face_query("faces:2", include_tiny_faces=True, include_hidden=True)])
            self.assertEqual([(str(group), 0)], [(record.image_path, record.face_index) for record in service.search_face_query('people:"Ali"', include_tiny_faces=True)])
            self.assertEqual([(str(group), 0), (str(group), 1)], [(record.image_path, record.face_index) for record in service.search_face_query('person:"Alice&Bob"', include_tiny_faces=True, include_hidden=True)])
            self.assertEqual([(str(group), 0), (str(group), 1)], [(record.image_path, record.face_index) for record in service.search_face_query('person:"Alice|Bob"', include_tiny_faces=True, include_hidden=True)])
            self.assertEqual([(str(unknown), 0)], [(record.image_path, record.face_index) for record in service.search_face_query("unknown:true", include_tiny_faces=True)])
            self.assertEqual([(str(group), 1)], [(record.image_path, record.face_index) for record in service.search_face_query("hidden:true", include_tiny_faces=True)])

    def test_face_privacy_disable_and_purge_remove_face_owned_state(self):
        class CountingDetectionService(FakeFaceDetectionService):
            def __init__(self):
                self.detect_calls = 0

            def detect_faces(self, image_path):
                self.detect_calls += 1
                return super().detect_faces(image_path)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "face.jpg"
            Image.new("RGB", (64, 64), (20, 30, 40)).save(image_path)
            detector = CountingDetectionService()
            service = FaceIndexService(
                detection_service=detector,
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
            )
            service.set_face_recognition_enabled(False)
            metrics = service.index_paths([str(image_path)])
            self.assertEqual(0, detector.detect_calls)
            self.assertEqual(1, metrics["skipped_recognition_disabled"])
            service.set_face_recognition_enabled(True)
            service.configure_recognition_options(prototype_quality_min="reject", search_quality_min="reject")
            service.index_paths([str(image_path)])
            self.assertEqual(1, detector.detect_calls)
            service.label_indexed_faces("Alice", [(str(image_path), 0)], similarity_threshold=0.5)
            service.accept_pending_face_labels([item.proposal_id for item in service.load_pending_face_labels(include_tiny_faces=True)])
            Path(f"{service.db_path}.faiss").write_bytes(b"ann")
            Path(f"{service.db_path}.faiss.json").write_text("{}", encoding="utf-8")
            model_cache = root / "runtime_models" / "human"
            model_cache.mkdir(parents=True)
            (model_cache / "model.bin").write_bytes(b"model")

            with patch("app.services.face_search.face_model_runtime_root_dir", return_value=root / "runtime_models"):
                report = service.prepare_face_data_purge()
                self.assertGreater(report["table_counts"]["face_index"], 0)
                self.assertTrue(report["ann_files"])
                self.assertEqual([str(model_cache)], report["model_cache_targets"])
                purge_result = service.purge_face_data(confirm=True)
            self.assertFalse(Path(f"{service.db_path}.faiss").exists())
            self.assertFalse(Path(f"{service.db_path}.faiss.json").exists())
            self.assertFalse(model_cache.exists())
            self.assertEqual([], service.load_indexed_faces(include_tiny_faces=True, include_hidden=True))
            self.assertTrue(purge_result["removed_ann_files"])

    def test_face_service_records_destructive_action_audit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "face.jpg"
            Image.new("RGB", (64, 64), (20, 30, 40)).save(image_path)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(str(image_path), 0, (0, 0, 28, 36), 0.99, np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                    FaceIndexRecord(str(image_path), 1, (32, 0, 60, 36), 0.98, np.array([0.0, 1.0, 0.0], dtype=np.float32)),
                ],
                mtime_ns=image_path.stat().st_mtime_ns,
                file_size=image_path.stat().st_size,
                assess_quality=False,
            )
            service.label_indexed_faces("Alice", [(str(image_path), 0)], similarity_threshold=0.5)
            service.accept_pending_face_labels([item.proposal_id for item in service.load_pending_face_labels(include_tiny_faces=True)])
            service.save_person_profile("Alice", notes="audit", favorite=True, hidden=False)
            service.hide_person("Alice")
            service.hide_face(str(image_path), 0)
            service.set_face_recognition_enabled(False)
            service.label_indexed_faces("Bob", [(str(image_path), 1)], similarity_threshold=0.5)
            pending = service.load_pending_face_labels(include_tiny_faces=True, include_hidden=True)
            service.reject_pending_face_labels([item.proposal_id for item in pending])
            service.purge_face_data(confirm=True)

            events = service.load_face_action_audit(limit=20)
            actions = [event.action for event in events]

            for expected in (
                "purge_face_data",
                "reject_pending_face_labels",
                "set_face_recognition_enabled",
                "hide_face",
                "hide_person",
                "save_person_profile",
                "accept_pending_face_labels",
            ):
                self.assertIn(expected, actions)
            accept_event = next(event for event in events if event.action == "accept_pending_face_labels")
            self.assertTrue(accept_event.reversible)
            purge_event = events[0]
            self.assertEqual("purge_face_data", purge_event.action)
            self.assertFalse(purge_event.reversible)
            self.assertIn("table_counts", purge_event.details)

    def test_face_labels_pending_and_prototypes_survive_safe_rescan_without_index_shift(self):
        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "group.jpg"
            Image.new("RGB", (96, 64), (20, 30, 40)).save(image_path)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(str(image_path), 0, (0, 0, 36, 36), 0.99, np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                    FaceIndexRecord(str(image_path), 1, (48, 0, 84, 36), 0.98, np.array([0.0, 1.0, 0.0], dtype=np.float32)),
                ],
                mtime_ns=image_path.stat().st_mtime_ns,
                file_size=image_path.stat().st_size,
                assess_quality=False,
            )
            service.label_indexed_faces("Alice", [(str(image_path), 0)], similarity_threshold=0.5)
            service.accept_pending_face_labels([item.proposal_id for item in service.load_pending_face_labels(include_tiny_faces=True)])
            service._queue_face_label_assignments([
                FaceLabelAssignment("Bob", str(image_path), 1, (48, 0, 84, 36), 0.95, source="manual_review", pending=True)
            ])

            service.save_face_records(
                [
                    FaceIndexRecord(str(image_path), 0, (49, 1, 85, 37), 0.98, np.array([0.0, 1.0, 0.0], dtype=np.float32)),
                    FaceIndexRecord(str(image_path), 1, (1, 1, 37, 37), 0.99, np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                ],
                mtime_ns=image_path.stat().st_mtime_ns,
                file_size=image_path.stat().st_size,
                assess_quality=False,
            )
            labels = service.list_face_labels(include_tiny_faces=True)
            self.assertEqual([("Alice", 1)], [(item.person_name, item.face_index) for item in labels])
            pending = service.load_pending_face_labels(include_tiny_faces=True)
            self.assertEqual([("Bob", 0)], [(item.person_name, item.face_index) for item in pending])
            prototypes = service.load_person_prototype_faces("Alice", include_tiny_faces=True)
            self.assertEqual([(str(image_path), 1)], [(item.image_path, item.face_index) for item in prototypes])

            service.save_face_records(
                [
                    FaceIndexRecord(str(image_path), 0, (49, 1, 85, 37), 0.98, np.array([0.0, 1.0, 0.0], dtype=np.float32)),
                ],
                mtime_ns=image_path.stat().st_mtime_ns,
                file_size=image_path.stat().st_size,
                assess_quality=False,
            )
            self.assertEqual([], service.list_face_labels(include_tiny_faces=True))
            self.assertEqual([], service.load_person_prototype_faces("Alice", include_tiny_faces=True))
            self.assertEqual([("Bob", 0)], [(item.person_name, item.face_index) for item in service.load_pending_face_labels(include_tiny_faces=True)])

    def test_load_person_prototype_faces_backfills_legacy_tiny_visibility(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tiny_image = root / "tiny.jpg"
            visible_image = root / "visible.jpg"
            for path, color in (
                (tiny_image, (20, 30, 40)),
                (visible_image, (30, 40, 50)),
            ):
                Image.new("RGB", (64, 64), color).save(path)
            db_path = root / "faces.sqlite3"
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=db_path,
            )
            service.save_face_records(
                [
                    FaceIndexRecord(str(tiny_image), 0, (0, 0, 20, 20), 0.99, np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                    FaceIndexRecord(str(visible_image), 0, (0, 0, 40, 40), 0.98, np.array([0.9, 0.1, 0.0], dtype=np.float32)),
                ],
                mtime_ns=1,
                file_size=1,
                assess_quality=False,
            )
            service.label_indexed_faces(
                "Alice",
                [(str(tiny_image), 0), (str(visible_image), 0)],
                similarity_threshold=0.55,
            )

            with sqlite3.connect(str(db_path)) as connection:
                connection.execute("UPDATE face_index SET is_tiny=0")
                connection.execute(
                    "INSERT OR REPLACE INTO face_settings(key, value) VALUES (?, ?)",
                    ("face_index_tiny_visibility_revision", "0"),
                )

            reloaded = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=db_path,
            )

            all_faces = reloaded.load_person_prototype_faces("Alice", include_tiny_faces=True)
            visible_faces = reloaded.load_person_prototype_faces("Alice", include_tiny_faces=False)

            self.assertEqual(
                {str(tiny_image), str(visible_image)},
                {face.image_path for face in all_faces},
            )
            self.assertEqual([str(visible_image)], [face.image_path for face in visible_faces])

            with sqlite3.connect(str(db_path)) as connection:
                rows = connection.execute(
                    "SELECT image_path, is_tiny FROM face_index ORDER BY image_path"
                ).fetchall()
            self.assertEqual(
                {
                    str(tiny_image): 1,
                    str(visible_image): 0,
                },
                {str(image_path): int(is_tiny) for image_path, is_tiny in rows},
            )

    def test_load_face_metadata_many_skips_hidden_faces_by_default(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_a = root / "alice.jpg"
            image_b = root / "bob.jpg"
            for path, color in (
                (image_a, (20, 30, 40)),
                (image_b, (30, 40, 50)),
            ):
                Image.new("RGB", (64, 64), color).save(path)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(
                        str(image_a),
                        0,
                        (0, 0, 36, 36),
                        0.99,
                        np.array([1.0, 0.0, 0.0], dtype=np.float32),
                        quality_status="clean",
                    ),
                    FaceIndexRecord(
                        str(image_b),
                        0,
                        (0, 0, 36, 36),
                        0.98,
                        np.array([0.0, 1.0, 0.0], dtype=np.float32),
                        quality_status="clean",
                    ),
                ],
                mtime_ns=1,
                file_size=1,
                assess_quality=False,
            )
            service.label_indexed_faces("Alice", [(str(image_a), 0)], similarity_threshold=0.5)
            service.label_indexed_faces("Bob", [(str(image_b), 0)], similarity_threshold=0.5)
            service.accept_pending_face_labels(
                [item.proposal_id for item in service.load_pending_face_labels(include_tiny_faces=True)]
            )
            with sqlite3.connect(str(root / "faces.sqlite3")) as connection:
                connection.execute(
                    "UPDATE face_index SET quality_status=? WHERE image_path=? AND face_index=?",
                    ("review", str(image_b), 0),
                )
            service.hide_face(str(image_b), 0)

            refs = [(str(image_a), 0), (str(image_b), 0), (str(image_a), 0)]
            visible_only = service.load_face_metadata_many(refs)
            including_hidden = service.load_face_metadata_many(refs, include_hidden=True)

            self.assertEqual({(str(image_a), 0): ("Alice", "clean")}, visible_only)
            self.assertEqual(
                {
                    (str(image_a), 0): ("Alice", "clean"),
                    (str(image_b), 0): ("Bob", "review"),
                },
                including_hidden,
            )

    def test_search_similar_faces_combines_multiple_example_embeddings(self):
        with TemporaryDirectory() as tmp:
            image_a = Path(tmp) / "a.jpg"
            image_b = Path(tmp) / "b.jpg"
            for path, color in (
                (image_a, (20, 30, 40)),
                (image_b, (30, 40, 50)),
            ):
                Image.new("RGB", (64, 64), color).save(path)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(str(image_a), 0, (0, 0, 32, 32), 0.99, np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                    FaceIndexRecord(str(image_b), 0, (0, 0, 32, 32), 0.98, np.array([0.9701425, 0.2425356, 0.0], dtype=np.float32)),
                ],
                mtime_ns=image_a.stat().st_mtime_ns,
                file_size=image_a.stat().st_size,
            )
            captured: dict[str, object] = {}

            def _fake_search(query_embedding, **kwargs):
                captured["query_embedding"] = np.asarray(query_embedding, dtype=np.float32)
                captured.update(kwargs)
                return []

            service._search_by_embedding = _fake_search  # type: ignore[method-assign]
            service.search_similar_faces([(str(image_a), 0), (str(image_b), 0)], top_k=5, min_score=0.0)
            expected = np.asarray([1.0, 0.0, 0.0], dtype=np.float32) + np.asarray([0.9701425, 0.2425356, 0.0], dtype=np.float32)
            expected = expected / np.linalg.norm(expected)
            self.assertTrue(np.allclose(captured["query_embedding"], expected, atol=1e-5))
            self.assertEqual({(str(image_a), 0), (str(image_b), 0)}, set(captured["exclude"]))

    def test_face_album_keeps_pending_proposals_out_of_normal_membership(self):
        """A pending name must be review-only, never a second album row."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_a = root / "alice.jpg"
            image_b = root / "unreviewed.jpg"
            for path, color in ((image_a, (20, 30, 40)), (image_b, (30, 40, 50))):
                Image.new("RGB", (64, 64), color).save(path)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=root / "faces.sqlite3",
            )
            service.save_face_records(
                [
                    FaceIndexRecord(str(image_a), 0, (0, 0, 36, 36), 0.99, np.array([1.0, 0.0], dtype=np.float32)),
                    FaceIndexRecord(str(image_b), 0, (0, 0, 36, 36), 0.98, np.array([0.0, 1.0], dtype=np.float32)),
                ],
                mtime_ns=1,
                file_size=1,
                assess_quality=False,
            )
            service.label_indexed_faces("Alice", [(str(image_a), 0)], similarity_threshold=0.5)
            service.accept_pending_face_labels(
                [assignment.proposal_id for assignment in service.load_pending_face_labels(include_tiny_faces=True)]
            )
            service.label_indexed_faces("Bob", [(str(image_b), 0)], similarity_threshold=0.5)

            initial = service.load_face_album_initial_page(
                group_kinds=("named", "unlabeled"), include_tiny_faces=True
            )
            self.assertEqual({"named", "unlabeled"}, {group.group_kind for group in initial.groups.items})
            self.assertNotIn("pending", {group.group_kind for group in initial.groups.items})
            self.assertIsNotNone(initial.members)
            self.assertEqual(str(image_a), initial.members.items[0].image_path)

            pending = service.load_face_album_group_page(group_kinds=("pending",), include_tiny_faces=True)
            self.assertEqual(["pending"], [group.group_kind for group in pending.items])
            pending_members = service.load_face_album_member_page("pending", include_tiny_faces=True)
            self.assertEqual([str(image_b)], [record.image_path for record in pending_members.items])

    def test_saved_identity_threshold_overrides_global_match_floor(self):
        with TemporaryDirectory() as tmp:
            image_a = Path(tmp) / "a.jpg"
            Image.new("RGB", (64, 64), (20, 30, 40)).save(image_a)
            service = FaceIndexService(
                detection_service=FakeFaceDetectionService(),
                embedding_service=FakeFaceEmbeddingService(),
                db_path=Path(tmp) / "faces.sqlite3",
            )
            service._save_person_prototype(
                "Alice",
                np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
                similarity_threshold=0.85,
            )
            captured: dict[str, object] = {}

            def _fake_search(query_embedding, **kwargs):
                captured["query_embedding"] = np.asarray(query_embedding, dtype=np.float32)
                captured.update(kwargs)
                return []

            service._search_by_embedding = _fake_search  # type: ignore[method-assign]
            service.search_by_person_name("Alice", include_tiny_faces=True)
            self.assertAlmostEqual(0.85, float(captured["min_face_score"]), places=5)

    def test_find_face_records_by_people_requires_all_requested_names(self):
        service = FaceIndexService(
            detection_service=FakeFaceDetectionService(),
            embedding_service=FakeFaceEmbeddingService(),
            db_path=Path("/tmp/faces-test.sqlite3"),
        )
        records = [
            IndexedFaceRecord("img1.jpg", 0, (0, 0, 20, 20), 0.9, np.zeros((3,), dtype=np.float32), person_name="Alice"),
            IndexedFaceRecord("img1.jpg", 1, (20, 0, 40, 20), 0.9, np.zeros((3,), dtype=np.float32), person_name="Bob"),
            IndexedFaceRecord("img2.jpg", 0, (0, 0, 20, 20), 0.9, np.zeros((3,), dtype=np.float32), person_name="Alice"),
        ]
        service.load_all_records = lambda **_kwargs: list(records)  # type: ignore[method-assign]
        results = service.find_face_records_by_people(["Alice", "Bob"], require_all=True)
        self.assertEqual(
            [("img1.jpg", 0), ("img1.jpg", 1)],
            [(record.image_path, int(record.face_index)) for record in results],
        )

    def test_find_face_records_queries_unknown_named_and_primary_people(self):
        service = FaceIndexService(
            detection_service=FakeFaceDetectionService(),
            embedding_service=FakeFaceEmbeddingService(),
            db_path=Path("/tmp/faces-test.sqlite3"),
        )
        records = [
            IndexedFaceRecord("img1.jpg", 0, (0, 0, 60, 60), 0.9, np.zeros((3,), dtype=np.float32), person_name="Alice"),
            IndexedFaceRecord("img1.jpg", 1, (65, 0, 85, 20), 0.9, np.zeros((3,), dtype=np.float32), person_name=""),
            IndexedFaceRecord("img2.jpg", 0, (0, 0, 80, 80), 0.9, np.zeros((3,), dtype=np.float32), person_name="Bob"),
            IndexedFaceRecord("img2.jpg", 1, (82, 0, 96, 14), 0.9, np.zeros((3,), dtype=np.float32), person_name="Carol"),
        ]
        service.load_all_records = lambda **_kwargs: list(records)  # type: ignore[method-assign]
        named = service.find_face_records_with_named_people()
        unknown = service.find_face_records_with_unknown_people()
        primary = service.find_face_records_with_primary_person("Bob")
        self.assertEqual(
            [("img1.jpg", 0), ("img2.jpg", 0), ("img2.jpg", 1)],
            [(record.image_path, int(record.face_index)) for record in named],
        )
        self.assertEqual([("img1.jpg", 1)], [(record.image_path, int(record.face_index)) for record in unknown])
        self.assertEqual([("img2.jpg", 0)], [(record.image_path, int(record.face_index)) for record in primary])

    def test_max_speed_profile_uses_more_workers_than_balanced(self):
        balanced = select_performance_profile("balanced")
        max_speed = select_performance_profile("max_speed")
        self.assertGreaterEqual(max_speed.thumbnail_workers, 1)
        self.assertGreaterEqual(max_speed.embedding_preprocess_workers, 1)
        self.assertIsNone(max_speed.backend_worker_cap)
        self.assertGreaterEqual(max_speed.embedding_memory_cache_size, balanced.embedding_memory_cache_size)

    def test_custom_ram_budget_pauses_before_reaching_target(self):
        from infra import performance

        with patch.object(performance, "_active_budgets", performance.ResourceBudgets(ram_mib=1024)), patch.object(
            performance, "resource_usage_bytes", return_value=950 * 1024**2,
        ), patch.dict(os.environ, {"CLUSTERLENS_WORKER_RAM_MIB": "0"}):
            self.assertTrue(performance.small_machine_memory_pressure())

    def test_embedding_cache_does_not_reset_on_disk_full(self):
        from infra import cache as cache_module

        service = CacheService()
        connection = MagicMock()
        failure = sqlite3.OperationalError("database or disk is full")
        failure.sqlite_errorcode = sqlite3.SQLITE_FULL
        connection.execute.side_effect = failure
        with patch.object(cache_module.sqlite3, "connect", return_value=connection), patch.object(service, "_reset_corrupt_db") as reset:
            with self.assertRaisesRegex(sqlite3.OperationalError, "disk is full"):
                service._connect()
            reset.assert_not_called()

    def test_custom_thumbnail_budget_prunes_only_rebuildable_previews(self):
        from app.services import thumbnails
        from infra.performance import ResourceBudgets

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = ThumbnailService()
            previews = root / "thumbs"
            previews.mkdir()
            original = root / "original.jpg"
            original.write_bytes(b"keep this photo")
            older = previews / "older.webp"
            newer = previews / "newer.webp"
            settings = SimpleNamespace(thumbnail_cache_dir=previews, thumbnail_cache_max_bytes=2 * 1024**2)
            with patch.object(service, "settings", settings):
                older.write_bytes(b"0" * 600_000)
                newer.write_bytes(b"1" * 600_000)
                service._record_disk_cache_entry(older, created=True)
                service._record_disk_cache_entry(newer, created=True)
                with patch.object(thumbnails, "active_resource_budgets", return_value=ResourceBudgets(thumbnail_mib=1)):
                    service.prune_cache()
            self.assertFalse(older.exists())
            self.assertTrue(newer.exists())
            self.assertEqual(b"keep this photo", original.read_bytes())

    def test_custom_embedding_disk_budget_preserves_cached_checkpoints(self):
        from infra import cache as cache_module
        from infra.performance import ResourceBudgets

        service = CacheService()
        vector = np.asarray([1, 2, 3], dtype=np.float32)
        service.put_embedding("finished-budget-test", "/finished.jpg", "fast_preview", vector)
        with patch.object(cache_module, "active_resource_budgets", return_value=ResourceBudgets(embedding_mib=1)):
            with self.assertRaisesRegex(ValueError, "embedding cache reached"):
                service.put_embedding("pending-budget-test", "/pending.jpg", "fast_preview", np.zeros(300_000, np.float32))
        np.testing.assert_array_equal(service.get_embedding("finished-budget-test"), vector)
        self.assertIsNone(service.get_embedding("pending-budget-test"))

    def test_low_memory_profile_uses_less_cache_and_parallelism_than_balanced(self):
        balanced = select_performance_profile("balanced")
        low_memory = select_performance_profile("low_memory")
        self.assertLessEqual(low_memory.thumbnail_workers, balanced.thumbnail_workers)
        self.assertLessEqual(low_memory.embedding_preprocess_workers, balanced.embedding_preprocess_workers)
        self.assertLess(low_memory.embedding_memory_cache_size, balanced.embedding_memory_cache_size)
        self.assertEqual(1, low_memory.backend_workers_for(3))

    def test_max_speed_profile_uses_fast_kmeans_backend(self):
        service = ClusteringService()
        rng = np.random.default_rng(42)
        matrix = rng.normal(size=(600, 8)).astype(np.float32)
        matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

        _clusters, metrics = service.cluster_prepared(
            matrix,
            8,
            backend="cosine-kmeans",
            performance_profile="max_speed",
        )

        self.assertEqual("cosine-kmeans-fast", metrics["backend"])

    def test_small_machine_profile_uses_incremental_global_kmeans(self):
        service = ClusteringService()
        rng = np.random.default_rng(42)
        matrix = rng.normal(size=(129, 8)).astype(np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        clusters, metrics = service.cluster_prepared(
            matrix,
            8,
            backend="cosine-kmeans",
            performance_profile="small_machine",
        )
        self.assertEqual("minibatch-kmeans-small-machine", metrics["backend"])
        self.assertEqual(129, sum(len(members) for members in clusters.values()))

    def test_small_machine_pipeline_reuses_cached_backend_and_mmap_index(self):
        class _EmbeddingService:
            def __init__(self):
                self.profiles = []
                self.model_manager = SimpleNamespace(
                    static_signature=lambda _model, _onnx: "fast_preview:onnx-cpu-fixture",
                    execution_policy=SimpleNamespace(
                        effective_mode="cpu", onnx_provider="CPUExecutionProvider"
                    ),
                )

            def embed_paths(self, image_paths, model_name, **_kwargs):
                _ = model_name
                self.profiles.append(_kwargs.get("performance_profile"))
                rng = np.random.default_rng(7)
                vectors = rng.normal(size=(len(image_paths), 12)).astype(np.float32)
                vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
                return list(zip(image_paths, vectors)), {
                    "cache_hits": 0,
                    "cache_misses": len(image_paths),
                    "batch_size": 1,
                    "model_device": "cpu",
                    "embedding_backend": "onnx",
                    "onnx_provider": "CPUExecutionProvider",
                    "skipped_decode": 2,
                    "skipped_oversize": 1,
                }

        class _ResultCache:
            build_result_key = staticmethod(ResultCacheService.build_result_key)

            def __init__(self):
                self.cached_key = None

            def load(self, key):
                if self.cached_key is None:
                    self.cached_key = key
                if key == self.cached_key:
                    return {0: [paths[0]], 1: [paths[1]]}, {"clustering_time_s": 1.0}
                return None

            def save(self, *_args):
                return None

        class _ClusteringService(ClusteringService):
            def __init__(self):
                super().__init__()
                self.prepare_sources = []
                self.prepare_profiles = []
                self.cluster_profiles = []

            def prepare_matrix_with_info(self, embeddings, pca_dim=None, similarity_mode="semantic", performance_profile=None):
                self.prepare_sources.append(type(embeddings))
                self.prepare_profiles.append(performance_profile)
                return super().prepare_matrix_with_info(
                    embeddings,
                    pca_dim=pca_dim,
                    similarity_mode=similarity_mode,
                    performance_profile=performance_profile,
                )

            def cluster_prepared(self, *args, **kwargs):
                self.cluster_profiles.append(kwargs.get("performance_profile"))
                return super().cluster_prepared(*args, **kwargs)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            fingerprints = []
            for index in range(129):
                path = root / f"{index}.jpg"
                path.write_bytes(b"fixture")
                stat = path.stat()
                paths.append(str(path))
                fingerprints.append((str(path), stat.st_mtime_ns, stat.st_size))

            index_service = EmbeddingIndexService()
            index_service.index_dir = root / "indexes"
            index_service.index_dir.mkdir()
            clustering_service = _ClusteringService()
            embedding_service = _EmbeddingService()
            pipeline = ClusteringPipelineService(
                embedding_service=embedding_service,
                clustering_service=clustering_service,
                embedding_index_service=index_service,
                result_cache_service=_ResultCache(),
            )
            request = ClusteringRequest(
                directory=str(root),
                embedding_models=["fast_preview"],
                num_clusters=8,
                clustering_backends=["cosine-kmeans", "sklearn"],
                recursive=True,
                similarity_mode="semantic",
                outlier_policy="assign",
                use_onnx=True,
                reuse_result_cache=True,
                source_paths=paths,
                source_fingerprints=fingerprints,
                performance_profile="small_machine",
            )

            first_result, first_metrics = pipeline.run(request)
            second_result, second_metrics = pipeline.run(request)

            self.assertEqual(129, sum(map(len, first_result.clusters_by_key["fast_preview::semantic::sklearn"].values())))
            self.assertTrue(first_metrics["backend_cache_hit[fast_preview::semantic::cosine-kmeans]"])
            self.assertTrue(second_metrics["index_reused[fast_preview]"])
            self.assertEqual(["small_machine", "small_machine"], embedding_service.profiles)
            self.assertEqual((2, 1), (first_metrics["skipped_decode"], first_metrics["skipped_oversize"]))
            self.assertEqual(
                (2, 1),
                (
                    first_result.metrics_by_key["fast_preview::semantic::cosine-kmeans"]["skipped_decode"],
                    first_result.metrics_by_key["fast_preview::semantic::cosine-kmeans"]["skipped_oversize"],
                ),
            )
            self.assertEqual([np.memmap, np.memmap], clustering_service.prepare_sources)
            self.assertEqual(["small_machine", "small_machine"], clustering_service.prepare_profiles)
            self.assertEqual(["small_machine", "small_machine"], clustering_service.cluster_profiles)
            self.assertEqual([0, 0], [second_result.metrics_by_key[key]["pca_components"] for key in (
                "fast_preview::semantic::cosine-kmeans", "fast_preview::semantic::sklearn"
            )])

    def test_pipeline_propagates_embedding_execution_policy_to_clustering(self):
        policy = ExecutionPolicy(
            preferred_mode="auto",
            effective_mode="cuda",
            torch_device="cuda",
            onnx_provider="CUDAExecutionProvider",
        )
        embedding_service = FakeEmbeddingService()
        embedding_service.model_manager = SimpleNamespace(execution_policy=policy)

        pipeline = ClusteringPipelineService(embedding_service=embedding_service)

        self.assertIs(policy, pipeline.clustering_service.execution_policy)
        self.assertTrue(pipeline.clustering_service.vector_compute.cuda_enabled)

    def test_main_import_does_not_pull_face_search_stack(self):
        script = (
            "import sys; "
            "sys.path.insert(0, r'%s'); "
            "import main; "
            "print('app.services.face_search' in sys.modules)"
        ) % str(Path(__file__).resolve().parents[1] / "src")
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
        self.assertEqual("False", completed.stdout.strip())

    def test_embedding_service_can_skip_cache_reads_and_still_write_embeddings(self):
        class FakeDevice:
            type = "cpu"

            def __str__(self):
                return "cpu"

        class FakeCacheLookupService:
            def __init__(self):
                self.get_calls = 0
                self.put_rows = []

            @staticmethod
            def build_embedding_key(image_path, model_name, signature):
                return f"{image_path}|{model_name}|{signature}"

            def build_embedding_keys(self, image_paths, model_name, signature, *, path_fingerprints=None):
                _ = path_fingerprints
                return [self.build_embedding_key(image_path, model_name, signature) for image_path in image_paths]

            def get_embeddings_many(self, cache_keys):
                self.get_calls += 1
                return {}

            def put_embeddings_many(self, rows):
                self.put_rows.extend(rows)

        class FakeModelManager:
            def __init__(self):
                self.device = FakeDevice()
                self.execution_policy = SimpleNamespace(
                    effective_mode="cpu",
                    onnx_provider="CPUExecutionProvider",
                    reason="test",
                )

            @staticmethod
            def get_bundle(model_name, use_onnx=False):
                return SimpleNamespace(
                    model_name=model_name,
                    signature="sig",
                    input_mode="tensor",
                    onnx_session=None,
                    family="torchvision",
                    preprocess=None,
                )

            @staticmethod
            def suggested_batch_size(model_name):
                _ = model_name
                return 2

        cache = FakeCacheLookupService()
        service = EmbeddingService(
            model_manager=FakeModelManager(),
            cache_service=cache,
            performance_profile=select_performance_profile("balanced"),
        )
        with patch.object(service, "_prepare_batch", side_effect=lambda bundle, batch_items: (list(batch_items), list(batch_items), 0.0)):
            with patch.object(
                service,
                "_run_model_with_backoff",
                side_effect=lambda bundle, prepared_batch: (
                    [np.asarray([1.0, 0.0], dtype=np.float32) for _ in prepared_batch],
                    False,
                ),
            ):
                embeddings, metrics = service.embed_paths(["a.jpg", "b.jpg"], "fake", use_cache_lookup=False)

        self.assertEqual(0, cache.get_calls)
        self.assertEqual(2, len(cache.put_rows))
        self.assertEqual(2, len(embeddings))
        self.assertEqual("disabled", metrics["embedding_cache_lookup"])
        self.assertEqual(0.0, metrics["cache_lookup_time_s"])
        self.assertEqual(0, metrics["cache_hits"])
        self.assertEqual(0, metrics["cache_misses"])

    def test_small_machine_embedding_checkpoint_persists_before_progress_cancellation(self):
        class FakeDevice:
            type = "cpu"

            def __str__(self):
                return "cpu"

        class FakeCache:
            def __init__(self):
                self.put_batches = []

            def build_embedding_keys(self, image_paths, model_name, signature, *, path_fingerprints=None):
                _ = (model_name, signature, path_fingerprints)
                return list(image_paths)

            def get_embeddings_many(self, _keys):
                return {}

            def put_embeddings_many(self, rows):
                self.put_batches.append(list(rows))

        class FakeModelManager:
            device = FakeDevice()
            execution_policy = SimpleNamespace(
                effective_mode="cpu", onnx_provider="CPUExecutionProvider", reason="fixture"
            )

            @staticmethod
            def get_bundle(model_name, use_onnx=False):
                return SimpleNamespace(
                    model_name=model_name,
                    signature="fixture-signature",
                    input_mode="tensor",
                    onnx_session=None,
                    family="torchvision",
                    preprocess=None,
                )

            @staticmethod
            def suggested_batch_size(_model_name):
                return 1

        cache = FakeCache()
        service = EmbeddingService(
            model_manager=FakeModelManager(),
            cache_service=cache,
            performance_profile=select_performance_profile("small_machine"),
        )

        def cancel_from_progress(_done, _total, stage):
            if stage.startswith("Embedding images"):
                raise RuntimeError("cancelled from progress callback")

        with patch.object(
            service,
            "_prepare_batch",
            side_effect=lambda _bundle, items, **_kwargs: (list(items), list(items), 0.0),
        ), patch.object(
            service,
            "_run_model_with_backoff",
            side_effect=lambda _bundle, items: ([np.asarray([1.0, 0.0], dtype=np.float32) for _ in items], False),
        ), patch("ml.embeddings.small_machine_memory_pressure", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "cancelled from progress"):
                service.embed_paths(
                    ["one.jpg", "two.jpg"],
                    "fast_preview",
                    use_cache_lookup=False,
                    progress_callback=cancel_from_progress,
                )

        self.assertEqual(1, len(cache.put_batches))
        self.assertEqual(("one.jpg", "one.jpg", "fast_preview"), cache.put_batches[0][0][:3])

    def test_small_machine_embedding_rejects_oversized_image_before_decode(self):
        class LargeImage:
            width = 5001
            height = 5000

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def convert(self, _mode):
                raise AssertionError("oversized image must not be decoded")

        with patch("ml.embeddings.Image.open", return_value=LargeImage()):
            with self.assertRaisesRegex(ValueError, "25,000,000 pixels"):
                EmbeddingService._load_tensor(
                    "large.jpg",
                    lambda image: image,
                    max_decode_pixels=25_000_000,
                )

    def test_small_machine_onnx_session_options_bound_cpu_threads(self):
        from app.services import onnx_models

        class SessionOptions:
            intra_op_num_threads = 0
            inter_op_num_threads = 0
            execution_mode = None

        fake_ort = SimpleNamespace(
            SessionOptions=SessionOptions,
            ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL="sequential"),
        )
        service = OnnxModelService(performance_profile=select_performance_profile("small_machine"))
        with patch.object(onnx_models, "ort", fake_ort):
            options = service._session_options()

        self.assertEqual(1, options.intra_op_num_threads)
        self.assertEqual(1, options.inter_op_num_threads)
        self.assertEqual("sequential", options.execution_mode)

    def test_embedding_service_enabled_lookup_uses_cache_reads_and_preserves_hit_miss_metrics(self):
        class FakeDevice:
            type = "cpu"

            def __str__(self):
                return "cpu"

        class FakeCacheLookupService:
            def __init__(self):
                self.get_calls = 0
                self.put_rows = []

            @staticmethod
            def build_embedding_key(image_path, model_name, signature):
                return f"{image_path}|{model_name}|{signature}"

            def build_embedding_keys(self, image_paths, model_name, signature, *, path_fingerprints=None):
                _ = path_fingerprints
                return [self.build_embedding_key(image_path, model_name, signature) for image_path in image_paths]

            def get_embeddings_many(self, cache_keys):
                self.get_calls += 1
                return {cache_keys[0]: np.asarray([9.0, 9.0], dtype=np.float32)}

            def put_embeddings_many(self, rows):
                self.put_rows.extend(rows)

        class FakeModelManager:
            def __init__(self):
                self.device = FakeDevice()
                self.execution_policy = SimpleNamespace(
                    effective_mode="cpu",
                    onnx_provider="CPUExecutionProvider",
                    reason="test",
                )

            @staticmethod
            def get_bundle(model_name, use_onnx=False):
                return SimpleNamespace(
                    model_name=model_name,
                    signature="sig",
                    input_mode="tensor",
                    onnx_session=None,
                    family="torchvision",
                    preprocess=None,
                )

            @staticmethod
            def suggested_batch_size(model_name):
                _ = model_name
                return 2

        cache = FakeCacheLookupService()
        service = EmbeddingService(
            model_manager=FakeModelManager(),
            cache_service=cache,
            performance_profile=select_performance_profile("balanced"),
        )
        with patch.object(service, "_prepare_batch", side_effect=lambda bundle, batch_items: (list(batch_items), list(batch_items), 0.0)):
            with patch.object(
                service,
                "_run_model_with_backoff",
                side_effect=lambda bundle, prepared_batch: (
                    [np.asarray([1.0, 0.0], dtype=np.float32) for _ in prepared_batch],
                    False,
                ),
            ):
                embeddings, metrics = service.embed_paths(["a.jpg", "b.jpg"], "fake", use_cache_lookup=True)

        self.assertEqual(1, cache.get_calls)
        self.assertEqual(1, len(cache.put_rows))
        self.assertEqual(2, len(embeddings))
        self.assertEqual("enabled", metrics["embedding_cache_lookup"])
        self.assertEqual(1, metrics["cache_hits"])
        self.assertEqual(1, metrics["cache_misses"])

    def test_embedding_service_full_static_cache_hit_skips_model_load(self):
        class FakeDevice:
            type = "cpu"

            def __str__(self):
                return "cpu"

        class FakeCacheLookupService:
            def __init__(self):
                self.get_calls = 0
                self.put_rows = []

            @staticmethod
            def build_embedding_key(image_path, model_name, signature):
                return f"{image_path}|{model_name}|{signature}"

            def build_embedding_keys(self, image_paths, model_name, signature, *, path_fingerprints=None):
                _ = path_fingerprints
                return [self.build_embedding_key(image_path, model_name, signature) for image_path in image_paths]

            def get_embeddings_many(self, cache_keys):
                self.get_calls += 1
                return {
                    cache_key: np.asarray([float(index), 1.0], dtype=np.float32)
                    for index, cache_key in enumerate(cache_keys)
                }

            def put_embeddings_many(self, rows):
                self.put_rows.extend(rows)

        class FakeModelManager:
            def __init__(self):
                self.device = FakeDevice()
                self.execution_policy = SimpleNamespace(
                    effective_mode="cpu",
                    onnx_provider="CPUExecutionProvider",
                    reason="test",
                )

            @staticmethod
            def static_signature(model_name, use_onnx=False):
                _ = (model_name, use_onnx)
                return "static-test-signature"

            @staticmethod
            def get_bundle(model_name, use_onnx=False):
                _ = (model_name, use_onnx)
                raise AssertionError("get_bundle should not run when every embedding is cached")

        cache = FakeCacheLookupService()
        service = EmbeddingService(
            model_manager=FakeModelManager(),
            cache_service=cache,
            performance_profile=select_performance_profile("balanced"),
        )

        embeddings, metrics = service.embed_paths(["a.jpg", "b.jpg"], "fake", use_cache_lookup=True)

        self.assertEqual(1, cache.get_calls)
        self.assertEqual([], cache.put_rows)
        self.assertEqual(2, len(embeddings))
        self.assertEqual("cache", metrics["embedding_backend"])
        self.assertEqual(0.0, metrics["model_load_time_s"])
        self.assertEqual(2, metrics["cache_hits"])
        self.assertEqual(0, metrics["cache_misses"])
        self.assertIn("Skipped model load", metrics["runtime_reason"])

    def test_embedding_cuda_oom_bisects_until_each_item_succeeds(self):
        service = object.__new__(EmbeddingService)
        service.model_manager = SimpleNamespace(device=SimpleNamespace(type="cuda"))
        bundle = SimpleNamespace(input_mode="tensor")
        prepared = {"tensor": torch.zeros((4, 2), dtype=torch.float32), "phash": None}
        observed_batch_sizes: list[int] = []

        def _run(_bundle, batch):
            size = int(batch["tensor"].shape[0])
            observed_batch_sizes.append(size)
            if size > 1:
                raise RuntimeError("CUDA out of memory: injected fixture")
            return [np.asarray([float(size), 0.0], dtype=np.float32)]

        with patch.object(service, "_run_model", side_effect=_run), patch(
            "ml.embeddings.torch.cuda.empty_cache"
        ) as empty_cache:
            outputs, used_backoff = service._run_model_with_backoff(bundle, prepared)

        self.assertTrue(used_backoff)
        self.assertEqual(4, len(outputs))
        self.assertEqual([4, 2, 1, 1, 2, 1, 1], observed_batch_sizes)
        self.assertEqual(3, empty_cache.call_count)

    def test_embedding_cpu_oom_is_reported_without_cuda_backoff(self):
        service = object.__new__(EmbeddingService)
        service.model_manager = SimpleNamespace(device=SimpleNamespace(type="cpu"))
        bundle = SimpleNamespace(input_mode="tensor")
        prepared = {"tensor": torch.zeros((2, 2), dtype=torch.float32), "phash": None}

        with patch.object(service, "_run_model", side_effect=RuntimeError("CPU out of memory: injected fixture")), patch(
            "ml.embeddings.torch.cuda.empty_cache"
        ) as empty_cache:
            with self.assertRaisesRegex(RuntimeError, "CPU out of memory"):
                service._run_model_with_backoff(bundle, prepared)

        empty_cache.assert_not_called()

    def test_embedding_cuda_single_item_oom_is_reported_without_retry_loop(self):
        service = object.__new__(EmbeddingService)
        service.model_manager = SimpleNamespace(device=SimpleNamespace(type="cuda"))
        bundle = SimpleNamespace(input_mode="tensor")
        prepared = {"tensor": torch.zeros((1, 2), dtype=torch.float32), "phash": None}

        with patch.object(service, "_run_model", side_effect=RuntimeError("CUDA out of memory: injected fixture")), patch(
            "ml.embeddings.torch.cuda.empty_cache"
        ) as empty_cache:
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                service._run_model_with_backoff(bundle, prepared)

        empty_cache.assert_not_called()

    def test_pipeline_runs_multiple_backends_and_builds_membership(self):
        with TemporaryDirectory() as tmp:
            paths = []
            for index in range(4):
                image_path = Path(tmp) / f"{index}.png"
                Image.new("RGB", (16, 16), (index * 30, index * 30, index * 30)).save(image_path)
                paths.append(str(image_path))
            clustering_service = FakeClusteringService()
            embedding_service = FakeEmbeddingService()
            pipeline = ClusteringPipelineService(
                discovery_service=FakeDiscoveryService(paths),
                embedding_service=embedding_service,
                clustering_service=clustering_service,
                embedding_index_service=EmbeddingIndexService(),
                result_cache_service=ResultCacheService(),
            )
            result, metrics = pipeline.run(
                ClusteringRequest(
                    directory=str(tmp),
                    embedding_models=["fake"],
                    num_clusters=2,
                    clustering_backends=["cosine-kmeans", "graph"],
                    recursive=True,
                    similarity_mode="cosine",
                    outlier_policy="assign",
                    use_onnx=False,
                    reuse_result_cache=False,
                    use_embedding_cache_lookup=False,
                )
            )
            key_kmeans = "fake::cosine::cosine-kmeans"
            key_graph = "fake::cosine::graph"
            self.assertIn(key_kmeans, result.clusters_by_key)
            self.assertIn(key_graph, result.clusters_by_key)
            self.assertIn(key_kmeans, result.cluster_explanations_by_key)
            self.assertEqual(2, result.cluster_explanations_by_key[key_kmeans][0].cluster_size)
            self.assertEqual(0, result.membership_by_image[paths[0]][key_kmeans]["cluster_id"])
            self.assertEqual(10, result.membership_by_image[paths[0]][key_graph]["cluster_id"])
            self.assertIn("clustering_backends", metrics)
            self.assertEqual([False], embedding_service.use_cache_lookup_values)
            self.assertEqual("disabled", metrics["embedding_cache_lookup"])
            self.assertEqual(1, clustering_service.prepare_calls)

    def test_pipeline_does_not_cache_cuda_fallback_under_gpu_signature(self):
        class _FallbackClusteringService(FakeClusteringService):
            @staticmethod
            def result_cache_signature(_backend, _mode, _profile, backend_options=None):
                _ = backend_options
                return "clustering-v2:cuda-cuml-hdbscan"

            def cluster_prepared(self, embeddings, num_clusters, **kwargs):
                _ = (embeddings, num_clusters, kwargs)
                return {0: [0], 1: [1]}, {
                    "compute_device": "cpu",
                    "compute_implementation": "hdbscan-native",
                    "compute_fallback_reason": "CUDA HDBSCAN failed: fixture failure",
                }

        class _MissCache:
            def __init__(self):
                self.keys = []
                self.save_calls = []

            def build_result_key(self, **kwargs):
                self.keys.append(kwargs)
                return json.dumps(kwargs, sort_keys=True)

            @staticmethod
            def load(_key):
                return None

            def save(self, *args):
                self.save_calls.append(args)

        with TemporaryDirectory() as tmp:
            paths = []
            for index in range(2):
                image_path = Path(tmp) / f"fallback_{index}.png"
                Image.new("RGB", (8, 8), (index * 20, 0, 0)).save(image_path)
                paths.append(str(image_path))
            cache = _MissCache()
            pipeline = ClusteringPipelineService(
                discovery_service=FakeDiscoveryService(paths),
                embedding_service=FakeEmbeddingService(),
                clustering_service=_FallbackClusteringService(),
                embedding_index_service=EmbeddingIndexService(),
                result_cache_service=cache,
            )

            result, _metrics = pipeline.run(
                ClusteringRequest(
                    directory=str(tmp),
                    embedding_models=["fake"],
                    num_clusters=2,
                    clustering_backends=["hdbscan"],
                    recursive=True,
                    similarity_mode="cosine",
                    outlier_policy="keep",
                    use_onnx=False,
                    reuse_result_cache=True,
                    backend_options_by_backend={"hdbscan": {"min_cluster_size": 3}},
                )
            )

            self.assertEqual([], cache.save_calls)
            self.assertEqual(
                {"min_cluster_size": 3},
                result.metrics_by_key["fake::cosine::hdbscan"]["backend_options"],
            )
            self.assertTrue(cache.keys)
            self.assertTrue(all(item["backend_options"] == {"min_cluster_size": 3} for item in cache.keys))

    def test_pipeline_full_result_cache_hit_skips_embedding_prepare_and_index_for_basic_runs(self):
        with TemporaryDirectory() as tmp:
            paths = []
            for index in range(4):
                image_path = Path(tmp) / f"cached_{index}.png"
                Image.new("RGB", (16, 16), (index * 20, index * 20, index * 20)).save(image_path)
                paths.append(str(image_path))
            clustering_service = FakeClusteringService()
            embedding_service = FakeEmbeddingService()
            result_cache_service = AlwaysHitResultCacheService(paths)
            pipeline = ClusteringPipelineService(
                discovery_service=FakeDiscoveryService(paths),
                embedding_service=embedding_service,
                clustering_service=clustering_service,
                embedding_index_service=EmbeddingIndexService(),
                result_cache_service=result_cache_service,
            )

            result, metrics = pipeline.run(
                ClusteringRequest(
                    directory=str(tmp),
                    embedding_models=["fake"],
                    num_clusters=2,
                    clustering_backends=["cosine-kmeans", "graph"],
                    recursive=True,
                    similarity_mode="semantic",
                    similarity_modes=["semantic", "cosine"],
                    outlier_policy="assign",
                    use_onnx=False,
                    reuse_result_cache=True,
                    use_embedding_cache_lookup=True,
                    generate_cluster_explanations=False,
                )
            )

            expected_keys = {
                "fake::semantic::cosine-kmeans",
                "fake::semantic::graph",
                "fake::cosine::cosine-kmeans",
                "fake::cosine::graph",
            }
            self.assertEqual(expected_keys, set(result.clusters_by_key))
            self.assertEqual({}, result.cluster_explanations_by_key)
            self.assertEqual([], embedding_service.use_cache_lookup_values)
            self.assertEqual(0, clustering_service.prepare_calls)
            self.assertEqual(4, len(result_cache_service.load_calls))
            self.assertEqual([], result_cache_service.save_calls)
            self.assertTrue(metrics["full_result_cache_hit"])
            self.assertEqual("result-cache-hit", metrics["embedding_stage_skipped"])
            self.assertEqual("skipped", metrics["embedding_backend"])
            self.assertEqual(0.0, metrics["embedding_time_s"])
            self.assertEqual(0.0, metrics["prepared_matrix_time_s"])
            self.assertEqual(0.0, metrics["clustering_time_s"])
            self.assertEqual(0.0, metrics["backend_wall_time_s"])
            self.assertEqual("skipped-result-cache-hit", metrics["index_reuse"])
            self.assertEqual(2, metrics["prepared_matrix_dim[fake::semantic]"])
            self.assertEqual(2, metrics["prepared_matrix_dim[fake::cosine]"])
            self.assertTrue(metrics["backend_cache_hit[fake::semantic::cosine-kmeans]"])
            self.assertEqual(0, result.membership_by_image[paths[0]]["fake::semantic::cosine-kmeans"]["cluster_id"])

    def test_pipeline_expands_similarity_modes_without_reembedding(self):
        with TemporaryDirectory() as tmp:
            paths = []
            for index in range(4):
                image_path = Path(tmp) / f"multi_{index}.png"
                Image.new("RGB", (16, 16), (index * 20, index * 20, index * 20)).save(image_path)
                paths.append(str(image_path))
            clustering_service = FakeClusteringService()
            embedding_service = FakeEmbeddingService()
            pipeline = ClusteringPipelineService(
                discovery_service=FakeDiscoveryService(paths),
                embedding_service=embedding_service,
                clustering_service=clustering_service,
                embedding_index_service=EmbeddingIndexService(),
                result_cache_service=ResultCacheService(),
            )

            result, metrics = pipeline.run(
                ClusteringRequest(
                    directory=str(tmp),
                    embedding_models=["fake"],
                    num_clusters=2,
                    clustering_backends=["cosine-kmeans"],
                    recursive=True,
                    similarity_mode="semantic",
                    similarity_modes=["semantic", "cosine"],
                    outlier_policy="assign",
                    use_onnx=False,
                    reuse_result_cache=False,
                    use_embedding_cache_lookup=False,
                    backend_options_by_backend={
                        "cosine-kmeans": {"n_init": 6, "max_iter": 150, "seed": 11}
                    },
                )
            )

            self.assertIn("fake::semantic::cosine-kmeans", result.clusters_by_key)
            self.assertIn("fake::cosine::cosine-kmeans", result.clusters_by_key)
            self.assertIn("fake::semantic::cosine-kmeans", result.cluster_explanations_by_key)
            self.assertEqual([False], embedding_service.use_cache_lookup_values)
            self.assertEqual(2, clustering_service.prepare_calls)
            self.assertEqual("semantic, cosine", metrics["similarity_modes"])
            self.assertEqual(
                [
                    {
                        "backend": "cosine-kmeans",
                        "backend_options": {"n_init": 6, "max_iter": 150, "seed": 11},
                    },
                    {
                        "backend": "cosine-kmeans",
                        "backend_options": {"n_init": 6, "max_iter": 150, "seed": 11},
                    },
                ],
                clustering_service.cluster_calls,
            )
            self.assertEqual(
                {"n_init": 6, "max_iter": 150, "seed": 11},
                result.metrics_by_key["fake::semantic::cosine-kmeans"]["backend_options"],
            )
            self.assertEqual(2, metrics["prepared_matrix_dim[fake::semantic]"])
            self.assertEqual(2, metrics["prepared_matrix_dim[fake::cosine]"])
            self.assertIn("semantic full vector", metrics["similarity_space[fake::semantic]"])
            self.assertIn("cosine full vector", metrics["similarity_space[fake::cosine]"])
            explanation = result.cluster_explanations_by_key["fake::semantic::cosine-kmeans"][0]
            self.assertEqual("semantic", explanation.similarity_mode)
            self.assertIn("semantic full vector", explanation.similarity_space)
            self.assertEqual((1.0, 1.0), explanation.member_cohesion_scores)

    def test_pipeline_emits_cluster_meanings_when_enabled(self):
        with TemporaryDirectory() as tmp:
            paths = []
            for index in range(4):
                image_path = Path(tmp) / f"meaning_{index}.png"
                Image.new("RGB", (16, 16), (index * 20, index * 20, index * 20)).save(image_path)
                paths.append(str(image_path))
            meaning_service = FakeClusterMeaningService()
            pipeline = ClusteringPipelineService(
                discovery_service=FakeDiscoveryService(paths),
                embedding_service=FakeEmbeddingService(),
                clustering_service=FakeClusteringService(),
                embedding_index_service=EmbeddingIndexService(),
                result_cache_service=ResultCacheService(),
                cluster_meaning_service=meaning_service,
            )

            result, metrics = pipeline.run(
                ClusteringRequest(
                    directory=str(tmp),
                    embedding_models=["fake"],
                    num_clusters=2,
                    clustering_backends=["cosine-kmeans"],
                    recursive=True,
                    similarity_mode="semantic",
                    outlier_policy="assign",
                    use_onnx=False,
                    reuse_result_cache=False,
                    use_embedding_cache_lookup=False,
                    generate_cluster_meanings=True,
                    cluster_meaning_model="auto",
                )
            )

            self.assertEqual(1, len(meaning_service.calls))
            self.assertIn("fake::semantic::cosine-kmeans", result.cluster_meanings_by_key)
            self.assertEqual("ok", metrics["cluster_meaning_status"])

    def test_pipeline_omits_cluster_meanings_when_disabled(self):
        with TemporaryDirectory() as tmp:
            paths = []
            for index in range(4):
                image_path = Path(tmp) / f"no_meaning_{index}.png"
                Image.new("RGB", (16, 16), (index * 20, index * 20, index * 20)).save(image_path)
                paths.append(str(image_path))
            meaning_service = FakeClusterMeaningService()
            pipeline = ClusteringPipelineService(
                discovery_service=FakeDiscoveryService(paths),
                embedding_service=FakeEmbeddingService(),
                clustering_service=FakeClusteringService(),
                embedding_index_service=EmbeddingIndexService(),
                result_cache_service=ResultCacheService(),
                cluster_meaning_service=meaning_service,
            )

            result, _metrics = pipeline.run(
                ClusteringRequest(
                    directory=str(tmp),
                    embedding_models=["fake"],
                    num_clusters=2,
                    clustering_backends=["cosine-kmeans"],
                    recursive=True,
                    similarity_mode="semantic",
                    outlier_policy="assign",
                    use_onnx=False,
                    reuse_result_cache=False,
                    use_embedding_cache_lookup=False,
                )
            )

            self.assertEqual([], meaning_service.calls)
            self.assertEqual({}, result.cluster_meanings_by_key)

    def test_pipeline_can_cluster_explicit_source_paths(self):
        with TemporaryDirectory() as tmp:
            paths = []
            for index in range(4):
                image_path = Path(tmp) / f"ws_{index}.png"
                Image.new("RGB", (16, 16), (index * 20, index * 20, index * 20)).save(image_path)
                paths.append(str(image_path))
            pipeline = ClusteringPipelineService(
                discovery_service=FakeDiscoveryService([]),
                embedding_service=FakeEmbeddingService(),
                clustering_service=FakeClusteringService(),
                embedding_index_service=EmbeddingIndexService(),
                result_cache_service=ResultCacheService(),
            )
            result, metrics = pipeline.run(
                ClusteringRequest(
                    directory="missing",
                    embedding_models=["fake"],
                    num_clusters=2,
                    clustering_backends=["cosine-kmeans"],
                    recursive=True,
                    similarity_mode="cosine",
                    outlier_policy="assign",
                    use_onnx=False,
                    reuse_result_cache=False,
                    source_paths=paths,
                )
            )
            self.assertEqual("working_set", metrics["source_scope"])
            self.assertEqual(set(paths), set(result.membership_by_image.keys()))

    def test_basic_grouping_sizes_to_readable_photos_and_keeps_weak_matches_out(self):
        with TemporaryDirectory() as tmp:
            paths = [str(Path(tmp) / f"{index}.jpg") for index in range(4)]
            for path in paths:
                Image.new("RGB", (8, 8)).save(path)

            class PartialEmbeddings(FakeEmbeddingService):
                def embed_paths(self, image_paths, model_name, progress_callback=None, use_onnx=False, use_cache_lookup=True, path_fingerprints=None):
                    vectors, metrics = super().embed_paths(
                        image_paths, model_name, progress_callback, use_onnx, use_cache_lookup, path_fingerprints,
                    )
                    return vectors[:3], {**metrics, "skipped_decode": 1}

            pipeline = ClusteringPipelineService(
                discovery_service=FakeDiscoveryService([]),
                embedding_service=PartialEmbeddings(),
                clustering_service=ClusteringService(),
                embedding_index_service=EmbeddingIndexService(),
                result_cache_service=ResultCacheService(),
            )
            result, metrics = pipeline.run(ClusteringRequest(
                directory=tmp, embedding_models=["fake"], num_clusters=12,
                clustering_backends=["cosine-kmeans"], recursive=True, similarity_mode="cosine",
                outlier_policy="basic_similarity", use_onnx=False, reuse_result_cache=False,
                source_paths=paths, automatic_grouping=True, generate_cluster_explanations=False,
            ))
            groups = result.clusters_by_key["fake::cosine::cosine-kmeans"]
            self.assertEqual(paths[:2], groups[0])
            self.assertEqual([paths[2]], groups[-1])
            self.assertEqual(1, metrics["skipped_decode"])


if __name__ == "__main__":
    unittest.main()
