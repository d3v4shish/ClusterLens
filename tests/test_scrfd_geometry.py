from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app.services.face_search import (
    AnimalFaceDetectionService,
    DetectedFace,
    FaceIndexRecord,
    FaceIndexService,
)


class ScrfdOutputs:
    """Synthetic heads representing the two supported ONNX export conventions."""

    def __init__(self, pixel_units: bool) -> None:
        self.pixel_units = pixel_units
        self.outputs = {}
        for stride in (8, 16, 32):
            side = 64 // stride
            size = side * side * 2
            scores = np.zeros((size, 1), dtype=np.float32)
            boxes = np.zeros((size, 4), dtype=np.float32)
            landmarks = np.zeros((size, 10), dtype=np.float32)
            if stride == 8:
                index = (3 * side + 4) * 2
                multiplier = 1.0 if pixel_units else 1 / stride
                scores[index] = 0.95
                boxes[index] = np.asarray((12, 13, 13, 14)) * multiplier
                landmarks[index] = np.asarray((-6, -5, 5, -5, 0, 0, -4, 7, 4, 7)) * multiplier
            for name, array in (("box", boxes), ("score", scores), ("lmk5pt", landmarks)):
                self.outputs[f"{name}_{stride}"] = array[np.newaxis]

    def get_inputs(self):
        return [SimpleNamespace(name="blob", shape=(1, 3, 64, 64))]

    def get_outputs(self):
        return [SimpleNamespace(name=name) for name in self.outputs]

    def get_modelmeta(self):
        metadata = {
            "AncStrides": "[8,16,32]", "AncScales": "[1,2]", "ColorMode": '"rgb"',
            "Mean": "[128,128,128]", "Std": "[127.5,127.5,127.5]",
        } if self.pixel_units else {}
        return SimpleNamespace(custom_metadata_map=metadata)

    def run(self, output_names, inputs):
        if self.pixel_units:
            assert inputs["blob"][0, :, 0, 0] == pytest.approx([(250 - 128) / 127.5, (40 - 128) / 127.5, (20 - 128) / 127.5])
        return [self.outputs[name] for name in output_names]


@pytest.mark.parametrize("pixel_units", (True, False))
def test_scrfd_decodes_boxes_and_landmarks_in_photo_coordinates(pixel_units: bool) -> None:
    detector = object.__new__(AnimalFaceDetectionService)
    detector.score_threshold = 0.35
    photo = Image.new("RGB", (128, 96), (250, 40, 20))
    faces = detector._detect_scrfd(ScrfdOutputs(pixel_units), photo, "fixture.jpg")
    assert len(faces) == 1
    assert faces[0].bbox == (40, 22, 90, 76)
    assert faces[0].landmarks[0] == pytest.approx((52, 38))


def test_corrected_decoder_refreshes_unreviewed_scan_rows_once(tmp_path, monkeypatch) -> None:
    class Detector:
        def __init__(self):
            self.paths = []

        def detect_faces_in_image(self, path, image):
            self.paths.append(path)
            bbox = (30, 35, 80, 95)
            return [DetectedFace(path, bbox, 0.95, image.crop(bbox))]

    class Embedder:
        @staticmethod
        def embed_faces(images):
            return np.tile(np.asarray([[1.0, 0.0]], dtype=np.float32), (len(images), 1))

    detector = Detector()
    db = FaceIndexService(
        detection_service=detector, embedding_service=Embedder(),
        db_path=tmp_path / "face_index.db", store_names_locally=True,
    )
    paths = []
    for filename in ("unreviewed.jpg", "reviewed.jpg"):
        photo = tmp_path / filename
        Image.new("RGB", (140, 150), "red").save(photo)
        stats = photo.stat()
        path = str(photo)
        paths.append(path)
        db.save_face_records(
            [FaceIndexRecord(path, 0, (0, 0, 139, 149), 0.95, np.asarray([1.0, 0.0]))],
            stats.st_mtime_ns, stats.st_size, assess_quality=False,
        )
    db.label_indexed_faces_with_metadata("Saved name", [(paths[1], 0)])
    with db._connect() as connection:
        connection.execute("UPDATE face_scan_images SET geometry_revision=0")
    monkeypatch.setattr(db, "_uses_scrfd_pixel_export", lambda: False)
    assert db.index_paths(paths)["skipped_unchanged"] == 2
    monkeypatch.setattr(db, "_uses_scrfd_pixel_export", lambda: True)

    results = db.index_paths(paths)
    assert detector.paths == paths[:1]
    assert results["skipped_reviewed"] == 1
    assert db.load_image_faces(paths[0], include_tiny_faces=True)[0].face_bbox == (30, 35, 80, 95)
    assert db.load_face_record(paths[1], 0).person_name == "Saved name"
    assert db.index_paths(paths)["skipped_unchanged"] == 1
    assert detector.paths == paths[:1]
