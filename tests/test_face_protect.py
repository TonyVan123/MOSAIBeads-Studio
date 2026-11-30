import cv2
import numpy as np
import pytest
from PIL import Image

from mosaibeads.core import ConvertConfig, cleanup_orphan_beads, convert_image
from mosaibeads.core.downscale import pool_mask_any
from mosaibeads.core.face_protect import build_face_feature_maps, detect_faces, enhance_face_microcontrast
from mosaibeads.palettes import load_palette, srgb_to_lab
from mosaibeads.paths import get_project_root


SAMPLES = get_project_root() / "assets" / "samples"
PORTRAIT = SAMPLES / "portrait_astronaut.png"


def _sample_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def test_detect_astronaut_face_and_landmarks():
    rgb = _sample_rgb(PORTRAIT)
    height, width = rgb.shape[:2]
    (face,) = detect_faces(rgb)
    x, y, w, h = face.bbox
    assert 0 <= x < x + w <= width and 0 <= y < y + h <= height
    assert 0.70 <= face.score <= 1
    landmarks = (face.right_eye, face.left_eye, face.nose, face.right_mouth, face.left_mouth)
    assert len(set(landmarks)) == 5
    assert all(x <= px < x + w and y <= py < y + h for px, py in landmarks)


@pytest.mark.parametrize("filename", ["landscape_moraine.jpg", "logo_tux.png", "pet_chelsea.png"])
def test_detect_faces_on_negative_samples(filename):
    assert detect_faces(_sample_rgb(SAMPLES / filename)) == []


def test_detect_faces_falls_back_without_model_or_detector(tmp_path, monkeypatch):
    rgb = _sample_rgb(PORTRAIT)
    assert detect_faces(rgb, model_path=tmp_path / "missing.onnx") == []
    assert detect_faces(rgb[:23]) == []
    monkeypatch.delattr(cv2, "FaceDetectorYN", raising=False)
    assert detect_faces(rgb) == []


def test_capped_detection_and_feature_maps_cover_multiple_faces():
    rgb = np.tile(_sample_rgb(PORTRAIT), (1, 3, 1))
    faces = sorted(detect_faces(rgb), key=lambda face: face.bbox[0])
    assert len(faces) == 3
    saliency, boost, protected = build_face_feature_maps(rgb.shape[:2], faces)
    assert saliency.dtype == boost.dtype == np.float32 and protected.dtype == np.bool_
    assert saliency.shape == boost.shape == protected.shape == rgb.shape[:2]
    assert 0 <= saliency.min() <= saliency.max() <= 1
    assert 0 <= boost.min() <= boost.max() <= 1
    for index, face in enumerate(faces):
        start = index * 512
        # Each copy should have the same landmarks in its own source coordinates.
        assert face.right_eye == pytest.approx((start + 200, 102), abs=8)
        for px, py in (face.right_eye, face.left_eye, face.right_mouth, face.left_mouth):
            cell = (round(py), round(px))
            assert saliency[cell] > 0.95 and boost[cell] > 0.95 and protected[cell]
        px, py = face.nose
        assert boost[round(py), round(px)] == pytest.approx(0.45, abs=0.02)
    assert not protected[-1].any()
    enhanced = enhance_face_microcontrast(rgb, faces)
    np.testing.assert_array_equal(enhanced[-1], rgb[-1])
    assert np.any(enhanced[protected] != rgb[protected])
    assert enhance_face_microcontrast(rgb, []) is rgb
    assert enhance_face_microcontrast(rgb, faces, strength=0) is rgb


def test_cleanup_preserves_the_entire_component_touching_protection():
    palette = load_palette("mard-221")
    indices = np.zeros((9, 9), dtype=np.intp)
    indices[2, 2] = indices[2, 6] = 1
    indices[5, 2:4] = indices[5, 6:8] = 1
    mask = np.ones_like(indices, dtype=bool)
    protect_mask = np.zeros_like(mask)
    protect_mask[2, 2] = protect_mask[5, 2] = True
    scores = np.zeros_like(indices, dtype=np.float32)
    result = cleanup_orphan_beads(indices, mask, scores, scores, palette, strength=1, protect_mask=protect_mask)
    expected = np.zeros_like(indices)
    expected[2, 2] = expected[5, 2:4] = 1
    np.testing.assert_array_equal(result, expected)


def test_portrait_protection_increases_eye_and_mouth_contrast_at_48_beads():
    config = dict(image_type="portrait", target_width=48, target_height=48, max_colors=28)
    plain = convert_image(PORTRAIT, ConvertConfig(**config, face_protect=False))
    protected = convert_image(PORTRAIT, ConvertConfig(**config))
    assert protected.metadata["detected_faces"] == 1
    assert protected.used_color_count() <= 28

    rgb = _sample_rgb(PORTRAIT)
    faces = detect_faces(rgb)
    face = faces[0]
    _, landmarks, inner = build_face_feature_maps(rgb.shape[:2], faces)
    skin = pool_mask_any(inner, 48, 48) & ~pool_mask_any(landmarks > 0.25, 48, 48)

    def to_cell(point):
        x, y = point
        return int(y * 48 / rgb.shape[0]), int(x * 48 / rgb.shape[1])

    eyes = (to_cell(face.right_eye), to_cell(face.left_eye))
    mouth_cells = {to_cell(point) for point in np.linspace(face.right_mouth, face.left_mouth, 20)}

    def feature_contrast(pattern):
        lightness = srgb_to_lab(pattern.grid_rgb)[..., 0]
        skin_l = np.median(lightness[skin])
        return np.array([*(skin_l - lightness[cell] for cell in eyes),
                         skin_l - min(lightness[cell] for cell in mouth_cells)])

    assert np.all(feature_contrast(protected) >= feature_contrast(plain) + 8)
