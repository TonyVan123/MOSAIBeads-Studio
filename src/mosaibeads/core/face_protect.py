"""Detect faces offline and protect their details during bead-grid conversion."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from numpy.typing import NDArray

from ..paths import get_models_dir


@dataclass
class FaceDetection:
    bbox: tuple[float, float, float, float]
    right_eye: tuple[float, float]
    left_eye: tuple[float, float]
    nose: tuple[float, float]
    right_mouth: tuple[float, float]
    left_mouth: tuple[float, float]
    score: float


def detect_faces(
    rgb: NDArray[np.uint8], *, score_threshold: float = 0.70, model_path: Path | None = None,
) -> list[FaceDetection]:
    """Run YuNet locally and return boxes (x, y, w, h) and landmarks in source pixels."""
    height, width = rgb.shape[:2]
    if model_path is None:
        model_path = get_models_dir() / "face_detection_yunet_2023mar.onnx"
    create = getattr(getattr(cv2, "FaceDetectorYN", None), "create", None)
    if min(height, width) < 24 or create is None or not model_path.is_file():
        return []

    working_w, working_h = width, height
    if max(height, width) > 1024:
        scale = 1024 / max(height, width)
        working_w, working_h = max(1, round(width * scale)), max(1, round(height * scale))
        rgb = cv2.resize(rgb, (working_w, working_h), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    try:
        detector = create(str(model_path), "", (working_w, working_h), score_threshold)
        _, detections = detector.detect(bgr)
    except cv2.error:
        # Incompatible OpenCV builds and unreadable models can leave detection unavailable.
        return []
    if detections is None:
        return []

    factors = np.tile((width / working_w, height / working_h), 7)
    faces = []
    for row in detections:
        x, y, w, h, ex1, ey1, ex2, ey2, nx, ny, mx1, my1, mx2, my2 = (row[:14] * factors).tolist()
        faces.append(FaceDetection(
            bbox=(x, y, w, h), right_eye=(ex1, ey1), left_eye=(ex2, ey2), nose=(nx, ny),
            right_mouth=(mx1, my1), left_mouth=(mx2, my2), score=float(row[14]),
        ))
    return faces


def _gaussian_peak(distance_sq: NDArray[np.float32], radius: float) -> NDArray[np.float32]:
    """A compact Gaussian with sigma equal to half the support radius."""
    cutoff = np.exp(np.float32(-2))
    return np.maximum(np.exp(-2 * distance_sq / radius**2) - cutoff, 0) / (1 - cutoff)


def _face_regions(
    shape: tuple[int, int], faces: list[FaceDetection],
) -> Iterator[tuple[FaceDetection, tuple[slice, slice], NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]]:
    height, width = shape
    for face in faces:
        x, y, w, h = face.bbox
        if min(w, h) <= 0:
            continue
        # Extend the box slightly to include the oval's smooth falloff.
        x0, y0 = max(0, int(np.floor(x - 0.06 * w))), max(0, int(np.floor(y - 0.06 * h)))
        x1 = min(width, int(np.ceil(x + 1.06 * w)))
        y1 = min(height, int(np.ceil(y + 1.06 * h)))
        if x0 >= x1 or y0 >= y1:
            continue
        px = np.arange(x0, x1, dtype=np.float32)[None, :]
        py = np.arange(y0, y1, dtype=np.float32)[:, None]
        oval_sq = ((px - (x + w / 2)) / (w / 2))**2 + ((py - (y + h / 2)) / (h / 2))**2
        falloff = np.clip((1.12**2 - oval_sq) / (1.12**2 - 0.72**2), 0, 1)
        oval = falloff**2 * (3 - 2 * falloff)

        boost = np.zeros(oval.shape, dtype=np.float32)
        for (cx, cy), peak, radius in (
            (face.right_eye, 1.0, max(2, 0.11 * w)),
            (face.left_eye, 1.0, max(2, 0.11 * w)),
            (face.nose, 0.45, max(2, 0.12 * w)),
        ):
            np.maximum(boost, peak * _gaussian_peak((px - cx)**2 + (py - cy)**2, radius), out=boost)

        mx, my = face.right_mouth
        dx, dy = face.left_mouth[0] - mx, face.left_mouth[1] - my
        # Project onto the segment so the boost follows mouth tilt and spans both corners.
        t = np.clip(((px - mx) * dx + (py - my) * dy) / max(dx**2 + dy**2, 1e-6), 0, 1)
        mouth_sq = (px - mx - t * dx)**2 + (py - my - t * dy)**2
        np.maximum(boost, _gaussian_peak(mouth_sq, max(2, 0.08 * h)), out=boost)

        protected = (oval_sq <= 0.95**2) | (boost > 0.25)
        yield face, (slice(y0, y1), slice(x0, x1)), oval, boost, protected


def build_face_feature_maps(
    shape: tuple[int, int], faces: list[FaceDetection],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
    """Combine smooth face ovals, localized landmark peaks, and cleanup protection."""
    saliency = np.zeros(shape, dtype=np.float32)
    landmarks = np.zeros(shape, dtype=np.float32)
    protected = np.zeros(shape, dtype=np.bool_)
    for _, region, oval, boost, inner in _face_regions(shape, faces):
        np.maximum(saliency[region], np.maximum(0.80 * oval, boost), out=saliency[region])
        np.maximum(landmarks[region], boost, out=landmarks[region])
        protected[region] |= inner
    return saliency, landmarks, protected


def enhance_face_microcontrast(
    rgb: NDArray[np.uint8], faces: list[FaceDetection], *, strength: float = 0.65,
) -> NDArray[np.uint8]:
    """Increase local Lab lightness contrast, most strongly around eyes and mouth."""
    if not faces or strength == 0:
        return rgb

    lightness_delta = np.zeros(rgb.shape[:2], dtype=np.float32)
    for face, region, oval, boost, _ in _face_regions(rgb.shape[:2], faces):
        lab = cv2.cvtColor(rgb[region].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        lightness = lab[..., 0]
        sigma = max(1.0, 0.09 * face.bbox[2])
        support = cv2.GaussianBlur(oval, (0, 0), sigma)
        blurred = cv2.GaussianBlur(lightness * oval, (0, 0), sigma)
        local_mean = np.divide(blurred, support, out=lightness.copy(), where=support > 1e-4)
        gain = strength * (0.25 * oval + 1.4 * boost)
        delta = np.clip(gain * (lightness - local_mean), -12, 12)
        current = lightness_delta[region]
        np.copyto(current, delta, where=np.abs(delta) > np.abs(current))

    # Convert only affected pixels back to RGB, preserving the rest of the source exactly.
    affected = np.abs(lightness_delta) > 1e-4
    if not affected.any():
        return rgb
    lab = cv2.cvtColor(rgb[affected, None].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lab[:, 0, 0] = np.clip(lab[:, 0, 0] + lightness_delta[affected], 0, 100)
    result = rgb.copy()
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)[:, 0]
    result[affected] = np.rint(enhanced * 255).clip(0, 255).astype(np.uint8)
    return result
