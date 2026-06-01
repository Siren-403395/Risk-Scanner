from __future__ import annotations

from typing import Any, Callable

import numpy as np


FEATURE_NAMES = [
    "face_aspect_ratio",
    "face_width_height_ratio",
    "eye_distance_ratio",
    "left_eye_width_ratio",
    "right_eye_width_ratio",
    "nose_length_ratio",
    "nose_width_ratio",
    "mouth_width_ratio",
    "nose_mouth_distance_ratio",
    "eye_to_nose_distance_ratio",
    "eye_to_mouth_distance_ratio",
    "feature_vertical_distribution_ratio",
    "face_symmetry_ratio",
]

MIN_VECTOR_FEATURES = 5


def get_geo_feature_names() -> list[str]:
    return list(FEATURE_NAMES)


def _empty_features(quality: str = "failed") -> dict[str, Any]:
    features: dict[str, Any] = {name: None for name in FEATURE_NAMES}
    features["geo_quality"] = quality
    features["missing_features"] = list(FEATURE_NAMES)
    return features


def _landmarks_to_xy(landmarks: Any) -> np.ndarray | None:
    try:
        points = np.asarray(landmarks, dtype=np.float32)
    except (TypeError, ValueError):
        return None

    if points.ndim != 2 or points.shape[0] < 5 or points.shape[1] < 2:
        return None
    points = points[:, :2]
    if not np.isfinite(points).any():
        return None
    return points


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or abs(denominator) <= 1e-6:
        return None
    return float(numerator / denominator)


def _points_for_layout(points: np.ndarray) -> dict[str, np.ndarray | None]:
    if len(points) >= 68:
        left_eye_points = points[36:42]
        right_eye_points = points[42:48]
        return {
            "left_eye": np.mean(left_eye_points, axis=0),
            "right_eye": np.mean(right_eye_points, axis=0),
            "left_eye_outer": points[36],
            "left_eye_inner": points[39],
            "right_eye_inner": points[42],
            "right_eye_outer": points[45],
            "nose_bridge": points[27],
            "nose_tip": points[33],
            "nose_left": points[31],
            "nose_right": points[35],
            "mouth_left": points[48],
            "mouth_right": points[54],
        }

    return {
        "left_eye": points[0],
        "right_eye": points[1],
        "left_eye_outer": None,
        "left_eye_inner": None,
        "right_eye_inner": None,
        "right_eye_outer": None,
        "nose_bridge": None,
        "nose_tip": points[2],
        "nose_left": None,
        "nose_right": None,
        "mouth_left": points[3],
        "mouth_right": points[4],
    }


def _symmetry_ratio(layout: dict[str, np.ndarray | None], center_x: float, face_width: float) -> float | None:
    pairs = [
        (layout["left_eye"], layout["right_eye"]),
        (layout["mouth_left"], layout["mouth_right"]),
    ]
    diffs = []
    for left, right in pairs:
        if left is None or right is None:
            continue
        left_offset = abs(float(left[0]) - center_x)
        right_offset = abs(float(right[0]) - center_x)
        diffs.append(abs(left_offset - right_offset))

    nose = layout["nose_tip"]
    if nose is not None:
        diffs.append(abs(float(nose[0]) - center_x))

    if not diffs or face_width <= 1e-6:
        return None
    asymmetry = float(np.mean(diffs)) / face_width
    return max(0.0, min(1.0, 1.0 - asymmetry))


def extract_geo_features_from_landmarks(landmarks: Any, image_size: tuple[int, int] | None = None) -> dict[str, Any]:
    """Extract normalized geometric ratios from common face landmark layouts.

    The first supported baseline is InsightFace-style five-point landmarks.
    When 68 or more landmarks are present, conventional 68-point indices are
    used for richer eye and nose width ratios. This function intentionally does
    not assume MediaPipe, anime landmarks, or any production landmark router.
    """

    del image_size
    points = _landmarks_to_xy(landmarks)
    if points is None:
        return _empty_features("failed")

    features = {name: None for name in FEATURE_NAMES}
    missing: list[str] = []

    finite_points = points[np.isfinite(points).all(axis=1)]
    if len(finite_points) < 5:
        return _empty_features("failed")

    min_xy = np.min(finite_points, axis=0)
    max_xy = np.max(finite_points, axis=0)
    face_width = float(max_xy[0] - min_xy[0])
    face_height = float(max_xy[1] - min_xy[1])
    center_x = float((min_xy[0] + max_xy[0]) / 2.0)
    layout = _points_for_layout(finite_points)

    def set_feature(name: str, calculator: Callable[[], float | None]) -> None:
        try:
            value = calculator()
        except Exception:
            value = None
        if value is None or not np.isfinite(value):
            missing.append(name)
            features[name] = None
            return
        features[name] = float(value)

    left_eye = layout["left_eye"]
    right_eye = layout["right_eye"]
    nose_tip = layout["nose_tip"]
    mouth_left = layout["mouth_left"]
    mouth_right = layout["mouth_right"]
    eye_mid = (left_eye + right_eye) / 2.0 if left_eye is not None and right_eye is not None else None
    mouth_mid = (mouth_left + mouth_right) / 2.0 if mouth_left is not None and mouth_right is not None else None

    set_feature("face_aspect_ratio", lambda: _safe_ratio(face_height, face_width))
    set_feature("face_width_height_ratio", lambda: _safe_ratio(face_width, face_height))
    set_feature("eye_distance_ratio", lambda: _safe_ratio(_distance(left_eye, right_eye), face_width))
    set_feature(
        "left_eye_width_ratio",
        lambda: _safe_ratio(_distance(layout["left_eye_outer"], layout["left_eye_inner"]), face_width),
    )
    set_feature(
        "right_eye_width_ratio",
        lambda: _safe_ratio(_distance(layout["right_eye_inner"], layout["right_eye_outer"]), face_width),
    )
    set_feature(
        "nose_length_ratio",
        lambda: _safe_ratio(
            _distance(layout["nose_bridge"], nose_tip) if layout["nose_bridge"] is not None else _distance(eye_mid, nose_tip),
            face_height,
        ),
    )
    set_feature("nose_width_ratio", lambda: _safe_ratio(_distance(layout["nose_left"], layout["nose_right"]), face_width))
    set_feature("mouth_width_ratio", lambda: _safe_ratio(_distance(mouth_left, mouth_right), face_width))
    set_feature("nose_mouth_distance_ratio", lambda: _safe_ratio(_distance(nose_tip, mouth_mid), face_height))
    set_feature("eye_to_nose_distance_ratio", lambda: _safe_ratio(_distance(eye_mid, nose_tip), face_height))
    set_feature("eye_to_mouth_distance_ratio", lambda: _safe_ratio(_distance(eye_mid, mouth_mid), face_height))
    set_feature(
        "feature_vertical_distribution_ratio",
        lambda: _safe_ratio(_distance(eye_mid, nose_tip), _distance(eye_mid, mouth_mid)),
    )
    set_feature("face_symmetry_ratio", lambda: _symmetry_ratio(layout, center_x, face_width))

    valid_count = len(FEATURE_NAMES) - len(missing)
    if valid_count < MIN_VECTOR_FEATURES:
        quality = "failed"
    elif missing:
        quality = "partial"
    else:
        quality = "good"

    features["geo_quality"] = quality
    features["missing_features"] = missing
    return features


def geo_feature_dict_to_vector(features: dict[str, Any]) -> np.ndarray | None:
    values: list[float] = []
    valid_count = 0
    for name in FEATURE_NAMES:
        value = features.get(name)
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = np.nan
        if np.isfinite(number):
            valid_count += 1
        values.append(number)

    if valid_count < MIN_VECTOR_FEATURES:
        return None
    return np.asarray(values, dtype=np.float32)


def compute_geo_similarity(query_vector: Any, ref_vector: Any, scale: float = 10.0) -> float | None:
    try:
        query = np.asarray(query_vector, dtype=np.float32)
        ref = np.asarray(ref_vector, dtype=np.float32)
    except (TypeError, ValueError):
        return None

    if query.shape != ref.shape or query.ndim != 1:
        return None

    valid = np.isfinite(query) & np.isfinite(ref)
    if int(valid.sum()) < MIN_VECTOR_FEATURES:
        return None

    distance = float(np.mean((query[valid] - ref[valid]) ** 2))
    score = 1.0 / (1.0 + distance * float(scale))
    return max(0.0, min(1.0, score))
