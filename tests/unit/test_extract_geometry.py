import numpy as np

from src.inference.extract_geometry import (
    compute_geo_similarity,
    extract_geo_features_from_landmarks,
    geo_feature_dict_to_vector,
    get_geo_feature_names,
)


def sample_five_point_landmarks():
    return np.asarray(
        [
            [30.0, 40.0],
            [70.0, 40.0],
            [50.0, 60.0],
            [38.0, 80.0],
            [62.0, 80.0],
        ],
        dtype=np.float32,
    )


def test_extract_geo_features_returns_expected_fields():
    features = extract_geo_features_from_landmarks(sample_five_point_landmarks())

    for name in get_geo_feature_names():
        assert name in features
    assert features["geo_quality"] in {"good", "partial"}
    assert isinstance(features["missing_features"], list)
    assert features["eye_distance_ratio"] > 0
    assert features["mouth_width_ratio"] > 0


def test_geo_feature_dict_to_vector_fixed_dimension():
    features = extract_geo_features_from_landmarks(sample_five_point_landmarks())
    vector = geo_feature_dict_to_vector(features)

    assert isinstance(vector, np.ndarray)
    assert vector.dtype == np.float32
    assert vector.shape == (len(get_geo_feature_names()),)


def test_compute_geo_similarity_identical_vectors_near_one():
    vector = geo_feature_dict_to_vector(extract_geo_features_from_landmarks(sample_five_point_landmarks()))

    score = compute_geo_similarity(vector, vector)

    assert score == 1.0


def test_compute_geo_similarity_large_difference_is_lower_bounded():
    vector = geo_feature_dict_to_vector(extract_geo_features_from_landmarks(sample_five_point_landmarks()))
    other = vector.copy()
    other[np.isfinite(other)] += 0.5

    score = compute_geo_similarity(vector, other)

    assert score is not None
    assert 0.0 <= score < 1.0


def test_insufficient_landmarks_fail_and_vector_is_none():
    features = extract_geo_features_from_landmarks([[1.0, 2.0], [3.0, 4.0]])

    assert features["geo_quality"] == "failed"
    assert geo_feature_dict_to_vector(features) is None


def test_nan_vectors_do_not_crash():
    vector = geo_feature_dict_to_vector(extract_geo_features_from_landmarks(sample_five_point_landmarks()))
    other = vector.copy()
    other[0] = np.nan
    other[3] = np.nan

    score = compute_geo_similarity(vector, other)

    assert score is not None
    assert 0.0 <= score <= 1.0


def test_too_few_common_valid_dimensions_returns_none():
    query = np.asarray([1.0, 2.0, np.nan, np.nan, np.nan, np.nan], dtype=np.float32)
    ref = np.asarray([1.0, np.nan, 3.0, np.nan, np.nan, np.nan], dtype=np.float32)

    assert compute_geo_similarity(query, ref) is None


def test_get_geo_feature_names_is_nonempty_and_stable():
    first = get_geo_feature_names()
    second = get_geo_feature_names()

    assert first
    assert first == second
    assert "geo_quality" not in first
    assert "missing_features" not in first
