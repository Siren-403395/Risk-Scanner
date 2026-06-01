import pytest

from src.fusion.score_fusion import fuse_cross_domain_scores, fuse_scores


def test_face_clip_fusion():
    assert fuse_scores(0.8, 0.2, face_weight=0.7, clip_weight=0.3) == pytest.approx(0.62)


def test_clip_none_returns_face():
    assert fuse_scores(0.8, None) == 0.8


def test_face_none_returns_clip():
    assert fuse_scores(None, 0.4) == 0.4


def test_output_range():
    assert fuse_scores(2.0, 2.0) == 1.0
    assert fuse_scores(-1.0, -1.0) == 0.0


def test_cross_domain_fusion_renormalizes_missing_scores():
    assert fuse_cross_domain_scores(None, 0.5, 0.9, "anime_2d") == pytest.approx(
        ((0.5 * 0.45) + (0.9 * 0.40)) / (0.45 + 0.40)
    )


def test_cross_domain_real_photo_weights():
    assert fuse_cross_domain_scores(0.8, 0.4, 0.2, "real_photo") == pytest.approx(
        (0.8 * 0.75) + (0.4 * 0.15) + (0.2 * 0.10)
    )


def test_cross_domain_anime_3d_weights():
    assert fuse_cross_domain_scores(0.2, 0.8, 0.4, "anime_3d") == pytest.approx(
        (0.2 * 0.30) + (0.8 * 0.45) + (0.4 * 0.25)
    )
