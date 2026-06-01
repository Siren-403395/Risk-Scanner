from pathlib import Path

from scripts.fill_anime_labels_from_opinions import (
    fill_labels,
    infer_style_bucket,
    parse_opinion,
)


def test_yangmi_review_opinion_maps_to_review_worthy():
    row, _ = parse_opinion("semi_real_ai_female/anime_001.jpg", "我觉得有点像杨幂，建议人工复核")

    assert row["expected_candidate"] == "yangmi"
    assert row["human_likeness_level"] == "review_worthy_likeness"
    assert row["should_review"] == "yes"


def test_not_like_any_star_maps_to_clear_not_similar():
    row, _ = parse_opinion("anime_3d/anime_002.jpg", "不像任何明星，可以通过")

    assert row["expected_candidate"] == "none"
    assert row["human_likeness_level"] == "clear_not_similar"
    assert row["should_review"] == "no"


def test_unable_to_assess_opinion():
    row, _ = parse_opinion("anime_2d/anime_004.jpg", "二次元风格太强，无法判断")

    assert row["expected_candidate"] == "unsure"
    assert row["human_likeness_level"] == "unable_to_assess"
    assert row["should_review"] == "yes"


def test_style_bucket_from_path():
    assert infer_style_bucket("semi_real_ai_female/anime_001.jpg") == "semi_real_ai"


def test_partial_traits_with_not_face_like_stays_some_shared_traits():
    row, _ = parse_opinion("anime_3d/anime_003.jpg", "有点像张凌赫，发型和气质像，但脸部结构不像，风险不高")

    assert row["expected_candidate"] == "zhang_linghe"
    assert row["human_likeness_level"] == "some_shared_traits"
    assert row["should_review"] == "no"


def test_existing_labels_not_overwritten_by_default_but_overwritten_with_flag(tmp_path: Path):
    opinions = tmp_path / "opinions.csv"
    labels = tmp_path / "labels.csv"
    opinions.write_text(
        "query_image,user_opinion\n"
        "anime_001.jpg,我觉得有点像杨幂，建议人工复核\n",
        encoding="utf-8",
    )
    labels.write_text(
        "query_image,style_bucket,expected_candidate,human_likeness_level,should_review,notes\n"
        "anime_001.jpg,anime_3d,none,clear_not_similar,no,existing\n",
        encoding="utf-8",
    )

    stats = fill_labels(opinions, labels, overwrite=False)
    content = labels.read_text(encoding="utf-8")
    assert stats["skipped_existing_rows"] == 1
    assert "none,clear_not_similar,no,existing" in content

    stats = fill_labels(opinions, labels, overwrite=True)
    content = labels.read_text(encoding="utf-8")
    assert stats["updated_rows"] == 1
    assert "yangmi,review_worthy_likeness,yes" in content
