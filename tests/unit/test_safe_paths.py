from pathlib import Path

from src.common.safe_paths import is_supported_image, make_safe_filename, safe_copy_image


def test_make_safe_filename_removes_non_ascii_and_keeps_extension():
    safe_name = make_safe_filename("微信图片_20260526221053.png", prefix="sample")

    assert safe_name.endswith(".png")
    assert safe_name.isascii()
    assert "微信" not in safe_name
    assert " " not in safe_name
    assert safe_name.startswith("sample_")


def test_supported_image_extensions_are_case_insensitive():
    for name in ["a.jpg", "a.JPEG", "a.png", "a.WEBP"]:
        assert is_supported_image(Path(name))
    assert not is_supported_image(Path("a.gif"))


def test_safe_copy_image_copies_file_and_keeps_original_metadata(tmp_path: Path):
    source = tmp_path / "角色 图 01.webp"
    source.write_bytes(b"fake image bytes")
    copied_path, metadata = safe_copy_image(source, tmp_path / "safe", prefix="sample")

    assert copied_path.exists()
    assert copied_path.name.isascii()
    assert " " not in copied_path.name
    assert metadata["original_filename"] == "角色 图 01.webp"
    assert metadata["safe_filename"] == copied_path.name
    assert metadata["extension"] == ".webp"
