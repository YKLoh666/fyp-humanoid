from pathlib import Path

import pytest

from fyp_humanoid.arctic.paths import parse_imgname, resolve_frame


def test_parse_imgname_extracts_sequence_key_and_frame():
    image = parse_imgname("/data/s05/box_use_01/2/00314.jpg")

    assert image.subject == "s05"
    assert image.seq == "box_use_01"
    assert image.view == 2
    assert image.frame == 314
    assert image.key == "s05/box_use_01"


def test_parse_imgname_rejects_unexpected_layout():
    with pytest.raises(ValueError, match="unexpected image path layout"):
        parse_imgname("not-an-arctic-image.jpg")


def test_resolve_frame_prefers_existing_crop(tmp_path):
    crop = tmp_path / "cropped_images" / "s05" / "box_use_01" / "2" / "00314.jpg"
    crop.parent.mkdir(parents=True)
    crop.touch()

    resolved = resolve_frame(
        "/dataset/images/s05/box_use_01/2/00314.jpg",
        tmp_path,
    )

    assert resolved == type(resolved)(Path(crop), True)


def test_resolve_frame_prefers_full_when_requested(tmp_path):
    relative = Path("s05/box_use_01/2/00314.jpg")
    crop = tmp_path / "cropped_images" / relative
    full = tmp_path / "images" / relative
    crop.parent.mkdir(parents=True)
    full.parent.mkdir(parents=True)
    crop.touch()
    full.touch()

    resolved = resolve_frame(
        f"/dataset/images/{relative}",
        tmp_path,
        prefer="full",
    )

    assert resolved.path == full
    assert resolved.cropped is False
