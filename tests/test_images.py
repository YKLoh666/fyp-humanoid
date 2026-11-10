import cv2
import numpy as np
import pytest

from fyp_humanoid.arctic.images import ImageSequence


def write_image(path, pixels) -> None:
    assert cv2.imwrite(str(path), np.asarray(pixels, dtype=np.uint8))


def test_from_dir_uses_natural_filename_order(tmp_path):
    for name in ("10.png", "2.png", "1.png"):
        write_image(tmp_path / name, np.zeros((2, 2, 3)))

    sequence = ImageSequence.from_dir(tmp_path, pattern="*.png")

    assert [path.rsplit("/", 1)[-1] for path in sequence.paths] == [
        "1.png",
        "2.png",
        "10.png",
    ]


def test_iteration_converts_bgr_to_rgb(tmp_path):
    path = tmp_path / "frame.png"
    write_image(path, [[[0, 0, 255]]])

    frame = next(iter(ImageSequence([path])))

    np.testing.assert_array_equal(frame[0, 0], [255, 0, 0])


def test_iteration_mirrors_frame(tmp_path):
    path = tmp_path / "frame.png"
    write_image(path, [[[0, 0, 255], [255, 0, 0]]])

    frame = next(iter(ImageSequence([path], mirrored=True)))

    np.testing.assert_array_equal(frame[0, 0], [0, 0, 255])
    np.testing.assert_array_equal(frame[0, 1], [255, 0, 0])


def test_from_dir_rejects_empty_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="no files matching"):
        ImageSequence.from_dir(tmp_path)


def test_frame_ids_must_match_paths(tmp_path):
    path = tmp_path / "frame.png"
    write_image(path, np.zeros((2, 2, 3)))

    with pytest.raises(ValueError, match="frame_ids"):
        ImageSequence([path], frame_ids=[1, 2])


def test_strict_size_rejects_later_size_change(tmp_path):
    first = tmp_path / "1.png"
    second = tmp_path / "2.png"
    write_image(first, np.zeros((2, 2, 3)))
    write_image(second, np.zeros((3, 2, 3)))

    sequence = ImageSequence([first, second], strict_size=True)

    with pytest.raises(ValueError, match="expected 2x2"):
        list(sequence)
