from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


# --------------------------------------------------------------------------- image names
@dataclass(frozen=True)
class ImageName:
    subject: str
    seq: str
    view: int
    frame: int
    raw: str

    @property
    def key(self) -> str:
        return f"{self.subject}/{self.seq}"


def parse_imgname(p) -> ImageName:
    """'.../s05/box_use_01/2/00314.jpg' -> ImageName(s05, box_use_01, view 2, frame 314).
    Assumes <subject>/<sequence>/<view>/<frame>.<ext> as the last four path components."""
    parts = Path(str(p)).parts
    try:
        subject, seq, view, fname = parts[-4:]
        return ImageName(subject, seq, int(view), int(Path(fname).stem), str(p))
    except (ValueError, IndexError) as e:
        raise ValueError(f"unexpected image path layout: {p!r} "
                         f"(expected .../<subject>/<sequence>/<view>/<frame>.jpg)") from e


@dataclass(frozen=True)
class ResolvedImage:
    path: Path
    cropped: bool          # True if the file is a crop (so stored 2D joints need map_points(cropped=True))


def resolve_frame(raw: str, root, prefer: str = "cropped") -> ResolvedImage:
    """Local file for an image path stored in a split file. The splits name the full-resolution
    files (.../images/...); if only the crops are downloaded they live in cropped_images/. Returns the
    first candidate that exists (prefer='cropped' or 'full'); if none exists, the preferred path."""
    parts = Path(str(raw)).parts
    for anchor in ("cropped_images", "images"):
        if anchor in parts:
            rest = Path(*parts[parts.index(anchor) + 1:])
            break
    else:
        return ResolvedImage(Path(root) / str(raw), False)
    cands = [(Path(root) / "cropped_images" / rest, True), (Path(root) / "images" / rest, False)]
    if prefer == "full":
        cands.reverse()
    for path, cropped in cands:
        if path.exists():
            return ResolvedImage(path, cropped)
    return ResolvedImage(*cands[0])


def resolve_image(raw: str, root, prefer: str = "cropped") -> Path:
    return resolve_frame(raw, root, prefer).path
