"""Many demonstrations of handling a bottle: ARCTIC ketchup recordings of many people, as one demo set.

    python -m simulation.demos build                  # data/ketchup/<subject>/<sequence>.npz (+ data/arctic/*.npz)
    python -m simulation.demos build --estimate pred  # estimated hands = the export's raw WiLoR
    python -m simulation.demos list                   # segments per split, hand and kind
    python -m simulation.demos chain --demo s10_ketchup_grab_01 --span 33 280   # a clip (below)

The general one-hand carry policies (``configs/general_carry_sac.yaml``, ``rl/train_general.py``)
train on every person's carries instead of one recording, so that a new video's retargeted motion
needs no training of its own.

Inputs (git-ignored; ARCTIC licence), per recording an export of hand_motion's ARCTIC builder like
``data/ketchup_grab_01.npz`` (``*_gt_world``, ``*_pred_world``, ``*_valid``, ``cam_R``, ``cam_T``,
``annotation_indices``, ``meta``; ideally also the refined estimate ``*_refined_cam`` /
``*_refined_valid`` on the same frames) and the bottle's recorded poses (ARCTIC ``raw_seqs``
object.npy), in either layout:

* ``data/ketchup/<subject>/<sequence>.npz`` + ``<sequence>.object.npy`` (as ARCTIC's raw_seqs);
* ``data/arctic/<subject>_<sequence>.npz`` + ``<subject>_<sequence>.object.npy``.

A recording without its object.npy is skipped (the bottle's motion is what the policy is judged by).
The object.npy rows are matched to the export's frames by ``annotation_indices``.

For every recording (``build_demo``):

1. checks: object poses and keypoints have the same frames; the bottle rests at frame 0;
2. the person's bottle motion and labels (``build_reference`` with the motion-capture hands);
3. two retargetings with the scene's ``power`` profile (``output/demos/<id>/{exact,estimated}``):
   ``exact`` from the motion-capture hands (``*_gt_world``); ``estimated`` from the video estimate
   (refined if present, else raw WiLoR ``*_pred_world``), moved to world coordinates
   (``from_video.world``) and gap-filled (``from_video.clean``), saved as ``hands.npz``
   (``*_est_world``). Training mixes both: the policy practises with video-quality hands while it is
   judged by the person's recorded bottle;
4. one-hand segments (``find_segments``), each usable with the estimated hands only if its hand is
   reliable in every frame of its window.

Segments (``SegmentRules``). Each carry (a run of frames the person's bottle is off its rest) has a
hold onset (the first hold of the hand that picks it up) and a window: from ``lead`` frames before
the onset (not before the previous window's end) to ``tail`` frames after the carry (not later than
``min_lead`` frames before the next onset), so a recording's windows follow one another as a chain.

* ``carry``: one hand holds the bottle in at least ``carry_hold`` of the carry's frames and the other
  in under ``other_max``: the whole window (pick up, carry, put down). In s01's ketchup_grab_01 this
  is frames 31-96, the chains' skill 1.
* ``pickup``: the other hand joins later: from the window start to ``pickup_frames`` after the
  onset, ending ``pickup_margin`` frames before the other hand's first hold; at least ``min_held``
  frames. In s01 this is frames 96-150, the chains' skill 2.

Two-handed parts (handovers, carries in both hands, turning over) are not one-hand segments: they
are replayed (a later stage).

Splits by subject, as hand_motion's (``SUBJECT_SPLITS``), so neither half has seen a test person.

Clips (per-video fine-tuning, 2026-12-07). The general policies did not learn (pilot), so a video is
instead trained on its own: a clip (a span of one recording that starts with the bottle at rest) is
cut into consecutive one-hand windows (``chain_windows``): grasp, lift, carry and turn it (up to
upside down) with one hand, hand it over, put it down; no two-hand holds. Each window is a skill of
a chain (``rl/chain.py``, ``rl/train_chain.py``) of the hand that has the bottle while the other
replays the person's; the next skill starts from the previous one's end states (state banks), so the
handovers are trained across. ``chain`` writes ``<clip>/demos.json`` (the recording with the windows
as its segments) and ``<clip>/chain_config.yaml`` (bottle chain v2's environment, each skill
warm-started from v2's policy of its hand, ``WARM_START``); then
``python -m rl.train_chain --config <clip>/chain_config.yaml --output-dir <clip>/chain``
(``scripts/run_clips.sh`` for several at once).
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from from_video.clean import fill_gaps, reliable_window
from from_video.world import cam_to_world
from simulation.arctic_reference import SIDES, ObjectReference, build_reference

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCTIC_DIR = PROJECT_ROOT / "data" / "arctic"  # flat: <subject>_<sequence>.npz / .object.npy
SUBJECTS_DIR = PROJECT_ROOT / "data" / "ketchup"  # per subject: <subject>/<sequence>.npz / .object.npy
DEMOS_DIR = PROJECT_ROOT / "output" / "demos"
DEMO_SET = DEMOS_DIR / "demos.json"
OBJECT_NAME = "ketchup"  # ARCTIC's only bottle
RETARGET_PROFILE = "power"  # as the scene's own retargeting (simulation/arctic_ketchup.py RETARGET_DIR)
SOURCES = ("exact", "estimated")
# carry / pickup: one hand from rest to the put-down / until the other hand joins (find_segments);
# receive: a clip's window that starts at a handover (chain_windows).
KINDS = ("carry", "pickup", "receive")
# The policies a clip's skills start from (bottle chain v2): its chosen run of each hand's skill.
WARM_START = {
    "right": "output/bottle_chain_v2/skill_1_first_carry",
    "left": "output/bottle_chain_v2/skill_2_left_pickup",
}
CHAIN_BASE_CONFIG = PROJECT_ROOT / "configs" / "bottle_chain_v2_sac.yaml"
EXACT_KEYPOINTS = "gt_world"
ESTIMATED_KEYPOINTS = "est_world"
# hand_motion's protocol as of the exports of 2026-12-07 (meta.config of pipeline 29be38e767: s03 and
# s09 excluded). The exports' own meta "split" is not used: files built on different days disagree.
SUBJECT_SPLITS = {
    "s01": "train", "s02": "train", "s04": "train", "s06": "train", "s08": "train",
    "s07": "validation",
    "s05": "test", "s10": "test",
}
SPLITS = ("train", "validation", "test")
# Which recordings a build takes (fnmatch patterns of the sequence name). Only the grab recordings: in
# ARCTIC's ketchup_use_* the second hand joins 0-22 frames after the first (s05 use_01: 56) and then
# opens the cap and squeezes, so they hold almost no one-hand segment (8 from 21 recordings, 2026-12-07:
# short nudges, or the cap turning 80-140 degrees inside them). They hold the later stages' data: 27
# one-hand turns past 90 degrees and 35 handovers in the air, mostly starting from a handover.
SEQUENCES = ("ketchup_grab_*",)


@dataclass(frozen=True)
class SegmentRules:
    carry_hold: float = 0.8  # the hand holds the bottle in this fraction of a one-hand carry's frames
    other_max: float = 0.1  # the other hand at most this fraction
    lead: int = 10  # window starts this many frames before the hold onset
    tail: int = 14  # and ends this many after the carry (the put-down)
    min_lead: int = 4  # a window ends at least this many frames before the next onset
    pickup_frames: int = 50  # a pickup ends this many frames after its onset
    pickup_margin: int = 5  # or this many before the other hand's first hold
    min_held: int = 30  # a pickup needs at least this many frames after its onset
    # A clip's chain of one-hand windows (chain_windows):
    min_solo: int = 20  # a hand holding alone this long has the bottle (shorter: a touch while the other holds)
    max_both: int = 40  # both hands longer than this: a two-hand hold, which a clip may not have
    bridge: int = 3  # gaps of up to this many frames in which no hand holds do not end a hand's hold
    min_window: int = 15  # every window has at least this many frames


@dataclass(frozen=True)
class Segment:
    side: str
    kind: str  # carry, pickup or receive (KINDS)
    start: int  # the policy's window, inclusive frames
    end: int
    carry: tuple[int, int]  # the person's carry segment
    window: tuple[int, int]  # the full window of that carry in the recording's chain
    estimated: bool = True  # usable with the estimated hands (the hand is reliable over start..end)
    tilt: float | None = None  # the bottle's largest tilt from upright in the window, degrees (chain windows)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "Segment":
        tilt = values.get("tilt")
        return cls(
            str(values["side"]), str(values["kind"]), int(values["start"]), int(values["end"]),
            tuple(int(v) for v in values["carry"]), tuple(int(v) for v in values["window"]), bool(values.get("estimated", True)),
            None if tilt is None else float(tilt),
        )


@dataclass(frozen=True)
class DemoSource:
    retarget_dir: str  # relative to the project root (or absolute)
    sequence_path: str  # the export the scene reads the person's keypoints from
    keypoint_array: str  # <side>_<this> in it


@dataclass(frozen=True)
class DemoSpec:
    id: str
    subject: str
    sequence: str
    split: str
    frames: int
    npz: str
    object_poses: str
    sources: dict[str, DemoSource]
    segments: tuple[Segment, ...]
    estimate: str | None = None  # what the estimated hands are: refined, pred (raw WiLoR) or None
    coverage: dict[str, float] = field(default_factory=dict)  # reliable fraction of each estimated hand

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["segments"] = [asdict(segment) for segment in self.segments]
        return values

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "DemoSpec":
        return cls(
            id=str(values["id"]), subject=str(values["subject"]), sequence=str(values["sequence"]),
            split=str(values["split"]), frames=int(values["frames"]), npz=str(values["npz"]),
            object_poses=str(values["object_poses"]),
            sources={name: DemoSource(**source) for name, source in values["sources"].items()},
            segments=tuple(Segment.from_dict(segment) for segment in values["segments"]),
            estimate=values.get("estimate"), coverage=dict(values.get("coverage") or {}),
        )

    def side_segments(self, side: str, kinds=KINDS, source: str | None = None) -> list[tuple[int, Segment]]:
        """(index, segment) of one hand's segments of these kinds (usable with ``source`` if given)."""
        return [
            (index, segment) for index, segment in enumerate(self.segments)
            if segment.side == side and segment.kind in kinds
            and (source is None or source in self.sources and (source != "estimated" or segment.estimated))
        ]


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def relative(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


# --- loading ------------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _load(path: str) -> dict[str, DemoSpec]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {entry["id"]: DemoSpec.from_dict(entry) for entry in payload["demos"]}


def load_demo_set(path: str | Path = DEMO_SET) -> dict[str, DemoSpec]:
    """id -> demo of a demo set (``demos.json``); read once per process."""
    path = resolve(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist: build it with python -m simulation.demos build")
    return _load(str(path.resolve()))


def demo_ids(demos: dict[str, DemoSpec], split: str) -> list[str]:
    return sorted(demo_id for demo_id, demo in demos.items() if demo.split == split)


@lru_cache(maxsize=64)
def _reference(npz: str, object_poses: str) -> ObjectReference:
    return build_reference(OBJECT_NAME, path=Path(object_poses), sequence_path=Path(npz), keypoint_array=EXACT_KEYPOINTS)


def demo_reference(demo: DemoSpec) -> ObjectReference:
    """The person's recorded bottle and the labels from their motion-capture hands (cached)."""
    return _reference(str(resolve(demo.npz)), str(resolve(demo.object_poses)))


# --- segments -----------------------------------------------------------------------------
def _hold_onset(held: np.ndarray, first: int, last: int, floor: int) -> int | None:
    """The first frame of the hand's hold run that is active at ``first`` or begins in (first, last],
    not before ``floor``; None if the hand does not hold in [first, last]."""
    if held[first]:
        onset = first
        while onset > floor and held[onset - 1]:
            onset -= 1
        return onset
    later = np.flatnonzero(held[first : last + 1])
    return first + int(later[0]) if len(later) else None


def find_segments(reference: ObjectReference, rules: SegmentRules = SegmentRules()) -> list[Segment]:
    """The recording's one-hand segments (see the module docstring)."""
    held = reference.held
    count = reference.frame_count
    carries = list(reference.carry_segments)
    onsets: list[tuple[int, str, dict[str, int | None]]] = []
    previous_last = -1
    for first, last in carries:
        floor = previous_last + 1
        per_side = {side: _hold_onset(held[side], first, last, floor) for side in SIDES}
        holding = [side for side in SIDES if per_side[side] is not None]
        if holding:
            starter = min(holding, key=lambda side: (per_side[side], SIDES.index(side)))
            onsets.append((int(per_side[starter]), starter, per_side))
        else:
            onsets.append((first, "", per_side))  # moved without a detected hold (pushed)
        previous_last = last

    segments: list[Segment] = []
    previous_end = 0
    for index, ((first, last), (onset, starter, per_side)) in enumerate(zip(carries, onsets)):
        start = max(onset - rules.lead, previous_end, 0)
        following = onsets[index + 1][0] - rules.min_lead if index + 1 < len(onsets) else count - 1
        end = min(last + rules.tail, following, count - 1)
        if end <= start:
            previous_end = max(previous_end, end)
            continue
        window = (start, end)
        previous_end = end
        if not starter or not reference.resting[start]:
            continue  # no hand picks it up, or the bottle is not standing on the block at the window start
        other = SIDES[1 - SIDES.index(starter)]
        span = slice(first, last + 1)
        own, others = float(held[starter][span].mean()), float(held[other][span].mean())
        if own >= rules.carry_hold and others < rules.other_max:
            segments.append(Segment(starter, "carry", start, end, (first, last), window))
            continue
        joins = per_side[other]
        if joins is None or joins <= onset:
            continue  # both hands from the start, or the starter's hold is weak without a second hand
        pickup_end = min(onset + rules.pickup_frames, joins - rules.pickup_margin, end)
        if pickup_end - onset < rules.min_held or float(held[starter][onset : pickup_end + 1].mean()) < rules.carry_hold:
            continue
        segments.append(Segment(starter, "pickup", start, pickup_end, (first, last), window))
    return segments


# --- a clip: a chain of one-hand windows ------------------------------------------------
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) of each run of True, inclusive."""
    padded = np.concatenate([[0], np.asarray(mask, dtype=np.int8), [0]])
    edges = np.flatnonzero(np.diff(padded))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def tilt_degrees(reference: ObjectReference) -> np.ndarray:
    """Per frame, the person's bottle's tilt from how it stands at frame 0, degrees."""
    rotations = reference.poses[:, :3, :3]
    up = rotations[0].T @ np.array([0.0, 0.0, 1.0])
    return np.degrees(np.arccos(np.clip((rotations @ up)[:, 2], -1.0, 1.0)))


def _solo_blocks(held: dict[str, np.ndarray], first: int, last: int, rules: SegmentRules) -> list[tuple[str, int, int]]:
    """(hand, first, last) of the stretches of [first, last] in which one hand has the bottle: runs of at
    least ``min_solo`` frames in which it holds alone (no-hold gaps up to ``bridge`` frames bridged), in
    order, consecutive runs of the same hand merged (the other hand only touched it in between)."""
    right, left = held["right"][first : last + 1], held["left"][first : last + 1]
    nobody = ~right & ~left
    runs = []
    for side, own, other in (("right", right, left), ("left", left, right)):
        solo = own & ~other
        for a, b in _runs(~solo):
            if a > 0 and b < len(solo) - 1 and b - a + 1 <= rules.bridge and nobody[a : b + 1].all():
                solo[a : b + 1] = True
        runs += [(side, first + a, first + b) for a, b in _runs(solo) if b - a + 1 >= rules.min_solo]
    blocks: list[tuple[str, int, int]] = []
    for side, a, b in sorted(runs, key=lambda run: run[1]):
        if blocks and blocks[-1][0] == side:
            blocks[-1] = (side, blocks[-1][1], b)
        else:
            blocks.append((side, a, b))
    return blocks


def chain_windows(
    reference: ObjectReference, rules: SegmentRules = SegmentRules(), span: tuple[int, int] | None = None,
) -> list[Segment]:
    """A clip as consecutive one-hand windows over ``span`` (inclusive frames; default the whole
    recording), each a skill of a chain (``rl/chain.py``) of the hand that has the bottle in it while the
    other hand replays the person's.

    The bottle's carries (runs of frames off its rest) are split where it changes hands:
    * a hand *has* the bottle in a run of ``min_solo`` frames or more in which it holds alone; a
      shorter run (the other hand touching or regrasping while the first holds) does not change who
      has it;
    * a handover is the boundary between two hands' stretches, at the middle of the frames between
      them (both hands holding, ``max_both`` frames at most);
    * between carries (a put-down) the boundary is ``tail`` frames after the put-down, or ``min_lead``
      frames before the next hold onset if that is sooner (as ``find_segments``).
    The first window starts ``lead`` frames before the first hold onset, the last ends ``tail`` frames
    after the put-down (or at the span's end). Kinds: ``carry`` (from rest to the put-down), ``pickup``
    (from rest to a handover or the span's end), ``receive`` (from a handover). A turn is a window with
    a large ``tilt``.

    Raises ValueError if the span has a two-hand hold (both hands over ``max_both`` frames), a carry no
    hand has alone (pushed, or carried in both hands), starts with the bottle off its rest, or a window
    would be shorter than ``min_window`` frames."""
    count = reference.frame_count
    first, last = (0, count - 1) if span is None else (int(span[0]), int(span[1]))
    if not 0 <= first < last < count:
        raise ValueError(f"span {first}-{last} is not inside the recording's frames 0-{count - 1}")
    held = reference.held
    long_holds = [
        (a, b) for a, b in _runs(held["right"] & held["left"]) if b >= first and a <= last and b - a + 1 > rules.max_both
    ]
    if long_holds:
        raise ValueError(
            "both hands hold the bottle in frames " + ", ".join(f"{a}-{b}" for a, b in long_holds)
            + f" (over {rules.max_both} frames): a two-hand hold, which a chain of one-hand skills cannot take"
        )
    carries = [(a, b) for a, b in reference.carry_segments if b >= first and a <= last]
    if not carries:
        raise ValueError(f"the bottle is not carried in frames {first}-{last}")
    if carries[0][0] <= first:
        raise ValueError(f"frame {first} is in the carry {carries[0][0]}-{carries[0][1]}: start the span with the bottle at rest")
    tilt = tilt_degrees(reference)

    # Per carry: who has the bottle when, and the frame its first hand's hold begins.
    stretches: list[list[tuple[str, int, int]]] = []
    onsets: list[int] = []
    floor = first
    for c0, c1 in carries:
        blocks = [block for block in _solo_blocks(held, floor, min(c1, last), rules) if block[2] >= c0]
        if not blocks:
            raise ValueError(
                f"no hand holds the bottle alone for {rules.min_solo} frames in its carry {c0}-{c1} "
                "(carried in both hands, or pushed)"
            )
        stretches.append(blocks)
        onset = _hold_onset(held[blocks[0][0]], c0, c1, floor)
        onsets.append(blocks[0][1] if onset is None else onset)
        floor = c1 + 1

    windows: list[Segment] = []
    start = max(onsets[0] - rules.lead, first)
    for index, ((c0, c1), blocks) in enumerate(zip(carries, stretches)):
        boundaries = [(a_end + b_start) // 2 for (_, _, a_end), (_, b_start, _) in zip(blocks, blocks[1:])]
        if index + 1 < len(carries):
            end = max(min(c1 + rules.tail, onsets[index + 1] - rules.min_lead), c1 + 1)
        else:
            end = min(c1 + rules.tail, last)
        put_down = c1 <= last
        edges = [start, *boundaries, end]
        for number, (side, _, _) in enumerate(blocks):
            a, b = edges[number], edges[number + 1]
            if number == 0:
                kind = "carry" if put_down and len(blocks) == 1 else "pickup"
            else:
                kind = "receive"
            if b - a + 1 < rules.min_window:
                raise ValueError(
                    f"the {side} hand's window {a}-{b} ({kind}) is shorter than {rules.min_window} frames: "
                    "choose a span that ends before it or starts after it"
                )
            windows.append(Segment(side, kind, a, b, (c0, c1), (a, b), tilt=round(float(tilt[a : b + 1].max()), 1)))
        start = end
    if not reference.resting[windows[0].start]:
        raise ValueError(f"the bottle is not standing on its support at frame {windows[0].start}")
    return windows


def describe_windows(windows: list[Segment]) -> str:
    return "\n".join(
        f"  {number + 1}. {w.side:5s} {w.kind:7s} frames {w.start}-{w.end} ({w.end - w.start + 1} frames), "
        f"tilt up to {w.tilt:.0f} deg{'' if w.estimated else ', estimated hands unreliable'}"
        for number, w in enumerate(windows)
    )


# --- building -----------------------------------------------------------------------------
def _meta(archive) -> dict[str, Any]:
    if "meta" not in archive.files:
        return {}
    try:
        return json.loads(str(archive["meta"]))
    except (TypeError, ValueError):
        return {}


def demo_identity(npz: Path) -> tuple[str, str, str]:
    """(id, subject, sequence) of an export: from its meta, else from a <subject>_<sequence> file name."""
    with np.load(npz, allow_pickle=False) as archive:
        meta = _meta(archive)
    subject, sequence = meta.get("subject"), meta.get("seq")
    if not (subject and sequence):
        stem = npz.stem
        if "_" not in stem:
            raise ValueError(f"{npz}: no subject in its meta and no <subject>_<sequence> file name")
        subject, sequence = stem.split("_", 1)
    return f"{subject}_{sequence}", str(subject), str(sequence)


def discover(
    sources: tuple[Path, ...] = (SUBJECTS_DIR, ARCTIC_DIR), sequences: tuple[str, ...] = SEQUENCES,
) -> tuple[list[tuple[Path, Path]], list[str]]:
    """(export, object poses) pairs in the folders' recordings (``<folder>/<subject>/<sequence>.npz`` or
    ``<folder>/<subject>_<sequence>.npz``, each with its ``.object.npy``) whose sequence name matches one
    of ``sequences``, and what was skipped."""
    pairs, skipped, seen = [], [], set()
    other = 0
    for folder in sources:
        if not folder.is_dir():
            continue
        for npz in sorted([*folder.glob("*.npz"), *folder.glob("*/*.npz")]):
            if npz.name.endswith(".refined.npz") or npz.parent.name.startswith("."):
                continue
            object_path = npz.with_name(f"{npz.stem}.object.npy")
            if not object_path.is_file():
                skipped.append(f"{relative(npz)}: no {object_path.name} (the bottle's recorded poses, ARCTIC raw_seqs)")
                continue
            demo_id, _, sequence = demo_identity(npz)
            if not any(fnmatch.fnmatch(sequence, pattern) for pattern in sequences):
                other += 1
                continue
            if demo_id in seen:
                continue
            seen.add(demo_id)
            pairs.append((npz, object_path))
    if other:
        skipped.append(f"{other} recording(s) whose sequence matches none of {list(sequences)} (--sequences)")
    return pairs, skipped


def aligned_object_poses(npz: Path, object_poses: Path, folder: Path) -> Path:
    """The object.npy whose rows are the export's frames: as it is if their counts agree, else its rows
    at the export's ``annotation_indices``, written to ``<folder>/object.npy``."""
    values = np.load(object_poses)
    with np.load(npz, allow_pickle=False) as archive:
        frames = len(archive["right_gt_world"])
        indices = archive["annotation_indices"] if "annotation_indices" in archive.files else None
    if len(values) == frames:
        return object_poses
    if indices is None or len(indices) != frames or int(np.max(indices)) >= len(values) or int(np.min(indices)) < 0:
        raise ValueError(f"{relative(npz)}: {frames} frames but {len(values)} object poses, and no annotation_indices to match them")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "object.npy"
    np.save(path, values[np.asarray(indices, dtype=int)])
    return path


def estimated_hands(npz: Path, estimate: str = "auto") -> tuple[str, dict[str, np.ndarray], dict[str, np.ndarray]] | None:
    """(kind, world points per side, valid per side) of the export's video estimate, or None.
    ``auto``: the refined estimate if the export has it, else raw WiLoR."""
    with np.load(npz, allow_pickle=False) as archive:
        files = set(archive.files)
        refined = all(f"{side}_refined_cam" in files for side in SIDES)
        pred = all(f"{side}_pred_world" in files for side in SIDES)
        if estimate == "none" or (estimate == "auto" and not (refined or pred)):
            return None
        kind = ("refined" if refined else "pred") if estimate == "auto" else estimate
        if kind == "refined":
            if not refined:
                raise ValueError(f"{npz} has no *_refined_cam (hand_motion's refined estimate)")
            mode = str(((_meta(archive).get("config") or {}).get("extrinsics_mode")) or "w2c")
            points = {side: cam_to_world(archive[f"{side}_refined_cam"], archive["cam_R"], archive["cam_T"], mode) for side in SIDES}
            valid = {
                side: (archive[f"{side}_refined_valid"].astype(bool) if f"{side}_refined_valid" in files
                       else np.isfinite(points[side]).all(axis=(1, 2)))
                for side in SIDES
            }
        elif kind == "pred":
            if not pred:
                raise ValueError(f"{npz} has no *_pred_world (raw WiLoR)")
            points = {side: archive[f"{side}_pred_world"].astype(np.float64) for side in SIDES}
            valid = {side: archive[f"{side}_valid"].astype(bool) for side in SIDES}
        else:
            raise ValueError(f"unknown estimate {kind!r} (auto, refined, pred, none)")
    return kind, points, valid


def _retarget_done(directory: Path, source: Path, keypoints: str) -> bool:
    summary = directory / "retarget_summary.json"
    if not (summary.is_file() and all((directory / side / "q_wrist_ref_sequence.npy").is_file() for side in SIDES)):
        return False
    recorded = json.loads(summary.read_text(encoding="utf-8"))
    return recorded.get("source") == relative(source) and recorded.get("keypoints") == keypoints


def retarget(directory: Path, source: Path, keypoints: str, iterations: int | None = None, threads: int | None = None) -> Path:
    """Both hands of ``source`` (``<side>_<keypoints>``) retargeted with the power profile into ``directory``
    (skipped if it is there already)."""
    if _retarget_done(directory, source, keypoints):
        return directory
    import torch

    from retargeter.arctic_to_dex5 import PROFILES, add_wrist, load_sequence, retarget_hand, save
    from retargeter.dex5_hand import Dex5Hand

    if threads:
        torch.set_num_threads(threads)
    settings = PROFILES[RETARGET_PROFILE]
    if iterations is not None:
        settings = replace(settings, iterations=iterations)
    sequence = load_sequence(source, keypoints)
    results = {}
    for side in SIDES:
        result = retarget_hand(sequence[side], Dex5Hand(side), settings)
        add_wrist(result)
        results[side] = result
    summary = save(results, directory, source, settings)
    payload = json.loads(summary.read_text(encoding="utf-8"))
    payload.update(source=relative(source), keypoints=keypoints, profile=RETARGET_PROFILE)
    summary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return directory


def _retarget_job(arguments: tuple) -> str:
    directory, source, keypoints, iterations, threads = arguments
    started = time.time()
    retarget(Path(directory), Path(source), keypoints, iterations, threads)
    return f"{relative(Path(directory))} ({time.time() - started:.0f} s)"


def prepare_demo(
    npz: Path, object_poses: Path, output: Path = DEMOS_DIR, *, estimate: str = "auto", split: str | None = None,
) -> tuple[dict[str, Any], list[tuple]]:
    """Checks, labels and the estimated hands' file of one recording; the retargeting jobs it needs."""
    demo_id, subject, sequence = demo_identity(npz)
    split = split or SUBJECT_SPLITS.get(subject)
    if split is None:
        raise ValueError(f"{npz}: subject {subject} has no split (SUBJECT_SPLITS); pass --split")
    folder = output / demo_id
    object_poses = aligned_object_poses(npz, object_poses, folder)
    reference = build_reference(OBJECT_NAME, path=object_poses, sequence_path=npz, keypoint_array=EXACT_KEYPOINTS)
    if not reference.resting[0]:
        raise ValueError(f"{demo_id}: the bottle is not standing still on its support at frame 0")
    jobs = [(str(folder / "exact"), str(npz), EXACT_KEYPOINTS)]
    sources = {"exact": DemoSource(relative(folder / "exact"), relative(npz), EXACT_KEYPOINTS)}
    segments = find_segments(reference)
    found = estimated_hands(npz, estimate)
    kind, coverage = None, {}
    if found is not None:
        kind, points, valid = found
        filled, reliable = {}, {}
        for side in SIDES:
            filled[side], reliable[side], report = fill_gaps(points[side], valid[side])
            coverage[side] = round(report.coverage, 4)
        folder.joinpath("estimated").mkdir(parents=True, exist_ok=True)
        hands = folder / "estimated" / "hands.npz"
        np.savez_compressed(
            hands,
            **{f"{side}_{ESTIMATED_KEYPOINTS}": filled[side] for side in SIDES},
            **{f"{side}_est_reliable": reliable[side] for side in SIDES},
            meta=json.dumps({"source": relative(npz), "estimate": kind, "subject": subject, "seq": sequence}),
        )
        jobs.append((str(folder / "estimated"), str(hands), ESTIMATED_KEYPOINTS))
        sources["estimated"] = DemoSource(relative(folder / "estimated"), relative(hands), ESTIMATED_KEYPOINTS)
        segments = [replace(segment, estimated=reliable_window(reliable[segment.side], segment.start, segment.end))
                    for segment in segments]
    else:
        segments = [replace(segment, estimated=False) for segment in segments]
    entry = DemoSpec(
        id=demo_id, subject=subject, sequence=sequence, split=split, frames=reference.frame_count,
        npz=relative(npz), object_poses=relative(object_poses), sources=sources, segments=tuple(segments),
        estimate=kind, coverage=coverage,
    ).to_dict()
    return entry, jobs


def build(
    pairs: list[tuple[Path, Path]], output: Path = DEMOS_DIR, *, estimate: str = "auto", iterations: int | None = None,
    workers: int | None = None, split: str | None = None, skipped: list[str] | None = None,
) -> Path:
    """Prepare every recording, retarget what is missing (in parallel) and write ``<output>/demos.json``."""
    output.mkdir(parents=True, exist_ok=True)
    entries, jobs, skipped = [], [], list(skipped or [])
    for npz, object_poses in pairs:
        try:
            entry, needed = prepare_demo(Path(npz), Path(object_poses), output, estimate=estimate, split=split)
        except ValueError as error:
            skipped.append(str(error))
            print(f"skipped: {error}", flush=True)
            continue
        entries.append(entry)
        jobs += [job for job in needed if not _retarget_done(Path(job[0]), Path(job[1]), job[2])]
    if jobs:
        workers = max(1, min(workers or max(1, (os.cpu_count() or 2) // 2), len(jobs)))
        threads = max(1, (os.cpu_count() or 2) // workers)
        print(f"retargeting {len(jobs)} hand sequence pair(s) with {workers} worker(s) x {threads} thread(s)", flush=True)
        arguments = [(*job, iterations, threads) for job in jobs]
        if workers == 1:
            for job in arguments:
                print(f"  retargeted {_retarget_job(job)}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for done in pool.map(_retarget_job, arguments):
                    print(f"  retargeted {done}", flush=True)
    path = output / "demos.json"
    payload = {
        "version": 1,
        "rules": asdict(SegmentRules()),
        "retarget_profile": RETARGET_PROFILE,
        "skipped": skipped,
        "demos": sorted(entries, key=lambda entry: entry["id"]),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _load.cache_clear()
    return path


def estimated_reliable(demo: DemoSpec) -> dict[str, np.ndarray] | None:
    """Per hand, the frames where the video estimate found it (not gap-filled), or None."""
    source = demo.sources.get("estimated")
    if source is None:
        return None
    with np.load(resolve(source.sequence_path), allow_pickle=False) as archive:
        return {side: archive[f"{side}_est_reliable"].astype(bool) for side in SIDES}


def warm_start_run(path: str) -> str:
    """A skill folder's chosen run (its done.json), or ``path`` itself if it is a run."""
    folder = resolve(path)
    done = folder / "done.json"
    if done.is_file():
        return str(json.loads(done.read_text(encoding="utf-8"))["run"])
    if (folder / "config.json").is_file():
        return relative(folder)
    raise FileNotFoundError(f"{path}: neither a trained skill (done.json) nor a run (config.json)")


def write_clip(
    demo: DemoSpec, windows: list[Segment], output: Path, source: str, *, span: tuple[int, int],
    steps: int = 150_000, seeds_per_skill: int = 2, base_config: Path = CHAIN_BASE_CONFIG,
) -> tuple[Path, Path]:
    """A clip's ``demos.json`` (its recording, with the chain's windows as segments) and
    ``chain_config.yaml`` (``rl/train_chain.py``: a skill per window, warm-started from v2's policy of
    its hand, on the bottle set, with the ``source`` hands)."""
    import yaml

    output.mkdir(parents=True, exist_ok=True)
    demos_path = output / "demos.json"
    clip = replace(demo, segments=tuple(windows))
    demos_path.write_text(json.dumps({
        "version": 1, "rules": asdict(SegmentRules()), "retarget_profile": RETARGET_PROFILE,
        "clip": {"demo": demo.id, "span": list(span), "source": source}, "skipped": [], "demos": [clip.to_dict()],
    }, indent=2), encoding="utf-8")
    _load.cache_clear()

    payload = yaml.safe_load(base_config.read_text(encoding="utf-8"))
    environment = dict(payload["environment"])
    # act_from_grasp: each skill's hand replays the person's approach until 3 frames before its grasp (the
    # v2 policies' approach habits knock another person's bottle over; diagnosis of 2026-12-07).
    environment.update(demos=relative(demos_path), demo_id=demo.id, segment_kinds=list(KINDS), hand_source=source,
                       act_from_grasp=3)
    warm = {side: warm_start_run(path) for side, path in WARM_START.items()}
    payload.update(
        experiment=f"clip_{output.name}",
        environment=environment,
        skills=[
            {"name": f"{window.side}_{window.kind}", "start": window.start, "end": window.end, "sides": [window.side],
             "segment": number, "init_from": warm[window.side]}
            for number, window in enumerate(windows)
        ],
        chain={"bank_seeds": {"start": 100, "end": 299}, "min_bank_states": 10, "seeds_per_skill": seeds_per_skill,
               "evaluate_bottles": "test"},
        sac={**payload["sac"], "total_timesteps": steps, "checkpoint_frequency": 10_000},
    )
    config_path = output / "chain_config.yaml"
    header = (
        f"# Clip {output.name}: {demo.id} frames {span[0]}-{span[1]} with the {source} hands, as a chain of one-hand\n"
        f"# skills (written by python -m simulation.demos chain; environment, rewards and SAC as\n"
        f"# {relative(base_config)}; each skill warm-starts from that chain's policy of its hand).\n#\n"
        + "".join(f"# {line}\n" for line in describe_windows(windows).splitlines())
        + f"#\n#   python -m rl.train_chain --config {relative(config_path)} --output-dir {relative(output / 'chain')}\n"
    )
    config_path.write_text(header + yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return demos_path, config_path


def make_clip(args: argparse.Namespace) -> int:
    """The ``chain`` command."""
    if bool(args.demo) == bool(args.pair):
        raise SystemExit("give --demo (a recording of --demos) or --pair NPZ OBJECT_NPY")
    if args.pair:
        npz, object_poses = (Path(path) for path in args.pair)
        demo_id = demo_identity(npz)[0]
    else:
        demo_id = args.demo
    span = tuple(args.span) if args.span else None
    name = f"{demo_id}_{span[0]}-{span[1]}_{args.source}" if span else f"{demo_id}_{args.source}"
    output = resolve(args.output or Path("output") / "clips" / name)
    if args.pair:
        if args.dry_run:
            reference = build_reference(OBJECT_NAME, path=aligned_object_poses(npz, object_poses, output / demo_id),
                                        sequence_path=npz, keypoint_array=EXACT_KEYPOINTS)
            print(describe_windows(chain_windows(reference, span=span)))
            return 0
        build([(npz, object_poses)], output, estimate=args.estimate, split=args.split or "test")
        demos = load_demo_set(output / "demos.json")
    else:
        demos = load_demo_set(args.demos)
        if demo_id not in demos:
            raise SystemExit(f"{demo_id} is not in {args.demos}")
    demo = demos[demo_id]
    if args.source not in demo.sources:
        raise SystemExit(f"{demo_id} has no {args.source} hands")
    try:
        windows = chain_windows(demo_reference(demo), span=span)
    except ValueError as error:
        raise SystemExit(f"{demo_id}: {error}")
    # A window plays the estimated hands if the estimate lost its hand (gaps over from_video.clean.MAX_GAP,
    # interpolated) in at most --max-unreliable of its frames.
    reliable = estimated_reliable(demo)
    lost = [None if reliable is None else int((~reliable[w.side][w.start : w.end + 1]).sum()) for w in windows]
    windows = [replace(w, estimated=count is not None and count <= args.max_unreliable) for w, count in zip(windows, lost)]
    print(f"{demo_id} frames {windows[0].start}-{windows[-1].end}: {len(windows)} one-hand window(s)")
    print(describe_windows(windows))
    if reliable is not None:
        print("  frames of the active hand the video estimate lost (interpolated): "
              + ", ".join(f"{number + 1}: {count}" for number, count in enumerate(lost)))
    unreliable = [number + 1 for number, w in enumerate(windows) if not w.estimated]
    if args.source == "estimated" and unreliable:
        if not args.allow_unreliable:
            raise SystemExit(f"the video estimate loses the active hand in more than {args.max_unreliable} frames of "
                             f"window(s) {unreliable}: choose another span, --source exact, or --allow-unreliable")
        windows = [replace(w, estimated=True) for w in windows]
    if args.dry_run:
        return 0
    demos_path, config_path = write_clip(demo, windows, output, args.source, span=(windows[0].start, windows[-1].end),
                                         steps=args.steps, seeds_per_skill=args.seeds_per_skill)
    print(f"wrote {relative(demos_path)} and {relative(config_path)}")
    print(f"train: python -m rl.train_chain --config {relative(config_path)} --output-dir {relative(output / 'chain')}")
    return 0


def describe(demos: dict[str, DemoSpec]) -> str:
    """Segments per split, hand and kind (and how many are usable with the estimated hands)."""
    lines = []
    for split in SPLITS:
        ids = demo_ids(demos, split)
        lines.append(f"{split}: {len(ids)} recording(s) {', '.join(ids)}")
        for side in SIDES:
            for kind in KINDS:
                found = [s for demo_id in ids for _, s in demos[demo_id].side_segments(side, (kind,))]
                usable = sum(segment.estimated for segment in found)
                lines.append(f"  {side:5s} {kind:6s}: {len(found):3d} segment(s), {usable} with estimated hands")
    for demo in demos.values():
        windows = "; ".join(f"{s.side} {s.kind} {s.start}-{s.end}{'' if s.estimated else ' (exact only)'}" for s in demo.segments)
        lines.append(f"{demo.id} ({demo.split}, {demo.frames} frames, estimate {demo.estimate}): {windows or 'none'}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or list the demo set of bottle recordings.")
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("build", help="Prepare and retarget every recording; write demos.json.")
    make.add_argument("--source", type=Path, action="append", default=None,
                      help="Folder of recordings (repeatable; default data/ketchup and data/arctic).")
    make.add_argument("--pair", nargs=2, type=Path, action="append", default=[], metavar=("NPZ", "OBJECT_NPY"),
                      help="One more recording (repeatable).")
    make.add_argument("--sequences", nargs="+", default=list(SEQUENCES),
                      help="Sequence name patterns to take (default: the grab recordings).")
    make.add_argument("--estimate", choices=("auto", "refined", "pred", "none"), default="auto")
    make.add_argument("--split", default=None, help="Split of every recording (default by subject).")
    make.add_argument("--output", type=Path, default=DEMOS_DIR)
    make.add_argument("--iterations", type=int, default=None, help="Retargeting steps (default the profile's 1500).")
    make.add_argument("--workers", type=int, default=None)
    show = sub.add_parser("list", help="Segments of a demo set.")
    show.add_argument("--demos", type=Path, default=DEMO_SET)
    clip = sub.add_parser("chain", help="A clip: a recording's span as a chain of one-hand skills (demos.json + chain_config.yaml).")
    clip.add_argument("--demo", default=None, help="A recording of --demos.")
    clip.add_argument("--demos", type=Path, default=DEMO_SET)
    clip.add_argument("--pair", nargs=2, type=Path, default=None, metavar=("NPZ", "OBJECT_NPY"),
                      help="Or a new recording: prepared and retargeted into --output.")
    clip.add_argument("--split", default=None, help="With --pair: its split (default test).")
    clip.add_argument("--estimate", choices=("auto", "refined", "pred", "none"), default="auto")
    clip.add_argument("--span", nargs=2, type=int, default=None, metavar=("FIRST", "LAST"),
                      help="Frames of the clip (default the whole recording); start with the bottle at rest.")
    clip.add_argument("--source", choices=SOURCES, default="estimated", help="Hands the skills train and test with.")
    clip.add_argument("--output", type=Path, default=None, help="Default output/clips/<demo>_<first>-<last>_<source>.")
    clip.add_argument("--steps", type=int, default=150_000, help="Training steps per run.")
    clip.add_argument("--seeds-per-skill", type=int, default=2)
    clip.add_argument("--max-unreliable", type=int, default=12,
                      help="Frames of a window in which the estimate may have lost its hand (default 12, 0.4 s).")
    clip.add_argument("--allow-unreliable", action="store_true",
                      help="Use the estimated hands even in windows where the estimate lost the active hand longer.")
    clip.add_argument("--dry-run", action="store_true", help="Only print the windows.")
    args = parser.parse_args()
    if args.command == "list":
        print(describe(load_demo_set(args.demos)))
        return 0
    if args.command == "chain":
        return make_clip(args)
    pairs, skipped = discover(tuple(args.source) if args.source else (SUBJECTS_DIR, ARCTIC_DIR), tuple(args.sequences))
    pairs += [tuple(pair) for pair in args.pair]
    for reason in skipped:
        print(f"skipped {reason}")
    if not pairs:
        parser.error("no recording with its object poses found (and no --pair)")
    started = time.time()
    path = build(pairs, args.output, estimate=args.estimate, iterations=args.iterations, workers=args.workers,
                 split=args.split, skipped=skipped)
    print(f"{relative(path)} ({time.time() - started:.0f} s)")
    print(describe(load_demo_set(path)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
