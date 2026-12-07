"""Residual RL over a whole ARCTIC sequence: carry the object with both Dex5 hands until the person lets go.

Task (ketchup_grab_01)
----------------------
Both retargeted hands replay the whole recording, from just before the first
contact (frame 31) to the end (frame 653), after the final release (589) and
the withdraw. The person grasps and lifts the bottle six times, passes it
between the hands in the air, turns it nearly upside down three times (up to
169 degrees) and puts it down between lifts (``simulation/arctic_reference.py``).

Success means the robot's bottle follows the person's, ARCTIC's recorded pose:
in the robot's hands while the person carries it, standing on the block where
they put it down, never lost, and at the end upright on the block within the
following tolerance, with no robot hand touching it. Any robot hand(s) may hold
it; only the bottle's motion and stability count.

Baseline: the zero action replays the retargeted motion open loop
(``simulation/arctic_grab.py``, grip 0); it loses the bottle on the first lift.

Action, per hand (38 values in [-1, 1]), filtered by ``residual_smoothing`` per
30 Hz frame as in ``environment/arctic_grasp_env.py``: 16 finger-command
residuals (``residual_scale`` rad) and a hand shift in the hand's own frame
(``hand_offset_scale`` m).

Per frame, against the recorded pose:

* position error: distance between the centres of mass, allowing for the
  robot hand's shift. While a robot hand grips the bottle, the recorded one
  may sit anywhere on the segment from where it was allowed to be when that
  grip began to the recorded position moved by the hand's current shift (the
  smaller error if both hands grip); when no hand grips it, the allowance it
  had when the last grip ended is kept. A shifted hand either takes the bottle
  where it stands or pushes it along by its shift, then carries it shifted:
  trained single-grasp policies stay within 4.5-6 cm of the person's bottle
  this way, against 11-15 cm uncompensated. A grip that has not moved the
  bottle yet does not add to the error.
* rotation error: angle between the orientations. It is not part of
  "following": the person turns the bottle in their own hand by up to 56
  degrees during a carry (a bottle glued to their palm, or to the retargeted
  Dex5 base, deviates that much), which a firm grip cannot copy.
* following: position error within ``follow_position``.
* lost (the episode ends): position error beyond ``lost_position``, rotation
  error beyond ``lost_rotation_deg`` (flipped or tipped over), the centre of
  mass below the block top (fell off), or left behind: the person has lifted
  it ``left_behind_rise`` off the block but the robot's bottle has stayed on the
  block for ``left_behind_frames`` frames.
* held firmly (frames the person carries it): following, and in some robot
  hand that grips it the bottle has moved at most ``max_drift`` /
  ``max_rotation_drift_deg`` since that hand's grip began.
* carry rise ratio (reported, not rewarded): per carry, the peak rise of the
  robot's bottle over the peak rise of the person's. The shift allowance can
  count a bottle that lags below the person's as following (a hand shifted down
  while the person lifts excuses a bottle left low); this shows how much of
  each lift was really made.

Success: not lost to the end, and at the end following, upright on the block
(long axis within ``upright_tilt_deg``) and touched by no robot hand.

Curriculum (training): the episode may end at an earlier horizon, a rest
between two carries (``set_horizon``; ``rl.train_grasp`` advances it), and
with ``random_start_probability`` start at a later frame where the bottle
stands untouched on the block. Evaluation uses the full sequence from the start
(``evaluation_config``).

Skill-chain options (2026-12-04, ``configs/arctic_chain_sac.yaml``; all off by default)
-----------------------------------------------------------------------------------------
For the whole sequence as a chain of short skills (``rl/chain.py``), each an
episode over one window of frames that starts from where the previous skill
left the simulation:

* ``playback_max_speed``: slowed playback. Each step is still 1/30 s of
  simulated time, but the recording advances only ``rate`` <= 1 frames, lower
  where the person's bottle moves faster than ``playback_max_speed`` or turns
  faster than ``playback_max_turn_deg`` per second (``playback_rates``). The
  dense reward terms are scaled by the rate (reward per recorded frame).
* ``anchor_hands``: object-relative replay. Before each of the person's grasps
  a robot hand that is not gripping moves its whole replayed trajectory toward
  the robot's bottle's offset from the person's; it keeps it while it grips
  and lets it decay when that hand has nothing to do with the bottle.
* ``follow_mode: displacement``: following means the robot's bottle moved and
  turned as the person's did since the current carry or rest began, instead of
  the shift allowance above (which excused a bottle left low and forgave where
  it was put down).
* ``grip_scale``: one more action per hand that closes all flexion joints
  together by up to ``grip_scale`` rad. Holding the bottle upside down needs
  the fingers closed far beyond the ±0.5 rad residual, and
  ``finger_torque_limit`` = 0.93 N m (the Dex5 URDF limit; the grab setting is
  0.3). With ``grip_deadzone`` d the squeeze starts only above an action of d
  (``grip_scale * max(a - d, 0) / (1 - d)``): without it, exploration noise
  around a zero action always closes the fingers a little (the negative half
  is cut off), and a small extra closure already pushes the first grasp's
  bottle out of the hand.
* ``rewards.tracking``: a positive reward per recorded frame for following,
  ``(1 - position error / lost_position) * (1 - rotation error / lost_rotation)``.
  With only the per-cm and per-rad penalties, a bottle that is lifted part of
  the way scores worse than one left on the block at once (the penalties grow
  until the episode is lost anyway), and skill 1 of the first chain run never
  learned to lift (0% in 300k steps, every episode lost at frame ~51).
* ``active_sides``: the hands the policy drives; the others get zero action.
* ``get_state`` / ``reset(options={"state": ...})`` and ``start_states`` (a
  state bank): exact snapshots, with ``forward_each_frame`` (see
  ``ArcticGrabScene.set_state``).

Other bottles (2026-12-05, ``configs/bottle_chain_sac.yaml``; all off by default)
---------------------------------------------------------------------------------
* ``bottles``: a bottle set (``simulation/bottles.py``). Each episode carries
  the person's ketchup motion out on one of its bottles: the scene switches to
  it (``ArcticGrabScene.set_object``), it stands where the ketchup stood, and the
  person's bottle motion is carried over to it rigidly
  (``ObjectReference.for_object``); the labels (holds, rests, carries) are the
  person's. The bottle comes from a state snapshot, ``reset(options={"bottle":
  id})``, ``bottle_id``, or a seeded draw from ``bottle_split`` (seeds in
  ``bottle_split_seeds`` draw from that split instead, so checkpoint choice and
  tests use bottles never trained on). Snapshots carry their bottle; episode
  metrics report it (``condition_bottle``, ``condition_bottle_family``).
* ``observe_shape``: the bottle's shape descriptor (height, widths and depths
  up its height) in the observation.
* ``rewards.in_hand``: a positive reward per carried, followed frame for a still
  grip, ``(1 - drift / max_drift) * (1 - turn / max_rotation_drift_deg)`` of the
  steadiest gripping hand (the ketchup chain's policies let the bottle turn
  34-60 degrees in a two-finger pinch).

Firm grip and put-down (2026-12-05, ``configs/bottle_chain_v2_sac.yaml``; off by default)
-----------------------------------------------------------------------------------------
The first bottle chain's policies let the bottle slide a median 5.9 cm and turn
20 degrees in the hand: 78% of carried frames were beyond ``max_drift`` or
``max_rotation_drift_deg``, where the linear ``in_hand`` pays nothing. 81 of
its 119 failed first carries reached the end but were not set down upright
on the block.

* ``firmness: exp``: ``in_hand`` pays ``exp(-drift / (2 max_drift) - turn /
  (2 max_rotation_drift_deg))``, so less slide or turn pays at any amount.
* ``rewards.put_down``: per frame the person's bottle rests after one of their
  carries in the window, while following: ``exp(-tilt / upright_tilt_deg)`` if
  the robot's bottle is on the block, else 0.
* Episode metrics ``final_tilt_deg`` and ``final_on_block``.

Many demonstrations (2026-12-07, ``configs/general_carry_sac.yaml``; off by default)
----------------------------------------------------------------------------------
* ``demos``: a demo set (``simulation/demos.py``): many people's recordings of handling the bottle,
  each with its one-hand segments (a carry: pick up, carry, put down; or a pickup before the other
  hand joins). Each episode is one segment of the policy's hand (``active_sides``, exactly one) of
  one recording: the scene switches to its retargeted hands (``ArcticGrabScene.set_sequence``) and
  its rest pose, the episode window is the segment, and the reference is that person's recorded
  bottle (carried over to the episode's bottle with ``bottles``). The recording and segment come
  from a snapshot, ``reset(options={"demo", "segment"})``, ``demo_id`` / ``segment``, or a seeded
  draw from ``demo_split`` (seeds in ``demo_split_seeds`` draw from that split instead, so checkpoint
  choice and tests use people never trained on).
* ``hand_sources``: which retargeting drives the hands, drawn per episode with these weights:
  ``exact`` (motion-capture hands) or ``estimated`` (the video estimate of the same recording; only
  segments where it is reliable). ``hand_source`` fixes one. The person's bottle and the labels are
  the recorded ones either way: the policy learns to carry the bottle as the person did from
  video-quality hands.
* Episode metrics ``condition_demo``, ``condition_subject``, ``condition_segment``,
  ``condition_segment_kind`` and ``condition_hand_source``.
* A clip's chain (``simulation.demos chain``): each skill fixes ``demo_id`` and ``segment`` (one
  window of the clip) and may then start from a state bank (``start_states``); a snapshot of the
  previous skill's window continues in this one's segment.
The observation is unchanged, so policies of the skill chains warm-start on a demo set.
"""

from __future__ import annotations

import pickle
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from scipy.spatial.transform import Rotation

from environment.arctic_grasp_env import CONTACT_FORCE, _rotation_angle
from simulation.arctic_grab import FLEXION_COMMAND_INDICES, ArcticGrabScene, grab_config
from simulation.arctic_object import object_module
from simulation.arctic_reference import ObjectReference, build_reference
from simulation.demos import KINDS as SEGMENT_KINDS
from simulation.demos import SOURCES as HAND_SOURCES
from simulation.demos import demo_ids, demo_reference, load_demo_set
from simulation.demos import resolve as resolve_project_path
from simulation.bottles import (
    DESCRIPTOR_SIZE,
    KETCHUP_ID,
    bottle_ids,
    config_descriptor,
    load_bottle_set,
    object_config as bottle_object_config,
    rest_pose as bottle_rest_pose,
)


SIDES = ("right", "left")
GRIP_FORCE = 0.5  # N summed over a hand: it starts gripping the object
GRIP_RELEASE_FRAMES = 5  # frames under CONTACT_FORCE before a grip counts as released
PREVIEW_FRAMES = (0, 5, 10)
# Object-relative replay (anchor_hands): frames ahead of the person's grasp in which a hand
# moves to the robot's bottle, at most ANCHOR_SPEED per step; with no grasp of that hand
# within ANCHOR_IDLE frames its anchor decays by ANCHOR_DECAY per step.
ANCHOR_LEAD = 8
ANCHOR_SPEED = 0.015
ANCHOR_IDLE = 20
ANCHOR_DECAY = 0.005


def _moving_average(values: np.ndarray, width: int) -> np.ndarray:
    padded = np.pad(values, width // 2, mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")[: len(values)]


def playback_rates(
    reference: ObjectReference, com: np.ndarray, fps: float, max_speed: float, max_turn_deg: float, min_rate: float,
    lead: int = 6,
) -> np.ndarray:
    """(T,) recorded frames per 1/fps of simulated time: 1 where the person's bottle (centre of mass
    ``com``) moves slower than ``max_speed`` (m/s) and turns slower than ``max_turn_deg`` (deg/s),
    proportionally slower (down to ``min_rate``) where it is faster, starting ``lead`` frames early."""
    speed = _moving_average(np.linalg.norm(np.gradient(com, axis=0), axis=1) * fps, 5)
    rotation = Rotation.from_matrix(reference.poses[:, :3, :3])
    turn = np.zeros(len(com))
    turn[1:] = np.degrees((rotation[:-1].inv() * rotation[1:]).magnitude()) * fps
    turn[0] = turn[1] if len(turn) > 1 else 0.0
    turn = _moving_average(turn, 5)
    rate = np.minimum(max_speed / np.maximum(speed, 1e-9), max_turn_deg / np.maximum(turn, 1e-9))
    rate = np.clip(rate, min_rate, 1.0)
    window = np.lib.stride_tricks.sliding_window_view(np.pad(rate, lead, mode="edge"), 2 * lead + 1)
    return np.clip(_moving_average(window.min(axis=1), 5), min_rate, 1.0)


def _closest_on_segment(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """The point of the segment from ``start`` to ``end`` closest to ``point``."""
    direction = end - start
    length = float(direction @ direction)
    if length < 1e-12:
        return start.copy()
    return start + float(np.clip((point - start) @ direction / length, 0.0, 1.0)) * direction


@dataclass(frozen=True)
class SequenceRewardWeights:
    # Every frame from the person's first contact with the object following it.
    follow: float = 1.0
    # Every frame the person carries it, held firmly by the robot.
    held: float = 1.0
    # Per centimetre / per radian of tracking error (rotation partly the person's
    # own in-hand turning, so weighted lightly).
    position_error: float = 0.2
    rotation_error: float = 1.0
    # Every frame from the person's first contact: how close to the loss limits (1 at no
    # error, 0 at lost_position or lost_rotation_deg); never negative, so following longer
    # always pays (module docstring). 0 = off (the term is then not reported).
    tracking: float = 0.0
    # Every frame the person carries it and the robot follows: how still the bottle sits in the
    # gripping hand (1 if it has not moved since the grip began, 0 at max_drift or
    # max_rotation_drift_deg); never negative. 0 = off (not reported).
    in_hand: float = 0.0
    # Every frame the person's bottle rests after one of their carries in the window, while the
    # robot follows: the robot's bottle on the block, more the straighter it stands
    # (exp(-tilt / upright_tilt_deg)); never negative. 0 = off (not reported).
    put_down: float = 0.0
    # At the end of each of the person's carries, if still following.
    milestone: float = 5.0
    # Before the first carry: a thumb and other fingers on the object (up to 1).
    contact: float = 0.1
    action: float = 0.02
    action_change: float = 0.05
    success: float = 20.0
    lost: float = 10.0


@dataclass(frozen=True)
class ArcticSequenceConfig:
    object_name: str = "ketchup"
    retarget_dir: str | None = None
    # Episode window; None = from lead_frames before the first contact to the last frame.
    start_frame: int | None = None
    end_frame: int | None = None
    lead_frames: int = 10
    residual_scale: float = 0.5
    hand_offset_scale: float = 0.06
    residual_smoothing: float = 0.5
    follow_position: float = 0.07
    lost_position: float = 0.12
    lost_rotation_deg: float = 90.0
    left_behind_rise: float = 0.04
    left_behind_frames: int = 10
    upright_tilt_deg: float = 15.0
    max_drift: float = 0.03
    max_rotation_drift_deg: float = 25.0
    # Shape of rewards.in_hand: "linear" (1 - drift / max_drift)(1 - turn / max_rotation_drift_deg),
    # 0 beyond either limit; "exp" exp(-drift / (2 max_drift) - turn / (2 max_rotation_drift_deg)),
    # which still pays for less slide or turn beyond the limits.
    firmness: str = "linear"
    grip: float = 0.0
    # The object's velocity in each hand (slip) in the observation; as in
    # ArcticGraspConfig, runs trained before 2026-12-04 observed 0 and load with False.
    observe_slip: bool = True
    mass_range: tuple[float, float] | None = (0.15, 0.35)
    friction_range: tuple[float, float] | None = (0.8, 1.4)
    position_noise: float = 0.005
    yaw_noise_deg: float = 10.0
    # Curriculum: episode end (None = end_frame) and the chance to start at a later untouched rest.
    horizon_frame: int | None = None
    random_start_probability: float = 0.0
    # The policy's actions take effect from this many recorded frames before the active hands' first hold
    # in the window; before that the hands replay the person's approach (None: from the window start).
    # A warm-started policy's approach habits otherwise carry over to another person's approach.
    act_from_grasp: int | None = None
    # Show the recorded object as a translucent ghost (viewer, videos).
    ghost: bool = False
    # --- Skill-chain options (module docstring); the defaults keep the behaviour above. ---
    # Slowed playback: None = real time (one recorded frame per step).
    playback_max_speed: float | None = None  # m/s of the person's bottle
    playback_max_turn_deg: float = 200.0  # deg/s
    playback_min_rate: float = 0.5
    anchor_hands: bool = False
    follow_mode: str = "allowance"  # or "displacement"
    grip_scale: float = 0.0  # rad; 0 = no squeeze action
    grip_deadzone: float = 0.0  # squeeze actions up to this do nothing
    finger_torque_limit: float | None = None  # N m; None = the object's grab setting
    active_sides: tuple[str, ...] = SIDES
    # Recompute positions and contacts after each frame, so that snapshots restore exactly.
    forward_each_frame: bool = False
    # A state bank (pickle from rl.chain.save_bank) to start episodes from; None = the recorded start.
    start_states: str | None = None
    # --- Other bottles (simulation/bottles.py, configs/bottle_chain_sac.yaml); off by default. ---
    # A bottle set (bottles.json): each episode carries the person's motion out on one of its bottles.
    bottles: str | None = None
    bottle_split: str = "train"  # the split episodes draw their bottle from
    # Episode seeds that draw from another split, e.g. {"validation": [60, 79], "test": [80, 99]}.
    bottle_split_seeds: dict[str, list[int]] | None = None
    bottle_id: str | None = None  # always this bottle (evaluation)
    # The bottle's shape descriptor (simulation.bottles.shape_descriptor) in the observation.
    observe_shape: bool = False
    # --- Many demonstrations (simulation/demos.py, configs/general_carry_sac.yaml); off by default. ---
    # A demo set (demos.json): each episode is one segment of one person's recording, of the hand in
    # active_sides (exactly one).
    demos: str | None = None
    demo_split: str = "train"  # the split episodes draw their recording from
    # Episode seeds that draw from another split, e.g. {"validation": [60, 79], "test": [80, 99]}.
    demo_split_seeds: dict[str, list[int]] | None = None
    demo_id: str | None = None  # always this recording (evaluation)
    segment: int | None = None  # always this segment of demo_id (index into its segments)
    segment_kinds: tuple[str, ...] = SEGMENT_KINDS
    # Which retargeting drives the hands, drawn with these weights per episode: "exact" (motion
    # capture) and/or "estimated" (video); None = exact only. hand_source fixes one.
    hand_sources: dict[str, float] | None = None
    hand_source: str | None = None
    rewards: SequenceRewardWeights = field(default_factory=SequenceRewardWeights)

    def __post_init__(self) -> None:
        if not 0.0 <= self.residual_smoothing < 1.0:
            raise ValueError("residual_smoothing must be in [0, 1)")
        if self.residual_scale < 0 or self.hand_offset_scale < 0 or self.grip_scale < 0:
            raise ValueError("residual_scale, hand_offset_scale and grip_scale must be nonnegative")
        if not 0.0 <= self.grip_deadzone < 1.0:
            raise ValueError("grip_deadzone must be in [0, 1)")
        if not 0.0 <= self.random_start_probability <= 1.0:
            raise ValueError("random_start_probability must be in [0, 1]")
        if self.act_from_grasp is not None and self.act_from_grasp < 0:
            raise ValueError("act_from_grasp must be nonnegative")
        if self.follow_position >= self.lost_position:
            raise ValueError("follow_position must be below lost_position")
        if self.follow_mode not in ("allowance", "displacement"):
            raise ValueError("follow_mode must be 'allowance' or 'displacement'")
        if self.firmness not in ("linear", "exp"):
            raise ValueError("firmness must be 'linear' or 'exp'")
        if not self.active_sides or any(side not in SIDES for side in self.active_sides):
            raise ValueError(f"active_sides must be a non-empty subset of {SIDES}")
        if self.playback_max_speed is not None and not (
            self.playback_max_speed > 0 and self.playback_max_turn_deg > 0 and 0 < self.playback_min_rate <= 1
        ):
            raise ValueError("playback needs positive limits and 0 < playback_min_rate <= 1")
        if self.bottles is not None and self.object_name != "ketchup":
            raise ValueError("bottles stand in for the ketchup of ketchup_grab_01: object_name must be 'ketchup'")
        if self.bottle_id is not None and self.bottles is None:
            raise ValueError("bottle_id needs a bottle set (bottles)")
        splits = ("train", "validation", "test")
        if self.bottle_split not in splits or any(name not in splits for name in (self.bottle_split_seeds or {})):
            raise ValueError(f"bottle splits must be among {splits}")
        if any(len(seeds) != 2 or int(seeds[0]) > int(seeds[1]) for seeds in (self.bottle_split_seeds or {}).values()):
            raise ValueError("bottle_split_seeds maps a split to [first seed, last seed]")
        if self.demos is None:
            if (self.demo_id, self.segment, self.hand_source, self.hand_sources, self.demo_split_seeds) != (None,) * 5:
                raise ValueError("demo_id, segment, hand_source(s) and demo_split_seeds need a demo set (demos)")
        else:
            if self.object_name != "ketchup":
                raise ValueError("a demo set is recordings of the ketchup bottle: object_name must be 'ketchup'")
            if len(self.active_sides) != 1:
                raise ValueError("a demo set trains one hand's segments: active_sides must name exactly one hand")
            if self.horizon_frame is not None or self.random_start_probability > 0:
                raise ValueError("demo segments are whole episodes: no horizon or random starts")
            if self.start_states is not None and (self.demo_id is None or self.segment is None):
                # A clip's chain (simulation.demos chain_windows): each skill continues the previous
                # skill's end states in its own window.
                raise ValueError("a state bank with a demo set needs one recording and segment (demo_id, segment)")
            if self.segment is not None and self.demo_id is None:
                raise ValueError("segment needs demo_id (segments are numbered per recording)")
            if not self.segment_kinds or any(kind not in SEGMENT_KINDS for kind in self.segment_kinds):
                raise ValueError(f"segment_kinds must be among {SEGMENT_KINDS}")
            weights = self.hand_sources or {}
            if any(name not in HAND_SOURCES for name in weights) or any(float(w) < 0 for w in weights.values()) or (
                weights and sum(float(w) for w in weights.values()) <= 0
            ):
                raise ValueError(f"hand_sources maps some of {HAND_SOURCES} to nonnegative weights (not all 0)")
            if self.hand_source is not None and self.hand_source not in HAND_SOURCES:
                raise ValueError(f"hand_source must be one of {HAND_SOURCES}")
            if self.demo_split not in splits or any(name not in splits for name in (self.demo_split_seeds or {})):
                raise ValueError(f"demo splits must be among {splits}")
            if any(len(seeds) != 2 or int(seeds[0]) > int(seeds[1]) for seeds in (self.demo_split_seeds or {}).values()):
                raise ValueError("demo_split_seeds maps a split to [first seed, last seed]")


def evaluation_config(config: ArcticSequenceConfig) -> ArcticSequenceConfig:
    """The full sequence from the start (no curriculum)."""
    return replace(config, horizon_frame=None, random_start_probability=0.0)


class ArcticSequenceEnv(gym.Env):
    """Both hands' residuals over a whole retargeted ARCTIC sequence, judged against the recorded object."""

    metadata = {"render_modes": []}

    def __init__(self, config: ArcticSequenceConfig = ArcticSequenceConfig(), *, scene: ArcticGrabScene | None = None) -> None:
        """``scene``: share another environment's scene (same object, retargeting, grip, finger torque and
        ghost; only one of them steps at a time), as the skills of a chain do (``rl/chain.py``)."""
        super().__init__()
        self.config = config
        module = object_module(config.object_name)
        # A demo set (simulation/demos.py): every episode one segment of one person's recording.
        self._demos = load_demo_set(config.demos) if config.demos else None
        self._demo: tuple[str, int, str] | None = None  # (recording, segment, hand source) of the episode
        sequence_overrides: dict[str, Any] = {}
        if self._demos is not None:
            demo_id, index, source = self._initial_demo()
            demo = self._demos[demo_id]
            reference = demo_reference(demo)
            paths = demo.sources[source]
            retarget_dir = resolve_project_path(paths.retarget_dir)
            sequence_overrides = {
                "sequence_path": resolve_project_path(paths.sequence_path), "keypoint_array": paths.keypoint_array,
            }
            start_frame, end_frame = demo.segments[index].start, demo.segments[index].end
            if config.segment is not None and (config.start_frame, config.end_frame) not in ((None, None), (start_frame, end_frame)):
                raise ValueError(
                    f"start_frame/end_frame {config.start_frame}-{config.end_frame} are not segment {index}'s "
                    f"frames {start_frame}-{end_frame} in {demo_id}"
                )
            self._demo = (demo_id, index, source)
        else:
            reference = build_reference(config.object_name)
            retarget_dir = Path(config.retarget_dir) if config.retarget_dir else module.RETARGET_DIR
            start_frame = (
                max(0, reference.first_contact - config.lead_frames) if config.start_frame is None else config.start_frame
            )
            end_frame = reference.frame_count - 1 if config.end_frame is None else config.end_frame
        self.reference = reference
        grab = grab_config(
            config.object_name,
            object_config=reference.object_config,
            rest_pose=reference.poses[0],  # standing on the block; the block goes under it
            start_frame=start_frame,
            grip=config.grip,
            sides=SIDES,
            ghost=config.ghost,
            **sequence_overrides,
            **({"torque_limit": config.finger_torque_limit} if config.finger_torque_limit is not None else {}),
        )
        self._owns_scene = scene is None
        self.scene = ArcticGrabScene(retarget_dir, grab) if scene is None else scene
        if self._demos is not None and scene is None:
            self.scene.sequence_key = (self._demo[0], self._demo[2])
            self.scene.object_demo = self._demo[0]
        self.steps_per_frame = int(round(1.0 / (grab.fps * grab.timestep)))
        self.frame_time = 1.0 / grab.fps
        if self.scene.bottle_id is not None:
            raise ValueError("build environments on a shared scene before it switches to another bottle")
        # The person's own bottle's centre of mass (object frame), for the playback rates.
        self._person_local_com = self.scene.model.body_ipos[self.scene.object_body].copy()
        # The person's recorded object; with a bottle set, self.reference is its motion carried over to
        # the bottle the scene holds (_derive_object), with the same labels.
        self.person_reference = reference
        self._bottles = load_bottle_set(config.bottles) if config.bottles else None
        self._bottle_rest: dict[str, np.ndarray] = {}
        self._demo_bottle_rest: dict[tuple[str, str], np.ndarray] = {}
        # Per active hand: 16 finger residuals, the hand shift, the squeeze.
        self.per_hand = 16 + (3 if config.hand_offset_scale > 0 else 0) + (1 if config.grip_scale > 0 else 0)
        self.action_size = len(config.active_sides) * self.per_hand
        self.flexion = np.zeros(16)
        self.flexion[list(FLEXION_COMMAND_INDICES)] = 1.0
        # Slowed playback steps the scene's clock (exactly ``rate`` recorded frames per step); without
        # it the episode counts one frame per step, as before.
        self.clocked = config.playback_max_speed is not None
        self._set_window(start_frame, end_frame)
        self._bank: dict[str, Any] | None = None
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.action_size,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self._observation_size(),), dtype=np.float32)
        self.start_frames = self._valid_starts() if self._demos is None else []
        self._episode_conditions: dict[str, float | None] = {}

    def _set_window(self, start_frame: int, end_frame: int) -> None:
        """The episode window of the person's recording (``person_reference``) and everything that depends
        on it: the object the scene holds (``_derive_object``), carries, playback rates, the horizon."""
        config = self.config
        reference = self.person_reference
        self.start_frame = int(start_frame)
        self.end_frame = min(int(end_frame), self.scene.frame_count - 1)
        if not self.start_frame < self.end_frame:
            raise ValueError("start_frame must be before end_frame")
        self._derive_object()
        self.carrying = reference.carrying()
        self.reference_rise = reference.lowest - reference.support_top
        # Carries that end in the window (a window may start mid-carry; the full sequence starts before all).
        self.segments = [segment for segment in reference.carry_segments if segment[1] >= self.start_frame]
        self.first_carry = self.segments[0][0] if self.segments else self.end_frame + 1
        self.q_ref = self.scene.q_ref
        self.rates = (
            None
            if config.playback_max_speed is None
            else playback_rates(
                reference, reference.centre_of_mass(self._person_local_com), self.scene.config.fps,
                config.playback_max_speed, config.playback_max_turn_deg, config.playback_min_rate,
            )
        )
        # Runs of carrying / resting frames: displacement following measures from each one's start.
        self.run_ids = np.concatenate([[0], np.cumsum(np.diff(self.carrying.astype(int)) != 0)])
        self.horizon = self.end_frame
        # act_from_grasp: the first frame the policy's actions take effect.
        self.act_frame = self.start_frame
        if config.act_from_grasp is not None:
            held = np.zeros(self.end_frame - self.start_frame + 1, dtype=bool)
            for side in config.active_sides:
                held |= np.asarray(reference.held[side][self.start_frame : self.end_frame + 1], dtype=bool)
            if held.any():
                self.act_frame = max(self.start_frame, self.start_frame + int(np.argmax(held)) - config.act_from_grasp)
        self.set_horizon(config.horizon_frame)

    # --- demonstrations ------------------------------------------------------------------
    @staticmethod
    def _split_for_seed(seed: int | None, mapping: dict[str, list[int]] | None, default: str) -> str:
        if seed is not None:
            for name, (first, last) in (mapping or {}).items():
                if int(first) <= int(seed) <= int(last):
                    return name
        return default

    def _demo_choices(self, split: str, demo_id: str | None = None, source: str | None = None) -> list[tuple[str, int]]:
        """(recording, segment) pairs of the policy's hand and segment kinds (usable with ``source``)."""
        side = self.config.active_sides[0]
        ids = [demo_id] if demo_id is not None else demo_ids(self._demos, split)
        return [
            (name, index) for name in ids
            for index, _ in self._demos[name].side_segments(side, tuple(self.config.segment_kinds), source)
        ]

    def _initial_demo(self) -> tuple[str, int, str]:
        """The recording the scene is built with: the configured one, else the split's first."""
        config = self.config
        if config.demo_id is not None and config.demo_id not in self._demos:
            raise ValueError(f"unknown recording {config.demo_id!r} (demo set: {config.demos})")
        source = config.hand_source or "exact"
        choices = self._demo_choices(config.demo_split, config.demo_id, source)
        if config.segment is not None:
            choices = [choice for choice in choices if choice[1] == int(config.segment)]
        if not choices:
            raise ValueError(
                f"the demo set {config.demos} has no {config.active_sides[0]} segment of kinds {tuple(config.segment_kinds)} "
                f"in {config.demo_id or 'split ' + config.demo_split} usable with the {source} hands"
            )
        return choices[0][0], choices[0][1], source

    def _draw_demo(self, seed: int | None, options: dict[str, Any]) -> tuple[str, int, str]:
        """The episode's recording, segment and hand source: from ``options``, the config, else drawn
        (seeded) from the seed's split."""
        config = self.config
        demo_id = options.get("demo") or config.demo_id
        segment = options.get("segment", config.segment)
        source = options.get("hand_source") or config.hand_source
        if demo_id is not None and segment is not None:
            index = int(segment)
        else:
            split = self._split_for_seed(seed, config.demo_split_seeds, config.demo_split)
            choices = self._demo_choices(split, demo_id, source)
            if not choices:
                raise ValueError(f"no {config.active_sides[0]} segment to draw in split {split} ({config.demos})")
            demo_id, index = choices[int(self.np_random.integers(len(choices)))]
        if source is None:
            demo, weights = self._demos[demo_id], dict(config.hand_sources or {"exact": 1.0})
            names = [
                name for name in HAND_SOURCES
                if float(weights.get(name, 0.0)) > 0 and name in demo.sources
                and (name != "estimated" or demo.segments[index].estimated)
            ]
            if len(names) > 1:
                probabilities = np.asarray([float(weights[name]) for name in names])
                source = names[int(self.np_random.choice(len(names), p=probabilities / probabilities.sum()))]
            else:
                source = names[0] if names else "exact"
        return str(demo_id), int(index), str(source)

    def _apply_demo(self, demo_id: str, index: int, source: str, bottle: str | None) -> None:
        """Make the scene play ``demo_id``'s ``source`` hands with ``bottle`` (None or the ketchup: the
        person's own) at that recording's rest pose, and this environment's window its segment ``index``."""
        if demo_id not in self._demos:
            raise ValueError(f"unknown recording {demo_id!r} (demo set: {self.config.demos})")
        demo = self._demos[demo_id]
        if not 0 <= index < len(demo.segments):
            raise ValueError(f"{demo_id} has no segment {index}")
        segment = demo.segments[index]
        if segment.side not in self.config.active_sides:
            raise ValueError(f"segment {index} of {demo_id} is the {segment.side} hand's; this policy drives {self.config.active_sides}")
        if source not in demo.sources:
            raise ValueError(f"{demo_id} has no {source} hands")
        scene = self.scene
        if scene.sequence_key != (demo_id, source):
            paths = demo.sources[source]
            scene.set_sequence(
                resolve_project_path(paths.retarget_dir), resolve_project_path(paths.sequence_path), paths.keypoint_array,
                key=(demo_id, source),
            )
        reference = demo_reference(demo)
        bottle_id = None if bottle in (None, KETCHUP_ID) else bottle
        if (scene.object_demo, scene.bottle_id) != (demo_id, bottle_id):
            if bottle_id is None:
                object_config, rest = reference.object_config, reference.poses[0]
            else:
                if self._bottles is None or bottle_id not in self._bottles:
                    raise ValueError(f"unknown bottle {bottle_id!r} (bottle set: {self.config.bottles})")
                object_config = bottle_object_config(self._bottles[bottle_id], reference.object_config)
                if (demo_id, bottle_id) not in self._demo_bottle_rest:
                    self._demo_bottle_rest[(demo_id, bottle_id)] = bottle_rest_pose(
                        object_config, reference.poses[0], reference.object_config
                    )
                rest = self._demo_bottle_rest[(demo_id, bottle_id)]
            scene.set_object(object_config, rest, bottle_id=bottle_id, demo_id=demo_id)
        self.person_reference = reference
        self._demo = (demo_id, int(index), source)
        self._set_window(segment.start, segment.end)

    # --- curriculum ------------------------------------------------------------------
    def set_horizon(self, frame: int | None) -> int:
        """End later episodes at ``frame`` (None = the end of the sequence)."""
        frame = self.end_frame if frame is None else int(frame)
        self.horizon = int(np.clip(frame, self.start_frame + 1, self.end_frame))
        return self.horizon

    def _valid_starts(self) -> list[int]:
        """Untouched-rest frames where the robot hands, at their replayed pose, do not press into the object."""
        valid = []
        for frame in self.reference.start_candidates(self.start_frame):
            if frame == self.start_frame:
                continue
            self.scene.reset(start_frame=frame, object_pose=self.reference.poses[frame])
            depth = min(
                (float(self.scene.data.contact[i].dist) for i in range(self.scene.data.ncon) if self._hand_object(i)),
                default=0.0,
            )
            if depth > -0.002:
                valid.append(frame)
        return valid

    def _hand_object(self, index: int) -> bool:
        contact = self.scene.data.contact[index]
        geoms = (int(contact.geom1), int(contact.geom2))
        bodies = self.scene.object_bodies
        on_object = [int(self.scene.model.geom_bodyid[geom]) in bodies for geom in geoms]
        other = geoms[1] if on_object[0] else geoms[0]
        return any(on_object) and other in self.scene.geom_side

    # --- bottles -------------------------------------------------------------------------
    def _derive_object(self) -> None:
        """What depends on the object the scene holds: the person's motion carried over to it, its centre
        of mass and long axis, the block top, its shape descriptor."""
        scene = self.scene
        if scene.bottle_id is None:
            self.reference = self.person_reference
        else:
            self.reference = self.person_reference.for_object(scene.object, scene.config.rest_pose)
        self.local_com = scene.model.body_ipos[scene.object_body].copy()
        self.reference_com = self.reference.centre_of_mass(self.local_com)
        body = scene.object_body
        inertial = np.zeros(9)
        mujoco.mju_quat2Mat(inertial, scene.model.body_iquat[body])
        self.object_axis = inertial.reshape(3, 3)[:, int(np.argmin(scene.model.body_inertia[body]))]
        self.support_top = scene.pedestal_top
        self.shape = config_descriptor(scene.object) if self.config.observe_shape else None
        self._object_version = scene.object_version

    def _draw_bottle(self, seed: int | None) -> str:
        """The episode's bottle: from the split of ``seed`` (``bottle_split_seeds``), else ``bottle_split``."""
        split = self.config.bottle_split
        if seed is not None:
            for name, (first, last) in (self.config.bottle_split_seeds or {}).items():
                if int(first) <= int(seed) <= int(last):
                    split = name
        ids = bottle_ids(self._bottles, split)
        return ids[int(self.np_random.integers(len(ids)))]

    def _apply_bottle(self, bottle_id: str | None) -> None:
        """Make the scene hold ``bottle_id`` (None or the ketchup: the configured object) and this
        environment's per-object values match it (another environment may have switched a shared scene)."""
        if bottle_id == KETCHUP_ID:
            bottle_id = None  # the person's own bottle, as configured
        if bottle_id != self.scene.bottle_id:
            if bottle_id is None:
                self.scene.set_object(None)
            else:
                if self._bottles is None or bottle_id not in self._bottles:
                    raise ValueError(f"unknown bottle {bottle_id!r} (bottle set: {self.config.bottles})")
                base = self.person_reference.object_config
                config = bottle_object_config(self._bottles[bottle_id], base)
                if bottle_id not in self._bottle_rest:
                    self._bottle_rest[bottle_id] = bottle_rest_pose(config, self.person_reference.poses[0], base)
                self.scene.set_object(config, self._bottle_rest[bottle_id], bottle_id=bottle_id)
        if self._object_version != self.scene.object_version:
            self._derive_object()
            if self.config.random_start_probability > 0:
                self.start_frames = self._valid_starts()

    # --- gymnasium -----------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """``options``: ``state`` (a ``get_state`` snapshot to continue from) or ``start_frame``;
        ``bottle``; with a demo set ``demo``, ``segment`` and ``hand_source`` (with ``state``:
        ``segment`` continues the snapshot's recording in another of its segments).
        With ``config.start_states`` the episode starts from the bank: its state for ``seed``
        if it has one (validation and test episodes), otherwise a random training state."""
        super().reset(seed=seed)
        config = self.config
        rng = self.np_random
        options = options or {}
        state = options.get("state")
        if state is None and config.start_states is not None and options.get("start_frame") is None:
            state = self._bank_state(seed)
        if state is not None:
            return self._reset_from_state(state, options)
        conditions: dict[str, Any] = {"mass": None, "friction": None, "dx": 0.0, "dy": 0.0, "dyaw": 0.0}
        bottle = None
        if self._bottles is not None:
            bottle = options.get("bottle") or config.bottle_id or self._draw_bottle(seed)
            conditions["bottle"] = bottle
            conditions["bottle_family"] = self._bottles[bottle].family
        if self._demos is not None:
            demo_id, index, source = self._draw_demo(seed, options)
            demo = self._demos[demo_id]
            conditions.update(
                demo=demo_id, subject=demo.subject, segment=index, segment_kind=demo.segments[index].kind, hand_source=source,
            )
            self._apply_demo(demo_id, index, source, bottle)
        else:
            self._apply_bottle(bottle)
        if config.mass_range is not None:
            conditions["mass"] = float(rng.uniform(*config.mass_range))
        if config.friction_range is not None:
            conditions["friction"] = float(rng.uniform(*config.friction_range))
        if config.position_noise > 0:
            conditions["dx"], conditions["dy"] = (float(v) for v in rng.uniform(-1, 1, size=2) * config.position_noise)
        if config.yaw_noise_deg > 0:
            conditions["dyaw"] = float(np.radians(rng.uniform(-1, 1) * config.yaw_noise_deg))
        start = self.start_frame
        if options.get("start_frame") is not None:
            start = int(options["start_frame"])
        elif config.random_start_probability > 0 and rng.uniform() < config.random_start_probability:
            later = [frame for frame in self.start_frames if frame < self.horizon - 20]
            if later:
                start = int(later[rng.integers(len(later))])
        conditions["start_frame"] = start
        self._episode_conditions = conditions
        self.scene.set_object_physics(mass=conditions["mass"], friction=conditions["friction"])
        self.scene.reset(
            object_offset=(conditions["dx"], conditions["dy"], conditions["dyaw"]),
            start_frame=start,
            object_pose=self.reference.poses[start],
        )
        self.episode_start = start
        self.frame = start
        self.scene.set_ghost_pose(self.reference.poses[start])
        self.finger_residual = {side: np.zeros(16) for side in SIDES}
        self.hand_offset = {side: np.zeros(3) for side in SIDES}
        self.grip = {side: 0.0 for side in SIDES}  # rad added to every flexion joint (grip_scale)
        self.action = np.zeros(self.action_size)
        self.grip_reference: dict[str, np.ndarray | None] = {side: None for side in SIDES}
        self.grip_absent = {side: 0 for side in SIDES}
        # Allowed offset from the recorded bottle: the sampled start error, then what grips explain.
        self.compensation = self.scene.object_pose()[:3, 3] - self.reference_com[min(start, self.reference.frame_count - 1)]
        self.grip_base = {side: self.compensation.copy() for side in SIDES}
        self.on_block_frames = 0
        self.previous_relative = {side: self._relative_pose(side) for side in SIDES}
        self.slip_velocity = {side: np.zeros(3) for side in SIDES}  # m/s of the object in each hand frame
        self.segment_run = -1
        self._enter_segment()
        return self._begin_episode()

    def _reset_from_state(self, state: dict[str, Any], options: dict[str, Any] | None = None):
        """Continue from a ``get_state`` snapshot (possibly of another window's environment) as a new episode."""
        conditions = dict(state["conditions"])
        if self._demos is not None:
            if state.get("demo") is None:
                raise ValueError("this snapshot has no recording of the demo set")
            demo_id, index, source = state["demo"]
            if self.config.demo_id is not None and demo_id != self.config.demo_id:
                raise ValueError(f"this snapshot plays {demo_id}, this environment {self.config.demo_id}")
            # A chain's next skill continues the snapshot in its own window (config.segment).
            index = int((options or {}).get("segment", index if self.config.segment is None else self.config.segment))
            self._apply_demo(str(demo_id), index, str(source), state.get("bottle"))
            conditions.update(segment=index, segment_kind=self._demos[demo_id].segments[index].kind)
        else:
            self._apply_bottle(state.get("bottle"))
        self.scene.set_object_physics(mass=conditions["mass"], friction=conditions["friction"])
        self.scene.set_state(state["scene"])
        self.frame = int(state["frame"])
        self.episode_start = self.frame
        conditions["start_frame"] = self.frame
        self._episode_conditions = conditions
        self.scene.set_ghost_pose(self._reference_pose(self._clock()))
        arrays = lambda values: {side: (None if v is None else np.array(v, dtype=np.float64)) for side, v in values.items()}
        self.finger_residual = arrays(state["finger_residual"])
        self.hand_offset = arrays(state["hand_offset"])
        self.grip = {side: float(value) for side, value in state["grip"].items()}
        # The last action (for the action-change penalty) if this environment drives the same hands.
        same = tuple(state.get("active_sides", ())) == self.config.active_sides and len(state["action"]) == self.action_size
        self.action = np.array(state["action"], dtype=np.float64) if same else np.zeros(self.action_size)
        self.grip_reference = arrays(state["grip_reference"])
        self.grip_absent = dict(state["grip_absent"])
        self.compensation = np.array(state["compensation"], dtype=np.float64)
        self.grip_base = arrays(state["grip_base"])
        self.on_block_frames = state["on_block_frames"]
        self.previous_relative = arrays(state["previous_relative"])
        self.slip_velocity = arrays(state["slip_velocity"])
        self.segment_run = int(state["segment_run"])
        self.segment_base = {key: np.array(value, dtype=np.float64) for key, value in state["segment_base"].items()}
        return self._begin_episode()

    def get_state(self) -> dict[str, Any]:
        """Everything to continue this episode exactly, in this or another window's environment of the
        same scene (``reset(options={"state": ...})``). Exact with ``forward_each_frame``."""
        arrays = lambda values: {side: (None if v is None else np.array(v, copy=True)) for side, v in values.items()}
        return {
            "scene": self.scene.get_state(),
            "bottle": self.scene.bottle_id,  # None: the configured object
            "demo": self._demo,  # (recording, segment, hand source) with a demo set, else None
            "conditions": dict(self._episode_conditions),
            "frame": int(self.frame),
            "finger_residual": arrays(self.finger_residual),
            "hand_offset": arrays(self.hand_offset),
            "grip": dict(self.grip),
            "action": self.action.copy(),
            "active_sides": tuple(self.config.active_sides),
            "grip_reference": arrays(self.grip_reference),
            "grip_absent": dict(self.grip_absent),
            "compensation": self.compensation.copy(),
            "grip_base": arrays(self.grip_base),
            "on_block_frames": self.on_block_frames,
            "previous_relative": arrays(self.previous_relative),
            "slip_velocity": arrays(self.slip_velocity),
            "segment_run": int(self.segment_run),
            "segment_base": {key: value.copy() for key, value in self.segment_base.items()},
        }

    def _bank_state(self, seed: int | None) -> dict[str, Any]:
        if self._bank is None:
            with open(self.config.start_states, "rb") as handle:
                self._bank = pickle.load(handle)
        by_seed = self._bank.get("by_seed", {})
        if seed is not None and int(seed) in by_seed:
            return by_seed[int(seed)]
        train = self._bank.get("train", [])
        if not train:
            raise ValueError(f"state bank {self.config.start_states} has no training states (and none for seed {seed})")
        return train[int(self.np_random.integers(len(train)))]

    def _begin_episode(self):
        self.lost = False
        self.lost_frame = -1
        self._final_following = False
        self.metrics = {
            "steps": 0,
            "tracked_frames": 0,
            "following_frames": 0,
            "position_error_sum_cm": 0.0,
            "max_position_error_cm": 0.0,
            "max_rotation_error_deg": 0.0,
            "carry_frames": 0,
            "held_frames": 0,
            "max_in_hand_rotation_deg": 0.0,
            "slip_speed_sum": 0.0,
            "fingers_in_contact_sum": 0.0,
            "grip_force_sum": 0.0,
            "residual_abs_sum": 0.0,
            "hand_offset_sum_cm": 0.0,
            "segments_completed": 0,
            "rate_sum": 0.0,
        }
        # Per carry entered: peak rise of the robot's and of the person's bottle (m), see episode_metrics.
        self.carry_rise: dict[int, list[float]] = {}
        error = self._tracking_error()
        return self._observation(error), {"conditions": dict(self._episode_conditions)}

    def _clock(self) -> float:
        """The recorded frame the hands are at (fractional with slowed playback)."""
        return self.scene.clock if self.clocked else float(self.frame)

    def _rate(self) -> float:
        """Recorded frames the next step advances."""
        if self.rates is None:
            return 1.0
        return float(self.rates[min(self.frame, len(self.rates) - 1)])

    def _reference_at(self, clock: float) -> tuple[np.ndarray, np.ndarray]:
        """The person's bottle at a (fractional) recorded frame: centre of mass and rotation matrix."""
        last = self.reference.frame_count - 1
        clock = min(max(float(clock), 0.0), float(last))
        first = min(int(np.floor(clock + 1e-9)), last)
        fraction = clock - first
        if fraction <= 1e-9 or first == last:
            return self.reference_com[first], self.reference.poses[first, :3, :3]
        rotations = Rotation.from_matrix(self.reference.poses[[first, first + 1], :3, :3])
        turn = (rotations[0].inv() * rotations[1]).as_rotvec()
        rotation = (rotations[0] * Rotation.from_rotvec(fraction * turn)).as_matrix()
        return (1.0 - fraction) * self.reference_com[first] + fraction * self.reference_com[first + 1], rotation

    def _reference_pose(self, clock: float) -> np.ndarray:
        """4x4 recorded pose of the object's frame at a (fractional) frame, for the ghost."""
        com, rotation = self._reference_at(clock)
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = com - rotation @ self.local_com
        return pose

    def _enter_segment(self) -> None:
        """At the start of each carry or rest: where the robot's and the person's bottle are
        (displacement following measures from here)."""
        run = int(self.run_ids[min(self.frame, len(self.run_ids) - 1)])
        if run == self.segment_run:
            return
        self.segment_run = run
        pose = self.scene.object_pose()
        com, rotation = self._reference_at(self._clock())
        self.segment_base = {
            "robot_com": pose[:3, 3].copy(),
            "robot_rotation": pose[:3, :3].copy(),
            "person_com": np.array(com, dtype=np.float64),
            "person_rotation": np.array(rotation, dtype=np.float64),
        }

    def _update_anchors(self) -> None:
        """Object-relative replay (``anchor_hands``): before the person's grasp with a hand, that hand's
        trajectory moves to the robot's bottle; it stays put while the hand grips (or until it is idle)."""
        held = self.reference.held
        last = self.reference.frame_count - 1
        frame = min(self.frame, last)
        com, _ = self._reference_at(self._clock())
        target = self.scene.object_pose()[:3, 3] - com
        for side in SIDES:
            if self.grip_reference[side] is not None:
                continue
            anchor = self.scene.hand_anchor[side]
            if held[side][frame : min(frame + ANCHOR_LEAD, last) + 1].any():
                step, limit = target - anchor, ANCHOR_SPEED
            elif not held[side][max(frame - ANCHOR_IDLE, 0) : min(frame + ANCHOR_IDLE, last) + 1].any():
                step, limit = -anchor, ANCHOR_DECAY
            else:
                continue
            distance = float(np.linalg.norm(step))
            if distance > limit:
                step = step * (limit / distance)
            if distance > 0:
                self.scene.set_hand_anchor(side, anchor + step)

    def step(self, action: np.ndarray):
        config = self.config
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(self.action_size), -1.0, 1.0)
        if self.frame < self.act_frame:
            action = np.zeros(self.action_size)  # the person's approach, replayed (act_from_grasp)
        previous_action = self.action
        self.action = action
        smoothing = config.residual_smoothing
        per_hand = self.per_hand
        for side in SIDES:
            if side in config.active_sides:
                index = config.active_sides.index(side)
                values = action[index * per_hand : (index + 1) * per_hand]
            else:
                values = np.zeros(per_hand)  # replayed
            self.finger_residual[side] = (
                smoothing * self.finger_residual[side] + (1.0 - smoothing) * config.residual_scale * values[:16]
            )
            command = self.finger_residual[side]
            if config.grip_scale > 0:
                level = (float(values[-1]) - config.grip_deadzone) / (1.0 - config.grip_deadzone)
                squeeze = config.grip_scale * max(level, 0.0)
                self.grip[side] = smoothing * self.grip[side] + (1.0 - smoothing) * squeeze
                command = command + self.grip[side] * self.flexion
            self.scene.set_command_offset(side, command)
            if config.hand_offset_scale > 0:
                self.hand_offset[side] = (
                    smoothing * self.hand_offset[side] + (1.0 - smoothing) * config.hand_offset_scale * values[16:19]
                )
                self.scene.set_hand_offset(side, self.hand_offset[side])
        if config.anchor_hands:
            self._update_anchors()
        rate = self._rate()
        previous_frame = self.frame
        if self.clocked:
            # Exactly ``rate`` recorded frames over this step's substeps.
            self.scene.rate = rate * self.frame_time / (self.steps_per_frame * self.scene.config.timestep)
        for _ in range(self.steps_per_frame):
            self.scene.step()
        if config.forward_each_frame:
            self.scene.refresh()
        if self.clocked:
            self.frame = int(np.floor(self.scene.clock + 1e-9))
        else:
            self.frame += 1
        frame = self.frame
        entered = frame != previous_frame
        if self.clocked:
            self.scene.set_ghost_pose(self._reference_pose(self._clock()))
        else:
            self.scene.set_ghost_pose(self.reference.poses[min(frame, self.reference.frame_count - 1)])
        self._enter_segment()

        forces = {side: self.scene.finger_forces(side) for side in SIDES}
        relative = {side: self._relative_pose(side) for side in SIDES}
        self.slip_velocity = {
            side: (relative[side][:3, 3] - self.previous_relative[side][:3, 3]) * self.scene.config.fps for side in SIDES
        }
        slip = {side: float(np.linalg.norm(self.slip_velocity[side])) for side in SIDES}
        self.previous_relative = relative
        in_hand_drift = self._update_grips(forces, relative)
        position_error, rotation_error, _, _ = error = self._tracking_error()
        following = position_error <= config.follow_position
        reference_frame = min(frame, self.reference.frame_count - 1)
        _, on_block = self.scene.contact_counts()
        lifted = self.reference_rise[reference_frame] >= config.left_behind_rise
        # Counted in recorded frames (``rate`` per step; 1 without slowed playback).
        self.on_block_frames = self.on_block_frames + rate if (lifted and on_block) else 0
        fell = self.scene.object_pose()[2, 3] < self.support_top
        self.lost = bool(
            position_error > config.lost_position
            or rotation_error > np.radians(config.lost_rotation_deg)
            or fell
            or self.on_block_frames >= config.left_behind_frames
        )
        carrying = bool(self.carrying[reference_frame])
        held = bool(
            carrying
            and following
            and any(
                distance <= config.max_drift and angle <= np.radians(config.max_rotation_drift_deg)
                for distance, angle in in_hand_drift.values()
            )
        )

        weights = config.rewards
        tracked = frame >= self.reference.first_contact
        milestone = entered and any(last == frame for _, last in self.segments) and following and not self.lost
        contact = 0.0
        if frame < self.first_carry:
            contact = max(
                float(forces[side][0] > CONTACT_FORCE) * min(1.0, float((forces[side][1:5] > CONTACT_FORCE).sum()) / 2.0)
                for side in SIDES
            )
        # Per-frame terms count per recorded frame: a slowed step earns (or loses) ``rate`` of a frame's worth.
        terms = {
            "follow": rate * weights.follow * float(following and tracked),
            "held": rate * weights.held * float(held),
            "position_error": -rate * weights.position_error * min(position_error, config.lost_position) * 100.0,
            "rotation_error": -rate * weights.rotation_error * min(rotation_error, np.radians(config.lost_rotation_deg)),
            "milestone": weights.milestone * float(milestone),
            "contact": rate * weights.contact * contact,
            "action": -weights.action * float(np.mean(action**2)),
            "action_change": -weights.action_change * float(np.mean((action - previous_action) ** 2)),
            "success": 0.0,
            "lost": 0.0,
        }
        if weights.tracking:
            closeness = max(0.0, 1.0 - position_error / config.lost_position) * max(
                0.0, 1.0 - rotation_error / np.radians(config.lost_rotation_deg)
            )
            terms["tracking"] = rate * weights.tracking * closeness * float(tracked)
        if weights.in_hand:
            firmness = 0.0
            if carrying and following:
                firmness = max((self._firmness(distance, angle) for distance, angle in in_hand_drift.values()), default=0.0)
            terms["in_hand"] = rate * weights.in_hand * firmness
        if weights.put_down:
            terms["put_down"] = rate * weights.put_down * self._standing(frame, bool(following), bool(on_block))

        metrics = self.metrics
        metrics["steps"] += 1
        metrics["rate_sum"] += rate
        metrics["residual_abs_sum"] += float(np.mean([np.abs(self.finger_residual[side]).mean() for side in SIDES]))
        metrics["hand_offset_sum_cm"] += float(np.mean([np.linalg.norm(self.hand_offset[side]) for side in SIDES])) * 100
        metrics["segments_completed"] += int(milestone)
        for index, (first, last) in enumerate(self.segments):
            if first <= frame <= last:
                # Rise of the centre of mass above where the person's bottle stood when the carry began.
                rest = self.reference_com[first][2]
                peaks = self.carry_rise.setdefault(index, [0.0, 0.0])
                peaks[0] = max(peaks[0], float(self.scene.object_pose()[2, 3] - rest))
                peaks[1] = max(peaks[1], float(self.reference_com[reference_frame][2] - rest))
        if tracked:
            metrics["tracked_frames"] += 1
            metrics["following_frames"] += int(following)
            metrics["position_error_sum_cm"] += position_error * 100.0
            metrics["max_position_error_cm"] = max(metrics["max_position_error_cm"], position_error * 100.0)
            metrics["max_rotation_error_deg"] = max(metrics["max_rotation_error_deg"], float(np.degrees(rotation_error)))
        if carrying:
            metrics["carry_frames"] += 1
            metrics["held_frames"] += int(held)
            gripping = [side for side in SIDES if in_hand_drift.get(side) is not None]
            if gripping:
                metrics["max_in_hand_rotation_deg"] = max(
                    metrics["max_in_hand_rotation_deg"],
                    float(np.degrees(min(in_hand_drift[side][1] for side in gripping))),
                )
                metrics["slip_speed_sum"] += min(slip[side] for side in gripping)
            metrics["fingers_in_contact_sum"] += float(sum((forces[side][:5] > CONTACT_FORCE).sum() for side in SIDES))
            metrics["grip_force_sum"] += float(sum(forces[side].sum() for side in SIDES))

        terminated = False
        if self.lost:
            self.lost_frame = frame
            terms["lost"] = -weights.lost
            terminated = True
        elif frame >= self.horizon:
            terminated = True
            if self._succeeded(following):
                terms["success"] = weights.success
        info: dict[str, Any] = {
            "reward_terms": terms,
            "frame": frame,
            "carrying": carrying,
            "held": held,
            "following": bool(following),
        }
        if terminated:
            self._final_following = bool(following)
            info["episode_metrics"] = self.episode_metrics()
        return self._observation(error), float(sum(terms.values())), terminated, False, info

    def close(self) -> None:
        if getattr(self, "scene", None) is not None:
            if getattr(self, "_owns_scene", True):
                self.scene.close()
            self.scene = None

    # --- task ----------------------------------------------------------------------------
    def _relative_pose(self, side: str) -> np.ndarray:
        """Object pose (centre of mass, body axes) in the hand's Dex5 base frame."""
        return np.linalg.inv(self.scene.hand_pose(side)) @ self.scene.object_pose()

    def _hand_shift(self, side: str) -> np.ndarray:
        """World displacement of the hand by its shift (as ArcticGrabScene._targets applies it)."""
        frame = int(np.clip(self.frame, 0, len(self.scene.hand_poses[side]) - 1))
        return self.scene.hand_poses[side][frame, :3, :3] @ self.hand_offset[side]

    def _tracking_error(self) -> tuple[float, float, np.ndarray, np.ndarray]:
        """Position error (m; allowing for a gripping hand's shift, see the module docstring)
        and rotation angle (rad), and both as vectors (world cm, rotation vector).

        With ``follow_mode: displacement``: how far the robot's bottle has moved and turned unlike
        the person's since the current carry or rest began (``_enter_segment``)."""
        if self.config.follow_mode == "displacement":
            pose = self.scene.object_pose()
            com, rotation = self._reference_at(self._clock())
            base = self.segment_base
            offset = (pose[:3, 3] - base["robot_com"]) - (com - base["person_com"])
            # World-frame turns since the segment began; their difference.
            robot_turn = pose[:3, :3] @ base["robot_rotation"].T
            person_turn = rotation @ base["person_rotation"].T
            turn = Rotation.from_matrix(person_turn.T @ robot_turn).as_rotvec()
            return float(np.linalg.norm(offset)), float(np.linalg.norm(turn)), offset * 100.0, turn
        frame = min(self.frame, self.reference.frame_count - 1)
        pose = self.scene.object_pose()
        raw = pose[:3, 3] - self.reference_com[frame]
        gripping = [side for side in SIDES if self.grip_reference[side] is not None]
        if gripping:
            self.compensation = min(
                (_closest_on_segment(raw, self.grip_base[side], self._hand_shift(side)) for side in gripping),
                key=lambda allowed: float(np.linalg.norm(raw - allowed)),
            )
        offset = raw - self.compensation
        difference = self.reference.poses[frame, :3, :3].T @ pose[:3, :3]
        rotation = Rotation.from_matrix(difference).as_rotvec()
        return float(np.linalg.norm(offset)), float(np.linalg.norm(rotation)), offset * 100.0, rotation

    def _update_grips(self, forces: dict[str, np.ndarray], relative: dict[str, np.ndarray]) -> dict[str, tuple]:
        """Start or end each hand's grip (with hysteresis); (drift m, angle rad) since each active grip began."""
        drift = {}
        for side in SIDES:
            total = float(forces[side].sum())
            if total > GRIP_FORCE:
                self.grip_absent[side] = 0
                if self.grip_reference[side] is None:
                    self.grip_reference[side] = relative[side]
                    self.grip_base[side] = self.compensation.copy()
            elif total < CONTACT_FORCE:
                self.grip_absent[side] += 1
                if self.grip_absent[side] >= GRIP_RELEASE_FRAMES:
                    self.grip_reference[side] = None
            reference = self.grip_reference[side]
            if reference is not None:
                drift[side] = (
                    float(np.linalg.norm(relative[side][:3, 3] - reference[:3, 3])),
                    _rotation_angle(reference[:3, :3].T @ relative[side][:3, :3]),
                )
        return drift

    def _firmness(self, distance: float, angle: float) -> float:
        """How still the bottle sits in a gripping hand (rewards.in_hand): 1 if it has not slid
        (``distance`` m) or turned (``angle`` rad) since the grip began, less the more it has."""
        drift_limit, turn_limit = self.config.max_drift, np.radians(self.config.max_rotation_drift_deg)
        if self.config.firmness == "exp":
            return float(np.exp(-distance / (2.0 * drift_limit) - angle / (2.0 * turn_limit)))
        return max(0.0, 1.0 - distance / drift_limit) * max(0.0, 1.0 - angle / turn_limit)

    def _standing(self, frame: int, following: bool, on_block: bool) -> float:
        """rewards.put_down per frame: once the person has put the bottle down after one of their carries
        in this episode, exp(-tilt / upright_tilt_deg) if the robot's bottle stands on the block and it
        follows; else 0."""
        resting = self.reference.resting[min(frame, self.reference.frame_count - 1)]
        after_carry = any(self.episode_start <= first and last < frame for first, last in self.segments)
        if not (following and on_block and resting and after_carry):
            return 0.0
        return float(np.exp(-self._tilt_deg() / self.config.upright_tilt_deg))

    def _tilt_deg(self) -> float:
        """The robot's bottle's long axis from vertical, degrees."""
        axis = self.scene.object_pose()[:3, :3] @ self.object_axis
        return float(np.degrees(np.arccos(min(1.0, abs(float(axis[2]))))))

    def _succeeded(self, following: bool) -> bool:
        """Not lost and following at the horizon. At the end of the sequence also put down upright and
        let go. With ``follow_mode: displacement`` (skill windows) an end where the person's bottle
        rests also needs the robot's upright on the block; an end in the air only following."""
        if self.lost or not following:
            return False
        last = self.reference.frame_count - 1
        final = self.horizon >= self.end_frame if self.config.follow_mode == "allowance" else self.horizon >= last
        counts, on_block = self.scene.contact_counts()
        upright = self._tilt_deg() <= self.config.upright_tilt_deg
        if final:
            return bool(on_block and upright and not any(counts.values()))  # put down upright and let go
        if self.config.follow_mode == "displacement" and self.reference.resting[min(self.horizon, last)]:
            return bool(on_block and upright)
        return True

    def episode_metrics(self) -> dict[str, object]:
        metrics = self.metrics
        tracked = max(metrics["tracked_frames"], 1)
        carry = max(metrics["carry_frames"], 1)
        steps = max(metrics["steps"], 1)
        span = max(self.horizon - self.episode_start, 1)
        last = self.lost_frame if self.lost else self.frame
        segments = [s for s in self.segments if self.episode_start <= s[0] and s[1] <= self.horizon]
        # How much of the person's lift the robot's bottle made (NaN before the person lifted 2 cm).
        rise = [simulated / recorded if recorded >= 0.02 else float("nan") for simulated, recorded in self.carry_rise.values()]
        return {
            "success": bool(self._succeeded(getattr(self, "_final_following", False))),
            "lost": bool(self.lost),
            "lost_frame": int(self.lost_frame),
            "start_frame": int(self.episode_start),
            "horizon": int(self.horizon),
            "full_sequence": bool(self.episode_start == self.start_frame and self.horizon == self.end_frame),
            "frames": int(metrics["steps"]),
            "survived_fraction": (last - self.episode_start) / span,
            "segments_completed": int(metrics["segments_completed"]),
            "segments_total": len(segments),
            "first_carry_rise_ratio": rise[0] if rise else float("nan"),
            "last_carry_rise_ratio": rise[-1] if rise else float("nan"),
            "following_fraction": metrics["following_frames"] / tracked,
            "mean_position_error_cm": metrics["position_error_sum_cm"] / tracked,
            "max_position_error_cm": metrics["max_position_error_cm"],
            "max_rotation_error_deg": metrics["max_rotation_error_deg"],
            "carry_frames": int(metrics["carry_frames"]),
            "held_fraction": metrics["held_frames"] / carry,
            "max_in_hand_rotation_deg": metrics["max_in_hand_rotation_deg"],
            "mean_slip_speed_cm_s": 100.0 * metrics["slip_speed_sum"] / carry,
            "mean_fingers_in_contact": metrics["fingers_in_contact_sum"] / carry,
            "mean_grip_force_n": metrics["grip_force_sum"] / carry,
            "mean_abs_finger_residual_rad": metrics["residual_abs_sum"] / steps,
            "mean_hand_offset_cm": metrics["hand_offset_sum_cm"] / steps,
            "end_frame": int(last),
            # Where the bottle is when the episode ends (why a carried bottle failed the put-down).
            "final_tilt_deg": self._tilt_deg(),
            "final_on_block": bool(self.scene.contact_counts()[1]),
            "mean_playback_rate": metrics["rate_sum"] / steps,
            **{f"condition_{key}": value for key, value in self._episode_conditions.items()},
        }

    # --- observation -------------------------------------------------------------------
    def _observation_size(self) -> int:
        per_hand = 16 * 4 + 3 + 6 + 9 + 3 + 3  # q, q_dot, q_ref, residual; shift; forces; pose; slip; gravity
        per_hand += 1 if self.config.grip_scale > 0 else 0  # squeeze
        reference = 3 * len(PREVIEW_FRAMES) + 6 + 3  # labels; displacement at +5, +10; rotation at +10
        shape = DESCRIPTOR_SIZE if self.config.observe_shape else 0
        return len(SIDES) * per_hand + 12 + reference + 1 + (1 if self.clocked else 0) + shape  # phase; playback rate

    def _observation(self, error: tuple[float, float, np.ndarray, np.ndarray]) -> np.ndarray:
        config = self.config
        last = self.reference.frame_count - 1
        frame = min(self.frame, last)
        parts = []
        for side in SIDES:
            q, q_dot = self.scene.command_positions(side)
            relative = self._relative_pose(side)
            slip = self.slip_velocity[side] if config.observe_slip else np.zeros(3)
            hand = self.scene.hand_pose(side)
            parts += [
                q,
                q_dot,
                self.q_ref[side][frame],
                self.finger_residual[side] / max(config.residual_scale, 1e-9),
                self.hand_offset[side] * 100.0,
                self.scene.finger_forces(side),
                relative[:3, 3] * 100.0,
                relative[:3, :2].T.reshape(6),
                slip * 100.0,
                hand[:3, :3].T @ np.array([0.0, 0.0, -1.0]),
            ]
            if config.grip_scale > 0:
                parts.append([self.grip[side] / config.grip_scale])
        velocity = self.scene.object_velocity()
        parts += [error[2], error[3], velocity[3:] * 100.0, velocity[:3]]
        reference = self.reference
        for ahead in PREVIEW_FRAMES:
            future = min(frame + ahead, last)
            parts.append(
                [float(reference.held["right"][future]), float(reference.held["left"][future]), float(reference.resting[future])]
            )
        for ahead in (5, 10):
            parts.append((self.reference_com[min(frame + ahead, last)] - self.reference_com[frame]) * 100.0)
        turn = reference.poses[frame, :3, :3].T @ reference.poses[min(frame + 10, last), :3, :3]
        parts.append(Rotation.from_matrix(turn).as_rotvec())
        parts.append([(self._clock() - self.start_frame) / max(self.end_frame - self.start_frame, 1)])
        if self.clocked:
            parts.append([self._rate()])
        if config.observe_shape:
            parts.append(self.shape / 10.0)  # decimetres
        return np.concatenate([np.asarray(part, dtype=np.float64).reshape(-1) for part in parts]).astype(np.float32)

    def interface_spec(self) -> dict[str, object]:
        return {
            "observation_size": self._observation_size(),
            "action_size": self.action_size,
            "config": asdict(self.config),
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "carry_segments": [list(segment) for segment in self.segments],
            "stage_ends": [end for end in self.reference.stage_ends() if end > self.start_frame],
            "start_frames": self.start_frames,
        }
