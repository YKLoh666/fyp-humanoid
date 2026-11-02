from __future__ import annotations

from dataclasses import dataclass

import numpy as np


FINGER_ORDER = ("thumb", "index", "middle", "ring", "little")


@dataclass(frozen=True)
class RawContactObservation:
    """One MuJoCo finger-object contact point with force-frame details."""

    contact_id: int
    finger: str
    geom1_id: int
    geom2_id: int
    geom1_name: str
    geom2_name: str
    finger_geom_id: int
    finger_geom_name: str
    object_geom_id: int
    object_geom_name: str
    position_world: np.ndarray
    position_object: np.ndarray
    normal_world: np.ndarray
    normal_object: np.ndarray
    force_contact_frame: np.ndarray
    force_world: np.ndarray
    force_object: np.ndarray
    normal_force: float
    tangential_force: float
    total_force: float
    friction_coefficient: float
    friction_ratio: float
    friction_margin: float
    penetration: float


@dataclass(frozen=True)
class FingerTactileObservation:
    """Force and location aggregates for one Dex5 digit."""

    finger: str
    contact: bool
    contact_count: int
    normal_force: float
    tangential_force: float
    total_force: float
    friction_ratio: float
    friction_margin: float
    contact_position_world: np.ndarray
    contact_position_object: np.ndarray
    contact_normal_world: np.ndarray
    contact_normal_object: np.ndarray


@dataclass(frozen=True)
class GlobalTactileObservation:
    """Whole-hand tactile aggregates and simulation-level slip indicators."""

    total_contact_count: int
    contacting_finger_count: int
    total_normal_force: float
    total_tangential_force: float
    maximum_friction_ratio: float
    slip_speed: float
    angular_speed: float
    object_displacement: float
    object_linear_velocity: np.ndarray
    object_angular_velocity: np.ndarray
    slip_score: float
    slip_detected: bool


@dataclass(frozen=True)
class TactileObservation:
    """Processed tactile values plus inspectable raw MuJoCo contacts."""

    simulation_time: float
    fingers: dict[str, FingerTactileObservation]
    aggregate: GlobalTactileObservation
    raw_contacts: tuple[RawContactObservation, ...]


@dataclass(frozen=True)
class Dex5Proprioception:
    """Dex5 command-joint state in the retargeter's 16-joint ordering."""

    joint_names: tuple[str, ...]
    q: np.ndarray
    q_dot: np.ndarray
    q_ref: np.ndarray
    q_error: np.ndarray
    torque: np.ndarray


@dataclass(frozen=True)
class ObjectObservation:
    """Grasp-object pose, motion, and displacement since sensor reset."""

    position: np.ndarray
    quaternion_wxyz: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray
    displacement: float


@dataclass(frozen=True)
class CombinedObservation:
    """RL-independent observation boundary for tactile, robot, and object state."""

    tactile: TactileObservation
    proprioception: Dex5Proprioception
    object: ObjectObservation