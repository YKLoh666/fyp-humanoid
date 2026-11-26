from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import mujoco
import numpy as np

from tactile.tactile_types import (
    FINGER_ORDER,
    CombinedObservation,
    Dex5Proprioception,
    FingerTactileObservation,
    GlobalTactileObservation,
    ObjectObservation,
    RawContactObservation,
    TactileObservation,
)


FINGER_GEOMS: dict[str, tuple[str, ...]] = {
    "thumb": tuple(f"dex5_collision_{index}" for index in range(1, 5)),
    "index": tuple(f"dex5_collision_{index}" for index in range(5, 9)),
    "middle": tuple(f"dex5_collision_{index}" for index in range(9, 13)),
    "ring": tuple(f"dex5_collision_{index}" for index in range(13, 17)),
    "little": tuple(f"dex5_collision_{index}" for index in range(17, 21)),
}

DEFAULT_OBJECT_GEOMS = (
    "bottle_body",
    "bottle_shoulder",
    "bottle_neck",
    "bottle_cap",
)


@dataclass(frozen=True)
class Dex5TactileConfig:
    """Name-based model mapping and thresholds for tactile observations."""

    finger_geoms: Mapping[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(FINGER_GEOMS)
    )
    object_geoms: tuple[str, ...] = DEFAULT_OBJECT_GEOMS
    object_body_name: str = "grasp_object"
    object_joint_name: str = "object_freejoint"
    # Body the hand is rigidly attached to. When set, slip is measured from the
    # object's motion relative to this body, so lifting the hand (and the
    # object with it) is not mistaken for slip. None keeps world-frame motion,
    # which is only correct for a hand that does not move.
    hand_body_name: str | None = None
    command_joint_names: tuple[str, ...] = ()
    full_joint_names: tuple[str, ...] = ()
    actuator_name_prefix: str = "motor_"
    force_epsilon: float = 1e-8
    # Slip thresholds. Speeds and displacement are object motion relative to
    # the hand. The friction threshold is the used fraction of the friction
    # limit, sum(Ft) / sum(mu * Fn) over all finger contacts: 1.0 is the limit.
    slip_speed_threshold: float = 0.05
    slip_angular_speed_threshold: float = 1.0
    slip_friction_ratio_threshold: float = 0.9
    slip_displacement_threshold: float = 0.03


class Dex5TactileSensor:
    """Read actual MuJoCo finger-object contacts without modifying simulation.

    `mj_contactForce` returns force/torque in the contact frame. MuJoCo stores
    the contact-frame axes as rows: row zero is the normal and rows one/two
    span the tangent plane. Raw world forces reported here are oriented as the
    force acting on the grasp object, and normals point from finger to object.

    Per-finger force aggregation sums nonnegative normal magnitudes, sums
    tangential magnitudes, and sums per-contact total-force magnitudes. Contact
    positions and normals are total-force-weighted averages. The friction
    margin is the sum of `mu * Fn - Ft` over that finger's contact points.
    """

    TACTILE_VALUES_PER_FINGER = 8
    GLOBAL_TACTILE_DIM = 14
    OBJECT_DIM = 14

    def __init__(self, model: mujoco.MjModel, config: Dex5TactileConfig):
        self.model = model
        self.config = config
        self._validate_config()

        self.finger_geom_ids = self._resolve_finger_geoms(config.finger_geoms)
        self.geom_to_finger = {
            geom_id: finger
            for finger, geom_ids in self.finger_geom_ids.items()
            for geom_id in geom_ids
        }
        self.object_geom_ids = frozenset(
            self._resolve_names(mujoco.mjtObj.mjOBJ_GEOM, config.object_geoms, "object geom")
        )
        self.object_body_id = self._resolve_name(
            mujoco.mjtObj.mjOBJ_BODY,
            config.object_body_name,
            "object body",
        )
        self.object_joint_id = self._resolve_name(
            mujoco.mjtObj.mjOBJ_JOINT,
            config.object_joint_name,
            "object joint",
        )
        self.object_qpos_address = int(model.jnt_qposadr[self.object_joint_id])
        self.object_dof_address = int(model.jnt_dofadr[self.object_joint_id])
        self.hand_body_id = (
            self._resolve_name(mujoco.mjtObj.mjOBJ_BODY, config.hand_body_name, "hand body")
            if config.hand_body_name
            else -1
        )

        self.command_joint_names = tuple(config.command_joint_names)
        self.command_joint_ids = np.asarray(
            self._resolve_names(
                mujoco.mjtObj.mjOBJ_JOINT,
                self.command_joint_names,
                "command joint",
            ),
            dtype=np.int32,
        )
        self.command_qpos_addresses = model.jnt_qposadr[self.command_joint_ids].copy()
        self.command_dof_addresses = model.jnt_dofadr[self.command_joint_ids].copy()
        actuator_names = tuple(
            f"{config.actuator_name_prefix}{name}" for name in self.command_joint_names
        )
        self.command_actuator_ids = np.asarray(
            self._resolve_names(
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                actuator_names,
                "command actuator",
            ),
            dtype=np.int32,
        )

        full_joint_names = tuple(config.full_joint_names) or self.command_joint_names
        full_name_to_index = {name: index for index, name in enumerate(full_joint_names)}
        missing_full_names = [
            name for name in self.command_joint_names if name not in full_name_to_index
        ]
        if missing_full_names:
            raise ValueError(
                "Command joints are absent from full_joint_names: "
                + ", ".join(missing_full_names)
            )
        self.command_full_indices = np.asarray(
            [full_name_to_index[name] for name in self.command_joint_names],
            dtype=np.int32,
        )

        self._initial_object_position: np.ndarray | None = None
        self._initial_relative_position: np.ndarray | None = None
        self._previous_object_position: np.ndarray | None = None
        self._previous_time: float | None = None

    @classmethod
    def from_scene(
        cls,
        scene: Any,
        *,
        slip_speed_threshold: float = 0.05,
        slip_angular_speed_threshold: float = 1.0,
        slip_friction_ratio_threshold: float = 0.9,
        slip_displacement_threshold: float = 0.03,
    ) -> Dex5TactileSensor:
        """Create a sensor from `Dex5PhysicsScene`'s already-resolved IDs."""

        finger_geoms: dict[str, list[tuple[int, str]]] = {
            finger: [] for finger in FINGER_ORDER
        }
        for geom_id, finger in scene.hand_geom_fingers.items():
            if finger is None:
                continue
            geom_name = mujoco.mj_id2name(
                scene.model,
                mujoco.mjtObj.mjOBJ_GEOM,
                int(geom_id),
            )
            if geom_name is None:
                raise ValueError(f"Dex5 hand geom ID {geom_id} has no MuJoCo name")
            finger_geoms[finger].append((int(geom_id), geom_name))

        object_geom_names: list[tuple[int, str]] = []
        for geom_id in scene.object_geom_ids:
            geom_name = mujoco.mj_id2name(
                scene.model,
                mujoco.mjtObj.mjOBJ_GEOM,
                int(geom_id),
            )
            if geom_name is None:
                raise ValueError(f"Object geom ID {geom_id} has no MuJoCo name")
            object_geom_names.append((int(geom_id), geom_name))

        config = Dex5TactileConfig(
            finger_geoms={
                finger: tuple(name for _, name in sorted(entries))
                for finger, entries in finger_geoms.items()
            },
            object_geoms=tuple(name for _, name in sorted(object_geom_names)),
            object_body_name="grasp_object",
            object_joint_name="object_freejoint",
            hand_body_name=(
                mujoco.mj_id2name(scene.model, mujoco.mjtObj.mjOBJ_BODY, int(scene.hand_body_id))
                if int(getattr(scene, "hand_body_id", -1)) >= 0
                else None
            ),
            command_joint_names=tuple(scene.kinematics.command_joint_names),
            full_joint_names=tuple(scene.kinematics.joint_names),
            slip_speed_threshold=slip_speed_threshold,
            slip_angular_speed_threshold=slip_angular_speed_threshold,
            slip_friction_ratio_threshold=slip_friction_ratio_threshold,
            slip_displacement_threshold=slip_displacement_threshold,
        )
        return cls(scene.model, config)

    @property
    def tactile_dim(self) -> int:
        return len(FINGER_ORDER) * self.TACTILE_VALUES_PER_FINGER + self.GLOBAL_TACTILE_DIM

    @property
    def proprioception_dim(self) -> int:
        return 5 * len(self.command_joint_names)

    @property
    def combined_dim(self) -> int:
        return self.tactile_dim + self.proprioception_dim + self.OBJECT_DIM

    @property
    def resolved_mapping(self) -> dict[str, tuple[tuple[str, int], ...]]:
        return {
            finger: tuple(
                (
                    self._name(mujoco.mjtObj.mjOBJ_GEOM, geom_id),
                    geom_id,
                )
                for geom_id in geom_ids
            )
            for finger, geom_ids in self.finger_geom_ids.items()
        }

    def mapping_report(self) -> str:
        lines = ["Resolved Dex5 tactile geom mapping:"]
        for finger in FINGER_ORDER:
            entries = ", ".join(
                f"{name}={geom_id}"
                for name, geom_id in self.resolved_mapping[finger]
            )
            lines.append(f"  {finger:7s}: {entries}")
        object_entries = ", ".join(
            f"{self._name(mujoco.mjtObj.mjOBJ_GEOM, geom_id)}={geom_id}"
            for geom_id in sorted(self.object_geom_ids)
        )
        lines.append(f"  object : {object_entries}")
        return "\n".join(lines)

    def reset(self, data: mujoco.MjData) -> None:
        """Reset displacement and temporal history from the current state."""

        position = self._object_position(data)
        self._initial_object_position = position.copy()
        self._initial_relative_position = self._object_motion_relative_to_hand(data)[0]
        self._previous_object_position = position.copy()
        self._previous_time = float(data.time)

    def _object_motion_relative_to_hand(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Object position (hand frame) and linear/angular velocity relative to the hand.

        The velocities are expressed in world axes. Without a configured hand
        body the hand is taken as fixed in the world.
        """
        object_position = np.asarray(data.xpos[self.object_body_id], dtype=np.float64)
        object_velocity = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model, data, mujoco.mjtObj.mjOBJ_BODY, self.object_body_id, object_velocity, 0
        )
        if self.hand_body_id < 0:
            return object_position.copy(), object_velocity[3:].copy(), object_velocity[:3].copy()
        hand_position = np.asarray(data.xpos[self.hand_body_id], dtype=np.float64)
        hand_rotation = np.asarray(data.xmat[self.hand_body_id], dtype=np.float64).reshape(3, 3)
        hand_velocity = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model, data, mujoco.mjtObj.mjOBJ_BODY, self.hand_body_id, hand_velocity, 0
        )
        offset = object_position - hand_position
        # Velocity of the point of the hand body that coincides with the object origin.
        carried_velocity = hand_velocity[3:] + np.cross(hand_velocity[:3], offset)
        return (
            hand_rotation.T @ offset,
            object_velocity[3:] - carried_velocity,
            object_velocity[:3] - hand_velocity[:3],
        )

    def raw_contacts(self, data: mujoco.MjData) -> tuple[RawContactObservation, ...]:
        """Return only active Dex5-finger to configured-object contacts."""

        object_position = np.asarray(data.xpos[self.object_body_id], dtype=np.float64)
        object_rotation = np.asarray(data.xmat[self.object_body_id], dtype=np.float64).reshape(3, 3)
        world_to_object = object_rotation.T
        observations: list[RawContactObservation] = []
        force_contact_frame = np.zeros(6, dtype=np.float64)

        for contact_id in range(data.ncon):
            contact = data.contact[contact_id]
            if int(contact.efc_address) < 0:
                continue
            geom1_id = int(contact.geom1)
            geom2_id = int(contact.geom2)
            if geom1_id in self.geom_to_finger and geom2_id in self.object_geom_ids:
                finger_geom_id = geom1_id
                object_geom_id = geom2_id
                object_is_geom2 = True
            elif geom2_id in self.geom_to_finger and geom1_id in self.object_geom_ids:
                finger_geom_id = geom2_id
                object_geom_id = geom1_id
                object_is_geom2 = False
            else:
                continue

            force_contact_frame.fill(0.0)
            mujoco.mj_contactForce(self.model, data, contact_id, force_contact_frame)
            contact_frame = np.asarray(contact.frame, dtype=np.float64).reshape(3, 3)
            canonical_force_world = contact_frame.T @ force_contact_frame[:3]
            canonical_normal_world = contact_frame[0]
            direction = 1.0 if object_is_geom2 else -1.0
            force_world = direction * canonical_force_world
            normal_world = direction * canonical_normal_world
            position_world = np.asarray(contact.pos, dtype=np.float64).copy()
            position_object = world_to_object @ (position_world - object_position)
            normal_object = world_to_object @ normal_world
            force_object = world_to_object @ force_world

            normal_force = max(float(force_contact_frame[0]), 0.0)
            tangential_force = float(np.linalg.norm(force_contact_frame[1:3]))
            total_force = float(np.hypot(normal_force, tangential_force))
            friction_coefficient = abs(float(contact.friction[0]))
            friction_ratio = tangential_force / (
                normal_force + self.config.force_epsilon
            )
            friction_margin = friction_coefficient * normal_force - tangential_force

            observations.append(
                RawContactObservation(
                    contact_id=contact_id,
                    finger=self.geom_to_finger[finger_geom_id],
                    geom1_id=geom1_id,
                    geom2_id=geom2_id,
                    geom1_name=self._name(mujoco.mjtObj.mjOBJ_GEOM, geom1_id),
                    geom2_name=self._name(mujoco.mjtObj.mjOBJ_GEOM, geom2_id),
                    finger_geom_id=finger_geom_id,
                    finger_geom_name=self._name(
                        mujoco.mjtObj.mjOBJ_GEOM,
                        finger_geom_id,
                    ),
                    object_geom_id=object_geom_id,
                    object_geom_name=self._name(
                        mujoco.mjtObj.mjOBJ_GEOM,
                        object_geom_id,
                    ),
                    position_world=self._finite(position_world, "contact position"),
                    position_object=self._finite(position_object, "object-frame contact position"),
                    normal_world=self._finite(normal_world, "contact normal"),
                    normal_object=self._finite(normal_object, "object-frame contact normal"),
                    force_contact_frame=self._finite(
                        force_contact_frame.copy(),
                        "contact-frame force",
                    ),
                    force_world=self._finite(force_world, "world contact force"),
                    force_object=self._finite(force_object, "object-frame contact force"),
                    normal_force=self._finite_scalar(normal_force, "normal force"),
                    tangential_force=self._finite_scalar(
                        tangential_force,
                        "tangential force",
                    ),
                    total_force=self._finite_scalar(total_force, "total force"),
                    friction_coefficient=self._finite_scalar(
                        friction_coefficient,
                        "friction coefficient",
                    ),
                    friction_ratio=self._finite_scalar(
                        friction_ratio,
                        "friction ratio",
                    ),
                    friction_margin=self._finite_scalar(
                        friction_margin,
                        "friction margin",
                    ),
                    penetration=max(0.0, -float(contact.dist)),
                )
            )
        return tuple(observations)

    def observe_tactile(self, data: mujoco.MjData) -> TactileObservation:
        """Aggregate raw contact points into deterministic five-finger values."""

        if self._initial_object_position is None:
            self.reset(data)
        raw_contacts = self.raw_contacts(data)
        fingers: dict[str, FingerTactileObservation] = {}
        for finger in FINGER_ORDER:
            contacts = tuple(contact for contact in raw_contacts if contact.finger == finger)
            fingers[finger] = self._aggregate_finger(finger, contacts)

        object_observation = self.observe_object(data)
        total_contact_count = len(raw_contacts)
        contacting_finger_count = sum(finger.contact for finger in fingers.values())
        total_normal_force = sum(finger.normal_force for finger in fingers.values())
        total_tangential_force = sum(
            finger.tangential_force for finger in fingers.values()
        )
        maximum_friction_ratio = max(
            (finger.friction_ratio for finger in fingers.values()),
            default=0.0,
        )
        # Slip is motion of the object relative to the hand. Using world-frame
        # motion would flag every lift, because the object moves with the hand.
        relative_position, relative_linear_velocity, relative_angular_velocity = (
            self._object_motion_relative_to_hand(data)
        )
        assert self._initial_relative_position is not None
        relative_displacement = float(
            np.linalg.norm(relative_position - self._initial_relative_position)
        )
        slip_speed = float(np.linalg.norm(relative_linear_velocity))
        angular_speed = float(np.linalg.norm(relative_angular_velocity))
        # Used fraction of the friction limit over all finger contacts. A plain
        # Ft/Fn ratio would ignore the friction coefficient: holding a bottle
        # against gravity needs tangential force, which is not slip.
        friction_capacity = sum(
            contact.friction_coefficient * contact.normal_force for contact in raw_contacts
        )
        friction_utilisation = (
            sum(contact.tangential_force for contact in raw_contacts)
            / (friction_capacity + self.config.force_epsilon)
        )
        has_contact = total_contact_count > 0
        if has_contact:
            slip_components = (
                slip_speed / self.config.slip_speed_threshold,
                angular_speed / self.config.slip_angular_speed_threshold,
                friction_utilisation / self.config.slip_friction_ratio_threshold,
                relative_displacement / self.config.slip_displacement_threshold,
            )
            slip_score = float(max(slip_components))
            slip_detected = slip_score >= 1.0
        else:
            slip_score = 0.0
            slip_detected = False

        aggregate = GlobalTactileObservation(
            total_contact_count=total_contact_count,
            contacting_finger_count=int(contacting_finger_count),
            total_normal_force=self._finite_scalar(
                total_normal_force,
                "total normal force",
            ),
            total_tangential_force=self._finite_scalar(
                total_tangential_force,
                "total tangential force",
            ),
            maximum_friction_ratio=self._finite_scalar(
                maximum_friction_ratio,
                "maximum friction ratio",
            ),
            slip_speed=self._finite_scalar(slip_speed, "slip speed"),
            angular_speed=self._finite_scalar(angular_speed, "angular speed"),
            object_displacement=self._finite_scalar(relative_displacement, "relative displacement"),
            object_linear_velocity=self._finite(relative_linear_velocity, "relative linear velocity"),
            object_angular_velocity=self._finite(relative_angular_velocity, "relative angular velocity"),
            slip_score=self._finite_scalar(slip_score, "slip score"),
            slip_detected=bool(slip_detected),
        )
        self._previous_object_position = object_observation.position.copy()
        self._previous_time = float(data.time)
        return TactileObservation(
            simulation_time=float(data.time),
            fingers=fingers,
            aggregate=aggregate,
            raw_contacts=raw_contacts,
        )

    def observe_proprioception(
        self,
        data: mujoco.MjData,
        *,
        q_ref: np.ndarray | None = None,
        telemetry: Any | None = None,
    ) -> Dex5Proprioception:
        """Read post-step command joints without assuming global qpos ordering."""

        q = np.asarray(data.qpos[self.command_qpos_addresses], dtype=np.float64).copy()
        q_dot = np.asarray(data.qvel[self.command_dof_addresses], dtype=np.float64).copy()
        joint_count = len(self.command_joint_names)

        if q_ref is None and telemetry is not None and hasattr(telemetry, "target"):
            q_ref_array = self._command_values(
                np.asarray(telemetry.target, dtype=np.float64),
                "telemetry target",
            )
        elif q_ref is None:
            q_ref_array = q.copy()
        else:
            q_ref_array = np.asarray(q_ref, dtype=np.float64).reshape(-1)
            if q_ref_array.shape != (joint_count,):
                raise ValueError(
                    f"Expected q_ref shape ({joint_count},), got {q_ref_array.shape}"
                )

        if telemetry is not None and hasattr(telemetry, "torque"):
            torque = self._command_values(
                np.asarray(telemetry.torque, dtype=np.float64),
                "telemetry torque",
            )
        else:
            torque = np.asarray(
                data.ctrl[self.command_actuator_ids],
                dtype=np.float64,
            ).copy()

        return Dex5Proprioception(
            joint_names=self.command_joint_names,
            q=self._finite(q, "command-joint position"),
            q_dot=self._finite(q_dot, "command-joint velocity"),
            q_ref=self._finite(q_ref_array.copy(), "q_ref"),
            q_error=self._finite(q_ref_array - q, "q error"),
            torque=self._finite(torque, "command torque"),
        )

    def observe_object(self, data: mujoco.MjData) -> ObjectObservation:
        """Read free-body object state and displacement since sensor reset."""

        if self._initial_object_position is None:
            self.reset(data)
        assert self._initial_object_position is not None
        position = self._object_position(data)
        quaternion = np.asarray(
            data.qpos[self.object_qpos_address + 3 : self.object_qpos_address + 7],
            dtype=np.float64,
        ).copy()
        linear_velocity = np.asarray(
            data.qvel[self.object_dof_address : self.object_dof_address + 3],
            dtype=np.float64,
        ).copy()
        angular_velocity = np.asarray(
            data.qvel[self.object_dof_address + 3 : self.object_dof_address + 6],
            dtype=np.float64,
        ).copy()
        displacement = float(np.linalg.norm(position - self._initial_object_position))
        return ObjectObservation(
            position=self._finite(position, "object position"),
            quaternion_wxyz=self._finite(quaternion, "object quaternion"),
            linear_velocity=self._finite(linear_velocity, "object linear velocity"),
            angular_velocity=self._finite(angular_velocity, "object angular velocity"),
            displacement=self._finite_scalar(displacement, "object displacement"),
        )

    def observe(
        self,
        data: mujoco.MjData,
        *,
        q_ref: np.ndarray | None = None,
        telemetry: Any | None = None,
    ) -> CombinedObservation:
        """Return tactile, proprioceptive, and object observations together."""

        tactile = self.observe_tactile(data)
        proprioception = self.observe_proprioception(
            data,
            q_ref=q_ref,
            telemetry=telemetry,
        )
        object_observation = self.observe_object(data)
        return CombinedObservation(
            tactile=tactile,
            proprioception=proprioception,
            object=object_observation,
        )

    get_observation = observe

    def flatten_tactile(self, observation: TactileObservation) -> np.ndarray:
        values: list[float] = []
        for finger in FINGER_ORDER:
            finger_observation = observation.fingers[finger]
            values.extend(
                (
                    float(finger_observation.contact),
                    finger_observation.normal_force,
                    finger_observation.tangential_force,
                    finger_observation.friction_ratio,
                    finger_observation.friction_margin,
                    *finger_observation.contact_position_object.tolist(),
                )
            )
        aggregate = observation.aggregate
        values.extend(
            (
                float(aggregate.total_contact_count),
                float(aggregate.contacting_finger_count),
                aggregate.total_normal_force,
                aggregate.total_tangential_force,
                aggregate.maximum_friction_ratio,
                aggregate.slip_score,
                float(aggregate.slip_detected),
                *aggregate.object_linear_velocity.tolist(),
                *aggregate.object_angular_velocity.tolist(),
                aggregate.object_displacement,
            )
        )
        vector = np.asarray(values, dtype=np.float64)
        if vector.shape != (self.tactile_dim,):
            raise RuntimeError(
                f"Expected tactile vector shape ({self.tactile_dim},), got {vector.shape}"
            )
        return self._finite(vector, "flattened tactile observation")

    def flatten_proprioception(self, observation: Dex5Proprioception) -> np.ndarray:
        return np.concatenate(
            (
                observation.q,
                observation.q_dot,
                observation.q_ref,
                observation.q_error,
                observation.torque,
            )
        ).astype(np.float64, copy=False)

    def flatten_object(self, observation: ObjectObservation) -> np.ndarray:
        return np.concatenate(
            (
                observation.position,
                observation.quaternion_wxyz,
                observation.linear_velocity,
                observation.angular_velocity,
                np.asarray([observation.displacement], dtype=np.float64),
            )
        ).astype(np.float64, copy=False)

    def flatten_observation(self, observation: CombinedObservation) -> np.ndarray:
        vector = np.concatenate(
            (
                self.flatten_tactile(observation.tactile),
                self.flatten_proprioception(observation.proprioception),
                self.flatten_object(observation.object),
            )
        )
        if vector.shape != (self.combined_dim,):
            raise RuntimeError(
                f"Expected flattened observation shape ({self.combined_dim},), got {vector.shape}"
            )
        return self._finite(vector, "flattened observation")

    def tactile_feature_names(self) -> tuple[str, ...]:
        names: list[str] = []
        for finger in FINGER_ORDER:
            names.extend(
                (
                    f"{finger}.contact",
                    f"{finger}.normal_force",
                    f"{finger}.tangential_force",
                    f"{finger}.friction_ratio",
                    f"{finger}.friction_margin",
                    f"{finger}.contact_position_object.x",
                    f"{finger}.contact_position_object.y",
                    f"{finger}.contact_position_object.z",
                )
            )
        names.extend(
            (
                "global.total_contact_count",
                "global.contacting_finger_count",
                "global.total_normal_force",
                "global.total_tangential_force",
                "global.maximum_friction_ratio",
                "global.slip_score",
                "global.slip_detected",
                "object.linear_velocity.x",
                "object.linear_velocity.y",
                "object.linear_velocity.z",
                "object.angular_velocity.x",
                "object.angular_velocity.y",
                "object.angular_velocity.z",
                "object.displacement",
            )
        )
        return tuple(names)

    def proprioception_feature_names(self) -> tuple[str, ...]:
        names: list[str] = []
        for field_name in ("q", "q_dot", "q_ref", "q_error", "torque"):
            names.extend(
                f"proprioception.{field_name}.{joint_name}"
                for joint_name in self.command_joint_names
            )
        return tuple(names)

    @staticmethod
    def object_feature_names() -> tuple[str, ...]:
        return (
            "object.position.x",
            "object.position.y",
            "object.position.z",
            "object.quaternion.w",
            "object.quaternion.x",
            "object.quaternion.y",
            "object.quaternion.z",
            "object.linear_velocity.x",
            "object.linear_velocity.y",
            "object.linear_velocity.z",
            "object.angular_velocity.x",
            "object.angular_velocity.y",
            "object.angular_velocity.z",
            "object.displacement",
        )

    def feature_names(self) -> tuple[str, ...]:
        return (
            self.tactile_feature_names()
            + self.proprioception_feature_names()
            + self.object_feature_names()
        )

    def debug_report(self, observation: TactileObservation) -> str:
        lines = [f"t={observation.simulation_time:.3f}"]
        for finger in FINGER_ORDER:
            value = observation.fingers[finger]
            lines.append(
                f"{finger:7s} contact={int(value.contact)} "
                f"Fn={value.normal_force:.3f} Ft={value.tangential_force:.3f} "
                f"ratio={value.friction_ratio:.3f} margin={value.friction_margin:.3f}"
            )
        aggregate = observation.aggregate
        lines.extend(
            (
                "",
                f"total contacts: {aggregate.total_contact_count}",
                f"contacting fingers: {aggregate.contacting_finger_count}",
                f"total normal force: {aggregate.total_normal_force:.3f} N",
                f"total tangential force: {aggregate.total_tangential_force:.3f} N",
                f"slip score: {aggregate.slip_score:.3f}",
                f"slip detected: {aggregate.slip_detected}",
            )
        )
        return "\n".join(lines)

    def _aggregate_finger(
        self,
        finger: str,
        contacts: tuple[RawContactObservation, ...],
    ) -> FingerTactileObservation:
        zero = np.zeros(3, dtype=np.float64)
        if not contacts:
            return FingerTactileObservation(
                finger=finger,
                contact=False,
                contact_count=0,
                normal_force=0.0,
                tangential_force=0.0,
                total_force=0.0,
                friction_ratio=0.0,
                friction_margin=0.0,
                contact_position_world=zero.copy(),
                contact_position_object=zero.copy(),
                contact_normal_world=zero.copy(),
                contact_normal_object=zero.copy(),
            )

        normal_force = sum(contact.normal_force for contact in contacts)
        tangential_force = sum(contact.tangential_force for contact in contacts)
        total_force = sum(contact.total_force for contact in contacts)
        friction_ratio = tangential_force / (
            normal_force + self.config.force_epsilon
        )
        friction_margin = sum(contact.friction_margin for contact in contacts)
        weights = np.asarray(
            [contact.total_force for contact in contacts],
            dtype=np.float64,
        )
        if float(weights.sum()) <= self.config.force_epsilon:
            weights.fill(1.0)
        weights /= weights.sum()

        position_world = sum(
            weight * contact.position_world
            for weight, contact in zip(weights, contacts)
        )
        position_object = sum(
            weight * contact.position_object
            for weight, contact in zip(weights, contacts)
        )
        normal_world = sum(
            weight * contact.normal_world
            for weight, contact in zip(weights, contacts)
        )
        normal_object = sum(
            weight * contact.normal_object
            for weight, contact in zip(weights, contacts)
        )
        normal_world = self._normalized_or_zero(normal_world)
        normal_object = self._normalized_or_zero(normal_object)
        return FingerTactileObservation(
            finger=finger,
            contact=True,
            contact_count=len(contacts),
            normal_force=self._finite_scalar(normal_force, "finger normal force"),
            tangential_force=self._finite_scalar(
                tangential_force,
                "finger tangential force",
            ),
            total_force=self._finite_scalar(total_force, "finger total force"),
            friction_ratio=self._finite_scalar(
                friction_ratio,
                "finger friction ratio",
            ),
            friction_margin=self._finite_scalar(
                friction_margin,
                "finger friction margin",
            ),
            contact_position_world=self._finite(
                position_world,
                "finger contact position",
            ),
            contact_position_object=self._finite(
                position_object,
                "finger object-frame contact position",
            ),
            contact_normal_world=self._finite(normal_world, "finger contact normal"),
            contact_normal_object=self._finite(
                normal_object,
                "finger object-frame contact normal",
            ),
        )

    def _validate_config(self) -> None:
        if set(self.config.finger_geoms) != set(FINGER_ORDER):
            raise ValueError(
                f"finger_geoms must contain exactly {FINGER_ORDER}, "
                f"got {tuple(self.config.finger_geoms)}"
            )
        if any(not self.config.finger_geoms[finger] for finger in FINGER_ORDER):
            raise ValueError("Every finger must map to at least one geom name")
        for name in (
            "force_epsilon",
            "slip_speed_threshold",
            "slip_angular_speed_threshold",
            "slip_friction_ratio_threshold",
            "slip_displacement_threshold",
        ):
            if getattr(self.config, name) <= 0:
                raise ValueError(f"{name} must be positive")

    def _resolve_finger_geoms(
        self,
        mapping: Mapping[str, tuple[str, ...]],
    ) -> dict[str, tuple[int, ...]]:
        resolved: dict[str, tuple[int, ...]] = {}
        all_ids: list[int] = []
        for finger in FINGER_ORDER:
            ids = tuple(
                self._resolve_names(
                    mujoco.mjtObj.mjOBJ_GEOM,
                    tuple(mapping[finger]),
                    f"{finger} geom",
                )
            )
            resolved[finger] = ids
            all_ids.extend(ids)
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("A MuJoCo geom cannot be mapped to more than one finger")
        return resolved

    def _resolve_names(
        self,
        object_type: mujoco.mjtObj,
        names: tuple[str, ...],
        label: str,
    ) -> list[int]:
        return [self._resolve_name(object_type, name, label) for name in names]

    def _resolve_name(
        self,
        object_type: mujoco.mjtObj,
        name: str,
        label: str,
    ) -> int:
        object_id = mujoco.mj_name2id(self.model, object_type, name)
        if object_id < 0:
            raise ValueError(f"Configured {label} {name!r} is missing from the MuJoCo model")
        return int(object_id)

    def _name(self, object_type: mujoco.mjtObj, object_id: int) -> str:
        name = mujoco.mj_id2name(self.model, object_type, int(object_id))
        return name or f"unnamed_{int(object_id)}"

    def _object_position(self, data: mujoco.MjData) -> np.ndarray:
        return np.asarray(
            data.qpos[self.object_qpos_address : self.object_qpos_address + 3],
            dtype=np.float64,
        ).copy()

    def _command_values(self, values: np.ndarray, label: str) -> np.ndarray:
        flattened = values.reshape(-1)
        if flattened.shape == (len(self.command_joint_names),):
            return flattened.copy()
        if self.command_full_indices.size and flattened.size > int(self.command_full_indices.max()):
            return flattened[self.command_full_indices].copy()
        raise ValueError(
            f"Cannot map {label} shape {flattened.shape} to "
            f"{len(self.command_joint_names)} command joints"
        )

    @staticmethod
    def _normalized_or_zero(vector: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-12:
            return np.zeros(3, dtype=np.float64)
        return np.asarray(vector, dtype=np.float64) / norm

    @staticmethod
    def _finite(values: np.ndarray, label: str) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(array)):
            raise FloatingPointError(f"Non-finite {label}: {array}")
        return array.copy()

    @staticmethod
    def _finite_scalar(value: float, label: str) -> float:
        result = float(value)
        if not np.isfinite(result):
            raise FloatingPointError(f"Non-finite {label}: {result}")
        return result


class TactileObservationNormalizer:
    """Optional named-range scaling for compact tactile vectors.

    The sensor always returns raw SI-valued observations. This utility maps
    configured features linearly to `output_range`; it never changes sensor
    state or raw observations. Every feature must have an explicit range.
    """

    def __init__(
        self,
        feature_ranges: Mapping[str, tuple[float, float]],
        *,
        output_range: tuple[float, float] = (-1.0, 1.0),
        clip: bool = True,
    ) -> None:
        self.feature_ranges = dict(feature_ranges)
        self.output_range = output_range
        self.clip = clip
        if output_range[1] <= output_range[0]:
            raise ValueError("output_range upper bound must exceed lower bound")
        for name, (lower, upper) in self.feature_ranges.items():
            if not np.isfinite((lower, upper)).all() or upper <= lower:
                raise ValueError(f"Invalid normalization range for {name}: {(lower, upper)}")

    def normalize_tactile(
        self,
        sensor: Dex5TactileSensor,
        observation: CombinedObservation,
    ) -> np.ndarray:
        names = sensor.tactile_feature_names()
        values = sensor.flatten_tactile(observation.tactile)
        missing = [name for name in names if name not in self.feature_ranges]
        if missing:
            raise ValueError(
                "Missing normalization ranges for tactile features: "
                + ", ".join(missing)
            )
        source_low = np.asarray([self.feature_ranges[name][0] for name in names])
        source_high = np.asarray([self.feature_ranges[name][1] for name in names])
        output_low, output_high = self.output_range
        normalized = output_low + (values - source_low) * (
            (output_high - output_low) / (source_high - source_low)
        )
        if self.clip:
            normalized = np.clip(normalized, output_low, output_high)
        return normalized.astype(np.float64, copy=False)