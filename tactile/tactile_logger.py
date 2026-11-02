from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from tactile.dex5_tactile import Dex5TactileSensor
from tactile.tactile_types import FINGER_ORDER, CombinedObservation


@dataclass(frozen=True)
class TactileLogArtifacts:
    csv_path: Path
    npz_path: Path
    summary_path: Path
    raw_contacts_path: Path | None


@dataclass(frozen=True)
class _LoggedObservation:
    frame: int
    phase: str
    observation: CombinedObservation
    tactile_vector: np.ndarray
    proprioception_vector: np.ndarray
    object_vector: np.ndarray
    combined_vector: np.ndarray


class TactileLogger:
    """Collect and persist standalone tactile observations.

    Processed fixed-size values are always saved. Variable-length raw contacts
    are omitted by default and written to JSONL only when
    `include_raw_contacts=True`.
    """

    def __init__(
        self,
        sensor: Dex5TactileSensor,
        *,
        include_raw_contacts: bool = False,
    ) -> None:
        self.sensor = sensor
        self.include_raw_contacts = include_raw_contacts
        self._records: list[_LoggedObservation] = []

    @property
    def sample_count(self) -> int:
        return len(self._records)

    def clear(self) -> None:
        self._records.clear()

    def record(
        self,
        observation: CombinedObservation,
        *,
        frame: int,
        phase: str,
    ) -> None:
        if frame < 0:
            raise ValueError("frame must be nonnegative")
        tactile_vector = self.sensor.flatten_tactile(observation.tactile)
        proprioception_vector = self.sensor.flatten_proprioception(
            observation.proprioception
        )
        object_vector = self.sensor.flatten_object(observation.object)
        combined_vector = self.sensor.flatten_observation(observation)
        self._records.append(
            _LoggedObservation(
                frame=frame,
                phase=str(phase),
                observation=observation,
                tactile_vector=tactile_vector.copy(),
                proprioception_vector=proprioception_vector.copy(),
                object_vector=object_vector.copy(),
                combined_vector=combined_vector.copy(),
            )
        )

    def save(
        self,
        output_directory: str | Path,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> TactileLogArtifacts:
        if not self._records:
            raise ValueError("Cannot save an empty tactile log")
        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)
        csv_path = output_directory / "tactile_observations.csv"
        npz_path = output_directory / "tactile_observations.npz"
        summary_path = output_directory / "tactile_summary.json"
        raw_contacts_path = (
            output_directory / "raw_contacts.jsonl"
            if self.include_raw_contacts
            else None
        )

        rows = [self._csv_row(record) for record in self._records]
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        np.savez_compressed(
            npz_path,
            simulation_time=np.asarray(
                [record.observation.tactile.simulation_time for record in self._records],
                dtype=np.float64,
            ),
            frame=np.asarray([record.frame for record in self._records], dtype=np.int64),
            phase=np.asarray([record.phase for record in self._records], dtype=np.str_),
            tactile=np.stack([record.tactile_vector for record in self._records]),
            proprioception=np.stack(
                [record.proprioception_vector for record in self._records]
            ),
            object=np.stack([record.object_vector for record in self._records]),
            combined=np.stack([record.combined_vector for record in self._records]),
            tactile_feature_names=np.asarray(
                self.sensor.tactile_feature_names(),
                dtype=np.str_,
            ),
            proprioception_feature_names=np.asarray(
                self.sensor.proprioception_feature_names(),
                dtype=np.str_,
            ),
            object_feature_names=np.asarray(
                self.sensor.object_feature_names(),
                dtype=np.str_,
            ),
            combined_feature_names=np.asarray(
                self.sensor.feature_names(),
                dtype=np.str_,
            ),
        )

        if raw_contacts_path is not None:
            with raw_contacts_path.open("w", encoding="utf-8") as raw_file:
                for record in self._records:
                    payload = {
                        "simulation_time": record.observation.tactile.simulation_time,
                        "frame": record.frame,
                        "phase": record.phase,
                        "contacts": [
                            _json_ready(asdict(contact))
                            for contact in record.observation.tactile.raw_contacts
                        ],
                    }
                    raw_file.write(json.dumps(payload, sort_keys=True) + "\n")

        summary = self.summary(metadata=metadata)
        summary["artifacts"] = {
            "csv": str(csv_path),
            "npz": str(npz_path),
            "raw_contacts_jsonl": (
                str(raw_contacts_path) if raw_contacts_path is not None else None
            ),
        }
        summary_path.write_text(
            json.dumps(_json_ready(summary), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return TactileLogArtifacts(
            csv_path=csv_path,
            npz_path=npz_path,
            summary_path=summary_path,
            raw_contacts_path=raw_contacts_path,
        )

    def summary(
        self,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self._records:
            raise ValueError("Cannot summarize an empty tactile log")

        maximum_normal_force = {finger: 0.0 for finger in FINGER_ORDER}
        maximum_tangential_force = {finger: 0.0 for finger in FINGER_ORDER}
        maximum_total_normal_force = 0.0
        maximum_total_tangential_force = 0.0
        maximum_torque = 0.0
        maximum_friction_ratio = 0.0
        maximum_contacting_fingers = 0
        maximum_object_velocity = 0.0
        maximum_object_angular_velocity = 0.0
        maximum_object_displacement = 0.0
        contact_duration = 0.0
        slip_events = 0
        previous_time: float | None = None
        previous_contact = False
        previous_slip = False

        for record in self._records:
            tactile = record.observation.tactile
            aggregate = tactile.aggregate
            current_time = tactile.simulation_time
            delta_time = (
                max(0.0, current_time - previous_time)
                if previous_time is not None
                else 0.0
            )
            if previous_contact:
                contact_duration += delta_time
            if aggregate.slip_detected and not previous_slip:
                slip_events += 1

            for finger in FINGER_ORDER:
                finger_observation = tactile.fingers[finger]
                maximum_normal_force[finger] = max(
                    maximum_normal_force[finger],
                    finger_observation.normal_force,
                )
                maximum_tangential_force[finger] = max(
                    maximum_tangential_force[finger],
                    finger_observation.tangential_force,
                )
            maximum_friction_ratio = max(
                maximum_friction_ratio,
                aggregate.maximum_friction_ratio,
            )
            maximum_total_normal_force = max(
                maximum_total_normal_force,
                aggregate.total_normal_force,
            )
            maximum_total_tangential_force = max(
                maximum_total_tangential_force,
                aggregate.total_tangential_force,
            )
            torque = record.observation.proprioception.torque
            maximum_torque = max(
                maximum_torque,
                float(np.max(np.abs(torque))) if torque.size else 0.0,
            )
            maximum_contacting_fingers = max(
                maximum_contacting_fingers,
                aggregate.contacting_finger_count,
            )
            maximum_object_velocity = max(
                maximum_object_velocity,
                float(np.linalg.norm(record.observation.object.linear_velocity)),
            )
            maximum_object_angular_velocity = max(
                maximum_object_angular_velocity,
                float(np.linalg.norm(record.observation.object.angular_velocity)),
            )
            maximum_object_displacement = max(
                maximum_object_displacement,
                record.observation.object.displacement,
            )
            previous_time = current_time
            previous_contact = aggregate.total_contact_count > 0
            previous_slip = aggregate.slip_detected

        start_time = self._records[0].observation.tactile.simulation_time
        end_time = self._records[-1].observation.tactile.simulation_time
        observations_finite = all(
            np.all(np.isfinite(record.tactile_vector))
            and np.all(np.isfinite(record.proprioception_vector))
            and np.all(np.isfinite(record.object_vector))
            and np.all(np.isfinite(record.combined_vector))
            for record in self._records
        )
        return {
            "sample_count": self.sample_count,
            "observations_finite": observations_finite,
            "total_simulation_time": max(0.0, end_time - start_time),
            "observation_dimensions": {
                "tactile": self.sensor.tactile_dim,
                "proprioception": self.sensor.proprioception_dim,
                "retargeting_view": 2 * len(self.sensor.command_joint_names),
                "object": self.sensor.OBJECT_DIM,
                "combined": self.sensor.combined_dim,
            },
            "maximum_normal_force_per_finger": maximum_normal_force,
            "maximum_tangential_force_per_finger": maximum_tangential_force,
            "maximum_total_normal_force": maximum_total_normal_force,
            "maximum_total_tangential_force": maximum_total_tangential_force,
            "maximum_torque": maximum_torque,
            "maximum_friction_ratio": maximum_friction_ratio,
            "maximum_contacting_fingers": maximum_contacting_fingers,
            "total_contact_duration": contact_duration,
            "slip_events": slip_events,
            "maximum_object_velocity": maximum_object_velocity,
            "maximum_object_angular_velocity": maximum_object_angular_velocity,
            "maximum_object_displacement": maximum_object_displacement,
            "resolved_finger_geoms": {
                finger: [
                    {"name": name, "id": geom_id}
                    for name, geom_id in entries
                ]
                for finger, entries in self.sensor.resolved_mapping.items()
            },
            "metadata": _json_ready(dict(metadata or {})),
        }

    def _csv_row(self, record: _LoggedObservation) -> dict[str, object]:
        observation = record.observation
        tactile = observation.tactile
        row: dict[str, object] = {
            "simulation_time": tactile.simulation_time,
            "frame": record.frame,
            "phase": record.phase,
        }
        for finger in FINGER_ORDER:
            value = tactile.fingers[finger]
            prefix = f"{finger}_"
            row.update(
                {
                    f"{prefix}contact": int(value.contact),
                    f"{prefix}contact_count": value.contact_count,
                    f"{prefix}normal_force": value.normal_force,
                    f"{prefix}tangential_force": value.tangential_force,
                    f"{prefix}total_force": value.total_force,
                    f"{prefix}friction_ratio": value.friction_ratio,
                    f"{prefix}friction_margin": value.friction_margin,
                }
            )
            _add_vector(row, f"{prefix}contact_position_world", value.contact_position_world)
            _add_vector(row, f"{prefix}contact_position_object", value.contact_position_object)
            _add_vector(row, f"{prefix}contact_normal_world", value.contact_normal_world)
            _add_vector(row, f"{prefix}contact_normal_object", value.contact_normal_object)

        aggregate = tactile.aggregate
        row.update(
            {
                "total_contact_count": aggregate.total_contact_count,
                "contacting_finger_count": aggregate.contacting_finger_count,
                "total_normal_force": aggregate.total_normal_force,
                "total_tangential_force": aggregate.total_tangential_force,
                "maximum_friction_ratio": aggregate.maximum_friction_ratio,
                "slip_speed": aggregate.slip_speed,
                "angular_speed": aggregate.angular_speed,
                "object_displacement": aggregate.object_displacement,
                "slip_score": aggregate.slip_score,
                "slip_detected": int(aggregate.slip_detected),
            }
        )

        proprioception = observation.proprioception
        for joint_index, joint_name in enumerate(proprioception.joint_names):
            safe_name = joint_name.replace(" ", "_")
            row[f"q_{safe_name}"] = proprioception.q[joint_index]
            row[f"q_dot_{safe_name}"] = proprioception.q_dot[joint_index]
            row[f"q_ref_{safe_name}"] = proprioception.q_ref[joint_index]
            row[f"q_error_{safe_name}"] = proprioception.q_error[joint_index]
            row[f"torque_{safe_name}"] = proprioception.torque[joint_index]

        object_observation = observation.object
        _add_vector(row, "object_position", object_observation.position)
        _add_quaternion(row, "object_quaternion", object_observation.quaternion_wxyz)
        _add_vector(row, "object_linear_velocity", object_observation.linear_velocity)
        _add_vector(row, "object_angular_velocity", object_observation.angular_velocity)
        return row


def _add_vector(row: dict[str, object], prefix: str, vector: np.ndarray) -> None:
    for axis, value in zip(("x", "y", "z"), vector):
        row[f"{prefix}_{axis}"] = float(value)


def _add_quaternion(row: dict[str, object], prefix: str, quaternion: np.ndarray) -> None:
    for axis, value in zip(("w", "x", "y", "z"), quaternion):
        row[f"{prefix}_{axis}"] = float(value)


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value