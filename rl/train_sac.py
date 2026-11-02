from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl.callbacks import ResidualTrainingCallback
from rl.residual_rl_utils import (
    PROJECT_ROOT,
    build_residual_environment,
    load_or_retarget_frames,
    load_yaml_config,
    residual_environment_config_from_mapping,
    sac_config_from_mapping,
    save_experiment_config,
    seed_everything,
    validate_seed_ranges,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train SAC to produce bounded residual Dex5 q_ref corrections."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "residual_sac.yaml",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--q-ref-path", type=Path, default=None)
    parser.add_argument("--oakink-hand", type=Path, default=None)
    parser.add_argument("--mano-root", type=Path, default=None)
    parser.add_argument("--side", choices=("right", "left"), default="right")
    parser.add_argument("--urdf", type=Path, default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--curriculum-stage",
        choices=("fixed", "friction", "mass", "friction_mass"),
        default="fixed",
    )
    parser.add_argument(
        "--resume-model",
        type=Path,
        default=None,
        help="Optional SAC checkpoint to continue training.",
    )
    parser.add_argument(
        "--resume-normalization",
        type=Path,
        default=None,
        help="VecNormalize state paired with --resume-model.",
    )
    parser.add_argument(
        "--record-training-episodes",
        action="store_true",
        help="Persist tactile and RL step trajectories for terminal training episodes.",
    )
    parser.add_argument(
        "--skip-env-check",
        action="store_true",
        help="Skip Stable-Baselines3's Gymnasium environment checker.",
    )
    parser.add_argument(
        "--simplified",
        action="store_true",
        help="Use simplified collision geometry only for quick integration smoke runs.",
    )
    args = parser.parse_args()
    if args.total_timesteps is not None and args.total_timesteps <= 0:
        parser.error("--total-timesteps must be positive")
    if args.resume_model is not None and args.resume_normalization is None:
        parser.error("--resume-model requires --resume-normalization")
    return args


def _environment_mapping(payload: dict[str, Any], stage: str) -> dict[str, Any]:
    mapping = dict(payload.get("environment", {}))
    curriculum = payload.get("curriculum", {})
    stage_overrides = curriculum.get(stage, {})
    if not isinstance(stage_overrides, dict):
        raise ValueError(f"curriculum.{stage} must be a mapping")
    mapping.update(stage_overrides)
    return mapping


def _seed_range(payload: dict[str, Any], name: str) -> set[int]:
    ranges = payload.get("seeds", {}).get(name, {})
    if not isinstance(ranges, dict) or "start" not in ranges or "end" not in ranges:
        return set()
    start = int(ranges["start"])
    end = int(ranges["end"])
    if end < start:
        raise ValueError(f"seeds.{name}.end must be >= start")
    return set(range(start, end + 1))


def main() -> int:
    args = _parse_args()
    payload = load_yaml_config(args.config)
    train_seeds, _ = validate_seed_ranges(payload)
    environment_config = residual_environment_config_from_mapping(
        _environment_mapping(payload, args.curriculum_stage)
    )
    sac_config = sac_config_from_mapping(payload.get("sac"))
    if args.total_timesteps is not None:
        sac_config = replace(sac_config, total_timesteps=args.total_timesteps)
    if args.seed is not None:
        sac_config = replace(sac_config, seed=args.seed)
    if train_seeds and sac_config.seed not in train_seeds:
        raise ValueError("Training seed is outside configured seeds.train range")
    output_dir = args.output_dir or (
        PROJECT_ROOT / "output" / "rl" / f"residual_sac_{args.curriculum_stage}_seed_{sac_config.seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    environment_config = replace(
        environment_config,
        artifact_root=output_dir,
        record_episode_artifacts=args.record_training_episodes,
        scene_config=replace(
            environment_config.scene_config,
            simplified=args.simplified or environment_config.scene_config.simplified,
        ),
    )

    retargeting = dict(payload.get("retargeting", {}))
    frames, retarget_metadata, urdf_path = load_or_retarget_frames(
        q_ref_path=args.q_ref_path or retargeting.get("q_ref_path"),
        oakink_hand=args.oakink_hand or retargeting.get("oakink_hand"),
        mano_root=args.mano_root or retargeting.get("mano_root"),
        side=args.side,
        urdf_path=args.urdf or retargeting.get("urdf_path"),
        pose_format=retargeting.get("pose_format", "auto"),
        quat_order=retargeting.get("quat_order", "wxyz"),
        frame_stride=int(retargeting.get("frame_stride", 1)),
        max_frames=retargeting.get("max_frames"),
        keep_global_orient=bool(retargeting.get("keep_global_orient", False)),
        calibration=retargeting.get("calibration", "neutral"),
        retarget_scale=retargeting.get("retarget_scale"),
        retarget_steps=int(retargeting.get("retarget_steps", 200)),
        retarget_lr=float(retargeting.get("retarget_lr", 0.04)),
        smooth_weight=float(retargeting.get("smooth_weight", 1e-3)),
    )
    environment_config = replace(
        environment_config,
        scene_config=replace(environment_config.scene_config, urdf_path=urdf_path),
    )
    seed_everything(sac_config.seed)

    validation_env = build_residual_environment(
        frames,
        environment_config=environment_config,
    )
    try:
        _, validation_info = validation_env.reset(seed=sac_config.seed)
        interface = validation_info["interface"]
        if not args.skip_env_check:
            check_env(validation_env, warn=True, skip_render_check=True)
    finally:
        validation_env.close()

    save_experiment_config(
        output_dir,
        environment_config=environment_config,
        sac_config=sac_config,
        frames=frames,
        retarget_metadata=retarget_metadata,
        extra={
            "curriculum_stage": args.curriculum_stage,
            "interface": interface,
            "source_config": str(args.config),
        },
    )

    def environment_factory():
        return build_residual_environment(
            frames,
            environment_config=environment_config,
        )

    base_vec_env = DummyVecEnv([environment_factory])
    base_vec_env.seed(sac_config.seed)
    if args.resume_normalization is not None:
        vec_env = VecNormalize.load(str(args.resume_normalization), base_vec_env)
        vec_env.training = True
        vec_env.norm_reward = sac_config.normalize_rewards
    else:
        vec_env = VecNormalize(
            base_vec_env,
            norm_obs=sac_config.normalize_observations,
            norm_reward=sac_config.normalize_rewards,
            clip_obs=10.0,
        )

    policy = (
        "MultiInputPolicy"
        if environment_config.observation_mode == "dict"
        else sac_config.policy
    )
    if args.resume_model is not None:
        model = SAC.load(
            str(args.resume_model),
            env=vec_env,
            device=sac_config.device,
        )
    else:
        model = SAC(
            policy,
            vec_env,
            learning_rate=sac_config.learning_rate,
            buffer_size=sac_config.buffer_size,
            batch_size=sac_config.batch_size,
            gamma=sac_config.gamma,
            tau=sac_config.tau,
            learning_starts=sac_config.learning_starts,
            train_freq=sac_config.train_freq,
            gradient_steps=sac_config.gradient_steps,
            ent_coef=sac_config.ent_coef,
            target_entropy=sac_config.target_entropy,
            policy_kwargs={"net_arch": list(sac_config.policy_net_arch)},
            seed=sac_config.seed,
            device=sac_config.device,
            verbose=1,
            tensorboard_log=str(output_dir / "training" / "tensorboard"),
        )
    callback = ResidualTrainingCallback(
        output_dir,
        checkpoint_frequency=sac_config.checkpoint_frequency,
    )
    try:
        model.learn(
            total_timesteps=sac_config.total_timesteps,
            callback=callback,
            progress_bar=True,
            reset_num_timesteps=args.resume_model is None,
        )
    finally:
        vec_env.close()
    print(f"SAC model: {output_dir / 'model' / 'sac_final.zip'}")
    print(f"VecNormalize: {output_dir / 'normalization' / 'vecnormalize.pkl'}")
    print(f"Config: {output_dir / 'config.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())