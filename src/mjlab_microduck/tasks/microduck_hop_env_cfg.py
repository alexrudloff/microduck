"""Repeated single-foot hops on flat ground."""

from copy import deepcopy

from mjlab.managers import RewardTermCfg

from . import mdp
from .microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg


def make_microduck_hop_env_cfg(side: str, play: bool = False):
    foot = ("left", "right").index(side)  # feet_ground_contact sensor order
    cfg = make_microduck_velocity_env_cfg(play=play)
    cfg.events.pop("push_robot", None)
    for key in ("standing_envs", "head_pose_range", "body_pose_range",
                "head_pose_bias_weight", "action_rate_weight"):
        cfg.curriculum.pop(key, None)
    twist = cfg.commands["twist"]
    twist.rel_standing_envs = 1.0
    twist.rel_turn_in_place_envs = 0.0
    for key in ("head_pose", "body_pose"):
        cfg.commands[key].zero_command_prob = 1.0
    for key in ("pose", "air_time", "foot_clearance", "foot_swing_height", "head_pose_bias"):
        cfg.rewards.pop(key)
    cfg.rewards["track_linear_velocity"].weight = 0.5
    cfg.rewards["track_angular_velocity"].weight = 0.25
    cfg.rewards["head_pose_tracking"].weight = 0.25
    cfg.rewards["action_rate_l2"].weight = -0.025
    cfg.rewards["hop_skill"] = RewardTermCfg(
        func=mdp.HopCurriculum, weight=1.0, params={"foot": foot, "training": not play}
    )
    cfg.rewards["hop_landing"] = RewardTermCfg(func=mdp.hop_landing, weight=35.0, params={"foot": foot})
    return cfg


def hop_runner_cfg(side: str):
    cfg = deepcopy(MicroduckRlCfg)
    cfg.experiment_name = cfg.run_name = f"hop_{side}"
    cfg.algorithm.symmetry_cfg = None
    cfg.logger = "tensorboard"
    cfg.save_interval = 25
    cfg.max_iterations = 5000
    return cfg
