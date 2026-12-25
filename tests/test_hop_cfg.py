from types import SimpleNamespace

import pytest
import torch

from mjlab_microduck.tasks.microduck_hop_env_cfg import make_microduck_hop_env_cfg


@pytest.mark.parametrize("side,foot", [("left", 0), ("right", 1)])
def test_only_stable_same_foot_landing_scores(side, foot):
    reward = make_microduck_hop_env_cfg(side).rewards["hop_landing"]
    assert reward.params["foot"] == foot and reward.weight > 0
    # Valid, spawn, two-foot launch, chatter, paid already, tipped, wrong foot.
    feet = SimpleNamespace(
        current_contact_time=torch.tensor([[.04, 0.]] * 4 + [[.08, 0.], [.04, 0.], [0., .04]]),
        last_air_time=torch.tensor([[.08, 0.]] * 3 + [[.02, 0.]] + [[.08, 0.]] * 3),
        current_air_time=torch.tensor([[0., .2]] * 2 + [[0., .12]] + [[0., .2]] * 3 + [[.2, 0.]]),
        last_contact_time=torch.tensor([[.1, .1], [0., 0.]] + [[.1, .1]] * 5),
    )
    if foot:
        for key, value in vars(feet).items():
            setattr(feet, key, value.flip(1))
    gravity = torch.tensor([[0., 0., -1.]] * 7)
    gravity[5, 2] = 0.
    scene = {"robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=gravity))}
    scene = type("Scene", (dict,), {"sensors": {"feet_ground_contact": SimpleNamespace(data=feet)}})(scene)
    scores = reward.func(SimpleNamespace(scene=scene, step_dt=.02), **reward.params)
    assert scores[0] > 0
    assert torch.count_nonzero(scores[1:]) == 0


def test_hop_progression_and_streak():
    from mjlab_microduck.tasks.mdp import HopCurriculum

    zeros = torch.zeros
    feet = SimpleNamespace(current_air_time=zeros(16, 2), current_contact_time=zeros(16, 2),
                           last_air_time=zeros(16, 2), last_contact_time=zeros(16, 2),
                           force=zeros(16, 2, 3))
    robot = SimpleNamespace(projected_gravity_b=zeros(16, 3), root_link_pos_w=zeros(16, 3),
                            root_link_lin_vel_w=zeros(16, 3))
    class Scene(dict):
        sensors = {"feet_ground_contact": SimpleNamespace(data=feet)}
        env_origins = zeros(16, 3)

    env = SimpleNamespace(scene=Scene(robot=SimpleNamespace(data=robot)), device="cpu",
                          num_envs=16, step_dt=.02, common_step_counter=24)
    skill = HopCurriculum(None, env)
    robot.projected_gravity_b[:, 2] = -1
    feet.current_contact_time[:, 0] = .2
    feet.current_air_time[:, 1] = 3
    feet.last_contact_time[:, 0] = .2
    skill.hold[0] = 99
    skill(env, 0, True)
    assert skill.stage == 0
    skill.hold[1] = 99
    skill(env, 0, True)
    assert skill.stage == 1
    skill.reset()
    for height in (.10, .115, .13, .115, .13):
        robot.root_link_pos_w[:, 2] = height
        skill(env, 0, True)
    assert skill.stage == 2
    for _ in range(3):
        feet.current_contact_time[:, 0] = 0
        feet.current_air_time[:, 0] = .08
        skill(env, 0, True)
        feet.current_air_time[:, 0] = 0
        feet.last_air_time[:, 0] = .08
        feet.current_contact_time[:, 0] = .04
        skill(env, 0, True)
    assert skill.stage == 4 and skill.chain.min() == 3
    feet.current_air_time[:, 1] = 0
    skill(env, 0, False)
    assert not skill.chain.any()
