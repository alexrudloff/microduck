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
