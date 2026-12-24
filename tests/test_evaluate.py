import numpy as np
import torch

from policy.dataset import Normalizer
from policy.evaluate import choose_action, run_episode

NO_SCALING = Normalizer(np.zeros(11), np.ones(11))


def fake_model(output):
    """A stand-in for the network that always gives the same answer."""
    return lambda obs: torch.tensor(output)


def fake_obs():
    return {"robot0_eef_pos": np.zeros(3), "robot0_gripper_qpos": np.zeros(2),
            "cube_pos": np.zeros(3), "gripper_to_cube_pos": np.zeros(3)}

def test_action_is_clipped_and_rotation_is_zero():
    action = choose_action(fake_model([0.5, -3.0, 2.0, 0.2]), NO_SCALING, fake_obs())
    assert action.tolist() == [0.5, -1, 1, 0, 0, 0, 1]


def test_negative_gripper_output_opens():
    action = choose_action(fake_model([0.0, 0.0, 0.0, -0.1]), NO_SCALING, fake_obs())
    assert action[6] == -1

def test_doing_nothing_fails_and_stops_at_the_limit():
    still = fake_model([0.0, 0.0, 0.0, -1.0])
    success, steps = run_episode(still, NO_SCALING, seed=1000, max_steps=10)
    assert success is False
    assert steps == 10