import numpy as np
import torch

from policy.dataset import Normalizer
from policy.evaluate import choose_actions, run_episode

NO_SCALING = Normalizer(np.zeros(11), np.ones(11))


def fake_model(output):
    """A stand-in for the network that always gives the same answer."""
    return lambda obs: torch.tensor(output)


def fake_obs():
    return {"robot0_eef_pos": np.zeros(3), "robot0_gripper_qpos": np.zeros(2),
            "cube_pos": np.zeros(3), "gripper_to_cube_pos": np.zeros(3)}

def test_action_is_clipped_and_rotation_is_zero():
    actions = choose_actions(fake_model([0.5, -3.0, 2.0, 0.2]), NO_SCALING, fake_obs())
    assert actions.tolist() == [[0.5, -1, 1, 0, 0, 0, 1]]


def test_a_chunk_becomes_one_row_per_step():
    two_steps = [0.1, 0.0, 0.0, 1.0,   0.2, 0.0, 0.0, -1.0]
    actions = choose_actions(fake_model(two_steps), NO_SCALING, fake_obs())
    assert actions.shape == (2, 7)
    assert np.allclose(actions[:, 0], [0.1, 0.2])
    assert actions[:, 6].tolist() == [1, -1]       # close first, then open

def test_doing_nothing_fails_and_stops_at_the_limit():
    still = fake_model([0.0, 0.0, 0.0, -1.0])
    success, steps = run_episode(still, NO_SCALING, seed=1000, max_steps=10)
    assert success is False
    assert steps == 10