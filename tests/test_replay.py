import numpy as np
from demos.replay import TOLERANCE, make_env, replay
from demos.scripted import record_scripted


def test_scripted_episode_replays_exactly(tmp_path):
    path = record_scripted(seed=3, folder=tmp_path)
    result = replay(path)
    assert result["recorded_success"] is True    # the scripted lift worked
    assert result["success"] is True              # and so did the replay
    assert result["worst_error"] < TOLERANCE


def test_same_seed_same_cube_different_seed_different_cube():
    a = make_env(seed=1).reset()["cube_pos"]
    b = make_env(seed=1).reset()["cube_pos"]
    c = make_env(seed=2).reset()["cube_pos"]
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_replay_notices_a_changed_action(tmp_path):
    path = record_scripted(seed=3, folder=tmp_path)
    data = dict(np.load(path))
    data["actions"][10, 0] = 1.0                 # push the arm forward at step 10
    bad = tmp_path / "tampered.npz"
    np.savez_compressed(bad, **data)
    assert replay(bad)["worst_error"] > TOLERANCE