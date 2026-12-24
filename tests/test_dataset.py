import numpy as np

from demos.episode import EpisodeRecorder
from policy.dataset import Normalizer, chunk_actions, load_demos

def fake_obs(t):
    """Made-up observations where every number is the step number t."""
    return {"robot0_eef_pos": [t] * 3, "robot0_gripper_qpos": [t] * 2, "cube_pos": [t] * 3, "gripper_to_cube_pos": [t] * 3, "cube_quat": [t] * 4}

def save_fake_episode(folder, success, clutch):
    rec = EpisodeRecorder(seed=0)
    for t, on in enumerate(clutch):
        action = [0.1 * t, 0, 0, 0, 0, 0, 1 if on else -1]
        rec.add(fake_obs(t), action, state=np.zeros(2), clutch=on, timestamp=t)
    rec.save(str(folder), success)

def test_load_demos_drops_clutch_off_steps(tmp_path):
    save_fake_episode(tmp_path, True, clutch=[False, True, True, False])
    obs, actions = load_demos(str(tmp_path))[0]
    assert obs.shape == (2, 11)               # 2 clutch-on steps, 11 numbers each
    assert actions.shape == (2, 4)            # dx, dy, dz, gripper
    assert obs[:, 0].tolist() == [1, 2]       # steps 1 and 2 were kept
    assert actions[:, 3].tolist() == [1, 1]   # gripper is the last column


def test_load_demos_skips_failed_episodes(tmp_path):
    save_fake_episode(tmp_path, True, clutch=[True])
    save_fake_episode(tmp_path, False, clutch=[True])
    save_fake_episode(tmp_path, True, clutch=[True])
    assert len(load_demos(str(tmp_path))) == 2

def test_normalizer_gives_mean_0_std_1():
    data = np.array([[1.0, 10.0], [3.0, 10.0]])   # second column never changes
    norm = Normalizer.fit(data)
    out = norm(data)
    assert np.allclose(out.mean(axis=0), 0)
    assert np.allclose(out[:, 0].std(), 1)
    assert np.all(np.isfinite(out))               # no divide by zero


def test_normalizer_round_trips_through_dict():
    norm = Normalizer.fit(np.random.rand(5, 3))
    copy = Normalizer.from_dict(norm.to_dict())
    x = np.random.rand(2, 3)
    assert np.allclose(norm(x), copy(x))

def test_chunk_actions_looks_ahead_and_repeats_the_last():
    actions = np.array([[1, 10], [2, 20], [3, 30]])
    chunks = chunk_actions(actions, size=2)
    assert chunks.tolist() == [[1, 10, 2, 20], [2, 20, 3, 30], [3, 30, 3, 30]]