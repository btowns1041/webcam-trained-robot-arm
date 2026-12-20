import numpy as np
import pytest
from demos.episode import EpisodeRecorder, load_episode, next_path


def fake_episode(steps=5, seed=7):
    """An episode filled with made-up numbers, so no simulator or webcam is needed."""
    rec = EpisodeRecorder(seed)
    for i in range(steps):
        obs = {"robot0_eef_pos": np.array([0.1, 0.2, 1.0]) + i,
               "cube_pos": np.array([0.0, 0.0, 0.82]) - i}
        action = np.full(7, i / 10)
        state = np.arange(32) * i
        rec.add(obs, action, state, clutch=(i >= 2), timestamp=0.05 * i)
    return rec


def test_save_then_load_gives_the_same_numbers(tmp_path):
    rec = fake_episode()
    path = rec.save(tmp_path, success=True)
    ep = load_episode(path)

    assert ep["seed"] == 7
    assert ep["success"] is True
    assert ep["actions"].shape == (5, 7)
    assert ep["states"].shape == (5, 32)
    np.testing.assert_allclose(ep["actions"][3], np.full(7, 0.3))
    np.testing.assert_allclose(ep["obs"]["robot0_eef_pos"][2], [2.1, 2.2, 3.0])
    np.testing.assert_allclose(ep["obs"]["cube_pos"][4], [-4.0, -4.0, -3.18])
    assert list(ep["clutch"]) == [False, False, True, True, True]
    np.testing.assert_allclose(ep["timestamps"], [0.0, 0.05, 0.1, 0.15, 0.2])


def test_files_are_numbered_in_order(tmp_path):
    first = fake_episode().save(tmp_path, success=True)
    second = fake_episode().save(tmp_path, success=False)
    assert first.endswith("episode_0000.npz")
    assert second.endswith("episode_0001.npz")
    assert load_episode(second)["success"] is False


def test_never_overwrites_an_existing_file(tmp_path):
    old = tmp_path / "episode_0000.npz"
    old.write_bytes(b"keep me")
    path = fake_episode().save(tmp_path, success=True)
    assert path.endswith("episode_0001.npz")
    assert old.read_bytes() == b"keep me"


def test_next_path_makes_the_folder(tmp_path):
    folder = tmp_path / "new" / "folder"
    path = next_path(folder)
    assert folder.is_dir()
    assert path.endswith("episode_0000.npz")


def test_empty_episode_cannot_be_saved(tmp_path):
    with pytest.raises(ValueError):
        EpisodeRecorder(seed=1).save(tmp_path, success=False)


def test_later_changes_do_not_change_what_was_recorded(tmp_path):
    rec = EpisodeRecorder(seed=1)
    action = np.zeros(7)
    rec.add({"cube_pos": np.zeros(3)}, action, np.zeros(32), clutch=True, timestamp=0.0)
    action[0] = 99.0    # change the same array after recording it
    ep = load_episode(rec.save(tmp_path, success=False))
    assert ep["actions"][0, 0] == 0.0