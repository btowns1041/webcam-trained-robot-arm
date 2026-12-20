import numpy as np
from demos.episode import EpisodeRecorder
from demos.summary import summarize


def save_fake(folder, steps, success, clutch_from):
    rec = EpisodeRecorder(seed=0)
    for i in range(steps):
        rec.add({"cube_pos": np.zeros(3)}, np.zeros(7), np.zeros(32),
                clutch=(i >= clutch_from), timestamp=i / 20)
    rec.save(folder, success)

def test_summary_counts_and_describes_episodes(tmp_path):
    save_fake(tmp_path, steps=40, success=True, clutch_from=10)    # 2 s, clutch on 75%
    save_fake(tmp_path, steps=20, success=False, clutch_from=0)    # 1 s, clutch on 100%
    rows, broken = summarize(tmp_path)

    assert broken == []
    assert [r["steps"] for r in rows] == [40, 20]
    assert [r["seconds"] for r in rows] == [2.0, 1.0]
    assert [r["success"] for r in rows] == [True, False]
    assert rows[0]["clutch"] == 0.75

def test_broken_file_is_reported_not_crashed_on(tmp_path):
    save_fake(tmp_path, steps=5, success=True, clutch_from=0)
    (tmp_path / "episode_0001.npz").write_bytes(b"not a real episode")
    rows, broken = summarize(tmp_path)

    assert len(rows) == 1
    assert len(broken) == 1
    assert broken[0][0] == "episode_0001.npz"