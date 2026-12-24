import os

import numpy as np

from demos.episode import load_episode

# What the policy sees: where the hand is, how open the fingers are, where the cube is,
# and the arrow from the hand to the cube. 3 + 2 + 3 + 3 = 11 numbers per step.
OBS_KEYS = ["robot0_eef_pos", "robot0_gripper_qpos", "cube_pos", "gripper_to_cube_pos"]

# What the policy does: move x, y, z and open/close. Rotation (3:6) is always 0, so it is left out.
ACTION_DIMS = [0, 1, 2, 6]

# One episode into pairs
def episode_pairs(ep):
    """One episode -> (obs, actions) arrays, keeping only steps where the clutch was on."""
    obs = np.concatenate([ep["obs"][key] for key in OBS_KEYS], axis=1)
    actions = ep["actions"][:, ACTION_DIMS]
    keep = ep["clutch"].astype(bool)
    return obs[keep].astype(np.float32), actions[keep].astype(np.float32)

# Load the whole folder
def load_demos(folder):
    """Every successful episode in folder, as a list of (obs, actions) pairs, one per episode."""
    names = sorted(name for name in os.listdir(folder) if name.endswith(".npz"))
    demos = []
    for name in names:
        ep = load_episode(os.path.join(folder, name))
        if ep["success"]:
            demos.append(episode_pairs(ep))
    return demos

def chunk_actions(actions, size):
    """For every step, that step's action and the ones after it, size in total, in one row."""
    padded = np.concatenate([actions, np.repeat(actions[-1:], size - 1, axis=0)])
    return np.stack([padded[t:t + size].reshape(-1) for t in range(len(actions))])

class Normalizer:
    """Shifts and scales each observation number so it has mean 0 and spread 1."""

    def __init__(self, mean, std):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    @classmethod
    def fit(cls, data):
        std = data.std(axis=0)
        return cls(data.mean(axis=0), np.maximum(std, 1e-6)) # never divide by 0
    
    def __call__(self, x):
        return (x - self.mean) / self.std 

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(d["mean"], d["std"])
