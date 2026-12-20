import os

import numpy as np

DEMO_DIR = "/Users/brandont/AI_Projects/arm-by-hand/data/demos/lift"


class EpisodeRecorder:
    """Collects one episode step by step, then writes it to one .npz file."""

    def __init__(self, seed):
        self.seed = seed        # the number that sets where the cube starts
        self.obs = {}           # observation name -> list with one array per step
        self.actions = []
        self.states = []
        self.clutch = []
        self.timestamps = []

    def add(self, obs, action, state, clutch, timestamp):
        """Record one step: what the robot saw, then what it was told to do."""
        for name, value in obs.items():
            self.obs.setdefault(name, []).append(np.array(value, copy=True))
        self.actions.append(np.array(action, dtype=float, copy=True))
        self.states.append(np.array(state, copy=True))
        self.clutch.append(bool(clutch))
        self.timestamps.append(float(timestamp))

    def __len__(self):
        return len(self.actions)

    def save(self, folder, success):
        """Write the episode to the next free file in folder. Returns the path."""
        if len(self) == 0:
            raise ValueError("nothing to save: the episode has no steps")
        for name, values in self.obs.items():
            if len(values) != len(self):
                raise ValueError(f"obs '{name}' has {len(values)} steps, expected {len(self)}")

        arrays = {
            "seed": np.array(self.seed),
            "success": np.array(bool(success)),
            "actions": np.array(self.actions),
            "states": np.array(self.states),
            "clutch": np.array(self.clutch),
            "timestamps": np.array(self.timestamps),
        }
        for name, values in self.obs.items():
            arrays["obs/" + name] = np.array(values)

        path = next_path(folder)
        with open(path, "xb") as f:    # "x" = create a new file, never overwrite one
            np.savez_compressed(f, **arrays)
        return path


def next_path(folder):
    """The first episode_XXXX.npz name in folder that is not taken yet."""
    os.makedirs(folder, exist_ok=True)
    i = 0
    while True:
        path = os.path.join(folder, f"episode_{i:04d}.npz")
        if not os.path.exists(path):
            return path
        i += 1


def load_episode(path):
    """Read one episode file back into a dict. Observations go under episode["obs"]."""
    episode = {"obs": {}}
    with np.load(path) as data:
        for key in data.files:
            if key.startswith("obs/"):
                episode["obs"][key[len("obs/"):]] = data[key]
            else:
                episode[key] = data[key]
    episode["seed"] = int(episode["seed"])
    episode["success"] = bool(episode["success"])
    return episode