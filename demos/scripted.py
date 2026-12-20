import numpy as np

from demos.episode import EpisodeRecorder
from demos.replay import RATE_HZ, make_env

SCRIPTED_DIR = "/Users/brandont/AI_Projects/arm-by-hand/data/demos/scripted"


def record_scripted(seed, folder):
    """Let the computer do a Lift by itself, record it, and save it. Returns the file path."""
    env = make_env(seed)
    obs = env.reset()
    rec = EpisodeRecorder(seed)

    cube = obs["cube_pos"].copy()
    plan = [  # (where the gripper should go, gripper: -1 open / +1 closed, how many steps)
        (cube + [0, 0, 0.10], -1.0, 40),   # above the cube
        (cube,                -1.0, 30),   # down around it
        (cube,                 1.0, 15),   # close the fingers
        (cube + [0, 0, 0.15],  1.0, 30),   # lift
    ]
    for target, gripper, steps in plan:
        for _ in range(steps):
            action = np.zeros(7)
            action[0:3] = np.clip((target - obs["robot0_eef_pos"]) * 10, -0.5, 0.5)
            action[6] = gripper
            rec.add(obs, action, env.sim.get_state().flatten(), clutch=True,
                    timestamp=len(rec) / RATE_HZ)
            obs, reward, done, info = env.step(action)

    success = bool(env._check_success())
    env.close()
    return rec.save(folder, success)


def main():
    for seed in range(3):
        path = record_scripted(seed, SCRIPTED_DIR)
        print("saved", path)


if __name__ == "__main__":
    main()