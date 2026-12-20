import argparse
import os

import cv2
import numpy as np
import robosuite

from demos.episode import DEMO_DIR, load_episode

RATE_HZ = 20
TOLERANCE = 0.0001   # meters (0.1 mm): replays should match exactly, this allows for rounding


def make_env(seed, render=False):
    """The Lift world. Recording and replay both use this, so their settings always match."""
    return robosuite.make("Lift", robots="Panda", has_renderer=False,
                          has_offscreen_renderer=render, use_camera_obs=False,
                          control_freq=RATE_HZ, horizon=100000, seed=seed)


def show_frame(env):
    image = env.sim.render(width=640, height=480, camera_name="frontview")
    image = cv2.cvtColor(image[::-1], cv2.COLOR_RGB2BGR)
    cv2.imshow("replay", image)
    cv2.waitKey(1000 // RATE_HZ)   # also waits 50 ms, so it plays at real speed


def replay(path, show=False):
    """Run an episode's actions again and measure how far it strays from the recording."""
    ep = load_episode(path)
    env = make_env(ep["seed"], render=show)
    obs = env.reset()

    worst = 0.0
    for t, action in enumerate(ep["actions"]):
        # before each step, the world should look exactly like it did when recording
        for name in ("robot0_eef_pos", "cube_pos"):
            error = np.linalg.norm(obs[name] - ep["obs"][name][t])
            worst = max(worst, error)
        obs, reward, done, info = env.step(action)
        if show:
            show_frame(env)

    success = bool(env._check_success())
    env.close()
    return {"steps": len(ep["actions"]), "worst_error": worst,
            "success": success, "recorded_success": ep["success"]}


def episode_paths(path):
    """A single file, or every .npz file in a folder, in order."""
    if os.path.isdir(path):
        names = sorted(name for name in os.listdir(path) if name.endswith(".npz"))
        return [os.path.join(path, name) for name in names]
    return [path]


def main():
    parser = argparse.ArgumentParser(description="Replay saved demos and check they match the recording.")
    parser.add_argument("path", nargs="?", default=DEMO_DIR, help="an episode file, or a folder of them")
    parser.add_argument("--show", action="store_true", help="watch the replay in a window")
    args = parser.parse_args()

    if not os.path.exists(args.path):
        print(f"not found: {args.path}")
        return
    paths = episode_paths(args.path)
    if not paths:
        print(f"no episodes in {args.path}")
        return

    good = 0
    for path in paths:
        r = replay(path, show=args.show)
        ok = r["worst_error"] < TOLERANCE and r["success"] == r["recorded_success"]
        good += ok
        print(f"{os.path.basename(path)}: {r['steps']} steps, worst error {100 * r['worst_error']:.4f} cm, "
              f"success recorded {r['recorded_success']} / replayed {r['success']}  "
              f"{'OK' if ok else 'MISMATCH'}")
    print(f"{good}/{len(paths)} episodes replay correctly")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()