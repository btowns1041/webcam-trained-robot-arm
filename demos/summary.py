import argparse
import os

import numpy as np

from demos.episode import DEMO_DIR, load_episode
from demos.replay import RATE_HZ, episode_paths

def describe(path):
    """The facts about one episode file, for one row of the table."""
    ep = load_episode(path)
    steps = len(ep["actions"])
    return {
        "name": os.path.basename(path),
        "steps": steps,
        "seconds": steps / RATE_HZ,
        "success": ep["success"],
        "clutch": float(np.mean(ep["clutch"])),   # share of steps with the clutch on
    }

def summarize(folder):
    """Describe every episode in a folder. Files that can't be read go in a separate list."""
    rows = []
    broken = []
    for path in episode_paths(folder):
        try:
            rows.append(describe(path))
        except Exception as error:
            broken.append((os.path.basename(path), str(error)))
    return rows, broken

def main():
    parser = argparse.ArgumentParser(description="Summarize a folder of saved demos.")
    parser.add_argument("folder", nargs="?", default=DEMO_DIR)
    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        print(f"not a folder: {args.folder}")
        return
    rows, broken = summarize(args.folder)

    print(f"{'episode':<18}{'steps':>7}{'seconds':>9}{'success':>9}{'clutch on':>11}")
    for r in rows:
        print(f"{r['name']:<18}{r['steps']:>7}{r['seconds']:>9.1f}"
              f"{'yes' if r['success'] else 'no':>9}{r['clutch']:>11.0%}")

    for name, error in broken:
        print(f"WARNING: could not read {name}: {error}")

    if not rows:
        print("no episodes")
        return
    wins = sum(r["success"] for r in rows)
    seconds = [r["seconds"] for r in rows]
    print()
    print(f"{len(rows)} episodes, {wins} successful ({wins / len(rows):.0%})")
    print(f"length: average {np.mean(seconds):.1f} s, shortest {min(seconds):.1f} s, longest {max(seconds):.1f} s")
    print(f"total: {sum(seconds) / 60:.1f} minutes of demos")


if __name__ == "__main__":
    main()