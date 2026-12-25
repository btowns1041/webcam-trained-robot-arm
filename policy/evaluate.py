import argparse
import logging

import numpy as np
import torch

from demos.replay import make_env, show_frame
from engine.bridge import CppPolicy, MetalPolicy
from engine.export import write_policy
from policy.dataset import OBS_KEYS
from policy.model import load_checkpoint

FIRST_SEED = 1000     # none of the demos used seeds near here, so every cube position is new
MAX_STEPS = 400       # 20 seconds at 20 Hz, then the try counts as a failure
WARMUP_STEPS = 15     # open the gripper first, like the demos did before the clutch went on

def choose_actions(model, normalizer, obs):
    """What the robot sees -> its plan: one row of 7 numbers for each step ahead."""
    x = np.concatenate([obs[key] for key in OBS_KEYS]).astype(np.float32)
    with torch.no_grad():
        out = model(torch.from_numpy(normalizer(x))).numpy().reshape(-1, 4)

    actions = np.zeros((len(out), 7))                      # rotation (3:6) stays 0
    actions[:, :3] = np.clip(out[:, :3], -1, 1)
    actions[:, 6] = np.where(out[:, 3] > 0, 1.0, -1.0)     # fully close or fully open
    return actions

def run_episode(model, normalizer, seed, show=False, max_steps=MAX_STEPS):
    """Let the policy drive in one new world. Returns (success, steps used)."""
    env = make_env(seed, render=show)
    obs = env.reset()

    open_gripper = np.array([0, 0, 0, 0, 0, 0, -1.0])
    for _ in range(WARMUP_STEPS):
        obs, reward, done, info = env.step(open_gripper)

    success = False
    steps = 0
    while steps < max_steps and not success:
        for action in choose_actions(model, normalizer, obs):
            obs, reward, done, info = env.step(action)
            steps += 1
            success = bool(env._check_success())
            if show:
                show_frame(env)
            if success or steps == max_steps:
                break
    env.close()
    return success, steps    

def main():
    parser = argparse.ArgumentParser(description="Measure how often a trained policy lifts the cube.")
    parser.add_argument("checkpoint", nargs="?", default="checkpoints/bc.pt")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--first-seed", type=int, default=FIRST_SEED)
    parser.add_argument("--show", action="store_true", help="watch the policy in a window")
    parser.add_argument("--engine", choices=["pytorch", "cpp", "metal"], default="pytorch", help="what runs the network")
    args = parser.parse_args()

    logging.getLogger("robosuite_logs").setLevel(logging.WARNING)   # hide a long line per world
    model, normalizer = load_checkpoint(args.checkpoint)
    if args.engine != "pytorch":
        write_policy("checkpoints/policy.bin", model, normalizer)   # so my engine uses this checkpoint
        engine = CppPolicy() if args.engine == "cpp" else MetalPolicy()
        model = lambda x: torch.from_numpy(engine(x.numpy()))
        normalizer = lambda x: x             # my engines do this step themselves

    wins = 0
    for seed in range(args.first_seed, args.first_seed + args.episodes):
        success, steps = run_episode(model, normalizer, seed, show=args.show)
        wins += success
        print(f"seed {seed}: {'lifted' if success else 'failed'} after {steps} steps")
    print(f"success rate: {wins}/{args.episodes} = {100 * wins / args.episodes:.0f}%")


if __name__ == "__main__":
    main()