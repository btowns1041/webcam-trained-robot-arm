import argparse
import logging

import numpy as np
from PIL import Image

from demos.replay import make_env
from policy.evaluate import MAX_STEPS, WARMUP_STEPS, choose_actions
from policy.model import load_checkpoint

GIF_PATH = "results/policy_demo.gif"
CROP = (200, 40, 760, 600)      # the part of the 960x720 picture with the arm and table
SIZE = (440, 440)
KEEP_EVERY = 2           # the arm moves 20 times a second, so this keeps 10 pictures a second
EXTRA_STEPS = 20         # keep filming for 1 second after the lift


def film_episode(model, normalizer, seed):
    """Let the policy drive in one new world. Returns (success, pictures)."""
    env = make_env(seed, render=True)
    obs = env.reset()
    for _ in range(WARMUP_STEPS):
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))

    pictures = []
    lifted_at = None
    step = 0
    while step < MAX_STEPS and (lifted_at is None or step < lifted_at + EXTRA_STEPS):
        for action in choose_actions(model, normalizer, obs):
            obs, _, _, _ = env.step(action)
            if step % KEEP_EVERY == 0:
                pixels = env.sim.render(width=960, height=720, camera_name="frontview")[::-1]
                pictures.append(Image.fromarray(pixels).crop(CROP).resize(SIZE, Image.LANCZOS))
            step += 1
            if lifted_at is None and env._check_success():
                lifted_at = step
    env.close()
    return lifted_at is not None, pictures


def main():
    parser = argparse.ArgumentParser(description="Film the trained policy and save it as a GIF.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[4000, 4001])
    args = parser.parse_args()

    logging.getLogger("robosuite_logs").setLevel(logging.WARNING)
    model, normalizer = load_checkpoint("checkpoints/bc.pt")
    pictures = []
    for seed in args.seeds:
        success, new_pictures = film_episode(model, normalizer, seed)
        pictures += new_pictures
        print(f"seed {seed}: {'lifted' if success else 'failed'}, {len(new_pictures)} pictures")

    palette = pictures[len(pictures) // 2].quantize(256)      # one set of colors, so it doesn't flicker
    small = [picture.quantize(palette=palette, dither=Image.Dither.NONE) for picture in pictures]
    small[0].save(GIF_PATH, save_all=True, append_images=small[1:], duration=50 * KEEP_EVERY, loop=0)
    print(f"saved {GIF_PATH}")


if __name__ == "__main__":
    main()
