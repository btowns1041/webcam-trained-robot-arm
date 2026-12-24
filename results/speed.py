import time

import numpy as np
import torch

from engine.bridge import CppPolicy
from policy.model import load_checkpoint

WARMUP = 1000      # runs we don't count, so everything is loaded and up to speed
RUNS = 10000       # runs we do count

def time_policy(policy, inputs):
    """Run policy many times. Returns the time of each run in microseconds."""
    for i in range(WARMUP):
        policy(inputs[i % len(inputs)])

    times = []
    for i in range(RUNS):
        obs = inputs[i % len(inputs)]
        start = time.perf_counter_ns()
        policy(obs)
        times.append((time.perf_counter_ns() - start) / 1000)
    return np.array(times)

def main():
    model, normalizer = load_checkpoint("checkpoints/bc.pt")

    def pytorch_policy(obs):
        with torch.no_grad():
            return model(torch.from_numpy(normalizer(obs))).numpy()

    data = open("checkpoints/samples.bin", "rb").read()
    inputs = np.frombuffer(data, dtype=np.float32, count=1000 * 11, offset=4).reshape(1000, 11)

    print(f"PyTorch threads: {torch.get_num_threads()}")
    for name, policy in [("PyTorch", pytorch_policy), ("C++", CppPolicy())]:
        times = time_policy(policy, inputs)
        print(f"{name:8s} median {np.median(times):6.1f} us   slowest 1% above {np.percentile(times, 99):6.1f} us")


if __name__ == "__main__":
    main()