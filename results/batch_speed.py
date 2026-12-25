import csv
import time

import numpy as np
import torch

from engine.bridge import CppPolicy, MetalPolicy
from policy.model import load_checkpoint

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
ROUNDS = 3                # visit every engine this many times, so a slow moment can't hurt just one
WARMUP_SECONDS = 0.05     # runs we don't count, before each measurement
MEASURE_SECONDS = 0.25    # runs we do count
MIN_RUNS = 15             # even if they take longer than MEASURE_SECONDS
CSV_PATH = "results/batch_speed.csv"


def time_engine(engine, obs):
    """Run engine on the same batch many times. Returns the time of each run in microseconds."""
    stop = time.perf_counter() + WARMUP_SECONDS
    while time.perf_counter() < stop:
        engine(obs)

    times = []
    stop = time.perf_counter() + MEASURE_SECONDS
    while time.perf_counter() < stop or len(times) < MIN_RUNS:
        start = time.perf_counter_ns()
        engine(obs)
        times.append((time.perf_counter_ns() - start) / 1000)
    return times


def winning_sizes(batch_sizes, times, rival_times):
    """The batch sizes where `times` is faster than `rival_times`."""
    return [batch for batch, mine, rival in zip(batch_sizes, times, rival_times) if mine < rival]


def make_engines():
    model, normalizer = load_checkpoint("checkpoints/bc.pt")

    def pytorch_cpu(obs):
        with torch.no_grad():
            return model(torch.from_numpy(normalizer(obs))).numpy()

    engines = {"C++": CppPolicy(), "Metal": MetalPolicy(), "PyTorch CPU": pytorch_cpu}

    if torch.backends.mps.is_available():
        gpu_model = load_checkpoint("checkpoints/bc.pt")[0].to("mps")

        def pytorch_gpu(obs):
            with torch.no_grad():
                return gpu_model(torch.from_numpy(normalizer(obs)).to("mps")).cpu().numpy()

        engines["PyTorch GPU"] = pytorch_gpu
    return engines


def main():
    engines = make_engines()
    data = open("checkpoints/samples.bin", "rb").read()
    samples = np.frombuffer(data, dtype=np.float32, count=1000 * 11, offset=4).reshape(1000, 11)

    print(f"PyTorch CPU threads: {torch.get_num_threads()}, C++ threads: 1")
    print("median microseconds for the whole batch")
    print(f"{'batch':>6}" + "".join(f"{name:>14}" for name in engines))

    medians = {name: [] for name in engines}
    rows = []
    for batch in BATCH_SIZES:
        obs = samples[np.arange(batch) % len(samples)]       # reuse samples when the batch is over 1000
        times = {name: [] for name in engines}
        for _ in range(ROUNDS):
            for name, engine in engines.items():
                times[name] += time_engine(engine, obs)

        for name in engines:
            low, median, high = np.percentile(times[name], [10, 50, 90])
            medians[name].append(median)
            rows.append([batch, name, len(times[name]), f"{median:.2f}", f"{low:.2f}", f"{high:.2f}"])
        print(f"{batch:>6}" + "".join(f"{medians[name][-1]:>14.1f}" for name in engines))

    for rival in engines:
        if rival != "Metal":
            wins = winning_sizes(BATCH_SIZES, medians["Metal"], medians[rival])
            print(f"Metal is faster than {rival} at: {', '.join(map(str, wins)) or 'no size'}")

    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["batch", "engine", "runs", "median_us", "p10_us", "p90_us"])
        writer.writerows(rows)
    print(f"saved {CSV_PATH}")


if __name__ == "__main__":
    main()
