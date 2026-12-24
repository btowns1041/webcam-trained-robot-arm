import numpy as np
import torch

from demos.episode import DEMO_DIR
from policy.dataset import load_demos
from policy.model import load_checkpoint

def write_policy(path, model, normalizer):
    """Save the policy as plain bytes: 3 sizes first, then every number in a fixed order."""
    layers = [model.net[0], model.net[2], model.net[4]]
    sizes = [layers[0].in_features, layers[0].out_features, layers[2].out_features]

    with open(path, "wb") as f:
        f.write(np.array(sizes, dtype=np.int32).tobytes())
        f.write(normalizer.mean.tobytes())
        f.write(normalizer.std.tobytes())
        for layer in layers:
            f.write(layer.weight.detach().numpy().tobytes())
            f.write(layer.bias.detach().numpy().tobytes())

def write_samples(path, model, normalizer, obs):
    """Save how many samples there are, then the raw inputs, then PyTorch's answers."""
    with torch.no_grad():
        answers = model(torch.from_numpy(normalizer(obs))).numpy()

    with open(path, "wb") as f:
        f.write(np.array([len(obs)], dtype=np.int32).tobytes())
        f.write(obs.tobytes())
        f.write(answers.tobytes())

def main():
    model, normalizer = load_checkpoint("checkpoints/bc.pt")
    write_policy("checkpoints/policy.bin", model, normalizer)
    print("saved checkpoints/policy.bin")

    all_obs = np.concatenate([obs for obs, actions in load_demos(DEMO_DIR)])
    picks = np.linspace(0, len(all_obs) - 1, 1000).astype(int)
    write_samples("checkpoints/samples.bin", model, normalizer, all_obs[picks])
    print(f"saved checkpoints/samples.bin, 1000 of {len(all_obs)} demo steps")


if __name__ == "__main__":
    main()