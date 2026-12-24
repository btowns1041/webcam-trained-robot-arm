import torch
from torch import nn

from policy.dataset import Normalizer

class MLPPolicy(nn.Module):
    """A small neural net: 11 observation numbers in, its next actions out, 4 numbers each."""
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, obs):
        return self.net(obs)

def save_checkpoint(path, model, normalizer):
    #Save the weights plus everything needed to rebuild and use the model.
    torch.save({
        "state_dict": model.state_dict(),
        "obs_dim": model.net[0].in_features,
        "act_dim": model.net[-1].out_features,
        "hidden": model.net[0].out_features,
        "normalizer": normalizer.to_dict(),
    }, path)


def load_checkpoint(path):
    """Rebuild the model and its normalizer from a saved file."""
    ckpt = torch.load(path)
    model = MLPPolicy(ckpt["obs_dim"], ckpt["act_dim"], ckpt["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, Normalizer.from_dict(ckpt["normalizer"])