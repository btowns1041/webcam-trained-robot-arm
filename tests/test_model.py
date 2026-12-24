import numpy as np
import torch

from policy.dataset import Normalizer
from policy.model import MLPPolicy, load_checkpoint, save_checkpoint
from policy.train import split_episodes, train


def fake_demos(count, steps=50):
    """Episodes where the right action is easy to learn: action = first 4 obs numbers."""
    rng = np.random.default_rng(0)
    demos = []
    for _ in range(count):
        obs = rng.uniform(-1, 1, size=(steps, 11)).astype(np.float32)
        demos.append((obs, obs[:, :4].copy()))
    return demos

#Testing the network and the checkpoint
def test_model_output_shape():
    model = MLPPolicy(11, 4)
    assert model(torch.zeros(8, 11)).shape == (8, 4)

def test_checkpoint_round_trip(tmp_path):
    model = MLPPolicy(11, 4, hidden=32)
    norm = Normalizer.fit(np.random.rand(10, 11))
    path = tmp_path / "policy.pt"
    save_checkpoint(path, model, norm)

    loaded, loaded_norm = load_checkpoint(path)
    x = torch.rand(3, 11)
    assert torch.allclose(model(x), loaded(x))
    assert np.allclose(norm.mean, loaded_norm.mean)

#Test the split and the training
def test_split_keeps_episodes_whole():
    demos = fake_demos(10)
    train_demos, val_demos = split_episodes(demos, val_count=3, seed=0)
    assert len(train_demos) == 7 and len(val_demos) == 3


def test_training_lowers_the_loss():
    demos = fake_demos(6)
    model, norm, history = train(demos[:5], demos[5:], epochs=30, log_every=0)
    first_train, _ = history[0]
    last_train, last_val = history[-1]
    assert last_train < first_train / 5
    assert last_val < 0.05