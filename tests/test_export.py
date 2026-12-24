import numpy as np
import torch

from engine.export import write_policy, write_samples
from policy.dataset import Normalizer
from policy.model import MLPPolicy

def small_policy():
    """A tiny policy: 3 inputs, 5 neurons in each hidden layer, 2 outputs."""
    return MLPPolicy(3, 2, hidden=5), Normalizer([1, 2, 3], [4, 5, 6])

def test_policy_file_layout(tmp_path):
    model, normalizer = small_policy()
    path = tmp_path / "policy.bin"
    write_policy(path, model, normalizer)

    data = path.read_bytes()
    sizes = np.frombuffer(data, dtype=np.int32, count=3)
    numbers = np.frombuffer(data, dtype=np.float32, offset=12)

    assert sizes.tolist() == [3, 5, 2]
    assert numbers[:6].tolist() == [1, 2, 3, 4, 5, 6]
    assert len(numbers) == 6 + (15 + 5) + (25 + 5) + (10 + 2)
    assert np.array_equal(numbers[6:21].reshape(5, 3), model.net[0].weight.detach().numpy())
    assert np.array_equal(numbers[-2:], model.net[4].bias.detach().numpy())

def test_samples_file_layout(tmp_path):
    model, normalizer = small_policy()
    obs = np.random.default_rng(0).random((7, 3), dtype=np.float32)
    path = tmp_path / "samples.bin"
    write_samples(path, model, normalizer, obs)

    data = path.read_bytes()
    numbers = np.frombuffer(data, dtype=np.float32, offset=4)
    with torch.no_grad():
        expected = model(torch.from_numpy(normalizer(obs))).numpy()

    assert np.frombuffer(data, dtype=np.int32, count=1)[0] == 7
    assert np.array_equal(numbers[:21].reshape(7, 3), obs)
    assert np.array_equal(numbers[21:].reshape(7, 2), expected)