import subprocess

import numpy as np
import pytest
import torch

from engine.bridge import CppPolicy
from engine.export import write_policy
from policy.dataset import Normalizer
from policy.model import MLPPolicy


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    """Compile the C++ library once, for every test in this file."""
    path = tmp_path_factory.mktemp("build") / "libengine.dylib"
    subprocess.run(["clang++", "-std=c++17", "-O2", "-shared", "engine/bridge.cpp", "-o", str(path)], check=True)
    return path

def test_python_gets_the_same_answer_from_cpp(library, tmp_path):
    torch.manual_seed(0)
    model = MLPPolicy(11, 40)
    normalizer = Normalizer(np.full(11, 0.5), np.full(11, 2.0))
    write_policy(tmp_path / "policy.bin", model, normalizer)
    policy = CppPolicy(tmp_path / "policy.bin", library)

    obs = np.linspace(-1, 1, 11, dtype=np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(normalizer(obs))).numpy()
    assert np.allclose(policy(obs), expected, rtol=0, atol=1e-5)

def test_bad_inputs_give_python_errors(library, tmp_path):
    with pytest.raises(RuntimeError):
        CppPolicy(tmp_path / "missing.bin", library)

    write_policy(tmp_path / "policy.bin", MLPPolicy(11, 40), Normalizer(np.zeros(11), np.ones(11)))
    policy = CppPolicy(tmp_path / "policy.bin", library)
    with pytest.raises(ValueError):
        policy(np.zeros(5, dtype=np.float32))


def test_a_batch_gives_the_same_answers_as_one_at_a_time(library, tmp_path):
    torch.manual_seed(0)
    write_policy(tmp_path / "policy.bin", MLPPolicy(11, 40), Normalizer(np.zeros(11), np.ones(11)))
    policy = CppPolicy(tmp_path / "policy.bin", library)

    obs = np.random.default_rng(0).uniform(-1, 1, (5, 11)).astype(np.float32)
    batch = policy(obs)
    assert batch.shape == (5, 40)
    assert np.array_equal(batch, np.stack([policy(row) for row in obs]))
