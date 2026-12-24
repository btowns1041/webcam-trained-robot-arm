import subprocess

import numpy as np
import pytest
import torch

from engine.export import write_policy, write_samples
from policy.dataset import Normalizer
from policy.model import MLPPolicy

@pytest.fixture(scope="module")
def parity_program(tmp_path_factory):
    """Compile the C++ parity program once, for every test in this file."""
    program = tmp_path_factory.mktemp("build") / "parity"
    subprocess.run(["clang++", "-std=c++17", "-O2", "-Wall", "engine/parity.cpp", "-o", str(program)], check=True)
    return program

def run_parity(program, folder, change_answers=0.0):
    """Write a random policy and its answers into folder, then let C++ check them."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = MLPPolicy(11, 40)
    normalizer = Normalizer(rng.uniform(-1, 1, 11), rng.uniform(0.5, 2, 11))
    obs = rng.uniform(-1, 1, (200, 11)).astype(np.float32)

    (folder / "checkpoints").mkdir()
    write_policy(folder / "checkpoints/policy.bin", model, normalizer)
    with torch.no_grad():
        model.net[4].bias[-1] += change_answers
    write_samples(folder / "checkpoints/samples.bin", model, normalizer, obs)
    return subprocess.run([str(program)], cwd=folder, capture_output=True, text=True)

def test_cpp_matches_pytorch(parity_program, tmp_path):
    result = run_parity(parity_program, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr


def test_cpp_notices_a_small_mistake(parity_program, tmp_path):
    result = run_parity(parity_program, tmp_path, change_answers=0.001)
    assert result.returncode == 1
    assert "FAIL" in result.stdout