import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from engine.bridge import MetalPolicy
from engine.export import write_policy, write_samples
from policy.dataset import Normalizer
from policy.model import MLPPolicy

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Metal only runs on a Mac")

BUILD = ["clang++", "-std=c++17", "-O2", "-fobjc-arc", "-Wall", "-framework", "Metal", "-framework", "Foundation"]


@pytest.fixture(scope="module")
def build_folder(tmp_path_factory):
    """Compile the GPU library and the GPU parity program once, for every test in this file."""
    folder = tmp_path_factory.mktemp("build")
    subprocess.run(BUILD + ["-shared", "engine/bridge_gpu.mm", "-o", str(folder / "libengine_gpu.dylib")], check=True)
    subprocess.run(BUILD + ["engine/parity_gpu.mm", "-o", str(folder / "parity_gpu")], check=True)
    return folder


def random_policy():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = MLPPolicy(11, 40)
    normalizer = Normalizer(rng.uniform(-1, 1, 11), rng.uniform(0.5, 2, 11))
    obs = rng.uniform(-1, 1, (200, 11)).astype(np.float32)
    return model, normalizer, obs


@pytest.fixture
def metal_policy(build_folder, tmp_path):
    model, normalizer, obs = random_policy()
    write_policy(tmp_path / "policy.bin", model, normalizer)
    return MetalPolicy(tmp_path / "policy.bin", build_folder / "libengine_gpu.dylib")


@pytest.mark.parametrize("batch", [1, 7, 200])
def test_a_batch_matches_pytorch(metal_policy, batch):
    model, normalizer, obs = random_policy()
    with torch.no_grad():
        expected = model(torch.from_numpy(normalizer(obs[:batch]))).numpy()
    assert np.allclose(metal_policy(obs[:batch]), expected, rtol=0, atol=1e-5)


def test_one_observation_gives_40_numbers(metal_policy):
    obs = random_policy()[2]
    assert metal_policy(obs[0]).shape == (40,)
    assert np.allclose(metal_policy(obs[0]), metal_policy(obs)[0], rtol=0, atol=1e-5)


def test_a_broken_input_is_not_hidden(metal_policy):
    obs = np.zeros(11, dtype=np.float32)
    obs[2] = np.nan
    assert np.isnan(metal_policy(obs)).all()


def test_bad_inputs_give_python_errors(metal_policy, build_folder, tmp_path):
    with pytest.raises(RuntimeError):
        MetalPolicy(tmp_path / "missing.bin", build_folder / "libengine_gpu.dylib")
    with pytest.raises(ValueError):
        metal_policy(np.zeros(5, dtype=np.float32))


@pytest.mark.parametrize("change, passes", [(0.0, True), (0.001, False)])
def test_parity_program(build_folder, tmp_path, change, passes):
    """The parity program passes on PyTorch's real answers and fails on slightly wrong ones."""
    model, normalizer, obs = random_policy()
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "engine").mkdir()
    shutil.copy("engine/layer.metal", tmp_path / "engine")
    write_policy(tmp_path / "checkpoints/policy.bin", model, normalizer)
    with torch.no_grad():
        model.net[4].bias[-1] += change
    write_samples(tmp_path / "checkpoints/samples.bin", model, normalizer, obs)
    result = subprocess.run([str(build_folder / "parity_gpu")], cwd=tmp_path, capture_output=True, text=True)
    assert (result.returncode == 0) == passes, result.stdout + result.stderr
    assert ("PASS" if passes else "FAIL") in result.stdout
