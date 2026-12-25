import ctypes

import numpy as np


class EnginePolicy:
    """Runs the policy on one of my engines.

    Takes one raw observation (11,) or a batch (n, 11). Gives back 40 numbers for each.
    """

    def __init__(self, weights, library):
        self.lib = ctypes.CDLL(library)
        float_list = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        self.lib.engine_load.argtypes = [ctypes.c_char_p]
        self.lib.engine_run_batch.argtypes = [float_list, ctypes.c_int, float_list]

        if self.lib.engine_load(str(weights).encode()) != 0:
            raise RuntimeError(f"{library} could not load {weights}")

    def __call__(self, obs):
        if obs.ndim not in (1, 2) or obs.shape[-1] != 11 or obs.size == 0:
            raise ValueError(f"expected 11 numbers per observation, got shape {obs.shape}")
        out = np.zeros(obs.shape[:-1] + (40,), dtype=np.float32)
        if self.lib.engine_run_batch(obs, obs.size // 11, out) != 0:
            raise RuntimeError("the engine could not run")
        return out


class CppPolicy(EnginePolicy):
    """My C++ engine, on one CPU core."""

    def __init__(self, weights="checkpoints/policy.bin", library="build/libengine.dylib"):
        super().__init__(weights, library)


class MetalPolicy(EnginePolicy):
    """My Metal engine, on the GPU."""

    def __init__(self, weights="checkpoints/policy.bin", library="build/libengine_gpu.dylib"):
        super().__init__(weights, library)
