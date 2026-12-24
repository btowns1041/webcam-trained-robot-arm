import ctypes

import numpy as np


class CppPolicy:
    """Runs the policy on my C++ engine: 11 raw observation numbers in, 40 numbers out."""

    def __init__(self, weights="checkpoints/policy.bin", library="build/libengine.dylib"):
        self.lib = ctypes.CDLL(library)
        float_list = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        self.lib.engine_load.argtypes = [ctypes.c_char_p]
        self.lib.engine_run.argtypes = [float_list, float_list]
        self.lib.engine_run.restype = None

        if self.lib.engine_load(str(weights).encode()) != 0:
            raise RuntimeError(f"the C++ engine could not load {weights}")

    
    def __call__(self, obs):
        if obs.shape != (11,):
            raise ValueError(f"expected 11 numbers, got shape {obs.shape}")
        out = np.zeros(40, dtype=np.float32)
        self.lib.engine_run(obs, out)
        return out