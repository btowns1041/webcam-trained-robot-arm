import random
import pytest
from control.filters import OneEuro

DT = 1 / 30   # time between frames at 30 FPS


def test_first_value_passes_through():
    f = OneEuro()
    assert f.update(0.5, t=0.0) == 0.5


def test_constant_input_stays_constant():
    f = OneEuro(min_cutoff=1.0, beta=5.0)
    for i in range(50):
        out = f.update(0.5, t=i * DT)
    assert out == pytest.approx(0.5)


def test_still_hand_is_steady():
    random.seed(0)
    f = OneEuro(min_cutoff=1.0, beta=5.0)
    raw, smooth = [], []
    for i in range(90):
        x = 0.5 + random.uniform(-0.005, 0.005)   # a still hand with jitter
        raw.append(x)
        smooth.append(f.update(x, t=i * DT))
    raw_range = max(raw[30:]) - min(raw[30:])
    smooth_range = max(smooth[30:]) - min(smooth[30:])
    assert smooth_range < raw_range / 2


def test_beta_reduces_lag_when_moving():
    still_tuned = OneEuro(min_cutoff=1.0, beta=0.0)
    speed_aware = OneEuro(min_cutoff=1.0, beta=5.0)
    for i in range(30):
        x = i * DT * 1.0   # moving steadily at 1 unit per second
        a = still_tuned.update(x, t=i * DT)
        b = speed_aware.update(x, t=i * DT)
    assert abs(x - b) < abs(x - a) / 2


def test_same_timestamp_twice_does_not_crash():
    f = OneEuro()
    f.update(0.5, t=1.0)
    assert f.update(0.6, t=1.0) == 0.5