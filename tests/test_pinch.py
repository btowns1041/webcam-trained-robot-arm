import pytest
from control.filters import pinch_ratio, Pinch


def make_hand(gap, size, x0=0.5, y0=0.5):
    """A fake 21-point hand: wrist at (x0, y0), fingers 'size' above it."""
    hand = [(x0, y0)] * 21
    hand[0] = (x0, y0)                 # wrist
    hand[9] = (x0, y0 - size)          # middle finger base
    hand[4] = (x0, y0 - size)          # thumb tip
    hand[8] = (x0 + gap, y0 - size)    # index tip, 'gap' to the right of the thumb
    return hand


def test_ratio_is_gap_divided_by_hand_size():
    assert pinch_ratio(make_hand(gap=0.05, size=0.1)) == pytest.approx(0.5)


def test_ratio_ignores_distance_from_camera():
    near = pinch_ratio(make_hand(gap=0.08, size=0.2))
    far = pinch_ratio(make_hand(gap=0.02, size=0.05))
    assert near == pytest.approx(far)


def test_zero_size_hand_does_not_crash():
    assert pinch_ratio(make_hand(gap=0.0, size=0.0)) == float("inf")


def test_closes_below_and_opens_above():
    p = Pinch(close_below=0.3, open_above=0.5)
    assert p.update(0.8) is False
    assert p.update(0.2) is True
    assert p.update(0.6) is False


def test_no_flicker_in_the_middle():
    p = Pinch(close_below=0.3, open_above=0.5)
    p.update(0.2)                                  # pinch
    for ratio in [0.35, 0.45, 0.32, 0.48, 0.4]:    # jitter in the middle zone
        assert p.update(ratio) is True             # stays pinched
    p.update(0.9)                                  # let go
    for ratio in [0.35, 0.45, 0.32, 0.48, 0.4]:    # same jitter
        assert p.update(ratio) is False            # stays open