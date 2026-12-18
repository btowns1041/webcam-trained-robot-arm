import math

class LowPass:
    """Smooths a stream of numbers by blending each new one with the past."""

    def __init__(self, alpha):
        self.alpha = alpha
        self.value = None   # nothing seen yet

    def update(self, x):
        if self.value is None:
            # first number: nothing to blend with, so just take it
            self.value = x
        else:
            self.value = self.alpha * x + (1 - self.alpha) * self.value
        return self.value

def smoothing_factor(dt, cutoff):
    """Turn a cutoff frequency (Hz) and time step (s) into an alpha from 0 to 1."""
    tau = 1 / (2 * math.pi * cutoff)
    return 1 / (1 + tau / dt)


class OneEuro:
    """Smooths hard when still, smooths lightly when moving fast."""

    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_filter = LowPass(alpha=1.0)
        self.speed_filter = LowPass(alpha=1.0)
        self.last_t = None

    def update(self, x, t):
        # first value: nothing to compare with yet
        if self.last_t is None:
            self.last_t = t
            self.speed_filter.update(0.0)
            return self.x_filter.update(x)

        # time since the last update, in seconds
        dt = t - self.last_t
        if dt <= 0:
            return self.x_filter.value
        self.last_t = t

        # how fast is the value moving? (smoothed, because speed is jittery too)
        speed = (x - self.x_filter.value) / dt
        self.speed_filter.alpha = smoothing_factor(dt, self.d_cutoff)
        smooth_speed = self.speed_filter.update(speed)

        # faster movement -> higher cutoff -> bigger alpha -> less smoothing
        cutoff = self.min_cutoff + self.beta * abs(smooth_speed)
        self.x_filter.alpha = smoothing_factor(dt, cutoff)
        return self.x_filter.update(x)

THUMB_TIP = 4
INDEX_TIP = 8
WRIST = 0
MIDDLE_BASE = 9


def pinch_ratio(hand):
    """Thumb-to-index distance, measured in 'hand sizes'."""
    gap = math.dist(hand[THUMB_TIP], hand[INDEX_TIP])
    hand_size = math.dist(hand[WRIST], hand[MIDDLE_BASE])
    if hand_size == 0:
        return float("inf")
    return gap / hand_size


class Pinch:
    """Decides pinched or not, with separate close and open thresholds."""

    def __init__(self, close_below=0.3, open_above=0.5):
        self.close_below = close_below
        self.open_above = open_above
        self.pinched = False

    def update(self, ratio):
        if not self.pinched and ratio < self.close_below:
            self.pinched = True
        elif self.pinched and ratio > self.open_above:
            self.pinched = False
        return self.pinched