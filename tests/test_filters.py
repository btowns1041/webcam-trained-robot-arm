from control.filters import LowPass

def test_first_value_passes_through():
    f = LowPass(alpha=0.5)
    assert f.update(7.0) == 7.0


def test_constant_input_stays_constant():
    f = LowPass(alpha=0.3)
    for _ in range(50):
        out = f.update(4.0)
    assert out == 4.0


def test_moves_partway_toward_a_jump():
    f = LowPass(alpha=0.5)
    f.update(0.0)
    assert f.update(10.0) == 5.0


def test_smaller_alpha_is_smoother():
    noisy = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    smooth = LowPass(alpha=0.1)
    rough = LowPass(alpha=0.9)
    smooth_out = [smooth.update(x) for x in noisy]
    rough_out = [rough.update(x) for x in noisy]
    # how much each output jumps around in the second half
    smooth_range = max(smooth_out[5:]) - min(smooth_out[5:])
    rough_range = max(rough_out[5:]) - min(rough_out[5:])
    assert smooth_range < rough_range