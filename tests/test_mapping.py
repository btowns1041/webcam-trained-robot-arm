import numpy as np
import pytest
from control.mapping import HandMapper

START = (0.0, 0.0, 1.0)   # a gripper position inside the workspace box


def clutched_mapper(**settings):
    m = HandMapper(**settings)
    m.press(hand_xy=(0.5, 0.5), hand_size=0.2, eef_pos=START)
    return m


def test_no_clutch_means_no_movement():
    m = HandMapper()
    act = m.action((0.9, 0.1), 0.3, START, pinched=False)
    assert np.all(act[0:6] == 0)


def test_hand_not_moved_means_no_movement():
    m = clutched_mapper()
    act = m.action((0.5, 0.5), 0.2, START, pinched=False)
    assert np.all(act[0:6] == 0)


def test_hand_right_moves_robot_plus_y():
    m = clutched_mapper(scale=0.5)
    assert m.target((0.6, 0.5), 0.2) == pytest.approx([0.0, 0.05, 1.0])
    act = m.action((0.6, 0.5), 0.2, START, pinched=False)
    assert act[1] > 0 and act[0] == 0 and act[2] == 0


def test_hand_up_moves_robot_plus_z():
    m = clutched_mapper(scale=0.5)
    assert m.target((0.5, 0.4), 0.2) == pytest.approx([0.0, 0.0, 1.05])


def test_bigger_hand_moves_robot_plus_x():
    m = clutched_mapper(depth_scale=0.3)
    assert m.target((0.5, 0.5), 0.24) == pytest.approx([0.06, 0.0, 1.0])


def test_speed_is_limited():
    m = clutched_mapper(max_action=0.5)
    act = m.action((1.0, 0.0), 0.4, START, pinched=False)
    assert np.all(np.abs(act[0:3]) <= 0.5)
    assert np.any(np.abs(act[0:3]) == 0.5)


def test_target_stays_inside_workspace():
    m = clutched_mapper()
    t = m.target((5.0, -5.0), 2.0)
    assert np.all(t >= m.low) and np.all(t <= m.high)


def test_rotation_is_always_zero():
    m = clutched_mapper()
    act = m.action((0.8, 0.2), 0.3, START, pinched=True)
    assert np.all(act[3:6] == 0)


def test_gripper_follows_pinch_even_without_clutch():
    m = HandMapper()
    assert m.action((0.5, 0.5), 0.2, START, pinched=True)[6] == 1.0
    assert m.action((0.5, 0.5), 0.2, START, pinched=False)[6] == -1.0


def test_pressing_again_does_not_jump():
    m = clutched_mapper()
    m.release()
    # hand wanders off while the clutch is up
    m.press(hand_xy=(0.9, 0.1), hand_size=0.3, eef_pos=START)
    act = m.action((0.9, 0.1), 0.3, START, pinched=False)
    assert np.all(act[0:3] == 0)