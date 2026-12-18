import numpy as np


class HandMapper:
    """Turns hand movement since the clutch was pressed into a 7-number robot action."""

    def __init__(self, scale=0.5, depth_scale=0.3, gain=10.0, max_action=0.5,
                 low=(-0.2, -0.25, 0.83), high=(0.2, 0.25, 1.2)):
        self.scale = scale
        self.depth_scale = depth_scale
        self.gain = gain
        self.max_action = max_action
        self.low = np.array(low)
        self.high = np.array(high)
        self.hand_anchor = None
        self.size_anchor = None
        self.robot_anchor = None

    def press(self, hand_xy, hand_size, eef_pos):
        """Clutch pressed: remember where the hand and the robot are right now."""
        self.hand_anchor = np.array(hand_xy, dtype=float)
        self.size_anchor = hand_size
        self.robot_anchor = np.array(eef_pos, dtype=float)

    def release(self):
        """Clutch released: forget the anchors, so the arm holds still."""
        self.hand_anchor = None
        self.size_anchor = None
        self.robot_anchor = None

    def is_clutched(self):
        return self.hand_anchor is not None

    def target(self, hand_xy, hand_size):
        """Where the gripper should be, in robot coordinates (meters)."""
        right = hand_xy[0] - self.hand_anchor[0]
        up = self.hand_anchor[1] - hand_xy[1]
        closer = hand_size / self.size_anchor - 1

        move = np.array([self.depth_scale * closer, self.scale * right, self.scale * up])
        return np.clip(self.robot_anchor + move, self.low, self.high)

    def action(self, hand_xy, hand_size, eef_pos, pinched):
        """The 7 numbers to send to env.step."""
        act = np.zeros(7)
        if self.is_clutched():
            error = self.target(hand_xy, hand_size) - np.array(eef_pos)
            act[0:3] = np.clip(error * self.gain, -self.max_action, self.max_action)
        act[6] = 1.0 if pinched else -1.0
        return act