import math
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
import robosuite

from control.filters import OneEuro, Pinch
from control.mapping import HandMapper

MODEL_PATH = "/Users/brandont/AI_Projects/arm-by-hand/data/hand_landmarker.task"
RATE_HZ = 20          # robot steps per second
STALE_AFTER = 0.25    # seconds without a fresh hand before the arm holds still
WRIST = 0
PALM = 9              # base of the middle finger: steady even while you pinch
THUMB_TIP = 4
INDEX_TIP = 8
TARGETS = [(0.0, 0.0, 0.95), (0.1, 0.15, 0.9), (0.1, -0.15, 0.9),
           (-0.1, 0.15, 1.05), (-0.1, -0.15, 1.05)]   # (x, y, z) in meters
GOAL_RADIUS = 0.02   # 2 cm

def make_filters():
    x_filters = [OneEuro(min_cutoff=1.0, beta=5.0) for _ in range(21)]
    y_filters = [OneEuro(min_cutoff=1.0, beta=5.0) for _ in range(21)]
    return x_filters, y_filters


class Tracker:
    """Reads the webcam and runs MediaPipe on a background thread."""

    def __init__(self, camera=0):
        self.cap = cv2.VideoCapture(camera)
        self.lock = threading.Lock()
        self.start = time.time()

        # shared with the main thread (always read or written while holding the lock)
        self.frame = None        # newest webcam picture, mirrored
        self.hand = None         # newest 21 smoothed (x, y) points, or None
        self.pinched = False
        self.hand_time = 0.0     # when the picture that hand came from was captured

        # only used on the tracking side
        self.x_filters, self.y_filters = make_filters()
        self.pinch = Pinch(close_below=0.3, open_above=0.5)

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
            num_hands=1,
            result_callback=self.on_result,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

        self.running = True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        """Background thread: grab frames and hand them to MediaPipe, forever."""
        last_ms = -1
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            frame = cv2.flip(frame, 1)

            # timestamps must always increase, even if two frames land in the same ms
            ms = max(int((time.time() - self.start) * 1000), last_ms + 1)
            last_ms = ms

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.landmarker.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
            with self.lock:
                self.frame = frame

    def on_result(self, result, image, timestamp_ms):
        """MediaPipe's thread: smooth the points and update the pinch."""
        if not result.hand_landmarks:
            self.x_filters, self.y_filters = make_filters()
            with self.lock:
                self.hand = None
            return

        t = timestamp_ms / 1000
        smooth = []
        for i, p in enumerate(result.hand_landmarks[0]):
            smooth.append((self.x_filters[i].update(p.x, t), self.y_filters[i].update(p.y, t)))
        size = math.dist(smooth[WRIST], smooth[PALM])
        gap = math.dist(smooth[THUMB_TIP], smooth[INDEX_TIP])
        pinched = self.pinch.update(gap / size if size > 0 else float("inf"))

        with self.lock:
            self.hand = smooth
            self.pinched = pinched
            self.hand_time = self.start + t

    def latest(self):
        """Main thread: a consistent snapshot of everything above."""
        with self.lock:
            return self.frame, self.hand, self.pinched, self.hand_time

    def stop(self):
        self.running = False
        self.thread.join()
        self.landmarker.close()
        self.cap.release()


def render_robot(env, camera="frontview"):
    image = env.sim.render(width=640, height=480, camera_name=camera)
    image = image[::-1]
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

def to_pixel(env, camera, point, width=640, height=480):
    """Where a 3D point (meters) shows up in a camera picture, as (column, row)."""
    cam_id = env.sim.model.camera_name2id(camera)
    cam_pos = env.sim.data.cam_xpos[cam_id]
    cam_rot = env.sim.data.cam_xmat[cam_id].reshape(3, 3)
    x, y, z = cam_rot.T @ (np.array(point) - cam_pos)
    if z >= 0:
        return None   # behind the camera
    f = 0.5 * height / math.tan(math.radians(env.sim.model.cam_fovy[cam_id]) / 2)
    return int(width / 2 + f * x / -z), int(height / 2 - f * y / -z)

def draw_hand(frame, hand, pinched):
    h, w, _ = frame.shape
    palm = hand[PALM]
    cv2.circle(frame, (int(palm[0] * w), int(palm[1] * h)), 12, (0, 255, 255), -1)
    color = (0, 255, 0) if pinched else (255, 255, 255)
    a, b = hand[THUMB_TIP], hand[INDEX_TIP]
    cv2.line(frame, (int(a[0] * w), int(a[1] * h)), (int(b[0] * w), int(b[1] * h)), color, 4)


def main():
    env = robosuite.make("Lift", robots="Panda", has_renderer=False, has_offscreen_renderer=True,
                         use_camera_obs=False, control_freq=RATE_HZ, horizon=100000)
    obs = env.reset()
    tracker = Tracker()
    mapper = HandMapper()   # all three directions, using the default settings

    period = 1 / RATE_HZ
    next_tick = time.time()
    lags = []
    last_log = time.time()
    gripper = -1.0   # open
    clutch_on = False   # space bar flips this
    target_i = 0              # which target you're on (0 = the first)
    start_time = time.time()

    while True:
        frame, hand, pinched, hand_time = tracker.latest()
        now = time.time()
        fresh = hand is not None and now - hand_time < STALE_AFTER
        eef = obs["robot0_eef_pos"]

        if fresh:
            palm = hand[PALM]
            size = math.dist(hand[WRIST], hand[PALM])
            if clutch_on and not mapper.is_clutched():
                mapper.press(palm, size, eef)        # just grabbed: set new anchors
            elif not clutch_on:
                mapper.release()                     # let go: arm holds still
            action = mapper.action(palm, size, eef, pinched=pinched)   # step 1: gripper stays open
            gripper = action[6]
            lags.append(now - hand_time)
        else:
            mapper.release()                         # forget anchors: no jump when the hand returns
            action = np.zeros(7)
            action[6] = gripper                      # hold still, keep the gripper as it was

        obs, reward, done, info = env.step(action)

        # check the current target
        eef = obs["robot0_eef_pos"]
        if target_i < len(TARGETS):
            distance = np.linalg.norm(eef - np.array(TARGETS[target_i]))
            if distance < GOAL_RADIUS:
                print(f"touched point {target_i + 1} at {time.time() - start_time:.1f} s")
                target_i += 1

        # draw: robot on the left, webcam on the right
        robot_view = render_robot(env)
        side_view = render_robot(env, "sideview")
        
        for view, camera in [(robot_view, "frontview"), (side_view, "sideview")]:
            for i, point in enumerate(TARGETS):
                if i < target_i:
                    color, thickness = (0, 255, 0), 2       # done: green
                elif i == target_i:
                    color, thickness = (0, 0, 255), 4       # current: thick red
                else:
                    color, thickness = (160, 160, 160), 1   # later: gray
                pixel = to_pixel(env, camera, point)
                if pixel is not None:
                    cv2.circle(view, pixel, 10, color, thickness)

        if target_i < len(TARGETS):
            text = f"point {target_i + 1}/{len(TARGETS)}: {100 * distance:.1f} cm"
        else:
            text = f"ALL {len(TARGETS)} TOUCHED"
        cv2.putText(robot_view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        if frame is not None:
            cam = cv2.resize(frame, (640, 480))
            if fresh:
                draw_hand(cam, hand, pinched)
        else:
            cam = np.zeros((480, 640, 3), dtype=np.uint8)
        if not fresh:
            status = "NO HAND - holding still"
        elif clutch_on:
            status = "CLUTCH ON - arm follows"
        else:
            status = "clutch off - press space"
        cv2.putText(cam, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if fresh else (0, 0, 255), 2)
        cv2.imshow("teleop", np.hstack([robot_view, side_view, cam]))
        key = cv2.waitKey(1)
        if key == ord("q"):
            break
        if key == ord(" "):
            clutch_on = not clutch_on

        # log the lag every 2 seconds
        if now - last_log > 2.0 and lags:
            print(f"lag: average {1000 * sum(lags) / len(lags):.0f} ms, worst {1000 * max(lags):.0f} ms")
            lags = []
            last_log = now

        # wait until the next 20 Hz tick
        next_tick += period
        sleep = next_tick - time.time()
        if sleep > 0:
            time.sleep(sleep)
        else:
            next_tick = time.time()   # we fell behind: don't try to catch up

    tracker.stop()
    env.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()