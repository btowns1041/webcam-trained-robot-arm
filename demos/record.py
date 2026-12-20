import math
import os
import time

import cv2
import numpy as np

from control.mapping import HandMapper
from control.teleop import PALM, STALE_AFTER, WRIST, Tracker, draw_hand, render_robot
from demos.episode import DEMO_DIR, EpisodeRecorder
from demos.replay import RATE_HZ, make_env

HOLD_STEPS = RATE_HZ   # the cube must stay lifted this many steps (1 second) before saving

def new_episode():
    """A fresh world with a new random seed, and an empty recorder for it."""
    seed = int(np.random.default_rng().integers(2**31))
    env = make_env(seed, render=True)
    obs = env.reset()
    return env, obs, EpisodeRecorder(seed)

def main():
    tracker = Tracker()
    mapper = HandMapper()
    env, obs, rec = new_episode()

    saved = 0                  # succeddful episodes saved this session
    gripper = -1.0             # open
    clutch_on = False          # space bar flips this
    lifted_steps = 0           # how many steps in a row the cube has been up
    start = time.time()        # when this episode began
    period = 1 / RATE_HZ
    next_tick = time.time()

    while True:
        frame, hand, pinched, hand_time = tracker.latest()
        now = time.time()
        fresh = hand is not None and now - hand_time < STALE_AFTER
        eef = obs["robot0_eef_pos"]

        # same control as teleop.py
        if fresh:
            palm = hand[PALM]
            size = math.dist(hand[WRIST], hand[PALM])
            if clutch_on and not mapper.is_clutched():
                mapper.press(palm, size, eef)
            elif not clutch_on:
                mapper.release()
            action = mapper.action(palm, size, eef, pinched=pinched)
            gripper = action[6]
        else:
            mapper.release()
            action = np.zeros(7)
            action[6] = gripper

        #record what the robot saw and what it was told, then do it
        rec.add(obs, action, env.sim.get_state().flatten(), clutch=mapper.is_clutched(), timestamp=now - start)
        obs, reward, done, info = env.step(action)
        lifted_steps = lifted_steps + 1 if env._check_success() else 0

        # draw: front view, side view, webcam
        robot_view = render_robot(env)
        side_view = render_robot(env, "sideview")
        text = f"saved {saved} | step {len(rec)}"
        if lifted_steps > 0:
            text += " | LIFTED, hold it..."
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
        cv2.putText(cam, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0) if fresh else (0, 0, 255), 2)
        cv2.putText(cam, "d = discard   f = save as failed   q = quit", (10, 465),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow("record", np.hstack([robot_view, side_view, cam]))

        key = cv2.waitKey(1)
        if key == ord("q"):
            print(f"quit: the unfinished episode ({len(rec)} steps) was not saved")
            break
        if key == ord(" "):
            clutch_on = not clutch_on

        # has this episode ended?
        ending = None
        if lifted_steps >= HOLD_STEPS:
            ending = "success"
        elif key == ord("f"):
            ending = "failed"
        elif key == ord("d"):
            ending = "discarded"

        if ending is not None:
            if ending == "discarded":
                print(f"discarded ({len(rec)} steps)")
            else:
                path = rec.save(DEMO_DIR, success=(ending == "success"))
                saved += ending == "success"
                print(f"saved {os.path.basename(path)}: {ending}, {len(rec)} steps, "
                      f"{now - start:.1f} s")
            env.close()
            env, obs, rec = new_episode()
            mapper.release()
            clutch_on = False
            gripper = -1.0
            lifted_steps = 0
            start = time.time()
            next_tick = time.time()

        # wait until the next 20 Hz tick
        next_tick += period
        sleep = next_tick - time.time()
        if sleep > 0:
            time.sleep(sleep)
        else:
            next_tick = time.time()

    tracker.stop()
    env.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
