import time
import cv2
import mediapipe as mp
from control.filters import OneEuro, Pinch, pinch_ratio

MODEL_PATH = "/Users/brandont/AI_Projects/arm-by-hand/data/hand_landmarker.task"


def make_filters():
    """One One Euro filter per point, for x and for y."""
    x_filters = [OneEuro(min_cutoff=1.0, beta=5.0) for _ in range(21)]
    y_filters = [OneEuro(min_cutoff=1.0, beta=5.0) for _ in range(21)]
    return x_filters, y_filters


x_filters, y_filters = make_filters()
pinch = Pinch(close_below=0.3, open_above=0.5)

# the newest answers, written by on_result and read by the main loop
latest_raw = None      # 21 (x, y) points straight from MediaPipe
latest_smooth = None   # the same 21 points after smoothing
latest_ratio = None    # pinch ratio from the smoothed points


def on_result(result, image, timestamp_ms):
    global latest_raw, latest_smooth, latest_ratio, x_filters, y_filters

    # no hand: forget it, and start the filters fresh next time
    if not result.hand_landmarks:
        latest_raw = None
        latest_smooth = None
        latest_ratio = None
        x_filters, y_filters = make_filters()
        return

    t = timestamp_ms / 1000   # filters want seconds
    raw = [(p.x, p.y) for p in result.hand_landmarks[0]]

    smooth = []
    for i, (x, y) in enumerate(raw):
        smooth.append((x_filters[i].update(x, t), y_filters[i].update(y, t)))

    ratio = pinch_ratio(smooth)
    pinch.update(ratio)

    latest_raw = raw
    latest_smooth = smooth
    latest_ratio = ratio


# set up the hand tracker
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
    num_hands=1,
    result_callback=on_result,
)
landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

# open the camera
cap = cv2.VideoCapture(0)

start = time.time()
last = time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        print("could not read from the camera")
        break

    # mirror it
    frame = cv2.flip(frame, 1)

    # send this frame to MediaPipe (it wants RGB, the camera gives BGR)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp_ms = int((time.time() - start) * 1000)
    landmarker.detect_async(mp_image, timestamp_ms)

    # take a copy of the newest answers, so they can't change while we draw
    raw = latest_raw
    smooth = latest_smooth
    ratio = latest_ratio
    height, width, _ = frame.shape

    if raw is not None and smooth is not None:
        # raw points: small red dots
        for x, y in raw:
            cv2.circle(frame, (int(x * width), int(y * height)), 4, (0, 0, 255), -1)

        # smoothed points: bigger green dots
        for x, y in smooth:
            cv2.circle(frame, (int(x * width), int(y * height)), 8, (0, 255, 0), 2)

        # line from thumb tip to index tip: green when pinched, white when open
        thumb = smooth[4]
        index = smooth[8]
        color = (0, 255, 0) if pinch.pinched else (255, 255, 255)
        cv2.line(frame,
                 (int(thumb[0] * width), int(thumb[1] * height)),
                 (int(index[0] * width), int(index[1] * height)),
                 color, 4)

        # pinch ratio and state as text
        state = "PINCHED" if pinch.pinched else "open"
        cv2.putText(frame, f"pinch {ratio:.2f} {state}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, color, 4)

    # measure FPS
    now = time.time()
    fps = 1 / (now - last)
    last = now
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)

    # show the frame
    cv2.imshow("hand", frame)

    # check for q and keep the window alive
    if cv2.waitKey(1) == ord("q"):
        break

# close everything
landmarker.close()
cap.release()
cv2.destroyAllWindows()