import time
import cv2
import mediapipe as mp

MODEL_PATH = "/Users/brandont/AI_Projects/arm-by-hand/data/hand_landmarker.task" # NEW

# a place to keep the most recent answer from MediaPipe
latest_result = None

# MediaPipe calls this function each time it finishes a frame
def on_result(result, image, timestamp_ms):
	global latest_result
	latest_result = result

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

	# draw a dot on each of the 21 hands points, if a hand was found
	if latest_result is not None and latest_result.hand_landmarks:
		hand = latest_result.hand_landmarks[0]
		height, width, _ = frame.shape
		for point in hand:
			x = int(point.x * width)
			y = int(point.y * height)
			cv2.circle(frame, (x, y), 6, (0, 0, 255), -1)


	# Measure FPS
	now = time.time()
	fps = 1 / (now - last)
	last = now

	# Draw the FPS on the picture
	cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

	# Show the frame
	cv2.imshow("hand", frame)

	# Check for q and keep the window alive
	if cv2.waitKey(1) == ord("q"):
		break


# close the camera and the window
landmarker.close() # NEW
cap.release()
cv2.destroyAllWindows()