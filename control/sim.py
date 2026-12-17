import robosuite
import cv2
import numpy as np

def save_picture(env, filename, camera):
    # render, flip, fix colors, save

	# render one picture
	image = env.sim.render(width=640, height=480, camera_name=camera)

	# flip it right side up
	image = image[::-1]

	# fix the colors
	image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

	# save the picture
	cv2.imwrite(filename, image)


# make the environment (the simulated world)
env = robosuite.make("Lift", robots="Panda", has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False)

# start fresh and note where the gripper is
obs = env.reset()
before = obs["robot0_eef_pos"]
save_picture(env, "before_front.png", "frontview")
save_picture(env, "before_side.png", "sideview")

# an action of 7 zeros, with the first number set to 1
action = np.zeros(7)
action[0] = 1

# send the same action 20 times
for I in range(20):
	obs, reward, done, info = env.step(action)

# see how far it moved
after = obs["robot0_eef_pos"]
print(after - before)
save_picture(env, "after_front.png", "frontview")
save_picture(env, "after_side.png", "sideview")


# ---- go to a target ----

# pick a target: 10 cm up and 5 cm to the robot's left of where we start
obs = env.reset()
start = obs["robot0_eef_pos"]
target = start + np.array([0.0, 0.05, 0.10])

for i in range(100):
    pos = obs["robot0_eef_pos"]
    error = target - pos                 # arrow from the gripper to the target
    distance = np.linalg.norm(error)     # length of that arrow, in meters

    if distance < 0.01:                  # within 1 cm: we're there
        print("arrived in", i, "steps")
        break                            # leave the loop early

    action = np.zeros(7)
    action[0:3] = np.clip(error * 10, -1, 1)   # first 3 numbers: move toward the target
    obs, reward, done, info = env.step(action)

print("final distance:", distance)
save_picture(env, "target_front.png", "frontview")


# ---- gripper test ----
for value in [1, -1]:
    obs = env.reset()
    action = np.zeros(7)
    action[6] = value

    for i in range(20):
        obs, reward, done, info = env.step(action)

    print("gripper value", value, "-> fingers at", obs["robot0_gripper_qpos"])




























 


