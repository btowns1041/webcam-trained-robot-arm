import robosuite
import cv2

# 1. make the environment (the simulated world)
env = robosuite.make("Lift", robots="Panda", has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False)

# 2. reset it
env.reset()

# 3. render one picture
image = env.sim.render(width=640, height=480, camera_name="frontview")

# 4. print the picture's shape
print(image.shape)

# flip it right side up
image = image[::-1]

# fix the colors
image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

# 5. save the picture
cv2.imwrite("frontview.png", image)

print(env.action_spec)