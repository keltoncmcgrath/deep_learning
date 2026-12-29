import numpy as np
import pybullet as p
import pybullet_data
import cv2
import time
# connect to pybullet
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.configureDebugVisualizer(p.COV_ENABLE_GUI,0)
p.setGravity(0,0,-10)
# load urdfs
groundID = p.loadURDF("./render_viz/urdf/ground.urdf")
drone1ID = p.loadURDF("./render_viz/urdf/quad_model_sim.urdf")
drone2ID = p.loadURDF("./render_viz/urdf/quad_model_flight.urdf")
print("Load successful:", groundID != -1, drone1ID != -1, drone2ID != -1)
# loop to change pos/orn and save images
save_img = False
for i in range (100000):
    # change pos/orn and set gui camera view (not for image)
    # p.stepSimulation()
    p.resetBasePositionAndOrientation(drone1ID, [0, 0, 0], [0, 0, 0, 1])
    p.resetBasePositionAndOrientation(drone2ID, [0, 0, 0.1], [0, 0, 0, 1])
    p.resetDebugVisualizerCamera(1, 45, -45, [0, 0, 0])
    time.sleep(1./250.)
    # save image of gui
    if save_img:
        # define image size and camera position
        width = 1920
        height = 1080
        view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0, 0, 0],
            distance=1,
            yaw=45,
            pitch=-45,
            roll=0,
            upAxisIndex=2
        )
        proj_matrix = p.computeProjectionMatrixFOV(
            fov=60,
            aspect=width/height,
            nearVal=0.1,
            farVal=100.0
        )
        # capture image of pybullet gui
        images = p.getCameraImage(
            width,
            height,
            view_matrix,
            proj_matrix,
            shadow=True,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
        )
        # process image
        rgb_array = np.reshape(images[2], (height, width, 4))  # RGBA format
        rgb_array = rgb_array[:, :, :3]  # Remove alpha channel
        r, g, b = cv2.split(rgb_array)
        bgr_array = np.copy(rgb_array)
        bgr_array[:,:,0] = b
        bgr_array[:,:,2] = r
        # save image
        cv2.imwrite("pybullet_screenshot.png", bgr_array)
# disconnect from pybullet
cubePos, cubeOrn = p.getBasePositionAndOrientation(drone1ID)
print(cubePos,cubeOrn)
p.disconnect()
