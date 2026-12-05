import random


class RoverController:
    def __init__(self):
        pass

    def update(self, robot, camera, dt):
        # This is what is called every simulation step

        position = robot.data.root_pos_w.torch
        rgb = camera.data.output["rgb"].torch
        depth = camera.data.output["distance_to_image_plane"].torch  # meters along the view axis

        velocity = 0.5 * random.random()
        yawRate = 0.2  * random.random() #rads/s

        return velocity, yawRate
