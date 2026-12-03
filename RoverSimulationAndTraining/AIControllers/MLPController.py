import random

import torch

class RoverController:
    def __init__(self):
        pass

    def update(self, robot, camera, lidar, dt):
        # This is what is called every simulation step

        position = robot.data.root_pos_w.torch
        rgb = camera.data.output["rgb"].torch
        lidar = lidar.data.ray_hits_w.torch

        velocity = 0.5 * random.random()
        yawRate = 0.2  * random.random() #rads/s

        return velocity, yawRate
