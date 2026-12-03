import random


class RoverController:
    def __init__(self, **kwargs):
        pass

    def update(self, robot, camera, lidar, dt):
        # This is what is called every simulation step
        velocity = 0.5 * random.random()
        yawRate = 0.2  * random.random() #rads/s

        return velocity, yawRate
