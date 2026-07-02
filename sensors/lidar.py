# -*- coding: utf-8 -*-
"""LidarSensor: spawn sensor.lidar.ray_cast tren xe va goi callback moi
khi co point cloud moi tu CARLA."""

import carla


class LidarSensor:
    """Spawn LiDAR ray-cast attach vao xe, goi `callback(point_cloud)`
    moi khi co du lieu moi."""

    CHANNELS = "32"
    POINTS_PER_SECOND = "50000"
    ROTATION_FREQUENCY = "10"
    RANGE = "50"
    UPPER_FOV = "10"
    LOWER_FOV = "-30"

    def __init__(self, world, vehicle, callback):
        blueprint = world.get_blueprint_library().find("sensor.lidar.ray_cast")
        blueprint.set_attribute("channels", self.CHANNELS)
        blueprint.set_attribute("points_per_second", self.POINTS_PER_SECOND)
        blueprint.set_attribute("rotation_frequency", self.ROTATION_FREQUENCY)
        blueprint.set_attribute("range", self.RANGE)
        blueprint.set_attribute("upper_fov", self.UPPER_FOV)
        blueprint.set_attribute("lower_fov", self.LOWER_FOV)

        transform = carla.Transform(carla.Location(x=0.0, z=2.5))
        self.sensor = world.spawn_actor(blueprint, transform, attach_to=vehicle)
        self.sensor.listen(callback)

    def destroy(self):
        if self.sensor is not None:
            self.sensor.stop()
            self.sensor.destroy()
            self.sensor = None
