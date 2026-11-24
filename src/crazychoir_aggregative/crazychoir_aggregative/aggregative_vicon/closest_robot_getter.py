"""Neighbour sensing node: publishes, for every drone, the states of the other drones within the sensing radius r_sens (parameter ``sensing_distance``). Used by the PSF for inter-agent collision avoidance.
"""
import rclpy
from choirbot.collision import ClosestRobotGetter

from rclpy.node import Node
def main():
    rclpy.init()

    dist_params = Node('closest_robot_getter_params', allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
    closest_distance = dist_params.get_parameter('sensing_distance').value

    closest_robot_getter = ClosestRobotGetter(distance=closest_distance, vicon=True)

    rclpy.spin(closest_robot_getter)
    rclpy.shutdown()
