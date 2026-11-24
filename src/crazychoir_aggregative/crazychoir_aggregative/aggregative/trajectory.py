"""Trajectory handler node: turns the low-rate references into the full-state setpoints consumed by the controller (spline interpolation).
"""
import rclpy
from crazychoir.planner.trajectory_handler import Spline
from rclpy.node import Node

def main():
    rclpy.init()

    traj_node_params = Node('traj_node_params', allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
    frequency = traj_node_params.get_parameter('freq').value

    trajectory = Spline(update_frequency = frequency, pose_handler = 'pubsub', pose_topic = 'odom')
    
    trajectory.get_logger().info('Go!')

    rclpy.spin(trajectory)
    rclpy.shutdown()
