"""Trajectory handler node: interpolates (ramp) the safe references published by the PSF at ``input_freq_reference`` Hz up to the controller rate ``freq``.
"""
import rclpy
from crazychoir.planner.trajectory_handler import Ramp
from rclpy.node import Node

def main():
    rclpy.init()

    traj_node_params = Node('traj_node_params_ramp', allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
    input_freq_reference = traj_node_params.get_parameter('input_freq_reference').value
    frequency = traj_node_params.get_parameter('freq').value


    trajectory = Ramp(update_frequency = frequency, pose_handler = 'pubsub', pose_topic = 'odom', input_freq_reference = input_freq_reference)
    
    trajectory.get_logger().info('Go!')

    rclpy.spin(trajectory)
    rclpy.shutdown()
