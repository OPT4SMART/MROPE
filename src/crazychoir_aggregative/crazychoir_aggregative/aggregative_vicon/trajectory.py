"""Trajectory handler node: turns the low-rate references into the full-state setpoints consumed by the controller (spline interpolation).
"""
import rclpy
from crazychoir.planner.trajectory_handler import Spline
from crazychoir.filtering import Estimator
from rclpy.node import Node

def main():
    rclpy.init()

    traj_node_params = Node('traj_node_params', allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
    vicon_id = traj_node_params.get_parameter('vicon_id').value
    frequency = traj_node_params.get_parameter('freq').value


    callback = Estimator()

    trajectory = Spline(update_frequency = frequency, pose_handler = 'vicon', pose_topic = f'/vicon/cf{vicon_id}/cf{vicon_id}', pose_callback = callback,)
    
    callback.set_pose(trajectory.current_pose) 


    trajectory.get_logger().info('Go!')

    rclpy.spin(trajectory)
    rclpy.shutdown()
