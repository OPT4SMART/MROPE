"""Low-level Crazyflie controller node: flatness-based position control + geometric attitude control, converting the safe references into angular-rate/thrust (FPQR) commands at ``freq`` Hz.
"""
import rclpy
from crazychoir.controller import HierarchicalController, GeometryAttitudeCtrl, FlatnessAccelerationCtrl, FlatnessPositionCtrl, FlatnessPSFCtrl, FlatnessPositionIntegralActionCtrl
from crazychoir.planner import AccelerationTraj, FullStateTraj
from crazychoir.crazyflie_communication import FPQRSender
import time
from crazychoir.filtering import Estimator
from rclpy.node import Node

def main():
    rclpy.init()


    controller_params = Node('controller_params', allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
    vicon_id = controller_params.get_parameter('vicon_id').value
    frequency = controller_params.get_parameter('freq').value


    initial_delay = 2000 # 20s
    max_integral_error = 1.0 
    K_i = [4.0, 4.0, 0.0]

    position_ctrl = FlatnessPositionIntegralActionCtrl(update_frequency = frequency, vicon = True, initial_delay=initial_delay, max_integral_error=max_integral_error, K_i=K_i)
    attitude_ctrl = GeometryAttitudeCtrl(update_frequency = frequency, vicon = True)
    sender = FPQRSender(frequency)
    desired_acceleration = FullStateTraj()

    callback = Estimator()
    controller = HierarchicalController(pose_handler='vicon', pose_topic=f'/vicon/cf{vicon_id}/cf{vicon_id}', pose_callback=callback,
                position_strategy=position_ctrl, attitude_strategy=attitude_ctrl, 
                command_sender=sender, traj_handler=desired_acceleration)
    callback.set_pose(controller.current_pose) 

    controller.get_logger().info('Go!')

    rclpy.spin(controller)
    rclpy.shutdown()