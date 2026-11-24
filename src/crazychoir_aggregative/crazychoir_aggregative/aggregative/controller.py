"""Low-level Crazyflie controller node: flatness-based position control + geometric attitude control, converting the safe references into angular-rate/thrust (FPQR) commands at ``freq`` Hz.
"""
import rclpy
from crazychoir.controller import HierarchicalController, GeometryAttitudeCtrl, FlatnessAccelerationCtrl, FlatnessPositionCtrl,FlatnessPSFCtrl,FlatnessPositionIntegralActionCtrl
from crazychoir.planner import AccelerationTraj, FullStateTraj
from crazychoir.crazyflie_communication import FPQRSender
import time
from rclpy.node import Node

def main():
    rclpy.init()

    controller_params = Node('controller_params', allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
    frequency = controller_params.get_parameter('freq').value


    initial_delay = 2000 # 20s
    max_integral_error = 1.0 
    K_i = [0.0, 0.0, 0.0]

    position_ctrl = FlatnessPositionCtrl(frequency)
    attitude_ctrl = GeometryAttitudeCtrl(update_frequency = frequency)
    sender = FPQRSender(frequency)
    desired_acceleration = FullStateTraj()

    controller = HierarchicalController(pose_handler='pubsub', pose_topic='odom', pose_callback=None,
                position_strategy=position_ctrl, attitude_strategy=attitude_ctrl, 
                command_sender=sender, traj_handler=desired_acceleration)

    controller.get_logger().info('Go!')

    rclpy.spin(controller)
    rclpy.shutdown()