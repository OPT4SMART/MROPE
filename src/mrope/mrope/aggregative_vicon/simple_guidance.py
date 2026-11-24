"""Take-off / landing guidance node: lifts the drone to the flight height before the experiment starts and lands it at the end.
"""
import rclpy
from crazychoir.guidance import SimpleGuidance
from rclpy.node import Node

def main():
    rclpy.init()

    simple_params = Node('simple_params', allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
    vicon_id = simple_params.get_parameter('vicon_id').value

    height = 0.5
    takeoff_time = 5.0

    guidance = SimpleGuidance(pose_handler='vicon', pose_topic=f'/vicon/cf{vicon_id}/cf{vicon_id}',height = height, takeoff_time = takeoff_time)

    guidance.get_logger().info('Go!')

    rclpy.spin(guidance)
    rclpy.shutdown()
