"""Take-off / landing guidance node: lifts the drone to the flight height before the experiment starts and lands it at the end.
"""
import rclpy
from crazychoir.guidance import SimpleGuidance
from rclpy.node import Node

def main():
    rclpy.init()

    
    height = 0.5
    takeoff_time = 5.0

    guidance = SimpleGuidance(pose_handler='pubsub', pose_topic='odom',height = height, takeoff_time = takeoff_time)

    guidance.get_logger().info('Go!')

    rclpy.spin(guidance)
    rclpy.shutdown()
