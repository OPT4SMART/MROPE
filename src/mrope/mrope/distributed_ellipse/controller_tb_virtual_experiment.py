"""Unicycle pose controller of the simulated TurtleBot 3 target (ChoiRbot ``UnicyclePoseController``).
"""
import rclpy
from choirbot.controller import UnicyclePoseController


def main():
    rclpy.init()

    controller = UnicyclePoseController(pose_handler='pubsub', 
                                        pose_topic= 'odom', 
                                        pose_callback=None, 
                                        target_tollerance = 0.005,
                                        k_list = [1, 3, 1.0, 0.1]
                                        )
    

    rclpy.spin(controller)
    rclpy.shutdown()
