"""Unicycle pose controller of the real TurtleBot 3 Burger, using the Vicon pose ``/vicon/tb0/tb0``.
"""
import rclpy
from choirbot.controller import UnicyclePoseController


def main():
    rclpy.init()

    controller = UnicyclePoseController(pose_handler='vicon', 
                                        pose_topic= '/vicon/tb0/tb0', 
                                        pose_callback=None, 
                                        target_tollerance = 0.01,
                                        k_list = [1, 1, 0.5, 0.1],
                                        min_velocity = 0.00,
                                        max_velocity = 0.20,
                                        max_omega = 2.5
                                        )
    
    rclpy.spin(controller)
    rclpy.shutdown()
