"""Crazyradio handler: forwards the FPQR (thrust + angular rates) commands of the drones listed in ``uris`` to the real Crazyflies at 100 Hz.
"""
import rclpy
from rclpy.node import Node
from crazychoir.radio_handler import RadioHandlerFPQR, RadioHandlerFRPY


def main():
    rclpy.init()

    radio = RadioHandlerFPQR()

    rclpy.spin(radio)
    rclpy.shutdown()
