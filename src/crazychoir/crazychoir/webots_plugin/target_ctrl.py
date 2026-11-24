import rclpy
from rclpy.time import Time
from nav_msgs.msg import Odometry
from std_msgs.msg import Empty
from math import degrees
import numpy as np
import pickle
import math

from choirbot import Pose
from choirbot.utils.position_getter import pose_subscribe

from geometry_msgs.msg import Vector3


class TargetCtrl:
    def init(self, webots_node, properties):
        # Declare the robot name and fix the timestep
        self.robot = webots_node.robot
        self.timestep = int(self.robot.getBasicTimeStep())
        self.robot_name = self.robot.getName()
        self.gps = self.robot.getDevice("gps")
        self.gps.enable(self.timestep)

        # Initialize webots driver node
        rclpy.init(args=None)
        self.namespace = str(self.robot_name)
        self.target_driver = rclpy.create_node(
                            'target_driver',
                            namespace=self.namespace,
                            allow_undeclared_parameters=True,
                            automatically_declare_parameters_from_overrides=True)

        self.robot.root_node_ref = self.robot.getSelf()
        self.robot.root_translation_field = self.robot.root_node_ref.getField("translation")
        self.robot.root_rotation_field = self.robot.root_node_ref.getField("rotation")
        self.start = False
        self.experiment_trigger_subscription = self.target_driver.create_subscription(Empty, '/experiment_trigger', self.start_experiment, 10)
        self.target_subscriber = self.target_driver.create_subscription(Vector3, '/target', self.target_callback, 10)
        self.target_pose = Pose(None, None, None, None)

        self.pos = np.array([0, -5.0, 0.5])
        self.root_translation = list(self.pos)
        self.target_pose.position = self.pos

    def step(self):
        rclpy.spin_once(self.target_driver, timeout_sec=0)

        self.root_translation = list(self.pos)
        self.target_pose.position = self.pos

        self.robot.root_translation_field.setSFVec3f(self.root_translation)

    def start_experiment(self,_):
        self.start = True


    def target_callback(self, msg):
        self.pos = [msg.x, msg.y, 0.5]

