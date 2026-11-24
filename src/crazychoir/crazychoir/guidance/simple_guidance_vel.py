from typing import Callable
import numpy as np

from rclpy.node import Node
from choirbot import Pose
from choirbot.utils.position_getter import pose_subscribe

from std_msgs.msg import Empty

from geometry_msgs.msg import Twist


class SimpleGuidanceVel(Node):

    def __init__(self, pose_handler: str=None, pose_topic: str=None, pose_callback: Callable=None):

        super().__init__('simple_guidance_linvel', allow_undeclared_parameters=True,
            automatically_declare_parameters_from_overrides=True)
        
        self.update_frequency = 10
        self.timer_1 = self.create_timer(1.0/self.update_frequency, self.takeoff)
        self.timer_2 = self.create_timer(1.0/self.update_frequency, self.landing)
        # get parameters
        self.agent_id = self.get_parameter('agent_id').value
        self.init_pos = self.get_parameter('init_pos').value

        # initialize pose subscription
        self.current_pose = Pose(None, None, None, None)
        self.subscription = pose_subscribe(pose_handler, pose_topic, self, self.current_pose, pose_callback)

        # button subscription
        self.takeoff_trigger_subscription = self.create_subscription(Empty, '/takeoff', self.takeoff_init, 10)
        self.land_trigger_subscription = self.create_subscription(Empty, '/land', self.landing_init, 10)
        self.experiment_trigger_subscription = self.create_subscription(Empty, '/experiment_trigger', self.start_experiment, 10)
        # subscription to trajectory topic
        self.publishers_vel = self.create_publisher(Twist, 'lin_vel', 1)

        # Set default height
        self.height = 1.0

        self.pos_target = np.zeros(3)
        self.pos_target[0:2] = self.init_pos[0:2]
        self.pos_target[-1] = self.height

        self.kp = 0.4
        self.kv = 0.01

        self.take = False
        self.land = False

        self.get_logger().info('Guidance {} started'.format(self.agent_id))

    def takeoff_init(self,_):
        self.get_logger().info('Starting takeoff')
        self.take = True


    def takeoff(self):
        
        if not self.take:
            return

        msg = Twist()
        name = 'Agent_{}'.format(self.agent_id)
        u = - self.kp*(self.current_pose.position - self.pos_target) - self.kv*(self.current_pose.velocity)
        string = f'pos =   {self.current_pose.position[0]:.2f} {self.current_pose.position[1]:.2f} {self.current_pose.position[2]:.2f}'
        string = f'u =     {u[0]:.2f} {u[1]:.2f} {u[2]:.2f}'

        msg.linear.x = u[0]
        msg.linear.y = u[1]
        msg.linear.z = u[2]
        msg.angular.z = 0.0

        self.publishers_vel.publish(msg)

    def landing_init(self,_):
        self.get_logger().info('Starting landing')

        self.land = True

    def landing(self):

        if not self.land:
            return

        msg = Twist()
        name = 'Agent_{}'.format(self.agent_id)
        self.pos_target[-1] = 0.0
        u = - self.kp*(self.current_pose.position[:3] - self.pos_target) - self.kv*(self.current_pose.velocity[:3])
        msg.linear.x = u[0]
        msg.linear.y = u[1]
        msg.linear.z = u[2]
        msg.angular.z = 0.0

        self.publishers_vel.publish(msg)

    def start_experiment(self,_):
        self.take = False
        self.land = False