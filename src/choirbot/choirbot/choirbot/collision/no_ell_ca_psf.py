"""ROS 2 wrapper of the linear-constraint baseline PSF (no ellipse compression).

Same interface as :class:`DoubleIntegratorCollisionAvoidancePSF`, but it does not subscribe to the ellipse topics and passes the static obstacles to :class:`~choirbot.collision.safety_filters.PredictiveSafetyFilterNoEll`.
"""
import os
import time
import dill
import shutil
import numpy as np
from typing import Callable

from geometry_msgs.msg import Vector3
from std_msgs.msg import Float64MultiArray, Empty
from trajectory_msgs.msg import JointTrajectoryPoint as TrajectoryPoint

from .collision_avoidance import CollisionAvoidance
from .safety_filters import SafetyFilterStrategy
from . import DoubleIntegratorCollisionAvoidance

class DoubleIntegratorCollisionAvoidancePSFNoEll(DoubleIntegratorCollisionAvoidance):

    def __init__(self, pose_handler: str = None, pose_topic: str = None, pose_callback: Callable = None,
                 node_frequency: float = 10.0, topic_msg=Vector3, topic_name: str = 'acceleration',
                 safety_filter: SafetyFilterStrategy = None, save_path: str = None,
                 Kp: float = 0.1, Kd: float = 0.1, topic_msg_des=Vector3, topic_name_des: str = 'acceleration_des'):
        
        super().__init__(pose_handler, pose_topic, pose_callback, node_frequency,
                         topic_msg, topic_name, safety_filter)

        self.desired_input_z = 0.5
        self.topic_msg = topic_msg
        self.topic_msg_des = topic_msg_des
        self.topic_name_des = topic_name_des
        self.Kp = Kp
        self.Kd = Kd

        self.target_subscription = self.create_subscription(Float64MultiArray, '/target_traj', self.target_callback, 10)
        self.c = None

        self.land_trigger_subscription = self.create_subscription(Empty, '/land', self.landing_callback, 10)
        self.landing = False

        # Data logging
        self.t_MPC_list = []
        self.position_list = []
        self.target_list = []
        self.position_des_list = []
        self.start_moving = False
        self.data_saved = False
        self.saving_counter = 0
        self.save_path = save_path
        self.auto_trigger = True

        self.destroy_timer(self.timer_logger)

        # Desired input subscription
        if self.topic_msg != self.topic_msg_des:
            if self.destroy_subscription(self.subscriber_desired_input):
                self.get_logger().info(f'[agent_{self.agent_id}] - Destroyed previous subscription to desired input')
                self.subscriber_desired_input = self.create_subscription(
                    self.topic_msg_des, self.topic_name_des, self.get_desired_input, 1
                )
            else:
                raise ValueError(f'[agent_{self.agent_id}] - Destroying desired subscription failed, not created before')

    def landing_callback(self, msg):
        self.landing = True
        self.save_results()
        self.get_logger().info(f'[agent_{self.agent_id}] - Landing triggered')

    def get_obstacles(self):
        return [pose.position[:2].tolist() + [0.0, 0.0] for pose in self.closest_robots_poses]

    def get_desired_input(self, msg):
        self.desired_input = [msg.pose.position.x, msg.pose.position.y]
        self.desired_input_z = msg.pose.position.z

    def send_safe_input(self, safe_input, next_state):
        if 'traj' in self.topic_name:
            self.send_safe_input_traj(safe_input, next_state)
        else:
            self.send_safe_input_fullstate(safe_input, next_state)

    def send_safe_input_fullstate(self, safe_input, next_state):
        safe_input_msg = self.topic_msg()
        
        safe_input_msg.pose.position.x = next_state[0]
        safe_input_msg.pose.position.y = next_state[1]
        safe_input_msg.pose.position.z = self.desired_input_z
        
        safe_input_msg.pose.orientation.x = 0.0
        safe_input_msg.pose.orientation.y = 0.0
        safe_input_msg.pose.orientation.z = 0.0
        safe_input_msg.pose.orientation.w = 1.0

        safe_input_msg.vel.linear.x = next_state[2]
        safe_input_msg.vel.linear.y = next_state[3]
        safe_input_msg.vel.linear.z = 0.0

        safe_input_msg.acc.linear.x = safe_input[0]
        safe_input_msg.acc.linear.y = safe_input[1]
        safe_input_msg.acc.linear.z = 0.001 * (self.desired_input_z - self.current_pose.position[2])

        self.publisher_safe_input.publish(safe_input_msg)

    def send_safe_input_traj(self, safe_input, next_state):
        msg = self.topic_msg()
        msg.joint_names.append(f'Agent_{self.agent_id}')

        point = TrajectoryPoint()
        point.positions = [next_state[0], next_state[1], self.desired_input_z]
        point.velocities = [next_state[2], next_state[3], 0.0]
        point.accelerations = [
            safe_input[0], safe_input[1],
            0.001 * (self.desired_input_z - self.current_pose.position[2])
        ]
        
        msg.points.append(point)
        self.publisher_safe_input.publish(msg)

    def target_callback(self, msg):
        self.c = [[[msg.data[i + j : i + j + 1]] for j in range(2)] for i in range(0, len(msg.data), 2)]

    def compute_safe_input(self):
        if self.landing:
            self.desired_input_z = max(0.0, self.desired_input_z - (0.1 / self.node_frequency))

        if self.current_pose.position is None or self.c is None or self.desired_input is None:
            return

        self.safety_filter.get_target(c=self.c)

        safe_input = self.safety_filter.filter_desired_input(
            state=self.get_state(),
            desired_input=self.desired_input,
            obstacles=self.get_obstacles(),
        )

        next_state, t_MPC, _ = self.safety_filter.get_next_state()

        # Logging
        self.position_list.append(self.current_pose.position[:2])
        self.t_MPC_list.append([t_MPC, time.time()])
        self.target_list.append(self.c[0])
        self.position_des_list.append(self.desired_input[:2])
        self.check_for_saving()

        # INFEASIBLE CASE
        if safe_input is None:
            current_position = np.array(self.current_pose.position[:2], dtype=float)
            desired_position = np.array(self.desired_input[:2], dtype=float)
            
            ep = desired_position - current_position
            ep_norm = np.linalg.norm(ep)
            ep = ep / ep_norm if ep_norm > 1e-8 else np.zeros(2)

            state_des = (current_position + 0.22 * ep).tolist() + [0.0, 0.0]
            acc_des = [0.0, 0.0]

            print(f"INFEASIBLE. Sending -- px:{state_des[0]:.3f} py:{state_des[1]:.3f} "
                  f"vx:{state_des[2]:.3f} vy:{state_des[3]:.3f} ax:{acc_des[0]:.3f} ay:{acc_des[1]:.3f}")
            
            self.send_safe_input(acc_des, state_des)

        # FEASIBLE CASE
        else:
            if not all(isinstance(u_i, (int, float, np.floating)) for u_i in safe_input):
                raise ValueError(f'safe input {safe_input} must be a list of floats')
            self.send_safe_input(safe_input, next_state)

    def check_for_saving(self):
        self.saving_counter += 1
        if self.saving_counter > 140:
            self.saving_counter = 0
            self.save_results()

    def save_results(self):
        self.save_data()

    def save_data(self):
        try:
            os.makedirs(self.save_path, exist_ok=True)
        except Exception as e:
            print(f'Error creating folder "{self.save_path}": {e}')
            return

        src = os.path.join(self.save_path, f'agent_{self.agent_id}_tMPC.pkl')
        dst = os.path.join(self.save_path, f'agent_{self.agent_id}_tMPC_old.pkl')

        if os.path.exists(src):
            shutil.copyfile(src, dst)

        with open(src, 'wb') as output:
            dill.dump([self.t_MPC_list], output, dill.HIGHEST_PROTOCOL)
            output.flush()
            os.fsync(output.fileno())

        self.get_logger().info('###################### DATA SAVED ######################')