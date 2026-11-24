"""ROS 2 wrapper of the centralized PSF baseline (Monte Carlo comparison vs. number of drones).

A single node subscribes to the states and desired references of all the drones, solves one joint MPC with :class:`~choirbot.collision.safety_filters.CentralizedPredictiveSafetyFilter` and publishes the safe reference of each drone.
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3, PoseStamped 
from std_msgs.msg import Float64MultiArray, Empty
from trajectory_msgs.msg import JointTrajectoryPoint as TrajectoryPoint
from typing import Callable

import numpy as np
import dill
import os
import time
import shutil
from functools import partial
from .. import Pose
from ..utils.position_getter import pose_subscribe

from .safety_filters import CentralizedPredictiveSafetyFilter

class CentralizedDoubleIntegratorCollisionAvoidancePSF(Node):

    def __init__(self,pose_handler: str=None, pose_topic: str=None, pose_callback:Callable = None, N: int=1, node_frequency: float = 10.0, 
                 topic_msg=Vector3, topic_name: str = 'acceleration', 
                 safety_filter = None, save_path: str = None, 
                 Kp: float = 0.1, Kd: float = 0.1, 
                 topic_msg_des=Vector3, topic_name_des: str = 'acceleration_des'):
        
        super().__init__('centralized_psf_node')
        
        self.N_ag = N
        self.node_frequency = node_frequency
        self.safety_filter = safety_filter
        self.save_path = save_path
        self.Kp = Kp
        self.Kd = Kd
        
        self.topic_msg = topic_msg
        self.topic_name = topic_name
        self.topic_msg_des = topic_msg_des
        self.topic_name_des = topic_name_des

        self.states = [[0.0, 0.0, 0.0, 0.0] for _ in range(self.N_ag)]
        self.desired_inputs = [[0.0, 0.0] for _ in range(self.N_ag)]
        self.desired_inputs_z = [0.5 for _ in range(self.N_ag)]
        self.current_z = [0.0 for _ in range(self.N_ag)]
        self.des_inputs_received = [False for _ in range(self.N_ag)]

        self.B = None
        self.c = None
        self.c_ell = None
        self.landing = False

        self.t_MPC_list = []
        self.saving_counter = 0

        self.current_poses = []
        self.pose_subs = []
        self.des_input_subs = []
        self.safe_input_pubs = []

        for i in range(self.N_ag):
            topic = f'/agent_{i}/{pose_topic}'
            self.current_poses.append(Pose(None, None, None, None))
            self.pose_subs.append(pose_subscribe(pose_handler, topic, self, self.current_poses[i], pose_callback))
 
            
            self.des_input_subs.append(
                self.create_subscription(self.topic_msg_des, f'/agent_{i}/{self.topic_name_des}', partial(self.desired_input_callback, agent_id=i), 1)
            )
            
            self.safe_input_pubs.append(
                self.create_publisher(self.topic_msg, f'/agent_{i}/{self.topic_name}', 10)
            )

        self.create_subscription(Float64MultiArray, '/ellipse_traj', self.ellipse_callback, 10)
        self.create_subscription(Float64MultiArray, '/target_traj', self.target_callback, 10)
        self.create_subscription(Float64MultiArray, '/c_ell_traj', self.c_ell_callback, 10)
        self.create_subscription(Empty, '/land', self.landing_callback, 10)

        self.timer = self.create_timer(1.0 / self.node_frequency, self.compute_safe_input)
        self.get_logger().info(f'Centralized PSF Node started for {self.N_ag} agents at {self.node_frequency} Hz.')

    def desired_input_callback(self, msg, agent_id):
        self.desired_inputs[agent_id] = [msg.pose.position.x, msg.pose.position.y]
        self.desired_inputs_z[agent_id] = msg.pose.position.z
        self.des_inputs_received[agent_id] = True

    def landing_callback(self, msg):
        self.landing = True
        self.save_results()
        self.get_logger().info('Landing triggered')

    def ellipse_callback(self, msg):
        self.B = [[np.array(msg.data[i:i+4]).reshape(2, 2)] for i in range(0, len(msg.data), 4)]

    def target_callback(self, msg):
        self.c = [ [[msg.data[i+j:i+j+1]] for j in range(2)] for i in range(0, len(msg.data), 2)]

    def c_ell_callback(self, msg):
        self.c_ell = [ [[msg.data[i+j:i+j+1]] for j in range(2)] for i in range(0, len(msg.data), 2)]

    def compute_safe_input(self):
        for i in range(self.N_ag):
            if self.current_poses[i].position is None:
                return
            
        if self.c is None or self.c_ell is None:
            return

        if not all(self.des_inputs_received):
            return

        if self.landing:
            for i in range(self.N_ag):
                self.desired_inputs_z[i] -= 0.1 / self.node_frequency 
                if self.desired_inputs_z[i] < 0.0:
                    self.desired_inputs_z[i] = 0.0

        self.safety_filter.get_target(c=self.c)
        self.safety_filter.get_ellipse(Blist=self.B, cellist=self.c_ell)
        self.get_states()

        safe_inputs, t_MPC = self.safety_filter.filter_desired_input(
            all_states=self.states,
            all_desired_inputs=self.desired_inputs,
            obstacles=[]
        )
        
        self.t_MPC_list.append(t_MPC)
        self.check_for_saving()

        if safe_inputs is None:
            self.get_logger().warn("CENTRALIZED PROBLEM INFEASIBLE. Applying fallback to all.")
            M_small = getattr(self.safety_filter, 'M_small', np.eye(2))
            
            for i in range(self.N_ag):
                p_star = self.project_onto_ellipse(np.array(self.desired_inputs[i][:2]), np.array(self.c_ell[1]).flatten(), M_small)
                ep = p_star - np.array(self.states[i][:2])
                acc_des = np.zeros(2)
                state_des = (np.array(self.states[i][:2]) + 0.4 * ep / np.linalg.norm(ep)).tolist() + [0.0, 0.0]
                self.send_safe_input(i, acc_des.tolist(), state_des)
        else:
            next_states_matrix = self.safety_filter.x.value[:, 1].reshape(self.N_ag, 4)
            
            for i in range(self.N_ag):
                safe_u_i = safe_inputs[i].tolist()
                next_state_i = next_states_matrix[i].tolist()
                self.send_safe_input(i, safe_u_i, next_state_i)

    def send_safe_input(self, agent_id, safe_input, next_state):
        if 'traj' in self.topic_name:
            self.send_safe_input_traj(agent_id, safe_input, next_state)
        else:
            self.send_safe_input_fullstate(agent_id, safe_input, next_state)

    def send_safe_input_fullstate(self, agent_id, safe_input, next_state):
        msg = self.topic_msg()
        msg.pose.position.x = next_state[0]
        msg.pose.position.y = next_state[1]
        msg.pose.position.z = self.desired_inputs_z[agent_id]
        
        msg.vel.linear.x = next_state[2]
        msg.vel.linear.y = next_state[3]
        
        msg.acc.linear.x = safe_input[0]
        msg.acc.linear.y = safe_input[1]
        msg.acc.linear.z = 0.001 * (self.desired_inputs_z[agent_id] - self.current_z[agent_id])
        
        self.safe_input_pubs[agent_id].publish(msg)

    def send_safe_input_traj(self, agent_id, safe_input, next_state):
        msg = self.topic_msg()
        msg.joint_names.append(f'Agent_{agent_id}')

        point = TrajectoryPoint()
        point.positions = [next_state[0], next_state[1], self.desired_inputs_z[agent_id]]
        point.velocities = [next_state[2], next_state[3], 0.0]
        point.accelerations = [safe_input[0], safe_input[1], 0.001 * (self.desired_inputs_z[agent_id] - self.current_z[agent_id])]

        msg.points.append(point)        
        self.safe_input_pubs[agent_id].publish(msg)

    def project_onto_ellipse(self, p, c, M):
        if (p-c).T @ M @ (p-c) <= 1:
            return p
        p_star = c + (1/np.sqrt((p-c).T @ M @ (p-c))) * (p-c)
        return p_star

    def check_for_saving(self):
        self.saving_counter += 1
        if self.saving_counter > 140:
            self.saving_counter = 0
            self.save_results()

    def save_results(self):
        if self.save_path is None:
            return
            
        try:
            os.makedirs(self.save_path, exist_ok=True)
        except Exception as e:
            self.get_logger().error(f'Error creating folder "{self.save_path}": {e}')
            return
        
        src = os.path.join(self.save_path, 'centralized_tMPC.pkl')
        dst = os.path.join(self.save_path, 'centralized_tMPC_old.pkl')
        
        if os.path.exists(src):
            shutil.copyfile(src, dst)
            
        with open(src, 'wb') as output:
            dill.dump([self.t_MPC_list], output, dill.HIGHEST_PROTOCOL)
            output.flush()
            os.fsync(output.fileno())
            
        self.get_logger().info('###################### CENTRALIZED DATA SAVED ######################')

    def get_states(self):
        for i in range(self.N_ag):
            self.states[i] = self.current_poses[i].position[:2].tolist() + self.current_poses[i].velocity[:2].tolist()