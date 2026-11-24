"""Obstacle-compression node for the real-world experiment (single node).

Reads the TurtleBot pose from Vicon, publishes its reference trajectory (``tb_target/position``), the predicted target trajectory (``target_traj``), the target position (``target``) and the safe-ellipse sequence (``ellipse_traj``, ``c_ell_traj``) computed with the maximum-volume inscribed ellipse problem around the physical obstacles.
"""
from rclpy.node import Node
import rclpy
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import Vector3
from std_msgs.msg import Empty
import matplotlib.pyplot as plt
from nav_msgs.msg import Odometry

import numpy as np
import cvxpy as cp

from choirbot import Pose
from choirbot.utils.position_getter import pose_subscribe


class Ellipse(Node):
    # def __init__(self,r_obs: float = 1.0, r_ag: float = 0.3, obs, T_hor: int = 10):
    def __init__(self):
        super().__init__('ellipse', allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
        self.frequency = self.get_parameter('frequency').value
        
        self.timer = self.create_timer(1.0/self.frequency, self.publish_ellipse)


        self.publisher_ellipse = self.create_publisher(Float64MultiArray, 'ellipse_traj', 10)
        self.publisher_c_ell = self.create_publisher(Float64MultiArray, 'c_ell_traj', 10)
        self.publisher_target_traj = self.create_publisher(Float64MultiArray, 'target_traj', 10)
        self.publisher_target = self.create_publisher(Vector3, 'target', 10)
        self.publisher_target_tb = self.create_publisher(Vector3, 'tb_target/position', 10)
        self.n_obs = self.get_parameter('n_obs').value
        self.dim = self.get_parameter('dim').value
        self.obs = np.array(self.get_parameter('obs').value).reshape(self.n_obs,self.dim+1)
        self.r_obs = self.get_parameter('r_obs').value
        self.r_ag = self.get_parameter('r_ag').value
        self.arena_size = self.get_parameter('arena_size').value
        self.init_pos = np.array(self.get_parameter('initial_position').value).reshape(self.dim+1)
        self.len_path = self.get_parameter('len_path').value
        self.B = np.zeros((self.dim,self.dim))
        self.c_ell = np.zeros((self.dim))

        self.experiment_trigger_subscription = self.create_subscription(Empty, '/experiment_trigger', self.start_experiment, 10)

        # initialize pose subscription
        self.target_pose = Pose(None, None, None, None)
        self.target_subscription = pose_subscribe('vicon', '/vicon/tb0/tb0', self, self.target_pose)

        self.auto_trigger = self.get_parameter_or('auto_trigger').value
        if self.auto_trigger is not None:
            if self.auto_trigger:
                self.get_logger().info('Auto trigger ON. Waiting 20s and then starting optimization...')
                self.auto_trigger_timer = self.create_timer(20, self.trigger)
        else:
            self.auto_trigger = False
        self.init = True
        self.start_index = 0

        self.Minit = None

        self.T_hor = self.get_parameter('T_hor').value
        self.max_iter = self.get_parameter('max_iter').value

        self.frequency_ref_tb = 7/3
        self.timer_tb = self.create_timer(1.0/self.frequency_ref_tb, self.publish_target_tb)


        gamma1 = self.get_parameter('gamma1').value
        gamma2 = self.get_parameter('gamma2').value

        self.target = np.zeros((self.T_hor+1,2))
        self.target_ref = self.generate_lemniscate(self.max_iter, self.arena_size[0]-1.5, self.arena_size[1]-1.5)

        # Decision variables
        self.BB = cp.Variable((self.dim,self.dim), symmetric=True)
        self.cell = cp.Variable((self.dim))
        self.a = cp.Parameter((self.n_obs,self.dim))
        self.a_box = np.array([[0,1],[0,-1],[-1,0],[1,0]])
        self.b_box = np.array([[self.arena_size[1]],[self.arena_size[1]],[self.arena_size[0]],[self.arena_size[0]]])
        self.b = cp.Parameter((self.n_obs,1))
        self.c = cp.Parameter(self.dim)
        self.atc = cp.Parameter((self.n_obs,1))
        constraints = [self.BB >> 0]
        constraints += [cp.norm(self.BB@self.a[i]) + self.a[i]@self.cell <= self.b[i] for i in range(self.n_obs)]
        constraints += [cp.norm(self.BB@self.a_box[i]) + self.a_box[i]@self.cell <= self.b_box[i] for i in range(self.a_box.shape[0])]
        objective = cp.Maximize(gamma1*cp.log_det(self.BB) - gamma2*cp.norm(self.cell - self.c)**2)
        # Define the problem
        self.problem = cp.Problem(objective, constraints)

        self.target_traj_index = 0

    def generate_lemniscate(self, max_iter, max_x, max_y):
        """
        Generates the Lemniscate of Gerono target reference.

        Args:
            max_iter (int): Number of iterations for the target reference.
            max_x (float): Maximum x scaling factor.
            max_y (float): Maximum y scaling factor.

        Returns:
            np.ndarray: Target reference array of shape (max_iter, 2).
        """
        target_ref = np.zeros((max_iter, 2))
        t = np.linspace(-np.pi/2, np.pi/2, max_iter)

        # Lemniscate of Gerono
        x = max_x * np.sin(t)
        y = 2*max_y * np.sin(t) * np.cos(t)
        target_ref[:, 0] = x
        target_ref[:, 1] = y

        return target_ref
    
    def maximize(self,c):
        a = np.zeros((self.n_obs,self.dim))
        b = np.zeros((self.n_obs,1))
        atc = np.zeros((self.n_obs,1))
        self.c.value = c
        for i in range(self.n_obs):
            a[i] = self.unit_vector(self.obs[i,:2],c)
            b[i] = (self.obs[i,:2] - self.r_obs*a[i]).T@a[i]
            atc[i] = a[i].T@c
        self.a.value = a
        self.b.value = b
        self.atc.value = atc

        # Solve the problem
        self.problem.solve()
        if self.problem.status != cp.OPTIMAL:
            print('The problem is not optimal')
        else:
            self.B = self.BB.value
            self.c_ell = self.cell.value

    def unit_vector(self,p,c):
        return (p-c)/np.linalg.norm(p-c)

    def ellipse_generator(self,c):
        B_temp = np.zeros((self.T_hor+1,self.dim,self.dim))
        c_elltemp = np.zeros((self.T_hor+1,self.dim))

        for i in range(self.T_hor+1):
            self.maximize(c[i])
            B_temp[i] = self.B
            c_elltemp[i] = self.c_ell

        return B_temp,c_elltemp
    

    def publish_target_tb(self):
       
        if self.init:
            return
        
        msg = Vector3()
        msg.x = self.target_ref[self.target_traj_index,0]
        msg.y = self.target_ref[self.target_traj_index,1]
        msg.z = 0.0
        self.publisher_target_tb.publish(msg)


        if self.target_traj_index < self.max_iter - self.T_hor - 2:       
            self.target_traj_index += int(7.0 / self.frequency_ref_tb) 


    def publish_ellipse(self):

           
        c = self.target_traj()
        B,c_ell = self.ellipse_generator(c)

        msg = Float64MultiArray()
        msg.data = list(B.flatten())
        self.publisher_ellipse.publish(msg)

        msg = Float64MultiArray()
        msg.data = list(c_ell.flatten())
        self.publisher_c_ell.publish(msg)

        msg = Float64MultiArray()
        msg.data = list(c.flatten())
        self.publisher_target_traj.publish(msg)

        msg = Vector3()
        msg.x = c[0,0]
        msg.y = c[0,1]
        msg.z = 0.0
        self.publisher_target.publish(msg)


    def trigger(self):
        self.destroy_timer(self.auto_trigger_timer)
        self.init = False


    def target_traj(self):
        if self.init:
            return np.tile(self.target_ref[0], (self.T_hor + 1, 1))
        else:
            return self.update_target_pos()

    def start_experiment(self,_):
        self.init = False


    def find_closest_points(self,x,y,x0,y0):
        distances = np.sqrt((x - x0) ** 2 + (y - y0) ** 2)
        return np.argmin(distances)

    def update_target_pos(self):
        range_length = 20
        range_start = np.clip(self.start_index - range_length, 0, self.max_iter - self.T_hor - 2)
        range_end   = np.clip(self.start_index + range_length, 0, self.max_iter - self.T_hor - 2)

        x = self.target_ref[range_start:range_end, 0]
        y = self.target_ref[range_start:range_end, 1]

        start_index_local = self.find_closest_points(x, y, 
                                                    self.target_pose.position[0],
                                                    self.target_pose.position[1])
        # Convert back to global index
        self.start_index = range_start + start_index_local


        indices = np.clip(self.start_index + np.arange(self.T_hor+1), 0, self.max_iter-1)
        target = self.target_ref[indices]

        return target

def main():
    rclpy.init()
    ellipse = Ellipse()
    rclpy.spin(ellipse)
    rclpy.shutdown()