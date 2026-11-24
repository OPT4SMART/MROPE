"""Obstacle-compression node for the huge-forest scalability test.

Same as ``ellipse.py`` but the target follows a pre-computed trajectory through a forest with ``n_obs`` obstacles. Used by ``huge_forest_webots.launch.py`` (MRoPE side of the compression-vs-linear-baseline comparison).
"""
from rclpy.node import Node
import rclpy
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import Vector3
from std_msgs.msg import Empty
import matplotlib.pyplot as plt
import networkx as nx
import dill
from datetime import datetime
import os

import numpy as np
import cvxpy as cp

from numpy.polynomial import Polynomial as poly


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
        self.n_obs = self.get_parameter('n_obs').value
        self.dim = self.get_parameter('dim').value
        self.obs = np.array(self.get_parameter('obs').value).reshape(self.n_obs,self.dim+1)
        self.r_obs = self.get_parameter('r_obs').value
        self.r_ag = self.get_parameter('r_ag').value
        self.init_pos = np.array(self.get_parameter('initial_position').value).reshape(self.dim+1)
        self.save_path = self.get_parameter('save_path').value
        self.target_trajectory = np.array(self.get_parameter('target_trajectory').value).reshape(-1,self.dim)
        print(f'Target trajectory shape: {self.target_trajectory.shape}')
        self.B = np.zeros((self.dim,self.dim))
        self.c_ell = np.zeros((self.dim))

        self.experiment_trigger_subscription = self.create_subscription(Empty, '/experiment_trigger', self.start_experiment, 10)

        self.auto_trigger = self.get_parameter_or('auto_trigger').value
        if self.auto_trigger is not None:
            if self.auto_trigger:
                self.get_logger().info('Auto trigger ON. Waiting 20s and then starting optimization...')
                self.auto_trigger_timer = self.create_timer(20, self.trigger)
        else:
            self.auto_trigger = False
        self.init = True
        self.t = -100

        self.Minit = None

        self.T_hor = self.get_parameter('T_hor').value


        duration = self.get_parameter('target_traj_duration').value
        

        gamma1 = self.get_parameter('gamma1').value
        gamma2 = self.get_parameter('gamma2').value


        # Decision variables
        self.BB = cp.Variable((self.dim,self.dim), symmetric=True)
        self.cell = cp.Variable((self.dim))
        self.a = cp.Parameter((self.n_obs,self.dim))
        self.b = cp.Parameter((self.n_obs,1))
        self.c = cp.Parameter(self.dim)
        self.atc = cp.Parameter((self.n_obs,1))
        constraints = [self.BB >> 0]
        constraints += [cp.norm(self.BB@self.a[i]) + self.a[i]@self.cell <= self.b[i] for i in range(self.n_obs)]
        objective = cp.Maximize(gamma1*cp.log_det(self.BB) - gamma2*cp.norm(self.cell - self.c)**2)
        # Define the problem
        self.problem = cp.Problem(objective, constraints)

    def h(self,v1, v2):
        x1, y1 = v1
        x2, y2 = v2
        return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

    def g(self,v1, v2):
        if(v2 in self.obs_list):
            return 100000
        if(v1 in self.obs_list):
            return 100000
        x1, y1 = v1
        x2, y2 = v2
        if x1 == x2 or y1 == y2:  # If v1 and v2 are horizontally/vertically adjacent
            return 1
        else:
            return 1.4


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
            return np.tile(self.target_trajectory[0], (self.T_hor + 1, 1))
        else:
            c = np.zeros((self.T_hor+1,self.dim))
            for i in range(self.T_hor+1):
                c[i] = self.target_trajectory[np.clip(self.t+i,0,self.target_trajectory.shape[0]-1)]
            self.t += 1
            return c

    def start_experiment(self,_):
        self.init = False


    def save_data(self, v):
        try:
            os.makedirs(self.save_path)
        except FileExistsError:
            print('Folder "{}" already exists'.format(self.save_path))
        except FileNotFoundError:
            print('Parent folder of "{}" does not exist.'.format(self.save_path))
            return
        
        with open(self.save_path + f'/target_velocity.pkl', 'wb') as output:
            dill.dump(v, output, dill.HIGHEST_PROTOCOL)

        print('###################### DATA SAVED ######################')

        return


def main():
    rclpy.init()
    ellipse = Ellipse()
    rclpy.spin(ellipse)
    rclpy.shutdown()