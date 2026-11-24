"""Obstacle-compression node (single node, Section 'Obstacle Compression Node').

Used by the Monte Carlo campaigns (``montecarlo_n_robots`` and ``montecarlo_vel``). At every step it reads the target trajectory over the horizon (an A*-generated path smoothed by a cubic spline, passed by the launch file), solves the maximum-volume inscribed ellipse problem for each predicted target position and publishes the safe-ellipse sequence (``ellipse_traj``, ``c_ell_traj``), the predicted target trajectory (``target_traj``) and the current target position (``target``).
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
        rows = 16
        trans = (rows - 1)/2
        l_grid = (rows - 1)/(2*trans)
        rr = 0.6
        self.obs_list = []
        for i in range(self.n_obs):
            xx_node = np.ceil((self.obs[i, 0] + trans) / l_grid)
            yy_node = np.ceil((self.obs[i, 1] + trans) / l_grid)
            self.obs_list.append((xx_node, yy_node))
            self.obs_list.append((xx_node, yy_node -1))
            self.obs_list.append((xx_node -1, yy_node))
            self.obs_list.append((xx_node - 1, yy_node - 1))


        G = nx.grid_2d_graph(rows, rows)
        nx.set_edge_attributes(G, {e: self.g(e[0], e[1]) for e in G.edges()}, 'cost')
        bb = (round((rows-1)*(self.init_pos[0] + trans)/(2*trans)), round((self.init_pos[1] + trans) * (rows-1)/(2*trans)))
        gg = (rows-1 - bb[0], rows-1 - bb[1])
        shortest_path = nx.astar_path(G, bb, gg, heuristic=self.h, weight='cost')
        self.target = np.zeros((len(shortest_path)-1, 2))
        for i,node in enumerate(shortest_path[1:]):
            self.target[i:(i+1)] = np.array([node[0] * l_grid - trans, node[1] * l_grid - trans])
        
        self.target = np.insert(self.target, 0, self.init_pos[:2].reshape(-1, 2), axis=0)

        self.target_old = self.target.copy()

        duration = self.get_parameter('target_traj_duration').value
        self.target, mean_velocity = self.compute_2D_spline(duration, int(duration*self.frequency), self.target) 

        total_length = 0.0
        for i in range(self.target.shape[0]-1):
            total_length += np.linalg.norm(self.target[i+1] - self.target[i])

        self.save_data(mean_velocity)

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
            return np.tile(self.target[0], (self.T_hor + 1, 1))
        else:
            c = np.zeros((self.T_hor+1,self.dim))
            for i in range(self.T_hor+1):
                c[i] = self.target[np.clip(self.t+i,0,self.target.shape[0]-1)]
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


    def compute_2D_spline(self, traj_duration: float = 10.0, traj_samples: int = 100, positions: np.ndarray = None, velocity_borders: np.ndarray = np.zeros((2, 2)), acceleration_borders: np.ndarray = np.zeros((2, 2))):
        
        if positions is None:
            raise ValueError("Positions must be provided for trajectory computation.")
        
        # Compute path length and time intervals
        diffs = np.diff(positions, axis=0)
        segment_lengths = np.linalg.norm(diffs, axis=1)
        path_length = np.sum(segment_lengths)
        time_intervals = segment_lengths / path_length * traj_duration
        
        # Compute time instants and insert midpoints
        time_instants = np.insert(np.cumsum(time_intervals), 0, 0.0)
        time_instants = np.array(time_instants)
        mid_start = 0.5 * (time_instants[0] + time_instants[1])
        mid_end = 0.5 * (time_instants[-2] + time_instants[-1])
        time_instants = np.insert(time_instants, 1, mid_start)
        time_instants = np.insert(time_instants, -1, mid_end)
        
        T = np.diff(time_instants)
        
        # Compute spline coefficients for each dimension
        coeffs = [
            self.compute_spline_coefficients(
                T,
                positions[:, i].tolist(),
                velocity_borders[i].tolist(),
                acceleration_borders[i].tolist()
            )
            for i in range(2)
        ]
        coeffs = np.array(coeffs)
        
        # Generate target trajectory efficiently
        t = np.linspace(0, traj_duration, traj_samples)
        target = np.empty((0, 2))
        target_velocity = np.empty((0, 2))
        for i in range(len(time_instants) - 1):
            mask = (t > time_instants[i]) & (t <= time_instants[i + 1])
            dt = t[mask] - time_instants[i]
            x = poly(coeffs[0, i, :])(dt)
            y = poly(coeffs[1, i, :])(dt)
            dx = poly((coeffs[0, i, 1:]).T*np.arange(1,4))(dt)
            dy = poly((coeffs[1, i, 1:]).T*np.arange(1,4))(dt)
            target = np.vstack([target, np.column_stack([x, y])])
            target_velocity = np.vstack([target_velocity, np.column_stack([dx, dy])])

        # Compute mean velocity
        mean_velocity = np.mean(np.linalg.norm(target_velocity, axis=1))
        
        return target, mean_velocity

    def compute_spline_coefficients(self,T,q,a,v):
        """
        See Chapter §4.4.4 of "Trajectory planning for automatic machines and robots", L.Biagiotti, C. Melchiorri 
        """
        # Number of point extended to allow initial and final velociti and acceleration constraints
        N = len(q) + 1

        # Let's define the linear system Aw=c
        # Compute A
        A = np.zeros((N-1,N-1))
        for i in range(1,N-2):
            A[i,i-1] = T[i]
            A[i,i] = 2*(T[i] + T[i+1])
            A[i,i+1] = T[i+1]
        A[0,0] = 2*T[1] + T[0]*(3+T[0]/T[1])
        A[0,1] = T[1]
        A[1,0] -= T[0]*T[0]/T[1]
        A[-2,-1] -=  T[-1]*T[-1]/T[-2]
        A[-1,-2] = T[-2]
        A[-1,-1] = 2*T[-2]+T[-1]*(3+T[-1]/T[-2])

        # Compute c
        c = np.zeros(N-1)
        for i in range(1,N-2):
            c[i] = (q[i+1]-q[i])/T[i+1] -(q[i]-q[i-1])/T[i]
        c[0] = (q[1]-q[0])/T[1] - v[0]*(1+T[0]/T[1]) - a[0]*T[0]*(0.5+T[0]/T[1]/3)
        c[1] = (q[2]-q[1])/T[2] -(q[1]-q[0])/T[0] + v[0]*T[0]/T[1] + a[0]*T[0]*T[0]/T[1]/3
        c[-2] = (q[-1]-q[-2])/T[-2] -(q[-2]-q[-3])/T[-3] - v[1]*T[N-1]/T[N-2] + a[1]*T[N-1]*T[N-1]/T[N-2]/3
        c[-1] = (q[-2]-q[-1])/T[-2] + v[1]*(1+T[N-1]/T[N-2]) - a[1]*(0.5+T[N-1]/T[N-2]/3)*T[N-1]
        c *= 6

        # Solve the linear system finding the accellerations in the intermediate points
        w = (np.linalg.inv(A)@c).tolist()

        # Append initial and final accelerations
        w.insert(0,a[0])
        w.append(a[1])

        # Compute two extra point
        q_extra = [
                    q[0]+T[0]*v[0]+T[0]*T[0]*a[0]/3+T[0]*T[0]/6*w[1],
                    q[-1]-T[-1]*v[1]+T[-1]*T[-1]/3*a[1]+T[-1]*T[-1]/6*w[-2]
                ] 
        q.insert(1,q_extra[0])
        q.insert(N-1,q_extra[1])

        # Compute the spline coefficient
        a = np.zeros((N,4))
        for k in range(N):
            a[k,0] = q[k]
            a[k,1] = (q[k+1]-q[k])/T[k]-T[k]/6*(w[k+1]+2*w[k])
            a[k,2] = w[k]/2
            a[k,3] = (w[k+1]-w[k])/6/T[k]
            
        return a

def main():
    rclpy.init()
    ellipse = Ellipse()
    rclpy.spin(ellipse)
    rclpy.shutdown()