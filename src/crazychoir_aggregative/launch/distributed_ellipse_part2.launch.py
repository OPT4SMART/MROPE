"""Virtual experiment (paper Sec. IV-A), part 2/2: distributed obstacle compression.

Starts one ``crazychoir_distributed_ellipse_ellipse`` node per drone. Each drone
knows only a random subset of the 16 trees and runs the active-constraint
consensus (Algorithm 'constraintcons') with its neighbours on the same
Erdos-Renyi graph (seed 2) used by part 1. Launch it after
``distributed_ellipse_part1.launch.py``.
"""
import os
import numpy as np
import pathlib
import sys
import cvxpy as cp
import dill
from datetime import datetime
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

from webots_ros2_driver.webots_launcher import WebotsLauncher

from disropt.utils.graph_constructor import binomial_random_graph, ring_graph, metropolis_hastings
from numpy.polynomial import Polynomial as poly


freq_reference = 1 # [Hz]
freq_collision = 7 # [Hz] PSF rate (paper: 7 Hz)
freq_plotter = 4 # [Hz]
freq_ellipse = 4 # [Hz]
freq_controller = 100 # [Hz]

sensing_distance = 1.0  # [m]

package_dir = get_package_share_directory('crazychoir_aggregative')

def generate_launch_description():

    N = 5
    Horizon = 35  # PSF prediction horizon T (paper: 35)
    r_obs = 0.15
    r_ag = 0.1

    seed = 2
    auto_trigger = True
    save_path = "/home/opt4smart/crazychoir_ws/src/crazychoir_aggregative/data/vexp_distributed"
    # output folder, can be overridden with `save_path:=<folder>`
    for arg in sys.argv:
        if arg.startswith('save_path:='):
            save_path = arg.split(':=')[1]
    u_dim = 2
    x_dim = 4


    Adj = binomial_random_graph(N, p=0.5, seed=seed)
    W = metropolis_hastings(Adj)

    trees_area = [3.0,3.0]  
    n_obs = 16
    obs = []
    rows = int(n_obs ** 0.5)  
    cols = rows
    start_x = -trees_area[0] + r_obs
    start_y = -trees_area[1] + r_obs
    dx = 2* (trees_area[0] - r_obs) / (rows - 1)
    dy = 2* (trees_area[1] - r_obs) / (cols - 1)
    
    for i in range(rows):
        for j in range(cols):
            if len(obs) < n_obs:
                x = (start_x + i * dx)
                y = (start_y + j * dy)
                obs.append([x, y, 0.0])


    launch_description = []


    obs_2d = [o[:2] for o in obs]

    obs_chunks = np.array_split(np.random.permutation(obs_2d), N)

    for i in range(N):

        in_neighbors  = np.nonzero(Adj[:, i])[0].tolist()
        out_neighbors = np.nonzero(Adj[i, :])[0].tolist()
        weights = W[i,:].tolist()
        flat_chunk = obs_chunks[i].flatten().tolist()


        launch_description.append(Node(
            package='crazychoir_aggregative',
            executable='crazychoir_distributed_ellipse_ellipse',
            output='screen',
            namespace=f'agent_{i}',
            prefix=f'xterm -title "ellipse_{i}" -geometry 100x7+1320+{int(135*(i))} -hold -e ',
            parameters=[{
                'agent_id': i, 
                'n_agents': N, 
                'prediction_horizon': Horizon,
                'obstacles': flat_chunk,
                'r_obstacle': r_obs,
                'freq_reference': float(freq_ellipse),
                'in_neigh': in_neighbors,
                'out_neigh': out_neighbors,
                'weights': weights,
                'save_path': save_path,
                }]))
        
  
    return LaunchDescription(launch_description)