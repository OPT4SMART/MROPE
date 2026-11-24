"""Monte Carlo campaign of the distributed ellipse consensus (paper Sec. IV-B, Table I).

Runs only the target generator and the N distributed compression nodes (no
simulator, no drones), on randomized obstacles, target trajectory and
communication graph. The random seed of each trial is its run index. Every
agent appends, for each time step, the number of consensus iterations and the
Phase-1 time to ``<save_path>/consensus_metrics_agent_<i>.csv``.

    ros2 launch crazychoir_aggregative distributed_ellipse_montecarlo.launch.py seed:=0 save_path:=/tmp/consensus/0

Arguments: N (default 5), seed, duration [s], auto_trigger, max_iter, save_path.
The 50 runs of the paper are obtained with seed:=0..49 (``./montecarlo/run_montecarlo.sh consensus``).
"""
import os
import numpy as np
import dill
from datetime import datetime

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from disropt.utils.graph_constructor import binomial_random_graph, metropolis_hastings
from numpy.polynomial import Polynomial as poly

# --- FREQUENCIES AND CONSTANTS ---
freq_ellipse = 4.0 # [Hz]
Horizon = 10
r_obs = 0.15
u_dim = 2


def save_data(auto_trigger, save_path, obs):
    if auto_trigger:
        data_save_path = save_path
    else:
        data_save_path = save_path + '/data/' + str(datetime.now())[:-10].replace(':','').replace('.', '').replace(' ','_')

    try:
        os.makedirs(data_save_path)
    except FileExistsError:
        pass
    except FileNotFoundError:
        print('Parent folder of "{}" does not exist.'.format(data_save_path))
        return
    
    with open(data_save_path + f'/obstacles_position.pkl', 'wb') as output:
        dill.dump([obs], output, dill.HIGHEST_PROTOCOL)
    print('###################### OBSTACLES DATA SAVED ######################')


def save_target_vel(save_path, mean_target_vel):
    try:
        os.makedirs(save_path)
    except FileExistsError:
        pass
    except FileNotFoundError:
        return
    with open(save_path + f'/target_velocity.pkl', 'wb') as output:
        dill.dump(mean_target_vel, output, dill.HIGHEST_PROTOCOL)


def compute_2D_spline(traj_duration, traj_samples, positions, velocity_borders=np.zeros((2, 2)), acceleration_borders=np.zeros((2, 2))):
    if positions is None:
        raise ValueError("Positions must be provided for trajectory computation.")
    
    diffs = np.diff(positions, axis=0)
    segment_lengths = np.linalg.norm(diffs, axis=1)
    path_length = np.sum(segment_lengths)
    time_intervals = segment_lengths / path_length * traj_duration
    
    time_instants = np.insert(np.cumsum(time_intervals), 0, 0.0)
    time_instants = np.array(time_instants)
    mid_start = 0.5 * (time_instants[0] + time_instants[1])
    mid_end = 0.5 * (time_instants[-2] + time_instants[-1])
    time_instants = np.insert(time_instants, 1, mid_start)
    time_instants = np.insert(time_instants, -1, mid_end)
    
    T = np.diff(time_instants)
    
    coeffs = [compute_spline_coefficients(T, positions[:, i].tolist(), velocity_borders[i].tolist(), acceleration_borders[i].tolist()) for i in range(2)]
    coeffs = np.array(coeffs)
    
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

    mean_velocity = np.mean(np.linalg.norm(target_velocity, axis=1))
    
    return target, mean_velocity


def compute_spline_coefficients(T, q, a, v):
    N = len(q) + 1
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

    c = np.zeros(N-1)
    for i in range(1,N-2):
        c[i] = (q[i+1]-q[i])/T[i+1] -(q[i]-q[i-1])/T[i]
    c[0] = (q[1]-q[0])/T[1] - v[0]*(1+T[0]/T[1]) - a[0]*T[0]*(0.5+T[0]/T[1]/3)
    c[1] = (q[2]-q[1])/T[2] -(q[1]-q[0])/T[0] + v[0]*T[0]/T[1] + a[0]*T[0]*T[0]/T[1]/3
    c[-2] = (q[-1]-q[-2])/T[-2] -(q[-2]-q[-3])/T[-3] - v[1]*T[N-1]/T[N-2] + a[1]*T[N-1]*T[N-1]/T[N-2]/3
    c[-1] = (q[-2]-q[-1])/T[-2] + v[1]*(1+T[N-1]/T[N-2]) - a[1]*(0.5+T[N-1]/T[N-2]/3)*T[N-1]
    c *= 6

    w = (np.linalg.inv(A)@c).tolist()
    w.insert(0,a[0])
    w.append(a[1])

    q_extra = [
                q[0]+T[0]*v[0]+T[0]*T[0]*a[0]/3+T[0]*T[0]/6*w[1],
                q[-1]-T[-1]*v[1]+T[-1]*T[-1]/3*a[1]+T[-1]*T[-1]/6*w[-2]
            ] 
    q.insert(1,q_extra[0])
    q.insert(N-1,q_extra[1])

    a = np.zeros((N,4))
    for k in range(N):
        a[k,0] = q[k]
        a[k,1] = (q[k+1]-q[k])/T[k]-T[k]/6*(w[k+1]+2*w[k])
        a[k,2] = w[k]/2
        a[k,3] = (w[k+1]-w[k])/6/T[k]
        
    return a


def launch_setup(context, *args, **kwargs):
    """
    Read the command-line launch arguments (passed by montecarlo/run_montecarlo.sh)
    before generating the communication graph and instantiating the nodes.
    """
    
    # 1. Read the launch arguments
    N = int(LaunchConfiguration('N').perform(context))
    seed = int(LaunchConfiguration('seed').perform(context))
    target_traj_duration = float(LaunchConfiguration('duration').perform(context))
    
    auto_trigger_str = LaunchConfiguration('auto_trigger').perform(context).lower()
    auto_trigger = (auto_trigger_str == 'true' or auto_trigger_str == '1')
    
    save_path = LaunchConfiguration('save_path').perform(context)

    # 2. Generazione Topologia (Grafo)
    Adj = binomial_random_graph(N, p=0.5, seed=seed)
    W = metropolis_hastings(Adj)

    # 3. Generazione Ostacoli
    trees_area = [3.0, 3.0]  
    n_obs = 16
    obs = []
    rows = int(n_obs ** 0.5)  
    cols = rows
    start_x = -trees_area[0] + r_obs
    start_y = -trees_area[1] + r_obs
    dx = 2 * (trees_area[0] - r_obs) / (rows - 1)
    dy = 2 * (trees_area[1] - r_obs) / (cols - 1)
    
    for i in range(rows):
        for j in range(cols):
            if len(obs) < n_obs:
                x = (start_x + i * dx)
                y = (start_y + j * dy)
                obs.append([x, y, 0.0])

    # 4. Generazione Traiettoria Target
    points = [
        [0.0, -trees_area[1]*1.8],
        [0.0, -trees_area[1]/3*2],
        [-trees_area[0]/3*2, -trees_area[1]/3*2],
        [-trees_area[0]/3*2, trees_area[1]/3*2],
        [trees_area[0]/3*2, trees_area[1]/3*2],
        [trees_area[0]/3*2, trees_area[1]*1.3],
    ]

    n_inter_points = 4
    new_points = []
    for i in range(len(points) - 1):
        segment = np.linspace(points[i], points[i + 1], n_inter_points, endpoint=False)
        new_points.extend(segment.tolist())
    new_points.append(points[-1])
    points = np.array(new_points)

    target_trajectory, mean_velocity = compute_2D_spline(target_traj_duration, int(target_traj_duration*freq_ellipse), points) 
    
    # 5. Salvataggio preliminare dati sperimentali (Ostacoli e target)
    save_data(auto_trigger, save_path, obs)
    save_target_vel(save_path, mean_velocity)

    # 6. Preparazione Nodi ROS 2
    launch_description_nodes = []

    # Nodo Target
    launch_description_nodes.append(Node(
        package='crazychoir_aggregative', 
        executable='crazychoir_distributed_ellipse_guidance_target',
        name='target_generator',
        output='screen',
        # Remove the xterm prefix to run everything headless inside Docker
        parameters=[{
            'T_hor': Horizon,
            'frequency': freq_ellipse,
            'dim': u_dim,
            'auto_trigger': auto_trigger,
            'traj_duration': target_traj_duration,
            'target_trajectory': target_trajectory.flatten().tolist(),
        }]
    ))

    obs_2d = [o[:2] for o in obs]
    # Seed numpy so that the same seed gives the same obstacle partition
    np.random.seed(seed)
    obs_chunks = np.array_split(np.random.permutation(obs_2d), N)

    # Nodi Agenti (Ellipse Optimizer)
    for i in range(N):
        in_neighbors  = np.nonzero(Adj[:, i])[0].tolist()
        out_neighbors = np.nonzero(Adj[i, :])[0].tolist()
        weights = W[i,:].tolist()
        flat_chunk = obs_chunks[i].flatten().tolist()

        launch_description_nodes.append(Node(
            package='crazychoir_aggregative',
            executable='crazychoir_distributed_ellipse_ellipse',
            output='screen',
            namespace=f'agent_{i}',
            # Remove the prefix to avoid one xterm per drone during the Monte Carlo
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
                'save_path': save_path, # where the agent writes its consensus-metrics CSV
            }]
        ))
  
    return launch_description_nodes


def generate_launch_description():
    # Launch arguments
    return LaunchDescription([
        DeclareLaunchArgument('N', default_value='5'),
        DeclareLaunchArgument('seed', default_value='2'),
        DeclareLaunchArgument('duration', default_value='90.0'),
        DeclareLaunchArgument('auto_trigger', default_value='True'),
        DeclareLaunchArgument('max_iter', default_value='1000000'),
        DeclareLaunchArgument('save_path', default_value='/tmp/vexp_distributed'),
        
        # OpaqueFunction evaluates launch_setup with the resolved arguments
        OpaqueFunction(function=launch_setup)
    ])