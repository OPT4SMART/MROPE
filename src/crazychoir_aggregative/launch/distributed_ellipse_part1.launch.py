"""Virtual experiment - multi-robot safe target tracking (paper Sec. IV-A), part 1/2.

N = 5 Crazyflies track a TurtleBot 3 Burger through a 4x4 grid of N_O = 16 trees
in Webots. This file starts Webots, the TurtleBot (target) and, for each drone,
the aggregative planner, the PSF, the trajectory handlers and the low-level
controller. The distributed obstacle-compression nodes (one per drone) are
started by ``distributed_ellipse_part2.launch.py``, which must be launched in
a second terminal:

    ros2 launch crazychoir_aggregative distributed_ellipse_part1.launch.py
    ros2 launch crazychoir_aggregative distributed_ellipse_part2.launch.py

The experiment starts automatically after ~20 s (``auto_trigger``). Logged data
(positions, references, PSF solver times, obstacles) are saved in ``save_path``.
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


freq_reference = 4 # [Hz]
freq_collision = 7 # [Hz] PSF rate (paper: 7 Hz)
freq_plotter = 4 # [Hz]
freq_ellipse = 4 # [Hz]
freq_controller = 100 # [Hz]
dt_psf = 0.1  # PSF prediction step [s] (paper Sec. IV-A: 0.1 s)

sensing_distance = 1.0  # [m]

package_dir = get_package_share_directory('crazychoir_aggregative')

def get_cf_driver(agent_id):
    robot_description = pathlib.Path(os.path.join(package_dir, 'crazyflie_fpqr.urdf')).read_text()
    crazyflie_driver = Node(
        package='webots_ros2_driver',
        executable='driver',
        namespace=f'agent_{agent_id}',
        output='screen',
        additional_env={
            'WEBOTS_ROBOT_NAME':f'agent_{agent_id}',
            },
        parameters=[
            {'robot_description': robot_description},
        ]
    )

    return crazyflie_driver

def get_target_driver():
    robot_description = pathlib.Path(os.path.join(package_dir, 'target.urdf')).read_text()

    target_driver = Node(
        package='webots_ros2_driver',
        executable='driver',
        namespace='target_obj',
        output='screen',
        additional_env={
            'WEBOTS_ROBOT_NAME':'target_obj',
            },
        parameters=[
            {'robot_description': robot_description},
        ]
    )

    return target_driver

def save_data(auto_trigger,save_path, obs):
    if auto_trigger:
        data_save_path = save_path
    else:
        data_save_path = save_path + '/data/' + str(datetime.now())[:-10].replace(':','').replace('.', '').replace(' ','_')

    try:
        os.makedirs(data_save_path)
    except FileExistsError:
        print('Folder "{}" already exists'.format(data_save_path))
    except FileNotFoundError:
        print('Parent folder of "{}" does not exist.'.format(data_save_path))
        return
    
    with open(data_save_path + f'/obstacles_position.pkl', 'wb') as output:
        dill.dump([obs], output, dill.HIGHEST_PROTOCOL)

    print('###################### DATA SAVED ######################')

def get_tb_driver():
    robot_description = pathlib.Path(os.path.join(package_dir, 'turtlebot_unicycle.urdf')).read_text()

    turtlebot_driver = Node(
        package='webots_ros2_driver',
        executable='driver',
        namespace=f'tb_target',
        output='screen',
        additional_env={
            'WEBOTS_ROBOT_NAME':f'tb_target',
            },
        parameters=[
            {'robot_description': robot_description},
        ]
    )

    return turtlebot_driver

def generate_webots_world_file(robots, source_filename, target_filename):
    with open(source_filename, 'r') as source_file:
        contents = source_file.read()

    with open(target_filename, 'w') as target_file:
        target_file.write(contents)

        for robot in robots:
            template_filename = os.path.join(os.path.dirname(source_filename), f'obj_{robot["type"]}.wbt')
            with open(template_filename, 'r') as template_file:
                template = template_file.read()
                template = template.replace('$NAME', robot["name"])
                template = template.replace('$X', str(robot["position"][0]))
                template = template.replace('$Y', str(robot["position"][1]))
                try:
                    template = template.replace('$Z', str(robot["position"][2]))
                except IndexError:
                    template = template.replace('$Z', '0.0')
                target_file.write(template)

def compute_2D_spline(traj_duration: float = 10.0, traj_samples: int = 100, positions: np.ndarray = None, velocity_borders: np.ndarray = np.zeros((2, 2)), acceleration_borders: np.ndarray = np.zeros((2, 2))):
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

def compute_spline_coefficients(T,q,a,v):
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

def save_target_vel(save_path, mean_target_vel):
    try:
        os.makedirs(save_path)
    except FileExistsError:
        pass
    except FileNotFoundError:
        return
    with open(save_path + f'/target_velocity.pkl', 'wb') as output:
        dill.dump(mean_target_vel, output, dill.HIGHEST_PROTOCOL)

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

    target_traj_duration = 140
    arena_size = [10.0, 10.0]  

    max_iter = 10000000
    stepsize = 1e-3
    dist_des = 0.4
    k_target = 40.0
    k_dist = 1.0
    k_feedback = 10.0

    umin = -1.5
    umax = 1.5
    vmin = -1.5
    vmax = 1.5
    Kp = 0.4
    Kd = 1.5
    Ki = 0.01
    gamma_slack =  6e2  
    gamma_u =     0.01  
    gamma_udes =    20  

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
    target_position = target_trajectory[0].tolist() + [0.0]  

    save_target_vel(save_path, mean_velocity)

    P = np.zeros((N, 3))
    P[:,0] = np.cos(np.linspace(0, 2*np.pi, N, endpoint=False)) * 1.0 + target_position[0]
    P[:,1] = np.sin(np.linspace(0, 2*np.pi, N, endpoint=False)) * 1.0 + target_position[1]
    
    robots = [{
            'name': f'agent_{i}',
            'type': 'crazyflie', 
            'position': P[i, :].tolist(), 
        } for i in range(N) ]
    
    obs_vis = np.array(obs).reshape((n_obs, 3))
    robots += [{
            'name': f'obs_{i}',
            'type': 'cypress', 
            'position': obs_vis[i, :].tolist(),
        } for i in range(n_obs) ]
    
    robots += [{
        'name': 'tb_target',
        'type': 'turtlebot',
        'position': target_position,
    }]

    launch_description = []

    source_filename = os.path.join(package_dir, 'worlds', 'empty_virtual_experiment.wbt')
    target_filename = os.path.join(package_dir, 'worlds', 'aggregative.wbt')
    generate_webots_world_file(robots, source_filename, target_filename)            
    webots = WebotsLauncher(world=os.path.join(package_dir, 'worlds', 'aggregative.wbt'))
    launch_description.append(webots)

    save_data(auto_trigger, save_path, obs)

    launch_description.append(Node(
        package='crazychoir_aggregative', 
        executable='crazychoir_distributed_ellipse_closest_robot_getter', 
        output='screen', 
        parameters=[{
            'n_agents': N, 
            'freq': freq_collision,
            'sensing_distance': sensing_distance,
            }]))

    launch_description.append(Node(
        package='crazychoir_aggregative', 
        executable='crazychoir_distributed_ellipse_guidance_tb',
        name='target_generator',
        output='screen',
        prefix='xterm  -title "target_generator" -geometry 140x10+1980 -hold -e ',
        parameters=[{
            'T_hor': Horizon,
            'frequency': freq_ellipse,
            'dim': u_dim,
            'auto_trigger': auto_trigger,
            'traj_duration': target_traj_duration,
            'target_trajectory': target_trajectory.flatten().tolist(),
            }]))
    
    launch_description.append(Node(
        package='crazychoir_aggregative', executable='crazychoir_distributed_ellipse_controller_tb_virtual_experiment', output='screen',
        namespace=f'tb_target',
        parameters=[{'agent_id': 0}]))

    launch_description.append(get_tb_driver())

    obs_2d = [o[:2] for o in obs]

    obs_chunks = np.array_split(np.random.permutation(obs_2d), N)

    for i in range(N):

        in_neighbors  = np.nonzero(Adj[:, i])[0].tolist()
        out_neighbors = np.nonzero(Adj[i, :])[0].tolist()
        weights = W[i,:].tolist()
        initial_position = P[i, :].tolist()
        flat_chunk = obs_chunks[i].flatten().tolist()

        launch_description.append(get_cf_driver(i))
        launch_description.append(Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            additional_env={'WEBOTS_ROBOT_NAME':f'agent_{i}'},
            namespace=f'agent_{i}',
            output='screen',
            parameters=[{
                'robot_description': '<robot name=""><link name=""/></robot>',
                }]))

        # Aggregative Guidance
        launch_description.append(Node(
            package='crazychoir_aggregative',
            executable='crazychoir_distributed_ellipse_guidance', 
            output='screen',
            namespace=f'agent_{i}',
            parameters=[{
                'agent_id': i, 
                'N': N, 
                'in_neigh': in_neighbors, 
                'out_neigh': out_neighbors, 
                'weights': weights, 
                'init_pos': initial_position,
                'max_iter': max_iter,
                'freq_reference': freq_reference,
                'auto_trigger': auto_trigger,
                'stepsize': stepsize,
                'save_path': save_path,
                'seed': seed,
                'dist_des': dist_des,
                'k_target': k_target,
                'k_dist': k_dist,
                'k_feedback': k_feedback,
                }]))

        
        launch_description.append(Node(
            package='crazychoir_aggregative', 
            executable='crazychoir_distributed_ellipse_simple_guidance', 
            output='screen',
            namespace=f'agent_{i}',
            parameters=[{
                'agent_id': i, 
                'N': N, 
                'init_pos': initial_position,
                'auto_trigger': auto_trigger,
                }]))

        # Collision avoidance
        launch_description.append(Node(
            package='crazychoir_aggregative', 
            executable='crazychoir_distributed_ellipse_collision', 
            namespace=f'agent_{i}',
            output='screen',
            prefix=f'xterm  -title "collision_{i}" -geometry 160x7+1980+{int(135*(i+1))} -hold -e ',
            parameters=[{
                'freq': freq_collision,                                             
                'agent_id': i,
                'num_agents': N,
                'r_ag': r_ag,
                'u_max': umax,
                'u_min': umin,
                'v_max': vmax,
                'v_min': vmin,
                'Horizon': Horizon,
                'dt': dt_psf,
                'u_dim': u_dim,
                'x_dim': x_dim,
                'Kp': Kp,
                'Kd': Kd,
                'Ki': Ki,
                'save_path': save_path,
                'gamma_1': gamma_slack,
                'gamma_2': gamma_u,
                'gamma_3': gamma_udes,
                }]))

        # Controller
        launch_description.append(Node(
            package='crazychoir_aggregative', 
            executable='crazychoir_distributed_ellipse_controller', 
            namespace=f'agent_{i}',
            output='screen',
            parameters=[{
                'freq': freq_controller,                       
                'agent_id': i,
                'N': N,
                }]))  

        # Trajectory
        launch_description.append(Node(
            package='crazychoir_aggregative',
            executable='crazychoir_distributed_ellipse_trajectory', 
            namespace=f'agent_{i}',
            output='screen',
            parameters=[{     
                'freq': freq_reference,                       
                'agent_id': i, 
                }]))
        
        # Trajectory PSF
        launch_description.append(Node(
            package='crazychoir_aggregative',
            executable='crazychoir_distributed_ellipse_trajectory_ramp', 
            namespace=f'agent_{i}',
            output='screen',
            parameters=[{     
                'freq': freq_controller,                       
                'input_freq_reference': freq_collision,                       
                'agent_id': i, 
                }]))
  
    return LaunchDescription(launch_description)