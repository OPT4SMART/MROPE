"""Constraint-compression scalability test, linear-constraint baseline (paper Sec. IV-A).

Same scenario, seed and tuning as ``huge_forest_webots.launch.py``, but the PSF
(:class:`PredictiveSafetyFilterNoEll`) models each obstacle as a separate
half-space at every prediction step, so its size grows with ``n_obs``:

    ros2 launch crazychoir_aggregative huge_forest_webots_no_ell.launch.py n_obs:=64

PSF solver times are saved in ``<save_path>_<n_obs>``.
"""
import os
import numpy as np
import dill
import cvxpy as cp

from scipy.spatial import cKDTree

import pathlib
import sys
from datetime import datetime
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

from webots_ros2_driver.webots_launcher import WebotsLauncher

from disropt.utils.graph_constructor import binomial_random_graph, ring_graph, metropolis_hastings
from numpy.polynomial import Polynomial as poly


freq_reference = 4 # [Hz]
freq_collision = 7 # [Hz]
freq_plotter = 4 # [Hz]
freq_ellipse = 7 # [Hz]
freq_controller = 100 # [Hz]
dt_psf = 0.25  # PSF prediction step [s] (value used for the paper data, same for MRoPE and the linear baseline)

sensing_distance = 2.0  # [m]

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

    return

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
                template = template.replace('$Z', str(robot["position"][2]))
                target_file.write(template)

def compute_2D_spline(traj_duration: float = 10.0, traj_samples: int = 100, positions: np.ndarray = None, velocity_borders: np.ndarray = np.zeros((2, 2)), acceleration_borders: np.ndarray = np.zeros((2, 2))):
    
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
        compute_spline_coefficients(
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

def compute_spline_coefficients(T,q,a,v):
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

def save_target_vel(save_path, mean_target_vel):
    try:
        os.makedirs(save_path)
    except FileExistsError:
        print('Folder "{}" already exists'.format(save_path))
    except FileNotFoundError:
        print('Parent folder of "{}" does not exist.'.format(save_path))
        return
    
    with open(save_path + f'/target_velocity.pkl', 'wb') as output:
        dill.dump(mean_target_vel, output, dill.HIGHEST_PROTOCOL)
        print(f'Target mean velocity: {mean_target_vel:.4f} m/s')
        print('###################### DATA SAVED ######################')

def maximize(c, obs, r_obs, dim=2):
    """
    Kept only for compatibility/reference.

    This function was used by the original obstacle-compression
    approach to compute the maximum-volume ellipse.

    It is NOT used in the no-compression experiment.
    """

    BB = cp.Variable(
        (dim, dim),
        symmetric=True
    )

    n_obs = obs.shape[0]

    a = np.zeros(
        (n_obs, dim)
    )

    b = np.zeros(
        (n_obs, 1)
    )

    atc = np.zeros(
        (n_obs, 1)
    )

    for i in range(n_obs):

        diff = (
            obs[i, :2] - c
        )

        a[i] = (
            diff
            / np.linalg.norm(diff)
        )

        b[i] = (
            obs[i, :2]
            - r_obs * a[i]
        ).T @ a[i]

        atc[i] = (
            a[i].T @ c
        )

    constraints = [
        BB >> 0
    ]

    constraints += [
        cp.norm(BB @ a[i])
        + atc[i]
        <= b[i]
        for i in range(n_obs)
    ]

    objective = cp.Maximize(
        cp.log_det(BB)
    )

    problem = cp.Problem(
        objective,
        constraints
    )

    problem.solve()

    if problem.status != cp.OPTIMAL:

        print(
            'The problem is not optimal'
        )

        return None

    return np.linalg.inv(
        BB.value @ BB.value
    )


def generate_launch_description():

    # ================================================================
    # GENERAL PARAMETERS
    # ================================================================

    N = 5
    Horizon = 35
    r_obs = 0.15
    r_ag = 0.1
    seed = 3
    save_path ='/home/opt4smart/crazychoir_ws/src/crazychoir_aggregative/data/obstacles_noell'

    # ================================================================
    # AGGREGATIVE OPTIMIZATION PARAMETERS
    # ================================================================

    max_iter = 10000000
    stepsize = 1e-3
    dist_des = 0.4
    k_target = 40.0
    k_dist = 1.0
    k_feedback = 0.3

    # ================================================================
    # SIMULATION
    # ================================================================

    duration = 50.0

    umin = -1.5
    umax = 1.5
    vmin = -1.5
    vmax = 1.5

    Kp = 0.5
    Kd = 1.0
    Ki = 0.01

    # ================================================================
    # PSF COST PARAMETERS
    # ================================================================

    gamma_slack = 4e2
    gamma_u = 0.01
    gamma_udes = 30

    # ================================================================
    # MODEL DIMENSIONS
    # ================================================================

    u_dim = 2
    x_dim = 4

    # ================================================================
    # EXPERIMENT PARAMETERS
    # ================================================================

    auto_trigger = True
    ll = 1.4

    # Number of static obstacles.

    n_obs = 128
    # number of obstacles and output folder, can be overridden with `n_obs:=<value>` (paper: 4, 16, 32, 64, 128)
    # and `save_path:=<folder>` (the suffix _<n_obs> is appended)
    for arg in sys.argv:
        if arg.startswith('n_obs:='):
            n_obs = int(arg.split(':=')[1])
        if arg.startswith('save_path:='):
            save_path = arg.split(':=')[1]

    save_path = (
        save_path
        + f'_{n_obs}'
    )

    grid_bounds = (-10, 10)

    # ================================================================
    # RANDOM SEED
    # ================================================================

    np.random.seed(seed)

    # ================================================================
    # TARGET TRAJECTORY
    # ================================================================

    points = [
        [4 * ll, -7 * ll],
        [4 * ll, -6 * ll],
        [4 * ll, -4 * ll],
        [4 * ll, -2 * ll],
        [4 * ll, 0.0],
        [2 * ll, 0.0],
        [2 * ll, 2 * ll],
        [0.0, 2 * ll],
        [0.0, 4 * ll],
        [-2 * ll, 4 * ll],
        [-4 * ll, 4 * ll],
        [-6 * ll, 4 * ll],
    ]

    target_traj_duration = 80
    n_inter_points = 4
    new_points = []

    for i in range(len(points) - 1):

        segment = np.linspace(
            points[i],
            points[i + 1],
            n_inter_points,
            endpoint=False
        )

        new_points.extend(
            segment.tolist()
        )

    new_points.append(
        points[-1]
    )

    points = np.array(
        new_points
    )

    target_trajectory, mean_velocity = (
        compute_2D_spline(
            target_traj_duration,
            int(target_traj_duration * freq_ellipse),
            points
        )
    )

    target_position = (
        target_trajectory[0].tolist() + [0.0]
    )

    save_target_vel(
        save_path,
        mean_velocity
    )

    # ================================================================
    # GENERATE STATIC OBSTACLES
    # ================================================================

    trajectory = points

    trajectory_tree = cKDTree(trajectory)
    exclusion_radius = (2 * ll + r_obs)
    obstacles = []
    max_trials = 20000

    trials = 0
    while (len(obstacles) < n_obs and trials < max_trials):

        x = np.random.uniform(*grid_bounds)
        y = np.random.uniform(*grid_bounds)

        point = np.array([x, y])

        dist, _ = (trajectory_tree.query(point))

        if dist >= exclusion_radius:
            obstacles.append(point)

        trials += 1

    if len(obstacles) < n_obs:

        raise RuntimeError(
            f'Could only generate '
            f'{len(obstacles)} obstacles '
            f'out of requested {n_obs}.'
        )

    obstacles = np.array(obstacles)

    # ================================================================
    # OBSTACLE ARRAY
    #
    # 3D format is used by the Webots world generator.
    # ================================================================

    obs = np.zeros((n_obs, 3))
    obs[:, 0] = obstacles[:, 0]
    obs[:, 1] = obstacles[:, 1]

    # ================================================================
    # COMMUNICATION GRAPH
    # ================================================================

    Adj = binomial_random_graph(N, p=0.5, seed=seed)

    W = metropolis_hastings(Adj)

    # ================================================================
    # INITIAL ROBOT POSITIONS
    # ================================================================

    P = np.zeros((N, 3))
    P[:, 0] = (np.cos(np.linspace(0, 2 * np.pi, N, endpoint=False)) * 1.0 + target_position[0])
    P[:, 1] = (np.sin(np.linspace(0, 2 * np.pi, N, endpoint=False)) * 1.0 + target_position[1])

    # ================================================================
    # WEBOTS ENTITIES
    # ================================================================

    robots = [
        {
            'name': f'agent_{i}',
            'type': 'crazyflie',
            'position': P[i, :].tolist(),
        }
        for i in range(N)
    ]

    robots += [
        {
            'name': f'obs_{i}',
            'type': 'obstacle',
            'position': obs[i, :].tolist(),
        }
        for i in range(n_obs)
    ]

    robots += [
        {
            'name': 'target',
            'type': 'target',
            'position': target_position,
        }
    ]

    # ================================================================
    # LAUNCH DESCRIPTION
    # ================================================================

    launch_description = []

    # ================================================================
    # WEBOTS
    # ================================================================

    source_filename = os.path.join(package_dir, 'worlds', 'empty_world_PSF.wbt')
    target_filename = os.path.join(package_dir, 'worlds', 'aggregative.wbt')
    generate_webots_world_file(robots, source_filename, target_filename)
    webots = WebotsLauncher(world=os.path.join(package_dir, 'worlds', 'aggregative.wbt'))
    launch_description.append(webots)

    # ================================================================
    # SAVE OBSTACLE DATA
    # ================================================================

    obs_3d_flat = obs.flatten().tolist()
    save_data(auto_trigger, save_path, obs_3d_flat)

    # 2D obstacle list for the PSF nodes
    obs_2d_flat = obstacles.flatten().tolist()


    # ================================================================
    # CLOSEST ROBOT GETTER
    # ================================================================

    launch_description.append(Node(
        package='crazychoir_aggregative', 
        executable='crazychoir_aggregative_closest_robot_getter', 
        output='screen', 
        parameters=[{
            'n_agents': N, 
            'freq': freq_collision,
            'sensing_distance': sensing_distance,
            }]))

    # ================================================================
    # TARGET MP
    # ================================================================
    launch_description.append(Node(
        package='crazychoir_aggregative',
        executable='crazychoir_aggregative_no_ellipse_huge_forest',
        output='screen',
        parameters=[{
            'frequency': freq_collision,
            'n_obs': n_obs,
            'dim': 2,
            'initial_position': target_position,
            'save_path': save_path,
            'target_trajectory': target_trajectory.flatten().tolist(),
            'T_hor': Horizon,
            'target_traj_duration': target_traj_duration,
            'auto_trigger': auto_trigger,
        }]))

    launch_description.append(get_target_driver())

    # ================================================================
    # ROBOTS
    # ================================================================

    for i in range(N):

        # ------------------------------------------------------------
        # Communication graph
        # ------------------------------------------------------------

        in_neighbors = (np.nonzero(Adj[:, i])[0].tolist())
        out_neighbors = (np.nonzero(Adj[i, :])[0].tolist())
        weights = (W[i, :].tolist())
        initial_position = (P[i, :].tolist())

        # ------------------------------------------------------------
        # Crazyflie driver
        # ------------------------------------------------------------

        launch_description.append(get_cf_driver(i))

        # ------------------------------------------------------------
        # Robot state publisher
        # ------------------------------------------------------------

        launch_description.append(
            Node(
                package='robot_state_publisher',
                executable='robot_state_publisher',
                additional_env={'WEBOTS_ROBOT_NAME': f'agent_{i}'},
                namespace=f'agent_{i}',
                output='screen',
                parameters=[{
                    'robot_description':
                        '<robot name="">'
                        '<link name=""/>'
                        '</robot>',
                }]
            )
        )

        # ------------------------------------------------------------
        # Guidance
        # ------------------------------------------------------------

        launch_description.append(
            Node(
                package='crazychoir_aggregative',
                executable=('crazychoir_aggregative_guidance_no_ell'),
                output='screen',
                prefix='xterm  -title "guidance_{}" -geometry 140x5+1980+{} -hold -e '.format(i,int(130*i)),# if i == 0 else None,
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
                }]
            )
        )

        # ------------------------------------------------------------
        # Simple guidance
        # ------------------------------------------------------------

        launch_description.append(
            Node(
                package='crazychoir_aggregative',
                executable=('crazychoir_aggregative_simple_guidance'),
                output='screen',
                namespace=f'agent_{i}',
                parameters=[{
                    'agent_id': i,
                    'N': N,
                    'init_pos': initial_position,
                    'auto_trigger': auto_trigger,
                }]
            )
        )

        # ============================================================
        # COLLISION AVOIDANCE / PSF
        # ============================================================

        launch_description.append(
            Node(
                package='crazychoir_aggregative',
                executable=('crazychoir_aggregative_collision_no_ell'),
                namespace=f'agent_{i}',
                output='screen',
                parameters=[{
                    'freq': freq_collision,
                    'agent_id': i,
                    'num_agents': N,
                    'num_obstacles': n_obs,
                    'static_obstacles': obs_2d_flat,
                    'r_obs': r_obs,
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
                }]
            )
        )

        # ============================================================
        # CONTROLLER
        # ============================================================

        launch_description.append(
            Node(
                package='crazychoir_aggregative',
                executable='crazychoir_aggregative_controller',
                namespace=f'agent_{i}',
                output='screen',
                parameters=[{
                    'freq': freq_controller,
                    'agent_id': i,
                    'N': N,
                }]
            )
        )

        # ============================================================
        # SIMPLE TRAJECTORY
        # ============================================================

        launch_description.append(
            Node(
                package='crazychoir_aggregative',
                executable='crazychoir_aggregative_trajectory',
                namespace=f'agent_{i}',
                output='screen',
                parameters=[{
                    'freq': freq_reference,
                    'agent_id': i,
                }]
            )
        )

        # ============================================================
        # TRAJECTORY PSF / RAMP
        # ============================================================

        launch_description.append(
            Node(
                package='crazychoir_aggregative',
                executable='crazychoir_aggregative_trajectory_ramp',
                namespace=f'agent_{i}',
                output='screen',
                parameters=[{
                    'freq': freq_controller,
                    'input_freq_reference': freq_collision,
                    'agent_id': i,
                }]
            )
        )

    return LaunchDescription(launch_description)
