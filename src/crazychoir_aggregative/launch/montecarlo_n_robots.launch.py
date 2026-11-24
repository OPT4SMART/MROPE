"""Monte Carlo campaign vs. number of drones, distributed MRoPE (paper Sec. IV-B).

Webots runs headless; obstacles, target path (A* + cubic spline) and initial
formation are randomized with ``seed``. Driven by ``./montecarlo/run_montecarlo.sh n_robots``
with N in {4, 6, 8}:

    ros2 launch crazychoir_aggregative montecarlo_n_robots.launch.py N:=6 duration:=300 auto_trigger:=1 seed:=3 save_path:=/tmp/mc/n6/3

Arguments (``name:=value``): N, duration [s], seed, auto_trigger, max_iter, save_path.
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


freq_reference = 4 # [Hz]
freq_collision = 7 # [Hz]
freq_plotter = 4 # [Hz]
freq_ellipse = 7 # [Hz]
freq_controller = 100 # [Hz]
dt_psf = 1/7  # PSF prediction step [s] (= 1/freq_collision, value used for the paper data)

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

def maximize(c,obs,r_obs,dim=2):
        BB = cp.Variable((dim,dim), symmetric=True)
        n_obs = obs.shape[0]
        a = np.zeros((n_obs,dim))
        b = np.zeros((n_obs,1))
        atc = np.zeros((n_obs,1))
        for i in range(n_obs):
            a[i] = (obs[i,:2]-c)/np.linalg.norm(obs[i,:2]-c)
            b[i] = (obs[i,:2] - r_obs*a[i]).T@a[i]
            atc[i] = a[i].T@c
        constraints = [BB >> 0]
        constraints += [cp.norm(BB@a[i]) + atc[i] <= b[i] for i in range(n_obs)]
        objective = cp.Maximize(cp.log_det(BB))
        # Define the problem
        problem = cp.Problem(objective, constraints)

        # Solve the problem
        problem.solve()
        if problem.status != cp.OPTIMAL:
            print('The problem is not optimal')
        else:
            return np.linalg.inv(BB.value@BB.value)
def generate_launch_description():

    N = 10
    Horizon = 35
    r_obs = 0.15
    r_ag = 0.1
    n_obs = 16
    seed = 3   
    save_path = '/home/opt4smart/crazychoir_ws/montecarlo/results/n_robots/'

    gamma_ell = 1
    gamma_cell = 1


    max_iter = 10000000
    stepsize = 1e-3
    dist_des = 0.2
    k_target = 40.0
    k_dist = 1.0
    k_feedback = 10.0

    duration = 300.0  # seconds


    umin = -1.5
    umax = 1.5
    vmin = -1.5
    vmax = 1.5
    Kp = 0.5
    Kd = 1.0
    Ki = 0.01
    gamma_slack =  4e2  # gamma_1*eps_j^t          \forall j \in N, t \in T  (lower = more conservative inter-agent collision avoidance)
    gamma_u =     0.01  # gamma_2 ||u^t||**2       \forall t \in T
    gamma_udes =    30 # gamma_3*||u^0 - udes||^2


    u_dim = 2
    x_dim = 4
    ll = 1.5
    auto_trigger = True
    obs_nom = np.array([
        [ -3*ll, -3*ll],
        [ -3*ll, -1*ll],
        [ -3*ll,  1*ll],
        [ -3*ll,  3*ll],
        [ -1*ll, -3*ll],
        [ -1*ll, -1*ll],
        [ -1*ll,  1*ll],
        [ -1*ll,  3*ll],
        [  1*ll, -3*ll],
        [  1*ll, -1*ll],
        [  1*ll,  1*ll],
        [  1*ll,  3*ll],
        [  3*ll, -3*ll],
        [  3*ll, -1*ll],
        [  3*ll,  1*ll],
        [  3*ll,  3*ll],
        ])
    
    for arg in sys.argv:
        if arg.startswith("N:="):
            N = int(arg.split(":=")[1])
        if arg.startswith("duration:="):
            duration = int(arg.split(":=")[1])
        if arg.startswith("seed:="):
            seed = int(arg.split(":=")[1])
        if arg.startswith("auto_trigger:="):
            auto_trigger = int(arg.split(":=")[1])
            if auto_trigger == 0:
                auto_trigger = False
            else:
                auto_trigger = True
        if arg.startswith("max_iter:="):
            max_iter = int(arg.split(":=")[1])
        if arg.startswith("save_path:="):
            save_path = arg.split(":=")[1]

    np.random.seed(seed)
    # Generate random obstacle positions
    obs = np.zeros((n_obs, 3))
    obs[:,0] = np.random.uniform(-0.4, 0.4, (n_obs)) + obs_nom[:,0]
    obs[:,1] = np.random.uniform(-0.4, 0.4, (n_obs)) + obs_nom[:,1]

    # Initial position of the target
    length = 7.5
    target_position = np.array([0.0, -length, 1.0])
    ax = np.random.randint(0, 4)
    p = 13 * np.random.random() - length
    options = [
        [length, p],
        [p,  length],
        [p, -length],
        [-length, p]
    ]
    target_position[:2] = options[ax]

    MM = maximize(target_position[:2], obs, r_obs, u_dim)
    # generate communication graph (this function also sets the seed)
    Adj = binomial_random_graph(N, p=0.5, seed=seed)
    W = metropolis_hastings(Adj)

    # Generate random initial positions
    check_distance = False
    n_checks = 0
    limits = 0.8
    while not check_distance:
        check_distance = True
        n_checks += 1
        if n_checks > 100 and limits < 4.0:
            print(f'Attempt {n_checks}...')
            limits *= 1.1
        elif n_checks > 3000:
            print(f'### Attempt {n_checks}...')
            limits *= 1.1

        # generate initial positions to evaluate initial takeoff
        P = np.zeros((N, 3))
        P[:,0] = np.random.uniform(-limits, limits, (N)) + target_position[0]
        P[:,1] = np.random.uniform(-limits, limits, (N)) + target_position[1]
        # compute inter-agent distances
        dist = np.zeros((N,N))
        for i in range(N):
            x_temp = (P[i,:2] - target_position[:2]).reshape(2,1)
            if (x_temp).T@MM@(x_temp) > 1:
                print(f'Robot {i} out of the initial ellipse! Repeating...')
                check_distance = False
            for j in range(N):
                dist[i,j] = np.linalg.norm(P[i,:2] - P[j,:2])
                if dist[i,j] < 0.4 and i != j:
                    check_distance = False
                    break
            for j in range(n_obs):
                dist2 = np.linalg.norm(P[i,:2] - obs[j,:2])
                if dist2 < 0.4:
                    check_distance = False
                    break
    
    
    robots = [{
            'name': f'agent_{i}',
            'type': 'crazyflie', 
            'position': P[i, :].tolist(), 
        } for i in range(N) ]

    
    robots +=[{
            'name': 'target',
            'type': 'target',
            'position': target_position.tolist(),
        }]
    
    # initialize launch description
    launch_description = []

    # Launch control Panel

            
    source_filename = os.path.join(package_dir, 'worlds', 'empty_world_PSF.wbt')
    target_filename = os.path.join(package_dir, 'worlds', 'aggregative.wbt')
    generate_webots_world_file(robots, source_filename, target_filename)            
    webots = WebotsLauncher(world=os.path.join(package_dir, 'worlds', 'aggregative.wbt'), gui=False)
    launch_description.append(webots)

    obs = obs.flatten().tolist()
    save_data(auto_trigger, save_path, obs)
    target_position = target_position.flatten().tolist()
    # neighbors getter
    launch_description.append(Node(
        package='crazychoir_aggregative', 
        executable='crazychoir_aggregative_closest_robot_getter', 
        output='screen', 
        parameters=[{
            'n_agents': N, 
            'freq': freq_collision,
            'sensing_distance': sensing_distance,
            }]))

    # ellipse
    launch_description.append(Node(
        package='crazychoir_aggregative', 
        executable='crazychoir_aggregative_ellipse', 
        output='screen',
        parameters=[{
            'obs': obs,               
            'r_obs': r_obs,
            'r_ag': r_ag,
            'T_hor': Horizon,
            'frequency': freq_ellipse,
            'n_obs': n_obs,
            'dim': u_dim,
            'initial_position': target_position, 
            'auto_trigger': auto_trigger,
            'target_traj_duration': duration,
            'save_path': save_path,
            'gamma1': gamma_ell,
            'gamma2': gamma_cell
            }]))  

    launch_description.append(get_target_driver())
    # add executables for each robot
    for i in range(N):

        in_neighbors  = np.nonzero(Adj[:, i])[0].tolist()
        out_neighbors = np.nonzero(Adj[i, :])[0].tolist()
        weights = W[i,:].tolist()
        initial_position = P[i, :].tolist()

        # webots exec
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

        # guidance
        launch_description.append(Node(
            package='crazychoir_aggregative',
            executable='crazychoir_aggregative_guidance', 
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
        
        # simple guidance (takeoff and landing)
        launch_description.append(Node(
            package='crazychoir_aggregative', 
            executable='crazychoir_aggregative_simple_guidance', 
            output='screen',
            namespace=f'agent_{i}',
            parameters=[{
                'agent_id': i, 
                'N': N, 
                'init_pos': initial_position,
                'auto_trigger': auto_trigger,
                }]))

        # collision avoidance
        launch_description.append(Node(
            package='crazychoir_aggregative', 
            executable='crazychoir_aggregative_collision', 
            namespace=f'agent_{i}',
            output='screen',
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
            
        # controller
        launch_description.append(Node(
            package='crazychoir_aggregative', 
            executable='crazychoir_aggregative_controller', 
            namespace=f'agent_{i}',
            output='screen',
            parameters=[{
                'freq': freq_controller,                       
                'agent_id': i,
                'N': N,
                }]))  

        # trajectory simple
        launch_description.append(Node(
            package='crazychoir_aggregative',
            executable='crazychoir_aggregative_trajectory', 
            namespace=f'agent_{i}',
            output='screen',
            parameters=[{     
                'freq': freq_reference,                       
                'agent_id': i, 
                }]))
        
        # trajectory PSF
        launch_description.append(Node(
            package='crazychoir_aggregative',
            executable='crazychoir_aggregative_trajectory_ramp', 
            namespace=f'agent_{i}',
            output='screen',
            parameters=[{     
                'freq': freq_controller,                       
                'input_freq_reference': freq_collision,                       
                'agent_id': i, 
                }]))
  
    return LaunchDescription(launch_description)
