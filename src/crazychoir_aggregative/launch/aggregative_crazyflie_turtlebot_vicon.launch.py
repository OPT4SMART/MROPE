"""Real-world experiment (paper Sec. V): Crazyflie 2.1 swarm monitoring a TurtleBot 3 Burger.

Requires the Vicon motion-capture system (``vicon_receiver``, hostname set
below), one Crazyradio dongle per entry of ``uris`` and the TurtleBot pose
published by Vicon as ``tb0``. Physical obstacles are listed in ``obs``
(x, y, z triplets). Each drone runs its own ROS 2 nodes (planner, PSF,
trajectory handlers, controller); the safe commands are sent to the drones at
100 Hz by the radio nodes. Use the GUI to TAKE-OFF, START and LAND:

    ros2 launch crazychoir_aggregative aggregative_crazyflie_turtlebot_vicon.launch.py

Set ``uris`` (radio channel / address of your Crazyflies; the last digit is
also used as Vicon id ``cf<id>``) and ``obs`` before running.
"""
import os
import sys
import numpy as np
import pathlib

from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from launch.actions import TimerAction


from disropt.utils.graph_constructor import binomial_random_graph, ring_graph, metropolis_hastings

freq_aggregative = 4 # [Hz]
freq_collision = 7 # [Hz]
freq_plotter = 4 # [Hz]
freq_ellipse = 7 # [Hz]
freq_controller = 100 # [Hz]
dt_psf = 1/7  # PSF prediction step [s] (= 1/freq_collision, value used for the paper data)

sensing_distance = 0.8  # [m]

package_dir = get_package_share_directory('crazychoir_aggregative')


def generate_launch_description():

    uris = [
        'radio://0/70/2M/E7E7E7E701',
        # 'radio://1/90/2M/E7E7E7E702',
        'radio://1/80/2M/E7E7E7E703',
        # 'radio://3/110/2M/E7E7E7E704',
        'radio://2/100/2M/E7E7E7E705',
        'radio://3/90/2M/E7E7E7E706'
    ]


    N = len(uris)

    Horizon = 30
    r_obs = 0.2
    r_ag = 0.10
    # Physical obstacles (x, y, z) [m] in the Vicon frame
    obs = [
            -1.5, -0.8, 0.0,
             0.0,  0.8, 0.0,
             0.0, -0.8, 0.0,
             1.5,  1.0, 0.0,
            ]
    n_obs = len(obs) // 3  # number of obstacles
    seed = 2
    auto_trigger = True
    u_dim = 2
    x_dim = 4

    # Ellipse parameters

    max_iter_ellipse = 600
    gamma_ell = 1
    gamma_cell = 1

    #Aggregative parameters

    max_iter = 10000000
    stepsize = 1e-3
    dist_des = 0.5
    k_target = 10.0
    k_dist = 1.0


    # PSF parameters
    umin = -1.5
    umax = 1.5
    vmin = -1.0
    vmax = 1.0
    Kp = 2.5*1.5
    Kd = 4.0*1.0
    Ki = 1.0*0.3
    gamma_slack = 1500  *0.05   # gamma_1*eps_j^t          \forall j \in N, t \in T  (lower = more conservative inter-agent collision avoidance)
    gamma_u =        1  *0.001 # gamma_2 ||u^t||**2       \forall t \in T
    gamma_udes =    80  *0.8  # gamma_3*||u^0 - udes||^2
    
    arena_size = [4.0, 2.0]  # [max_x, max_y] symmetric and centered in (0,0) [m]

    save_path = "/home/opt4smart/crazychoir_ws/src/crazychoir_aggregative/data/vicon"
    # output folder, can be overridden with `save_path:=<folder>`
    for arg in sys.argv:
        if arg.startswith('save_path:='):
            save_path = arg.split(':=')[1]
    # generate communication graph (this function also sets the seed)
    Adj = binomial_random_graph(N, p=0.5, seed=seed)
    W = metropolis_hastings(Adj)

    target_position = np.array([-2.5, 0.0, 0.0])
    # place robots in circle of radius 1m centrered in the target
    P = np.zeros((N, 3))
    theta_init = np.pi / 4
    P[:,0] = np.cos(np.linspace(np.pi/4, 2*np.pi + theta_init, N, endpoint=False)) * 0.5 + target_position[0] 
    P[:,1] = np.sin(np.linspace(np.pi/4, 2*np.pi + theta_init, N, endpoint=False)) * 0.5 + target_position[1] 

    
    # initialize launch description
    launch_description = []
    radio_launch = []


    target_position = target_position.flatten().tolist()

    
    # neighbors getter
    launch_description.append(Node(
        package='crazychoir_aggregative', 
        executable='crazychoir_aggregative_vicon_closest_robot_getter', 
        output='screen', 
        prefix='xterm  -title "closest_getter" -geometry 100x7+1980+0 -hold -e ',
        parameters=[{
            'n_agents': N, 
            'freq': freq_collision,
            'sensing_distance': sensing_distance,
            'vicon_ids': [f'cf{uri[-1]}' for uri in uris],
            }]))

    # ellipse
    launch_description.append(Node(
        package='crazychoir_aggregative', 
        executable='crazychoir_aggregative_vicon_ellipse_tb', 
        output='screen',
        prefix='xterm  -title "ellipse" -geometry 100x7+1320+0 -hold -e ',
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
            'arena_size': arena_size,
            'max_iter': max_iter_ellipse,
            'gamma1': gamma_ell,
            'gamma2': gamma_cell,           
            }]))
    
    launch_description.append(Node(
        package='crazychoir_aggregative', executable='crazychoir_aggregative_vicon_controller_tb', output='screen',
        prefix=f'xterm  -title "controller_tb" -geometry 100x7+1980+{int(135*(1))} -hold -e ',# if i == 0 else None,
        namespace=f'tb_target',
        parameters=[{'agent_id': 0}]))
    

    # Launch radio node
    radios = set([int(uri.split('/')[2]) for uri in uris])
    for r in radios:
        uris_r = [uri for uri in uris if int(uri.split('/')[2]) == r]
        agent_ids_r = [uris.index(uri_r) for uri_r in uris_r]
        radio_launch.append(Node(
            package='crazychoir_aggregative', 
            executable='crazychoir_aggregative_vicon_radio', 
            output='screen',
            namespace=f'radio_{r}',
            prefix=f'xterm -title "radio_{r}" -hold -e',
            parameters=[{
                'uris': uris_r,
                'agent_ids': agent_ids_r,
                'cmd_topic': 'cmd_vel',
                }]))    

    launch_description.append(Node(
                package='crazychoir_aggregative', 
                executable='crazychoir_aggregative_gui',
                output='screen',
                parameters=[{
                    'n_agents': N,
                    }]))

    # Launch vicon node
    launch_description.append(Node(
            package='vicon_receiver', 
            executable='vicon_client', 
            output='screen',
            parameters=[{
                'hostname': '192.168.10.1', 
                'buffer_size': 200, 
                'namespace': 'vicon'}]
        ))
    # add executables for each robot
    for i in range(N):
        vicon_id = uris[i][-1]

        in_neighbors  = np.nonzero(Adj[:, i])[0].tolist()
        out_neighbors = np.nonzero(Adj[i, :])[0].tolist()
        weights = W[i,:].tolist()
        initial_position = P[i, :].tolist()

        # guidance
        launch_description.append(Node(
            package='crazychoir_aggregative',
            executable='crazychoir_aggregative_vicon_guidance', 
            output='screen',
            prefix=f'xterm  -title "guidance_{i}" -geometry 100x7+1980+{int(135*(i+2))} -hold -e ',# if i == 0 else None,
            namespace=f'agent_{i}',
            parameters=[{
                'agent_id': i, 
                'N': N, 
                'in_neigh': in_neighbors, 
                'out_neigh': out_neighbors, 
                'weights': weights, 
                'init_pos': initial_position,
                'max_iter': max_iter,
                'freq_reference': freq_aggregative,
                'auto_trigger': auto_trigger,
                'stepsize': stepsize,
                'save_path': save_path,
                'vicon_id': vicon_id,
                'dist_des': dist_des,
                'k_target': k_target,
                'k_dist': k_dist,
                }]))
        
        # simple guidance (takeoff and landing)
        launch_description.append(Node(
            package='crazychoir_aggregative', 
            executable='crazychoir_aggregative_vicon_simple_guidance', 
            output='screen',
            namespace=f'agent_{i}',
            parameters=[{
                'agent_id': i, 
                'N': N, 
                'vicon_id': vicon_id,
                'init_pos': initial_position,
                'auto_trigger': auto_trigger,
                }]))

        # collision avoidance
        launch_description.append(Node(
            package='crazychoir_aggregative', 
            executable='crazychoir_aggregative_vicon_collision', 
            prefix=f'xterm  -title "collision_{i}" -geometry 100x7+1320+{int(135*(i+2))} -hold -e ',# if i == 0 else None,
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
                'vicon_id': vicon_id,
                'save_path': save_path,
                'gamma_1': gamma_slack,
                'gamma_2': gamma_u,
                'gamma_3': gamma_udes,
                }]))
            
        # controller
        launch_description.append(Node(
            package='crazychoir_aggregative', 
            executable='crazychoir_aggregative_vicon_controller', 
            prefix=f'xterm  -title "controller_{i}" -geometry 100x7+1980+{int(135*(i+2+N))} -hold -e ',# if i == 0 else None,
            namespace=f'agent_{i}',
            output='screen',
            parameters=[{
                'freq': freq_controller,                       
                'agent_id': i,
                'vicon_id': vicon_id,
                'N': N,
                }]))  

        # trajectory simple
        launch_description.append(Node(
            package='crazychoir_aggregative',
            executable='crazychoir_aggregative_vicon_trajectory', 
            namespace=f'agent_{i}',
            output='screen',
            parameters=[{     
                'freq': freq_controller,                       
                'agent_id': i, 
                'vicon_id': vicon_id,
                }]))
        
        # trajectory PSF
        launch_description.append(Node(
            package='crazychoir_aggregative',
            executable='crazychoir_aggregative_vicon_trajectory_ramp', 
            prefix=f'xterm  -title "trajectory_ramp_{i}" -geometry 100x7+1320+{int(135*(i+2+N))} -hold -e ',# if i == 0 else None,
            namespace=f'agent_{i}',
            output='screen',
            parameters=[{     
                'freq': freq_controller,                       
                'input_freq_reference': freq_collision,                       
                'agent_id': i, 
                'vicon_id': vicon_id,
                }]))

    timer_action = TimerAction(period=5.0, actions=[LaunchDescription(radio_launch)])
    launch_description.append(timer_action)

  
    return LaunchDescription(launch_description)
