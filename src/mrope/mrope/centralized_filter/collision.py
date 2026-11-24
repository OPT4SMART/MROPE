"""Centralized PSF node (baseline adapted from Safaoui et al., 2024).

A single node gathers the states and desired inputs of all drones and solves one joint MPC (:class:`choirbot.collision.safety_filters.CentralizedPredictiveSafetyFilter`) enforcing all inter-agent constraints at once; the safe input of every drone is then published on its own namespace. Same solver, horizon, tuning and ellipse compression as the distributed PSF.
"""
import rclpy
from choirbot.collision import CentralizedDoubleIntegratorCollisionAvoidancePSF 
from choirbot.collision.safety_filters import CentralizedPredictiveSafetyFilter

from crazychoir_interfaces.msg import FullState
import numpy as np
from trajectory_msgs.msg import JointTrajectory as Trajectory

from rclpy.node import Node
def main():
    rclpy.init()


    collision_params = Node('collision_params', allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
    freq = collision_params.get_parameter('freq').value
    r_ag = collision_params.get_parameter('r_ag').value
    u_max = collision_params.get_parameter('u_max').value
    u_min = collision_params.get_parameter('u_min').value
    v_max = collision_params.get_parameter('v_max').value
    v_min = collision_params.get_parameter('v_min').value
    Horizon = collision_params.get_parameter('Horizon').value
    u_dim = collision_params.get_parameter('u_dim').value
    x_dim = collision_params.get_parameter('x_dim').value
    num_agents = collision_params.get_parameter('num_agents').value
    Kp = collision_params.get_parameter('Kp').value
    Kd = collision_params.get_parameter('Kd').value
    Ki = collision_params.get_parameter('Ki').value
    dt = collision_params.get_parameter('dt').value  # PSF prediction step [s], set in the launch file
    if dt is None:
        raise ValueError("Missing parameter 'dt' (PSF prediction step)")
    save_path = collision_params.get_parameter('save_path').value

    node_frequency = freq
    gamma1 = collision_params.get_parameter('gamma_1').value    # weights the slacks. the more, the less violation
    gamma2 = collision_params.get_parameter('gamma_2').value   # weights the next inputs
    gamma3 = collision_params.get_parameter('gamma_3').value   # weights the desired input


    safety_filter = CentralizedPredictiveSafetyFilter(
        r_ag=r_ag,
        umax=u_max,
        umin=u_min,
        vmax=v_max,
        vmin=v_min,
        Horizon=Horizon,
        u_dim=u_dim,
        x_dim=x_dim,
        num_agents=num_agents,
        gamma1=gamma1,
        gamma2=gamma2,
        gamma3=gamma3,
        Kp=Kp,
        Kd=Kd,
        Ki=Ki,
        dt=dt
        )


    collision_avoidance = CentralizedDoubleIntegratorCollisionAvoidancePSF(
        pose_handler='pubsub', 
        pose_topic='odom', 
        pose_callback=None,
        N=num_agents, 
        node_frequency=node_frequency, 
        topic_msg=Trajectory,
        topic_name='traj_params_ramp', 
        topic_msg_des=FullState,
        topic_name_des='fullstate_des', 
        safety_filter=safety_filter,
        save_path=save_path,
        Kp=Kp,
        Kd=Kd
        )

    rclpy.spin(collision_avoidance)
    rclpy.shutdown()
