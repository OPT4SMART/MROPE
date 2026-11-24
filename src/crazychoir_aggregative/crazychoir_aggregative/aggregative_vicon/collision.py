"""Predictive Safety Filter node (one per drone). Wraps :class:`choirbot.collision.safety_filters.PredictiveSafetyFilter` in :class:`choirbot.collision.DoubleIntegratorCollisionAvoidancePSF`: it receives the aggregative reference (``fullstate_des``), the safe-ellipse sequence and the neighbours' states, solves the local MPC and publishes the safe reference on ``traj_params_ramp``.

Parameters ``gamma_1``/``gamma_2``/``gamma_3`` are the paper weights rho_3 (slack), rho_2 (input) and rho_1 (desired input), respectively; ``Kp``/``Kd``/``Ki`` are the gains of the desired-input law (propdes:exp).

Real-experiment variant: the drone pose comes from Vicon (``/vicon/cf<id>/cf<id>``) through the CrazyChoir estimator.
"""
import rclpy
from choirbot.collision import DoubleIntegratorCollisionAvoidancePSF 
from choirbot.collision.safety_filters import PredictiveSafetyFilter

from crazychoir_interfaces.msg import FullState
import numpy as np
from trajectory_msgs.msg import JointTrajectory as Trajectory, JointTrajectoryPoint as TrajectoryPoint

from crazychoir.filtering import Estimator

from rclpy.node import Node
def main():
    rclpy.init()


    collision_params = Node('collision_params', allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
    vicon_id = collision_params.get_parameter('vicon_id').value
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

    safety_filter = PredictiveSafetyFilter(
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


    callback = Estimator()
    collision_avoidance = DoubleIntegratorCollisionAvoidancePSF(
        pose_handler='vicon', 
        pose_topic=f'/vicon/cf{vicon_id}/cf{vicon_id}', 
        pose_callback=callback,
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
    
    callback.set_pose(collision_avoidance.current_pose) 
    

    rclpy.spin(collision_avoidance)
    rclpy.shutdown()
