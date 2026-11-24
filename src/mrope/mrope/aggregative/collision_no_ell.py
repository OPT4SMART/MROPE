"""PSF node for the linear-constraint baseline (one per drone).

Wraps :class:`choirbot.collision.safety_filters.PredictiveSafetyFilterNoEll`, which models each static obstacle as a separating half-space at every prediction step instead of using the compressed safe ellipse.
"""
import rclpy
from rclpy.node import Node
import numpy as np

from choirbot.collision import DoubleIntegratorCollisionAvoidancePSFNoEll
from choirbot.collision.safety_filters import PredictiveSafetyFilterNoEll
from crazychoir_interfaces.msg import FullState
from trajectory_msgs.msg import JointTrajectory as Trajectory


def main():
    rclpy.init()

    params = Node('collision_params', allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
    freq = params.get_parameter('freq').value
    r_ag = params.get_parameter('r_ag').value
    r_obs = params.get_parameter('r_obs').value
    u_max = params.get_parameter('u_max').value
    u_min = params.get_parameter('u_min').value
    v_max = params.get_parameter('v_max').value
    v_min = params.get_parameter('v_min').value
    Horizon = params.get_parameter('Horizon').value
    u_dim = params.get_parameter('u_dim').value
    x_dim = params.get_parameter('x_dim').value
    num_agents = params.get_parameter('num_agents').value
    num_obstacles = params.get_parameter('num_obstacles').value
    static_obstacles = np.array(params.get_parameter('static_obstacles').value).reshape(num_obstacles, 2)
    Kp = params.get_parameter('Kp').value
    Kd = params.get_parameter('Kd').value
    Ki = params.get_parameter('Ki').value
    dt = params.get_parameter('dt').value  # PSF prediction step [s], set in the launch file
    if dt is None:
        raise ValueError("Missing parameter 'dt' (PSF prediction step)")
    save_path = params.get_parameter('save_path').value

    gamma1 = params.get_parameter('gamma_1').value   # slack weight (rho_3)
    gamma2 = params.get_parameter('gamma_2').value   # input weight over the horizon (rho_2)
    gamma3 = params.get_parameter('gamma_3').value   # desired-input weight (rho_1)

    safety_filter = PredictiveSafetyFilterNoEll(
        r_ag=r_ag,
        num_agents=num_agents,
        num_obstacles=num_obstacles,
        r_obs=r_obs,
        umin=u_min,
        umax=u_max,
        vmin=v_min,
        vmax=v_max,
        u_dim=u_dim,
        x_dim=x_dim,
        gamma1=gamma1,
        gamma2=gamma2,
        gamma3=gamma3,
        Kp=Kp,
        Kd=Kd,
        Ki=Ki,
        Horizon=Horizon,
        static_obstacles=static_obstacles,
        dt=dt,
        )

    collision_avoidance = DoubleIntegratorCollisionAvoidancePSFNoEll(
        pose_handler='pubsub',
        pose_topic='odom',
        pose_callback=None,
        node_frequency=freq,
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
