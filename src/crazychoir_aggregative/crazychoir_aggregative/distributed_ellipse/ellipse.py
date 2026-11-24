"""Distributed obstacle-compression node (one per drone): constraint consensus and distributed safe-ellipse computation.

Each drone only knows a local subset of obstacles (parameter ``obstacles``). At every step it runs the active-constraint consensus with its neighbours on the communication graph (``in_neigh``/``out_neigh``) to compute the safe ellipse at the current target position, then propagates the ellipse along the prediction horizon locally. The logic lives in :class:`choirbot.guidance.EllipseOptimizationGuidance` and :class:`choirbot.optimizer.EllipseOptimizer`.
"""
import rclpy
from std_msgs.msg import Float64MultiArray
from choirbot.guidance import EllipseOptimizationGuidance
from choirbot.optimizer import EllipseOptimizer

def main(args=None):
    rclpy.init(args=args)


    optimizer = EllipseOptimizer()

    guidance = EllipseOptimizationGuidance(
        optimizer=optimizer, 
        pose_handler='pubsub', 
        pose_topic='odom',  
        msg_topic='ellipse_traj', 
        msg_type=Float64MultiArray
    )


    n_agents = guidance.get_parameter('n_agents').value
    prediction_horizon = guidance.get_parameter('prediction_horizon').value
    obstacles = guidance.get_parameter('obstacles').value
    r_obstacle = guidance.get_parameter('r_obstacle').value


    guidance.initialize(
        prediction_horizon=prediction_horizon, 
        obstacles=obstacles, 
        r_obstacle=r_obstacle, 
        n_agents=n_agents
    )

    rclpy.spin(guidance)

    guidance.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
