"""Target node for the linear-constraint baseline (huge-forest scalability test).

It publishes only the predicted target trajectory (``target_traj``) and the current target position (``target``); no ellipse is computed, because the baseline PSF (:class:`choirbot.collision.safety_filters.PredictiveSafetyFilterNoEll`) handles every obstacle as a separate half-space. Used by ``huge_forest_webots_no_ell.launch.py``.
"""
from rclpy.node import Node
import rclpy
from std_msgs.msg import Float64MultiArray, Empty
from geometry_msgs.msg import Vector3

import numpy as np


class TargetNoEllipse(Node):
    """Publishes the target trajectory over the horizon, without computing any ellipse."""

    def __init__(self):
        super().__init__('target_no_ellipse', allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
        self.frequency = self.get_parameter('frequency').value
        self.timer = self.create_timer(1.0/self.frequency, self.publish_target)
        self.publisher_target_traj = self.create_publisher(Float64MultiArray, 'target_traj', 10)
        self.publisher_target = self.create_publisher(Vector3, 'target', 10)

        self.dim = self.get_parameter('dim').value
        self.T_hor = self.get_parameter('T_hor').value
        self.target_trajectory = np.array(self.get_parameter('target_trajectory').value).reshape(-1, self.dim)
        self.get_logger().info(f'Target trajectory shape: {self.target_trajectory.shape}')

        self.experiment_trigger_subscription = self.create_subscription(Empty, '/experiment_trigger', self.start_experiment, 10)

        # Same start logic as ellipse_huge_forest.py: hold the first sample until the
        # experiment is triggered (manually or automatically after 20 s).
        self.init = True
        self.t = -100
        self.auto_trigger = self.get_parameter_or('auto_trigger').value
        if self.auto_trigger:
            self.get_logger().info('Auto trigger ON. Waiting 20s and then starting...')
            self.auto_trigger_timer = self.create_timer(20, self.trigger)
        else:
            self.auto_trigger = False

    def target_traj(self):
        """Next T_hor+1 samples of the target trajectory."""
        if self.init:
            return np.tile(self.target_trajectory[0], (self.T_hor + 1, 1))
        c = np.zeros((self.T_hor + 1, self.dim))
        for i in range(self.T_hor + 1):
            c[i] = self.target_trajectory[np.clip(self.t + i, 0, self.target_trajectory.shape[0] - 1)]
        self.t += 1
        return c

    def publish_target(self):
        c = self.target_traj()

        msg = Float64MultiArray()
        msg.data = list(c.flatten())
        self.publisher_target_traj.publish(msg)

        msg = Vector3()
        msg.x = c[0, 0]
        msg.y = c[0, 1]
        msg.z = 0.0
        self.publisher_target.publish(msg)

    def trigger(self):
        self.destroy_timer(self.auto_trigger_timer)
        self.init = False

    def start_experiment(self, _):
        self.init = False


def main():
    rclpy.init()
    node = TargetNoEllipse()
    rclpy.spin(node)
    rclpy.shutdown()
