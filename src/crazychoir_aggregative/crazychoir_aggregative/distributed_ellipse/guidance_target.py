"""Open-loop target node for the distributed-ellipse Monte Carlo campaign (``distributed_ellipse_montecarlo.launch.py``).

Advances along the pre-computed target trajectory one sample per tick and publishes the predicted target trajectory (``target_traj``) and the current target position (``target``). No simulator is required.
"""
from rclpy.node import Node
import rclpy
from std_msgs.msg import Float64MultiArray, Empty
from geometry_msgs.msg import Vector3
import numpy as np

import bezier

class TargetGenerator(Node):
    def __init__(self):
        super().__init__('target_generator', allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
        
        self.frequency = self.get_parameter('frequency').value
        self.timer = self.create_timer(1.0/self.frequency, self.publish_target_info)

        self.publisher_target_traj = self.create_publisher(Float64MultiArray, 'target_traj', 10)
        self.publisher_target = self.create_publisher(Vector3, 'target', 10)
        
        self.dim = self.get_parameter('dim').value
        self.target_trajectory = np.array(self.get_parameter('target_trajectory').value).reshape(-1, self.dim)
        self.get_logger().info(f'Target trajectory shape: {self.target_trajectory.shape}')

        self.experiment_trigger_subscription = self.create_subscription(Empty, '/experiment_trigger', self.start_experiment, 10)

        self.auto_trigger = self.get_parameter_or('auto_trigger').value
        if self.auto_trigger is not None:
            if self.auto_trigger:
                self.get_logger().info('Auto trigger ON. Waiting 20s and then starting...')
                self.auto_trigger_timer = self.create_timer(23, self.trigger)
        else:
            self.auto_trigger = False
            
        self.init = True
        self.start_index = 0

        self.T_hor = self.get_parameter('T_hor').value
        
        # Open loop: the maximum index is simply the number of trajectory samples
        self.target_ref = self.target_trajectory.copy()
        self.max_iter = len(self.target_ref)

    def generate_bezier(self, max_iter=100, multiplier=1.75):
        """
        Generates a 3D Bezier curve with specified z-coordinate.
        """
        nodes = np.array([
            [0, 0, 0.33, -0.1, -0.5, -1.9, -1.95, -1.5, -1.35, -2, -2.3, -1, 0, 0.75, 1.9, 1.475, 1.475],
            [-4.2, -3, -1.2, -1.3, -1.4, -1.75, -1.4, -0.8, 0, 1, 2.3, 2, 1.5, 0.8, 1.2, 3.2, 5.2]
        ]) * multiplier

        curve = bezier.Curve(nodes, degree=nodes.shape[1] - 1)
        pp = np.linspace(0, 1, max_iter)
        return curve.evaluate_multi(pp).T

    def publish_target_info(self):
        c = self.get_target_traj()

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

    def get_target_traj(self):
        if self.init:
            return np.tile(self.target_ref[0], (self.T_hor + 1, 1))
        else:
            return self.update_target_pos()

    def start_experiment(self, _):
        self.init = False

    def update_target_pos(self):
        # Extract the next T_hor+1 samples, saturating the index at the end of the trajectory
        indices = np.clip(self.start_index + np.arange(self.T_hor + 1), 0, self.max_iter - 1)
        target = self.target_ref[indices]
        
        # Open-loop advance
        if self.start_index < self.max_iter - 1:
            self.start_index += 1

        return target

def main():
    rclpy.init()
    target_generator = TargetGenerator()
    rclpy.spin(target_generator)
    rclpy.shutdown()

if __name__ == '__main__':
    main()