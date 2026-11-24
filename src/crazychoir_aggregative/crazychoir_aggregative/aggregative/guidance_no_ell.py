"""Distributed aggregative planner node for the linear-constraint baseline.

Identical to ``guidance.py`` but uses :class:`choirbot.optimizer.TargetTrackingAggregativeOptimizerNoEll` (Euclidean distance instead of the ellipse-weighted one) and does not subscribe to the ellipse topic.
"""
import rclpy
from rclpy.node import Node

from crazychoir.guidance import AggregativeGuidanceCrazyflieNoEll
from choirbot.optimizer import TargetTrackingAggregativeOptimizerNoEll
from crazychoir_interfaces.msg import FullState


def main():
    rclpy.init()

    node = Node('guid_cf', allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)

    max_iter = node.get_parameter('max_iter').value
    stepsize = node.get_parameter('stepsize').value
    d = node.get_parameter('dist_des').value
    k_1 = node.get_parameter('k_target').value
    k_2 = node.get_parameter('k_dist').value
    k_3 = node.get_parameter('k_feedback').value
    freq_reference = node.get_parameter('freq_reference').value

    opt_settings = {
        'agent_dim': 2,             # dimension of agent's optimization variable
        'stepsize': stepsize,
        'max_iterations': max_iter,
        'enable_log': False,
    }
    optimizer = TargetTrackingAggregativeOptimizerNoEll(settings=opt_settings, d=d, k_1=k_1, k_2=k_2, k_3=k_3)

    height = 0.5
    guidance = AggregativeGuidanceCrazyflieNoEll(optimizer, height, freq_reference, 'pubsub', 'odom', 'fullstate_des', FullState)

    rclpy.spin(guidance)
    rclpy.shutdown()
