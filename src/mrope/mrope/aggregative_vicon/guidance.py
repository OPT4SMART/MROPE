"""Distributed aggregative planner node (one per drone). Runs the aggregative gradient-tracking update of the planner cost via :class:`choirbot.optimizer.TargetTrackingAggregativeOptimizer` and publishes the desired position on ``fullstate_des``.

Parameters: ``k_dist`` = gamma_1 (distance from the centroid), ``k_target`` = gamma_2 (centroid-target), ``k_feedback`` = gamma_3 (feedback on the current position), ``dist_des`` = d_a, ``stepsize`` = alpha.

Real-experiment variant: the drone pose comes from Vicon (``/vicon/cf<id>/cf<id>``) through the CrazyChoir estimator. ``k_feedback`` is not read here, so gamma_3 takes the default value 0.1 of ``TargetTrackingAggregativeOptimizer``.
"""
import rclpy
from crazychoir.guidance.aggregative import AggregativeGuidanceCrazyflie
from choirbot.optimizer import TargetTrackingAggregativeOptimizer
from rclpy.node import Node

from crazychoir_interfaces.msg import FullState
from geometry_msgs.msg import Vector3, Twist

from crazychoir.filtering import Estimator

def main():
    rclpy.init()

    node = Node('guid_cf', allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
    
    max_iter = node.get_parameter('max_iter').value
    stepsize = node.get_parameter('stepsize').value
    vicon_id = node.get_parameter('vicon_id').value
    d = node.get_parameter('dist_des').value
    k_1 = node.get_parameter('k_target').value
    k_2 = node.get_parameter('k_dist').value

    opt_settings = {
        'agent_dim': 2,             # dimension of agent's optimization variable
        'stepsize': stepsize,       
        'max_iterations': max_iter,
        'enable_log': False,
    }
    optimizer = TargetTrackingAggregativeOptimizer(settings=opt_settings,d=d,k_1=k_1,k_2=k_2)

    freq_reference = node.get_parameter('freq_reference').value
    height = 0.5

    callback = Estimator()
    guidance = AggregativeGuidanceCrazyflie(optimizer, height, freq_reference, 'vicon', f'/vicon/cf{vicon_id}/cf{vicon_id}',  'fullstate_des', FullState, pose_callback=callback)
    callback.set_pose(guidance.current_pose) 

    rclpy.spin(guidance)
    rclpy.shutdown()
