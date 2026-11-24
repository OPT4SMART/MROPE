"""CrazyChoir guidance node running the MRoPE aggregative planner on a Crazyflie.

:class:`AggregativeGuidanceCrazyflie` provides the optimizer with the target position (``/target``), the safe ellipse and the current drone position, runs one aggregative update at ``freq_reference`` Hz and publishes the resulting desired position as a ``FullState`` reference (``fullstate_des``) for the PSF. With ``centralized_ell=False`` the ellipse comes from the drone's own distributed compression node.
"""
from crazychoir_interfaces.msg import FullState
from trajectory_msgs.msg import JointTrajectory as Trajectory, JointTrajectoryPoint as TrajectoryPoint

from choirbot.guidance.aggregative import AggregativeGuidance
from choirbot.optimizer import TargetTrackingAggregativeOptimizer
import numpy as np
from scipy.spatial.transform import Rotation as R
from geometry_msgs.msg import Vector3
from std_msgs.msg import Float64MultiArray

from std_msgs.msg import Empty
from datetime import datetime
import dill
import os
import time
from typing import Callable
import shutil


#     return np.array([[x[i], y[i]] for i in range(num_points)])


#     return np.array([[x[i], 0.0] for i in range(num_points)])


#     return val


class AggregativeGuidanceCrazyflie(AggregativeGuidance):
    def __init__(self, optimizer: TargetTrackingAggregativeOptimizer, height: float=1.0, freq_reference: float = 100.0, pose_handler: str = None, pose_topic: str = None,
                 msg_topic: str='fullstate', msg_type=FullState, seed: int=5, pose_callback: Callable=None,centralized_ell: bool=True):
        super().__init__(optimizer, freq_reference, pose_handler, pose_topic, msg_topic, msg_type, pose_callback)
        
        self.height = height
        self.seed = seed
        np.random.seed(self.seed)

        self.target = np.array([0.0, 0.0])
        self.target_prec = np.array([1.0, 0.0])
        self.target_subscriber = self.create_subscription(Vector3, '/target', self.target_callback, 10)
        ellipse_topic = '/ellipse_traj' if centralized_ell else 'ellipse_traj'
        self.ellipse_subscriber = self.create_subscription(Float64MultiArray, ellipse_topic, self.ellipse_callback, 10)

        self.old_theta = None
        self.init = True
        self.start_moving = False
        self.data_saved = False
        self.ii = 0
        self.M = None

        self.intruder = self.get_parameter('intruder').value
        self.save_path = self.get_parameter('save_path').value
        self.experiment_trigger_subscription = self.create_subscription(Empty, '/experiment_trigger', self.start_experiment, 10)
        self.land_trigger_subscription = self.create_subscription(Empty, '/land', self.landing_callback, 10)
        self.landing = False

        self.auto_trigger = self.get_parameter_or('auto_trigger').value
        if self.auto_trigger is not None:
            if self.auto_trigger:
                self.get_logger().info('Auto trigger ON. Waiting 20s and then starting optimization...')
                self.auto_trigger_timer = self.create_timer(20, self.trigger)
        else:
            self.auto_trigger = False

        self.saving_counter = 0

    def landing_callback(self, msg):
        self.get_logger().info('Landing triggered')
        self.landing = True

    def target_callback(self, msg):
        self.target_prec = self.target
        self.target = np.array([msg.x, msg.y])

    def ellipse_callback(self, msg):
        B = np.array(msg.data[:4]).reshape(2, 2)
        self.M = np.linalg.inv(B@B)
            
    def trigger(self):
        self.destroy_timer(self.auto_trigger_timer)
        self.init = False
        super().start_optimization(None)


    #         return state_dot
    #     else:

    def get_state(self, state,reference):
        if self.auto_trigger:
            while self.current_pose.position is None:
                print('get_state | Waiting for pose callback...')
                time.sleep(0.5)
        if self.current_pose.position is not None:
            return (self.current_pose.position[:2]).reshape(-1,1)
        else:
            raise ValueError('Pose callback not ready')


    #         return state_dot
    #     else:
        
        
    def get_initial_condition(self):
        if self.auto_trigger:
            while self.current_pose.position is None:
                print('get_initial_input | Waiting for pose callback...')
                time.sleep(0.5)
        if self.current_pose.position is not None:
            return (self.current_pose.position[:2]).reshape(-1,1)
        else:
            raise ValueError('Pose callback not ready')
    

    #     return np.array(intruders[self.agent_id]).reshape(-1,1)
    def get_intruder(self):
        if self.current_pose.position is None:
            return None

        return self.current_pose.position[:2].reshape(-1,1)

    def get_target(self):
        return self.target.reshape(-1, 1)

    def get_ellipse(self):
        return self.M
    
    def send_reference(self):
        # skip if not ready
        if self.current_pose.position is None or self.optimizer.algorithm is None or self.optimization_ended:
            return


        if self.landing:
            self.get_logger().warn('Landing triggered, not sending reference')
            return

        # get reference
        x_des = self.optimizer.get_result()

        msg = self.generate_reference_msg(self.msg_type, x_des)

        self.reference_publisher.publish(msg)

    def generate_reference_msg(self, msg_type, x_des):

        
        # get reference
        x_des = self.optimizer.get_result()
        self.check_for_saving()
        x = x_des[0,0]
        y = x_des[1,0]
        z = self.height


        msg = msg_type() # MUST be FullState

        msg.pose.position.x    = x
        msg.pose.position.y    = y
        msg.pose.position.z    = z
        msg.pose.orientation.x = 0.0
        msg.pose.orientation.y = 0.0
        msg.pose.orientation.z = 0.0
        msg.pose.orientation.w = 1.0
        msg.vel.linear.x       = 0.0
        msg.vel.linear.y       = 0.0
        msg.vel.linear.z       = 0.0
        msg.acc.linear.x       = 0.0
        msg.acc.linear.y       = 0.0
        msg.acc.linear.z       = 0.0

        return msg
    
    def start_experiment(self, _):
        self.get_logger().info('Starting experiment')
        self.init = False
    

    #     return

    def check_for_saving(self):
        self.saving_counter += 1
        if self.saving_counter > 100:
            self.saving_counter = 0
            self.save_data(None)


    def save_results(self):
        self.save_data(None)
        self.data_saved = True
        return

    def save_data(self, _):
        self.get_logger().info(f'[agent_{self.agent_id}/guidance] -  Saving data...')
        try:
            os.makedirs(self.save_path)
        except FileExistsError:
            print('Folder "{}" already exists'.format(self.save_path))
        except FileNotFoundError:
            print('Parent folder of "{}" does not exist.'.format(self.save_path))
            return

        positions_desired_list = self.optimizer.get_positions()
        src = self.save_path + f'/agent_{self.agent_id}_pos_des.pkl'
        dst = self.save_path + f'/agent_{self.agent_id}_pos_des_old.pkl'
        if os.path.exists(src):
            shutil.copyfile(src, dst)
        with open(src, 'wb') as output:
            dill.dump([positions_desired_list], output, dill.HIGHEST_PROTOCOL)
            output.flush()
            os.fsync(output.fileno())

        positions_list = self.optimizer.get_intruder()
        src = self.save_path + f'/agent_{self.agent_id}_pos.pkl'
        dst = self.save_path + f'/agent_{self.agent_id}_pos_old.pkl'
        if os.path.exists(src):
            shutil.copyfile(src, dst)
        with open(src, 'wb') as output:
            dill.dump([positions_list], output, dill.HIGHEST_PROTOCOL)
            output.flush()
            os.fsync(output.fileno())

        if self.agent_id == 0:
            target_list = self.optimizer.get_target()     
            src = self.save_path + f'/target_positions.pkl'
            dst = self.save_path + f'/target_positions_old.pkl'
            if os.path.exists(src):
                shutil.copyfile(src, dst)
            with open(src, 'wb') as output:
                dill.dump([target_list], output, dill.HIGHEST_PROTOCOL)
                output.flush()
                os.fsync(output.fileno())
        self.get_logger().info('###################### DATA SAVED ######################')

        return


#         return msg
