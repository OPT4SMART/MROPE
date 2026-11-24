from crazychoir_interfaces.msg import FullState
from trajectory_msgs.msg import JointTrajectory as Trajectory, JointTrajectoryPoint as TrajectoryPoint

from choirbot.guidance.aggregative import AggregativeFeedbackGuidance
from choirbot.optimizer import AggregativeFeedbackOptimizer
import numpy as np
from scipy.spatial.transform import Rotation as R

from std_msgs.msg import Empty
from datetime import datetime
import dill
import os
import time

def intruder_trajectory(n_agent,agent_id):

    radius = 1
    center = (0, 0)
    num_points = 100

    angles = np.linspace(0, 2*np.pi, num_points)
    starting_angle = 2*np.pi/n_agent*agent_id

    x = center[0] + radius * np.cos(angles+starting_angle)
    y = center[1] + radius * np.sin(angles+starting_angle)

    return np.array([[x[i], y[i]] for i in range(num_points)])

def target_trajectory():
    num_points = 1000
    x = np.linspace(-1, 1, int(num_points/2))

    # Repeat the array in reverse order
    x = np.tile(np.concatenate([x, x[::-1]]), 2)

    return np.array([[x[i], 0.0] for i in range(num_points)])

def angle_2pi(val, old_val: float=None):

    if val < 0:
        val += 2*np.pi

    if old_val is not None:
        if abs(val-old_val) > 2*np.pi*0.95:
            if val > old_val:
                val -= 2*np.pi
            else:
                val += 2*np.pi

    return val

def make_dir(path):
    try:
        os.mkdir(path)
    except FileExistsError:
        print('Folder "{}" already exists'.format(path))
    except FileNotFoundError:
        print('Parent folder of "{}" does not exist.'.format(path))
        os.makedirs(path)
        print('Folder "{}" created.'.format(path))


class AggregativeFeedbackGuidanceCrazyflie(AggregativeFeedbackGuidance):
    def __init__(self, optimizer: AggregativeFeedbackOptimizer, height: float=1.0, freq_reference: float = 100.0, pose_handler: str = None, pose_topic: str = None,
                 msg_topic: str='fullstate', msg_type=FullState, seed: int=5):
        super().__init__(optimizer, freq_reference, pose_handler, pose_topic, msg_topic, msg_type)
        
        self.height = height
        self.seed = seed
        np.random.seed(self.seed)

        self.intruder = np.zeros((2,1))
        self.target = np.zeros((2,1))
        self.old_theta = None

  
        self.save_path = self.get_parameter('save_path').value
        self.save_pickle_subscription = self.create_subscription(Empty, '/save', self.save_data, 10)

        self.auto_trigger = self.get_parameter_or('auto_trigger').value
        if self.auto_trigger is not None:
            if self.auto_trigger:
                self.get_logger().info('Auto trigger ON. Waiting 20s and then starting optimization...')
                self.auto_trigger_timer = self.create_timer(20, self.trigger)
        else:
            self.auto_trigger = False
            
    def trigger(self):
        self.destroy_timer(self.auto_trigger_timer)
        super().start_optimization(None)

    def get_state(self, state, reference):
        """
        In this application state and reference are not used.
        state_dot retrieved from experiment/simulation
        """
        if self.auto_trigger:
            while self.current_pose.position is None:
                print('get_state | Waiting for pose callback...')
                time.sleep(0.5)
        if self.current_pose.position is not None:
            position = self.current_pose.position[:2]-self.get_target().reshape(-1,)
            rho = np.linalg.norm(position)
            theta = angle_2pi(np.arctan2(position[1],position[0]),self.old_theta)
            self.old_theta = theta
            z = self.current_pose.position[2]
            new_position = np.array([rho,theta,z])
            angles_rpy = R.from_quat(self.current_pose.orientation).as_euler('xyz')
            velocity = self.current_pose.velocity

            state_dot = np.vstack((new_position,angles_rpy,velocity)).reshape(-1,1)

            return state_dot
        else:
            raise ValueError('Pose callback not ready')

    def get_initial_condition(self):
        if self.auto_trigger:
            while self.current_pose.position is None:
                print('get_initial_condition | Waiting for pose callback...')
                time.sleep(0.5)
        if self.current_pose.position is not None:
            position = self.current_pose.position[:2]-self.get_target().reshape(-1,)
            rho = np.linalg.norm(position)
            theta = angle_2pi(np.arctan2(position[1],position[0]))
            z = self.current_pose.position[2]
            new_position = np.array([rho,theta,z])
            angles_rpy = R.from_quat(self.current_pose.orientation).as_euler('xyz')
            velocity = self.current_pose.velocity

            state_dot = np.vstack((new_position,angles_rpy,velocity)).reshape(-1,1)

            return state_dot
        else:
            raise ValueError('Pose callback not ready')        
        
    def get_initial_input(self):
        if self.auto_trigger:
            while self.current_pose.position is None:
                print('get_initial_input | Waiting for pose callback...')
                time.sleep(0.5)
        if self.current_pose.position is not None:
            position = self.current_pose.position[:2]-self.get_target().reshape(-1,)
            rho = np.linalg.norm(position)
            theta = angle_2pi(np.arctan2(position[1],position[0]))
            new_position = np.array([rho,theta]).reshape(-1,1)
            return new_position
        else:
            raise ValueError('Pose callback not ready')
    
    def get_intruder(self):
        n_max = 20
        intruders = np.zeros((n_max, 3))
        intruders[:,:2] = np.random.uniform(-3, 3, (n_max, 2))

        return np.array(intruders[self.agent_id]).reshape(-1,1)

    def get_target(self):
        # return self.target.reshape(-1, 1)
        return np.array([0, 0]).reshape(-1,1)
    

    def generate_reference_msg(self, msg_type, x_des):

        # skip if not ready    
        if self.current_pose.position is None or self.optimizer.algorithm is None or self.optimization_ended:
            return
        
        # get reference
        x_des = self.optimizer.get_result()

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
  
    def save_results(self):
        self.save_data(None)

    def save_data(self, _):
        self.get_logger().info(f'[agent_{self.agent_id}] - Saving data...')
        if self.auto_trigger:
            self.data_save_path = self.save_path
        else:
            self.data_save_path = self.save_path + '/data/' + str(datetime.now())[:-10].replace(':','').replace('.', '').replace(' ','_')
        cost_list = self.optimizer.get_cost()
        subgradient_list = self.optimizer.get_subgradient()
        agg_fn_list = self.optimizer.get_aggregative_function()
        trackers_list = self.optimizer.get_trackers()
        auxiliary_list = self.optimizer.get_auxiliary_variables()
        sent_events_list = self.optimizer.get_sent_events()
        positions_list = self.optimizer.get_positions()        

        make_dir(self.data_save_path)
        with open(self.data_save_path + f'/agent_{self.agent_id}_costs.pkl', 'wb') as output:
            dill.dump([cost_list], output, dill.HIGHEST_PROTOCOL)
        with open(self.data_save_path + f'/agent_{self.agent_id}_subgradients.pkl', 'wb') as output:
            dill.dump([subgradient_list], output, dill.HIGHEST_PROTOCOL)
        with open(self.data_save_path + f'/agent_{self.agent_id}_agg_fn.pkl', 'wb') as output:
            dill.dump([agg_fn_list], output, dill.HIGHEST_PROTOCOL)
        with open(self.data_save_path + f'/agent_{self.agent_id}_trackers.pkl', 'wb') as output:
            dill.dump([trackers_list], output, dill.HIGHEST_PROTOCOL)
        with open(self.data_save_path + f'/agent_{self.agent_id}_auxiliary.pkl', 'wb') as output:
            dill.dump([auxiliary_list], output, dill.HIGHEST_PROTOCOL)
        with open(self.data_save_path + f'/agent_{self.agent_id}_events.pkl', 'wb') as output:
            dill.dump([sent_events_list], output, dill.HIGHEST_PROTOCOL)
        with open(self.data_save_path + f'/agent_{self.agent_id}_positions.pkl', 'wb') as output:
            dill.dump([positions_list], output, dill.HIGHEST_PROTOCOL)

        self.get_logger().info('###################### DATA SAVED ######################')


from geometry_msgs.msg import Vector3

class AggregativeFeedbackGuidanceTurtlebot(AggregativeFeedbackGuidanceCrazyflie):

    def __init__(self, optimizer: AggregativeFeedbackOptimizer, freq_reference: float = 1, pose_handler: str = None, pose_topic: str = None,
                 msg_topic: str='velocity', msg_type=Vector3, seed: int=5):

        height = 0.0

        super().__init__(optimizer, height, freq_reference, pose_handler, pose_topic, msg_topic, msg_type, seed)


    def generate_reference_msg(self, msg_type, x_des):
        # skip if not ready    
        if self.current_pose.position is None or self.optimizer.algorithm is None or self.optimization_ended:
            return
        
        # get reference
        x_des = self.optimizer.get_result()

        x = x_des[0,0]
        y = x_des[1,0]

        k_p = 1.0

        u = k_p * (x_des[:,0] - self.current_pose.position[:2])


        msg = msg_type() # MUST be Vector3
        
        msg.x = u[0]
        msg.y = u[1]
        msg.z = 0.0

        return msg
