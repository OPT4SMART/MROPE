import numpy as np
from .trajectory_handler import FullStateTrajHandler
from scipy.spatial.transform import Rotation as R
from numpy.polynomial import Polynomial as poly
from typing import Callable
from math import ceil

from dataclasses import dataclass
from trajectory_msgs.msg import JointTrajectory as Trajectory, JointTrajectoryPoint as TrajectoryPoint

@dataclass
class RampReference:
    """
    Class to handle the ramp reference trajectory.
    """
    position: list  # or np.ndarray if you always use numpy arrays
    velocity: list
    acceleration: list

    def shape_position(self):
        """
        Returns the shape of the ramp reference.
        """
        return (len(self.position), len(self.position[0])) if self.position else (0, 0)
    def shape_velocity(self):
        """
        Returns the shape of the ramp reference velocity.
        """
        return (len(self.velocity), len(self.velocity[0])) if self.velocity else (0, 0)
    def shape_acceleration(self):
        """
        Returns the shape of the ramp reference acceleration.
        """
        return (len(self.acceleration), len(self.acceleration[0])) if self.acceleration else (0, 0)


class Ramp(FullStateTrajHandler):
    """
    Ramp trajectory handler for Crazyflie drones.
    """
    def __init__(self, update_frequency: float, pose_handler: str=None, pose_topic: str=None, pose_callback: Callable = None, input_topic = 'fullstate', input_freq_reference: float = 7.0, node_name: str = 'trajectory_ramp'):

        super().__init__(update_frequency, pose_handler, pose_topic, pose_callback, input_topic, node_name)
        
        self.input_freq_reference = input_freq_reference

        self.points_number = ceil(update_frequency/input_freq_reference)

        self.point_index = 0

        self.velocity_old = None

        self.last_velocity = np.zeros(3)
        self.last_acceleration = np.zeros(3)

        self.ramp_reference = RampReference(
            position = [],
            velocity = [],
            acceleration = []
        )

        if self.destroy_subscription(self.traj_params_subscription):
            self.get_logger().info(f'[agent_{self.agent_id}] - Destroyed previous subscription to desired input')
            # initialize trajectory parameters subscription
            self.traj_params_topic = 'traj_params_ramp'
            self.traj_params_subscription = self.create_subscription(Trajectory, self.traj_params_topic, self.traj_params_callback, 1)
        else:
            raise ValueError(f'[agent_{self.agent_id}] - Destroying desired subscription failed, it was not created before')

        
    def approximate_acceleration(self, dt, velocity):
        
        if self.velocity_old is not None:
            return (velocity - self.velocity_old)/dt 
                    
        else:
            return np.zeros(3)


    def traj_params_callback(self, msg):

        if self.current_pose.position is None:
            self.get_logger().warn('[cf{}] -- Current pose not available yet. Waiting for the first pose.'.format(self.agent_id))
            return

        self.point_index = 0

        traj_params = msg.points
        self.traj_params = {}
        self.traj_params['time']          = []
        self.traj_params['position']      = []
        self.traj_params['velocity']      = []
        self.traj_params['acceleration']  = []
        self.traj_params['jerk']          = []

        # Initial point
        self.traj_params['time'].insert(0,0.0)
        self.traj_params['position'].insert(0,list(self.current_pose.position))
        self.traj_params['velocity'].insert(0,list(self.last_velocity))
        self.traj_params['acceleration'].insert(0,list(self.last_acceleration))
        self.traj_params['jerk'].insert(0,[0,0,0])

        # Final Point
        self.traj_params['time'].append(traj_params[0].time_from_start.sec + traj_params[0].time_from_start.nanosec*1e-9)
        self.traj_params['position'].append(traj_params[0].positions)
        self.traj_params['velocity'].append(traj_params[0].velocities)
        self.traj_params['acceleration'].append(traj_params[0].accelerations)
        self.traj_params['jerk'].append(traj_params[0].effort)

        self.last_velocity = np.array(traj_params[0].velocities)
        self.last_acceleration = np.array(traj_params[0].accelerations)


        self.start_sender = True
        self.first_evaluation = True

    def evaluate_reference(self):
        if self.first_evaluation:
            
            self.first_evaluation = False
            self.point_index = 0

            # Approximate the initial acceleration
            self.traj_params['position'][0] = list(self.current_pose.position)

            # Coefficient computation
            self.ramp_reference = self.compute_ramp_reference()
            

        ref = np.zeros(13)
        # Attitide reference
        attitude_reference = np.zeros(3) # Roll, Pitch, Yaw
        ref[3:7] = R.from_euler('xyz',attitude_reference).as_quat()

        # position
        ref[0] = self.ramp_reference.position[self.point_index][0]
        ref[1] = self.ramp_reference.position[self.point_index][1]
        ref[2] = self.ramp_reference.position[self.point_index][2]

        # velocity
        ref[7] = self.ramp_reference.velocity[self.point_index][0]
        ref[8] = self.ramp_reference.velocity[self.point_index][1]
        ref[9] = self.ramp_reference.velocity[self.point_index][2]

        # acceleration
        ref[10] = self.ramp_reference.acceleration[self.point_index][0]
        ref[11] = self.ramp_reference.acceleration[self.point_index][1]
        ref[12] = self.ramp_reference.acceleration[self.point_index][2]

        # Update the point index
        if self.point_index < len(self.ramp_reference.position)-1:
            self.point_index += 1
        else:
            self.start_sender = False

        return ref


    def compute_ramp_reference(self):
        keys = ['position', 'velocity', 'acceleration']
        ramp_data = {
            key: np.linspace(
                self.traj_params[key][0],
                self.traj_params[key][1],
                self.points_number
            ).tolist()
            for key in keys
        }
        return RampReference(**ramp_data)
