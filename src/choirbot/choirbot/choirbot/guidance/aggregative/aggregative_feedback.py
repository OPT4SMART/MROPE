from choirbot.guidance.aggregative import AggregativeGuidance
from choirbot.optimizer import AggregativeFeedbackOptimizer
import numpy as np
from scipy.spatial.transform import Rotation as R

from geometry_msgs.msg import Vector3


class AggregativeFeedbackGuidance(AggregativeGuidance):

    def __init__(self, optimizer: AggregativeFeedbackOptimizer,
                 freq_reference: float=10.0, pose_handler: str=None, pose_topic: str=None, 
                 msg_topic: str='position', msg_type=Vector3,
                 ):
        super().__init__(optimizer, freq_reference, pose_handler, pose_topic, msg_topic, msg_type)

        self.target = np.array([0.0, 0.0])
        self.target_subscriber = self.create_subscription(Vector3, '/target', self.target_callback, 10)

    def target_callback(self, msg):
        pass
        self.target = np.array([msg.x, msg.y])
        
    def get_state(self, state, reference):
        """
        In this application state and reference are not used.
        state_dot retrieved from experiment/simulation
        """
        if self.current_pose.position is not None:
            return self.current_pose.position.reshape(-1, 1)
        else:
            raise ValueError('Pose callback not ready')

    def get_initial_condition(self):
        if self.current_pose.position is not None:
            return self.current_pose.position.reshape(-1, 1)
        else:
            raise ValueError('Pose callback not ready')        
        
    def get_initial_input(self):
        # In this application the input is the position reference to send to the stabilized controller of the robot
        if self.current_pose.position is not None:
            return self.current_pose.position[:2].reshape(-1, 1)
        else:
            raise ValueError('Pose callback not ready')
    
    def get_target(self):
        return self.target.reshape(-1, 1)
    

class AggregativeFeedbackGuidanceUnicycle(AggregativeFeedbackGuidance):

    def __init__(self, optimizer: AggregativeFeedbackOptimizer, freq_reference: float = 0.1, pose_handler: str = None, pose_topic: str = None,
                 msg_topic: str='velocity', msg_type=Vector3):
        super().__init__(optimizer, freq_reference, pose_handler, pose_topic, msg_topic, msg_type)

    def generate_reference_msg(self, msg_type, x_des):

        # skip if not ready    
        if self.current_pose.position is None or self.optimizer.algorithm is None or self.optimization_ended:
            return

        k_p = 1.0

        u = k_p * (x_des[:,0] - self.current_pose.position[:2])

        msg = msg_type()

        msg.x = u[0]
        msg.y = u[1]
        msg.z = 0.0

        return msg
    
