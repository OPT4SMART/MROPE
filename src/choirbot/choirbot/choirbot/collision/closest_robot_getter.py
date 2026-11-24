
from rclpy.node import Node

import numpy as np

from .. import Pose
from ..utils.position_getter import pose_subscribe

import dill
from std_msgs.msg import ByteMultiArray, MultiArrayDimension
from crazychoir.filtering import Estimator

class ClosestRobotGetter(Node):
    def __init__(self, distance: float = 3.0, vicon: bool = False):

        super().__init__('closest_robots_getter',
                            allow_undeclared_parameters=True,
                            automatically_declare_parameters_from_overrides=True)
        
        
        # get parameters
        self.distance = distance
        self.vicon = vicon
    
        self.n_agents = self.get_parameter('n_agents').value
        self.node_frequency = self.get_parameter('freq').value

        self.vicon_ids = self.get_parameter_or('vicon_ids').value
        if self.vicon_ids is not None:
            if isinstance(self.vicon_ids, list):
                for id in self.vicon_ids:
                    self.get_logger().warn(f'Topic names are: /vicon/{id}/{id}')
            else:
                raise TypeError('vicon_ids must be an int or a list of ints')
            
            if len(self.vicon_ids) != self.n_agents:
                raise ValueError(f'vicon_ids must be a list of length {self.n_agents}, got {len(self.vicon_ids)}')

        # initialize pose subscription
        self.subscriptions_pose_list = {}
        self.agents_pose = {i:Pose(None, None,None, None) for i in range(self.n_agents)}

        # initialize closest robots list
        self.closest_robots_list = {i:{} for i in range(self.n_agents)}
        
        for i in range(self.n_agents):
            if vicon:
                handler = 'vicon'
                if self.vicon_ids is not None:
                    robot_id = self.vicon_ids[i]
                else:
                    robot_id = f'cf{i}'
                    
                topic = f'/vicon/{robot_id}/{robot_id}'
                callback = None
            else:
                handler = 'pubsub'
                topic = f'/agent_{i}/odom'
                callback = None
 
            self.get_logger().warn(f'Pose subscription to {topic} for agent {i}')
            self.subscriptions_pose_list[i] = pose_subscribe(handler, topic, self, self.agents_pose[i], callback)

        self.timer = self.create_timer(1.0/self.node_frequency, self.check_closest_robots)

        # initialize publishers
        self.closest_robots_publishers = {}
        for i in range(self.n_agents):
            self.closest_robots_publishers[i] = self.create_publisher(ByteMultiArray, f'agent_{i}/closest_robots', 10)

        self.get_logger().info('ClosestRobotGetter started')


    def check_closest_robots(self):

        for i in range(self.n_agents):
            for j in range(i+1, self.n_agents):
                if i == j:
                    continue

                if self.agents_pose[i].position is None or self.agents_pose[j].position is None:
                    return
                
                dist = np.linalg.norm(self.agents_pose[i].position - self.agents_pose[j].position)
                if dist < self.distance:
                    if j not in self.closest_robots_list[i]:
                        # add new closest robot
                        self.closest_robots_list[i].update({j: self.agents_pose[j]})

                        # order the list by distance
                        self.closest_robots_list[i] = dict(sorted(self.closest_robots_list[i].items(), key=lambda item: np.linalg.norm(self.agents_pose[i].position - item[1].position)))

                        # send the closest robots to i-th agent

                        # same for j-th agent
                        self.closest_robots_list[j].update({i: self.agents_pose[i]})
                        self.closest_robots_list[j] = dict(sorted(self.closest_robots_list[j].items(), key=lambda item: np.linalg.norm(self.agents_pose[j].position - item[1].position)))
                    else:
                        # just update the content
                        self.closest_robots_list[i][j] = self.agents_pose[j]

                        self.closest_robots_list[j][i] = self.agents_pose[i]
                else:
                    if j in self.closest_robots_list[i]:
                        self.closest_robots_list[i].pop(j)

                        self.closest_robots_list[j].pop(i)

        for i in range(self.n_agents):
            self.send_closest_robots(i)


    def send_closest_robots(self, agent_id):
        """
        Send closest robots poses to i-th agent

        Args:
            agent_id (int): agent id
        """
        # convert obj to string
        data = dill.dumps(self.closest_robots_list[agent_id])


        # prepare message
        msg = ByteMultiArray()
        msg.layout.dim = [MultiArrayDimension()]
        msg.layout.dim[0].label = f'closest_robots_{agent_id}'
        msg.layout.dim[0].size = len(data)
        msg.layout.dim[0].stride = len(data)
        msg.data = [bytes([x]) for x in data]

        self.closest_robots_publishers[agent_id].publish(msg)
