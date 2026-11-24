
import os
from time import sleep
import numpy as np
import matplotlib.pyplot as plt 
import tikzplotlib
from mpl_toolkits import mplot3d
from scipy.spatial.transform import Rotation as R
from datetime import date, datetime
from recordclass import recordclass, RecordClass # this class provides "mutable" namedtuples

from rclpy.node import Node
from geometry_msgs.msg import Twist

from std_msgs.msg import Empty
from choirbot import Pose
from choirbot.utils.position_getter import pose_subscribe

from crazychoir_interfaces.msg import FullState


class Cmd(RecordClass):
    thrust: np.ndarray
    rpy_rate: np.ndarray

class Reference(RecordClass):
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    # yaw: np.ndarray

class Plot(Node):
    def __init__(self, update_frequency: float=10.0, pose_handler: str=None, pose_topic: str=None, pose_callback: str = None):
        """
        Args:
            pose_handler (str, optional): Pose handler (see
                :func:`~choirbot.utils.position_getter.pose_subscribe`). Defaults to None.
            pose_topic (str, optional): Topic where pose is published. Defaults to None.
        """
        super().__init__('plotter',
                            allow_undeclared_parameters=True,
                            automatically_declare_parameters_from_overrides=True)
        
        
        # get parameters
        self.agent_id = self.get_parameter('agent_id').value
        self.save_path = self.get_parameter('save_path').value
        # '/home/opt4smart/Desktop/Pichierri/crazychoir_ws/src/crazychoir_examples/crazychoir_examples/polynomial'

        # initialize pose subscription
        self.current_pose = Pose(None, None, None, None)
        self.subscription = pose_subscribe(pose_handler, pose_topic, self, self.current_pose, pose_callback)
        self.plot_subscription = self.create_subscription(Empty, '/plot', self.plot, 10)
        self.save_csv_subscription = self.create_subscription(Empty, '/csv', self.save_csv, 10)


        self.fig_save_path = self.save_path + '/figs/' + str(datetime.now())[:-10] # 'aaaa-mm-dd HH:mm'
        self.csv_save_path = self.save_path + '/csv/' + str(datetime.now())[:-10]
        self.tikz_save_path = self.save_path + '/tikz/' + str(datetime.now())[:-10]

        self.current_cmdvel = Cmd(None, None)
        self.current_reference = Reference(None, None, None)

        self.create_subscription(FullState, 'fullstate', self.references_callback, 1)
        self.create_subscription(Twist, 'cmd_vel', self.cmdvel_callback, 1)

        self.cmdvel = {
            "time"          : [],
            "thrust"        : [],
            "rpy_rate"      : [],
        }

        self.pose = {
            "time"          : [],
            "position"      : [],
            "orientation"   : [],
            "rpy"           : [],
            "velocity"      : [],
            "angular"       : [],
        }

        self.reference = {
            "time"          : [],
            "position"      : [],
            "orientation"   : [],
            "velocity"      : [],
            "angular"       : [],
            "acceleration"  : [],
        }

        self.timer = self.create_timer(1.0/update_frequency, self.store_data)
        self.get_logger().info('Plotter {} started'.format(self.agent_id))

    def cmdvel_callback(self, msg):
        self.current_cmdvel.thrust = np.array([msg.linear.x])
        self.current_cmdvel.rpy_rate = np.array([msg.angular.x, msg.angular.y, msg.angular.z])

    def references_callback(self, msg):
        self.current_reference.position = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
        self.current_reference.velocity = np.array([msg.vel.linear.x, msg.vel.linear.y, msg.vel.linear.z])
        self.current_reference.acceleration = np.array([msg.acc.linear.x, msg.acc.linear.y, msg.acc.linear.z])

    def store_data(self):
        if self.current_pose.position is not None and self.current_pose.orientation is not None and self.current_pose.velocity is not None and self.current_pose.angular is not None:
            self.pose["time"].append(self.get_time())
            self.pose["position"].append(self.current_pose.position)
            self.pose["orientation"].append(self.current_pose.orientation)
            self.pose["rpy"].append(R.from_quat(self.current_pose.orientation).as_euler('xyz'))
            self.pose["velocity"].append(self.current_pose.velocity)
            self.pose["angular"].append(self.current_pose.angular)

        if self.current_cmdvel.thrust is not None:
            self.cmdvel["time"].append(self.get_time())
            self.cmdvel["thrust"].append(self.current_cmdvel.thrust)
            self.cmdvel["rpy_rate"].append(self.current_cmdvel.rpy_rate)

        if self.current_reference.position is not None:
            self.reference["time"].append(self.get_time())
            self.reference["position"].append(self.current_reference.position)
            self.reference["velocity"].append(self.current_reference.velocity)
            self.reference["acceleration"].append(self.current_reference.acceleration)

    def get_time(self):
        sec = self.get_clock().now().to_msg().sec
        nsec = self.get_clock().now().to_msg().nanosec/1e9
        return sec + nsec

    def save_starting_time(self):
        self.starting_time = self.get_time()

    def save_csv(self,_):
        make_dir(self.csv_save_path)
        reference = np.stack((
                            np.array(self.reference["time"]) - self.starting_time, 
                            np.array(self.reference["position"])[:,0], 
                            np.array(self.reference["position"])[:,1], 
                            np.array(self.reference["position"])[:,2], 
                            np.array(self.reference["velocity"])[:,0], 
                            np.array(self.reference["velocity"])[:,1], 
                            np.array(self.reference["velocity"])[:,2], 
                            np.array(self.reference["acceleration"])[:,0],
                            np.array(self.reference["acceleration"])[:,1],
                            np.array(self.reference["acceleration"])[:,2],
                            ), axis = 1)
        pose = np.stack((
                            np.array(self.pose["time"]) - self.starting_time, 
                            np.array(self.pose["position"])[:,0], 
                            np.array(self.pose["position"])[:,1], 
                            np.array(self.pose["position"])[:,2], 
                            np.array(self.pose["velocity"])[:,0], 
                            np.array(self.pose["velocity"])[:,1], 
                            np.array(self.pose["velocity"])[:,2], 
                            np.array(self.pose["rpy"])[:,0],
                            np.array(self.pose["rpy"])[:,1],
                            np.array(self.pose["rpy"])[:,2],
                            np.array(self.pose["angular"])[:,0],
                            np.array(self.pose["angular"])[:,1],
                            np.array(self.pose["angular"])[:,2],                            
                            ), axis = 1)
        np.savetxt(self.csv_save_path + "/cf{}_reference.csv".format(self.agent_id), reference, fmt='%f', delimiter=',')
        np.savetxt(self.csv_save_path + "/cf{}_pose.csv".format(self.agent_id), pose, fmt='%f', delimiter=',')


    def plot(self,_):

        make_dir(self.fig_save_path)

        time_ref = np.array(self.reference["time"]) - self.starting_time
        tmin_ref = min(time_ref)
        tmax_ref = max(time_ref)

        position_ref = np.array(self.reference["position"])
        velocity_ref = np.array(self.reference["velocity"])
        acceleration_ref = np.array(self.reference["acceleration"])

        time_pose = np.array(self.pose["time"]) - self.starting_time
        tmin_pose = min(time_pose)
        tmax_pose = max(time_pose)

        position_pose = np.array(self.pose["position"])
        rpy_pose = np.array(self.pose["rpy"])
        velocity_pose = np.array(self.pose["velocity"])
        angular_pose = np.array(self.pose["angular"])

        time_cmdvel = np.array(self.cmdvel["time"]) - self.starting_time
        tmin_cmdvel = min(time_cmdvel)
        tmax_cmdvel = max(time_cmdvel)
        cmdvel_rpy = np.array(self.cmdvel["rpy_rate"])


        ##################################
        # 3D
        ##################################


        ##################################
        # RPY CMDVEL
        ##################################


        ##################################
        # RPY
        ##################################

        
        ##################################
        # RPY_rate
        ##################################


        ##################################
        # XY
        ##################################

        fig = plt.figure()
        legends = []
        ax = fig.add_subplot()

        ax.plot(position_pose[:,0], position_pose[:,1], color='blue')
        legends.append("$pos_{pose}$")
        ax.plot(position_ref[:,0], position_ref[:,1], color='red',ls='--')
        legends.append("$pos_{ref}$")
  
        ax.legend(legends)

        ax.set_title("XY coord {}".format(self.agent_id))
        ax.grid()
        plt.savefig(self.fig_save_path + '/xy_coord_{}.pdf'.format(self.agent_id))
        tikzplotlib.save(self.tikz_save_path + '/xy_coord_{}.tex'.format(self.agent_id))
        plt.show(block=True)


        ##################################
        # X
        ##################################

    
        ##################################
        # Y
        ##################################


        ##################################
        # Z
        ##################################


        ##################

        ##################################
        # FOURIER Z
        ###################################


        ##################################
        # ERR
        ##################################
        if False: # True,False
            err = {
                "time"      : [],
                "position"  : [],
                "position_norm"  : [],
                "velocity"  : [],
            }
            
            for i, t in enumerate(self.reference["time"]):
                if i == 0:
                    j = next(i for i, tp in enumerate(self.pose["time"]) if np.isclose(tp, t, 1e-11))
                else:
                    j +=1
                err["time"].append(t)
                err["position"].append(np.array(self.pose["position"][j]) - np.array(self.reference["position"][i]))
                err["position_norm"].append(np.linalg.norm(np.array(self.pose["position"][j]) - np.array(self.reference["position"][i])))

            time_err = np.array(err["time"]) - self.starting_time
            position_err = np.array(err["position"])
            position_norm_err = np.array(err["position_norm"])

            fig = plt.figure()
            legends = []
            ax = fig.add_subplot()

            ax.plot(time_err, abs(position_err[:,0]))
            legends.append("$err_{px}$")
            ax.plot(time_err, abs(position_err[:,1]))
            legends.append("$err_{py}$")        
            ax.plot(time_err, abs(position_err[:,2]))
            legends.append("$err_{pz}$")
            ax.legend(legends)

            tmin = min(tmin_pose,tmin_ref)
            tmax = max(tmax_pose,tmax_ref)
            ax.set_xlim(tmin, tmax)
            ax.set_yscale('log')
            ax.set_title("error")
            ax.grid()
            
            plt.savefig(self.fig_save_path + '/pos_error_{}.pdf'.format(self.agent_id))

            plt.show(block=True)


def make_dir(path):

    try:
        os.mkdir(path)
    except FileExistsError:
        print('Folder "{}" already exists'.format(path))
        pass
    except FileNotFoundError:
        print('Parent folder of "{}" does not exist.'.format(path))
        os.makedirs(path)
        print('Folder "{}" created.'.format(path))
