
import os
import numpy as np
from datetime import date, datetime
import dill

import matplotlib.pyplot as plt 
import tikzplotlib
from recordclass import recordclass, RecordClass # this class provides "mutable" namedtuples
from rclpy.node import Node
from std_msgs.msg import Empty
from choirbot import Pose
from choirbot.utils.position_getter import pose_subscribe


class Reference(RecordClass):
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray

class DataSaver(Node):
    def __init__(self, update_frequency: float=10.0, pose_handler: str=None, pose_topic: str=None, pose_callback: str = None):
        """
        Args:
            pose_handler (str, optional): Pose handler (see
                :func:`~choirbot.utils.position_getter.pose_subscribe`). Defaults to None.
            pose_topic (str, optional): Topic where pose is published. Defaults to None.
        """
        super().__init__('data_saver',
                            allow_undeclared_parameters=True,
                            automatically_declare_parameters_from_overrides=True)
        
        
        # get parameters
        self.n_agents = self.get_parameter('n_agents').value
        self.save_path = self.get_parameter('save_path').value

        # initialize pose subscription
        self.subscriptions_pose_list = {}
        self.subscriptions_ref_list = {}
        self.agents_pose = {i:Pose(None, None,None, None) for i in range(self.n_agents)}

        for i in range(self.n_agents):
            handler = 'pubsub'
            topic = '/agent_{}/odom'.format(i)
            self.subscriptions_pose_list[i] = pose_subscribe(handler, topic, self, self.agents_pose[i])

        self.plot_subscription = self.create_subscription(Empty, '/plot', self.plot, 10)
        self.save_pickle_subscription = self.create_subscription(Empty, '/save', self.save_data, 10)

        self.data_save_path = self.save_path + '/data/' + str(datetime.now())[:-10].replace(':','').replace('.', '').replace(' ','_')
        self.figs_save_path = self.save_path + '/figs/' + str(datetime.now())[:-10].replace(':','').replace('.', '').replace(' ','_') # 'aaaa-mm-dd HH:mm'

        self.agents_history = {i: [] for i in range(self.n_agents)}

        self.store_data_timer = self.create_timer(1.0/update_frequency, self.store_data)
        self.get_logger().info('Data Saver started')
  
    def store_data(self):
        presence = True
        for i in range(self.n_agents):
            presence &= self.agents_pose[i].position is not None

        if presence:
            for i in range(self.n_agents):
                self.agents_history[i].append(self.agents_pose[i].position)
        else:
            return
        
        self.print_data()


    def print_data(self):
        barycenter = np.zeros(2)
        for i in range(self.n_agents):
            barycenter += self.agents_pose[i].position[:2]/self.n_agents 
        print(f'sigma = {barycenter[0]:.2f} {barycenter[1]:.2f}')


    def save_data(self,_):
        self.get_logger().info('Pickling starts...')
        make_dir(self.data_save_path)

        with open(self.data_save_path + '/info.pkl', 'wb') as output:
            dill.dump(self.agents_history, output, dill.HIGHEST_PROTOCOL)

        self.get_logger().info('Data saved')
        
    def plot(self, _):
        self.get_logger().info('Plotting starts...')
        make_dir(self.figs_save_path)

        fig = plt.figure()
        ax = fig.add_subplot()

        self.agents_history_array = {i: np.array(pos_history) for i, pos_history in self.agents_history.items()}

        # plot barycenter
        barycenter_traj = np.zeros(self.agents_history_array[0].shape)
        
        for i in range(self.n_agents):
            barycenter_traj += self.agents_history_array[i]/self.n_agents
            ax.plot(self.agents_history_array[i][:,0], self.agents_history_array[i][:,1], color='tab:blue', alpha=0.7)
            ax.scatter(self.agents_history_array[i][-1,0], self.agents_history_array[i][-1,1], facecolors='none', edgecolors='tab:blue', s=100, linewidths=1.5)
            ax.text(self.agents_history_array[i][-1,0], self.agents_history_array[i][-1,1], str(i), color='black', fontsize=7, ha='center', va='center')
        
        ax.plot(barycenter_traj[:,0], barycenter_traj[:,1], color='tab:blue', alpha=0.7, linestyle='--')
        ax.scatter(barycenter_traj[-1,0], barycenter_traj[-1,1], facecolors='none', edgecolors='tab:blue', s=100, linewidths=2.0, linestyle='--')
        ax.text(barycenter_traj[-1,0], barycenter_traj[-1,1], r'$\sigma$', color='black', fontsize=7, ha='center', va='center')

        ax.set_title(f"XY coord")
        ax.grid()
        ax.set_aspect('equal')

        date = str(datetime.now())[11:].replace(':','').replace('.', '')
        plt.savefig(self.figs_save_path + f'/{date}_xy_coord_N.pdf')
        with open(self.figs_save_path + f'/{date}_info.pkl', 'wb') as output:
            dill.dump([self.agents_history], output, dill.HIGHEST_PROTOCOL)

        # Check if data folder is not empty:

        # Get the list of subdirectories
        try:
            subdirectories = [d for d in os.listdir(self.save_path + '/data/') if os.path.isdir(os.path.join(self.save_path + '/data/', d))]
            subdirectories.sort()
            self.agent_save_path = self.save_path + '/data/' + subdirectories[-1]
        except Exception as e:
            print(f"An error occurred: {e}")  
            plt.show(block=True)
            return
        
        if os.listdir(self.agent_save_path):
            agents_cost_list = []
            agents_subgradients_list = []
            agents_aggregative_function_list = []
            agents_trackers_list = []

            try:
                for i in range(self.n_agents):
                    path = self.agent_save_path + f'/agent_{i}_costs.pkl'
                    with open(path, 'rb') as inp:
                        costs_i = dill.load(inp)
                        costs_i = costs_i[0]
                        agents_cost_list.append(costs_i)

                    path = self.agent_save_path + f'/agent_{i}_subgradients.pkl'
                    with open(path, 'rb') as inp:
                        subgradients_i = dill.load(inp)
                        subgradients_i = subgradients_i[0]
                        agents_subgradients_list.append(subgradients_i)

                    path = self.agent_save_path + f'/agent_{i}_agg_fn.pkl'
                    with open(path, 'rb') as inp:
                        aggregative_function_i = dill.load(inp)
                        aggregative_function_i = aggregative_function_i[0]
                        agents_aggregative_function_list.append(aggregative_function_i)

                    path = self.agent_save_path + f'/agent_{i}_trackers.pkl'
                    with open(path, 'rb') as inp:
                        trackers_i = dill.load(inp)
                        trackers_i = trackers_i[0]
                        agents_trackers_list.append(trackers_i)

            except FileNotFoundError:
                print(f'File {path} not found')
                plt.show(block=True)
                return

            
            # Adjust array size and define useful var
            min_length = min(len(lst) for lst in agents_cost_list)
            agents_cost_list = [cost[:min_length] for cost in agents_cost_list]
            agents_subgradients_list = [subgrad[:min_length] for subgrad in agents_subgradients_list]
            agents_trackers_list = [tracker[:min_length] for tracker in agents_trackers_list]
            agents_aggregative_function_list = [agg_fn[:min_length] for agg_fn in agents_aggregative_function_list]
            
            global_cost = np.sum(np.array(agents_cost_list), axis=0)
            gradient = np.sum(agents_subgradients_list, axis = 0)
            norm_gradient = np.linalg.norm(gradient, axis = 1)
            global_agg_fn = np.sum(np.array(agents_aggregative_function_list), axis=0)
            trakers = np.array(agents_trackers_list)

            dim_sigma = global_agg_fn.shape[1]
            dim_x = gradient.shape[1] - dim_sigma

            fig = plt.figure()
            ax = fig.add_subplot()
            ax.plot(global_cost, color='tab:blue')
            ax.set_yscale('log')
            ax.set_title("Global cost")
            ax.grid()
            plt.savefig(self.figs_save_path + f'/{date}_cost_iter{min_length}.pdf')
            tikzplotlib.save(self.figs_save_path + f'/{date}_cost_iter{min_length}.tex')


            fig = plt.figure()
            ax = fig.add_subplot()
            ax.plot(norm_gradient, color='tab:blue')
            ax.set_yscale('log')
            ax.set_title("Norm of the Gradient")
            ax.grid()
            plt.savefig(self.figs_save_path + f'/{date}_gradient_iter{min_length}.pdf')
            tikzplotlib.save(self.figs_save_path + f'/{date}_gradient_iter{min_length}.tex')

            # Print trackers error
            fig = plt.figure()
            # SEt figure title
            fig.suptitle(f"Trackers error at k={min_length}")
            # First tracker: error wrt \sigma(x)
            for dim in range(dim_sigma):
                ax = fig.add_subplot(1,2*dim_sigma, dim+1)
                for agent in range(self.n_agents):
                    ax.plot(np.abs(trakers[agent][:,dim]-global_agg_fn[:,dim]/self.n_agents))#, color='tab:blue')
                ax.grid()
                ax.set_yscale('log')
                ax.set_title(f"$\sigma_{dim}(x)$")

            # Second tracker: error wrt \nablaf_2
            for dim in range(dim_sigma):
                ax = fig.add_subplot(1,2*dim_sigma, dim_sigma+dim+1)
                for agent in range(self.n_agents):
                    ax.plot(np.abs(trakers[agent][:,dim_sigma+dim]-gradient[:,dim_x+dim]/self.n_agents))#, color='tab:blue')
                ax.grid()
                ax.set_yscale('log')
                ax.set_title(r"$\nabla f2$" + f"$_{dim}$")
            plt.savefig(self.figs_save_path + f'/{date}_tracker_iter{min_length}.pdf')
            tikzplotlib.save(self.figs_save_path + f'/{date}_tracker_iter{min_length}.tex')

        else:
            print("Data folder is empty")

        plt.show(block=True)

def make_dir(path):
    try:
        os.mkdir(path)
    except FileExistsError:
        print('Folder "{}" already exists'.format(path))
    except FileNotFoundError:
        print('Parent folder of "{}" does not exist.'.format(path))
        os.makedirs(path)
        print('Folder "{}" created.'.format(path))
