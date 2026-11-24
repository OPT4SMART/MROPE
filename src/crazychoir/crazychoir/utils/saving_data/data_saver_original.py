
import os
import numpy as np
from datetime import date, datetime
import dill

import matplotlib.pyplot as plt 
import tikzplotlib
from rclpy.node import Node
from std_msgs.msg import Empty
from choirbot import Pose
from choirbot.utils.position_getter import pose_subscribe

from crazychoir.filtering import Estimator
from .fire_modeling_for_plot import Grid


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

        self.sigma = 0.0
        self.sigma_old = 0.0
        self.sigma_old_old = 0.0

        self.store_data_timer = self.create_timer(1.0/update_frequency, self.store_data)
        self.get_logger().info('Data Saver started')

        self.grid = Grid(30,30,20,20)
        self.n_plot_iter = 0
        self.temp_max = 91
        self.temp_min = 25

    def store_data(self):
        presence = True
        for i in range(self.n_agents):
            presence &= self.agents_pose[i].position is not None

            
        if presence:
            for i in range(self.n_agents):
                self.agents_history[i].append(self.agents_pose[i].position)
        else:
            return
        

    def print_data(self):
        pos_x = np.zeros(self.n_agents)
        pos_y = np.zeros(self.n_agents)
        rho = np.zeros(self.n_agents)
        theta = np.zeros(self.n_agents)
        target = np.array([0, -1])
        for i in range(self.n_agents):
            pos_x[i] = self.agents_pose[i].position[0]
            pos_y[i] = self.agents_pose[i].position[1]
            pos_relative = self.agents_pose[i].position[:2]-target
            rho[i] = np.linalg.norm(pos_relative)
            theta[i] = np.arctan2(pos_relative[1],pos_relative[0])
            if theta[i] < 0:
                theta[i] += 2*np.pi

        self.pos_barycenter_x = 0
        self.pos_barycenter_y = 0
        self.sigma = 0
        for i in range(self.n_agents):
            self.pos_barycenter_x += pos_x[i]/self.n_agents
            self.pos_barycenter_y += pos_y[i]/self.n_agents
            self.sigma += theta[i]/self.n_agents

        self.sigma = self.sigma % (2*np.pi)

        print('s {:.2f} {:.2f} {:.2f}'.format(self.pos_barycenter_x, self.pos_barycenter_y, self.sigma))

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
        legends = []
        ax = fig.add_subplot()

        self.agents_history_array = {i: np.array(pos_history) for i, pos_history in self.agents_history.items()}

        for i in range(self.n_agents):

            color_i = 'blue'
            marker_i = 'o'

            ax.plot(self.agents_history_array[i][:,0], self.agents_history_array[i][:,1], color=color_i, alpha=0.5)
            ax.scatter(self.agents_history_array[i][-1,0], self.agents_history_array[i][-1,1], facecolors='none', edgecolors='b', s=100, linewidths=1.5)
            ax.text(self.agents_history_array[i][-1,0], self.agents_history_array[i][-1,1], str(i), color='black', fontsize=7, ha='center', va='center')
            

        x_bary = [self.agents_history_array[i][:,0] for i in range(self.n_agents)]
        x_bary = sum(x_bary)/self.n_agents
        y_bary = [self.agents_history_array[i][:,1] for i in range(self.n_agents)]
        y_bary = sum(y_bary)/self.n_agents

        ax.plot(x_bary, y_bary, color='red', alpha=0.5)
        ax.plot(x_bary[-1], y_bary[-1], color='red', marker='*')

        if False:
            target = [0, -1]
            ax.plot(target[0],target[1], color='green', marker='v')

        if False:
            intruders = [
                [ 0.0, 3.5],
                [ 5.0, 0.5],
                [-4.0, 1.0],
                [-2.0,-3.5],
                [ 2.5,-2.5],
                [-5.0,-2.5],
            ]
            
            for i, intruder in enumerate(intruders):
                ax.scatter(intruder[0], intruder[1], facecolors='none', edgecolors='r', s=100, linewidths=1.5)
                ax.text(intruder[0], intruder[1], str(i), color='black', fontsize=7, ha='center', va='center')

        if False:

            x_coords = np.array([[cell.x_coord for cell in row] for row in self.grid.cells])
            y_coords = np.array([[cell.y_coord for cell in row] for row in self.grid.cells])
            temp_values = np.array([[cell.temp for cell in row] for row in self.grid.cells])

            # Plot the grid points
            for fire in self.grid.max_fires_location:
                ax.scatter(fire[1], fire[2], c='red', s=10, marker='x')

            # Create the surface plot
            plt.contourf(x_coords, y_coords, temp_values, cmap='coolwarm', alpha=0.5)
            plt.colorbar()


        if False:
            m = 10
            np.random.seed(5)
            x = np.linspace(-2, 2, 100)
            y = np.linspace(-2, 2, 100)
            x, y = np.meshgrid(x, y)

            # Initialize the z values
            z = np.zeros_like(x)


            # Add m Gaussians with random centers and variances
            for _ in range(m):
                # Generate random center and variance
                x0, y0 = np.random.uniform(-0.8, 0.8, 2)
                sigma = np.random.uniform(0.2, 0.4)

                # Add the Gaussian to z
                z += np.exp(-((x-x0)**2 + (y-y0)**2) / (2*sigma**2))

            # Create the surface plot
            plt.contourf(x, y, z, cmap='viridis', alpha=0.3)
            plt.colorbar()

        ax.set_title(f"XY coord")
        ax.grid()
        ax.set_aspect('equal')

        date = str(datetime.now())[11:].replace(':','').replace('.', '')
        plt.savefig(self.figs_save_path + f'/{date}_xy_coord_N.pdf')
        tikzplotlib.save(self.figs_save_path + f'/{date}_xy_coord_N.tex')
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
            agents_auxiliary_list = []
            agents_events_list = []
            agents_positions_list = []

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

                    path = self.agent_save_path + f'/agent_{i}_auxiliary.pkl'
                    with open(path, 'rb') as inp:
                        auxiliary_i = dill.load(inp)
                        auxiliary_i = auxiliary_i[0]
                        agents_auxiliary_list.append(auxiliary_i)

                    path = self.agent_save_path + f'/agent_{i}_events.pkl'
                    with open(path, 'rb') as inp:
                        events_i = dill.load(inp)
                        events_i = events_i[0]
                        agents_events_list.append(events_i)
                    
                    path = self.agent_save_path + f'/agent_{i}_positions.pkl'
                    with open(path, 'rb') as inp:
                        pos_i = dill.load(inp)
                        pos_i = pos_i[0]
                        agents_positions_list.append(pos_i)

                min_length = min(len(lst) for lst in agents_cost_list)
                agents_cost_list = [cost[:min_length] for cost in agents_cost_list]
                agents_subgradients_list = [subgrad[:min_length] for subgrad in agents_subgradients_list]
                agents_trackers_list = [tracker[:min_length] for tracker in agents_trackers_list]
                agents_aggregative_function_list = [agg_fn[:min_length] for agg_fn in agents_aggregative_function_list]
                agents_auxiliary_list = [agg_fn[:min_length] for agg_fn in agents_auxiliary_list]
                agents_positions_list = [pos[:min_length] for pos in agents_positions_list]
                
                global_cost = np.sum(np.array(agents_cost_list), axis=0)
                gradient = np.sum(agents_subgradients_list, axis = 0)
                norm_gradient = np.linalg.norm(gradient, axis = 1)
                global_agg_fn = np.sum(np.array(agents_aggregative_function_list), axis=0)
                trakers = np.array(agents_trackers_list)
                auxiliary = np.array(agents_auxiliary_list)
                positions = np.array(agents_positions_list)

                dim_sigma = global_agg_fn.shape[1]
                dim_x = gradient.shape[1] - dim_sigma

            except Exception as e:
                print(f"An error occurred: {e}")
                plt.show(block=True)
                return

            fig = plt.figure()
            ax = fig.add_subplot()
            ax.plot(global_cost, color='tab:blue')
            ax.set_yscale('log')
            ax.set_title("Global cost")
            ax.grid()
            plt.savefig(self.figs_save_path + f'/{date}_cost_iter{min_length}.pdf')
            tikzplotlib_fix_ncols(fig)
            tikzplotlib.save(self.figs_save_path + f'/{date}_cost_iter{min_length}.tex')

            fig = plt.figure()
            ax = fig.add_subplot()
            ax.plot(norm_gradient, color='tab:blue')
            ax.set_yscale('log')
            ax.set_title("Norm of the Gradient")
            ax.grid()
            plt.savefig(self.figs_save_path + f'/{date}_gradient_iter{min_length}.pdf')
            tikzplotlib_fix_ncols(fig)
            tikzplotlib.save(self.figs_save_path + f'/{date}_gradient_iter{min_length}.tex')

            # Print trackers error
            fig = plt.figure()
            # Set figure title
            fig.suptitle(f"Trackers error at k={min_length}")
            # First tracker: error wrt \sigma(x)
            for dim in range(dim_sigma):
                ax = fig.add_subplot(1,2*dim_sigma, dim+1)
                for agent in range(self.n_agents):
                    ax.plot(np.abs(trakers[agent][:,dim]-global_agg_fn[:,dim]/self.n_agents))#, color='tab:blue')
                ax.grid()
                ax.set_yscale('log')
                ax.set_title(f"$\sigma_{dim}(x)$")
            plt.savefig(self.figs_save_path + f'/{date}_tracker_error_iter{min_length}.pdf')
            tikzplotlib_fix_ncols(fig)
            tikzplotlib.save(self.figs_save_path + f'/{date}_tracker_error_iter{min_length}.tex')

            # Second tracker: error wrt \nablaf_2
            for dim in range(dim_sigma):
                ax = fig.add_subplot(1,2*dim_sigma, dim_sigma+dim+1)
                for agent in range(self.n_agents):
                    ax.plot(np.abs(trakers[agent][:,dim_sigma+dim]-gradient[:,dim_x+dim]/self.n_agents))#, color='tab:blue')
                ax.grid()
                ax.set_yscale('log')
                ax.set_title(r"$\nabla f2$" + f"$_{dim}$")
            plt.savefig(self.figs_save_path + f'/{date}_tracker_iter{min_length}.pdf')
            tikzplotlib_fix_ncols(fig)
            tikzplotlib.save(self.figs_save_path + f'/{date}_tracker_iter{min_length}.tex')

            # plot auxiliary variables
            fig = plt.figure()
            ax = fig.add_subplot()
            auxiliary_sum = np.sum(auxiliary, axis=0)
            for dim in range(dim_sigma):
                ax.plot(auxiliary_sum[:,dim], label=f"$\sum w_{dim}$")
                ax.plot(auxiliary_sum[:,dim+dim_sigma], label=f"$\sum z_{dim}$")
            ax.legend()
            ax.set_title("Sum of auxiliary variables")
            ax.set_yscale('log')
            ax.grid()
            plt.savefig(self.figs_save_path + f'/{date}_auxiliary_iter{min_length}.pdf')
            tikzplotlib_fix_ncols(fig)
            tikzplotlib.save(self.figs_save_path + f'/{date}_auxiliary_iter{min_length}.tex')

            # Plot Communiation events
            fig = plt.figure()
            ax = fig.add_subplot()
            max_events = max(max(events) for events in agents_events_list)
            for i, events in enumerate(agents_events_list):
                ax.scatter(events, [i]*len(events), label=f'agent_{i}', marker='|', s=100)
                ax.text(max_events + 10, i, f'{len(events)}', color='black', fontsize=10, ha='left', va='center')
            
            ax.legend()
            ax.set_title("Communication events")
            ax.grid()
            plt.savefig(self.figs_save_path + f'/{date}_auxiliary_iter{min_length}.pdf')
            tikzplotlib_fix_ncols(fig)
            tikzplotlib.save(self.figs_save_path + f'/{date}_auxiliary_iter{min_length}.tex')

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


def tikzplotlib_fix_ncols(obj):
    """
    workaround for matplotlib 3.6 renamed legend's _ncol to _ncols, which breaks tikzplotlib
    """
    if hasattr(obj, "_ncols"):
        obj._ncol = obj._ncols
    for child in obj.get_children():
        tikzplotlib_fix_ncols(child)