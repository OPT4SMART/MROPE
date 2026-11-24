
import os
from re import S
import numpy as np
from datetime import date, datetime
import dill

import matplotlib.pyplot as plt 
import tikzplotlib

import dill

# allow Ctrl-C to work despite plotting
import signal
signal.signal(signal.SIGINT, signal.SIG_DFL)


class SavePickle():
    def __init__(self):
        self.n_agents = 6
        path = '/home/lorenzo/NotarGit/Research/git_rsch_2022_ros2_crazyflie/code/crazychoir_ws/src/crazychoir_aggregative/crazychoir_aggregative/aggregative/experiment_220915/pickle'
        date = '/2022-09-15 19:41'
        path = path + date + '/info.pkl'
        with open(path, 'rb') as inp:
            self.agents_history = dill.load(inp)
        
        self.save_path = '/home/lorenzo/NotarGit/Research/git_rsch_2022_ros2_crazyflie/code/crazychoir_ws/src/crazychoir_aggregative/crazychoir_aggregative/aggregative/experiment_220915'

        self.fig_save_path = self.save_path + '/figs/' + date # 'aaaa-mm-dd HH:mm'
        self.csv_save_path = self.save_path + '/csv/' + date
        self.tikz_save_path = self.save_path + '/tikz/' + date

        
    def plot(self):
        make_dir(self.fig_save_path)
        make_dir(self.tikz_save_path)

        self.agents_history_array = {i: np.array(pos_history) for i, pos_history in self.agents_history.items()}
        target = [0.87,-0.7]
        x_lim = [-1.4,1.6]
        y_lim = [-1.4,0.1]

        relevant_time = [63,200,380,525]
        relevant_time_description = ['hover','algo','pass','move']
        relevant_time_colors = ['tab:blue','tab:red','tab:orange','tab:green']
        fig = plt.figure()
        ax = fig.add_subplot()

        for i in range(self.n_agents):

            print(self.agents_history_array[i].shape)

            if i<int(self.n_agents/2.0):
                color_i = 'blue'
                marker_i = 'o'
                marker_init = 'D'
            else:
                color_i = 'red'
                marker_i = '^'
                marker_init = '<'
            
            
            ax.plot(self.agents_history_array[i][:,0], self.agents_history_array[i][:,1], color=color_i)
            ax.plot(self.agents_history_array[i][0,0], self.agents_history_array[i][0,1], color=color_i, marker=marker_init)
            ax.plot(self.agents_history_array[i][-1,0], self.agents_history_array[i][-1,1], color=color_i, marker=marker_i)
            
            legends = []
            marker_time = '*'
            for j,t in enumerate(relevant_time):
                if i == 0:
                    ax.plot(self.agents_history_array[i][t,0], self.agents_history_array[i][t,1], marker=marker_time, markersize=12, color = relevant_time_colors[j], label =relevant_time_description[j])
                else:
                    ax.plot(self.agents_history_array[i][t,0], self.agents_history_array[i][t,1], marker=marker_time, markersize=12, color = relevant_time_colors[j])
        
            ax.legend()

        x_bary = [self.agents_history_array[i][:,1] for i in range(3)]
        x_bary = sum(x_bary)/3.0
        y_bary = [self.agents_history_array[i][:,2] for i in range(3)]
        y_bary = sum(y_bary)/3.0

        ax.plot(x_bary, y_bary, color='blue', ls='--')
        ax.plot(x_bary[-1], y_bary[-1], color='blue', marker='*')
        ax.plot(target[0],target[1], color='green', marker='v')
        ax.set_xlim(x_lim)
        ax.set_ylim(y_lim)
        ax.set_title("XY coord")
        ax.grid()
        ax.set_aspect('equal')
        plt.savefig(self.fig_save_path + '/xy_coord_N.pdf')
        tikzplotlib.save(self.tikz_save_path + '/xy_coord_N.tex')
        plt.show(block=False)

        fig = plt.figure()
        ax = fig.add_subplot()

        legends = []
        for i in range(self.n_agents):
            ax.plot(self.agents_history_array[i][:,0])
            legends.append('x_{}'.format(i))

        ax.legend(legends)
        ax.set_title("x(t) coord")
        ax.grid()
        plt.savefig(self.fig_save_path + '/x_coord_N.pdf')
        tikzplotlib.save(self.tikz_save_path + '/x_coord_N.tex')
        plt.show(block=False)

        fig = plt.figure()
        ax = fig.add_subplot()

        legends = []
        for i in range(self.n_agents):
            ax.plot(self.agents_history_array[i][:,1])
            legends.append('y_{}'.format(i))

        ax.legend(legends)
        ax.set_title("y(t) coord")
        ax.grid()
        plt.savefig(self.fig_save_path + '/y_coord_N.pdf')
        tikzplotlib.save(self.tikz_save_path + '/y_coord_N.tex')
        plt.show(block=False)

        fig = plt.figure()
        ax = fig.add_subplot()

        legends = []
        for i in range(self.n_agents):
            ax.plot(self.agents_history_array[i][:,2])
            legends.append('z_{}'.format(i))

        ax.legend(legends)
        ax.set_title("z(t) coord")
        ax.grid()
        plt.savefig(self.fig_save_path + '/z_coord_N.pdf')
        tikzplotlib.save(self.tikz_save_path + '/z_coord_N.tex')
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


plot = SavePickle()
plot.plot()