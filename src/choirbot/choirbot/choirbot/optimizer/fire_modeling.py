import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
from tqdm import tqdm 

import random

seed = 4

random.seed(seed)

np.random.seed(seed)

class Cell:
    def __init__(self, x, y, x_coord, y_coord, wind_effect=0, fuel=0, temp = 20):
        self.x = x
        self.y = y
        self.x_coord = x_coord
        self.y_coord = y_coord
        self.wind_effect = wind_effect
        self.fuel = fuel
        self.temp = temp

class Grid:
    def __init__(self, x_cells, y_cells, x_dim, y_dim, 
                 wind_direction = np.pi/2, 
                 wind_intensity= 1, 
                 dt_temp = 0.008, 
                 delta_fuel=0.99, 
                 c_amb=0.25, 
                 gamma_neigh=10, 
                 gamma_fuel=100):
        
        self.width = x_cells    # number of cells in x
        self.height = y_cells   # number of cells in y
        self.x_lenght = x_dim   # dimension of the grid in x [meters]
        self.y_lenght = y_dim   # dimension of the grid in y [meters]
        self.t_amb = 25
        self.dt_temp = dt_temp
        self.wind = Wind(wind_direction, wind_intensity)
        self.delta_fuel = delta_fuel    # fuel dynamics update constant
        self.c_amb = c_amb              # ambient dissipation constant
        self.gamma_fuel = gamma_fuel    # fuel consumption weight
        self.gamma_neigh = gamma_neigh  # neighbors transfer effect weight


        # Define the main fire locations
        self.fires_grid_location = [ 
                                [10, 13],
                                [8, 5],
                                [9, 20],
                                [13, 14],
                                [21, 16],
                                ]
        n_fires = len(self.fires_grid_location)


        # define fire location in the space
        self.fires_location = [ [self.fires_grid_location[fire][0]/self.width*self.x_lenght-0.5*self.x_lenght + 0.5*self.x_lenght/self.width,   
                                self.fires_grid_location[fire][1]/self.height*self.y_lenght - 0.5*self.y_lenght + 0.5*self.y_lenght/self.height]
                                for fire in range(len(self.fires_grid_location))]


        # Define the gaussian parameters to compute the initial temperature of the cells
        n_gaussians = 7
        x_radius = 3
        y_radius = 2
        sigma_min, sigma_max = 0.8, 0.9
        x0    = [random.uniform(-x_radius, x_radius) + self.fires_grid_location[fire][0] for _ in range(n_gaussians) for fire in range(n_fires)]
        y0    = [random.uniform(-y_radius, y_radius) + self.fires_grid_location[fire][1] for _ in range(n_gaussians) for fire in range(n_fires)]
        sigma = [random.uniform(sigma_min, sigma_max) for _ in range(n_gaussians) for fire in range(n_fires)]
        temp_min = self.t_amb
        temp_mean = temp_min + 20

        # Create the grid of cells
        self.cells = np.array([[
            Cell(x,                                                 # cell number in x
                 y,                                                 # cell number in y
                 x/self.width*self.x_lenght-0.5*self.x_lenght + 0.5*self.x_lenght/self.width, # cell coordinate in x
                 y/self.height*self.y_lenght - 0.5*self.y_lenght + 0.5*self.y_lenght/self.height,   # cell coordinate in x
                 0, 
                 np.random.random()*10, 
                 temp_min+temp_mean*sum(np.exp(-((x-x0[i])**2 + (y-y0[i])**2) / (2*sigma[i]**2)) for i in range(len(x0)))) 
                 for y in range(self.height)] for x in range(self.width)
            ])
        
        # Compute the maximum temperature of the cells

        # First, collect the temperature of the neighbors of each fire
        fires_neigh = [[] for _ in range(n_fires)]
        neigh_radius = 2
        for fire in range(n_fires):
            for row in range(-neigh_radius,neigh_radius):
                for col in range(-neigh_radius,neigh_radius):
                    fires_neigh[fire].append(
                        [
                         self.cells[self.fires_grid_location[fire][0]+row, self.fires_grid_location[fire][1]+col].temp,
                         self.cells[self.fires_grid_location[fire][0]+row, self.fires_grid_location[fire][1]+col].x_coord,
                         self.cells[self.fires_grid_location[fire][0]+row, self.fires_grid_location[fire][1]+col].y_coord,
                         ]
                    )
            
        # Second, find the maximum peaks of temperature in each fire
        self.max_fires_location = []
        for fire in range(n_fires):
            self.max_fires_location.append(max(fires_neigh[fire], key=lambda x: x[0]))
        

    def fuel_dynamics_update(self):
        for row in self.cells:
            for cell in row:
                cell.fuel *= self.delta_fuel  # Update the fuel of each cell

    def ds_matrix(self, n):
        # Generate a random matrix
        matrix = np.random.rand(n, n)

        # Normalize the rows
        row_sums = matrix.sum(axis=1)
        matrix = matrix / row_sums[:, np.newaxis]

        # Normalize the columns
        col_sums = matrix.sum(axis=0)
        matrix = matrix / col_sums[np.newaxis, :]

        return matrix

    def temp_dynamics_update(self):
        for row in self.cells:
            for cell in row:
                cell_x, cell_y, cell_temp = cell.x, cell.y, cell.temp
                min_x, max_x = max(0, cell_x-1), min(cell_x+2, self.width)
                min_y, max_y = max(0, cell_y-1), min(cell_y+2, self.height)
                

                ds_matrix = self.ds_matrix(self.height)

                neigh_transfer = sum(ds_matrix[dx, dy] * (self.cells[dx, dy].temp - cell_temp)
                                    for dx in range(min_x, max_x) for dy in range(min_y, max_y) 
                                    if not (dx == cell_x and dy == cell_y))

                # wind_contribution = sum(self.cells[dx, dy].wind_effect * (self.cells[dx, dy].temp - cell_temp)

                # T_dot = environment heat transfer + fuel consumption + wind transfer
                T_dot = - self.c_amb * (cell_temp - self.t_amb) \
                        - self.gamma_fuel * (self.delta_fuel - 1) * cell.fuel \
                        + self.gamma_neigh * neigh_transfer \
                        # + 0.0 * wind_contribution 

                cell.temp = cell_temp + self.dt_temp * T_dot

class Wind:
    def __init__(self, direction, intensity):
        self.direction = direction
        self.intensity = intensity

    def apply_to_grid(self, grid, current_cell):
        for cell in np.nditer(grid.cells, flags=['refs_ok']):
            dx = cell.item().x - current_cell.x
            dy = cell.item().y - current_cell.y
            distance = np.linalg.norm([dx, dy])
            angle = np.arctan2(dy, dx)
            cell.item().wind_effect = self.intensity if distance == 0 else self.intensity * (-np.cos((self.direction-angle))+1) / 2 / (distance)

    def apply_to_neigh(self, grid, current_cell):
        current_cell_x, current_cell_y = current_cell.x, current_cell.y
        min_x, max_x = max(0, current_cell_x-1), min(current_cell_x+2, grid.width)
        min_y, max_y = max(0, current_cell_y-1), min(current_cell_y+2, grid.height)
        
        for dx in range(min_x, max_x):
            for dy in range(min_y, max_y):
                if dx == current_cell_x and dy == current_cell_y:
                    continue
                cell = grid.cells[dx, dy]
                dx, dy = cell.x - current_cell_x, cell.y - current_cell_y
                distance = np.hypot(dx, dy)
                if distance == 0:
                    cell.wind_effect = self.intensity
                else:
                    angle = np.arctan2(dy, dx)
                    cell.wind_effect = self.intensity * abs(np.cos(self.direction-angle)) / 2 / distance
def main():
    grid = Grid(30,30,20,20)

    plot_animation = False
    plot_transition = True
    plot_point_of_interest = True
    plot_target = True


    if plot_transition:
        
        iter_to_sample = [0, 1]

        max_iters = [iter_to_sample[i] - iter_to_sample[i-1] for i in range(1, len(iter_to_sample))]

        print(max_iters)

        for plot_iter in range(len(max_iters)):
            fig = plt.figure(plot_iter)
            legends = []
            ax = fig.add_subplot()
            x_coords = np.array([[cell.x_coord for cell in row] for row in grid.cells])
            y_coords = np.array([[cell.y_coord for cell in row] for row in grid.cells])
            temp_values = np.array([[cell.temp for cell in row] for row in grid.cells])

            for iter in tqdm(range(max_iters[plot_iter])):
                grid.fuel_dynamics_update()
                grid.temp_dynamics_update()

            # Print main fire locations
            for fire in grid.max_fires_location:
                plt.scatter(fire[1], fire[2], marker='^', color='red')
                legends.append('Fire')
            
            print(grid.max_fires_location)

            # Create the surface plot
            plt.contourf(x_coords, y_coords, temp_values, cmap='coolwarm', alpha=0.5, vmin=min(temp_values.flatten()), vmax=max(temp_values.flatten()))
            plt.colorbar()
        
            ax.set_title(f"XY coord k={iter_to_sample[plot_iter+1]}")
            ax.grid()
            ax.set_aspect('equal')

            print('min: ',min(temp_values.flatten()))
            print('max: ',max(temp_values.flatten()))

        if plot_point_of_interest:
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
        if plot_target:
            target = [0, -1]
            ax.plot(target[0],target[1], color='green', marker='v')

        plt.show(block=True)

    if plot_animation:
        # Dynamics
        max_iters = iter_to_sample[-1]
        fuel_values = []
        temp_values = []
        fuel_values_overall = []
        temp_values_overall = []
        temp_values_max = []

        for k in tqdm(range(max_iters)):

            grid.fuel_dynamics_update()

            if k%(max_iters//10) and k < max_iters//2:
                for row in grid.cells:
                    for cell in row:
                        if np.random.random() < 0.001:
                            cell.temp += 0

            grid.temp_dynamics_update()
            fuel_values.append(np.array([[cell.fuel for cell in row] for row in grid.cells]))
            temp_values.append(np.array([[cell.temp for cell in row] for row in grid.cells]))
            # sum all temp values
            fuel_values_overall.append(sum(cell.item().fuel for cell in np.nditer(grid.cells, flags=['refs_ok']))/(grid.width*grid.height))
            temp_values_overall.append(sum(cell.item().temp for cell in np.nditer(grid.cells, flags=['refs_ok']))/(grid.width*grid.height))
            temp_values_max.append(max(cell.item().temp for cell in np.nditer(grid.cells, flags=['refs_ok'])))

        # Create the fuel animation
        fig_fuel, ax1_fuel = plt.subplots()
        fuel = ax1_fuel.imshow(fuel_values[0], cmap='hot', origin='lower')

        def update_fuel_animation(i):
            fuel.set_array(fuel_values[i])
            ax1_fuel.set_title(f'Fuel Dynamics at iteration {i}')
            return fuel,

        animation_fuel = animation.FuncAnimation(fig_fuel, update_fuel_animation, frames=max_iters, interval=50, blit=True)
        plt.show()

        # Create the temp animation
        fig_temp, ax1_temp = plt.subplots()
        # Plot the wind vector
        wind_x = grid.wind.intensity * np.cos(grid.wind.direction)
        wind_y = grid.wind.intensity * np.sin(grid.wind.direction)
        ax1_temp.quiver(grid.width//2,grid.height//2, wind_x, wind_y, angles='xy', scale_units='xy', scale=10, color='c')
        # plot temp_values
        ax1_temp.set_title(f'Temp Dynamics')
        img_temp = ax1_temp.imshow(temp_values[0], cmap='hot', origin='lower')

        def update_temp_animation(i):
            img_temp.set_array(temp_values[i])
            return img_temp,

        animation_temp = animation.FuncAnimation(fig_temp, update_temp_animation, frames=max_iters, interval=50, blit=True)
        plt.show()

        fig_temp_overall, ax1_temp_overall = plt.subplots()
        color = 'tab:red'
        ax1_temp_overall.set_xlabel('Time (s)')
        ax1_temp_overall.set_ylabel('Mean Temperature [°C]', color=color)
        ax1_temp_overall.plot(temp_values_overall, color=color)
        ax1_temp_overall.tick_params(axis='y', labelcolor=color)

        ax2_fuel = ax1_temp_overall.twinx()  # instantiate a second axes that shares the same x-axis
        color = 'tab:blue'
        ax2_fuel.set_ylabel('Mean Fuel', color=color)  # we already handled the x-label with ax1
        ax2_fuel.plot(fuel_values_overall, color=color)
        ax2_fuel.tick_params(axis='y', labelcolor=color)

        ax3_temp = ax1_temp_overall.twinx()  # instantiate a second axes that shares the same x-axis
        color = 'tab:green'
        ax3_temp.set_ylabel('Temp Max', color=color)  # we already handled the x-label with ax1
        ax3_temp.plot(temp_values_max, color=color)
        ax3_temp.tick_params(axis='y', labelcolor=color)


        fig_temp_overall.tight_layout()  # otherwise the right y-label is slightly clipped
        plt.show()


if __name__ == "__main__":
    main()