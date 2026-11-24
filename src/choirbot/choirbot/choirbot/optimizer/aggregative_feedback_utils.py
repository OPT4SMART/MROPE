import numpy as np
from typing import Union, Callable
import warnings

from disropt.agents import Agent
from disropt.algorithms import Algorithm
from disropt.functions import AbstractFunction
from disropt.problems import Problem
from scipy.integrate import odeint, solve_ivp
from copy import deepcopy
import time


class AggregativeFeedbackProblem(Problem):
    """
    TODO
    """

    aggregative_function = None
    steady_state_map     = None
    dynamics             = None

    def __new__(cls, *args, **kwargs):
        instance = object.__new__(cls)
        return instance

    def __init__(self,
                 objective_function: AbstractFunction = None, 
                 aggregative_function: AbstractFunction = None,
                 steady_state_map: AbstractFunction = None, 
                 dynamics: Callable = None, 
                 **kwargs):
        super().__init__(objective_function=objective_function, **kwargs)
        if aggregative_function is not None:
            self.set_aggregative_function(aggregative_function)
        if dynamics is not None:
            self.set_dynamics(dynamics)
        if steady_state_map is not None:
            self.set_steady_state_map(steady_state_map)

    def set_aggregative_function(self, fn: AbstractFunction):
        """Set the aggregative function

        Args:
            fn: aggregative function

        Raises:
            TypeError: input must be a AbstractFunction 
        """
        if not isinstance(fn, AbstractFunction):
            raise TypeError("aggregative function must be a AbstractFunction")
        self.aggregative_function = fn

    def set_dynamics(self,fn: Callable):
        """Set the dynamics

        Args:
            fn: dynamics

        # Raises:
        #     TypeError: input must be a Callable 
        # """
        if not isinstance(fn, Callable):
            raise TypeError("dynamics must be a Callable")
        self.dynamics = fn

    def set_steady_state_map(self,fn):
        """Set the steady state map

        Args:
            fn: steady state maps

        Raises:
            TypeError: input must be a AbstractFunction 
        """
        if not isinstance(fn, AbstractFunction):
            raise TypeError("steady state map function must be a AbstractFunction")
        self.steady_state_map = fn


class AggregativeTrackingFeedback(Algorithm):
    """Aggregative Tracking Feedback with periodic inter-agents communication [...]_ 

    dot{x}_i = p_i(x_i,u_u)
	dot{u}_i = - alpha_1nabla h_i(u_i) (nabla_1 f_i(x_i,w_i+phi_i(x_i))+nablaphi_i(x_i) (z_i+nabla_2f_i(x_i,w_i+phi_i(x_i)))
	dot{w}_i = - frac{alpha_1}{alpha_2}sum_{j in NN_i}a_{ij}(w_i - w_j)-frac{alpha_1}{alpha_2}sum_{j in NN_i}a_{ij}(phi_i(x_i) - phi_j(x_j))
	dot{z}_i = - frac{alpha_1}{alpha_2}sum_{j in NN_i}a_{ij}(z_i - z_j)-frac{alpha_1}{alpha_2}sum_{j in NN_i}a_{ij}nabla_{2}f_i(x_i,w_i+ phi_i(x_i))+frac{alpha_1}{alpha_2}sum_{jinNN_i}a_{ij} nabla_{2}f_j(x_j,w_j+ phi_j(x_j))

    Args:
        agent (Agent): agent to execute the algorithm
        initial_condition (numpy.ndarray): initial condition for :math:`x_i`
        enable_log (bool): True for enabling log

    Attributes:
        agent (Agent): agent to execute the algorithm
        x0 (numpy.ndarray): initial condition
        x (numpy.ndarray): current value of the local state
        u (numpy.ndarray): current value of the local input
        w (numpy.ndarray): current value of the local aggregative auxiliary variable
        z (numpy.ndarray): current value of the local gradient auxiliary variable
        grad (numpy.ndarray): current value of the local gradient
        shape (tuple): shape of the variable
        x_neigh (dict): dictionary containing the local solution estimate of the (in-)neighbors
        w_neigh (dict): dictionary containing the local aggregative auxiliary variable of the (in-)neighbors
        z_neigh (dict): dictionary containing the local gradient auxiliary variable of the (in-)neighbors
        agg_neigh (dict): dictionary containing the local aggregative contribution of the (in-)neighbors
        grad_neigh (dict): dictionary containing the local gradient of the (in-)neighbors with respect to the aggregative variable
        enable_log (bool): True for enabling log
    """

    def __init__(self, agent: Agent, agent_dim: int, sigma_dim: int, initial_condition: np.ndarray, initial_input: np.ndarray, enable_log: bool = False):
        super(AggregativeTrackingFeedback, self).__init__(agent, enable_log)

        self.d = agent_dim
        self.d_sigma = sigma_dim
        self.d_physical = initial_condition.shape[0]
        self.d_input = initial_input.shape[0]

        self.mask_x = np.hstack((np.eye(self.d),np.zeros((self.d,self.d_sigma)))).T
        self.mask_sigma = np.hstack((np.zeros((self.d_sigma,self.d)),np.eye(self.d_sigma))).T
        self.mask_positions = np.hstack((np.eye(self.d),np.zeros((self.d,self.d_physical-self.d)))).T

        self.x0 = initial_condition
        self.x  = initial_condition

        # Initialize trackers
        self.u0  = initial_input
        self.u   = initial_input
        self.w0  = np.zeros((self.d_sigma,1))
        self.w   = np.zeros((self.d_sigma,1))
        self.z0  = np.zeros((self.d_sigma,1))
        self.z   = np.zeros((self.d_sigma,1))
        self.uwz = np.zeros((self.d_input+self.d_sigma+self.d_sigma,1))

        # Initialize aggregative
        self.agg0 = self.agent.problem.aggregative_function.eval(self.mask_positions.T@self.x0)
        self.agg  = self.agent.problem.aggregative_function.eval(self.mask_positions.T@self.x0)

        #Initialize gradients
        self.nabla_20 = self.mask_sigma.T@self.agent.problem.objective_function.subgradient(np.vstack((self.mask_positions.T@self.x0,self.w + self.agg)))
        self.nabla_2  = self.mask_sigma.T@self.agent.problem.objective_function.subgradient(np.vstack((self.mask_positions.T@self.x0,self.w + self.agg)))

        self.w_neigh = {j : None for j in self.agent.in_neighbors}
        self.z_neigh = {j : None for j in self.agent.in_neighbors}
        self.agg_neigh = {j : None for j in self.agent.in_neighbors}
        self.nabla_2_neigh = {j : None for j in self.agent.in_neighbors}

        self.sampled_w = deepcopy(self.w)
        self.sampled_z = deepcopy(self.z)
        self.sampled_agg = deepcopy(self.agg)
        self.sampled_nabla_2 = deepcopy(self.nabla_2)
        self.send_sampled_data = [self.sampled_w, self.sampled_z, self.sampled_agg, self.sampled_nabla_2]


        # Integration time
        self.iter_start_time = time.time()

        # Post processing variables
        self.cost_list = []
        self.subgradient_list = []
        self.trackers_list = []
        self.aggregative_function_list = []
        self.auxiliary_variables_list = []
        self.position_list = []

        self.iter_inner = 0
        self.sent_event_list = []
        self.send_counter = 0

    def _update_local_solution(self, x: np.ndarray, **kwargs):
        """update the local solution

        Args:
            x: new value

        Raises:
            TypeError: Input must be a numpy.ndarray
            ValueError: Incompatible shapes
        """
        if not isinstance(x, np.ndarray):
            raise TypeError("Input must be a numpy.ndarray")
        if x.shape != self.x0.shape:
            raise ValueError("Incompatible shapes")
        self.x = x

    def _update_input(self, u: np.ndarray, **kwargs):
        """update the input 

        Args:
            u: new value

        Raises:
            TypeError: Input must be a numpy.ndarray
            ValueError: Incompatible shapes
        """
        if not isinstance(u, np.ndarray):
            raise TypeError("Input must be a numpy.ndarray")
        if u.shape != self.u0.shape:
            raise ValueError("Incompatible shapes")
        
        self.u = u

    def _update_gradient_auxiliary_variable(self, z: np.ndarray, **kwargs):
        """update the auxiliary variable  

        Args:
            z: new value

        Raises:
            TypeError: Input must be a numpy.ndarray
            ValueError: Incompatible shapes
        """
        if not isinstance(z, np.ndarray):
            raise TypeError("Input must be a numpy.ndarray")
        if z.shape != self.z0.shape:
            raise ValueError("Incompatible shapes")
        self.z = z

    def _update_aggregative_auxiliary_variable(self, w: np.ndarray, **kwargs):
        """update the auxiliary variable  

        Args:
            w: new value

        Raises:
            TypeError: Input must be a numpy.ndarray
            ValueError: Incompatible shapes
        """
        if not isinstance(w, np.ndarray):
            raise TypeError("Input must be a numpy.ndarray")
        if w.shape != self.w0.shape:
            raise ValueError("Incompatible shapes")
        
        self.w = w

    def _update_aggregative_contribution(self, agg: np.ndarray, **kwargs):
        """update the aggregative contribution  

        Args:
            agg: new value

        Raises:
            TypeError: Input must be a numpy.ndarray
            ValueError: Incompatible shapes
        """
        if not isinstance(agg, np.ndarray):
            raise TypeError("Input must be a numpy.ndarray")
        if agg.shape != self.agg.shape:
            raise ValueError("Incompatible shapes")
        self.agg = agg

    def _update_nabla_2(self, nabla_2: np.ndarray, **kwargs):
        """update the gradient with respect to the aggregative variable  

        Args:
            nabla_2: new value

        Raises:
            TypeError: Input must be a numpy.ndarray
            ValueError: Incompatible shapes
        """
        if not isinstance(nabla_2, np.ndarray):
            raise TypeError("Input must be a numpy.ndarray")
        if nabla_2.shape != self.nabla_20.shape:
            raise ValueError("Incompatible shapes")
        self.nabla_2 = nabla_2

    def integration_fn(self, t, uwz, v_w, v_z, alpha_1):

        u = uwz[:self.d_input].reshape((-1,1))
        w = uwz[self.d_input:self.d_input+self.d_sigma].reshape((-1,1))
        z = uwz[self.d_input+self.d_sigma:].reshape((-1,1))

        uwz = uwz.reshape((-1,1))

        x = self.agent.problem.dynamics(None,None)[:self.d].reshape((-1,1))

        agg = self.agent.problem.aggregative_function.eval(x)
        arg_grad = np.vstack((x,w + agg))
        nabla_h = self.agent.problem.steady_state_map.jacobian(u)
        nabla_1 = self.mask_x.T@self.agent.problem.objective_function.subgradient(arg_grad)
        nabla_2 = self.mask_sigma.T@self.agent.problem.objective_function.subgradient(arg_grad)
        nabla_phi = self.agent.problem.aggregative_function.jacobian(x).T

        d_i = nabla_h@nabla_1 + nabla_h@nabla_phi@(nabla_2 + z)
        
        du_dt = -alpha_1*d_i
        dw_dt = v_w
        dz_dt = v_z

        duwz_dt = np.vstack((du_dt,dw_dt,dz_dt)).reshape((-1,))


        return duwz_dt

    def iterate_run(self, alpha_1: float, alpha_2: float, lambda_comm:float, sampling_time: float, **kwargs):
        """Run a single iterate of the continuous gradient tracking algorithm
        """
        # define starting time for each iteration
        self.iter_start_time = time.time()
        self.iter_inner += 1

        # Check Triggering Condition
        err_w = self.w - self.sampled_w + self.agg - self.sampled_agg
        err_z = self.z - self.sampled_z + self.nabla_2 - self.sampled_nabla_2
        e_i = np.vstack((err_w, err_z))
        norm_e_i = np.linalg.norm(e_i)

        arg_grad = np.vstack((self.x[:self.d],self.w + self.agg))
        nabla_h = self.agent.problem.steady_state_map.jacobian(self.u)
        nabla_1 = self.mask_x.T@self.agent.problem.objective_function.subgradient(arg_grad)
        nabla_phi = self.agent.problem.aggregative_function.jacobian(self.x[:self.d]).T
        d_i = nabla_h@nabla_1 + nabla_h@nabla_phi@(self.nabla_2 + self.z)
        norm_d_i = np.linalg.norm(d_i)

        if norm_e_i > lambda_comm*norm_d_i:
            # Sample data
            self.sampled_w = deepcopy(self.w)
            self.sampled_z = deepcopy(self.z)
            self.sampled_agg = deepcopy(self.agg)
            self.sampled_nabla_2 = deepcopy(self.nabla_2)

            # Send data
            self.send_sampled_data = [self.sampled_w, self.sampled_z, self.sampled_agg, self.sampled_nabla_2]

            self.send_counter += 1
            self.sent_event_list.append(self.iter_inner)
            print(f'SEND UPDATE \t messages sent = {self.send_counter}/{self.iter_inner} [{(self.send_counter/self.iter_inner*100):.2f}%]')

        data_received = self.agent.neighbors_exchange(self.send_sampled_data)
        self.send_sampled_data = []

        for neigh in data_received:
            if data_received[neigh]:
                self.w_neigh[neigh]       = deepcopy(data_received[neigh][0])
                self.z_neigh[neigh]       = deepcopy(data_received[neigh][1])
                self.agg_neigh[neigh]     = deepcopy(data_received[neigh][2])
                self.nabla_2_neigh[neigh] = deepcopy(data_received[neigh][3])

        v_w = np.zeros(self.w.shape)
        v_z = np.zeros(self.z.shape)

        for j in self.agent.in_neighbors:
            v_w += -(1.0/alpha_2)*self.agent.in_weights[j] * (self.sampled_w + self.sampled_agg - self.w_neigh[j] - self.agg_neigh[j])
            v_z += -(1.0/alpha_2)*self.agent.in_weights[j] * (self.sampled_z + self.sampled_nabla_2 - self.z_neigh[j] - self.nabla_2_neigh[j])

        uwz0_ode = np.vstack((self.u,self.w,self.z)).reshape((-1,))

        sol = solve_ivp(fun = self.integration_fn, 
                        t_span = [0, sampling_time], 
                        y0 = uwz0_ode,
                        args=(v_w, v_z, alpha_1),
                        )
                        # rtol = 1e-12)
        
        self.uwz = sol.y[:,-1].reshape((-1,1))

        new_x = self.agent.problem.dynamics(None,None).reshape((-1,1))
        new_u = deepcopy(self.uwz[:self.d_input]).reshape((-1,1))
        new_w = deepcopy(self.uwz[self.d_input:self.d_input+self.d_sigma]).reshape((-1,1))
        new_z = deepcopy(self.uwz[self.d_input+self.d_sigma:]).reshape((-1,1))

        self._update_local_solution(new_x, **kwargs)
        self._update_input(new_u, **kwargs)
        self._update_aggregative_auxiliary_variable(new_w, **kwargs)
        self._update_gradient_auxiliary_variable(new_z, **kwargs)

        new_agg = self.agent.problem.aggregative_function.eval(self.mask_positions.T@self.x)
        self._update_aggregative_contribution(new_agg, **kwargs)

        self.mask_sigma = np.hstack((np.zeros((self.d_sigma,self.d)),np.eye(self.d_sigma))).T
        arg_nabla2 = np.vstack((self.mask_positions.T@self.x,self.w + self.agg))
        new_nabla_2 = self.mask_sigma.T@self.agent.problem.objective_function.subgradient(arg_nabla2)
        self._update_nabla_2(new_nabla_2, **kwargs)

        # Print Algorithm Information
        sigma_hat = self.w + self.agg
        cost = self.get_cost()

        t_iter = time.time() - self.iter_start_time

        print(f's_hat = {sigma_hat[0,0]:.2f} {sigma_hat[1,0]:.2f} \tcost = {cost:.6f} \tt_iter = {t_iter:.3f} \te_i = {norm_e_i:.7f} d_i = {norm_d_i:.7f} \tx = {self.x[0,0]:.2f} {self.x[1,0]:.2f}\tu = {self.u[0,0]:.2f} {self.u[1,0]:.2f}')
        
    
    def run(self, iterations: int = 10, alpha_1: Union[float, Callable] = 0.1, alpha_2: Union[float, Callable] = 0.1, lambda_comm: Union[float, Callable] = 0.01, sampling_time: Union[float, Callable] = 0.001, verbose: bool=False, callback_iter: Callable=None) -> np.ndarray:
        """Run the aggregative tracking feedback for a given number of iterations

        Args:
        #TODO
        
        Raises:
            TypeError: The number of iterations must be an int
            TypeError: The stepsize must be a float
        
        Returns:
            return the sequence of estimates if enable_log=True.
        """
        if not isinstance(iterations, int):
            raise TypeError("The number of iterations must be an int")
        if not (isinstance(alpha_1, float) or callable(alpha_1)):
            raise TypeError("The stepsize must be a float or a function")
        if not (isinstance(alpha_2, float) or callable(alpha_2)):
            raise TypeError("The stepsize must be a float or a function")
        if not (isinstance(lambda_comm, float) or callable(lambda_comm)):
            raise TypeError("The stepsize must be a float or a function")

        if self.enable_log:
            dims = [iterations]
            for dim in self.x.shape:
                dims.append(dim)
            self.sequence = np.zeros(dims)
        
        for k in range(iterations):
            if np.mod(k,10) == 0:
                print(f'Iteration: {k}')
        
            if not isinstance(alpha_1, float):
                alpha_1 = alpha_1(k)
            else:
                alpha_1 = alpha_1
            if not isinstance(alpha_2, float):
                alpha_2 = alpha_2(k)
            else:
                alpha_2 = alpha_2
            if not isinstance(lambda_comm, float):
                lambda_comm = lambda_comm(k)
            else:
                lambda_comm = lambda_comm
            if not isinstance(sampling_time, float):
                sampling_time = sampling_time(k)
            else:
                sampling_time = sampling_time

            self.iterate_run(alpha_1=alpha_1,alpha_2=alpha_2,lambda_comm=lambda_comm,sampling_time=sampling_time)
            self.cost_list.append(self.get_cost())
            self.subgradient_list.append(self.get_subgradient())
            self.aggregative_function_list.append(self.get_aggregative_function())
            self.trackers_list.append(self.get_trackers())
            self.auxiliary_variables_list.append(self.get_auxiliary_variables())
            self.position_list.append(self.x)

            if callback_iter is not None:
                callback_iter()
                
            if self.enable_log:
                self.sequence[k] = self.x

            if verbose:
                if self.agent.id == 0:
                    print('Iteration {}'.format(k), end="\r")
        
        if self.enable_log:
            return self.sequence
        

    def get_result(self):
        """
        Return the actual value of u

        Returns:
            numpy.ndarray: value of u
        """
        return self.u


    def get_cost(self):
        """
        Return the actual value of the cost function

        Returns:
            float: value of the cost function
        """
        opt_var = np.vstack((self.x[:self.d],self.w + self.agg))
        cost = self.agent.problem.objective_function.eval(opt_var)
        return float(cost)

    def get_cost_list(self):
        return self.cost_list
    
    def get_subgradient(self):
        """
        Return the actual value of the subgradient
        
        Returns:
            numpy.ndarray: value of the subgradient
        """
        arg_grad = np.vstack((self.x[:self.d],self.w + self.agg))
        sub_grad = self.agent.problem.objective_function.subgradient(arg_grad)
        return sub_grad

    def get_subgradient_list(self):
        return self.subgradient_list

    def get_trackers(self):
        return np.vstack((self.w + self.agg,self.z + self.nabla_2))

    def get_trackers_list(self):
        return self.trackers_list
    
    def get_auxiliary_variables(self):
        return np.vstack((self.w,self.z))
    
    def get_auxiliary_variables_list(self):
        return self.auxiliary_variables_list
    
    def get_aggregative_function(self):
        return self.agent.problem.aggregative_function.eval(self.x[:self.d])

    def get_aggregative_function_list(self):
        return self.aggregative_function_list
    
    def get_sent_messages(self):
        return self.send_counter

    def get_position_list(self):
        return self.position_list

    def get_sent_event_list(self):
        return np.array(self.sent_event_list)