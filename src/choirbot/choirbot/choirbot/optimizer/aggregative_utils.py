import numpy as np
from typing import Union, Callable

from disropt.agents import Agent
from disropt.algorithms import Algorithm
from disropt.functions import AbstractFunction
from disropt.problems import Problem
from copy import deepcopy
import time
import os
import dill

class AggregativeProblem(Problem):
    """A local part of an aggregative problem. 

    Args:
        objective_function (AbstractFunction, optional): Local objective function. Defaults to None.
        constraints (list, optional): Local constraints. Defaults to None.
        aggregative_function (AbstractFunction, optional): Local function contributing to aggregative variable. Defaults to None.

    Attributes:
        objective_function (Function): Objective function to be minimized
        constraints (AbstractSet or Constraint): Local constraints
        aggregative_function (Function): Local function contributing to aggregative variable
    """

    def __init__(self, objective_function: AbstractFunction = None,
                 aggregative_function: AbstractFunction = None,
                 **kwargs):
        super().__init__(objective_function=objective_function, **kwargs)

        if aggregative_function is not None:
            self.set_aggregative_function(aggregative_function)

        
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


class AggregativeGradientTracking(Algorithm):
    """Aggregative Gradient Tracking Algorithm [...]_ 

    From the perspective of agent :math:`i` the algorithm works as follows. For :math:`k=0,1,\\dots`

    .. math::

        x_i^{k+1} & = x_i^k - \\alpha (\\nabla_1 f_i(x_i^k,s_i^k) + \\nabla\\phi_i(x_i^k)y_i^k) \\\\
        s_i^{k+1} & = \\sum_{j=1}^N w_{ij} s_j^k - [ \\phi_i (x_i^{k+1}) - \\phi_i (x_i^k)] 
        y_i^{k+1} & = \\sum_{j=1}^N w_{ij} y_j^k - [ \\nabla_2 f_i (x_i^{k+1},s_i^{k+1}) - \\nabla_2 f_i (x_i^k,s_i^k)]


    where :math:`x_i\\in\\mathbb{R}^n` and :math:`s_i\\in\\mathbb{R}^{n \\times n_{\\sigma}}` and :math:`y_i\\in\\mathbb{R}^{n_\\sigma}`. The weight matrix :math:`W=[w_{ij}]` must be doubly-stochastic. Extensions to other class of weight matrices :math:`W` are not currently supported.

    Args:
        agent (Agent): agent to execute the algorithm
        initial_condition (numpy.ndarray): initial condition for :math:`x_i`
        enable_log (bool): True for enabling log

    Attributes:
        agent (Agent): agent to execute the algorithm
        x0 (numpy.ndarray): initial condition
        x (numpy.ndarray): current value of the local solution
        s (numpy.ndarray): current value of the local aggregative tracker
        y (numpy.ndarray): current value of the local gradient tracker
        shape (tuple): shape of the variable
        s_neigh (dict): dictionary containing the local aggregative tracker of the (in-)neighbors
        y_neigh (dict): dictionary containing the local gradient tracker of the (in-)neighbors
        enable_log (bool): True for enabling log
    """

    def __init__(self, agent: Agent, initial_condition: np.ndarray, enable_log: bool = False):
        super(AggregativeGradientTracking, self).__init__(agent, enable_log)

        d = initial_condition.shape[0]
        mask_x = np.hstack((np.eye(d),np.zeros((2,2)))).T
        mask_sigma = np.hstack((np.zeros((2,2)),np.eye(d))).T

        self.x0 = initial_condition
        self.x = initial_condition

        # Initialize trackers
        self.s0 = self.agent.problem.aggregative_function.eval(initial_condition)
        self.s = self.agent.problem.aggregative_function.eval(initial_condition)
        self.y = mask_sigma.T@self.agent.problem.objective_function.subgradient(np.vstack((initial_condition,self.s)))

        #Initialize gradients
        self.nabla_2 = mask_sigma.T@self.agent.problem.objective_function.subgradient(np.vstack((initial_condition,self.s)))
        self.nabla_phi = self.agent.problem.aggregative_function.jacobian(initial_condition).T

        self.shape = self.x.shape
        self.shape_agg = self.s.shape

        self.s_neigh = {}
        self.y_neigh = {}
        self.i = 0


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

    def _update_local_aggregative_tracker(self, s: np.ndarray, **kwargs):
        """update the local aggregative tracker

        Args:
            s: new value

        Raises:
            TypeError: Input must be a numpy.ndarray
            ValueError: Incompatible shapes
        """
        if not isinstance(s, np.ndarray):
            raise TypeError("Input must be a numpy.ndarray")
        if s.shape != self.s0.shape:
            raise ValueError("Incompatible shapes")
        self.s = s

    def _update_local_gradient_tracker(self, y: np.ndarray, **kwargs):
        """update the local gradient tracker

        Args:
            y: new value

        Raises:
            TypeError: Input must be a numpy.ndarray
            ValueError: Incompatible shapes 
        """
        if not isinstance(y, np.ndarray):
            raise TypeError("Input must be a numpy.ndarray")
        if y.shape != self.s0.shape:
            raise ValueError("Incompatible shapes")
        self.y = y

    def iterate_run(self, stepsize: float, **kwargs):
        """Run a single iterate of the aggregative gradient tracking algorithm
        """

        d=self.x.shape
        d = d[0]
        mask_x = np.hstack((np.eye(d),np.zeros((2,2)))).T
        mask_sigma = np.hstack((np.zeros((2,2)),np.eye(d))).T

        data_s = self.agent.neighbors_exchange(self.s)
        for neigh in data_s:
            self.s_neigh[neigh] = data_s[neigh]
        
        data_y = self.agent.neighbors_exchange(self.y)
        for neigh in data_y:
            self.y_neigh[neigh] = data_y[neigh]
        
        s_kp = self.agent.in_weights[self.agent.id] * self.s
        y_kp = self.agent.in_weights[self.agent.id] * self.y

        for j in self.agent.in_neighbors:
            s_kp += self.agent.in_weights[j] * self.s_neigh[j]
            y_kp += self.agent.in_weights[j] * self.y_neigh[j]
        
        self.nabla_1 = mask_x.T@self.agent.problem.objective_function.subgradient(np.vstack((self.x,self.s)))
        self.nabla_phi = self.agent.problem.aggregative_function.jacobian(self.x).T

        x_kp = self.x - stepsize*(mask_x.T@self.agent.problem.objective_function.subgradient(np.vstack((self.x,self.s))) + self.agent.problem.aggregative_function.jacobian(self.x).T@self.y) 
        s_kp += self.agent.problem.aggregative_function.eval(x_kp) - self.agent.problem.aggregative_function.eval(self.x)

        old_nabla_2 = self.nabla_2
        self.nabla_2 = mask_sigma.T@self.agent.problem.objective_function.subgradient(np.vstack((x_kp,s_kp)))

        y_kp += self.nabla_2 - old_nabla_2

        self._update_local_solution(x_kp, **kwargs)
        self._update_local_aggregative_tracker(s_kp, **kwargs)
        self._update_local_gradient_tracker(y_kp, **kwargs)
    
    def run(self, iterations: int = 1000, stepsize: Union[float, Callable] = 0.1, verbose: bool=False, callback_iter: Callable=None) -> np.ndarray:
        """Run the aggregative gradient tracking algorithm for a given number of iterations

        Args:
            iterations: Number of iterations. Defaults to 1000.
            stepsize: If a float is given as input, the stepsize is constant. 
                                                        Default is 0.01.
            verbose: If True print some information during the evolution of the algorithm. Defaults to False.
        
        Raises:
            TypeError: The number of iterations must be an int
            TypeError: The stepsize must be a float
        
        Returns:
            return the sequence of estimates if enable_log=True.
        """
        if not isinstance(iterations, int):
            raise TypeError("The number of iterations must be an int")
        if not (isinstance(stepsize, float) or callable(stepsize)):
            raise TypeError("The stepsize must be a float or a function")

        if self.enable_log:
            dims = [iterations]
            for dim in self.x.shape:
                dims.append(dim)
            self.sequence = np.zeros(dims)
        
        for k in range(iterations):
            if not isinstance(stepsize, float):
                step = stepsize(k)
            else:
                step = stepsize
            self.iterate_run(stepsize=step)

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
        """Return the actual value of x

        Returns:
            numpy.ndarray: value of x
        """
        return self.x
    
class TargetTrackingAggregativeProblem(AggregativeProblem):
    def __init__(self, objective_function: AbstractFunction = None,
                aggregative_function: AbstractFunction = None, get_state: Callable = None, target: np.ndarray = None, intruder: np.ndarray = None, **kwargs):
        super().__init__(objective_function=objective_function, aggregative_function=aggregative_function, **kwargs)

        if get_state is not None:
            self.set_get_state(get_state)
        
        self.target = target
        self.intruder = intruder

    def set_get_state(self, fn: Callable):
        """Set the current position

        Args:
            fn: get state method

        Raises:
            TypeError: input must be a Callable
        """
        if not isinstance(fn, Callable):
            raise TypeError("get state must be a Callable")
        self.get_state = fn


class TargetTrackingGradientTracking(AggregativeGradientTracking):

    def __init__(self, agent: Agent, initial_condition: np.ndarray, enable_log: bool = False):
        super().__init__(agent, initial_condition, enable_log)
        self.xprec = initial_condition
        self.position_list = []
        self.target_list = []
        self.intruder_list = []
        self.tt_list = []
        self.tt_prec = time.time()

    def iterate_run(self, stepsize: float, **kwargs):
        """Run a single iterate of the aggregative gradient tracking algorithm
        """
        self.i += 1
        self.iter_start_time = time.time()
        d=self.x.shape
        d = d[0]
        mask_x = np.hstack((np.eye(d),np.zeros((2,2)))).T
        mask_sigma = np.hstack((np.zeros((2,2)),np.eye(d))).T

        data_s = self.agent.neighbors_exchange(self.s)
        for neigh in data_s:
            self.s_neigh[neigh] = data_s[neigh]
        
        data_y = self.agent.neighbors_exchange(self.y)
        for neigh in data_y:
            self.y_neigh[neigh] = data_y[neigh]
        
        s_kp = self.agent.in_weights[self.agent.id] * self.s
        y_kp = self.agent.in_weights[self.agent.id] * self.y

        for j in self.agent.in_neighbors:
            s_kp += self.agent.in_weights[j] * self.s_neigh[j]
            y_kp += self.agent.in_weights[j] * self.y_neigh[j]
        
        self.nabla_1 = mask_x.T@self.agent.problem.objective_function.subgradient(np.vstack((self.xprec,self.s)))
        self.nabla_phi = self.agent.problem.aggregative_function.jacobian(self.xprec).T

        x_kp = self.xprec - stepsize*(mask_x.T@self.agent.problem.objective_function.subgradient(np.vstack((self.xprec,self.s))) + self.agent.problem.aggregative_function.jacobian(self.xprec).T@self.y) 
        self._update_local_solution(x_kp, **kwargs)
        xreal = deepcopy(x_kp)

        s_kp += self.agent.problem.aggregative_function.eval(xreal) - self.agent.problem.aggregative_function.eval(self.xprec)

        old_nabla_2 = self.nabla_2
        self.nabla_2 = mask_sigma.T@self.agent.problem.objective_function.subgradient(np.vstack((xreal,s_kp)))

        y_kp += self.nabla_2 - old_nabla_2

        self._update_local_aggregative_tracker(s_kp, **kwargs)
        self._update_local_gradient_tracker(y_kp, **kwargs)

        self.xprec = deepcopy(xreal)

        cost = self.get_cost()
        t_iter = time.time() - self.iter_start_time
        if self.i%1000 and self.agent.id == 0:
            tt = time.time()
            self.tt_list.append(tt - self.tt_prec)
            self.tt_prec = tt


    def get_cost(self):
        opt_var = np.vstack((self.xprec,self.s))
        cost = self.agent.problem.objective_function.eval(opt_var)
        return float(cost)
    
    def get_position_list(self):
        return self.position_list
    
    def get_target_list(self):
        return self.target_list
    
    def get_intruder_list(self):
        return self.intruder_list
    

    def run(self, iterations: int = 1000, stepsize: Union[float, Callable] = 0.1, verbose: bool=False, callback_iter: Callable=None) -> np.ndarray:
        """Run the aggregative gradient tracking algorithm for a given number of iterations

        Args:
            iterations: Number of iterations. Defaults to 1000.
            stepsize: If a float is given as input, the stepsize is constant. 
                                                        Default is 0.01.
            verbose: If True print some information during the evolution of the algorithm. Defaults to False.
        
        Raises:
            TypeError: The number of iterations must be an int
            TypeError: The stepsize must be a float
        
        Returns:
            return the sequence of estimates if enable_log=True.
        """
        if not isinstance(iterations, int):
            raise TypeError("The number of iterations must be an int")
        if not (isinstance(stepsize, float) or callable(stepsize)):
            raise TypeError("The stepsize must be a float or a function")

        if self.enable_log:
            dims = [iterations]
            for dim in self.x.shape:
                dims.append(dim)
            self.sequence = np.zeros(dims)
        
        for k in range(iterations):
            if not isinstance(stepsize, float):
                step = stepsize(k)
            else:
                step = stepsize
            self.iterate_run(stepsize=step)

            if callback_iter is not None:
                callback_iter()

            if self.enable_log:
                self.sequence[k] = self.x
            
            if verbose:
                if self.agent.id == 0:
                    print('Iteration {}'.format(k), end="\r")

            self.position_list.append([self.x, time.time()])

            self.intruder_list.append([self.agent.problem.intruder, time.time()])

            self.target_list.append([self.agent.problem.target, time.time()])

        if self.enable_log:
            return self.sequence

