"""Aggregative optimizers of the MRoPE high-level planner (Section 'Distributed Aggregative Planner').

The local cost of drone i is built with DISROPT functions, with x_sigma = [x_i, sigma]:

* ``k_2`` (gamma_1): ((sigma - x_i)^T M (sigma - x_i) - d^2)^2, keeps the drone at distance d from the formation centroid sigma (M is the safe-ellipse matrix, so the formation adapts to the ellipse shape);
* ``k_1`` (gamma_2): ||sigma - target||^2, drives the centroid onto the target;
* ``k_3`` (gamma_3): ||x_i - p_hat_i||^2, feedback on the current position.

The planner update is the aggregative gradient tracking of ``aggregative_utils``. :class:`TargetTrackingAggregativeOptimizerNoEll` is the variant used by the linear-constraint baseline (M = I).
"""
import numpy as np
from disropt.functions import Variable, QuadraticForm, AffineForm
from disropt.agents import Agent
from threading import Event

from . import AggregativeOptimizer
from .aggregative_utils import TargetTrackingAggregativeProblem, TargetTrackingGradientTracking  


class TargetTrackingAggregativeOptimizer(AggregativeOptimizer):

    def __init__(self, settings: dict=None, d=0.4, k_1=40.0, k_2=1.0, k_3=0.1):
        super().__init__(settings)
        self.d = d
        self.k_1 = k_1
        self.k_2 = k_2
        self.k_3 = k_3

    def create_problem(self):

        self.n_agents = self.guidance.n_agents
        initial_condition = self.guidance.get_initial_condition()
        intruder = self.guidance.get_intruder()
        target = self.guidance.get_target()
        ellipse = self.guidance.get_ellipse()

        self.x_sigma = Variable(2*self.agent_dim)
        self.x = Variable(self.agent_dim)

        obj = self._generate_cost(target, ellipse, intruder) 
        agg_fn = self._generate_aggregative_fn()
        state = self.guidance.get_state

        problem = TargetTrackingAggregativeProblem(objective_function=obj, aggregative_function=agg_fn, get_state = state, target=target, intruder=intruder)
        self.agent.problem = problem
        
        # create algorithm object
        if self.algorithm is None:
            self.algorithm = TargetTrackingGradientTracking(agent = self.agent, 
                                                        initial_condition = initial_condition,
                                                        enable_log=self.enable_log)
    
    def _generate_cost(self, target,ellipse, intruder):
        mask_x = np.hstack((np.eye(self.agent_dim),np.zeros((self.agent_dim,self.agent_dim)))).T
        mask_sigma = np.hstack((np.zeros((self.agent_dim,self.agent_dim)),np.eye(self.agent_dim))).T


        # define objective function
        fun1 = float(self.k_1) * QuadraticForm(mask_sigma @ self.x_sigma - target, np.eye(self.agent_dim))
        fun2 = float(self.k_2) * (QuadraticForm(mask_sigma @ self.x_sigma - mask_x @ self.x_sigma,ellipse) - self.d**2)**2
        fun3 = 0
        if intruder is not None:
            fun3 = float(self.k_3) * QuadraticForm(mask_x @ self.x_sigma - intruder, np.eye(self.agent_dim))
        return fun1 + fun2 + fun3

    def get_positions(self):
        return self.algorithm.get_position_list()
    
    def get_target(self):
        return self.algorithm.get_target_list()
    
    def get_intruder(self):
        return self.algorithm.get_intruder_list()
    
class TargetTrackingAggregativeOptimizerNoEll(AggregativeOptimizer):

    def __init__(self, settings: dict=None, d=0.4, k_1=40.0, k_2=1.0, k_3=0.1):
        super().__init__(settings)
        self.d = d
        self.k_1 = k_1
        self.k_2 = k_2
        self.k_3 = k_3

    def create_problem(self):
        self.n_agents = self.guidance.n_agents
        initial_condition = self.guidance.get_initial_condition()
        intruder = self.guidance.get_intruder()
        target = self.guidance.get_target()

        # No ellipse: the guidance node does not provide it

        self.x_sigma = Variable(2*self.agent_dim)
        self.x = Variable(self.agent_dim)

        obj = self._generate_cost(target, intruder) 
        agg_fn = self._generate_aggregative_fn()
        state = self.guidance.get_state

        problem = TargetTrackingAggregativeProblem(
            objective_function=obj, 
            aggregative_function=agg_fn, 
            get_state=state, 
            target=target, 
            intruder=intruder
        )
        
        self.agent.problem = problem
        
        if self.algorithm is None:
            self.algorithm = TargetTrackingGradientTracking(
                agent=self.agent, 
                initial_condition=initial_condition,
                enable_log=self.enable_log
            )
    
    def _generate_cost(self, target, intruder):
        mask_x = np.hstack((np.eye(self.agent_dim), np.zeros((self.agent_dim, self.agent_dim)))).T
        mask_sigma = np.hstack((np.zeros((self.agent_dim, self.agent_dim)), np.eye(self.agent_dim))).T

        fun1 = float(self.k_1) * QuadraticForm(mask_sigma @ self.x_sigma - target, np.eye(self.agent_dim))
        
        # NO ELLIPSE: identity matrix instead of the ellipse matrix
        fun2 = float(self.k_2) * (QuadraticForm(mask_sigma @ self.x_sigma - mask_x @ self.x_sigma, np.eye(self.agent_dim)) - self.d**2)**2
        
        fun3 = 0
        if intruder is not None:
            fun3 = float(self.k_3) * QuadraticForm(mask_x @ self.x_sigma - intruder, np.eye(self.agent_dim))
            
        return fun1 + fun2 + fun3

    def get_positions(self):
        return self.algorithm.get_position_list()
    
    def get_target(self):
        return self.algorithm.get_target_list()
    
    def get_intruder(self):
        return self.algorithm.get_intruder_list()
