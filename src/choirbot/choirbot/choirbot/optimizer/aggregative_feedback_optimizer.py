import numpy as np
from disropt.functions import Variable, QuadraticForm, AffineForm, Exp, Log, Norm, Power
from disropt.agents import Agent
from threading import Event
from typing import Callable

from .optimizer import Optimizer
from .aggregative_feedback_utils import AggregativeFeedbackProblem, AggregativeTrackingFeedback
from .custom_disropt_function import Cos, Sin, CartesianTransform, XYTheta, CosSin

from .fire_modeling import Grid 

def angle_2pi(val, old_val: float=None):
    if val < 0:
        val += 2*np.pi

    if old_val is not None:
        if abs(val-old_val) > 2*np.pi*0.95:
            if val > old_val:
                val -= 2*np.pi
            else:
                val += 2*np.pi

    return val

class AggregativeFeedbackOptimizer(Optimizer):

    def __init__(self, settings: dict=None):
        super().__init__(settings)

        self.algorithm = None
        self.agent = None
        self.n_agents = None
        self._read_settings(**settings)

        self.fire_grid = Grid(30,30,20,20)
        self.temp_amb = self.fire_grid.t_amb
        self.fire_grid.fuel_dynamics_update()
        self.fire_grid.temp_dynamics_update()


    def _read_settings(self, 
                       agent_dim: int=None, 
                       sigma_dim: int=None, 
                       agent_input_dim: int=None, 
                       alpha_u: float=0.5,
                       alpha_tracker: float=0.1,
                       beta_agent: float=0.1,
                       beta_rho: float=0.1,
                       beta_theta: float=0.1,
                       beta_barycenter: float=0.1,
                       beta_temp: float=0.1,
                       beta_variance: float=0.1,
                       lambda_comm: float=0.1,
                       integration_time: float=0.01,
                       max_iterations: int=1000,
                       enable_log: bool=False,
                       **kwargs):
        
        self.agent_dim = agent_dim
        self.sigma_dim = sigma_dim
        self.agent_input_dim = agent_input_dim
        self.alpha_u = alpha_u
        self.alpha_tracker = alpha_tracker
        self.beta_agent = beta_agent
        self.beta_rho = beta_rho
        self.beta_theta = beta_theta
        self.beta_barycenter = beta_barycenter
        self.beta_temp = beta_temp
        self.beta_variance = beta_variance
        self.lambda_comm = lambda_comm
        self.integration_time = integration_time
        self.max_iterations = max_iterations
        self.enable_log = enable_log
    
    def initialize(self, guidance: 'Guidance', halt_event: Event=None):
        super().initialize(guidance, halt_event)

        # create agent
        self.agent = Agent(in_neighbors=self.guidance.in_neighbors, out_neighbors=self.guidance.out_neighbors,
                      communicator=self.guidance.communicator, in_weights=self.guidance.weights)

    def create_problem(self):
        self.n_agents = self.guidance.n_agents
        initial_condition = self.guidance.get_initial_condition()
        initial_input = self.guidance.get_initial_input()
        intruder = self.guidance.get_intruder()
        target = self.guidance.get_target()


        self.x_sigma = Variable(self.agent_dim+self.sigma_dim)
        self.x = Variable(self.agent_dim)
        self.u = Variable(self.agent_input_dim)

        dyn = self.guidance.get_state
        obj = self._generate_cost(target, intruder, self.beta_agent, self.beta_rho, self.beta_theta, self.beta_barycenter, self.beta_temp, self.beta_variance) 
        agg_fn = self._generate_aggregative_fn()
        ss_map = self._generate_steady_state_map()

        problem = AggregativeFeedbackProblem(dynamics = dyn,
                                             objective_function=obj, 
                                             aggregative_function=agg_fn,
                                             steady_state_map=ss_map)
        self.agent.problem = problem
        
        # create algorithm object
        if self.algorithm is None:
            self.algorithm = AggregativeTrackingFeedback(agent = self.agent, 
                                                        agent_dim = self.agent_dim,
                                                        sigma_dim = self.sigma_dim,
                                                        initial_condition = initial_condition,
                                                        initial_input = initial_input,
                                                        enable_log=self.enable_log)


    def _generate_cost(self, target, intruder, beta_agent, beta_rho, beta_theta, beta_barycenter, beta_temp, beta_variance):
        mask_x = np.hstack((np.eye(self.agent_dim),np.zeros((self.agent_dim,self.sigma_dim)))).T
        mask_sigma = np.hstack((np.zeros((self.sigma_dim,self.agent_dim)),np.eye(self.sigma_dim))).T

        # Circular Variance
        fun1 = QuadraticForm(mask_sigma @ self.x_sigma, np.eye(self.sigma_dim))

        # Temperature Heatmap
        np.random.seed(4)
        n_gaussians = 10
        mu_gauss = np.random.uniform(-3.0, 3.0, (n_gaussians,2))
        sigma_gauss = np.random.uniform(0.4, 0.9, n_gaussians)

        mask_rho_x = np.hstack((np.eye(self.agent_dim-1),np.zeros((self.agent_dim-1, self.agent_dim-1)))).T
        mask_theta_x = np.hstack((np.zeros((self.agent_dim-1, self.agent_dim-1)),np.eye(self.agent_dim-1))).T

        fun2 = 0.0
        rho_i = mask_rho_x @ (mask_x @ self.x_sigma)
        theta_i = mask_theta_x @ (mask_x @ self.x_sigma)
        for i in range(n_gaussians):
            x = Power(rho_i,2) + mu_gauss[i,0]**2 + mu_gauss[i,1]**2 - 2*rho_i*(mu_gauss[i,0]*Cos(theta_i) + mu_gauss[i,1]*Sin(theta_i))
            fun2 += Exp(-x)


        # Radius
        rho_des = np.array([2]).reshape(-1,1)
        fun3 = QuadraticForm(mask_rho_x @ (mask_x @ self.x_sigma) - rho_des, np.eye(self.agent_dim-1))


        return beta_variance*fun1 + beta_temp*fun2 + beta_rho*fun3

        mask_barycenter_sigma = np.hstack((np.eye(self.sigma_dim-1),np.zeros((self.sigma_dim-1,self.sigma_dim-2)))).T
        mask_theta_sigma = np.hstack((np.zeros((self.sigma_dim-2,self.sigma_dim-1)),np.eye(self.sigma_dim-2))).T
        
        rho_des = np.array([2.5]).reshape(-1,1)

        mask_rho_x = np.hstack((np.eye(self.agent_dim-1),np.zeros((self.agent_dim-1, self.agent_dim-1)))).T
        mask_theta_x = np.hstack((np.zeros((self.agent_dim-1, self.agent_dim-1)),np.eye(self.agent_dim-1))).T

        mask_pos_x = np.hstack((np.eye(self.agent_dim-1),np.zeros((self.agent_dim-1, self.agent_dim-1)))).T
        mask_pos_y = np.hstack((np.zeros((self.agent_dim-1, self.agent_dim-1)),np.eye(self.agent_dim-1))).T

        agent_cartesian = CartesianTransform(mask_x @ self.x_sigma, target) #TODO

        rho_intruder = np.linalg.norm(intruder-target)
        theta_intruder = float(angle_2pi(np.arctan2(intruder[1]-target[1],intruder[0]-target[0])))
        intruder_polar = np.array([[rho_intruder],[theta_intruder]])

        # define objective function
        
        # Local - Intruder
        fun1 = QuadraticForm(mask_x @ self.x_sigma - intruder_polar, beta_agent*np.eye(self.agent_dim))
        # Local - Baricenter
        fun4 = QuadraticForm(mask_barycenter_sigma @ (mask_sigma @ self.x_sigma) - target, beta_barycenter*np.eye(self.sigma_dim-1)/self.n_agents)
        # Local - Radius
        fun3 = QuadraticForm(mask_rho_x @ (mask_x @ self.x_sigma) - rho_des, beta_rho*np.eye(self.agent_dim-1))
        
        # Global - Mean Angle
        # \sum_{i=1}^N \theta_i - (2\pi*i/N + \pi/N) 
        # Here \pi/N is a displacement angle to avoid agent_0 in 0 degrees
        
        mean_const = np.pi*(self.n_agents+2)
        mean_const = 0.0
        fun2 = QuadraticForm(self.n_agents * mask_theta_sigma @ (mask_sigma @ self.x_sigma)-mean_const, beta_theta*np.eye(self.sigma_dim-2))
        
        # Global - Variance Angle
        fun6 = QuadraticForm(mask_theta_sigma @ (mask_sigma @ self.x_sigma) - mask_theta_x @ (mask_x @ self.x_sigma), - beta_variance*np.eye(self.sigma_dim-2))

        # Local - Safe from fire


        fun5 = 0


        for cell in self.fire_grid.max_fires_location:
            cell_temp = cell[0]
            cell_coord = np.array([cell[1], cell[2]]).reshape(-1,1)

            cell_rho = np.linalg.norm(cell_coord-target)
            cell_theta = float(angle_2pi(np.arctan2(cell_coord[1]-target[1],cell_coord[0]-target[0])))

            r1 = mask_rho_x @ (mask_x @ self.x_sigma)
            r2 = cell_rho
            theta1 = mask_theta_x @ (mask_x @ self.x_sigma)
            theta2 = cell_theta
            distance_squared = Power(r1,2) + r2**2 - 2*r1*r2*Cos(theta1-theta2)


            fun5 += beta_temp*(cell_temp - self.temp_amb)*Power(distance_squared,-1)  

        return fun1 + fun2 + fun3 + fun4 + fun5 + fun6

    def _generate_aggregative_fn(self):
        # return AffineForm(self.x,(1-lambda_target)*np.eye(self.agent_dim),lambda_target*target)

        # """
        # encirclement sigma function
        # x_i = [\rho_i, \theta_i].T
        
        # \phi(x_i) = [pos_{x,i}, pos_{y,i}, \theta_i].T
        # """

        # return XYTheta(self.x, self.guidance.get_target())
    
        """
        Encirclement sigma function.
        
        Consider the agent in polar coordinates wrt the target, hence:

        x_i = [\rho_i, \theta_i].T
        
        \phi(x_i) = [cos(x_i[1]), sin(x_i[1])].T

        \sigma(x) = 1/N \sum_{i=1}^N \phi(x_i)
        
        """

        return CosSin(self.x)

    
    def _generate_steady_state_map(self):
        return AffineForm(self.u,np.eye(self.agent_input_dim))
    
    def optimize(self):
        # run the algorithm
        self.algorithm.run(iterations=self.max_iterations, 
                           sampling_time = self.integration_time, 
                           alpha_1 = self.alpha_u, 
                           alpha_2 = self.alpha_tracker,
                           lambda_comm = self.lambda_comm,
                           verbose=False,
                           callback_iter=self.update_problem,  # this callback gives the ONLINE version of the algorithm
                           ) 

    def get_result(self):
        (rho_star, theta_star)  = self.algorithm.get_result()


        target = self.guidance.get_target()

        position_star = target + rho_star*np.array([np.cos(float(theta_star)),np.sin(float(theta_star))]).reshape(-1,1) 


        return position_star
        # return self.algorithm.get_result()

    def get_cost(self):
        return self.algorithm.get_cost_list()
    
    def get_subgradient(self):
        return self.algorithm.get_subgradient_list()
    
    def get_aggregative_function(self):
        return self.algorithm.get_aggregative_function_list()

    def get_trackers(self):
        return self.algorithm.get_trackers_list()
    
    def get_auxiliary_variables(self):
        return self.algorithm.get_auxiliary_variables_list()
    
    def get_sent_messages(self):
        return self.algorithm.get_sent_messages()
    
    def get_sent_events(self):
        return self.algorithm.get_sent_event_list()

    def get_positions(self):
        return self.algorithm.get_position_list()

    def update_problem(self):
        self.create_problem()