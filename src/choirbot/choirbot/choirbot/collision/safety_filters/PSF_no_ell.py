import numpy as np
import scipy.signal as signal
import cvxpy as cp
import matplotlib.pyplot as plt
import time

from .safety_filter_strategy import SafetyFilterStrategy

class PredictiveSafetyFilterNoEll(SafetyFilterStrategy):
    """
    Predictive Safety Filter WITHOUT obstacle compression.
    Static obstacles are represented by one separating half-space
    for each obstacle and for each prediction step.
    Inter-agent collision avoidance is kept as in the original implementation.
    """

    def __init__(self, r_ag: float = 0.3, num_agents: int = 6, num_obstacles: int = 16,
                 r_obs: float = 0.15, umin: float = -5.0, umax: float = 5.0,
                 vmin: float = -20.0, vmax: float = 20.0, u_dim: int = 2, x_dim: int = 4,
                 gamma1: float = 1e4, gamma2: float = 1.0, gamma3: float = 1.0,
                 Kp: float = 20, Kd: float = 0.1, Ki: float = 0.1, Horizon: int = 10,
                 static_obstacles=None, dt: float = 1/7):
        super().__init__()

        self.r_ag = r_ag
        self.r_obs = r_obs
        self.N_ag = num_agents
        self.N_obs = num_obstacles
        self.umin = np.ones(u_dim) * umin
        self.umax = np.ones(u_dim) * umax
        self.vmin = np.ones(u_dim) * vmin
        self.vmax = np.ones(u_dim) * vmax
        self.u_dim = u_dim
        self.x_dim = x_dim
        self.gamma1 = gamma1
        self.gamma2 = gamma2
        self.gamma3 = gamma3
        self.Kp = Kp
        self.Kd = Kd
        self.Ki = Ki
        self.T = Horizon
        self.t_MPC = None
        self.dt = dt  # discretization step of the prediction model [s]
        self.e_i = np.zeros(self.u_dim)
        self.max_ei = 20.0
        self.static_obstacles = static_obstacles

        # Double-integrator dynamics
        Ac = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]])
        Bc = np.array([[0, 0], [0, 0], [1, 0], [0, 1]])
        Cc = np.eye(4)
        Dc = np.zeros((4, 2))
        self.sys = signal.cont2discrete((Ac, Bc, Cc, Dc), self.dt)

        self.c_stack = np.zeros((self.T + 1, self.u_dim))

        # MPC variables
        self.x = cp.Variable((self.x_dim, self.T + 1))
        self.u = cp.Variable((self.u_dim, self.T))
        self.eps = cp.Variable((self.N_ag, self.T + 1), nonneg=True)

        # MPC parameters
        self.udes = cp.Parameter(self.u_dim)
        self.xt = cp.Parameter(self.x_dim)
        self.epsmax_in = cp.Parameter(self.N_ag)
        self.epsmax = cp.Parameter(self.N_ag)

        self.obs_a, self.obs_b = {}, {}
        for t in range(1, self.T + 1):
            self.obs_a[t] = cp.Parameter((self.N_obs, self.u_dim))
            self.obs_b[t] = cp.Parameter(self.N_obs)

        self.zag = {}
        self.ztm = cp.Parameter((self.T, self.N_ag))
        self.ztz = cp.Parameter((self.T, self.N_ag))

        # MPC objective and constraints
        obj = self.gamma3 * cp.norm(self.u[:, 0] - self.udes, 2) ** 2
        constraints = [
            self.x[:, 0] == self.xt,
            self.x[:, 1] == self.dynamics(self.x[:, 0], self.u[:, 0]),
            self.umin <= self.u[:, 0], self.u[:, 0] <= self.umax,
            self.vmin <= self.x[2:, 0], self.x[2:, 0] <= self.vmax,
            self.eps[:, 0] == 0,
            self.eps[:, 1] <= self.epsmax_in
        ]

        for t in range(1, self.T):
            self.zag[t] = cp.Parameter((self.N_ag, self.u_dim))
            constraints += [
                self.x[:, t + 1] == self.dynamics(self.x[:, t], self.u[:, t]),
                self.umin <= self.u[:, t], self.u[:, t] <= self.umax,
                self.vmin <= self.x[2:, t], self.x[2:, t] <= self.vmax,
                self.eps[:, t] <= self.epsmax
            ]

            p_t = self.position(self.x[:, t])
            constraints += [self.obs_a[t] @ p_t <= self.obs_b[t] - self.r_ag]

            for j in range(self.N_ag):
                obj += self.gamma1 * self.eps[j, t]
                constraints += [
                    self.eps[j, t] >= 0,
                    self.zag[t][j].T @ p_t - self.ztm[t, j] - (self.r_ag - self.eps[j, t] + 0.06) * self.ztz[t, j] >= 0
                ]
            obj += self.gamma2 * cp.norm(self.u[:, t], 2) ** 2

        # Terminal constraints
        p_T = self.position(self.x[:, self.T])
        constraints += [self.obs_a[self.T] @ p_T <= self.obs_b[self.T] - self.r_ag]
        constraints += [self.x[2:, self.T] == 0]

        self.problem = cp.Problem(cp.Minimize(obj), constraints)

    def unit_vector(self, p, c):
        diff = p - c
        norm = np.linalg.norm(diff)
        return diff / norm if norm >= 1e-8 else np.array([1.0, 0.0])

    def position(self, x):
        return np.array([[1, 0, 0, 0], [0, 1, 0, 0]]) @ x

    def dynamics(self, s, u):
        return self.sys[0] @ s + self.sys[1] @ u

    def compute_obstacle_halfspaces(self):
        if self.static_obstacles is None:
            raise RuntimeError("Static obstacles have not been set. Call set_static_obstacles().")

        val_obs_a, val_obs_b = {}, {}
        for t in range(1, self.T + 1):
            c = self.c_stack[t]
            A_t = np.zeros((self.N_obs, self.u_dim))
            b_t = np.zeros(self.N_obs)

            for j in range(self.N_obs):
                o_j = self.static_obstacles[j]
                diff = o_j - c
                norm_diff = np.linalg.norm(diff)
                a_j = diff / norm_diff if norm_diff >= 1e-8 else np.array([1.0, 0.0])
                b_j = (o_j - self.r_obs * a_j).T @ a_j
                
                A_t[j, :] = a_j
                b_t[j] = b_j

            val_obs_a[t] = A_t
            val_obs_b[t] = b_t

        return val_obs_a, val_obs_b

    def hyperplane(self, pi, pj):
        z = self.unit_vector(pi, pj)
        pm = 0.5 * (pi + pj)
        return z.reshape(-1, 1), pm

    def transform_vector(self, zag, pm, c, T=None):
        return zag, pm + c

    def get_target(self, c):
        c = np.asarray(c)
        if c.shape != (self.T + 1, self.u_dim):
            c = c.reshape(self.T + 1, self.u_dim)
        self.c_stack = c.copy()

    def compute_safe_input(self):
        N_neigh = np.shape(self.obstacles)[0]

        zag_temp = np.zeros((self.T + 1, self.N_ag, self.u_dim, 1))
        pm_temp = np.zeros((self.T + 1, self.N_ag, self.u_dim))
        ztm_temp = np.zeros((self.T, self.N_ag))
        ztz_temp = np.zeros((self.T, self.N_ag))

        self.xt.value = self.state.reshape(-1)

        desired_position = self.desired_input.reshape(-1)
        current_position = self.state[:self.u_dim].reshape(-1)
        e_p = desired_position - current_position
        e_v = -self.state[self.u_dim:].reshape(-1)

        self.e_i += e_p * self.dt
        norm_ei = np.linalg.norm(self.e_i)
        
        if norm_ei > self.max_ei:
            self.e_i = (self.e_i / norm_ei) * self.max_ei
        self.udes.value = self.Kp * e_p + self.Kd * e_v + self.Ki * self.e_i

        val_obs_a, val_obs_b = self.compute_obstacle_halfspaces()
        for t in range(1, self.T + 1):
            self.obs_a[t].value = val_obs_a[t]
            self.obs_b[t].value = val_obs_b[t]

        self.epsmax_in.value = np.array([0.05] * N_neigh + [0.0] * (self.N_ag - N_neigh))
        self.epsmax.value = np.array([0.3] * N_neigh + [0.0] * (self.N_ag - N_neigh))

        for j in range(self.N_ag):
            if j < N_neigh:
                zag_temp[0, j], pm_temp[0, j] = self.hyperplane(
                    self.position(self.state.reshape(-1)), 
                    self.position(self.obstacles[j].reshape(-1))
                )
                zag_temp[1, j], pm_temp[1, j] = self.transform_vector(
                    zag_temp[0, j], pm_temp[0, j], self.c_stack[1] - self.c_stack[0]
                )
            else:
                zag_temp[0, j] = np.zeros((self.u_dim, 1))
                pm_temp[0, j] = [1, 1]
                zag_temp[1, j] = np.zeros((self.u_dim, 1))
                pm_temp[1, j] = [1, 1]

            ztm_temp[0, j] = float(zag_temp[0, j].T @ pm_temp[0, j])
            ztz_temp[0, j] = float(zag_temp[0, j].T @ zag_temp[0, j])

        for t in range(1, self.T):
            for j in range(self.N_ag):
                if j < N_neigh:
                    zag_temp[t + 1, j], pm_temp[t + 1, j] = self.transform_vector(
                        zag_temp[t, j], pm_temp[t, j], self.c_stack[t + 1] - self.c_stack[t]
                    )
                else:
                    zag_temp[t + 1, j] = np.zeros((self.u_dim, 1))
                    pm_temp[t + 1, j] = [1, 1]

                ztm_temp[t, j] = float(zag_temp[t, j].T @ pm_temp[t, j])
                ztz_temp[t, j] = float(zag_temp[t, j].T @ zag_temp[t, j])

            self.zag[t].value = zag_temp[t].reshape(self.N_ag, self.u_dim)

        self.ztm.value = ztm_temp
        self.ztz.value = ztz_temp

        start = time.time()
        try:
            self.problem.solve(verbose=False, solver=cp.CLARABEL)
        except Exception as e:
            print("---- Solver Error ----")
            print(e)
            return None
        self.t_MPC = time.time() - start

        if self.problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            return self.u.value[:, 0]
        else:
            print(f"Problem NOT optimal: {self.problem.status}")
            return None

    def get_next_state(self):
        if self.problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            return self.x.value[:, 1], self.t_MPC, None
        return None, self.t_MPC, None