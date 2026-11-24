"""Centralized Predictive Safety Filter (baseline).

Baseline adapted from Safaoui et al. (2024) used in the Monte Carlo comparison against the number of drones N in {4, 6, 8}. Instead of one local MPC per drone, a single MPC stacks the states and inputs of all drones and enforces every pairwise inter-agent hyperplane constraint jointly (N(N-1)/2 slack variables), together with the same safe-ellipse, input and velocity constraints of :class:`PredictiveSafetyFilter`. Its size grows with N, which is the effect shown in the paper.
"""
import numpy as np
import scipy.signal as signal
import scipy.linalg as la
import cvxpy as cp
import time
from .safety_filter_strategy import SafetyFilterStrategy

class CentralizedPredictiveSafetyFilter(SafetyFilterStrategy):
    def __init__(self, r_ag: float = 0.3, num_agents: int = 6, umin: float = -5.0, umax: float = 5.0, 
                 vmin: float = -20.0, vmax: float = 20.0, u_dim: int = 2, x_dim: int = 4, 
                 gamma1: float = 1e4, gamma2: float = 1.0, gamma3: float = 1.0, 
                 Kp: float = 20, Kd: float = 0.1, Ki: float = 0.1, Horizon: int = 10, dt: float = 1/7):
        super().__init__()
        
        # Base parameters
        self.r_ag = r_ag
        self.N_ag = num_agents
        self.u_dim = u_dim
        self.x_dim = x_dim
        self.T = Horizon
        self.dt = dt  # discretization step of the prediction model [s]
        self.gamma1, self.gamma2, self.gamma3 = gamma1, gamma2, gamma3
        self.Kp, self.Kd, self.Ki = Kp, Kd, Ki
        self.e_i_list = np.zeros((self.N_ag, self.u_dim))
        self.max_ei = 20.0
        
        self.umin_vec = np.ones(u_dim) * umin
        self.umax_vec = np.ones(u_dim) * umax
        self.vmin_vec = np.ones(u_dim) * vmin
        self.vmax_vec = np.ones(u_dim) * vmax

        Ac = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]])
        Bc = np.array([[0, 0], [0, 0], [1, 0], [0, 1]])
        Cc = np.eye(4)
        Dc = np.zeros((4, 2))
        self.sys = signal.cont2discrete((Ac, Bc, Cc, Dc), self.dt)
        self.Ad = self.sys[0]
        self.Bd = self.sys[1]

        self.x = cp.Variable((self.x_dim * self.N_ag, self.T + 1))
        self.u = cp.Variable((self.u_dim * self.N_ag, self.T))
        
        self.n_pairs = int(self.N_ag * (self.N_ag - 1) / 2)
        self.eps = cp.Variable((self.n_pairs, self.T + 1), nonneg=True)

        self.xt_all = cp.Parameter(self.x_dim * self.N_ag)
        self.udes_all = cp.Parameter(self.u_dim * self.N_ag)
        
        self.ctMc = cp.Parameter(self.T + 1)
        self.Mc = cp.Parameter((self.T + 1, self.u_dim)) 
        self.Msqrt = {}
        for t in range(1, self.T + 1):
            self.Msqrt[t] = cp.Parameter((self.u_dim, self.u_dim))

        self.zag = {} 
        for t in range(self.T):
            self.zag[t] = cp.Parameter((self.n_pairs, self.u_dim))

        obj = 0
        constraints = [self.x[:, 0] == self.xt_all]

        for i in range(self.N_ag):
            idx_u = slice(i * self.u_dim, (i + 1) * self.u_dim)
            idx_x = slice(i * self.x_dim, (i + 1) * self.x_dim)
            idx_p = slice(i * self.x_dim, i * self.x_dim + 2)       # position (x, y)
            idx_v = slice(i * self.x_dim + 2, (i + 1) * self.x_dim) # velocity (vx, vy)
            
            obj += self.gamma3 * cp.sum_squares(self.u[idx_u, 0] - self.udes_all[idx_u])
            
            for t in range(self.T):
                constraints += [self.x[idx_x, t+1] == self.Ad @ self.x[idx_x, t] + self.Bd @ self.u[idx_u, t]]
                
                constraints += [self.umin_vec <= self.u[idx_u, t], self.u[idx_u, t] <= self.umax_vec]
                constraints += [self.vmin_vec <= self.x[idx_v, t], self.x[idx_v, t] <= self.vmax_vec]
                
                pos = self.x[idx_p, t]
                constraints += [cp.sum_squares(self.Msqrt[t+1] @ pos) + self.ctMc[t+1] 
                                - 2 * self.Mc[t+1].T @ pos <= 0.99]
                
                if t > 0: 
                    obj += self.gamma2 * cp.sum_squares(self.u[idx_u, t])

        pair_idx = 0
        for i in range(self.N_ag):
            for j in range(i + 1, self.N_ag):
                constraints += [self.eps[pair_idx, 0] == 0]
                for t in range(1, self.T):
                    idx_i = slice(i * self.x_dim, i * self.x_dim + 2)
                    idx_j = slice(j * self.x_dim, j * self.x_dim + 2)
                    
                    pos_rel = self.x[idx_i, t] - self.x[idx_j, t]
                    
                    constraints += [self.zag[t][pair_idx] @ pos_rel >= 2 * self.r_ag - self.eps[pair_idx, t] + 0.06]
                    
                    obj += self.gamma1 * self.eps[pair_idx, t]
                    constraints += [self.eps[pair_idx, t] <= 0.3]
                pair_idx += 1

        # Problema finale
        self.problem = cp.Problem(cp.Minimize(obj), constraints)

    def compute_safe_input(self):
        self.xt_all.value = self.state.flatten()

        udes_temp = np.zeros((self.N_ag, self.u_dim))
        
        for i in range(self.N_ag):
            idx_x = slice(i * self.x_dim, (i + 1) * self.x_dim)
            idx_u = slice(i * self.u_dim, (i + 1) * self.u_dim)
            
            state_i = self.state[idx_x].flatten()
            des_input_i = self.desired_input[idx_u].flatten()
            
            p_projected = self.project_onto_ellipse(des_input_i, self.c_ell[1], self.M_small)
            
            e_p = p_projected - state_i[:self.u_dim]
            e_v = - state_i[self.u_dim : self.u_dim * 2]
            
            if np.linalg.norm(self.e_i_list[i][:2]) < self.max_ei:
                self.e_i_list[i] += e_p * self.dt
                
            udes_temp[i] = self.Kp * e_p + self.Kd * e_v + self.Ki * self.e_i_list[i]
            
        self.udes_all.value = udes_temp.flatten()

        self.ctMc.value = np.einsum('ij,ij->i', self.c_ell, np.einsum('ijk,ik->ij', self.M_stack, self.c_ell))
        self.Mc.value = np.einsum('ijk,ik->ij', self.M_stack, self.c_ell)
        
        for t in range(1, self.T + 1):
            self.Msqrt[t].value = la.sqrtm(self.M_stack[t])

        zag_temp = np.zeros((self.T, self.n_pairs, self.u_dim))
        pair_idx = 0
        
        for i in range(self.N_ag):
            for j in range(i + 1, self.N_ag):
                pi = self.state[i * self.x_dim : i * self.x_dim + self.u_dim].flatten()
                pj = self.state[j * self.x_dim : j * self.x_dim + self.u_dim].flatten()
                
                z, _ = self.hyperplane(pi, pj)
                
                for t in range(self.T):
                    zag_temp[t, pair_idx] = z.flatten()
                pair_idx += 1

        for t in range(self.T):
            self.zag[t].value = zag_temp[t]

        start = time.time()
        try:
            self.problem.solve(verbose=False, solver=cp.CLARABEL)
        except Exception as e:
            print(f'---- Solver Error: {e} ----')
            return None
        
        self.t_MPC = time.time() - start

        if self.problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            return self.u.value[:, 0].reshape(self.N_ag, self.u_dim),self.t_MPC
        else:
            print(f'Problem NOT optimal: {self.problem.status}')
            return None, self.t_MPC
        
    def unit_vector(self,p,c):
        return (p-c)/np.linalg.norm(p-c)

    def position(self,x):
        C = np.array([[1, 0, 0, 0],
                    [0, 1, 0, 0]])
        return C@x

    def dynamics(self,s, u):
        # Double integrator
        return self.sys[0]@s + self.sys[1]@u
        
    def project_onto_ellipse(self,p, c, M):
        if (p-c).T@M@(p-c) <= 1:
            return p

        p_star = c + (1/np.sqrt((p-c).T@M@(p-c))) * (p-c)
        return p_star
    
    def get_target(self,c):
        self.c_stack = np.array(c).reshape(self.T+1,self.u_dim)

    def get_next_state(self):
        if self.problem.status == cp.OPTIMAL or self.problem.status == cp.OPTIMAL_INACCURATE:
            return self.x.value[:,1], self.t_MPC,self.M_small
        else:
            return None,self.t_MPC, self.M_small
        
    def hyperplane(self,pi,pj):
        z = self.unit_vector(pi,pj)
        pm = 0.5*(pi + pj)
        return z.reshape(-1,1),pm

    def transform_vector(self,zag,pm,c,T):
        p = pm + c
        return zag,p

    def get_ellipse(self,Blist,cellist):
        self.c_ell = np.array(cellist).reshape(self.T+1,self.u_dim)
        B = np.array(Blist)
        M = np.zeros((self.T+1, 2, 2))
        M_small = np.zeros((2, 2))
        Tr = np.zeros((self.T, 2, 2))
        M[0] = np.linalg.inv(B[0]@B[0])
        e,_ = np.linalg.eig(M[0])
        eps = 1/(1-self.r_ag*np.sqrt(np.max(e)))**2
        M[0,0,0] *= eps
        M[0,1,1] *= eps
        eprec,vprec = np.linalg.eig(M[0])
        Rprec = vprec.T
        for t in range(1,self.T+1):
            M[t] = np.linalg.inv(B[t]@B[t]) 
            e,_ = np.linalg.eig(M[t])
            eps = 1/(1-self.r_ag*np.sqrt(np.max(e)))**2
            M[t,0,0] *= eps
            M[t,1,1] *= eps
            if t == 1:
                M_small = np.copy(M[t])
                e_small,_ = np.linalg.eig(M_small)
                eps_small = 1/(1-self.r_ag*1.5*np.sqrt(np.max(e_small)))**2
                M_small[0,0] *= eps_small
                M_small[1,1] *= eps_small
            e,v = np.linalg.eig(M[t])
            if e[1]/e[0] - 1 <= 1e-4:
                v = np.copy(vprec)
            v[0] = v[0]/np.linalg.norm(v[0])
            v[1] = v[1]/np.linalg.norm(v[1])
            R = v.T
            D = np.diag(np.sqrt(e/eprec))
            Tr[t-1] = R@D@Rprec.T
            eprec = np.copy(e)
            vprec = np.copy(v)
            Rprec = np.copy(R)
        self.M_stack = M
        self.M_small = M_small
        self.Transf_stack = Tr 


    def filter_desired_input(self, all_states: list, all_desired_inputs: list, obstacles: list):
        """
        Versione Centralizzata: accetta le liste di stati e input per TUTTI gli agenti
        e li impila in vettori colonna per mantenere la compatibilità con la classe padre.
        """
        self.state_dim = len(all_states[0]) if len(all_states) > 0 else self.x_dim
        self.input_dim = len(all_desired_inputs[0]) if len(all_desired_inputs) > 0 else self.u_dim

        self.state = np.array(all_states).reshape((self.N_ag * self.state_dim, 1))
        self.desired_input = np.array(all_desired_inputs).reshape((self.N_ag * self.input_dim, 1))

        self.obstacles = [np.array(obstacle).reshape((-1, 1)) for obstacle in obstacles]

        safe_input = self.compute_safe_input()

        return safe_input