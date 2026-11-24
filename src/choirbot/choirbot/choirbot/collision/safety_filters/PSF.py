"""Local Predictive Safety Filter (PSF) of MRoPE.

This module implements the per-drone MPC-based safety filter described in
the "Safety Filter Block" section of the paper (problem (min_prob_psf)).
Each drone ``i`` solves, at every sampling instant, a fixed-size convex
problem that minimally modifies its desired (possibly unsafe) input while
enforcing:

* double-integrator dynamics, eq. (pdyn)-(poutput);
* the *compressed* static-obstacle constraint, i.e. the drone position must
  lie inside the safe ellipse ``(p - c_ell)^T M (p - c_ell) <= 1``,
  eq. (constrell)/(safe_ellipse_constraint). The ellipse sequence over the
  horizon is computed upstream by the obstacle-compression node;
* inter-agent collision avoidance through separating hyperplanes with the
  neighbours sensed by ``ClosestRobotGetter``, softened by non-negative
  slack variables, eq. (constr_interagent)-(slackinitial);
* input (acceleration) and velocity bounds, eq. (velbound);
* zero terminal velocity (terminal set).

Mapping between code and paper weights in the cost (predictive:cost):

* ``gamma3`` -> rho_1, weight on ``||u_0 - u_des||^2``;
* ``gamma2`` -> rho_2, weight on ``sum ||u_k||^2`` over the horizon;
* ``gamma1`` -> rho_3, weight on the inter-agent slack variables.

The desired input ``u_des`` is the PID-like law (propdes:exp) applied to the
aggregative reference projected onto the shrunk safe ellipse.
"""
import time

import numpy as np
import scipy.signal as signal
import scipy.linalg as la
import cvxpy as cp

from .safety_filter_strategy import SafetyFilterStrategy


class PredictiveSafetyFilter(SafetyFilterStrategy):
    """Distributed (local) PSF with ellipse-based obstacle compression.

    Args:
        r_ag: drone radius r_dr [m].
        num_agents: maximum number of neighbours handled by the MPC; the
            hyperplane constraints of unused slots are deactivated.
        umin, umax: acceleration bounds [m/s^2] (same for every axis).
        vmin, vmax: velocity bounds [m/s] (same for every axis).
        u_dim, x_dim: input and state dimensions (2 and 4 in the paper).
        gamma1, gamma2, gamma3: cost weights (see module docstring).
        Kp, Kd, Ki: gains of the desired-input law (propdes:exp).
        Horizon: prediction horizon T.
        dt: discretization step of the prediction model [s]; it should match
            the PSF node period (1/freq_collision).
    """

    def __init__(self, r_ag: float = 0.3, num_agents: int = 6, umin: float = -5.0, umax: float = 5.0, vmin: float = -20.0, vmax: float = 20.0, u_dim: int = 2, x_dim: int = 4, gamma1: float = 1e4, gamma2: float = 1.0, gamma3: float = 1.0, Kp: float = 20, Kd: float = 0.1,Ki: float = 0.1, Horizon: int = 10, dt: float = 1/7):
        super().__init__()

        self.r_ag = r_ag
        self.N_ag = num_agents
        self.umin = np.ones(u_dim)*umin
        self.umax = np.ones(u_dim)*umax
        self.vmin = np.ones(u_dim)*vmin
        self.vmax = np.ones(u_dim)*vmax
        self.u_dim = u_dim
        self.x_dim = x_dim
        self.gamma1 = gamma1
        self.gamma2 = gamma2
        self.gamma3 = gamma3
        self.Kp = Kp
        self.Kd = Kd
        self.Ki = Ki
        self.T = Horizon
        self.t_MPC = None               # last solver time [s], logged for the paper plots
        self.dt = dt                    # discretization step of the MPC prediction model [s]
        self.e_i = np.zeros(self.u_dim) # integral of the position error (propdes:exp)
        self.max_ei = 20.0              # anti-windup saturation of the integral term

        # Continuous-time double integrator, state s = [p, v], input u = acceleration.
        Ac = np.array([[0, 0, 1, 0],
                    [0, 0, 0, 1],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0]])
        Bc = np.array([ [0, 0],
                        [0, 0],
                        [1, 0],
                        [0, 1]])
        Cc = np.eye(4)
        Dc = np.zeros((4,2))
        # Zero-order-hold discretization: self.sys = (A, B, C, D, dt)
        self.sys = signal.cont2discrete((Ac,Bc,Cc,Dc),self.dt)

        # Data received from the obstacle-compression node (one entry per prediction step)
        self.c_stack = np.zeros((self.T+1,self.u_dim))                  # predicted target positions
        self.M_stack = np.zeros((self.T+1,self.u_dim,self.u_dim))       # ellipse shape matrices M = (B B)^-1, shrunk by r_ag
        self.M_small = np.zeros((self.u_dim,self.u_dim))                # further shrunk ellipse used to project the reference
        self.c_ell = np.zeros((self.T+1,self.u_dim))                    # ellipse centres
        self.Transf_stack = np.zeros((self.T,self.u_dim,self.u_dim))    # ellipse-to-ellipse transformations

        # ---------------------------------------------------------------
        # MPC decision variables
        # ---------------------------------------------------------------
        self.x = cp.Variable((self.x_dim,self.T+1))             # predicted states
        self.u = cp.Variable((self.u_dim,self.T))               # predicted inputs
        self.eps = cp.Variable((self.N_ag,self.T+1),nonneg=True) # inter-agent slacks

        # ---------------------------------------------------------------
        # MPC parameters (updated at every call, the problem is DPP-compliant
        # so that CVXPY compiles it only once)
        # ---------------------------------------------------------------
        self.udes = cp.Parameter(self.u_dim)        # desired input u_des
        self.xt = cp.Parameter(self.x_dim)          # current measured state
        self.epsmax_in = cp.Parameter(self.N_ag)    # slack bound at the first predicted step
        self.epsmax = cp.Parameter(self.N_ag)       # slack bound eps_max on the rest of the horizon
        self.c = cp.Parameter((self.T,self.u_dim))
        self.M = {}
        self.Msqrt = {}                             # M^(1/2), used to write the ellipse constraint as a norm
        self.zag = {}                               # hyperplane normals w.r.t. each neighbour
        self.ztm = cp.Parameter((self.T,self.N_ag)) # z^T p_m (p_m = hyperplane point)
        self.ztz = cp.Parameter((self.T,self.N_ag)) # z^T z
        self.ctMc = cp.Parameter(self.T+1)          # c_ell^T M c_ell
        self.Mc = cp.Parameter((self.T+1,self.u_dim)) # M c_ell

        # ---------------------------------------------------------------
        # Cost (predictive:cost) and constraints (min_prob_psf)
        # ---------------------------------------------------------------
        obj = self.gamma3*cp.norm(self.u[:,0] - self.udes,2)**2
        constraints = []
        constraints += [self.x[:,0] == self.xt]                                         # (pinitial)
        constraints += [self.x[:,1] == self.dynamics(self.x[:,0],self.u[:,0])]          # (pdyn)
        constraints += [self.umin <= self.u[:,0], self.u[:,0] <= self.umax]             # (velbound) - input
        constraints += [self.vmin <= self.x[2:,0], self.x[2:,0] <= self.vmax]           # (velbound) - velocity
        constraints += [self.eps[:,0] == 0]                                             # (slackinitial)
        constraints += [self.eps[:,1] <= self.epsmax_in]
        for t in range(1,self.T):
            self.M[t] = cp.Parameter((self.u_dim,self.u_dim),PSD=True)
            self.Msqrt[t] = cp.Parameter((self.u_dim,self.u_dim))
            self.zag[t] = cp.Parameter((self.N_ag,self.u_dim))
            constraints += [self.x[:,t+1] == self.dynamics(self.x[:,t],self.u[:,t])]
            constraints += [self.umin <= self.u[:,t], self.u[:,t] <= self.umax]
            constraints += [self.vmin <= self.x[2:,t], self.x[2:,t] <= self.vmax]
            constraints += [self.eps[:,t] <= self.epsmax]                               # (slackbound)
            # Safe-ellipse constraint (constrell), expanded as
            # ||M^(1/2) p||^2 + c^T M c - 2 c^T M p <= 1 (0.99 adds a small numerical margin)
            constraints += [cp.norm(self.Msqrt[t]@self.position(self.x[:,t]).T)**2 + self.ctMc[t] - self.Mc[t].T@self.position(self.x[:,t]) - self.position(self.x[:,t]).T@self.Mc[t] <= 0.99]
            obj += self.gamma2*cp.norm(self.u[:,t])**2
            for j in range(self.N_ag):
                obj += self.gamma1*self.eps[j,t]
                constraints += [self.eps[j,t] >= 0]
                # Inter-agent separating hyperplane (constr_interagent):
                # z^T p - z^T p_m >= (r_ag - eps + margin) ||z||^2, margin = 0.06 m
                constraints += [self.zag[t][j].T@self.position(self.x[:,t]) - self.ztm[t,j] - (self.r_ag - self.eps[j,t] + 0.06)*self.ztz[t,j] >= 0]
        # Terminal step: safe ellipse + zero velocity (terminal set X^T)
        self.M[self.T] = cp.Parameter((self.u_dim,self.u_dim),PSD=True)
        self.Msqrt[self.T] = cp.Parameter((self.u_dim,self.u_dim))
        constraints += [cp.norm(self.Msqrt[self.T]@self.position(self.x[:,self.T]).T)**2 + self.ctMc[self.T] - self.Mc[self.T].T@self.position(self.x[:,self.T]) - self.position(self.x[:,self.T]).T@self.Mc[self.T] <= 0.99]
        constraints += [self.x[2:,self.T] == 0]

        self.problem = cp.Problem(cp.Minimize(obj),constraints)

        self.plot_timer = 0

    def unit_vector(self,p,c):
        return (p-c)/np.linalg.norm(p-c)

    def position(self,x):
        """Output map selecting the position from the state (poutput)."""
        C = np.array([[1, 0, 0, 0],
                    [0, 1, 0, 0]])
        return C@x

    def dynamics(self,s, u):
        """Discrete-time double integrator s+ = A s + B u (pdyn)."""
        return self.sys[0]@s + self.sys[1]@u

    def project_onto_ellipse(self,p, c, M):
        """Radial projection of ``p`` onto the ellipse {x : (x-c)^T M (x-c) <= 1}."""
        if (p-c).T@M@(p-c) <= 1:
            return p

        p_star = c + (1/np.sqrt((p-c).T@M@(p-c))) * (p-c)
        return p_star

    def compute_safe_input(self):
        """Solve the PSF problem and return the safe input u_0 (None if infeasible).

        Uses ``self.state`` (current state), ``self.desired_input`` (aggregative
        reference position) and ``self.obstacles`` (positions of the sensed
        neighbours), which are set by the ROS wrapper before each call.
        """
        N_neigh = np.shape(self.obstacles)[0]
        zag_temp = np.zeros((self.T+1,self.N_ag,self.u_dim,1))
        pm_temp = np.zeros((self.T+1,self.N_ag,self.u_dim))
        ztm_temp = np.zeros((self.T,self.N_ag))
        ztz_temp = np.zeros((self.T,self.N_ag))
        self.xt.value = self.state.reshape(-1)

        # Desired input (propdes:exp): PID on the reference projected onto the shrunk ellipse
        p_projected = self.project_onto_ellipse(self.desired_input.reshape(-1), self.c_ell[1], self.M_small)
        e_p = p_projected - self.state[:self.u_dim].reshape(-1)
        e_v = - self.state[self.u_dim:].reshape(-1)     # reference velocity is zero
        self.e_i += e_p * self.dt
        norm_ei = np.linalg.norm(self.e_i)

        if norm_ei > self.max_ei:
            self.e_i = (self.e_i / norm_ei) * self.max_ei

        self.udes.value = self.Kp*e_p + self.Kd*e_v + self.Ki*self.e_i

        self.c.value = self.c_stack[:-1]
        # Slack bounds: active only for the slots filled by real neighbours
        self.epsmax_in.value = np.array([0.05] * N_neigh + [0] * (self.N_ag - N_neigh))
        self.epsmax.value = np.array([0.3] * N_neigh + [0] * (self.N_ag - N_neigh))

        # Separating hyperplanes with each neighbour at the current step.
        # Unused slots get a null normal, so that the constraint is trivially satisfied.
        for j in range(self.N_ag):
            if j < N_neigh:
                zag_temp[0,j], pm_temp[0,j] = self.hyperplane(self.position(self.state.reshape(-1)),self.position(self.obstacles[j].reshape(-1)))
                zag_temp[1,j], pm_temp[1,j] = self.transform_vector(zag_temp[0,j],pm_temp[0,j],self.c_stack[1]-self.c_stack[0],self.Transf_stack[0])
            else:
                zag_temp[0,j] = np.zeros((self.u_dim,1))
                pm_temp[0,j] = [1,1]
                zag_temp[1,j] = np.zeros((self.u_dim,1))
                pm_temp[1,j] = [1,1]
            ztm_temp[0,j] = zag_temp[0,j].T@pm_temp[0,j]
            ztz_temp[0,j] = zag_temp[0,j].T@zag_temp[0,j]

        # Propagate the hyperplanes along the horizon by translating them with
        # the motion of the safe-ellipse centre, and load the ellipse parameters.
        for t in range(1,self.T):
            for j in range(self.N_ag):
                if j < N_neigh:
                    zag_temp[t+1,j], pm_temp[t+1,j] = self.transform_vector(zag_temp[t,j],pm_temp[t,j],self.c_ell[t+1]-self.c_ell[t],self.Transf_stack[t])
                    ztm_temp[t,j] = zag_temp[t,j].T@pm_temp[t,j]
                    ztz_temp[t,j] = zag_temp[t,j].T@zag_temp[t,j]
                else:
                    zag_temp[t+1,j] = np.zeros((self.u_dim,1))
                    pm_temp[t+1,j] = [1,1]
                ztm_temp[t,j] = zag_temp[t,j].T@pm_temp[t,j]
                ztz_temp[t,j] = zag_temp[t,j].T@zag_temp[t,j]
            self.zag[t].value = zag_temp[t].reshape(self.N_ag,self.u_dim)
            self.M[t].value = self.M_stack[t]
            self.Msqrt[t].value = la.sqrtm(self.M_stack[t])
        self.ztm.value = ztm_temp
        self.ztz.value = ztz_temp
        self.ctMc.value = np.einsum('ij,ij->i',self.c_ell,np.einsum('ijk,ik->ij',self.M_stack,self.c_ell))
        self.Mc.value = np.einsum('ijk,ik->ij',self.M_stack,self.c_ell)
        self.M[self.T].value = self.M_stack[self.T]
        self.Msqrt[self.T].value = la.sqrtm(self.M_stack[self.T])

        start = time.time()
        try:
            self.problem.solve(verbose=False,solver=cp.CLARABEL)
        except:
            print(f'---- Solver Error ----')
            return None

        self.t_MPC = time.time() - start

        if self.problem.status == cp.OPTIMAL:
            return self.u.value[:,0]
        else:
            print(f'Problem NOT optimal: {self.problem.status}')
            return None

    def hyperplane(self,pi,pj):
        """Separating hyperplane between drone ``pi`` and neighbour ``pj``.

        Returns the normal ``z`` (pointing towards ``pi``) and the midpoint ``pm``.
        """
        z = self.unit_vector(pi,pj)
        pm = 0.5*(pi + pj)
        return z.reshape(-1,1),pm

    def transform_vector(self,zag,pm,c,T):
        """Translate a hyperplane by the displacement ``c`` of the ellipse centre."""
        p = pm + c
        return zag,p

    def get_ellipse(self,Blist,cellist):
        """Store the ellipse sequence received from the compression node.

        The node publishes, for every prediction step, the ellipse
        E = {B u + c_ell : ||u|| <= 1}. Here it is converted to the shape
        matrix M = (B B)^-1 and shrunk by the drone radius r_ag, so that the
        whole drone body stays inside the original ellipse
        (safe_ellipse_constraint). ``M_small`` is an additionally shrunk copy
        (factor 1.5 r_ag) used to project the reference position.
        """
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
            # Linear map between consecutive ellipses (rotation + axis scaling)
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

    def get_target(self,c):
        """Store the predicted target trajectory over the horizon."""
        self.c_stack = np.array(c).reshape(self.T+1,self.u_dim)

    def get_next_state(self):
        """Return the predicted next state, the solver time and ``M_small`` (for logging)."""
        if self.problem.status == cp.OPTIMAL or self.problem.status == cp.OPTIMAL_INACCURATE:
            return self.x.value[:,1], self.t_MPC,self.M_small
        else:
            return None,self.t_MPC, self.M_small
