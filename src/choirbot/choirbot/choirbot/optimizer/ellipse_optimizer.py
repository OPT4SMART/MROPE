"""Maximum-volume inscribed ellipse problem (safe ellipse) used by the distributed obstacle compression.

Given the target position c (used as ellipse centre) and a set of half-spaces a_j^T p <= b_j, it solves

    max_B  log det(B)   s.t.  ||B a_j|| + a_j^T c <= b_j,  B >= 0,

whose solution {B u + c : ||u|| <= 1} is the largest ellipse centred at c contained in the obstacle-free polytope. Half-spaces are grouped in three fixed-size CVXPY parameters (bounding box, local obstacles, constraints received from neighbours) so the problem is DPP and compiled only once. After solving, the active constraints are extracted and returned to the consensus algorithm.
"""
import time
import numpy as np
import cvxpy as cp
from typing import Dict, List, Tuple
from threading import Event

from .optimizer import Optimizer 

class EllipseOptimizer(Optimizer):
    def __init__(self, settings: dict = None, max_local_obs=4, max_neigh_constr=16):
        super().__init__(settings)
        
        self.obs = None
        self.r_obs = None
        self.c = None
        self.a_local_list = []
        self.b_local_list = []
        
        self.box_a = np.zeros((4, 2))
        self.box_b = np.zeros(4)
        
        self.B_solved = None
        self.active_constr = {"a": [], "b": []}
        self.cost = 0.0
        
        # --- DPP parameters (fixed sizes) ---
        self.MAX_LOCAL = max_local_obs
        self.MAX_NEIGH = max_neigh_constr
        
        self.a_box_p = cp.Parameter((4, 2))
        self.d_box_p = cp.Parameter(4)
        
        self.a_local_p = cp.Parameter((self.MAX_LOCAL, 2))
        self.d_local_p = cp.Parameter(self.MAX_LOCAL)
        
        self.a_neigh_p = cp.Parameter((self.MAX_NEIGH, 2))
        self.d_neigh_p = cp.Parameter(self.MAX_NEIGH)
        
        self.problem = None
        self.B_var = None

    def _unit_vector(self, p: np.ndarray, c: np.ndarray) -> np.ndarray:
        diff = p - c
        norm = np.linalg.norm(diff)
        if norm < 1e-6:
            return np.array([1.0, 0.0])
        return diff / norm

    def initialize(self, guidance, halt_event: Event = None):
        super().initialize(guidance, halt_event)
        
        c_temp = np.zeros(2)
        box = 20.0
        
        self.box_a[0] = self._unit_vector(np.array([0, box]), c_temp)
        self.box_b[0] = (np.array([0, box])).T @ self.box_a[0]
        
        self.box_a[1] = self._unit_vector(np.array([0, -box]), c_temp)
        self.box_b[1] = (np.array([0, -box])).T @ self.box_a[1]
        
        self.box_a[2] = self._unit_vector(np.array([box, 0]), c_temp)
        self.box_b[2] = (np.array([box, 0])).T @ self.box_a[2]
        
        self.box_a[3] = self._unit_vector(np.array([-box, 0]), c_temp)
        self.box_b[3] = (np.array([-box, 0])).T @ self.box_a[3]

        # Build the DPP problem only once, at start-up
        self._build_dpp_problem()

    def _build_dpp_problem(self):
        self.B_var = cp.Variable((2, 2), symmetric=True)
        constraints = [self.B_var >> 0]
        
        # Vectorized constraints: cp.norm along axis 0 groups all the
        # constraints of a group in a single matrix operation (fast compilation).
        # ||B a|| + a^T c <= b is written as ||B a|| <= d with d = b - a^T c (parameter 'd')
        
        constraints.append(cp.norm(self.B_var @ self.a_box_p.T, axis=0) <= self.d_box_p)
        constraints.append(cp.norm(self.B_var @ self.a_local_p.T, axis=0) <= self.d_local_p)
        constraints.append(cp.norm(self.B_var @ self.a_neigh_p.T, axis=0) <= self.d_neigh_p)
        
        objective = cp.Maximize(cp.log_det(self.B_var))
        self.problem = cp.Problem(objective, constraints)

    def create_problem(self, neigh_constraints: Dict[str, List[np.ndarray]], c: np.ndarray):
        self.c = np.array(c).flatten()
        self.neigh_constraints = neigh_constraints
        
        self.a_local_list = []
        self.b_local_list = []
        
        if hasattr(self, 'obs_list') and self.obs_list is not None and len(self.obs_list) > 0:
            for obs in self.obs_list:
                a = self._unit_vector(obs, self.c)
                b = (obs - self.r_obs * a).T @ a
                self.a_local_list.append(a)
                self.b_local_list.append(b)

    def optimize(self):
        if self._halt_event is not None and self._halt_event.is_set():
            return

        # ==========================================
        # PARAMETER UPDATE (no recompilation here)
        # ==========================================
        
        # 1. Box
        a_box_val = np.zeros((4, 2))
        d_box_val = np.zeros(4)
        for i in range(4):
            a_box_val[i] = self.box_a[i]
            d_box_val[i] = self.box_b[i] - self.box_a[i].T @ self.c
        self.a_box_p.value = a_box_val
        self.d_box_p.value = d_box_val
        
        # --- 2. Local ---
        a_loc_val = np.zeros((self.MAX_LOCAL, 2))
        d_loc_val = np.ones(self.MAX_LOCAL) * 1000.0
        n_loc = min(len(self.a_local_list), self.MAX_LOCAL)
        
        if n_loc > 0:
            # Vectorized slicing
            a_arr = np.array(self.a_local_list[:n_loc])
            b_arr = np.array(self.b_local_list[:n_loc])
            a_loc_val[:n_loc] = a_arr
            d_loc_val[:n_loc] = b_arr - (a_arr @ self.c)
            
        self.a_local_p.value = a_loc_val
        self.d_local_p.value = d_loc_val
        
        # --- 3. Neighbors ---
        a_neigh_val = np.zeros((self.MAX_NEIGH, 2))
        d_neigh_val = np.ones(self.MAX_NEIGH) * 1000.0
        
        if self.neigh_constraints and "a" in self.neigh_constraints:
            n_neigh = min(len(self.neigh_constraints["a"]), self.MAX_NEIGH)
            if n_neigh > 0:
                a_arr = np.array(self.neigh_constraints["a"][:n_neigh])
                b_arr = np.array(self.neigh_constraints["b"][:n_neigh])
                a_neigh_val[:n_neigh] = a_arr
                d_neigh_val[:n_neigh] = b_arr - (a_arr @ self.c)
                
        self.a_neigh_p.value = a_neigh_val
        self.d_neigh_p.value = d_neigh_val
        
        # ==========================================
        # SOLVE
        # ==========================================
        try:
            self.problem.solve(
                solver=cp.CLARABEL,
                warm_start=True,
                max_iter=400,
                tol_feas=1e-3,
                tol_gap_rel=1e-3,
                time_limit=0.08
            )
        except Exception as e:
            if self.guidance:
                self.guidance.get_logger().error(f"[Optimizer Error] Solver failed: {e}")
            self.B_solved = np.eye(2) * 0.1
            self.active_constr = {"a": [], "b": []}
            self.cost = 0.0
            return

        if self.problem.status not in ["optimal", "optimal_inaccurate"]:
            if self.guidance:
                self.guidance.get_logger().warn(f"[Optimizer Warning] Problem not optimal: {self.problem.status}")
            self.B_solved = np.eye(2) * 0.1 
            self.active_constr = {"a": [], "b": []}
            self.cost = 0.0
        else:
            self.B_solved = self.B_var.value
            self.cost = self.problem.value
            self._extract_active_constraints()

    def _extract_active_constraints(self):
        self.active_constr = {"a": [], "b": []}
        tol = 1e-3
        
        # Merge local and received constraints
        a_all = self.a_local_list + (self.neigh_constraints.get("a", []) if self.neigh_constraints else [])
        b_all = self.b_local_list + (self.neigh_constraints.get("b", []) if self.neigh_constraints else [])
        
        if len(a_all) == 0:
            return
            
        a_arr = np.array(a_all) # Shape (N, 2)
        b_arr = np.array(b_all) # Shape (N,)
        
        # Vectorized check: | ||B a|| + a^T c - b | <= tol
        B_a = a_arr @ self.B_solved.T           # (N, 2) @ (2, 2) -> (N, 2)
        norms = np.linalg.norm(B_a, axis=1)     # (N,)
        a_dot_c = a_arr @ self.c                # (N,)
        
        # Boolean mask of the active constraints
        active_mask = np.abs(norms + a_dot_c - b_arr) <= tol
        
        if np.any(active_mask):
            # Keep only the active constraints (as lists, to be sent to the neighbours)
            self.active_constr["a"] = a_arr[active_mask].tolist()
            self.active_constr["b"] = b_arr[active_mask].tolist()
            
    def get_result(self) -> Tuple[np.ndarray, Dict[str, List[np.ndarray]]]:
        return self.B_solved, self.active_constr

    def get_cost(self) -> float:
        return self.cost