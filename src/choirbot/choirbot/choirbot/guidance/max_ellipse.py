"""Distributed ellipse consensus (constraint-consensus and distributed safe-ellipse algorithms of the paper).

:class:`EllipseOptimizationGuidance` is the ROS 2 node run by each drone; :class:`EllipseOptimizationThread` implements one compression step:

* Phase 1 - constraint consensus at the current target position: for N rounds, each drone solves the maximum-volume inscribed ellipse problem with its local hyperplanes plus the ones received so far, extracts the active constraints and exchanges them with its neighbours. The number of rounds after which the set stopped changing and the Phase-1 time are logged to ``consensus_metrics_agent_<id>.csv`` (Table 'Convergence and Computational Performance', 50-run Monte Carlo).
* Phase 2 - local propagation: the final active set is re-centred on the predicted target positions and the maximum-volume inscribed ellipse problem is solved locally for the rest of the horizon.

The resulting matrices B (one per step) are published on ``ellipse_traj``.
"""
import numpy as np
from geometry_msgs.msg import Vector3
from std_msgs.msg import Empty, Float64MultiArray
import time
import csv
import os

from .optimization_thread import OptimizationThread 
from ..communicator import TimeVaryingCommunicator
from ..optimizer import EllipseOptimizer
from ..guidance import OptimizationGuidance

class EllipseOptimizationThread(OptimizationThread):
    
    def do_optimize(self):
        t_start_total = time.time()
        target_traj = self.guidance.get_target()
        if target_traj is None or len(target_traj) <= 1:
            return

        Horizon = self.guidance.Horizon
        N = self.guidance.N
        
        B_matrices = np.zeros((Horizon, 2, 2))
        
        # ---------------------------------------------------------
        # PHASE 1: CONSTRAINT CONSENSUS
        # ---------------------------------------------------------
        c_current = target_traj[1] 
        
        neigh_constr = {"a": [], "b": []}

        # --- Monte Carlo metrics ---
        last_change_step = 0  
        t_phase1_only = 0.0

        for k in range(N):
            if self._halt_event.is_set():
                return
            
            t_iter_start = time.time()
            
            # 1. Store the constraint set BEFORE optimizing and communicating
            old_neigh_constr_a = list(neigh_constr["a"])
            
            self.optimizer.create_problem(neigh_constr, c_current)
            self.optimizer.optimize()
            
            _, active_constr = self.optimizer.get_result()
            
            try:
                data = self.guidance.communicator.neighbors_exchange(
                    send_obj=active_constr,
                    in_neighbors=self.guidance.in_neighbors,
                    out_neighbors=self.guidance.out_neighbors,
                    dict_neigh=False
                )
            except Exception as e:
                self.guidance.get_logger().error(f"Communicator error: {e}")
                return

            if self._halt_event.is_set():
                return
            
            # 2. New set = own active constraints + (non-duplicate) neighbours' ones
            neigh_constr = {"a": list(active_constr["a"]), "b": list(active_constr["b"])}
            
            if data is not None:
                for j, msg in data.items():
                    a_j = msg["a"]
                    b_j = msg["b"]
                    
                    for idx, a_vec in enumerate(a_j):
                        is_duplicate = any(np.allclose(a_vec, y, atol=1e-3) for y in neigh_constr["a"])
                        if not is_duplicate:
                            neigh_constr["a"].append(a_vec)
                            neigh_constr["b"].append(b_j[idx])
                            
            t_phase1_only += (time.time() - t_iter_start)
            
            # --- Did the set actually change? ---
            sets_are_equal = (len(old_neigh_constr_a) == len(neigh_constr["a"]))
            if sets_are_equal:
                for a_vec in neigh_constr["a"]:
                    if not any(np.allclose(a_vec, old_a, atol=1e-3) for old_a in old_neigh_constr_a):
                        sets_are_equal = False
                        break
            
            # Iteration of the last change = convergence iteration
            if not sets_are_equal:
                last_change_step = k + 1  

        B_0, final_active_constr = self.optimizer.get_result()
        B_matrices[0] = B_0
        
        # --- Save Monte Carlo metrics to CSV ---
        
        # Output folder passed by the launch file (save_path parameter); no logging if unset.
        # Columns: convergence iteration, Phase-1 time [ms], number of final active constraints.
        base_path = getattr(self.guidance, 'save_path', None)
        if base_path:
            os.makedirs(base_path, exist_ok=True)
            log_file = os.path.join(base_path, f"consensus_metrics_agent_{self.guidance.agent_id}.csv")

            file_exists = os.path.isfile(log_file)
            with open(log_file, mode='a', newline='') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["Iterazioni_Convergenza", "Tempo_Fase1_ms", "Num_Vincoli_Finali"])
                writer.writerow([last_change_step, t_phase1_only * 1000, len(final_active_constr["a"])])

        t_end1 = time.time() - t_start_total
        
        # ---------------------------------------------------------
        # PHASE 2: LOCAL OPTIMIZATION over the rest of the horizon
        # ---------------------------------------------------------
        for k in range(2, Horizon + 1):
            if self._halt_event.is_set():
                return
            
            c_k = target_traj[k]
            
            self.optimizer.create_problem(final_active_constr, c_k)
            self.optimizer.optimize()
            
            B_k, _ = self.optimizer.get_result()
            B_matrices[k-1] = B_k 
            
        t_end2 = time.time() - t_start_total - t_end1    

        if 1000*(t_end1 + t_end2) > 100:
            self.guidance.get_logger().warn(f"Total optimization time: {1000*(t_end1 + t_end2):.1f} ms (Phase 1: {1000*t_end1:.1f} ms, Phase 2: {1000*t_end2:.1f} ms)")
            
        self.guidance.B_matrices = B_matrices
        self.guidance.active_constr = final_active_constr

    def calculate_obstacles(self, c, a, b):
        intersection = c + (b - a.T @ c) * a
        return intersection + self.guidance.r_obs * self._unit_vector(intersection, c)

    def transform(self, c, obs):
        a_list = []
        b_list = []
        for o in obs:
            a = self._unit_vector(o, c)
            a_list.append(a)
            b_list.append((o - self.guidance.r_obs * a).T @ a)
        return {"a": a_list, "b": b_list}

    def _unit_vector(self, p, c):
        diff = p - c
        norm = np.linalg.norm(diff)
        if norm < 1e-6: return np.array([1.0, 0.0])
        return diff / norm
    
class EllipseOptimizationGuidance(OptimizationGuidance):

    def __init__(self, optimizer: EllipseOptimizer, 
                 pose_handler: str=None, pose_topic: str=None,
                 msg_topic: str='ellipse_traj', msg_type=Float64MultiArray):
        
        super().__init__(optimizer=optimizer, 
                         thread_t=EllipseOptimizationThread, 
                         pose_handler=pose_handler, 
                         pose_topic=pose_topic)

        self.freq_reference = self.get_parameter('freq_reference').value
        self.save_path = self.get_parameter('save_path').value
        self.msg_topic = msg_topic
        self.msg_type = msg_type
        
        self.reference_publisher = self.create_publisher(self.msg_type, self.msg_topic, 1)

        self.opt_trigger_subscription = self.create_subscription(
                Empty, '/experiment_trigger', self.start_optimization, 10)
        
        self.target_subscription = self.create_subscription(
                Float64MultiArray, '/target_traj', self.target_callback, 10)
        
        self.c_target_traj = None
        self.B_matrices = None
        self.active_constr = None
        
        self.Horizon = 0
        self.local_obstacles = None
        self.r_obs = 0.0
        self.N = 0

        self.timer = self.create_timer(1.0 / self.freq_reference, self.control)
        
        self.get_logger().info(f'Ellipse Guidance {self.agent_id} started successfully.')

    def initialize(self, prediction_horizon, obstacles, r_obstacle, n_agents):
        self.Horizon = prediction_horizon
        self.local_obstacles = obstacles
        self.r_obs = r_obstacle
        self.N = n_agents

        if len(self.local_obstacles) > 0:
            self.optimizer.obs_list = np.array(self.local_obstacles).reshape(-1, 2)
        else:
            self.optimizer.obs_list = np.empty((0, 2))

        self.optimizer.r_obs = self.r_obs

        self.communicator = self._instantiate_communicator()

    def _instantiate_communicator(self):
        return TimeVaryingCommunicator(self.agent_id, self.n_agents, self.in_neighbors,
            out_neighbors=self.out_neighbors, differentiated_topics=False)

    def start_optimization(self, _):
        self.get_logger().info('Experiment triggered! Starting active guidance.')

    def target_callback(self, msg):
        # target trajectory over the horizon, shape (T+1, 2)
        self.c_target_traj = np.array(msg.data).reshape(-1, 2)

    def get_target(self):
        return self.c_target_traj

    def control(self):
        if self.c_target_traj is None:
            return
        self.optimization_thread.optimize()

    def _optimization_ended(self):
        self.optimization_ended = True
        self.stop = False
        
        if hasattr(self, 'B_matrices') and self.B_matrices is not None:
            self.send_reference(self.B_matrices)

    def send_reference(self, B):
        msg = self.generate_reference_msg(self.msg_type, B)
        self.reference_publisher.publish(msg)
        
    def generate_reference_msg(self, msg_type, B):
        msg = msg_type()
        msg.data = list(B.flatten())
        return msg