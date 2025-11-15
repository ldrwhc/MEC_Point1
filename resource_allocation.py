import numpy as np
import cvxpy as cp
from config import *

def allocate_resources(env, offloading_matrix, interference_matrix):
    """
    根据论文 Section III-B 优化资源分配
    使用cvxpy求解凸优化问题
    """
    num_users = env.num_users
    num_bs = env.num_bs

    B = cp.Variable((num_users, num_bs), pos=True)
    f = cp.Variable((num_users, num_bs), pos=True)
    T_u = cp.Variable(num_users, pos=True)

    objective = cp.Minimize(cp.sum(T_u) / num_users)
    
    constraints = []

    for b in range(num_bs):
        constraints.append(cp.sum(f[:, b]) <= env.total_bs_comp_resource[b])
        constraints.append(cp.sum(B[:, b]) <= env.total_bs_bandwidth[b])

    for u in range(num_users):
        if not env.task_queues[u]:
            continue
            
        task = env.task_queues[u][0]
        
        local_ratio = offloading_matrix[u, -1]
        if local_ratio > 0:
            local_delay = (local_ratio * task['compute']) / env.local_comp_resource[u]
            constraints.append(T_u[u] >= local_delay)

        for b in range(num_bs):
            offload_ratio = offloading_matrix[u, b]
            if offload_ratio > 0.01:
                signal = TRANSMIT_POWER * env.channel_gains[u, b]
                interference = max(0, interference_matrix[b] - (TRANSMIT_POWER * env.channel_gains[u, b]))
                noise = NOISE_POWER_DENSITY
                c_ub = np.log2(1 + signal / (interference + noise)) if (interference + noise) > 0 else 0

                k1_ub = (offload_ratio * task['size']) / c_ub if c_ub > 0 else float('inf')
                k2_ub = offload_ratio * task['compute']
                
                prop_delay = env.distances[u, b] / LIGHT_SPEED if b >= (env.num_ground_bs + env.num_uav_bs) else 0

                if k1_ub != float('inf'):
                     constraints.append(T_u[u] >= k1_ub * cp.inv_pos(B[u, b]) + k2_ub * cp.inv_pos(f[u, b]) + prop_delay)

    prob = cp.Problem(objective, constraints)
    try:
        prob.solve(solver=cp.ECOS, verbose=False)
        if prob.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            bandwidth_val = B.value if B.value is not None else np.zeros((num_users, num_bs))
            compute_val = f.value if f.value is not None else np.zeros((num_users, num_bs))
            return np.maximum(bandwidth_val, 1e-9), np.maximum(compute_val, 1e-9)
        else:
            return heuristic_resource_allocation(env, offloading_matrix)
    except Exception:
        return heuristic_resource_allocation(env, offloading_matrix)

def heuristic_resource_allocation(env, offloading_matrix):
    """
    当CVXPY失败时的回退启发式资源分配
    """
    num_users = env.num_users
    num_bs = env.num_bs
    
    bandwidth_allocation = np.zeros((num_users, num_bs))
    compute_allocation = np.zeros((num_users, num_bs))
    
    for b in range(num_bs):
        offload_to_bs = offloading_matrix[:, b]
        total_offload_demand = np.sum(offload_to_bs)
        
        if total_offload_demand > 0:
            bandwidth_allocation[:, b] = (offload_to_bs / total_offload_demand) * env.total_bs_bandwidth[b]
            compute_allocation[:, b] = (offload_to_bs / total_offload_demand) * env.total_bs_comp_resource[b]
        
    return np.maximum(bandwidth_allocation, 1e-9), np.maximum(compute_allocation, 1e-9)