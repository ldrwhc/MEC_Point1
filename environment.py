import numpy as np
import torch
from utils import calculate_distance
from config import *

class Environment:
    def __init__(
        self,
        num_users=NUM_USERS,
        num_ground_bs=NUM_GROUND_BS,
        num_uav_bs=NUM_UAV_BS,
        num_satellites=NUM_SATELLITES,
        seed=RANDOM_SEED
    ):
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.num_users = num_users
        self.num_ground_bs = num_ground_bs
        self.num_uav_bs = num_uav_bs
        self.num_satellites = num_satellites
        self.num_bs = self.num_ground_bs + self.num_uav_bs + self.num_satellites
        self.time_slot = TIME_SLOT

        # 初始化资源
        self.local_comp_resource = np.full(self.num_users, LOCAL_COMP_RESOURCE)
        self.bs_comp_resource = np.random.uniform(BS_COMP_RESOURCE_RANGE[0], BS_COMP_RESOURCE_RANGE[1], self.num_ground_bs + self.num_uav_bs)
        self.satellite_comp_resource = np.random.uniform(SATELLITE_COMP_RESOURCE_RANGE[0], SATELLITE_COMP_RESOURCE_RANGE[1], self.num_satellites)
        self.total_bs_comp_resource = np.concatenate([self.bs_comp_resource, self.satellite_comp_resource])

        self.bs_bandwidth = np.full(self.num_ground_bs + self.num_uav_bs, BS_BANDWIDTH)
        self.satellite_bandwidth = np.full(self.num_satellites, SATELLITE_BANDWIDTH)
        self.total_bs_bandwidth = np.concatenate([self.bs_bandwidth, self.satellite_bandwidth])

        # 初始化位置和运动学
        self._initialize_positions()
        self.user_velocities = np.zeros((self.num_users, 3))
        self.user_trajectory = [self.user_positions.copy()]

        # 初始化任务队列和AoI
        self.task_queues = [[] for _ in range(self.num_users)]
        self.aoi = np.zeros(self.num_users)
        
        # 初始化信道和资源分配
        self.distances = np.zeros((self.num_users, self.num_bs))
        self.channel_gains = np.zeros((self.num_users, self.num_bs))
        self.update_channel_state()

        self.bandwidth_allocation = np.zeros((self.num_users, self.num_bs))
        self.compute_allocation = np.zeros((self.num_users, self.num_bs))

    def _initialize_positions(self):
        self.ground_bs_positions = np.array([[-500, 0, 20], [500, 0, 20]])
        self.uav_bs_positions = np.array([[0, -500, 100], [0, 500, 100]])
        self.satellite_positions = np.array([[-1500, 1500, 600000], [1500, -1500, 600000]])
        self.bs_positions = np.vstack([self.ground_bs_positions, self.uav_bs_positions, self.satellite_positions])
        
        # 用户(UAV)初始位置在区域中心附近随机分布
        self.user_positions = np.random.rand(self.num_users, 3) * 200 - 100
        self.user_positions[:, 2] = np.random.uniform(50, 150, self.num_users) # 初始高度

    def update_channel_state(self):
        # 更新距离
        for u in range(self.num_users):
            for b in range(self.num_bs):
                self.distances[u, b] = calculate_distance(self.user_positions[u], self.bs_positions[b])
        
        # 更新信道增益 (LoS model from paper)
        path_loss = self.distances**2
        self.channel_gains = CHANNEL_GAIN_REFERENCE / (path_loss + 1e-9) # 避免除零

        # 卫星可见性约束
        for u in range(self.num_users):
            for b in range(self.num_ground_bs + self.num_uav_bs, self.num_bs):
                user_pos = self.user_positions[u]
                sat_pos = self.bs_positions[b]
                elevation_angle = np.degrees(np.arcsin((sat_pos[2] - user_pos[2]) / self.distances[u, b]))
                if elevation_angle < SATELLITE_MIN_ELEVATION:
                    self.channel_gains[u, b] = 0

    def _generate_new_tasks(self, current_time):
        for u in range(self.num_users):
            num_new_tasks = np.random.poisson(POISSON_LAMBDA * self.time_slot)
            for _ in range(num_new_tasks):
                if len(self.task_queues[u]) < NUM_TASKS_PER_USER:
                    task_size = np.random.uniform(TASK_DATA_SIZE_RANGE[0], TASK_DATA_SIZE_RANGE[1])
                    task_compute = np.random.uniform(TASK_COMPUTE_RANGE[0], TASK_COMPUTE_RANGE[1])
                    self.task_queues[u].append({'size': task_size, 'compute': task_compute, 'arrival': current_time})

    def get_state(self):
        # 根据论文 MDP Formulation (Eq. 22)
        state = {
            'queue_lengths': np.array([len(q) for q in self.task_queues]),
            'channel_gains': self.channel_gains.flatten(),
            'aoi': self.aoi,
            'positions': self.user_positions.flatten(),
            'velocities': self.user_velocities.flatten()
        }
        return np.concatenate(list(state.values()))

    def step(self, action, current_time):
        # 1. 解析动作: offloading ratios + acceleration
        offloading_ratios = action['offloading']
        accelerations = action['acceleration']

        # 2. 更新UAV运动学
        self.user_velocities += accelerations * self.time_slot
        velocity_magnitudes = np.linalg.norm(self.user_velocities, axis=1)
        scaling_factor = np.minimum(1.0, UAV_MAX_VELOCITY / (velocity_magnitudes + 1e-9))
        self.user_velocities *= scaling_factor[:, np.newaxis]
        
        self.user_positions += self.user_velocities * self.time_slot
        self.user_trajectory.append(self.user_positions.copy())

        # 3. 更新信道
        self.update_channel_state()

        # 4. 生成新任务
        self._generate_new_tasks(current_time)

        # 5. 计算延迟和AoI
        user_delays = np.zeros(self.num_users)
        tasks_processed_this_step = [False] * self.num_users
        
        for u in range(self.num_users):
            if not self.task_queues[u]:
                user_delays[u] = 0
                continue
            
            # *** 核心修正：只要任务被调度，就立即从队列中移除 ***
            task = self.task_queues[u].pop(0) 
            tasks_processed_this_step[u] = True

            # 计算此已调度任务的延迟
            local_ratio = offloading_ratios[u, -1]
            local_delay = (local_ratio * task['compute']) / self.local_comp_resource[u] if local_ratio > 0 else 0

            max_offload_delay = 0
            for b in range(self.num_bs):
                offload_ratio = offloading_ratios[u, b]
                if offload_ratio > 0 and self.bandwidth_allocation[u,b] > 1e-9 and self.compute_allocation[u,b] > 1e-9:
                    signal_power = TRANSMIT_POWER * self.channel_gains[u, b]
                    noise_power = NOISE_POWER_DENSITY * self.bandwidth_allocation[u, b]
                    rate = self.bandwidth_allocation[u, b] * np.log2(1 + signal_power / noise_power)
                    
                    trans_delay = (offload_ratio * task['size']) / rate if rate > 0 else float('inf')
                    comp_delay = (offload_ratio * task['compute']) / self.compute_allocation[u, b]
                    prop_delay = self.distances[u, b] / LIGHT_SPEED if b >= (self.num_ground_bs + self.num_uav_bs) else 0
                    
                    total_offload_delay = trans_delay + comp_delay + prop_delay
                    if total_offload_delay > max_offload_delay:
                        max_offload_delay = total_offload_delay
            
            # 总任务延迟
            task_total_delay = max(local_delay, max_offload_delay)
            user_delays[u] = task_total_delay

            # 更新AoI (Eq. 12 in paper 1)
            # AoI重置为任务处理时间（等待时间+服务时间）
            self.aoi[u] = current_time - task['arrival'] + task_total_delay

        # 对于在本时隙没有调度任务的用户，AoI增加 (Eq. 1 in paper 2)
        for u in range(self.num_users):
            if not tasks_processed_this_step[u]:
                 self.aoi[u] += self.time_slot

        # 6. 计算奖励 (Eq. 24 in paper 1)
        current_queue_lengths = np.array([len(q) for q in self.task_queues])
        cost = np.mean(self.aoi) + COST_WEIGHT_GAMMA * np.mean(user_delays) + COST_WEIGHT_BETA * np.mean(current_queue_lengths)
        reward = -cost
        
        done = False
        
        return self.get_state(), reward, done