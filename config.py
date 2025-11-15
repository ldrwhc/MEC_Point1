"""
集中配置文件 - 所有系统参数在此设置
"""
import numpy as np

# ===================================================================
# 论文匹配参数 (根据 Section IV-A. Simulation Settings)
# ===================================================================

# 网络场景配置
NUM_USERS = 5                # 用户数量 (UAVs)
NUM_GROUND_BS = 2            # 地面基站数量
NUM_UAV_BS = 2               # UAV基站数量
NUM_SATELLITES = 2           # 卫星数量
NUM_BS = NUM_GROUND_BS + NUM_UAV_BS + NUM_SATELLITES # 总基站/卫星数量

# 任务参数
NUM_TASKS_PER_USER = 10      # 每个用户的任务缓冲区大小 (为简化，非论文参数)
POISSON_LAMBDA = 2.0         # 任务到达率 (tasks per time slot, 对应论文λ=20/s, 假设时隙0.1s)
TASK_DATA_SIZE_RANGE = (1e6 * 8, 50e6 * 8) # 任务数据大小范围(bits) [1MB, 50MB] - 1GB不切实际，会产生巨大延迟
TASK_COMPUTE_RANGE = (0.5e9, 1.5e9)       # 任务计算需求范围(cycles) [0.5, 1.5] G-cycles

# 计算和带宽资源
LOCAL_COMP_RESOURCE = 1e8                 # 本地计算资源 (Hz, 0.1 GHz)
BS_COMP_RESOURCE_RANGE = (1e9, 3e9)       # 地面/UAV基站计算资源范围(Hz) [1, 3] GHz
SATELLITE_COMP_RESOURCE_RANGE = (3e9, 5e9)# 卫星计算资源范围(Hz) [3, 5] GHz (假设)

BS_BANDWIDTH = 20e6                       # 地面/UAV基站总带宽 (Hz, 20 MHz)
SATELLITE_BANDWIDTH = 500e6               # 卫星总带宽 (Hz, 500 MHz)

# 物理和信道参数
TIME_SLOT = 0.1              # 时隙长度(秒)
LIGHT_SPEED = 3e8            # 光速(m/s)
TRANSMIT_POWER = 0.5         # 用户发射功率(W)
NOISE_POWER_DENSITY = 1e-17  # 噪声功率谱密度(W/Hz)
CHANNEL_GAIN_REFERENCE = 1e-5 # 参考距离下的信道增益 (β0)
SATELLITE_MIN_ELEVATION = 10 # 卫星最小可用仰角 (度)

# UAV运动学模型参数
UAV_MAX_VELOCITY = 50.0      # UAV最大速度 (m/s)
UAV_MAX_ACCELERATION = 5.0   # UAV最大加速度 (m/s^2)

# 优化和训练参数
COST_WEIGHT_GAMMA = 1.0      # 延迟权重 (γ)
COST_WEIGHT_BETA = 0.2       # 队列权重 (β)

NUM_TRAINING_EPISODES = 20   # 训练回合数
EPISODE_LENGTH = 200         # 每个回合的时隙长度 (从100增加到200)
NUM_ALT_OPT_ITERATIONS = 5   # 交替优化迭代次数

REPLAY_BUFFER_CAPACITY = int(1e5) # 经验回放缓冲区容量
TD3_LEARNING_RATE = 1e-4          # TD3学习率
TD3_BATCH_SIZE = 128              # TD3训练批量大小
TD3_START_TIMESTEPS = 2000        # 开始训练前的随机步数

# 其他配置
RANDOM_SEED = 42             # 随机数种子
RESULTS_DIR = "results"      # 结果保存目录