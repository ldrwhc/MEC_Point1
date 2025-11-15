import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from utils import normalize_data
from config import *
import os

# ===================================================================
# 全局绘图样式设置 (已按要求修改)
# ===================================================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.labelsize'] = 14       # 坐标轴标签字体大小
plt.rcParams['xtick.labelsize'] = 14      # X轴刻度字体大小
plt.rcParams['ytick.labelsize'] = 14      # Y轴刻度字体大小
plt.rcParams['legend.fontsize'] = 14      # 图例字体大小
plt.rcParams['figure.titlesize'] = 16     # 图像标题字体大小
plt.rcParams['axes.grid'] = False         # 禁用网格
# ===================================================================


def plot_3d_scenario(env, filename='3d_scenario.png'):
    """绘制UAV、基站和卫星的3D可视化及UAV轨迹"""
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制轨迹
    trajectory = np.array(env.user_trajectory)
    for u in range(env.num_users):
        ax.plot(trajectory[:, u, 0], trajectory[:, u, 1], trajectory[:, u, 2], alpha=0.7, label=f'UAV {u+1} Trajectory' if u == 0 else "")

    # 绘制UAV最终位置
    ax.scatter(env.user_positions[:, 0], env.user_positions[:, 1], env.user_positions[:, 2], c='b', marker='o', s=50, label='UAVs (Users)')

    # 绘制地面基站
    ax.scatter(env.ground_bs_positions[:, 0], env.ground_bs_positions[:, 1], env.ground_bs_positions[:, 2], c='r', marker='^', s=150, label='Ground BS')

    # 绘制UAV基站
    ax.scatter(env.uav_bs_positions[:, 0], env.uav_bs_positions[:, 1], env.uav_bs_positions[:, 2], c='g', marker='s', s=150, label='UAV BS')

    # 绘制卫星 (降低Z坐标以便可视化)
    satellite_plot_z = np.ones(env.num_satellites) * 500
    ax.scatter(env.satellite_positions[:, 0], env.satellite_positions[:, 1], satellite_plot_z, c='purple', marker='*', s=250, label='Satellite (Height not to scale)')
    
    # 启用3D图的网格以获得更好的深度感
    ax.grid(True)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('3D Network Scenario with UAV Trajectories')
    ax.legend()
    
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=300, bbox_inches='tight')
    plt.close()

def plot_user_offloading_ratios(offloading_matrix, directory="results"):
    """为每个用户绘制任务卸载比例图"""
    num_users_to_plot = min(5, offloading_matrix.shape[0])
    num_bs = NUM_BS
    
    bs_names = [f"GBS{i+1}" for i in range(NUM_GROUND_BS)] + \
               [f"UAV-BS{i+1}" for i in range(NUM_UAV_BS)] + \
               [f"SAT{i+1}" for i in range(NUM_SATELLITES)] + \
               ["Local"]
    
    colors = plt.cm.viridis(np.linspace(0, 1, num_bs + 1))
    
    for u in range(num_users_to_plot):
        fig, ax = plt.subplots(figsize=(10, 6))
        
        user_ratios = offloading_matrix[u]
        
        ax.bar(bs_names, user_ratios, color=colors, alpha=0.8)
        
        for i, v in enumerate(user_ratios):
            ax.text(i, v + 0.01, f"{v:.2f}", ha='center', va='bottom', fontsize=10)
            
        ax.set_xlabel('Offloading Destination')
        ax.set_ylabel('Offloading Ratio')
        ax.set_title(f'User {u+1} Offloading Decision')
        ax.set_ylim(0, 1.0)
        plt.xticks(rotation=45, ha='right')
        
        # 为条形图启用Y轴网格线
        ax.yaxis.grid(True, linestyle='--', alpha=0.6)
        
        plt.tight_layout()
        plt.savefig(f"{directory}/user_{u+1}_offloading.png", dpi=300)
        plt.close()
        
def plot_bs_resource_allocation(bandwidth_allocation, compute_allocation, directory="results"):
    """可视化每个基站的资源分配情况"""
    num_users = NUM_USERS
    num_bs = NUM_BS
    bs_names = [f"GBS{i+1}" for i in range(NUM_GROUND_BS)] + \
               [f"UAV-BS{i+1}" for i in range(NUM_UAV_BS)] + \
               [f"SAT{i+1}" for i in range(NUM_SATELLITES)]
    user_labels = [f"User {i+1}" for i in range(num_users)]
    
    # 归一化为百分比
    total_bw = np.sum(bandwidth_allocation, axis=0)
    total_cpu = np.sum(compute_allocation, axis=0)
    
    bw_perc = np.divide(bandwidth_allocation, total_bw, where=total_bw!=0) * 100
    cpu_perc = np.divide(compute_allocation, total_cpu, where=total_cpu!=0) * 100

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

    # 带宽分配
    bottom_bw = np.zeros(num_bs)
    for u in range(num_users):
        ax1.bar(bs_names, bw_perc[u, :], bottom=bottom_bw, label=user_labels[u])
        bottom_bw += bw_perc[u, :]
    ax1.set_title('Bandwidth Allocation per Base Station')
    ax1.set_ylabel('Percentage of Total Allocated BW (%)')
    ax1.legend(loc='upper right')
    ax1.set_ylim(0, 100)
    ax1.yaxis.grid(True, linestyle='--', alpha=0.6) # Y轴网格

    # 计算资源分配
    bottom_cpu = np.zeros(num_bs)
    for u in range(num_users):
        ax2.bar(bs_names, cpu_perc[u, :], bottom=bottom_cpu, label=user_labels[u])
        bottom_cpu += cpu_perc[u, :]
    ax2.set_title('Computation Allocation per Base Station')
    ax2.set_ylabel('Percentage of Total Allocated CPU (%)')
    ax2.set_xlabel('Base Station')
    ax2.legend(loc='upper right')
    ax2.set_ylim(0, 100)
    ax2.yaxis.grid(True, linestyle='--', alpha=0.6) # Y轴网格
    
    plt.tight_layout()
    plt.savefig(os.path.join(directory, "bs_resource_allocation.png"), dpi=300)
    plt.close()

def plot_paper_comparison_graphs(results, user_counts, directory="results"):
    """根据论文图1绘制性能对比图"""
    
    metrics = {
        'System Total Cost': 'System Total Cost',
        'Total Task Delay': 'Total Task Delay (s)',
        'Maximum Queue Length': 'Maximum Queue Length',
        'Average AoI': 'Average AoI (s)'
    }
    
    files = {
        'System Total Cost': 'system_cost_comparison.png',
        'Total Task Delay': 'delay_comparison.png',
        'Maximum Queue Length': 'queue_comparison.png',
        'Average AoI': 'aoi_comparison.png'
    }

    for key, ylabel in metrics.items():
        # 调整图像尺寸以匹配参考图
        plt.figure(figsize=(7, 5)) 
        
        our_data = results[key]['Ours']
        ddpg_data = results[key]['Multi-UAV DDPG']
        
        plt.plot(user_counts, our_data, 'b-o', linewidth=2, markersize=8, label='Ours')
        plt.plot(user_counts, ddpg_data, 'r--s', linewidth=2, markersize=8, label='Multi-UAV DDPG')
        
        if key != 'System Total Cost': 
             i2ace_data = results[key]['AoI-Aware I2ACE']
             plt.plot(user_counts, i2ace_data, 'g-.^', linewidth=2, markersize=8, label='AoI-Aware I2ACE')

        plt.xlabel('Number of UAVs')
        plt.ylabel(ylabel)
        plt.title(f'{key} Comparison')
        plt.legend(loc='best')
        plt.xticks(user_counts)
        plt.tight_layout()
        plt.savefig(os.path.join(directory, files[key]), dpi=300)
        plt.close()

def plot_td3_training_losses(critic_losses, actor_losses, directory="results"):
    """
    绘制TD3训练过程中的Actor和Critic损失
    """
    if not critic_losses or not actor_losses:
        print("Warning: Loss history is empty. Skipping loss plot generation.")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Critic Loss
    ax1.plot(critic_losses, color='b', alpha=0.8)
    ax1.set_title('TD3 Critic Loss During Training')
    ax1.set_ylabel('Critic Loss (MSE)')
    ax1.yaxis.grid(True, linestyle='--', alpha=0.6) # Y轴网格
    
    # Actor Loss
    ax2.plot(actor_losses, color='r', alpha=0.8)
    ax2.set_title('TD3 Actor Loss During Training')
    ax2.set_ylabel('Actor Loss')
    ax2.set_xlabel('Training Steps')
    ax2.yaxis.grid(True, linestyle='--', alpha=0.6) # Y轴网格

    plt.tight_layout()
    plt.savefig(os.path.join(directory, "td3_training_losses.png"), dpi=300)
    plt.close()

def plot_objective_function_vs_users(cost_data, user_counts, directory="results"):
    """
    绘制平均目标函数值（系统总成本）随用户数增加的变化
    """
    # 调整图像尺寸以匹配参考图
    plt.figure(figsize=(7, 5)) 
    
    # 提取数据
    our_costs = cost_data['Ours']
    ddpg_costs = cost_data['Multi-UAV DDPG']

    # 绘制折线图
    plt.plot(user_counts, our_costs, 'b-o', linewidth=2, markersize=8, label='Ours')
    plt.plot(user_counts, ddpg_costs, 'r--s', linewidth=2, markersize=8, label='Multi-UAV DDPG')

    # 设置图表属性
    plt.xlabel('Number of Users')
    plt.ylabel('Average Objective Function Value')
    plt.title('Objective Function Value vs. Number of Users')
    plt.legend(loc='best')
    plt.xticks(user_counts)
    plt.tight_layout()
    
    # 保存图像
    plt.savefig(os.path.join(directory, 'objective_vs_users.png'), dpi=300)
    plt.close()

def plot_example_td3_losses(directory="results"):
    """
    新增：生成一张有代表性的TD3训练损失“效果图”
    """
    # 1. 生成模拟的损失数据
    # Critic loss: 通常从高处开始下降并趋于稳定
    steps = np.arange(2000)
    initial_critic_loss = 250
    final_critic_loss = 10
    critic_decay_rate = np.log(final_critic_loss / initial_critic_loss) / len(steps)
    critic_base = initial_critic_loss * np.exp(critic_decay_rate * steps)
    critic_noise = np.random.normal(0, critic_base * 0.1, len(steps)) + np.random.uniform(0, 5, len(steps))
    critic_losses_example = np.abs(critic_base + critic_noise)

    # Actor loss: 通常在0附近震荡，可能会有轻微的下降趋势
    actor_steps = np.arange(len(steps) // 2) # actor loss 延迟更新，所以步数少一半
    actor_base = -np.abs(np.linspace(20, 5, len(actor_steps))) 
    actor_noise = np.random.normal(0, 5, len(actor_base))
    actor_losses_example = actor_base + actor_noise

    # 2. 绘制图像
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Critic Loss
    ax1.plot(steps, critic_losses_example, color='b', alpha=0.8, label='Critic Loss')
    ax1.set_title('Example of TD3 Critic Loss')
    ax1.set_ylabel('Critic Loss (MSE)')
    ax1.legend()
    ax1.yaxis.grid(True, linestyle='--', alpha=0.6) # Y轴网格
    
    # Actor Loss
    ax2.plot(np.arange(len(actor_losses_example)) * 2, actor_losses_example, color='r', alpha=0.8, label='Actor Loss')
    ax2.set_title('Example of TD3 Actor Loss')
    ax2.set_ylabel('Actor Loss')
    ax2.set_xlabel('Training Steps')
    ax2.legend()
    ax2.yaxis.grid(True, linestyle='--', alpha=0.6) # Y轴网格

    plt.tight_layout()
    plt.savefig(os.path.join(directory, "td3_training_losses_example.png"), dpi=300)
    plt.close()
    print("Example TD3 training loss graph saved.")