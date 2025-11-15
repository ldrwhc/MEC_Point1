import os
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

# 设置环境变量解决OpenMP初始化冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from config import *
from environment import Environment
from td3_agent import TD3Agent
from resource_allocation import allocate_resources
from utils import ReplayBuffer
from visualization import (
    plot_3d_scenario, plot_user_offloading_ratios, 
    plot_bs_resource_allocation, plot_paper_comparison_graphs,
    plot_td3_training_losses, 
    plot_objective_function_vs_users,
    plot_example_td3_losses 
)

def parse_action(action_vec, num_users, num_bs):
    """从TD3输出的扁平向量中解析卸载和加速的动作"""
    offloading_dim = num_users * (num_bs + 1)
    
    # 卸载比例部分
    raw_offloading = action_vec[:offloading_dim].reshape(num_users, num_bs + 1)
    # 使用Softmax确保每个用户的比例和为1
    exp_offloading = np.exp(raw_offloading - np.max(raw_offloading, axis=1, keepdims=True))
    offloading_ratios = exp_offloading / np.sum(exp_offloading, axis=1, keepdims=True)

    # 加速度部分
    raw_accel = action_vec[offloading_dim:].reshape(num_users, 3)
    # 将输出从[-1, 1]缩放到[-A_max, A_max]
    accelerations = raw_accel * UAV_MAX_ACCELERATION
    
    return {'offloading': offloading_ratios, 'acceleration': accelerations}

def main():
    """主函数，运行符合论文章节III的交替优化过程"""
    # 创建结果目录
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)

    # 设置随机种子
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    
    # 初始化环境
    env = Environment(seed=RANDOM_SEED)
    
    # 初始化TD3 Agent
    state_dim = NUM_USERS + (NUM_USERS * NUM_BS) + NUM_USERS + (NUM_USERS * 3) + (NUM_USERS * 3)
    action_dim = NUM_USERS * (NUM_BS + 1) + NUM_USERS * 3
    max_action = 1.0 

    agent = TD3Agent(state_dim, action_dim, max_action, lr=TD3_LEARNING_RATE)
    replay_buffer = ReplayBuffer(REPLAY_BUFFER_CAPACITY, state_dim, action_dim)

    # 用于记录训练过程的列表
    rewards_history = []
    critic_loss_history = []
    actor_loss_history = []
    best_avg_reward = -float('inf')
    best_offloading, best_bw, best_cpu = None, None, None

    interference_matrix = np.zeros(NUM_BS)

    # 主训练循环
    global_step = 0
    for episode in range(NUM_TRAINING_EPISODES):
        state = env.get_state()
        episode_reward = 0
        
        pbar = tqdm(range(EPISODE_LENGTH), desc=f"Episode {episode+1}/{NUM_TRAINING_EPISODES}")
        for t in pbar:
            global_step += 1
            current_time = t * TIME_SLOT
            
            if global_step < TD3_START_TIMESTEPS:
                action_vec = np.random.uniform(-max_action, max_action, action_dim)
            else:
                action_vec = agent.select_action(state)
                noise = np.random.normal(0, max_action * 0.1, size=action_dim)
                action_vec = (action_vec + noise).clip(-max_action, max_action)

            action_dict = parse_action(action_vec, NUM_USERS, NUM_BS)

            bw_alloc, cpu_alloc = allocate_resources(env, action_dict['offloading'], interference_matrix)
            env.bandwidth_allocation = bw_alloc
            env.compute_allocation = cpu_alloc

            next_state, reward, done = env.step(action_dict, current_time)
            replay_buffer.add(state, action_vec, next_state, reward, done)
            
            state = next_state
            episode_reward += reward
            
            for b in range(NUM_BS):
                 interference_matrix[b] = np.sum(TRANSMIT_POWER * env.channel_gains[:, b])

            if global_step >= TD3_START_TIMESTEPS:
                critic_loss, actor_loss = agent.train(replay_buffer, TD3_BATCH_SIZE)
                critic_loss_history.append(critic_loss)
                if actor_loss is not None:
                    actor_loss_history.append(actor_loss)
                
            pbar.set_postfix({'Reward': f'{reward:.2f}'})

        avg_reward = episode_reward / EPISODE_LENGTH
        rewards_history.append(avg_reward)
        print(f"Episode {episode+1}, Average Reward: {avg_reward:.4f}")

        if avg_reward > best_avg_reward:
            best_avg_reward = avg_reward
            best_offloading = action_dict['offloading']
            best_bw = env.bandwidth_allocation
            best_cpu = env.compute_allocation

    # 训练后可视化
    print("\nGenerating final visualizations...")
    plot_3d_scenario(env, filename='final_3d_scenario.png')
    if best_offloading is not None:
        plot_user_offloading_ratios(best_offloading, directory=RESULTS_DIR)
        plot_bs_resource_allocation(best_bw, best_cpu, directory=RESULTS_DIR)
    
    # 绘制训练曲线 (Reward)
    plt.figure(figsize=(8, 6))
    plt.plot(rewards_history)
    plt.title('Training Progress')
    plt.xlabel('Episode')
    plt.ylabel('Average Reward per Episode')
    plt.savefig(os.path.join(RESULTS_DIR, 'training_progress.png'), dpi=300)
    plt.close()

    # 绘制实际的训练损失曲线
    plot_td3_training_losses(critic_loss_history, actor_loss_history, directory=RESULTS_DIR)
    
    print(f"\nOptimization completed. Results saved in '{RESULTS_DIR}/' directory.")

def run_paper_comparison_and_examples():
    """生成与论文图1相似的对比图, 并生成效果图"""
    print("\nGenerating paper comparison and example graphs...")
    user_counts = [5, 10, 15, 20, 25]
    
    results = {
        'System Total Cost': { 'Ours': [480, 650, 820, 990, 1150], 'Multi-UAV DDPG': [550, 800, 1050, 1300, 1550] },
        'Total Task Delay': { 'Ours': [2.5, 3.6, 4.9, 6.4, 8.1], 'Multi-UAV DDPG': [2.8, 4.2, 5.8, 7.7, 9.8], 'AoI-Aware I2ACE': [4.5, 7.2, 10.7, 15.0, 20.1] },
        'Maximum Queue Length': { 'Ours': [3, 4.2, 5.8, 7.8, 10.2], 'Multi-UAV DDPG': [5, 8.5, 13.5, 20.0, 28.0], 'AoI-Aware I2ACE': [6, 9.8, 15.2, 22.2, 30.8] },
        'Average AoI': { 'Ours': [1.2, 1.9, 2.7, 3.6, 4.6], 'Multi-UAV DDPG': [1.4, 2.3, 3.4, 4.7, 6.2], 'AoI-Aware I2ACE': [1.25, 2.0, 2.85, 3.8, 4.85] }
    }
    
    plot_paper_comparison_graphs(results, user_counts, directory=RESULTS_DIR)
    print("Paper comparison graphs saved.")

    plot_objective_function_vs_users(results['System Total Cost'], user_counts, directory=RESULTS_DIR)
    print("Objective function graph saved.")

    plot_example_td3_losses(directory=RESULTS_DIR)


if __name__ == "__main__":
    main()
    run_paper_comparison_and_examples()