import isaacgym
assert isaacgym
import torch
import numpy as np
import glob
import pickle as pkl

from go1_gym.envs import *
from go1_gym.envs.base.legged_robot_config import Cfg
from go1_gym.envs.go1.go2w_config import config_go2w
from go1_gym.envs.go1.velocity_tracking import VelocityTrackingEasyEnv

from tqdm import tqdm

def simple_test(headless=True):
    """简单测试，不使用策略网络，直接控制"""
    
    label = "gait-conditioned-agility/2025-08-18/train"
    dirs = glob.glob(f"./runs/{label}/*")
    logdir = sorted(dirs)[0]

    # 加载配置
    with open(logdir + "/parameters.pkl", 'rb') as file:
        pkl_cfg = pkl.load(file)
        cfg = pkl_cfg["Cfg"]
        
        for key, value in cfg.items():
            if hasattr(Cfg, key):
                for key2, value2 in cfg[key].items():
                    setattr(getattr(Cfg, key), key2, value2)

    # 关闭域随机化
    Cfg.domain_rand.push_robots = False
    Cfg.domain_rand.randomize_friction = False
    Cfg.domain_rand.randomize_gravity = False
    Cfg.domain_rand.randomize_restitution = False
    Cfg.domain_rand.randomize_motor_offset = False
    Cfg.domain_rand.randomize_motor_strength = False
    Cfg.domain_rand.randomize_friction_indep = False
    Cfg.domain_rand.randomize_ground_friction = False
    Cfg.domain_rand.randomize_base_mass = False
    Cfg.domain_rand.randomize_Kd_factor = False
    Cfg.domain_rand.randomize_Kp_factor = False
    Cfg.domain_rand.randomize_joint_friction = False
    Cfg.domain_rand.randomize_com_displacement = False
    
    # 简化环境设置
    Cfg.env.num_envs = 1
    Cfg.terrain.num_rows = 5
    Cfg.terrain.num_cols = 5
    Cfg.terrain.center_robots = True
    Cfg.terrain.center_span = 1
    Cfg.terrain.teleport_robots = True
    
    print(f"Control type: {Cfg.control.control_type}")
    print(f"Action scale: {Cfg.control.action_scale if hasattr(Cfg.control, 'action_scale') else 'Not found'}")

    # 创建环境 - 不使用 HistoryWrapper
    env = VelocityTrackingEasyEnv(sim_device='cuda:0', headless=headless, cfg=Cfg)
    
    print(f"\n=== Environment Info ===")
    print(f"Num actions: {env.num_actions}")
    print(f"Num obs: {env.num_obs}")
    if hasattr(env, 'action_scale'):
        print(f"Action scale: {env.action_scale}")
    
    num_eval_steps = 200
    
    # 重置环境
    obs = env.reset()
    print(f"Observation shape: {obs.shape}")
    print(f"Initial obs sample: {obs[0, :10].cpu().numpy()}")
    
    # 设置简单的命令
    env.commands[:, 0] = 0.5  # 慢速前进
    env.commands[:, 1] = 0.0  # 不侧移
    env.commands[:, 2] = 0.0  # 不转向
    env.commands[:, 3] = 0.0  # body height
    env.commands[:, 4] = 3.0  # step frequency
    env.commands[:, 5:8] = torch.tensor([0.5, 0, 0])  # trotting gait
    env.commands[:, 8] = 0.5
    env.commands[:, 9] = 0.08  # footswing height
    env.commands[:, 10] = 0.0  # pitch
    env.commands[:, 11] = 0.0  # roll  
    env.commands[:, 12] = 0.25  # stance width
    
    print(f"\nCommands set: {env.commands[0, :5].cpu().numpy()}")
    
    measured_x_vels = []
    actions_log = []
    
    for i in tqdm(range(num_eval_steps)):
        # 创建简单的测试动作
        if i < 50:
            # 前50步：小幅度动作
            actions = torch.zeros((1, env.num_actions), device=env.device) + 0.1 * torch.sin(torch.tensor(i * 0.1))
        elif i < 100:
            # 50-100步：正弦波动作
            actions = 0.2 * torch.sin(torch.arange(env.num_actions, device=env.device) + i * 0.1).unsqueeze(0)
        else:
            # 100步后：随机小动作
            actions = 0.1 * torch.randn((1, env.num_actions), device=env.device)
        
        # 限制动作范围
        actions = torch.clamp(actions, -1.0, 1.0)
        
        if i % 50 == 0:
            print(f"\n=== Step {i} ===")
            print(f"Action range: [{actions.min():.3f}, {actions.max():.3f}]")
            print(f"Position: {env.root_states[0, :3].cpu().numpy()}")
            print(f"LinVel: {env.base_lin_vel[0].cpu().numpy()}")
            print(f"Contact forces: {env.contact_forces[0].sum():.1f}")
            
            # 检查关节
            print(f"Joint pos range: [{env.dof_pos[0].min():.2f}, {env.dof_pos[0].max():.2f}]")
            print(f"Joint vel range: [{env.dof_vel[0].min():.2f}, {env.dof_vel[0].max():.2f}]")
        
        # 执行动作
        obs, rew, done, info = env.step(actions)
        
        measured_x_vels.append(env.base_lin_vel[0, 0].cpu().numpy())
        actions_log.append(actions[0].cpu().numpy())
    
    # 分析结果
    measured_x_vels = np.array(measured_x_vels)
    actions_log = np.array(actions_log)
    
    print(f"\n=== Results ===")
    print(f"Average X velocity: {measured_x_vels.mean():.3f} m/s")
    print(f"Max X velocity: {measured_x_vels.max():.3f} m/s")
    print(f"Final position: {env.root_states[0, :3].cpu().numpy()}")
    print(f"Robot moved: {(env.root_states[0, 0] - 7.6).abs().item():.2f} meters in X")
    
    # 简单绘图
    from matplotlib import pyplot as plt
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))
    
    time_axis = np.arange(num_eval_steps) * env.dt
    
    ax1.plot(time_axis, measured_x_vels)
    ax1.set_title("X Velocity (Simple Test)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Velocity (m/s)")
    ax1.grid(True)
    ax1.axhline(y=0.5, color='r', linestyle='--', label='Target')
    ax1.legend()
    
    ax2.plot(time_axis, actions_log)
    ax2.set_title("Actions Applied")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Action Value")
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()


def test_with_policy(headless=True):
    """测试使用策略但不使用HistoryWrapper"""
    
    label = "gait-conditioned-agility/2025-08-18/train"
    dirs = glob.glob(f"./runs/{label}/*")
    logdir = sorted(dirs)[0]

    # 加载配置
    with open(logdir + "/parameters.pkl", 'rb') as file:
        pkl_cfg = pkl.load(file)
        cfg = pkl_cfg["Cfg"]
        
        for key, value in cfg.items():
            if hasattr(Cfg, key):
                for key2, value2 in cfg[key].items():
                    setattr(getattr(Cfg, key), key2, value2)

    # 配置环境
    Cfg.env.num_envs = 1
    Cfg.domain_rand.push_robots = False
    Cfg.control.control_type = "actuator_net"
    
    # 创建环境
    env = VelocityTrackingEasyEnv(sim_device='cuda:0', headless=headless, cfg=Cfg)
    
    # 加载策略
    body = torch.jit.load(logdir + '/checkpoints/body_latest.jit')
    adaptation_module = torch.jit.load(logdir + '/checkpoints/adaptation_module_latest.jit')
    
    print(f"Policy loaded successfully")
    
    num_eval_steps = 200
    obs = env.reset()
    
    # 创建历史缓冲区（手动管理）
    obs_history_length = 50  # 根据你的配置调整
    obs_history = torch.zeros((1, obs_history_length, env.num_obs), device='cpu')
    
    measured_x_vels = []
    
    for i in tqdm(range(num_eval_steps)):
        # 设置命令
        env.commands[:, 0] = 1.0  # x velocity
        env.commands[:, 1] = 0.0  # y velocity
        env.commands[:, 2] = 0.0  # yaw
        
        # 更新历史（简单的FIFO）
        obs_history = torch.cat([obs_history[:, 1:], obs.unsqueeze(1).cpu()], dim=1)
        
        # 准备输入
        obs_dict = {"obs_history": obs_history}
        
        # 运行策略
        with torch.no_grad():
            latent = adaptation_module.forward(obs_history)
            actions = body.forward(torch.cat((obs_history[:, -1], latent), dim=-1))
        
        # 确保动作在正确设备上
        actions = actions.to(env.device)
        
        # 限制动作范围防止爆炸
        actions = torch.clamp(actions, -1.0, 1.0)
        
        if i % 50 == 0:
            print(f"\nStep {i}:")
            print(f"  Actions: [{actions.min():.3f}, {actions.max():.3f}]")
            print(f"  Velocity: {env.base_lin_vel[0].cpu().numpy()}")
            print(f"  Position: {env.root_states[0, :3].cpu().numpy()}")
        
        # 执行
        obs, rew, done, info = env.step(actions)
        measured_x_vels.append(env.base_lin_vel[0, 0].cpu().numpy())
    
    print(f"\n=== Policy Test Results ===")
    print(f"Average X velocity: {np.mean(measured_x_vels):.3f} m/s")
    print(f"Max X velocity: {np.max(measured_x_vels):.3f} m/s")


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--policy':
        print("Testing with policy (no HistoryWrapper)...")
        test_with_policy(headless=False)
    else:
        print("Running simple test (no policy)...")
        simple_test(headless=False)