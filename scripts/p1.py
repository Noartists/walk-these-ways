import isaacgym
assert isaacgym
import torch
import numpy as np
import time
import pickle as pkl
import glob

from go1_gym.envs import *
from go1_gym.envs.base.legged_robot_config import Cfg
from go1_gym.envs.go1.go2w_config import config_go2w
from go1_gym.envs.go1.velocity_tracking import VelocityTrackingEasyEnv
from go1_gym.envs.wrappers.history_wrapper import HistoryWrapper

def view_static_robot(headless=False):
    """
    查看机器人静止状态，包含落地过程
    """
    
    # 加载配置
    label = "gait-conditioned-agility/2025-08-20/train"
    dirs = glob.glob(f"./runs/{label}/*")
    if len(dirs) == 0:
        print(f"No training found at ./runs/{label}/")
        return
    
    logdir = sorted(dirs)[0]
    
    # 配置
    config_go2w(Cfg)
    
    # 加载训练配置
    with open(logdir + "/parameters.pkl", 'rb') as file:
        pkl_cfg = pkl.load(file)
        cfg = pkl_cfg["Cfg"]
        
        for key, value in cfg.items():
            if hasattr(Cfg, key):
                for key2, value2 in cfg[key].items():
                    setattr(getattr(Cfg, key), key2, value2)
    
    # 测试设置
    Cfg.env.num_envs = 1
    Cfg.terrain.num_rows = 5
    Cfg.terrain.num_cols = 5
    Cfg.terrain.center_robots = True
    
    # 关闭随机化
    Cfg.domain_rand.push_robots = False
    Cfg.domain_rand.randomize_friction = False
    Cfg.domain_rand.randomize_gravity = False
    Cfg.domain_rand.randomize_restitution = False
    Cfg.domain_rand.randomize_motor_offset = False
    Cfg.domain_rand.randomize_motor_strength = False
    Cfg.domain_rand.randomize_base_mass = False
    Cfg.domain_rand.randomize_lag_timesteps = False
    
    print("Creating environment...")
    env = VelocityTrackingEasyEnv(sim_device='cuda:0', headless=headless, cfg=Cfg)
    env = HistoryWrapper(env)
    
    # 重置
    obs = env.reset()
    
    print("\n" + "="*60)
    print("GO2W STATIC VIEW")
    print("="*60)
    
    # 先让机器人落地稳定（大约50步）
    print("\nWaiting for robot to land and stabilize...")
    zero_actions = torch.zeros((1, env.num_actions), device=env.device)
    
    for i in range(50):
        obs, _, _, _ = env.step(zero_actions)
        
        if i % 10 == 0:
            height = env.root_states[0, 2].item()
            print(f"  Step {i}: Height={height:.3f}m")
    
    print("\n=== Robot Stabilized ===")
    
    # 打印稳定后的状态
    position = env.root_states[0, :3].cpu().numpy()
    print(f"\nPosition: [{position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}] m")
    print(f"Standing height: {position[2]:.3f} m")
    
    # 关节角度
    print("\n=== Joint Angles (deg) ===")
    joint_names = [
        'FL_hip', 'FL_thigh', 'FL_calf', 'FL_foot',
        'FR_hip', 'FR_thigh', 'FR_calf', 'FR_foot',
        'RL_hip', 'RL_thigh', 'RL_calf', 'RL_foot',
        'RR_hip', 'RR_thigh', 'RR_calf', 'RR_foot'
    ]
    
    current_joints = env.dof_pos[0].cpu().numpy()
    for i, name in enumerate(joint_names):
        angle_deg = np.rad2deg(current_joints[i])
        joint_type = "W" if i in [3, 7, 11, 15] else " "
        print(f"  {name:12s}{joint_type}: {angle_deg:+6.1f}°")
    
    print("\n" + "="*60)
    print("OPTIONS:")
    print("1. Press 's' to save screenshot (not in IsaacGym)")
    print("2. Press SPACE to pause/resume")
    print("3. Press 'r' to reset view")
    print("4. Press Ctrl+C to exit")
    print("="*60)
    
    # 保持运行，让用户观察
    if not headless:
        try:
            paused = False
            step = 0
            
            while True:
                if not paused:
                    obs, _, _, _ = env.step(zero_actions)
                    step += 1
                    
                    # 定期输出状态
                    if step % 200 == 0:
                        height = env.root_states[0, 2].item()
                        vel = env.base_lin_vel[0].cpu().numpy()
                        print(f"\nStep {step}: Height={height:.3f}m, Vel=[{vel[0]:.2f}, {vel[1]:.2f}, {vel[2]:.2f}]")
                        print("(Robot should be standing still)")
                
                # 小延迟
                time.sleep(0.01)
                
        except KeyboardInterrupt:
            print("\nExiting...")
    
    print("Done")

def save_robot_state():
    """
    保存机器人状态数据（用于后续分析）
    """
    print("\n" + "="*60)
    print("SAVING ROBOT STATE DATA")
    print("="*60)
    
    label = "gait-conditioned-agility/2025-08-20/train"
    dirs = glob.glob(f"./runs/{label}/*")
    logdir = sorted(dirs)[0]
    
    config_go2w(Cfg)
    
    with open(logdir + "/parameters.pkl", 'rb') as file:
        pkl_cfg = pkl.load(file)
        cfg = pkl_cfg["Cfg"]
        for key, value in cfg.items():
            if hasattr(Cfg, key):
                for key2, value2 in cfg[key].items():
                    setattr(getattr(Cfg, key), key2, value2)
    
    Cfg.env.num_envs = 1
    Cfg.domain_rand.push_robots = False
    
    env = VelocityTrackingEasyEnv(sim_device='cuda:0', headless=True, cfg=Cfg)
    env = HistoryWrapper(env)
    
    obs = env.reset()
    
    # 落地稳定
    for _ in range(50):
        obs, _, _, _ = env.step(torch.zeros((1, env.num_actions), device=env.device))
    
    # 保存状态
    state_data = {
        'position': env.root_states[0, :3].cpu().numpy(),
        'orientation': env.root_states[0, 3:7].cpu().numpy(),
        'joint_positions': env.dof_pos[0].cpu().numpy(),
        'default_joints': env.default_dof_pos[0].cpu().numpy(),
        'height': env.root_states[0, 2].item()
    }
    
    # 保存到文件
    import json
    with open('robot_state.json', 'w') as f:
        json.dump({k: v.tolist() if hasattr(v, 'tolist') else v 
                  for k, v in state_data.items()}, f, indent=2)
    
    print(f"State saved to robot_state.json")
    print(f"Standing height: {state_data['height']:.3f} m")
    print(f"Joint angles (deg):")
    for i in range(16):
        print(f"  Joint {i:2d}: {np.rad2deg(state_data['joint_positions'][i]):+6.1f}°")

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--save':
        # 保存状态数据模式
        save_robot_state()
    else:
        # 可视化模式
        view_static_robot(headless=False)