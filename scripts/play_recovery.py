import isaacgym

assert isaacgym
import torch
import numpy as np

import glob
import pickle as pkl

from go1_gym.envs import *
from go1_gym.envs.base.legged_robot_config import Cfg
from go1_gym.envs.go1.go2w_recovery_config import config_go2w_recovery
from go1_gym.envs.go1.recovery_env import RecoveryEnv

from tqdm import tqdm

# 使用recovery配置
config_go2w_recovery(Cfg)


def load_policy(logdir):
    body = torch.jit.load(logdir + '/checkpoints/body_latest.jit')
    adaptation_module = torch.jit.load(logdir + '/checkpoints/adaptation_module_latest.jit')

    def policy(obs, info={}):
        latent = adaptation_module.forward(obs["obs_history"].to('cpu'))
        action = body.forward(torch.cat((obs["obs_history"].to('cpu'), latent), dim=-1))
        info['latent'] = latent
        return action

    return policy


def load_env(label, headless=False):
    dirs = glob.glob(f"./runs/{label}/*")
    logdir = sorted(dirs)[0]

    with open(logdir + "/parameters.pkl", 'rb') as file:
        pkl_cfg = pkl.load(file)
        print("Available config keys:", pkl_cfg.keys())
        cfg = pkl_cfg["Cfg"]
        print("Config keys:", cfg.keys())

        for key, value in cfg.items():
            if hasattr(Cfg, key):
                for key2, value2 in cfg[key].items():
                    setattr(getattr(Cfg, key), key2, value2)

    # 关闭域随机化用于测试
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

    # 测试环境设置
    Cfg.env.num_recording_envs = 1
    Cfg.env.num_envs = 1
    Cfg.terrain.num_rows = 5
    Cfg.terrain.num_cols = 5
    Cfg.terrain.border_size = 0
    Cfg.terrain.center_robots = True
    Cfg.terrain.center_span = 1
    Cfg.terrain.teleport_robots = True

    from go1_gym.envs.wrappers.history_wrapper import HistoryWrapper

    env = RecoveryEnv(sim_device='cuda:0', headless=headless, cfg=Cfg)
    env = HistoryWrapper(env)
    
    # 加载策略
    policy = load_policy(logdir)

    return env, policy


def play_recovery(headless=True):
    from ml_logger import logger

    # 指定训练好的模型路径
    label = "go2w-recovery/2025-XX-XX/train"  # 需要根据实际训练结果修改

    env, policy = load_env(label, headless=headless)

    num_eval_steps = 1000  # 足够长的时间来观察recovery
    
    # 记录数据
    success_count = 0
    total_episodes = 0
    recovery_times = []
    
    obs = env.reset()
    
    print("开始Recovery测试...")
    print("观察机器狗是否能从各种倒地姿态恢复到正常站立")

    for i in tqdm(range(num_eval_steps)):
        with torch.no_grad():
            actions = policy(obs)
        
        # 限制动作范围
        actions = torch.clamp(actions, -1.0, 1.0)
        obs, rew, done, info = env.step(actions)
        
        # 检查是否成功恢复
        if 'recovery_success' in info and info['recovery_success'][0]:
            if total_episodes == 0 or not hasattr(env, '_last_success_step'):
                success_count += 1
                recovery_times.append(i * env.dt)
                env._last_success_step = i
                print(f"成功恢复! 第{success_count}次, 用时: {i * env.dt:.2f}秒")
        
        # 定期输出状态信息
        if i % 100 == 0:
            print(f"\n=== Step {i} ===")
            if hasattr(env, 'base_pos'):
                pos = env.base_pos[0].cpu().numpy()
                print(f"位置: x={pos[0]:.3f}, y={pos[1]:.3f}, z={pos[2]:.3f}")
            
            if hasattr(env, 'projected_gravity'):
                gravity = env.projected_gravity[0].cpu().numpy()
                roll_approx = np.arctan2(gravity[0], -gravity[2])  # 近似roll
                pitch_approx = np.arctan2(gravity[1], -gravity[2])  # 近似pitch
                print(f"姿态估计: roll={roll_approx*180/np.pi:.1f}°, pitch={pitch_approx*180/np.pi:.1f}°")
            
            if hasattr(env, 'base_ang_vel'):
                ang_vel = env.base_ang_vel[0].cpu().numpy()
                print(f"角速度: {np.linalg.norm(ang_vel):.3f} rad/s")
            
            print(f"当前奖励: {rew[0]:.3f}")
            
            # 接触状态
            if 'contact_states' in info:
                contacts = info['contact_states'][0]
                print(f"轮子接触: {np.sum(contacts)}/4")
        
        # 重置环境（模拟新的recovery场景）
        if done[0] or i % 500 == 499:  # 每500步或episode结束时重置
            total_episodes += 1
            obs = env.reset()
            print(f"\n--- 重置环境 (Episode {total_episodes}) ---")

    # 统计结果
    print(f"\n=== Recovery测试结果 ===")
    print(f"总episodes: {total_episodes}")
    print(f"成功恢复次数: {success_count}")
    if total_episodes > 0:
        success_rate = success_count / total_episodes * 100
        print(f"成功率: {success_rate:.1f}%")
    
    if recovery_times:
        print(f"平均恢复时间: {np.mean(recovery_times):.2f}秒")
        print(f"最快恢复时间: {np.min(recovery_times):.2f}秒")
        print(f"最慢恢复时间: {np.max(recovery_times):.2f}秒")


if __name__ == '__main__':
    # 设置为False以观察视觉效果
    play_recovery(headless=False)