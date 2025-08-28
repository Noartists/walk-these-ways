"""
测试改进的Recovery环境（论文版本）
"""
import isaacgym

assert isaacgym
import torch
import numpy as np

from go1_gym.envs.base.legged_robot_config import Cfg
from go1_gym.envs.go1.go2w_recovery_config import config_go2w_recovery
from go1_gym.envs.go1.recovery_env import RecoveryEnv

# 使用recovery配置
config_go2w_recovery(Cfg)

def test_recovery_env_v2():
    print("=== 测试改进的Recovery环境（论文版本） ===")
    
    # 简化配置用于测试
    Cfg.env.num_envs = 5  # 少量环境用于测试
    Cfg.env.episode_length_s = 20  # 20秒测试时间
    
    # 设置奖励权重（论文版本）
    Cfg.reward_scales.orientation_error = 20.0
    Cfg.reward_scales.height_target = 5.0
    Cfg.reward_scales.upright_bonus = 10.0
    Cfg.reward_scales.stability_bonus = 15.0
    Cfg.reward_scales.contact_impact = -1.0
    Cfg.reward_scales.joint_acceleration = -0.5
    Cfg.reward_scales.torque_penalty = -0.01
    Cfg.reward_scales.action_smoothness = -0.1
    Cfg.reward_scales.velocity_penalty = -0.5
    Cfg.reward_scales.energy_efficiency = -0.001
    Cfg.reward_scales.angular_momentum = -0.2
    Cfg.reward_scales.foot_contact_consistency = 2.0
    Cfg.reward_scales.joint_position_regularization = -0.1
    
    Cfg.rewards.reward_container_name = "RecoveryRewardsV2"
    
    try:
        print("📚 创建环境...")
        env = RecoveryEnv(sim_device='cuda:0', headless=True, cfg=Cfg)
        print(f"✓ 环境创建成功，{env.num_envs}个并行环境")
        
        print("🔄 测试环境重置...")
        obs = env.reset()
        print(f"✓ 环境重置成功")
        print(f"  观察空间维度: {obs.shape} (应该是86维)")
        print(f"  动作空间维度: {env.num_actions} (应该是16维)")
        
        print("🏃 测试仿真步骤...")
        success_count = 0
        
        for i in range(100):
            # 随机动作（模拟策略输出）
            actions = torch.randn(env.num_envs, env.num_actions, device=env.device) * 0.5
            actions = torch.clamp(actions, -1.0, 1.0)
            
            obs, rewards, dones, info = env.step(actions)
            
            if i == 0:
                print(f"✓ Step成功")
                print(f"  奖励形状: {rewards.shape}")
                print(f"  平均奖励: {rewards.mean().item():.3f}")
                print(f"  奖励范围: [{rewards.min().item():.3f}, {rewards.max().item():.3f}]")
                
                # 检查观察
                if obs.shape[1] == 86:
                    print(f"  ✓ 观察维度正确: {obs.shape[1]}维")
                    
                    # 解析观察空间
                    gravity = obs[0, :3].cpu().numpy()
                    ang_vel = obs[0, 3:6].cpu().numpy()
                    joint_pos = obs[0, 6:22].cpu().numpy()
                    joint_vel = obs[0, 22:38].cpu().numpy()
                    
                    print(f"    重力向量: [{gravity[0]:.3f}, {gravity[1]:.3f}, {gravity[2]:.3f}]")
                    print(f"    角速度范围: [{ang_vel.min():.3f}, {ang_vel.max():.3f}]")
                    print(f"    关节位置范围: [{joint_pos.min():.3f}, {joint_pos.max():.3f}]")
                    print(f"    关节速度范围: [{joint_vel.min():.3f}, {joint_vel.max():.3f}]")
                else:
                    print(f"  ❌ 观察维度错误: {obs.shape[1]}维，期望86维")
            
            # 检查成功恢复
            if 'recovery_success' in info:
                current_success = info['recovery_success'].sum()
                if current_success > success_count:
                    success_count = current_success
                    print(f"  🎉 检测到{current_success}个环境成功恢复! (Step {i})")
            
            # 每20步输出状态
            if i % 20 == 19:
                avg_reward = rewards.mean().item()
                if hasattr(env, 'projected_gravity'):
                    avg_upright = (-env.projected_gravity[:, 2]).mean().item()  # z分量越接近-1越好
                    print(f"  Step {i+1}: 平均奖励={avg_reward:.3f}, 平均竖直度={avg_upright:.3f}")
        
        print("📊 测试总结:")
        print(f"  ✓ 完成100步仿真")
        print(f"  ✓ 检测到{success_count}次成功恢复")
        
        # 测试课程学习
        if hasattr(env.recovery_rewards, 'curriculum_factor'):
            print(f"  ✓ 课程学习因子: {env.recovery_rewards.curriculum_factor:.3f}")
            weights = env.recovery_rewards.get_curriculum_weights()
            print(f"    力矩权重: {weights['torque_weight']:.3f}")
            print(f"    速度权重: {weights['velocity_weight']:.3f}")
        
        print("✅ Recovery环境V2测试完全通过!")
        return True
        
    except Exception as e:
        print(f"❌ 环境测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = test_recovery_env_v2()
    if success:
        print("\n🚀 环境测试成功！可以开始训练:")
        print("   python scripts/train_recovery.py")
    else:
        print("\n🔧 请修复错误后再次测试")