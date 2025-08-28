"""
简单测试Recovery环境是否能正常初始化和运行
"""
import isaacgym

assert isaacgym
import torch

from go1_gym.envs.base.legged_robot_config import Cfg
from go1_gym.envs.go1.go2w_recovery_config import config_go2w_recovery
from go1_gym.envs.go1.recovery_env import RecoveryEnv

# 使用recovery配置
config_go2w_recovery(Cfg)

def test_recovery_env():
    print("正在初始化Recovery环境...")
    
    # 简化配置用于测试
    Cfg.env.num_envs = 10  # 少量环境用于测试
    Cfg.env.episode_length_s = 10
    
    try:
        # 创建环境
        env = RecoveryEnv(sim_device='cuda:0', headless=True, cfg=Cfg)
        print("✓ 环境创建成功")
        
        # 测试重置
        obs = env.reset()
        print(f"✓ 环境重置成功，观察空间大小: {obs.shape}")
        
        # 测试几步
        for i in range(10):
            actions = torch.zeros(env.num_envs, env.num_actions, device=env.device)
            obs, rewards, dones, info = env.step(actions)
            
            if i == 0:
                print(f"✓ Step成功，奖励形状: {rewards.shape}")
                print(f"  平均奖励: {rewards.mean().item():.3f}")
                
                # 检查一些关键信息
                if 'recovery_success' in info:
                    print(f"  Recovery成功数: {info['recovery_success'].sum()}")
                if 'projected_gravity' in info:
                    print(f"  投影重力可用: {info['projected_gravity'].shape}")
        
        print("✓ 环境基本功能测试通过")
        return True
        
    except Exception as e:
        print(f"✗ 环境测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = test_recovery_env()
    if success:
        print("\n🎉 Recovery环境测试完全通过!")
        print("现在可以运行训练脚本: python scripts/train_recovery.py")
    else:
        print("\n❌ 环境测试失败，需要修复问题后再继续")