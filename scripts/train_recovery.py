# -*- coding: utf-8 -*-
def train_go2w_recovery(headless=True):

    import isaacgym
    assert isaacgym
    import torch

    from go1_gym.envs.base.legged_robot_config import Cfg
    from go1_gym.envs.go1.go2w_recovery_config import config_go2w_recovery
    
    from go1_gym.envs.go1.recovery_env import RecoveryEnv

    from ml_logger import logger

    from go1_gym_learn.ppo_cse import Runner
    from go1_gym.envs.wrappers.history_wrapper import HistoryWrapper
    from go1_gym_learn.ppo_cse.actor_critic import AC_Args
    from go1_gym_learn.ppo_cse.ppo import PPO_Args
    from go1_gym_learn.ppo_cse import RunnerArgs

    # Use recovery configuration
    config_go2w_recovery(Cfg)

    # Disable most privileged observations like original project
    Cfg.env.priv_observe_friction_indep = False
    Cfg.env.priv_observe_joint_friction = False
    Cfg.env.priv_observe_Kp_factor = False
    Cfg.env.priv_observe_Kd_factor = False
    Cfg.domain_rand.randomize_friction = True
    Cfg.env.priv_observe_friction = True
    Cfg.domain_rand.friction_range = [0.1, 3.0]
    Cfg.domain_rand.randomize_restitution = True
    Cfg.env.priv_observe_restitution = True
    Cfg.domain_rand.restitution_range = [0.0, 0.4]
    Cfg.domain_rand.randomize_base_mass = True

    # Override privileged observations to match original project
    Cfg.env.num_observation_history = 30
    Cfg.env.num_privileged_obs = 2
    
    # Recovery观测空间：86维，完全自定义
    # projected_gravity(3) + base_ang_vel(3) + dof_pos(16) + dof_vel(16) + actions(16) + last_actions(16) + last_last_actions(16) = 86
    Cfg.env.num_observations = 86  # 明确设置86维观测
    Cfg.env.num_scalar_observations = 86
    Cfg.commands.num_commands = 0  # 无外部命令

    # Recovery专用奖励权重设计 - 突出关节角度目标
    # 基础奖励（总是计算）
    Cfg.reward_scales.posture = 5.0            # 最高权重：强力鼓励达到目标关节角度
    Cfg.reward_scales.height = 2             # 中等权重：配合关节角度的高度变化
    Cfg.reward_scales.orientation = 1         # 最低权重：基本都竖直，不是主要难点
    Cfg.reward_scales.time_penalty = 0       # k_time = 0.02 (论文值，取绝对值)
    Cfg.reward_scales.nonfoot_impact = 1e-3      # 大幅增加碰撞惩罚，防止机器人趴下作弊
    
    # 精细化奖励项（直接启用，不需要课程学习）
    # 注意：这些函数内部已经是exp(-x)形式，自带惩罚机制，权重应为正
    Cfg.reward_scales.smoothness = 0#1e-4          # 正值：奖励平滑运动 (exp(-diff))
    Cfg.reward_scales.joint_acc = 0#0.8          # 正值：奖励小加速度 (exp(-acc))
    Cfg.reward_scales.power = 0#0.008             # 正值：奖励低功耗 (exp(-power))
    Cfg.reward_scales.angvel = 0.1#0.1              # 正值：奖励小角速度 (exp(-angvel))
    
    # 成功奖励
    Cfg.reward_scales.success_bonus = 8.0       # k_success = 8.0 (论文值)
    # 轮子相关奖励（鼓励停轮、减少滑移）
    Cfg.reward_scales.wheel_speed_still = 0.1
    Cfg.reward_scales.wheel_slip = 0.1
    Cfg.reward_scales.multi_contact =  0.0

    # Set reward function container  
    Cfg.rewards.reward_container_name = "RecoveryRewardsV2"
    Cfg.rewards.only_positive_rewards = False  # Recovery任务允许负奖励
    Cfg.rewards.only_positive_rewards_ji22_style = False  # Recovery任务奖励设计已经主要为正值，不需要复杂处理

    # Domain randomization settings (参考原工程)
    Cfg.domain_rand.randomize_friction = False
    Cfg.domain_rand.friction_range = [0.1, 3.0]  # 与原工程一致
    Cfg.domain_rand.randomize_restitution = True
    Cfg.domain_rand.restitution_range = [0.0, 0.4]  # 与原工程一致
    Cfg.domain_rand.randomize_base_mass = True
    Cfg.domain_rand.added_mass_range = [-1.0, 3.0]  # 与原工程一致
    Cfg.domain_rand.randomize_motor_strength = True
    Cfg.domain_rand.motor_strength_range = [0.9, 1.1]  # 与原工程一致
    Cfg.domain_rand.randomize_motor_offset = True
    Cfg.domain_rand.motor_offset_range = [-0.02, 0.02]  # 与原工程一致
    Cfg.domain_rand.randomize_gravity = False  # Recovery训练使用正常重力
    # Cfg.domain_rand.gravity_range = [-1.0, 1.0]  # 注释掉微重力设置
    # Cfg.domain_rand.gravity_rand_interval_s = 8.0  
    # Cfg.domain_rand.gravity_impulse_duration = 0.99
    
    # Training parameter adjustment
    Cfg.env.episode_length_s = 5  # Each episode 15 seconds
    # 动作幅度限制：恢复任务中将动作裁剪在 [-10, 10] 区间，避免轮子/关节目标过激
    Cfg.normalization.clip_actions = 10.0
    Cfg.env.debug_rew_stats_every = 100
    # Enable video recording like original project
    Cfg.env.record_video = True
    Cfg.env.num_recording_envs = 1
    # Console debug prints for torque saturation (every N steps; 0 = off)
    Cfg.env.debug_print_every = 100
    
    # Terrain settings - 使用最简单的plane避免机器人卡在地形里
    Cfg.terrain.mesh_type = "plane"  # 完全平坦的平面
    Cfg.terrain.measure_heights = False
    Cfg.terrain.static_friction = 1.5
    Cfg.terrain.dynamic_friction = 1.5
    Cfg.terrain.restitution = 0.0
    # Create environment
    env = RecoveryEnv(sim_device='cuda:0', headless=headless, cfg=Cfg)
    
    # Initialize curriculum learning
    env.env_curriculum_factor = 0.0
    
    # Log experiment parameters
    logger.log_params(AC_Args=vars(AC_Args), PPO_Args=vars(PPO_Args), RunnerArgs=vars(RunnerArgs),
                      Cfg=vars(Cfg))

    # Wrap environment
    env = HistoryWrapper(env)

    # Create trainer
    gpu_id = 0
    runner = Runner(env, device=f"cuda:{gpu_id}")

    # 简化训练：直接学习，不需要课程学习
    TOTAL_UPDATES = 50000
    runner.learn(num_learning_iterations=TOTAL_UPDATES, init_at_random_ep_len=True, eval_freq=500)

if __name__ == '__main__':
    from pathlib import Path
    from ml_logger import logger
    from go1_gym import MINI_GYM_ROOT_DIR

    stem = Path(__file__).stem
    logger.configure(logger.utcnow(f'go2w-recovery/%Y-%m-%d/{stem}/%H%M%S.%f'),
                     root=Path(f"{MINI_GYM_ROOT_DIR}/runs").resolve(), )
    
    # Configure tensorboard logging
    logger.log_text("""
                charts: 
                - yKey: train/episode/rew_total/mean
                  xKey: iterations
                - yKey: train/episode/rew_orientation_recovery/mean
                  xKey: iterations
                - yKey: train/episode/rew_height_recovery/mean
                  xKey: iterations
                - yKey: train/episode/rew_stability/mean
                  xKey: iterations
                - yKey: train/episode/rew_ground_contact/mean
                  xKey: iterations
                - yKey: train/episode/rew_success_bonus/mean
                  xKey: iterations
                - yKey: train/episode/rew_upright_bonus/mean
                  xKey: iterations
                - type: video
                  glob: "videos/*.mp4"
                """, filename=".charts.yml", dedent=True)

    # Start training
    train_go2w_recovery(headless=False)  # 与原工程保持一致，启用可视化界面以支持视频录制
