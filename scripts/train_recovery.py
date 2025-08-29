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
    
    # Recovery-specific observation design (86 dimensions total):
    # projected_gravity(3) + base_ang_vel(3) + dof_pos(16) + dof_vel(16) + actions(16) + last_actions(16) + last_last_actions(16) = 86
    # 注意：Recovery环境重写了_compute_observations方法，这些配置主要用于确保不干扰自定义观测
    Cfg.env.observe_vel = False  # 不使用基类的速度观测，我们自己处理角速度
    Cfg.env.observe_two_prev_actions = False  # 不使用基类的last_actions，我们自己处理
    Cfg.env.observe_yaw = False  # 不需要yaw
    Cfg.env.observe_gait_commands = False  # 不需要步态命令
    Cfg.env.observe_timing_parameter = False  # 不需要时间参数
    Cfg.env.observe_clock_inputs = False  # 不需要时钟输入
    Cfg.env.observe_command = False  # 不需要命令观测
    Cfg.commands.num_commands = 0  # 无外部命令

    # 论文版奖励权重设计 - 所有权重在此统一设置
    # 基础奖励（总是计算）
    Cfg.reward_scales.orientation = 2.0         # k_orient = 2.0 (论文值)
    Cfg.reward_scales.height = 0.5              # k_h_shp = 0.5 (论文值)  
    Cfg.reward_scales.posture = 1.5             # k_posture = 1.5 (论文值，exp(-d)已在函数中)
    Cfg.reward_scales.time_penalty = 0.02       # k_time = 0.02 (论文值，取绝对值)
    Cfg.reward_scales.nonfoot_impact = 0.5      # k_impact = 0.5 (论文值)
    
    # 精细化奖励（只在near_success时计算）
    Cfg.reward_scales.smoothness = 0.1          # k_smooth = 0.1 (论文值)
    Cfg.reward_scales.joint_acc = 0.016         # k_jacc = 1e-3 * 16 (因为改成mean需要补偿) 
    Cfg.reward_scales.power = 0.0016            # k_power = 1e-4 * 16 (因为改成mean需要补偿)
    Cfg.reward_scales.angvel = 0.01             # k_angvel = 0.01 (论文值)
    
    # 成功奖励
    Cfg.reward_scales.success_bonus = 8.0       # k_success = 8.0 (论文值)

    # Set reward function container  
    Cfg.rewards.reward_container_name = "RecoveryRewardsV2"
    Cfg.rewards.only_positive_rewards = False  # 使用原工程方式确保奖励不为负
    Cfg.rewards.only_positive_rewards_ji22_style = True

    # Domain randomization settings (suitable for recovery task)
    Cfg.domain_rand.randomize_friction = True
    Cfg.domain_rand.friction_range = [0.3, 1.5]
    Cfg.domain_rand.randomize_base_mass = True
    Cfg.domain_rand.added_mass_range = [-0.5, 2.0]
    Cfg.domain_rand.randomize_motor_strength = True
    Cfg.domain_rand.motor_strength_range = [0.9, 1.1]
    
    # Training parameter adjustment
    Cfg.env.episode_length_s = 15  # Each episode 15 seconds
    
    # Enable video recording like original project
    Cfg.env.record_video = True
    Cfg.env.num_recording_envs = 1
    
    # Terrain settings (与原工程保持一致)
    Cfg.terrain.mesh_type = "trimesh"  # 改为和原工程一样的trimesh
    Cfg.terrain.measure_heights = False
    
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

    # ========= 错开课程学习更新 =========
    TOTAL_UPDATES = 50000
    CHUNK = 2500                      # 每段更新步数
    ENV_CURRICULUM_CHUNK = 10000      # 环境课程学习更新周期（慢）
    
    for it in range(0, TOTAL_UPDATES, CHUNK):
        # 奖励函数课程学习进度（快，每2500步更新）
        reward_progress = min(1.0, it / TOTAL_UPDATES)
        
        # 初始状态课程学习进度（慢，每10000步更新）
        env_progress = min(1.0, (it // ENV_CURRICULUM_CHUNK) * ENV_CURRICULUM_CHUNK / TOTAL_UPDATES)

        print(f"[Curriculum] Step {it}: Reward progress={reward_progress:.3f}, Env progress={env_progress:.3f}")

        # 1) 奖励权重课程学习（快节奏）
        Cfg.reward_scales.smoothness = 0.10 * reward_progress
        Cfg.reward_scales.joint_acc  = 0.016 * reward_progress  # 调整后的值
        Cfg.reward_scales.power      = 0.0016 * reward_progress # 调整后的值
        Cfg.reward_scales.angvel     = 0.01 * reward_progress

        # 2) 奖励函数阈值课程学习（快节奏）
        try:
            base_env = env.unwrapped if hasattr(env, "unwrapped") else env
            if hasattr(base_env, "reward_container") and hasattr(base_env.reward_container, "update_curriculum"):
                base_env.reward_container.update_curriculum(reward_progress)
        except Exception as e:
            print(f"[WARN] reward curriculum update skipped: {e}")

        # 3) 初始状态课程学习（慢节奏）- 传递给环境
        try:
            base_env = env.unwrapped if hasattr(env, "unwrapped") else env
            if hasattr(base_env, "set_env_curriculum"):
                base_env.set_env_curriculum(env_progress)
            # 设置环境属性供环境内部使用
            base_env.env_curriculum_factor = env_progress
        except Exception as e:
            print(f"[WARN] env curriculum update skipped: {e}")

        # 4) 域随机化课程学习（使用环境进度）
        def lerp(a, b, t): return a + (b - a) * t
        Cfg.domain_rand.friction_range     = [lerp(0.8, 0.4, env_progress), lerp(1.2, 1.8, env_progress)]
        Cfg.domain_rand.restitution_range  = [lerp(0.0, 0.0, env_progress), lerp(0.3, 0.4, env_progress)]
        Cfg.domain_rand.added_mass_range   = [lerp(-0.0, -0.5, env_progress), lerp(0.0, 2.0, env_progress)]

        # 5) 本段训练
        runner.learn(num_learning_iterations=CHUNK, init_at_random_ep_len=True, eval_freq=500)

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