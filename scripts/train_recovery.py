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

    # Paper-style reward weights design - 降低所有奖励权重，重点降低orientation_error
    # Core rewards - 整体降低奖励，以恢复到默认位置为主要目标
    Cfg.reward_scales.orientation_error = 1.0   # Orientation error (大幅降低)
    Cfg.reward_scales.height_target = 2.0       # Height target (降低)
    Cfg.reward_scales.upright_bonus = 3.0       # Upright bonus (降低)
    Cfg.reward_scales.stability_bonus = 4.0     # Stability bonus (降低)
    
    # 新增Roll/Pitch专门控制
    Cfg.reward_scales.roll_control = 3.0        # Roll角控制 (防侧翻)
    Cfg.reward_scales.pitch_control = 3.0       # Pitch角控制 (防前后翻)
    
    # 主要奖励：恢复到默认位置
    Cfg.reward_scales.default_position_recovery = 5.0  # 默认位置恢复奖励 (主要奖励)
    
    # Penalties - use curriculum learning
    Cfg.reward_scales.contact_impact = -0.1         # Contact impact penalty (reduced from -1.0)
    Cfg.reward_scales.joint_acceleration = -0.5     # Joint acceleration penalty (curriculum learning)
    Cfg.reward_scales.torque_penalty = -0.01        # Torque penalty (curriculum learning)
    Cfg.reward_scales.action_smoothness = -0.1      # Action smoothness (curriculum learning)
    Cfg.reward_scales.velocity_penalty = -0.5       # Velocity penalty (curriculum learning)
    Cfg.reward_scales.energy_efficiency = -0.001    # Energy efficiency (curriculum learning)
    Cfg.reward_scales.angular_momentum = -0.2       # Angular momentum penalty (curriculum learning)
    
    # Auxiliary rewards
    Cfg.reward_scales.foot_contact_consistency = 2.0  # Foot contact consistency
    Cfg.reward_scales.joint_position_regularization = -0.1  # Joint position regularization

    # Set reward function container  
    Cfg.rewards.reward_container_name = "RecoveryRewardsV2"
    Cfg.rewards.only_positive_rewards = True  # 使用原工程方式确保奖励不为负
    Cfg.rewards.only_positive_rewards_ji22_style = False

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
    
    # Debug: Print actual observation dimensions
    print(f"DEBUG: env.num_obs = {env.num_obs}")
    print(f"DEBUG: env.num_privileged_obs = {env.num_privileged_obs}")
    print(f"DEBUG: Cfg.env.num_observations = {Cfg.env.num_observations}")
    print(f"DEBUG: Cfg.env.num_observation_history = {Cfg.env.num_observation_history}")
    print(f"DEBUG: env.obs_buf.shape = {env.obs_buf.shape}")
    print(f"DEBUG: env.privileged_obs_buf.shape = {env.privileged_obs_buf.shape}")

    # Log experiment parameters
    logger.log_params(AC_Args=vars(AC_Args), PPO_Args=vars(PPO_Args), RunnerArgs=vars(RunnerArgs),
                      Cfg=vars(Cfg))

    # Wrap environment
    env = HistoryWrapper(env)
    
    # Debug: Print history wrapper dimensions
    print(f"DEBUG: env.num_obs_history = {env.num_obs_history}")
    print(f"DEBUG: Expected total input = obs_history + privileged_obs = {env.num_obs_history} + {env.num_privileged_obs} = {env.num_obs_history + env.num_privileged_obs}")
    
    # Create trainer
    gpu_id = 0
    runner = Runner(env, device=f"cuda:{gpu_id}")
    
    # Start training
    runner.learn(num_learning_iterations=50000, init_at_random_ep_len=True, eval_freq=500)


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