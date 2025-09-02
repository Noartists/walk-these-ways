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
    Cfg.reward_scales.posture = 30.0            # 最高权重：强力鼓励达到目标关节角度
    Cfg.reward_scales.height = 1.0              # 中等权重：配合关节角度的高度变化
    Cfg.reward_scales.orientation = 0.1         # 最低权重：基本都竖直，不是主要难点
    Cfg.reward_scales.time_penalty = 0.02       # k_time = 0.02 (论文值，取绝对值)
    Cfg.reward_scales.nonfoot_impact = 0.5      # k_impact = 0.5 (论文值)
    
    # 精细化奖励项（随课程学习增强，鼓励平滑运动）
    # 注意：这些函数内部已经是exp(-x)形式，自带惩罚机制，权重应为正
    # Cfg.reward_scales.smoothness = 1.0          # 正值：奖励平滑运动 (exp(-diff))
    # Cfg.reward_scales.joint_acc = 0.16         # 正值：奖励小加速度 (exp(-acc))
    # Cfg.reward_scales.power = 0.016            # 正值：奖励低功耗 (exp(-power)) - 暂时注释
    Cfg.reward_scales.angvel = 0.1             # 正值：奖励小角速度 (exp(-angvel))
    
    # 成功奖励
    Cfg.reward_scales.success_bonus = 8.0       # k_success = 8.0 (论文值)

    # Set reward function container  
    Cfg.rewards.reward_container_name = "RecoveryRewardsV2"
    Cfg.rewards.only_positive_rewards = False  # Recovery任务允许负奖励
    Cfg.rewards.only_positive_rewards_ji22_style = False  # Recovery任务奖励设计已经主要为正值，不需要复杂处理

    # Domain randomization settings (参考原工程)
    Cfg.domain_rand.randomize_friction = True
    Cfg.domain_rand.friction_range = [0.1, 3.0]  # 与原工程一致
    Cfg.domain_rand.randomize_restitution = True
    Cfg.domain_rand.restitution_range = [0.0, 0.4]  # 与原工程一致
    Cfg.domain_rand.randomize_base_mass = True
    Cfg.domain_rand.added_mass_range = [-1.0, 3.0]  # 与原工程一致
    Cfg.domain_rand.randomize_motor_strength = True
    Cfg.domain_rand.motor_strength_range = [0.9, 1.1]  # 与原工程一致
    Cfg.domain_rand.randomize_motor_offset = True
    Cfg.domain_rand.motor_offset_range = [-0.02, 0.02]  # 与原工程一致
    Cfg.domain_rand.randomize_gravity = True
    Cfg.domain_rand.gravity_range = [-1.0, 1.0]  # 与原工程一致
    Cfg.domain_rand.gravity_rand_interval_s = 8.0  # 与原工程一致
    Cfg.domain_rand.gravity_impulse_duration = 0.99  # 与原工程一致
    
    # Training parameter adjustment
    Cfg.env.episode_length_s = 15  # Each episode 15 seconds
    # 动作幅度限制：恢复任务中将动作裁剪在 [-1, 1] 区间，避免轮子/关节目标过激
    Cfg.normalization.clip_actions = 1.0
    
    # Enable video recording like original project
    Cfg.env.record_video = True
    Cfg.env.num_recording_envs = 1
    
    # Terrain settings - 使用最简单的plane避免机器人卡在地形里
    Cfg.terrain.mesh_type = "plane"  # 完全平坦的平面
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
    CHUNK = 2500                       # 每段更新步数
    ENV_CURRICULUM_CHUNK = 10000       # 环境课程学习更新周期（慢）

    for it in range(0, TOTAL_UPDATES, CHUNK):
        # 用 (it + CHUNK) 让最后一段达到 1.0
        reward_progress = min(1.0, (it + CHUNK) / TOTAL_UPDATES)

        # 环境课程：每 10000 一档，但最后一段也能到 1.0
        steps_done = it + CHUNK
        env_progress_steps = (steps_done // ENV_CURRICULUM_CHUNK)
        env_progress = min(1.0, env_progress_steps * (ENV_CURRICULUM_CHUNK / TOTAL_UPDATES))

        print(f"[Curriculum] Step {it}: Reward progress={reward_progress:.3f}, Env progress={env_progress:.3f}")

        # 统一拿一次 base_env
        base_env = env.unwrapped if hasattr(env, "unwrapped") else env

        # 1) 奖励权重课程（快）- 直接更新env
        base_env.update_reward_scales({
            # 'smoothness': 1.0  * reward_progress,
            # 'joint_acc':  0.16 * reward_progress,
            # 'power':      0.016* reward_progress,  # 暂时注释扭矩奖励
            'angvel':     0.1  * reward_progress
        })

        # 2)【可选其一】阈值课程：建议删掉这块，避免和 env 内部逻辑打架
        # if hasattr(base_env, "reward_container") and hasattr(base_env.reward_container, "update_curriculum"):
        #     base_env.reward_container.update_curriculum(reward_progress)

        # if ((it // CHUNK) % 5) == 0:
        #     base_env = env.unwrapped if hasattr(env, "unwrapped") else env
        #     rc = getattr(base_env, "reward_container", None)
        #     if rc is None:  # 兼容你环境里旧的命名
        #         rc = getattr(base_env, "recovery_rewards", None)
        #     if rc is not None and hasattr(rc, "debug_rewards"):
        #         rc.debug_rewards(tag=f"it={it}, rp={reward_progress:.2f}, ep={env_progress:.2f}")
        #     print("scales:",
        #           Cfg.reward_scales.smoothness,
        #           Cfg.reward_scales.joint_acc,
        #           Cfg.reward_scales.power,
        #           Cfg.reward_scales.angvel)
            
        # 3) 初始状态课程（慢）——传给环境（阈值若在 env 里也用这个进度）
        if hasattr(base_env, "set_env_curriculum"):
            base_env.set_env_curriculum(env_progress)
        base_env.env_curriculum_factor = env_progress  # 给 env.compute_reward 内部用

        runner.learn(num_learning_iterations=CHUNK, init_at_random_ep_len=True, eval_freq=100)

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
