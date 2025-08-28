print(">>> LOADING go2w_recovery_config.py")
from typing import Union

from params_proto import Meta

from go1_gym.envs.base.legged_robot_config import Cfg


def config_go2w_recovery(Cnfg: Union[Cfg, Meta]):
    _ = Cnfg.init_state

    _.pos = [0.0, 0.0, 0.5]  # x,y,z [m]
    _.default_joint_angles = {  # = target angles [rad] when action = 0.0
            'FL_hip_joint': 0.0,   # [rad]
            'RL_hip_joint': 0.0,   # [rad]
            'FR_hip_joint': 0.0 ,  # [rad]
            'RR_hip_joint': 0.0,   # [rad]

            'FL_thigh_joint': 0.67,     # [rad]
            'RL_thigh_joint': 0.67,   # [rad]
            'FR_thigh_joint': 0.67,     # [rad]
            'RR_thigh_joint': 0.67,   # [rad]

            'FL_calf_joint': -1.3,   # [rad]
            'RL_calf_joint': -1.3,    # [rad]
            'FR_calf_joint': -1.3,  # [rad]
            'RR_calf_joint': -1.3,    # [rad]
            
            'FL_foot_joint':0.0,
            'RL_foot_joint':0.0,
            'FR_foot_joint':0.0,
            'RR_foot_joint':0.0,
    }

    _ = Cnfg.control
    _.control_type = 'P'
    _.stiffness = {'hip_joint': 50., 'thigh_joint': 50., 'calf_joint': 50., 'foot_joint': 20}
    _.damping   = {'hip_joint': 1, 'thigh_joint': 1, 'calf_joint': 1, 'foot_joint': 0.5}
    # action scale: target angle = actionScale * action + defaultAngle
    _.action_scale = 0.25
    _.hip_scale_reduction = 0.5
    # decimation: Number of control action updates @ sim DT per policy DT
    _.decimation = 4
    _.wheel_speed = 0  # Recovery时不需要轮子转动

    _ = Cnfg.asset
    _.file = '{MINI_GYM_ROOT_DIR}/resources/robots/go2w/urdf/go2w.urdf'
    _.foot_name = "foot"
    _.name = "go2w"
    _.wheel_name = ["foot"]
    _.hip_names = ["FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint"]
    _.penalize_contacts_on = ["thigh", "calf"]
    _.terminate_after_contacts_on = ["base", "Head"]
    _.self_collisions = 1  # 1 to disable, 0 to enable...bitwise filter
    _.flip_visual_attachments = True
    _.fix_base_link = False
    _.collapse_fixed_joints = True

    _ = Cnfg.rewards
    _.soft_dof_pos_limit = 0.9
    _.base_height_target = 0.34
    _.target_roll = 0.0  # 目标roll角度
    _.target_pitch = 0.0  # 目标pitch角度
    _.recovery_timeout = 10.0  # recovery超时时间(秒)
    _.max_reward = None  # 奖励上限，None表示无限制

    _ = Cnfg.reward_scales
    _.torques = -0.0001
    _.action_rate = -0.01
    _.dof_pos_limits = -10.0
    _.orientation_recovery = 10.0  # 姿态恢复奖励
    _.height_recovery = 5.0  # 高度恢复奖励
    _.stability = 2.0  # 稳定性奖励
    _.ground_contact = 3.0  # 接触地面奖励
    _.energy_penalty = -0.5  # 能耗惩罚
    _.angular_velocity_penalty = -1.0  # 角速度惩罚
    _.success_bonus = 100.0  # 成功恢复奖励

    _ = Cnfg.terrain
    _.mesh_type = 'plane'  # Recovery在平地上进行
    _.measure_heights = False
    _.terrain_noise_magnitude = 0.0
    _.teleport_robots = True
    _.border_size = 50
    
    # Recovery训练的地形参数
    _.horizontal_scale = 0.1
    _.vertical_scale = 0.005
    _.static_friction = 1.0
    _.dynamic_friction = 1.0
    _.restitution = 0.0
    _.terrain_length = 8.
    _.terrain_width = 8.
    _.num_rows = 10
    _.num_cols = 20
    _.teleport_thresh = 2.0
    _.x_offset = 0.0  # 添加缺失的 x_offset
    _.x_init_offset = 0.0
    _.y_init_offset = 0.0

    _.terrain_proportions = [0, 0, 0, 0, 0, 0, 0, 0, 1.0]
    _.curriculum = False

    _ = Cnfg.env
    _.num_observations = 86  # 论文式观察空间: 3+3+16+16+16+16+16 = 86
    _.observe_vel = True
    _.num_envs = 4000
    _.num_actions = 16
    _.episode_length_s = 20  # 20秒episode长度，给足够时间recovery
    _.observe_two_prev_actions = False  # 不需要，因为有历史信息
    _.observe_yaw = False  # 不需要，重力向量已包含方向信息
    _.num_scalar_observations = 86
    
    # 特权观测配置 - 与原工程保持一致
    _.priv_observe_friction = False
    _.priv_observe_friction_indep = False
    _.priv_observe_ground_friction = False
    _.priv_observe_ground_friction_per_foot = False
    _.priv_observe_restitution = False
    _.priv_observe_base_mass = False
    _.priv_observe_com_displacement = False
    _.priv_observe_motor_strength = False
    _.priv_observe_motor_offset = False
    _.priv_observe_joint_friction = False
    _.priv_observe_Kp_factor = False
    _.priv_observe_Kd_factor = False
    _.priv_observe_contact_forces = False
    _.priv_observe_contact_states = False
    _.priv_observe_body_velocity = False
    _.priv_observe_foot_height = False
    _.priv_observe_body_height = False
    _.priv_observe_gravity = False
    _.priv_observe_terrain_type = False
    _.priv_observe_clock_inputs = False
    _.priv_observe_doubletime_clock_inputs = False
    _.priv_observe_halftime_clock_inputs = False
    _.priv_observe_desired_contact_states = False
    _.priv_observe_dummy_variable = False
    
    # 临时修改：先用实际维度6让程序跑起来，再调试
    _.num_privileged_obs = 6

    _ = Cnfg.commands
    _.heading_command = False
    _.resampling_time = 100.0  # Recovery不需要命令切换
    _.command_curriculum = False
    _.num_commands = 0  # Recovery任务不需要外部命令

    _ = Cnfg.domain_rand
    # Recovery任务的随机化设置
    _.randomize_base_mass = True
    _.added_mass_range = [-1, 3]
    _.push_robots = False  # Recovery时不推机器狗
    _.max_push_vel_xy = 0.0
    _.randomize_friction = True
    _.friction_range = [0.3, 1.5]  # 适中的摩擦力范围
    _.randomize_restitution = False
    _.restitution_range = [0.0, 0.1]
    _.restitution = 0.5  # 与原工程保持一致的地面反弹系数
    _.randomize_com_displacement = True
    _.com_displacement_range = [-0.05, 0.05]  # 较小的重心偏移
    _.randomize_motor_strength = True
    _.motor_strength_range = [0.9, 1.1]
    _.randomize_Kp_factor = False
    _.Kp_factor_range = [0.8, 1.3]
    _.randomize_Kd_factor = False
    _.Kd_factor_range = [0.5, 1.5]
    _.randomize_motor_offset = False
    _.motor_offset_range = [0.0, 0.0]
    _.rand_interval_s = 10
    
    # Recovery特有的随机化
    _.randomize_initial_pose = True
    _.initial_roll_range = [-3.14, 3.14]  # 随机初始roll角度
    _.initial_pitch_range = [-1.57, 1.57]  # 随机初始pitch角度
    _.initial_yaw_range = [-3.14, 3.14]  # 随机初始yaw角度
    _.initial_height_range = [0.1, 0.8]  # 随机初始高度
    _.randomize_initial_joint_positions = True
    _.initial_joint_noise_range = [-0.3, 0.3]  # 关节初始位置噪声

print(">>> DEFINED config_go2w_recovery")