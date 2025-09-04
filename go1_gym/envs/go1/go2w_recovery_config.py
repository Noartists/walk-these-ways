print(">>> LOADING go2w_recovery_config.py")
from typing import Union
import numpy as np
from params_proto import Meta

from go1_gym.envs.base.legged_robot_config import Cfg


def config_go2w_recovery(Cnfg: Union[Cfg, Meta]):
    _ = Cnfg.init_state

    _.pos = [0.0, 0.0, 0.34]  # x,y,z [m] - 正常站立高度
    _.default_joint_angles = {  # = action=0时的稳定角度 (坐姿，避免弹起)
            'FL_hip_joint': 0.6,   # [rad] 坐姿髋关节角度
            'RL_hip_joint': 0.6,   # [rad]
            'FR_hip_joint': -0.6,  # [rad]
            'RR_hip_joint': -0.6,  # [rad]

            'FL_thigh_joint': np.pi / 2,    # [rad] 坐姿大腿角度
            'RL_thigh_joint': np.pi / 2,    # [rad]
            'FR_thigh_joint': np.pi / 2,    # [rad]
            'RR_thigh_joint': np.pi / 2,    # [rad]

            'FL_calf_joint': -2.6,   # [rad] 坐姿小腿角度
            'RL_calf_joint': -2.6,   # [rad]
            'FR_calf_joint': -2.6,   # [rad]
            'RR_calf_joint': -2.6,   # [rad]
            
            'FL_foot_joint':0.0,
            'RL_foot_joint':0.0,
            'FR_foot_joint':0.0,
            'RR_foot_joint':0.0,
    }

    _ = Cnfg.control
    _.control_type = 'P'
    _.stiffness = {'hip_joint': 50., 'thigh_joint': 50., 'calf_joint': 50., 'foot_joint': 20}
    _.damping   = {'hip_joint': 1, 'thigh_joint': 1, 'calf_joint': 1, 'foot_joint': 0.5}
    _.action_scale = 0.25
    _.hip_scale_reduction = 0.5
    # _.stiffness = {'hip_joint': 25., 'thigh_joint': 30., 'calf_joint': 30., 'foot_joint': 15}
    # _.damping   = {'hip_joint': 2., 'thigh_joint': 2.5, 'calf_joint': 2.5, 'foot_joint': 1.}
    # action scale: target angle = actionScale * action + defaultAngle
    # 为 recovery 提供更大的动作幅度以跳出坐姿
    # 顺序为每条腿 [hip, thigh, calf, foot] × 4
    # _.action_scale = [
    #     0.5, 1.5, 1.5, 0,  # thigh/calf能到±1.5，覆盖目标范围
    #     0.5, 1.5, 1.5, 0,
    #     0.5, 1.5, 1.5, 0,
    #     0.5, 1.5, 1.5, 0,
    # ]
    # _.hip_scale_reduction = 1.0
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
    # Recovery 任务早期探索：避免因 base/Head 触地被硬终止，改为只按时长重置
    _.terminate_after_contacts_on = []
    _.self_collisions = 1  # 1 to disable, 0 to enable...bitwise filter
    _.flip_visual_attachments = True
    _.fix_base_link = False
    _.collapse_fixed_joints = True

    _ = Cnfg.rewards
    _.soft_dof_pos_limit = 0.9
    _.base_height_target = 0.36  # Go2w站立高度，考虑轮子后略高于Go1(0.34)
    _.target_roll = 0.0  # 目标roll角度
    _.target_pitch = 0.0  # 目标pitch角度
    _.max_reward = None  # 奖励上限，None表示无限制

    # 奖励权重由训练脚本统一管理，这里只保留必要的基础配置

    _ = Cnfg.terrain
    _.mesh_type = 'plane'  # 使用最简单的平面，避免机器人卡在地形里
    _.measure_heights = False
    _.static_friction = 1.0  
    _.dynamic_friction = 1.0
    _.restitution = 0.0
    # 必需的地形配置属性（从基类复制）
    _.horizontal_scale = 0.1
    _.vertical_scale = 0.005
    _.border_size = 0
    _.terrain_length = 8.0
    _.terrain_width = 8.0
    _.num_rows = 10
    _.num_cols = 20
    _.x_offset = 0.0  # 缺失的属性
    _.teleport_robots = False  # Recovery任务不需要传送机器人

    _ = Cnfg.env
    _.num_envs = 200
    _.num_actions = 16
    _.episode_length_s = 15  # 与训练脚本保持一致
    _.num_privileged_obs = 2  # 简化的特权观测
    _.num_observations = 86  # Recovery专用观测维度
    _.num_scalar_observations = 86
    # 放置参数：控制 reset 时机器人与地面的初始间隙与抬升策略
    _.ground_place_epsilon = 0.01           # 轮底高于地面 epsilon（米）
    _.ground_place_lift_per_iter = 0.01     # 若检测到非允许接触，每次抬升高度（米）
    _.ground_place_max_iter = 3             # 抬升迭代最大次数

    _ = Cnfg.commands
    _.num_commands = 0  # Recovery任务不需要外部命令

    _ = Cnfg.domain_rand
    # 基本随机化开关（必须定义，否则基类会报错）
    _.randomize_base_mass = False
    _.randomize_com_displacement = False  
    _.randomize_friction = False
    _.randomize_restitution = False
    _.randomize_motor_strength = False
    _.randomize_motor_offset = False
    _.randomize_Kp_factor = False
    _.randomize_Kd_factor = False
    _.randomize_rigids_after_start = False
    _.randomize_gravity = False
    
    # Recovery特有的随机化开关
    _.randomize_initial_pose = True
    _.randomize_initial_joint_positions = True
    
    # 随机化范围（即使不启用也要定义）
    _.added_mass_range = [-1, 3]
    _.com_displacement_range = [-0.05, 0.05]
    _.friction_range = [0.3, 1.5]
    _.restitution_range = [0.0, 0.1]
    _.motor_strength_range = [0.9, 1.1]
    _.motor_offset_range = [0.0, 0.0]
    _.Kp_factor_range = [0.8, 1.3]
    _.Kd_factor_range = [0.5, 1.5]
    _.gravity_range = [-9.81, -9.81]  # 正常重力
    _.rand_interval = 10
    
    # 关闭外部推力扰动（Recovery任务不需要）
    _.push_robots = False
    _.push_interval_s = 999999  # 禁用推力
    _.max_push_vel_xy = 0.0
    
    # 实际的随机化由训练脚本的课程学习控制

print(">>> DEFINED config_go2w_recovery")
