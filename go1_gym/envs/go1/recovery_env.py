from isaacgym import gymutil, gymapi, gymtorch
import torch
import numpy as np
from isaacgym.torch_utils import quat_from_euler_xyz

from go1_gym.envs.base.legged_robot import LeggedRobot
from go1_gym.envs.base.legged_robot_config import Cfg


class RecoveryEnv(LeggedRobot):
    def __init__(self, sim_device, headless, num_envs=None, prone=False, deploy=False,
                 cfg: Cfg = None, eval_cfg: Cfg = None, initial_dynamics_dict=None, physics_engine="SIM_PHYSX"):

        if num_envs is not None:
            cfg.env.num_envs = num_envs

        # 确保使用正确的设备
        self.sim_device = sim_device
        
        sim_params = gymapi.SimParams()
        gymutil.parse_sim_config(vars(cfg.sim), sim_params)
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless, eval_cfg, initial_dynamics_dict)
        
        # Initialize command_sums for compatibility (not used in recovery)
        self.command_sums = {}
        # Initialize custom_origins for compatibility
        self.custom_origins = False
        
        # Initialize noise settings for custom observation method
        self.add_noise = cfg.noise.add_noise
        self.noise_scale_vec = self._get_noise_scale_vec(cfg)
        
        # 定义站立姿态（目标姿态）用于奖励计算
        self.standing_dof_pos = self.default_dof_pos.clone()  # 以默认姿态为站立姿态
        
        # 环境课程学习进度（由训练脚本控制）
        self.env_curriculum_factor = 0.0
        
    def set_env_curriculum(self, progress):
        """设置环境课程学习进度（由训练脚本调用）"""
        self.env_curriculum_factor = min(1.0, max(0.0, progress))
        

    def reset_idx(self, env_ids):
        """重写reset_idx以实现recovery特有的初始化"""
        if len(env_ids) == 0:
            return

        # 先调用父类的reset
        super().reset_idx(env_ids)

        # Recovery特有的随机初始化  
        if self.cfg.domain_rand.randomize_initial_pose:
            self._randomize_initial_pose(env_ids)  # 设置基本坐姿
        
        if self.cfg.domain_rand.randomize_initial_joint_positions:
            self._randomize_initial_joint_positions(env_ids)  # 关节噪声产生多样性

        # 重新设置机器狗状态
        self._set_randomized_states(env_ids)
        
        # 环境初始化课程学习由训练脚本统一管理

    def _randomize_initial_pose(self, env_ids):
        """设置基本坐姿 - 姿态变化由关节噪声自然产生"""
        num_resets = len(env_ids)
        
        # 坐姿高度（基本坐姿）
        sitting_height = 0.12  # 提高坐姿高度至12cm，避免身体贴地
        self.root_states[env_ids, 2] = sitting_height
        
        # 基本坐姿：水平，无roll/pitch/yaw
        roll = torch.zeros(num_resets, device=self.device)
        pitch = torch.zeros(num_resets, device=self.device)  # 水平坐姿
        yaw = torch.zeros(num_resets, device=self.device)
        
        quat = quat_from_euler_xyz(roll, pitch, yaw)
        self.root_states[env_ids, 3:7] = quat
        
        # 初始速度清零（静止坐姿）
        self.root_states[env_ids, 7:10] = 0  # 线速度清零
        self.root_states[env_ids, 10:13] = 0  # 角速度清零

    def _randomize_initial_joint_positions(self, env_ids):
        """随机化初始关节位置 - 基于坐姿+课程学习噪声"""
        num_resets = len(env_ids)
        
        # 标准坐姿角度（16个关节）
        # 关节顺序：[0:髋, 1:大腿, 2:小腿, 3:轮子] × 4腿  
        # 0,4,8,12是髋关节；3,7,11,15是轮子
        
        # 创建坐姿角度模板
        sitting_angles = torch.zeros(self.num_dof, device=self.device)
        
        # 设置坐姿角度 - 按照你指定的角度
        # FL (前左): 0.46, 1.32, -2.72
        sitting_angles[0] = 0.46   # FL_hip
        sitting_angles[1] = 1.32   # FL_thigh  
        sitting_angles[2] = -2.72  # FL_calf
        # 轮子保持默认 sitting_angles[3] = 0
        
        # FR (前右): -0.46, 1.32, -2.72  
        sitting_angles[4] = -0.46  # FR_hip
        sitting_angles[5] = 1.32   # FR_thigh
        sitting_angles[6] = -2.72  # FR_calf
        # 轮子保持默认 sitting_angles[7] = 0
        
        # RL (后左): 0.46, 1.32, -2.72
        sitting_angles[8] = 0.46   # RL_hip
        sitting_angles[9] = 1.32   # RL_thigh
        sitting_angles[10] = -2.72 # RL_calf
        # 轮子保持默认 sitting_angles[11] = 0
        
        # RR (后右): -0.46, 1.32, -2.72
        sitting_angles[12] = -0.46 # RR_hip
        sitting_angles[13] = 1.32  # RR_thigh  
        sitting_angles[14] = -2.72 # RR_calf
        # 轮子保持默认 sitting_angles[15] = 0
        
        # 使用环境课程学习进度调整关节噪声
        progress = getattr(self, 'env_curriculum_factor', 0.0)
        
        if progress < 0.3:
            # 保守噪声
            hip_noise = 0.1    # ±0.1 rad (±6°)
            thigh_noise = 0.2  # ±0.2 rad (±11°)  
            calf_noise = 0.3   # ±0.3 rad (±17°)
        elif progress < 0.7:
            # 适中噪声
            hip_noise = 0.2    # ±0.2 rad (±11°)
            thigh_noise = 0.3  # ±0.3 rad (±17°)
            calf_noise = 0.5   # ±0.5 rad (±29°)
        else:
            # 大幅噪声
            hip_noise = 0.3    # ±0.3 rad (±17°)
            thigh_noise = 0.4  # ±0.4 rad (±23°)
            calf_noise = 0.6   # ±0.6 rad (±34°)
        
        # 为每个环境添加噪声
        joint_poses = sitting_angles.unsqueeze(0).repeat(num_resets, 1)
        
        for i in range(4):  # 4条腿
            base_idx = i * 4
            # 髋关节噪声
            joint_poses[:, base_idx] += (torch.rand(num_resets, device=self.device) - 0.5) * 2 * hip_noise
            # 大腿噪声
            joint_poses[:, base_idx+1] += (torch.rand(num_resets, device=self.device) - 0.5) * 2 * thigh_noise
            # 小腿噪声
            joint_poses[:, base_idx+2] += (torch.rand(num_resets, device=self.device) - 0.5) * 2 * calf_noise
            # 轮子关节保持不变
        
        # 设置关节位置
        self.dof_pos[env_ids] = joint_poses
        
        # 确保在关节限制范围内
        self.dof_pos[env_ids] = torch.clamp(
            self.dof_pos[env_ids], 
            self.dof_pos_limits[:, 0], 
            self.dof_pos_limits[:, 1]
        )
        
        # 关节速度清零
        self.dof_vel[env_ids] = 0.

    def _set_randomized_states(self, env_ids):
        """设置随机化后的状态"""
        # 设置机器人状态
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32)
        )
        
        # 设置关节状态  
        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32)
        )

    def step(self, actions):
        """重写step函数 - 处理16个关节目标角度动作"""
        # 动作处理：actions为16个关节的目标角度
        # 将动作解释为关节目标位置
        self.current_joint_targets = actions.clone()
        if hasattr(self, "last_actions"):
            self.last_last_actions = self.last_actions.clone()
        
        # 调用父类的step函数
        self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras = super().step(actions)

        # Recovery环境特有的信息
        self.foot_positions = self.rigid_body_state.view(self.num_envs, self.num_bodies, 13)[:, self.feet_indices, 0:3]
        
        # 检查是否成功恢复
        self._check_recovery_success()

        self.extras.update({
            "privileged_obs": self.privileged_obs_buf,
            "joint_pos": self.dof_pos.cpu().numpy(),
            "joint_vel": self.dof_vel.cpu().numpy(),
            "joint_pos_target": self.current_joint_targets.cpu().detach().numpy(),
            "joint_vel_target": torch.zeros(self.num_dof),
            "body_linear_vel": self.base_lin_vel.cpu().detach().numpy(),
            "body_angular_vel": self.base_ang_vel.cpu().detach().numpy(),
            "body_pos": self.root_states[:, 0:3].detach().cpu().numpy(),
            "body_orientation": self.root_states[:, 3:7].detach().cpu().numpy(),
            "contact_states": (self.contact_forces[:, self.feet_indices, 2] > 1.).detach().cpu().numpy().copy(),
            "foot_positions": (self.foot_positions).detach().cpu().numpy().copy(),
            "recovery_success": self.recovery_success.cpu().numpy(),
            "projected_gravity": self.projected_gravity.detach().cpu().numpy(),
            "torques": self.torques.detach().cpu().numpy(),
            "env_bins": torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # PPO训练器需要的信息
        })

        return self.obs_buf, self.rew_buf, self.reset_buf, self.extras

    def _prepare_reward_function(self):
        """简化奖励函数准备"""
        from go1_gym.envs.rewards.recovery_rewards_v2 import RecoveryRewardsV2
        self.reward_container = RecoveryRewardsV2(self)

        # Remove zero scales + multiply non-zero ones by dt  
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale == 0:
                self.reward_scales.pop(key)
            else:
                self.reward_scales[key] *= self.dt

        # prepare list of functions
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name == "termination":
                continue
            if not hasattr(self.reward_container, '_reward_' + name):
                print(f"Warning: {self.cfg.rewards.reward_container_name} class does not have method '_reward_{name}'")
                continue
            self.reward_functions.append(getattr(self.reward_container, '_reward_' + name))
            self.reward_names.append(name)

        # reward episode sums
        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                             for name in self.reward_names}
        self.episode_sums["total"] = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self.episode_sums_eval = {name: -1 * torch.ones(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                                  for name in self.reward_names}
        self.episode_sums_eval["total"] = -1 * torch.ones(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        
        # command sums - 基类需要这个用于统计
        self.command_sums = {
            name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            for name in list(self.reward_names) + ["lin_vel_raw", "ang_vel_raw", "lin_vel_residual", "ang_vel_residual", "ep_timesteps"]
        }


    def _check_recovery_success(self):
        """检查是否成功恢复 - 仅用于记录，不影响终止"""
        # 初始化成功标志
        if not hasattr(self, 'recovery_success'):
            self.recovery_success = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        
        target_height = self.cfg.rewards.base_height_target
        height_tolerance = 0.05
        orientation_tolerance = 0.2
        
        # 各种成功条件
        height_ok = torch.abs(self.base_pos[:, 2] - target_height) < height_tolerance
        roll_ok = torch.abs(self.projected_gravity[:, 0]) < orientation_tolerance
        pitch_ok = torch.abs(self.projected_gravity[:, 1]) < orientation_tolerance
        angular_vel_ok = torch.sum(torch.square(self.base_ang_vel), dim=1) < 0.5
        
        contact_forces = self.contact_forces[:, self.feet_indices, 2]
        num_contacts = torch.sum((contact_forces > 1.0).float(), dim=1)
        contact_ok = num_contacts >= 3.0
        
        # 更新成功状态（仅用于统计）
        self.recovery_success = height_ok & roll_ok & pitch_ok & angular_vel_ok & contact_ok

    def _check_termination(self):
        """重写终止检查 - 仅时间限制，无其他约束"""
        # 论文方式：只有时间限制，没有其他人工约束
        # 这强迫策略自己找到办法翻正，而不是依赖提前终止
        
        # 只有episode时间限制
        self.reset_buf = self.episode_length_buf > self.max_episode_length
        
        # 移除所有其他终止条件（高度、姿态、碰撞等）
        # 让智能体必须学会recovery而不是"躺平"等待重置

    def reset(self):
        """重置环境"""
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        obs, _, _, _ = self.step(torch.zeros(self.num_envs, self.num_actions, device=self.device, requires_grad=False))
        return obs, self.privileged_obs_buf

    def compute_observations(self):
        """Recovery专用的86维观察空间设计
        观测组成: projected_gravity(3) + base_ang_vel(3) + dof_pos(16) + dof_vel(16) + actions(16) + last_actions(16) + last_last_actions(16) = 86维
        """
        # 构建Recovery专用观测
        self.obs_buf = torch.cat((
            self.projected_gravity,                                    # 3维：重力向量
            self.base_ang_vel * self.obs_scales.ang_vel,              # 3维：机体角速度  
            (self.dof_pos[:, :self.num_actuated_dof] - 
             self.default_dof_pos[:, :self.num_actuated_dof]) * self.obs_scales.dof_pos,  # 16维：关节位置
            self.dof_vel[:, :self.num_actuated_dof] * self.obs_scales.dof_vel,            # 16维：关节速度
            self.actions,                                              # 16维：当前动作
            self.last_actions,                                         # 16维：上一时刻动作
            self.last_last_actions                                     # 16维：上上时刻动作
        ), dim=-1)
        
        # 添加噪声（如果启用）
        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec
        
        # 验证维度
        assert self.obs_buf.shape[1] == 86, f"Recovery观测维度错误: {self.obs_buf.shape[1]}, 期望86维"
    
    def _get_noise_scale_vec(self, cfg):
        """重写噪声向量构建，匹配Recovery的86维观测"""
        # Recovery观测噪声尺度: projected_gravity(3) + base_ang_vel(3) + dof_pos(16) + dof_vel(16) + actions(16) + last_actions(16) + last_last_actions(16)
        noise_vec = torch.cat((
            torch.zeros(3),                                      # projected_gravity 不加噪声
            torch.ones(3) * cfg.noise.noise_level * cfg.noise_scales.ang_vel,  # base_ang_vel 噪声
            torch.ones(self.num_actuated_dof) * cfg.noise.noise_level * cfg.noise_scales.dof_pos,  # dof_pos 噪声
            torch.ones(self.num_actuated_dof) * cfg.noise.noise_level * cfg.noise_scales.dof_vel,  # dof_vel 噪声  
            torch.zeros(self.num_actions),                       # actions 不加噪声
            torch.zeros(self.num_actions),                       # last_actions 不加噪声
            torch.zeros(self.num_actions)                        # last_last_actions 不加噪声
        ), dim=0).to(self.device)  # 确保在正确的设备上
        
        return noise_vec

    def compute_reward(self):
        """重写奖励计算，使用recovery专用奖励V2"""
        # reward_container已在_prepare_reward_function中创建，无需重复创建
        
        self.rew_buf[:] = 0.
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        elif self.cfg.rewards.only_positive_rewards_ji22_style:
            self.rew_buf[:] = self.rew_buf[:] - self.cfg.rewards.sigma_rew_neg * torch.sum(torch.square(self.last_actions), dim=1)

        # 关键：更新总奖励统计 - 之前缺少了这一行！
        self.episode_sums["total"] += self.rew_buf

        # Clip reward if necessary
        if self.cfg.rewards.max_reward is not None:
            self.rew_buf = torch.clamp(self.rew_buf, max=self.cfg.rewards.max_reward)

    def update_reward_scales(self, new_scales):
        """更新指定的奖励权重 - 支持课程学习"""
        need_rebuild = False
        for name, scale in new_scales.items():
            if name in self.reward_scales:
                # 更新已存在的奖励项
                self.reward_scales[name] = scale * self.dt
            else:
                # 重新添加之前被删除的奖励项（因权重为0被删除）
                if hasattr(self.reward_container, '_reward_' + name):
                    self.reward_scales[name] = scale * self.dt
                    need_rebuild = True
        
        # 如果添加了新的奖励项，需要重建函数列表和统计字典
        if need_rebuild:
            for name, scale in new_scales.items():
                if name not in self.reward_names and hasattr(self.reward_container, '_reward_' + name):
                    self.reward_functions.append(getattr(self.reward_container, '_reward_' + name))
                    self.reward_names.append(name)
                    self.episode_sums[name] = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)

    def _compute_torques(self, actions):
        """Recovery任务：让轮子自由转动，不锁定位置"""
        # 调用父类方法，但可能需要调整轮子控制策略
        torques = super()._compute_torques(actions)
        
        # 减小轮子关节的扭矩，让它们更容易转动（避免被"粘住"）
        wheel_indices = [3, 7, 11, 15]  # FL_foot, FR_foot, RL_foot, RR_foot
        torques[:, wheel_indices] *= 0.1  # 大幅减小轮子扭矩
        
        return torques

    def _get_env_origins(self, env_ids, cfg):
        """重写环境原点设置，确保tensor在正确设备上"""
        num_envs = len(env_ids)
        num_cols = int(np.sqrt(num_envs))
        num_rows = int(np.ceil(num_envs / num_cols))
        spacing = cfg.terrain.terrain_width
        
        # 确保tensor在正确设备上
        xx, yy = torch.meshgrid(torch.arange(num_rows, device=self.device), 
                               torch.arange(num_cols, device=self.device), 
                               indexing='ij')
        
        self.env_origins[env_ids, 0] = spacing * xx.flatten()[:len(env_ids)]
        self.env_origins[env_ids, 1] = spacing * yy.flatten()[:len(env_ids)]  
        self.env_origins[env_ids, 2] = 0.0  # 平地上，z=0
