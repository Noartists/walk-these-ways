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
        
        # 定义站立姿态（目标姿态）用于奖励计算 - 独立于default_dof_pos
        standing_angles = torch.zeros(self.num_dof, device=self.device)
        # 站立角度设置
        standing_angles[0] = 0.0    # FL_hip
        standing_angles[1] = 0.67   # FL_thigh
        standing_angles[2] = -1.3   # FL_calf
        standing_angles[3] = 0.0    # FL_foot
        
        standing_angles[4] = 0.0    # FR_hip
        standing_angles[5] = 0.67   # FR_thigh
        standing_angles[6] = -1.3   # FR_calf
        standing_angles[7] = 0.0    # FR_foot
        
        standing_angles[8] = 0.0    # RL_hip
        standing_angles[9] = 0.67   # RL_thigh
        standing_angles[10] = -1.3  # RL_calf
        standing_angles[11] = 0.0   # RL_foot
        
        standing_angles[12] = 0.0   # RR_hip
        standing_angles[13] = 0.67  # RR_thigh
        standing_angles[14] = -1.3  # RR_calf
        standing_angles[15] = 0.0   # RR_foot
        
        # 扩展为适合所有环境的2维tensor
        self.standing_dof_pos = standing_angles.unsqueeze(0).repeat(self.num_envs, 1)
        
        # 环境课程学习进度（由训练脚本控制）
        self.env_curriculum_factor = 0.0
        
        # 仅对轮子关节关闭位置控制（只保留阻尼），其余沿用基类PD/执行器逻辑
        # 依赖基类在 _create_envs 中收集的 self.wheel_indices
        if hasattr(self, 'wheel_indices') and self.wheel_indices.numel() > 0:
            # Kp_factors 设为 0 以禁用 P 项，保持 D 阻尼
            self.Kp_factors[:, self.wheel_indices] = 0.0
        
    def set_env_curriculum(self, progress):
        """设置环境课程学习进度（由训练脚本调用）"""
        self.env_curriculum_factor = min(1.0, max(0.0, progress))
        

    def reset_idx(self, env_ids):
        """在保留基类重置流程的基础上，叠加 Recovery 的自定义初始化。"""
        if len(env_ids) == 0:
            return

        # 先执行基类完整重置（命令采样、属性随机化、_reset_dofs/_reset_root_states、缓冲区/lag清理、extras统计等）
        super().reset_idx(env_ids)

        # 再叠加 Recovery 特有初始化：坐姿、姿态、速度清零与合适高度
        # 1) 坐姿关节
        if self.cfg.domain_rand.randomize_initial_joint_positions:
            self._randomize_initial_joint_positions(env_ids)

        # 2) 姿态/速度清零
        if self.cfg.domain_rand.randomize_initial_pose:
            self._randomize_initial_pose(env_ids)

        # 3) 设置合理高度与位置（基于 env_origins）
        self.root_states[env_ids, :3] = self.env_origins[env_ids]
        self.root_states[env_ids, 2] = 0.15
        self.root_states[env_ids, 7:13] = 0.0
        self.dof_vel[env_ids] = 0.0

        # 4) 写回仿真器
        self._set_randomized_states(env_ids)

    def _randomize_initial_pose(self, env_ids):
        """设置基本坐姿 - 通过稳定后获取真实高度"""
        num_resets = len(env_ids)
        
        # 基本坐姿：水平，无roll/pitch/yaw
        roll = torch.zeros(num_resets, device=self.device)
        pitch = torch.zeros(num_resets, device=self.device)  # 水平坐姿
        yaw = torch.zeros(num_resets, device=self.device)
        
        quat = quat_from_euler_xyz(roll, pitch, yaw)
        self.root_states[env_ids, 3:7] = quat
        
        # 初始速度清零（静止坐姿）
        self.root_states[env_ids, 7:10] = 0  # 线速度清零
        self.root_states[env_ids, 10:13] = 0  # 角速度清零

    def _calculate_sitting_height_from_joints(self, env_ids):
        """从每个环境的实际关节角度计算对应的基体高度"""
        # Go2w腿部尺寸（估算）
        thigh_length = 0.213  # 大腿长度
        calf_length = 0.213   # 小腿长度  
        base_to_hip = 0.08    # 躯体中心到髋关节距离
        
        # 获取当前关节角度（以FL腿为代表计算高度）
        thigh_angles = self.dof_pos[env_ids, 1]  # FL_thigh角度
        calf_angles = self.dof_pos[env_ids, 2]   # FL_calf角度
        
        # 计算每个环境的坐姿高度
        thigh_z = -thigh_length * torch.sin(thigh_angles)
        calf_relative_angles = thigh_angles + calf_angles
        calf_z = thigh_z - calf_length * torch.sin(calf_relative_angles)
        
        # 基体高度 = 髋关节到基体距离 + 髋关节到地面距离
        sitting_heights = base_to_hip + torch.abs(calf_z)
        
        return sitting_heights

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
        sitting_angles[0] = 0.3   # FL_hip
        sitting_angles[1] = 1.32   # FL_thigh  
        sitting_angles[2] = -2.72  # FL_calf
        # 轮子保持默认 sitting_angles[3] = 0
        
        # FR (前右): -0.46, 1.32, -2.72  
        sitting_angles[4] = -0.3  # FR_hip
        sitting_angles[5] = 1.32   # FR_thigh
        sitting_angles[6] = -2.72  # FR_calf
        # 轮子保持默认 sitting_angles[7] = 0
        
        # RL (后左): 0.46, 1.32, -2.72
        sitting_angles[8] = 0.3   # RL_hip
        sitting_angles[9] = 1.32   # RL_thigh
        sitting_angles[10] = -2.72 # RL_calf
        # 轮子保持默认 sitting_angles[11] = 0
        
        # RR (后右): -0.46, 1.32, -2.72
        sitting_angles[12] = -0.3 # RR_hip
        sitting_angles[13] = 1.32  # RR_thigh  
        sitting_angles[14] = -2.72 # RR_calf
        # 轮子保持默认 sitting_angles[15] = 0
        
        # 为每个环境设置基本坐姿（先不加噪声，测试基本姿态）
        joint_poses = sitting_angles.unsqueeze(0).repeat(num_resets, 1)
        
        # 临时关闭噪声来测试基本坐姿
        add_noise = True  # 改为 True 来启用噪声
        
        if add_noise:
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
        """Recovery专用奖励函数准备"""
        from go1_gym.envs.rewards.recovery_rewards_v2 import RecoveryRewardsV2
        self.reward_container = RecoveryRewardsV2(self)

        # 清除所有基类奖励，只保留Recovery需要的
        recovery_rewards = {
            'orientation': self.cfg.reward_scales.orientation if hasattr(self.cfg.reward_scales, 'orientation') else 0,
            'height': self.cfg.reward_scales.height if hasattr(self.cfg.reward_scales, 'height') else 0,
            'posture': self.cfg.reward_scales.posture if hasattr(self.cfg.reward_scales, 'posture') else 0,
            'time_penalty': self.cfg.reward_scales.time_penalty if hasattr(self.cfg.reward_scales, 'time_penalty') else 0,
            'nonfoot_impact': self.cfg.reward_scales.nonfoot_impact if hasattr(self.cfg.reward_scales, 'nonfoot_impact') else 0,
            'smoothness': self.cfg.reward_scales.smoothness if hasattr(self.cfg.reward_scales, 'smoothness') else 0,
            'joint_acc': self.cfg.reward_scales.joint_acc if hasattr(self.cfg.reward_scales, 'joint_acc') else 0,
            'power': self.cfg.reward_scales.power if hasattr(self.cfg.reward_scales, 'power') else 0,
            'angvel': self.cfg.reward_scales.angvel if hasattr(self.cfg.reward_scales, 'angvel') else 0,
            'success_bonus': self.cfg.reward_scales.success_bonus if hasattr(self.cfg.reward_scales, 'success_bonus') else 0,
        }
        
        # 重置reward_scales为Recovery专用
        self.reward_scales = {}
        for key, scale in recovery_rewards.items():
            if scale != 0:
                self.reward_scales[key] = scale * self.dt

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
        """Recovery 任务采用定制的扭矩计算（腿：位置式PD + 动作增量；轮：仅阻尼）。
        与基类不同点：
        - 直接基于 dof_err = default_dof_pos - dof_pos，将轮子位置误差清零（仅阻尼）。
        - 支持 action_scale 为标量或向量。
        - 按 control_type 支持 P/V/T 三种模式。
        """
        # 按你的实现：先对动作进行强度缩放（使用 per-dof 的 motor_strengths 更合理）
        actions = actions

        # 允许 action_scale 为 list/tuple/tensor
        if isinstance(self.cfg.control.action_scale, (tuple, list)):
            action_scale = torch.tensor(self.cfg.control.action_scale, device=self.device, dtype=actions.dtype)
        else:
            action_scale = self.cfg.control.action_scale

        actions_scaled = actions * action_scale

        # 位置误差：腿跟踪 default_dof_pos，轮子误差清零（只保留阻尼）
        dof_err = self.default_dof_pos - self.dof_pos
        if hasattr(self, 'wheel_indices') and self.wheel_indices.numel() > 0:
            dof_err[:, self.wheel_indices] = 0.0

        control_type = self.cfg.control.control_type
        if control_type == "P":
            torques = self.p_gains * (actions_scaled + dof_err) - self.d_gains * self.dof_vel
        elif control_type == "V":
            # 速度环：动作当作速度参考，D 项为速度误差，附加一个加速度项（与原实现一致）
            torques = self.p_gains * (actions_scaled - self.dof_vel) \
                    - self.d_gains * (self.dof_vel - self.last_dof_vel) / self.sim_params.dt
        elif control_type == "T":
            torques = actions_scaled
        else:
            raise NameError(f"Unknown controller type: {control_type}")

        # 应用电机强度缩放与力矩限制（保持与基类一致的安全性）
        torques = torques * self.motor_strengths
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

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
