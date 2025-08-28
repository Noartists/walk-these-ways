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

    def reset_idx(self, env_ids):
        """重写reset_idx以实现recovery特有的初始化"""
        if len(env_ids) == 0:
            return

        # 先调用父类的reset
        super().reset_idx(env_ids)

        # Recovery特有的随机初始化
        if self.cfg.domain_rand.randomize_initial_pose:
            self._randomize_initial_pose(env_ids)
        
        if self.cfg.domain_rand.randomize_initial_joint_positions:
            self._randomize_initial_joint_positions(env_ids)

        # 重新设置机器狗状态
        self._set_randomized_states(env_ids)

    def _randomize_initial_pose(self, env_ids):
        """随机化初始姿态 - 论文方式：0.5m高度掉落"""
        num_resets = len(env_ids)
        
        # 固定高度0.5m，让机器狗从空中掉落
        drop_height = 0.5
        self.root_states[env_ids, 2] = drop_height
        
        # 随机初始姿态 (完全随机的roll, pitch, yaw)
        roll = torch.rand(num_resets, device=self.device) * 2 * np.pi - np.pi  # [-π, π]
        pitch = torch.rand(num_resets, device=self.device) * 2 * np.pi - np.pi  # [-π, π] 
        yaw = torch.rand(num_resets, device=self.device) * 2 * np.pi - np.pi  # [-π, π]
        
        quat = quat_from_euler_xyz(roll, pitch, yaw)
        self.root_states[env_ids, 3:7] = quat
        
        # 初始时有少量随机速度（模拟掉落）
        self.root_states[env_ids, 7:10] = 0  # 线速度清零
        self.root_states[env_ids, 10:13] = (torch.rand(num_resets, 3, device=self.device) - 0.5) * 0.2  # 小幅随机角速度

    def _randomize_initial_joint_positions(self, env_ids):
        """随机化初始关节位置"""
        num_resets = len(env_ids)
        noise_range = self.cfg.domain_rand.initial_joint_noise_range
        
        
        # 为每个关节添加噪声
        joint_noise = torch.rand(num_resets, self.num_dof, device=self.device) * \
                     (noise_range[1] - noise_range[0]) + noise_range[0]
        
        # 添加到默认关节位置
        self.dof_pos[env_ids] = self.default_dof_pos + joint_noise
        
        # 确保在关节限制范围内
        self.dof_pos[env_ids] = torch.clamp(
            self.dof_pos[env_ids], 
            self.dof_pos_limits[:, 0], 
            self.dof_pos_limits[:, 1]
        )
        
        # 按照原工程的写法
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
        """重写奖励函数准备，只支持RecoveryRewardsV2"""
        # Import our custom recovery rewards only
        from go1_gym.envs.rewards.recovery_rewards_v2 import RecoveryRewardsV2
        
        # Only use recovery reward container
        reward_containers = {
            "RecoveryRewardsV2": RecoveryRewardsV2
        }
        self.reward_container = reward_containers[self.cfg.rewards.reward_container_name](self)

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

    def _get_env_origins(self, env_ids, cfg):
        """重写环境原点设置方法，修复设备不匹配问题"""
        # 如果有地形配置，使用地形原点
        if hasattr(cfg.terrain, "terrain_origins") and cfg.terrain.terrain_origins is not None:
            cfg.terrain.terrain_origins = torch.from_numpy(cfg.terrain.env_origins).to(self.device).to(torch.float)
            self.env_origins[env_ids] = cfg.terrain.terrain_origins[
                torch.randint(0, cfg.terrain.terrain_origins.shape[0], (len(env_ids),), device=self.device)]
        else:
            # 默认平地网格布局 - 修复设备不匹配问题
            num_cols = int(np.floor(np.sqrt(len(env_ids))))
            num_rows = int(np.ceil(len(env_ids) / num_cols))
            # 确保meshgrid创建的张量在正确的设备上
            xx, yy = torch.meshgrid(
                torch.arange(num_rows, device=self.device), 
                torch.arange(num_cols, device=self.device)
            )
            spacing = cfg.env.env_spacing
            self.env_origins[env_ids, 0] = spacing * xx.flatten()[:len(env_ids)]
            self.env_origins[env_ids, 1] = spacing * yy.flatten()[:len(env_ids)]
            self.env_origins[env_ids, 2] = 0.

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
        """重写奖励计算，使用recovery专用奖励V2和课程学习"""
        from go1_gym.envs.rewards.recovery_rewards_v2 import RecoveryRewardsV2
        
        if not hasattr(self, 'recovery_rewards'):
            self.recovery_rewards = RecoveryRewardsV2(self)
        
        # 更新课程学习进度
        if hasattr(self, 'common_step_counter'):
            # 假设训练50000步完全展开课程
            progress = min(1.0, self.common_step_counter / 50000.0)
            self.recovery_rewards.update_curriculum(progress)
        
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
        
