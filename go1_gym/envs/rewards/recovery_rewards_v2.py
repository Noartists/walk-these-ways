import torch
import numpy as np
from isaacgym.torch_utils import *


class RecoveryRewardsV2:
    def __init__(self, env):
        self.env = env
        # 课程学习权重调度器
        self.curriculum_factor = 0.0  # 从0开始，逐步增加到1

    def load_env(self, env):
        self.env = env

    def update_curriculum(self, progress):
        """更新课程学习进度 progress: 0.0 -> 1.0"""
        self.curriculum_factor = min(1.0, progress)

    # ============ 论文式独立奖励函数 ============
    
    def _reward_orientation_error(self):
        """姿态误差奖励 - 核心奖励"""
        # 计算机体相对于竖直方向的误差
        # projected_gravity应该是[0, 0, -1]当机体完全竖直时
        target_up = torch.tensor([0., 0., -1.], device=self.env.device).repeat(self.env.num_envs, 1)
        orientation_error = torch.sum((self.env.projected_gravity - target_up) ** 2, dim=1)
        
        # 使用指数奖励，越接近竖直奖励越高
        reward = torch.exp(-2.0 * orientation_error)
        return reward

    def _reward_contact_impact(self):
        """接触冲击惩罚"""
        # 计算接触力的变化率（冲击）
        if hasattr(self.env, 'last_contact_forces'):
            contact_force_change = torch.norm(
                self.env.contact_forces[:, self.env.feet_indices, :] - 
                self.env.last_contact_forces[:, self.env.feet_indices, :], 
                dim=-1
            )
            # 对过大的冲击力进行惩罚
            impact_penalty = torch.sum(torch.clamp(contact_force_change - 50.0, min=0.0), dim=1)
            self.env.last_contact_forces = self.env.contact_forces.clone()
        else:
            impact_penalty = torch.zeros(self.env.num_envs, device=self.env.device)
            self.env.last_contact_forces = self.env.contact_forces.clone()
        
        return impact_penalty

    def _reward_joint_acceleration(self):
        """关节加速度惩罚"""
        if hasattr(self.env, 'last_dof_vel'):
            joint_acc = (self.env.dof_vel - self.env.last_dof_vel) / self.env.dt
            acc_penalty = torch.sum(joint_acc ** 2, dim=1)
        else:
            acc_penalty = torch.zeros(self.env.num_envs, device=self.env.device)
        
        # 应用课程学习：初期惩罚很轻，后期逐步加重
        return acc_penalty * self.curriculum_factor

    def _reward_torque_penalty(self):
        """力矩惩罚 - 应用课程学习"""
        torque_penalty = torch.sum(self.env.torques ** 2, dim=1)
        # 课程学习：初期很轻的力矩惩罚，避免"躺平"
        return torque_penalty * (0.1 + 0.9 * self.curriculum_factor)

    def _reward_action_smoothness(self):
        """动作平滑度 - 应用课程学习"""
        if hasattr(self.env, 'last_actions'):
            action_diff = torch.sum((self.env.actions - self.env.last_actions) ** 2, dim=1)
        else:
            action_diff = torch.zeros(self.env.num_envs, device=self.env.device)
        
        return action_diff * self.curriculum_factor

    def _reward_velocity_penalty(self):
        """速度惩罚 - 应用课程学习"""
        # 惩罚过大的基座速度
        lin_vel_penalty = torch.sum(self.env.base_lin_vel ** 2, dim=1)
        ang_vel_penalty = torch.sum(self.env.base_ang_vel ** 2, dim=1)
        
        total_vel_penalty = lin_vel_penalty + ang_vel_penalty
        return total_vel_penalty * (0.05 + 0.95 * self.curriculum_factor)

    def _reward_height_target(self):
        """高度目标奖励"""
        target_height = self.env.cfg.rewards.base_height_target
        height_error = torch.abs(self.env.base_pos[:, 2] - target_height)
        
        # 当机器狗接近目标高度时给予奖励
        height_reward = torch.exp(-3.0 * height_error)
        return height_reward

    def _reward_foot_contact_consistency(self):
        """脚部接触一致性奖励"""
        # 鼓励至少有一定数量的脚接触地面
        contact_forces = self.env.contact_forces[:, self.env.feet_indices, 2]
        num_contacts = torch.sum((contact_forces > 5.0).float(), dim=1)  # 接触力>5N才算接触
        
        # 至少要有2只脚接触地面比较好
        contact_bonus = torch.clamp(num_contacts - 1.0, min=0.0, max=3.0) / 3.0
        return contact_bonus

    def _reward_energy_efficiency(self):
        """能量效率奖励 - 应用课程学习"""
        # 计算功率 = 力矩 × 关节速度
        power = torch.abs(self.env.torques * self.env.dof_vel)
        energy_penalty = torch.sum(power, dim=1)
        
        return energy_penalty * (0.1 + 0.9 * self.curriculum_factor)

    def _reward_joint_position_regularization(self):
        """关节位置正则化"""
        # 轻微惩罚偏离默认关节位置太远
        joint_pos_error = torch.sum((self.env.dof_pos - self.env.default_dof_pos) ** 2, dim=1)
        return joint_pos_error * 0.1  # 很轻的权重

    def _reward_angular_momentum(self):
        """角动量惩罚 - 避免无用的旋转"""
        # 惩罚过大的角动量
        angular_momentum = torch.sum(self.env.base_ang_vel ** 2, dim=1)
        return angular_momentum * self.curriculum_factor

    def _reward_roll_control(self):
        """Roll角控制奖励 - 防止侧翻"""
        # projected_gravity[0] 对应roll，正常站立时应该接近0
        roll_error = torch.abs(self.env.projected_gravity[:, 0])
        # 使用指数奖励，roll越小奖励越高
        reward = torch.exp(-5.0 * roll_error)
        return reward
    
    def _reward_pitch_control(self):
        """Pitch角控制奖励 - 防止前后翻倒"""
        # projected_gravity[1] 对应pitch，正常站立时应该接近0
        pitch_error = torch.abs(self.env.projected_gravity[:, 1])
        # 使用指数奖励，pitch越小奖励越高
        reward = torch.exp(-5.0 * pitch_error)
        return reward

    def _reward_default_position_recovery(self):
        """默认位置恢复奖励 - 鼓励恢复到标准站立姿态"""
        # 检查关节位置是否接近默认位置
        joint_pos_error = torch.sum((self.env.dof_pos - self.env.default_dof_pos) ** 2, dim=1)
        
        # 检查机体高度是否合适
        target_height = self.env.cfg.rewards.base_height_target
        height_error = torch.abs(self.env.base_pos[:, 2] - target_height)
        
        # 检查姿态是否正确 (z轴向上)
        z_component = -self.env.projected_gravity[:, 2]  # 竖直时约为1
        
        # 检查速度是否稳定
        vel_magnitude = torch.sqrt(torch.sum(self.env.base_lin_vel ** 2, dim=1))
        ang_vel_magnitude = torch.sqrt(torch.sum(self.env.base_ang_vel ** 2, dim=1))
        
        # 综合评估：关节位置 + 高度 + 姿态 + 速度稳定性
        joint_reward = torch.exp(-2.0 * joint_pos_error)
        height_reward = torch.exp(-5.0 * height_error) 
        orientation_reward = torch.exp(-3.0 * (1.0 - z_component))
        velocity_reward = torch.exp(-1.0 * vel_magnitude) * torch.exp(-2.0 * ang_vel_magnitude)
        
        # 组合奖励：所有条件都满足时奖励最高
        combined_reward = joint_reward * height_reward * orientation_reward * velocity_reward
        
        return combined_reward

    # ============ 成功检测 ============
    
    def _reward_upright_bonus(self):
        """竖直奖励 - 当机器狗基本竖直时"""
        # 检查z轴是否基本向上
        z_component = -self.env.projected_gravity[:, 2]  # 重力z分量，竖直时约为1
        upright_threshold = 0.8  # cos(36°) ≈ 0.8
        
        upright_bonus = torch.where(z_component > upright_threshold, 
                                   z_component - upright_threshold, 
                                   torch.zeros_like(z_component))
        return upright_bonus * 2.0

    def _reward_stability_bonus(self):
        """稳定性奖励 - 当机器狗稳定时"""
        # 同时满足：高度合适、姿态正确、速度不大
        target_height = self.env.cfg.rewards.base_height_target
        height_ok = torch.abs(self.env.base_pos[:, 2] - target_height) < 0.1
        orientation_ok = -self.env.projected_gravity[:, 2] > 0.8  # 基本竖直
        velocity_ok = torch.sum(self.env.base_lin_vel ** 2, dim=1) < 0.5
        angular_vel_ok = torch.sum(self.env.base_ang_vel ** 2, dim=1) < 1.0
        
        all_stable = height_ok & orientation_ok & velocity_ok & angular_vel_ok
        return all_stable.float() * 5.0  # 大奖励

    # ============ 辅助函数 ============
    
    def get_curriculum_weights(self):
        """获取当前课程学习的权重"""
        return {
            'base_curriculum': self.curriculum_factor,
            'torque_weight': 0.1 + 0.9 * self.curriculum_factor,
            'velocity_weight': 0.05 + 0.95 * self.curriculum_factor,
            'smoothness_weight': self.curriculum_factor,
            'acceleration_weight': self.curriculum_factor,
            'energy_weight': 0.1 + 0.9 * self.curriculum_factor
        }