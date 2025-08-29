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

    def _dot_thr(self):
        # 0.82 → 0.95
        f = self.curriculum_factor
        return 0.82 + (0.95 - 0.82) * f

    def _beta_h(self):
        # 0.80 → 1.00 （乘以 h_thr 使用）
        f = self.curriculum_factor
        return 0.80 + (1.00 - 0.80) * f

    def _posture_thr(self):
        # 0.60 → 0.30 （L2 距离阈值）
        f = self.curriculum_factor
        return 0.60 + (0.30 - 0.60) * f
    # ============ 论文版奖励函数 ============
    
    def _reward_orientation(self):
        """姿态奖励 - 鼓励竖直方向"""
        # projected_gravity[:, 2] 越接近-1越好（正常站立）
        reward = -self.env.projected_gravity[:, 2]  # 转换为正奖励
        return reward

    def _reward_height(self):
        """高度奖励 - 鼓励达到目标高度"""
        h_thr = self.env.cfg.rewards.base_height_target
        base_height = self.env.base_pos[:, 2]
        # 返回高度差作为原始度量
        return base_height - h_thr

    def _reward_posture(self):
        """姿态奖励 - 鼓励接近目标关节角度（站立姿态）"""
        # 使用站立姿态作为目标，不是默认坐姿
        if hasattr(self.env, 'standing_dof_pos'):
            target_pos = self.env.standing_dof_pos
        else:
            target_pos = self.env.default_dof_pos  # fallback
        diff = self.env.dof_pos[:, :self.env.num_actuated_dof] - target_pos[:, :self.env.num_actuated_dof]
        d = torch.norm(diff, dim=-1)
        # 返回exp(-d)作为原始度量，权重在训练中设置
        return torch.exp(-d)

    def _reward_time_penalty(self):
        """时间惩罚 - 鼓励快速完成任务"""
        return torch.ones(self.env.num_envs, device=self.env.device) * (-1.0)

    def _reward_nonfoot_impact(self):
        """非足部碰撞惩罚"""
        # 计算非足部的接触力
        non_feet_contact_forces = torch.zeros(self.env.num_envs, device=self.env.device)
        
        # 遍历所有接触点，排除足部
        if hasattr(self.env, 'body_names'):
            for i, body_name in enumerate(self.env.body_names):
                name = body_name.lower()
                if ('foot' not in name) and ('toe' not in name) and ('wheel' not in name) and ('hub' not in name):
                    if i < self.env.contact_forces.shape[1]:
                        body_force = torch.norm(self.env.contact_forces[:, i, :], dim=-1)
                        non_feet_contact_forces += body_force
        
        return -non_feet_contact_forces

    def _reward_smoothness(self):
        """动作平滑度奖励 - 只在接近成功时优化"""
        if hasattr(self.env, 'last_actions'):
            diff = torch.norm(self.env.actions - self.env.last_actions, dim=-1)
            return -diff * self.get_near_success()
        else:
            return torch.zeros(self.env.num_envs, device=self.env.device)

    def _reward_joint_acc(self):
        """关节加速度惩罚 - 只在接近成功时优化"""
        if hasattr(self.env, 'last_dof_vel'):
            joint_acc = (self.env.dof_vel - self.env.last_dof_vel) / self.env.dt
            acc_penalty = torch.mean(joint_acc ** 2, dim=-1)  # 使用mean而不是sum，避免过大
            return -acc_penalty * self.get_near_success()
        else:
            return torch.zeros(self.env.num_envs, device=self.env.device)

    def _reward_power(self):
        """功率惩罚 - 只在接近成功时优化"""
        power = torch.mean(torch.clamp(self.env.torques * self.env.dof_vel, min=0.), dim=-1)  # 使用mean避免过大
        return -power * self.get_near_success()

    def _reward_angvel(self):
        """角速度惩罚 - 只在接近成功时优化"""
        ang_vel_penalty = torch.norm(self.env.base_ang_vel, dim=-1)
        return -ang_vel_penalty * self.get_near_success()

    def _reward_success_bonus(self):
        """成功奖励"""
        success_mask = self.get_success_mask()
        return success_mask.float()

    # ============ 辅助函数 ============
    
    def get_near_success(self):
        """计算near_success条件 - 论文的核心创新"""
        dot = -self.env.projected_gravity[:, 2]  # 转换为正值，竖直时约为1
        base_height = self.env.base_pos[:, 2]
        h_thr = self.env.cfg.rewards.base_height_target
        
        # 计算关节姿态距离
        if hasattr(self.env, 'standing_dof_pos'):
            target_pos = self.env.standing_dof_pos
        else:
            target_pos = self.env.default_dof_pos  # fallback
        posture_diff = torch.norm(self.env.dof_pos[:, :self.env.num_actuated_dof] - 
                                target_pos[:, :self.env.num_actuated_dof], dim=-1)
        
        # 近似成功的条件
        near_success = ((dot > self._dot_thr()) &
                        (base_height > self._beta_h() * h_thr) &
                        (posture_diff < self._posture_thr())).float()
        
        return near_success
        
    def get_success_mask(self):
        """计算成功条件"""
        # 更严格的成功条件
        dot = -self.env.projected_gravity[:, 2]
        base_height = self.env.base_pos[:, 2]
        h_thr = self.env.cfg.rewards.base_height_target
        
        if hasattr(self.env, 'standing_dof_pos'):
            target_pos = self.env.standing_dof_pos
        else:
            target_pos = self.env.default_dof_pos
        posture_diff = torch.norm(self.env.dof_pos[:, :self.env.num_actuated_dof] - 
                                target_pos[:, :self.env.num_actuated_dof], dim=-1)
        
        # 成功条件
        dot_thr_succ      = min(0.99, self._dot_thr() + 0.04)     # 例如: 0.86→0.99
        posture_thr_succ  = max(0.20, self._posture_thr() - 0.10) # 例如: 0.50→0.20
        beta_h_succ       = max(1.00, self._beta_h())             # 高度至少到目标
        success = ((dot > dot_thr_succ) &
                   (base_height > beta_h_succ * h_thr) &
                   (posture_diff < posture_thr_succ))
        return success

        
    def get_curriculum_weights(self):
        """获取当前课程学习的权重"""
        return {
            'base_curriculum': self.curriculum_factor,
        }