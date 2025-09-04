import torch
import numpy as np
from isaacgym.torch_utils import *


class RecoveryRewardsV2:
    def __init__(self, env):
        self.env = env

    # def debug_rewards(self, tag="train"):
    #     import torch
    #     with torch.no_grad():
    #         # 原始量（看量级）
    #         if hasattr(self.env, "last_actions"):
    #             diff = (self.env.actions - self.env.last_actions).norm(dim=-1).mean().item()
    #         else:
    #             diff = float("nan")
    #         if hasattr(self.env, "last_dof_vel"):
    #             acc = (self.env.dof_vel - self.env.last_dof_vel) / self.env.dt
    #             acc_norm = acc.norm(dim=-1).mean().item()
    #         else:
    #             acc_norm = float("nan")
    #         pos_power = torch.clamp(self.env.torques * self.env.dof_vel, min=0.).mean(dim=-1).mean().item()
    #         ang_norm  = self.env.base_ang_vel.norm(dim=-1).mean().item()

    #         # 奖励均值（看是不是被压到 ≈0）
    #         rs = {
    #             "smoothness": self._reward_smoothness().mean().item(),
    #             "joint_acc":  self._reward_joint_acc().mean().item(),
    #             "power":      self._reward_power().mean().item(),
    #             "angvel":     self._reward_angvel().mean().item(),
    #         }
    #         print(f"[DBG {tag}] "
    #               f"diff={diff:.3f} acc={acc_norm:.3f} power={pos_power:.3f} ang={ang_norm:.3f} | "
    #               f"r_s={rs['smoothness']:.5f} r_a={rs['joint_acc']:.5f} r_p={rs['power']:.5f} r_w={rs['angvel']:.5f}")

    def load_env(self, env):
        self.env = env

    def _dot_thr(self):
        # Fixed threshold for dot product (竖直度)
        return 0.90

    def _beta_h(self):
        # Fixed threshold for height multiplier
        return 0.90

    def _posture_thr(self):
        # Fixed threshold for posture L2 distance
        return 0.40
    # ============ 论文版奖励函数 ============
    
    def _reward_orientation(self):
        """姿态奖励 - 鼓励竖直方向"""
        # projected_gravity[:, 2] 越接近-1越好（正常站立）
        reward = -self.env.projected_gravity[:, 2]  # 转换为正奖励
        return reward

    def _reward_height(self):
        """高度惩罚 - 离目标高度越远惩罚越大"""
        h_thr = self.env.cfg.rewards.base_height_target
        base_height = self.env.base_pos[:, 2]
        height_diff = torch.abs(base_height - h_thr)
        return torch.exp(-height_diff)

    def _reward_posture(self):
        """姿态奖励（腿部关节）- 鼓励髋/大腿/小腿接近站立姿态

        说明：轮关节在控制层为阻尼控制，不跟踪位置；将其排除出姿态距离，避免不可控轮姿态误差稀释梯度。
        """
        # 目标姿态：优先使用 standing_dof_pos
        target_pos = self.env.standing_dof_pos

        # 仅使用前 num_actuated_dof（策略作用的通道）
        cur = self.env.dof_pos[:, :self.env.num_actuated_dof]
        tgt = target_pos[:, :self.env.num_actuated_dof]

        # 排除轮关节索引（若存在）
        if hasattr(self.env, 'wheel_indices') and self.env.wheel_indices is not None and self.env.wheel_indices.numel() > 0:
            mask = torch.ones(self.env.num_actuated_dof, dtype=torch.bool, device=self.env.device)
            wheel_idx = self.env.wheel_indices
            # 只屏蔽处于前 num_actuated_dof 范围内的轮关节
            wheel_idx = wheel_idx[wheel_idx < self.env.num_actuated_dof]
            if wheel_idx.numel() > 0:
                mask[wheel_idx] = False
            diff_leg = (cur - tgt)[:, mask]
        else:
            diff_leg = (cur - tgt)

        d = torch.norm(diff_leg, dim=-1)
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
        """动作平滑度奖励 - 通过课程学习权重控制"""
        if hasattr(self.env, 'last_actions'):
            diff = torch.norm(self.env.actions - self.env.last_actions, dim=-1)
            return torch.exp(-diff)
        else:
            return torch.ones(self.env.num_envs, device=self.env.device)

    def _reward_joint_acc(self):
        """关节加速度惩罚 - 通过课程学习权重控制"""
        if hasattr(self.env, 'last_dof_vel'):
            joint_acc = (self.env.dof_vel - self.env.last_dof_vel) / self.env.dt

            # 仅对腿部关节计算（排除轮关节），并限制在可控 DOF 范围内
            acc_use = joint_acc[:, :self.env.num_actuated_dof]
            if hasattr(self.env, 'wheel_indices') and self.env.wheel_indices is not None and self.env.wheel_indices.numel() > 0:
                mask = torch.ones(self.env.num_actuated_dof, dtype=torch.bool, device=self.env.device)
                wheel_idx = self.env.wheel_indices
                wheel_idx = wheel_idx[wheel_idx < self.env.num_actuated_dof]
                if wheel_idx.numel() > 0:
                    mask[wheel_idx] = False
                acc_use = acc_use[:, mask]

            acc_penalty = torch.mean(acc_use ** 2, dim=-1)  # 使用mean而不是sum，避免过大
            # 注意：此处返回 e^{+acc_penalty}，惩罚由外部负权重实现
            return torch.exp(-acc_penalty)
        else:
            return torch.ones(self.env.num_envs, device=self.env.device)

    def _reward_power(self):
        """功率惩罚 - 通过课程学习权重控制"""
        power = torch.mean(torch.clamp(self.env.torques * self.env.dof_vel, min=0.), dim=-1)  # 使用mean避免过大
        return torch.exp(-power)

    def _reward_angvel(self):
        """角速度惩罚 - 通过课程学习权重控制"""
        ang_vel_penalty = torch.norm(self.env.base_ang_vel, dim=-1)
        return torch.exp(-ang_vel_penalty)

    def _reward_success_bonus(self):
        """成功奖励"""
        success_mask = self.get_success_mask()
        return success_mask.float()

    # ---------- 轮子相关奖励（鼓励停轮、减少滑移） ----------
    def _reward_wheel_speed_still(self):
        """在轮子接触地面时，鼓励轮关节角速度接近 0（仅在接触帧计分）"""
        if not hasattr(self.env, 'wheel_indices') or self.env.wheel_indices.numel() == 0:
            return torch.ones(self.env.num_envs, device=self.env.device)

        # 轮子角速度 [N, 4]
        wheel_vel = self.env.dof_vel[:, self.env.wheel_indices]

        # 接触门控 [N, 4]
        cf = self.env.contact_forces[:, self.env.feet_indices, 2]
        contact_mask = (cf > 1.0).float()

        # 仅在接触时度量角速度，避免空中也被惩罚
        denom = torch.clamp(contact_mask.sum(dim=1, keepdim=True), min=1.0)
        vel2_contact_mean = (contact_mask * (wheel_vel ** 2)).sum(dim=1, keepdim=True) / denom

        alpha = 1.0  # 可调：0.5~2
        r = torch.exp(-alpha * vel2_contact_mean.squeeze(-1))
        return r

    def _reward_wheel_slip(self):
        """在轮子接触地面时，惩罚轮子切向线速度（更贴近打滑本质）"""
        if not hasattr(self.env, 'feet_indices') or self.env.feet_indices.numel() == 0:
            return torch.ones(self.env.num_envs, device=self.env.device)

        # 轮子刚体线速度 [N, 4, 3]
        rb = self.env.rigid_body_state.view(self.env.num_envs, self.env.num_bodies, 13)
        v = rb[:, self.env.feet_indices, 7:10]
        # 取水平切向速度范数（x,y）
        v_tan = torch.norm(v[:, :, :2], dim=-1)

        # 接触门控 [N, 4]
        cf = self.env.contact_forces[:, self.env.feet_indices, 2]
        contact_mask = (cf > 1.0).float()

        denom = torch.clamp(contact_mask.sum(dim=1, keepdim=True), min=1.0)
        v2_contact_mean = (contact_mask * (v_tan ** 2)).sum(dim=1, keepdim=True) / denom

        beta = 3.0  # 可调：2~5
        r = torch.exp(-beta * v2_contact_mean.squeeze(-1))
        return r

    def _reward_multi_contact(self):
        """鼓励多足着地（门控版）

        - 基本项：r_c = min(#contacts, 3) / 3
        - 门控：高度与竖直度不过低时有效，避免“趴地取巧”
        """
        if not hasattr(self.env, 'feet_indices') or self.env.feet_indices.numel() == 0:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        # 接触计数（z向接触力阈值）
        cf = self.env.contact_forces[:, self.env.feet_indices, 2]
        contact_mask = (cf > 1.0).float()
        num_c = torch.clamp(contact_mask.sum(dim=1), max=3.0)
        r_c = num_c / 3.0

        # 高度/竖直度门控（sigmoid 平滑）
        h = self.env.base_pos[:, 2]
        h_tgt = getattr(self.env.cfg.rewards, 'base_height_target', 0.36)
        # 允许在略低于目标时给一定奖励，阈值取 ~0.22m
        h_gate = torch.sigmoid(20.0 * (h - 0.22))

        upright = -self.env.projected_gravity[:, 2]  # 1.0 为完全竖直
        u_gate = torch.sigmoid(20.0 * (upright - 0.8))

        return r_c * h_gate * u_gate

    # ============ 辅助函数 ============
    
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
        
        # 成功条件 (比near_success更严格)
        dot_thr_succ      = 0.94     # 竖直度要求更高
        posture_thr_succ  = 0.30     # 姿态要求更严格  
        beta_h_succ       = 1.00     # 高度至少到目标
        success = ((dot > dot_thr_succ) &
                   (base_height > beta_h_succ * h_thr) &
                   (posture_diff < posture_thr_succ))
        return success
