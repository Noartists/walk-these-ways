import torch
import numpy as np
from go1_gym.utils.math_utils import quat_apply_yaw, wrap_to_pi, get_scale_shift
from isaacgym.torch_utils import *
from isaacgym import gymapi
import torch.nn.functional as F


class RecoveryRewards:
    def __init__(self, env):
        self.env = env

    def load_env(self, env):
        self.env = env

    # ------------ Recovery专用奖励函数 ----------------
    
    def _reward_orientation_recovery(self):
        """姿态恢复奖励 - 核心奖励函数"""
        # 计算当前姿态与目标姿态的差异
        target_gravity = torch.tensor([0., 0., -1.], device=self.env.device, dtype=torch.float).repeat(self.env.num_envs, 1)
        
        # 使用投影重力向量计算roll和pitch误差
        roll_error = torch.abs(self.env.projected_gravity[:, 0])  # x轴分量
        pitch_error = torch.abs(self.env.projected_gravity[:, 1])  # y轴分量
        
        # 总的姿态误差
        orientation_error = roll_error + pitch_error
        
        # 使用指数函数给出平滑奖励，姿态越正奖励越高
        reward = torch.exp(-5.0 * orientation_error)
        
        return reward

    def _reward_height_recovery(self):
        """高度恢复奖励"""
        target_height = self.env.cfg.rewards.base_height_target
        current_height = self.env.base_pos[:, 2]
        height_error = torch.abs(current_height - target_height)
        
        # 使用指数衰减，高度越接近目标奖励越高
        reward = torch.exp(-3.0 * height_error)
        
        return reward

    def _reward_stability(self):
        """稳定性奖励 - 惩罚过大的角速度和线速度"""
        # 角速度稳定性（主要是roll和pitch方向）
        angular_vel_penalty = torch.sum(torch.square(self.env.base_ang_vel[:, :2]), dim=1)
        
        # 线速度稳定性（z方向不应该有太大速度）
        linear_vel_penalty = torch.square(self.env.base_lin_vel[:, 2])
        
        # 水平方向速度也应该较小（recovery时不应该移动太多）
        horizontal_vel_penalty = torch.sum(torch.square(self.env.base_lin_vel[:, :2]), dim=1)
        
        total_penalty = angular_vel_penalty + linear_vel_penalty + 0.5 * horizontal_vel_penalty
        
        # 转换为奖励（稳定性越好奖励越高）
        reward = torch.exp(-2.0 * total_penalty)
        
        return reward

    def _reward_ground_contact(self):
        """地面接触奖励 - 鼓励轮子接触地面"""
        # 获取轮子的接触力
        contact_forces = self.env.contact_forces[:, self.env.feet_indices, 2]  # z方向接触力
        
        # 判断哪些轮子在接触地面（接触力 > 阈值）
        contact_threshold = 1.0  # N
        in_contact = (contact_forces > contact_threshold).float()
        
        # 计算接触轮子的数量，越多越好
        num_contacts = torch.sum(in_contact, dim=1)
        
        # 奖励函数：4个轮子都接触时奖励最高
        reward = num_contacts / 4.0
        
        return reward

    def _reward_energy_penalty(self):
        """能耗惩罚 - 惩罚过大的扭矩"""
        return torch.sum(torch.square(self.env.torques), dim=1)

    def _reward_angular_velocity_penalty(self):
        """角速度惩罚 - 防止机器狗转动过快"""
        return torch.sum(torch.square(self.env.base_ang_vel), dim=1)

    def _reward_success_bonus(self):
        """成功恢复奖励 - 当机器狗成功恢复到正常姿态时给予大奖励"""
        # 判断是否成功恢复的条件
        target_height = self.env.cfg.rewards.base_height_target
        height_tolerance = 0.05  # 5cm容差
        orientation_tolerance = 0.2  # ~11度容差
        
        # 高度条件
        height_ok = torch.abs(self.env.base_pos[:, 2] - target_height) < height_tolerance
        
        # 姿态条件（roll和pitch都要小）
        roll_ok = torch.abs(self.env.projected_gravity[:, 0]) < orientation_tolerance
        pitch_ok = torch.abs(self.env.projected_gravity[:, 1]) < orientation_tolerance
        
        # 稳定性条件（角速度要小）
        angular_vel_ok = torch.sum(torch.square(self.env.base_ang_vel), dim=1) < 0.5
        
        # 接触条件（至少3个轮子接触地面）
        contact_forces = self.env.contact_forces[:, self.env.feet_indices, 2]
        num_contacts = torch.sum((contact_forces > 1.0).float(), dim=1)
        contact_ok = num_contacts >= 3.0
        
        # 所有条件都满足才给奖励
        success = height_ok & roll_ok & pitch_ok & angular_vel_ok & contact_ok
        
        return success.float()

    def _reward_joint_position_recovery(self):
        """关节位置恢复奖励 - 鼓励关节回到默认位置"""
        # 计算关节位置与默认位置的差异
        joint_pos_error = torch.sum(torch.square(self.env.dof_pos - self.env.default_dof_pos), dim=1)
        
        # 使用指数衰减给奖励
        reward = torch.exp(-1.0 * joint_pos_error)
        
        return reward

    def _reward_action_smoothness(self):
        """动作平滑性奖励 - 惩罚动作变化过大"""
        if hasattr(self.env, 'last_actions'):
            action_diff = torch.sum(torch.square(self.env.actions - self.env.last_actions), dim=1)
            return action_diff
        else:
            return torch.zeros(self.env.num_envs, device=self.env.device)

    def _reward_base_motion_penalty(self):
        """基座运动惩罚 - 惩罚基座在水平面上的移动"""
        # recovery时不希望机器狗移动太远
        horizontal_displacement = torch.sum(torch.square(self.env.base_pos[:, :2]), dim=1)
        return horizontal_displacement

    def _reward_upright_bonus(self):
        """直立奖励 - 当机器狗接近直立时给额外奖励"""
        # 使用z轴分量判断是否直立
        upright_score = self.env.projected_gravity[:, 2]  # 越接近-1越好（因为重力向下）
        
        # 转换为正奖励（upright_score接近-1时reward接近1）
        reward = torch.clamp(-upright_score - 0.8, 0.0, 1.0)  # 当upright_score < -0.8时开始给奖励
        
        return reward

    # ------------ 复用现有奖励函数 ----------------
    
    def _reward_torques(self):
        """扭矩惩罚"""
        return torch.sum(torch.square(self.env.torques), dim=1)

    def _reward_dof_pos_limits(self):
        """关节限位惩罚"""
        out_of_limits = -(self.env.dof_pos - self.env.dof_pos_limits[:, 0]).clip(max=0.)
        out_of_limits += (self.env.dof_pos - self.env.dof_pos_limits[:, 1]).clip(min=0.)
        return torch.sum(out_of_limits, dim=1)

    def _reward_collision(self):
        """碰撞惩罚"""
        return torch.sum(1. * (torch.norm(self.env.contact_forces[:, self.env.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)