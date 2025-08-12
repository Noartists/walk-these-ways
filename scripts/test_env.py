#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from isaacgym import gymapi, gymtorch
import torch
import numpy as np

# ===== 手动选项（必要时改） =====
USE_GPU_PHYSX    = True          # 物理在 GPU 上
USE_GPU_PIPELINE = False         # 是否启用 GPU pipeline（开启则使用 tensor API）
FIX_BASE         = False         # True 时固定机身
COLLAPSE_FIXED   = True          # 是否折叠 fixed joints

# ===== go2w_config 的关键参数 =====
DEFAULT_JOINT_ANGLES = {
    'FL_hip_joint': 0.0, 'RL_hip_joint': 0.0, 'FR_hip_joint': 0.0, 'RR_hip_joint': 0.0,
    'FL_thigh_joint': 0.67, 'RL_thigh_joint': 0.67, 'FR_thigh_joint': 0.67, 'RR_thigh_joint': 0.67,
    'FL_calf_joint': -1.3, 'RL_calf_joint': -1.3, 'FR_calf_joint': -1.3, 'RR_calf_joint': -1.3,
    'FL_foot_joint': 0.0, 'RL_foot_joint': 0.0, 'FR_foot_joint': 0.0, 'RR_foot_joint': 0.0,
}
STIFFNESS = {'hip_joint': 50., 'thigh_joint': 50., 'calf_joint': 50., 'foot_joint': 20.}
DAMPING   = {'hip_joint': 1.0,  'thigh_joint': 1.0,  'calf_joint': 1.0,  'foot_joint': 0.5}

INIT_POS = [0.0, 0.0, 0.5]

MINI_ROOT = os.environ.get("MINI_GYM_ROOT_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
ASSET_FILE = f"{MINI_ROOT}/resources/robots/go2w/urdf/go2w.urdf"

# ====== 创建 sim ======
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
gym = gymapi.acquire_gym()

sim_params = gymapi.SimParams()
sim_params.dt = 0.005
sim_params.substeps = 2
sim_params.up_axis = gymapi.UP_AXIS_Z
sim_params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)

# PhysX 稳定参数
sim_params.physx.solver_type = 1  # TGS
sim_params.physx.num_position_iterations = 4
sim_params.physx.num_velocity_iterations = 0
sim_params.physx.contact_offset = 0.02
sim_params.physx.rest_offset = 0.0
sim_params.physx.use_gpu = USE_GPU_PHYSX
sim_params.use_gpu_pipeline = USE_GPU_PIPELINE

graphics_device_id = 0
compute_device_id  = 0

sim = gym.create_sim(compute_device_id, graphics_device_id, gymapi.SIM_PHYSX, sim_params)
if sim is None:
    raise RuntimeError("Failed to create sim")

# 地面
plane_params = gymapi.PlaneParams()
plane_params.normal = gymapi.Vec3(0, 0, 1)
gym.add_ground(sim, plane_params)

# 观察器
viewer = gym.create_viewer(sim, gymapi.CameraProperties())
if viewer is None:
    raise RuntimeError("Failed to create viewer")

# ====== 载入资产 ======
asset_options = gymapi.AssetOptions()
asset_options.fix_base_link = FIX_BASE
asset_options.collapse_fixed_joints = COLLAPSE_FIXED
asset_options.default_dof_drive_mode = int(gymapi.DOF_MODE_POS)  # 位置驱动
asset_options.disable_gravity = False
asset_options.thickness = 0.002
asset_options.replace_cylinder_with_capsule = True
asset_options.flip_visual_attachments = True

print(f"[INFO] Loading URDF: {ASSET_FILE}")
go2w_asset = gym.load_asset(sim, os.path.dirname(ASSET_FILE), os.path.basename(ASSET_FILE), asset_options)
if go2w_asset is None:
    raise RuntimeError("Failed to load go2w asset")

num_dofs = gym.get_asset_dof_count(go2w_asset)
dof_names = gym.get_asset_dof_names(go2w_asset)
print(f"[INFO] DOFs: {num_dofs} -> {dof_names}")

# ====== 创建 env / actor ======
env = gym.create_env(sim, gymapi.Vec3(-2, -2, 0), gymapi.Vec3(2, 2, 2), 1)
pose = gymapi.Transform()
pose.p = gymapi.Vec3(*INIT_POS)
actor = gym.create_actor(env, go2w_asset, pose, "go2w", 0, 1)

# ====== 设置 DOF PD 属性 ======
dof_props = gym.get_actor_dof_properties(env, actor)

def _joint_type(name: str):
    if "hip"   in name: return "hip_joint"
    if "thigh" in name: return "thigh_joint"
    if "calf"  in name: return "calf_joint"
    if "foot"  in name: return "foot_joint"
    return "hip_joint"

for i, n in enumerate(dof_names):
    jt = _joint_type(n)
    dof_props['driveMode'][i] = int(gymapi.DOF_MODE_POS)
    dof_props['stiffness'][i] = float(STIFFNESS[jt])
    dof_props['damping'][i]   = float(DAMPING[jt])

gym.set_actor_dof_properties(env, actor, dof_props)

# ====== 目标角：按 config 的 default_joint_angles + **限位 clamp** ======
lower = dof_props['lower']
upper = dof_props['upper']
targets_cpu = np.zeros(num_dofs, dtype=np.float32)

def _clamp(i, val):
    lo, hi = lower[i], upper[i]
    # Isaac 有些 URDF 关节可能无限（lo>=hi），这种就不 clamp
    if lo < hi:
        # 留一点余量，避免正好卡在硬限位
        m = 0.999
        val = min(max(val, lo * m + hi * 0.0), hi * m + lo * 0.0)
    return val

for i, n in enumerate(dof_names):
    raw = float(DEFAULT_JOINT_ANGLES.get(n, 0.0))
    tgt = _clamp(i, raw)
    if abs(tgt - raw) > 1e-6:
        print(f"[CLAMP] {n}: {raw:.3f} -> {tgt:.3f}  (limits [{lower[i]:.3f}, {upper[i]:.3f}])")
    targets_cpu[i] = tgt
    print(f"  - target[{n}] = {tgt:.3f}, Kp={dof_props['stiffness'][i]:.1f}, Kd={dof_props['damping'][i]:.2f}")
    print(f"{i:2d} {n:20s} lim=[{dof_props['lower'][i]:.2f}, {dof_props['upper'][i]:.2f}] target={targets_cpu[i]:.2f}")
# ====== **把初始 DOF 状态直接写进去**，避免一开始被拉回其它姿态 ======
dof_states = gym.get_actor_dof_states(env, actor, gymapi.STATE_ALL)
dof_states['pos'][:] = targets_cpu
dof_states['vel'][:] = 0.0
gym.set_actor_dof_states(env, actor, dof_states, gymapi.STATE_ALL)

rb_states = gym.get_actor_rigid_body_states(env, actor, gymapi.STATE_POS)
rb_names  = gym.get_asset_rigid_body_names(go2w_asset)
for i, name in enumerate(rb_names):
    pose_i = rb_states['pose'][i]         # 这是一个结构化元素
    px = float(pose_i['p']['x'])
    py = float(pose_i['p']['y'])
    pz = float(pose_i['p']['z'])
    qw = float(pose_i['r']['w'])
    qx = float(pose_i['r']['x'])
    qy = float(pose_i['r']['y'])
    qz = float(pose_i['r']['z'])
    print(f"{i:2d} {name:20s} pos=({px:.3f},{py:.3f},{pz:.3f}) quat=({qw:.3f},{qx:.3f},{qy:.3f},{qz:.3f})")


# ====== 下发 position target（两种路径） ======
if USE_GPU_PIPELINE:
    dof_target_tensor = gym.acquire_dof_target_position_tensor(sim)
    dof_target_tensor = gymtorch.wrap_tensor(dof_target_tensor)
    dof_target_tensor[:num_dofs] = torch.from_numpy(targets_cpu).to(dof_target_tensor.device)
    gym.set_dof_position_target_tensor(sim, gymtorch.unwrap_tensor(dof_target_tensor))
else:
    gym.set_actor_dof_position_targets(env, actor, targets_cpu)

print("[INFO] Ready. Press ESC to quit.")

# ====== 主循环 ======
step = 0
while not gym.query_viewer_has_closed(viewer):
    # 非 GPU pipeline 时，建议每步重下发一次，抗干扰更稳
    if not USE_GPU_PIPELINE:
        gym.set_actor_dof_position_targets(env, actor, targets_cpu)

    gym.simulate(sim)
    gym.fetch_results(sim, True)
    gym.step_graphics(sim)
    gym.draw_viewer(viewer, sim, True)
    gym.sync_frame_time(sim)

    if step % 500 == 0:
        print(f"[STEP {step}] running...")
    step += 1

gym.destroy_viewer(viewer)
gym.destroy_sim(sim)
