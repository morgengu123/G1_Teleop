import argparse
import sys
import time
import math

import numpy as np
import pinocchio as pin
import torch
from scipy.spatial.transform import Rotation as R

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="G1 Dual Virtual Teleop Test with Pink IK (NO SteamVR / NO Trackers)")
parser.add_argument("--pos-scale", type=float, default=1.0)
parser.add_argument("--disable-orientation", action="store_true")
parser.add_argument("--debug", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.controllers.pink_ik.local_frame_task import LocalFrameTask
from isaaclab.controllers.pink_ik.null_space_posture_task import NullSpacePostureTask
from isaaclab.controllers.pink_ik.pink_ik import PinkIKController
from isaaclab.controllers.pink_ik.pink_ik_cfg import PinkIKControllerCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path
from isaaclab_assets.robots.unitree import G1_29DOF_CFG


PINK_BASE_FRAME = "g1_29dof_with_hand_rev_1_0_pelvis"
PINK_LEFT_WRIST_FRAME = "g1_29dof_with_hand_rev_1_0_left_wrist_yaw_link"
PINK_RIGHT_WRIST_FRAME = "g1_29dof_with_hand_rev_1_0_right_wrist_yaw_link"

CONTROLLED_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
    "right_wrist_yaw_joint",
    "waist_yaw_joint",
    "waist_pitch_joint",
    "waist_roll_joint",
]


def make_transform(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rot
    t[:3, 3] = trans
    return t


def transform_to_pin_se3(t: np.ndarray) -> pin.SE3:
    return pin.SE3(t[:3, :3], t[:3, 3])


def pin_se3_to_transform(se3: pin.SE3) -> np.ndarray:
    return make_transform(se3.rotation.copy(), se3.translation.copy())


# =====================================================================
# 虚拟轨迹生成器：模拟 Tracker 产生的相对位移增量 delta_T
# =====================================================================
class VirtualTrackerTrajectory:
    def __init__(self):
        self.start_time = time.time()

    def poll(self):
        """模拟双手在空间中画圈的相对位移矩阵"""
        t = time.time() - self.start_time
        
        # 1. 模拟左手绕圈 (在 Y-Z 平面内晃动)
        left_dx = 0.0
        left_dy = 0.12 * math.sin(2.0 * t)
        left_dz = 0.08 * math.cos(2.0 * t)
        
        # 2. 模拟右手绕圈 (在 X-Z 平面内交错晃动)
        right_dx = 0.10 * math.cos(2.0 * t)
        right_dy = 0.0
        right_dz = 0.12 * math.sin(2.0 * t)

        # 3. 如果需要测试姿态变化，可以添加模拟的欧拉角旋转，这里默认保持中立
        left_rot = R.from_euler("xyz", [0, 0, 0], degrees=True).as_matrix()
        right_rot = R.from_euler("xyz", [0, 0, 0], degrees=True).as_matrix()

        left_delta = make_transform(left_rot, np.array([left_dx, left_dy, left_dz]))
        right_delta = make_transform(right_rot, np.array([right_dx, right_dy, right_dz]))
        
        return left_delta, right_delta


g1_cfg = G1_29DOF_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot",
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.76), rot=(1.0, 0.0, 0.0, 0.0)),
)


@configclass
class G1TeleopSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )
    robot: ArticulationCfg = g1_cfg

    def __post_init__(self):
        if self.robot.spawn.articulation_props is not None:
            self.robot.spawn.articulation_props.fix_root_link = True
        if self.robot.spawn.rigid_props is not None:
            self.robot.spawn.rigid_props.disable_gravity = True


def build_pink(robot, sim_device: str):
    all_joint_names = list(robot.data.joint_names)
    controlled_joint_indices = [all_joint_names.index(name) for name in CONTROLLED_JOINT_NAMES]

    left_task = LocalFrameTask(
        frame=PINK_LEFT_WRIST_FRAME,
        base_link_frame_name=PINK_BASE_FRAME,
        position_cost=8.0,
        orientation_cost=2.0,
        lm_damping=10.0,
        gain=0.5,
    )
    right_task = LocalFrameTask(
        frame=PINK_RIGHT_WRIST_FRAME,
        base_link_frame_name=PINK_BASE_FRAME,
        position_cost=8.0,
        orientation_cost=2.0,
        lm_damping=10.0,
        gain=0.5,
    )
    
    # ========== 新增：初始化任务的默认目标位姿 ==========
    # 创建单位矩阵（中立位姿：无旋转、无平移）
    neutral_transform = make_transform(np.eye(3), np.zeros(3))
    # 将默认目标位姿设置到 task 中，触发 transform_target_to_base 赋值
    left_task.set_target(transform_to_pin_se3(neutral_transform))
    right_task.set_target(transform_to_pin_se3(neutral_transform))
    # ==================================================
    
    posture_task = NullSpacePostureTask(
        cost=0.5,
        lm_damping=1.0,
        controlled_frames=[PINK_LEFT_WRIST_FRAME, PINK_RIGHT_WRIST_FRAME],
        controlled_joints=[
            "left_shoulder_pitch_joint",
            "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint",
            "right_shoulder_pitch_joint",
            "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint",
            "waist_yaw_joint",
            "waist_pitch_joint",
            "waist_roll_joint",
        ],
        gain=0.3,
    )

    urdf_path = retrieve_file_path(
        f"{ISAACLAB_NUCLEUS_DIR}/Controllers/LocomanipulationAssets/"
        "unitree_g1_kinematics_asset/g1_29dof_with_hand_only_kinematics.urdf"
    )

    pink_cfg = PinkIKControllerCfg(
        urdf_path=urdf_path,
        mesh_path=None,
        num_hand_joints=0,
        variable_input_tasks=[left_task, right_task, posture_task],
        fixed_input_tasks=[],
        joint_names=CONTROLLED_JOINT_NAMES,
        all_joint_names=all_joint_names,
        articulation_name="robot",
        base_link_name="pelvis",
        show_ik_warnings=True,
        fail_on_joint_limit_violation=False,
        xr_enabled=False,
    )

    pink_ctrl = PinkIKController(
        cfg=pink_cfg,
        robot_cfg=g1_cfg,
        device=sim_device,
        controlled_joint_indices=controlled_joint_indices,
    )

    left_neutral = pin_se3_to_transform(left_task.transform_target_to_base)
    right_neutral = pin_se3_to_transform(right_task.transform_target_to_base)

    return pink_ctrl, left_task, right_task, controlled_joint_indices, left_neutral, right_neutral


def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view([1.5, -1.5, 1.2], [0.0, 0.0, 0.75])

    scene_cfg = G1TeleopSceneCfg(num_envs=1, env_spacing=2.0, replicate_physics=True)
    scene = InteractiveScene(scene_cfg)

    sim.reset()
    scene.reset()
    scene.update(sim.get_physics_dt())

    robot = scene["robot"]

    default_root_state = robot.data.default_root_state.clone()
    default_root_state[:, :3] += scene.env_origins
    robot.write_root_pose_to_sim(default_root_state[:, :7])
    robot.write_root_velocity_to_sim(default_root_state[:, 7:])

    default_joint_pos = robot.data.default_joint_pos.clone()
    default_joint_vel = robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim(default_joint_pos, default_joint_vel)
    robot.set_joint_position_target(default_joint_pos)
    scene.write_data_to_sim()
    sim.step()
    scene.update(sim.get_physics_dt())

    # 构造 Pink 核心解算
    pink_ctrl, left_task, right_task, controlled_joint_indices, left_wrist0_base, right_wrist0_base = build_pink(
        robot, sim.device
    )

    # 实例化无硬件版的虚拟轨迹发生器
    trajectory_generator = VirtualTrackerTrajectory()

    sim_dt = sim.get_physics_dt()
    print("[INFO] 虚拟测试环境启动完毕。无需硬件，双手正在由算法生成正弦轨迹自动跳舞...")

    try:
        while simulation_app.is_running():
            # 1. 直接从轨迹发生器拿到左、右手的相对虚拟位移增量矩阵 (免除了 trackers.poll 等待)
            left_delta, right_delta = trajectory_generator.poll()

            # 2. 将增量应用到机械臂的基准零点上
            left_target = left_wrist0_base @ left_delta
            right_target = right_wrist0_base @ right_delta

            # 3. 将期望的目标位姿送入 Pink
            left_task.set_target(transform_to_pin_se3(left_target))
            right_task.set_target(transform_to_pin_se3(right_target))

            # 4. 读取关节状态并逆解
            curr_joint_pos = robot.data.joint_pos[0].detach().cpu().numpy()
            arm_joint_targets = pink_ctrl.compute(curr_joint_pos=curr_joint_pos, dt=sim_dt)

            full_target = default_joint_pos.clone()
            full_target[0, controlled_joint_indices] = arm_joint_targets

            # 5. 步进仿真物理器
            robot.set_joint_position_target(full_target)
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_dt)

    except KeyboardInterrupt:
        print("[INFO] 用户强行退出了仿真测试。")

    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
