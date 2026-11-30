# scripts/teleop/g1_pink_teleop/g1_scene.py
from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.unitree import G1_29DOF_CFG

# -----------------------------------------------------------------------------
# Local asset path
# -----------------------------------------------------------------------------

G1_LOCAL_DIR = Path("~/masterarbeit/g1_description").expanduser()

# 改成你本地真实的 USD 文件名
G1_LOCAL_USD = G1_LOCAL_DIR / "G1_Inspirehand.usd"

if not G1_LOCAL_USD.is_file():
    raise FileNotFoundError(f"Local G1 USD not found: {G1_LOCAL_USD}")

# -----------------------------------------------------------------------------
# Start from the official G1 cfg so we KEEP actuators and other required fields.
# Only replace the USD path and scene prim path.
# -----------------------------------------------------------------------------

g1_cfg = G1_29DOF_CFG.copy()
g1_cfg.prim_path = "{ENV_REGEX_NS}/Robot"
g1_cfg.spawn.usd_path = str(G1_LOCAL_USD)

# The official hand actuator only covers thumb/index/middle.
# Extend it so the local Inspire hand USD also drives ring/little joints.
if "hands" in g1_cfg.actuators:
    g1_cfg.actuators["hands"].joint_names_expr = [
        ".*_thumb_.*",
        ".*_index_.*",
        ".*_middle_.*",
        ".*_ring_.*",
        ".*_little_.*",
    ]
    g1_cfg.actuators["hands"].stiffness = 100
    g1_cfg.actuators["hands"].damping = 6

# Keep upper-body teleop friendly settings
if g1_cfg.spawn.articulation_props is not None:
    g1_cfg.spawn.articulation_props.fix_root_link = True

if g1_cfg.spawn.rigid_props is not None:
    g1_cfg.spawn.rigid_props.disable_gravity = True
    g1_cfg.spawn.rigid_props.max_depenetration_velocity = 5.0

@configclass
class G1TeleopSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(
            intensity=3000.0,
            color=(0.75, 0.75, 0.75),
        ),
    )

    robot = g1_cfg
