from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.unitree import G1_29DOF_CFG


ENV_USD = Path("/home/chen/Isaaclab/IsaacLab/scripts/teleop/assets/Xcell.usd")
ROBOT_USD = Path("/home/chen/Isaaclab/IsaacLab/scripts/teleop/assets/g1_simple2.usd")

if not ENV_USD.is_file():
    raise FileNotFoundError(f"Pick-place environment USD not found: {ENV_USD}")
if not ROBOT_USD.is_file():
    raise FileNotFoundError(f"G1 USD not found: {ROBOT_USD}")


# Keep the official articulation configuration so actuators and other required
# articulation fields stay intact, but swap in the local robot USD.
g1_cfg = G1_29DOF_CFG.copy()
g1_cfg.prim_path = "{ENV_REGEX_NS}/Robot"
g1_cfg.spawn.usd_path = str(ROBOT_USD)

# The current Inspire hand asset uses little-finger naming.
if "hands" in g1_cfg.actuators:
    g1_cfg.actuators["hands"].joint_names_expr = [
        ".*_thumb_.*",
        ".*_index_.*",
        ".*_middle_.*",
        ".*_ring_.*",
        ".*_little_.*",
    ]
    #g1_cfg.actuators["hands"].stiffness = 2000
    g1_cfg.actuators["hands"].stiffness = 10000
    g1_cfg.actuators["hands"].damping = 2


# Pick-and-place setup: keep the base fixed in front of the workbench, but
# enable gravity so later grasping and placing tasks use realistic dynamics.
if g1_cfg.spawn.articulation_props is not None:
    g1_cfg.spawn.articulation_props.fix_root_link = True

if g1_cfg.spawn.rigid_props is not None:
    g1_cfg.spawn.rigid_props.disable_gravity = False
    g1_cfg.spawn.rigid_props.max_depenetration_velocity = 5.0

# Place the robot in front of the workbench. Rotation is quaternion wxyz and
# corresponds to a 180 deg yaw around the z axis.
#g1_cfg.init_state.pos = (1.0, -0.5, 0.75)
g1_cfg.init_state.pos = (1.0, -0.5, 0.70)
g1_cfg.init_state.rot = (0.0, 0.0, 0.0, 1.0)


@configclass
class G1PickPlaceSceneCfg(InteractiveSceneCfg):
    environment = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Environment",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ENV_USD),
        ),
    )

    #dome_light = AssetBaseCfg(
     #   prim_path="/World/Light",
      #  spawn=sim_utils.DomeLightCfg(
        #    intensity=3000.0,
         #   color=(0.75, 0.75, 0.75),
        #),
    #)

    robot = g1_cfg

