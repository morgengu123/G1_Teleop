from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils
from isaaclab_assets.robots.unitree import G1_29DOF_CFG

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
