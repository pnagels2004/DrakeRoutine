"""Shared setup for the examples: iiwa arms driven by a CartesianRoutine.

Per arm the control chain is

    CartesianRoutine.output_rt (tool pose in world)
      -> DifferentialInverseKinematicsIntegrator  (pose -> joint positions)
      -> StateInterpolatorWithDiscreteDerivative  (q -> [q, v])
      -> InverseDynamicsController                (-> joint torques)
      -> MultibodyPlant

and the measured tool pose goes back into CartesianRoutine.current_rt.
"""

import os
import sys
from dataclasses import dataclass

import numpy as np
from pydrake.all import (
    AbstractValue,
    AddMultibodyPlantSceneGraph,
    DiagramBuilder,
    DifferentialInverseKinematicsIntegrator,
    DifferentialInverseKinematicsParameters,
    FixedOffsetFrame,
    InverseDynamicsController,
    LeafSystem,
    MeshcatVisualizer,
    MultibodyPlant,
    Parser,
    RigidTransform,
    StateInterpolatorWithDiscreteDerivative,
)
from pydrake.visualization import AddFrameTriadIllustration

# Make cartesian_routine importable when running an example as a script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

IIWA_URL = "package://drake_models/iiwa_description/sdf/iiwa14_no_collision.sdf"
Q_HOME = np.array([0.0, 0.4, 0.0, -1.4, 0.0, 1.3, 0.0])
X_7T = RigidTransform([0.0, 0.0, 0.1])  # tool point 10 cm past the flange
PLANT_DT = 1e-3
CONTROL_DT = 4e-3
KP, KI, KD = 100.0, 1.0, 20.0  # joint gains of the inverse dynamics controller
TOL = 5e-3  # arrival tolerance for CartesianRoutine.done (the tracking is not exact)


def _add_iiwa(plant, X_WBase, name):
    iiwa = Parser(plant, name).AddModelsFromUrl(IIWA_URL)[0]
    plant.WeldFrames(
        plant.world_frame(), plant.GetFrameByName("iiwa_link_0", iiwa), X_WBase
    )
    tool = plant.AddFrame(
        FixedOffsetFrame("tool", plant.GetFrameByName("iiwa_link_7", iiwa), X_7T)
    )
    return iiwa, tool


class ToolPose(LeafSystem):
    """Reads the plant's body poses and outputs one frame's pose in world."""

    def __init__(self, plant, frame):
        super().__init__()
        self._body_index = frame.body().index()
        self._X_BF = frame.GetFixedPoseInBodyFrame()
        self.DeclareAbstractInputPort(
            "body_poses", AbstractValue.Make([RigidTransform()])
        )
        self.DeclareAbstractOutputPort(
            "X_WT", lambda: AbstractValue.Make(RigidTransform()), self._calc
        )

    def _calc(self, context, output):
        X_WB = self.get_input_port().Eval(context)[int(self._body_index)]
        output.set_value(X_WB @ self._X_BF)


@dataclass
class Arm:
    name: str
    model: object  # ModelInstanceIndex in the simulation plant
    X_WBase: RigidTransform
    q0: np.ndarray
    tool_pose: ToolPose = None  # measured tool pose system
    diff_ik: DifferentialInverseKinematicsIntegrator = None
    control_plant: MultibodyPlant = None  # kept alive for the controllers


def build_scene(arms):
    """Creates the plant with every arm and returns (builder, plant, scene_graph)."""
    builder = DiagramBuilder()
    plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=PLANT_DT)
    for arm in arms:
        arm.model, tool = _add_iiwa(plant, arm.X_WBase, arm.name)
        # RGB triad on the tool frame, drawn by the visualizer (and recorded)
        AddFrameTriadIllustration(
            scene_graph=scene_graph, frame=tool, length=0.08, radius=0.004
        )
    plant.Finalize()
    return builder, plant, scene_graph


def add_arm_controller(builder, plant, arm):
    """Wires diff IK + inverse dynamics for one arm.

    Returns the input port that takes the desired tool pose in world
    (connect CartesianRoutine.output_rt to it). The measured tool pose
    is available as arm.tool_pose.get_output_port().
    """
    # A plant with only this arm, welded at the same base pose, so its world
    # frame is the simulation's world frame.
    cp = MultibodyPlant(PLANT_DT)
    _, tool = _add_iiwa(cp, arm.X_WBase, arm.name)
    cp.Finalize()
    arm.control_plant = cp

    params = DifferentialInverseKinematicsParameters(7, 7)
    v_max = 0.9 * cp.GetVelocityUpperLimits()
    params.set_joint_velocity_limits((-v_max, v_max))
    params.set_nominal_joint_position(arm.q0)
    params.set_joint_position_limits(
        (cp.GetPositionLowerLimits(), cp.GetPositionUpperLimits())
    )
    diff_ik = builder.AddNamedSystem(
        f"{arm.name}_diff_ik",
        DifferentialInverseKinematicsIntegrator(
            cp, cp.world_frame(), tool, CONTROL_DT, params
        ),
    )
    arm.diff_ik = diff_ik

    interp = builder.AddNamedSystem(
        f"{arm.name}_interp",
        StateInterpolatorWithDiscreteDerivative(
            7, CONTROL_DT, suppress_initial_transient=True
        ),
    )
    ctrl = builder.AddNamedSystem(
        f"{arm.name}_ctrl",
        InverseDynamicsController(
            cp, kp=np.full(7, KP), ki=np.full(7, KI), kd=np.full(7, KD),
            has_reference_acceleration=False,
        ),
    )
    builder.Connect(diff_ik.get_output_port(), interp.get_input_port())
    builder.Connect(interp.get_output_port(), ctrl.get_input_port_desired_state())
    builder.Connect(
        plant.get_state_output_port(arm.model), ctrl.get_input_port_estimated_state()
    )
    builder.Connect(
        ctrl.get_output_port_control(), plant.get_actuation_input_port(arm.model)
    )

    sim_tool = plant.GetFrameByName("tool", arm.model)
    arm.tool_pose = builder.AddNamedSystem(
        f"{arm.name}_tool_pose", ToolPose(plant, sim_tool)
    )
    builder.Connect(plant.get_body_poses_output_port(), arm.tool_pose.get_input_port())

    return diff_ik.GetInputPort("X_AE_desired")


def initialize(diagram, context, plant, arms):
    """Puts every arm (and its diff IK / interpolator state) at arm.q0."""
    plant_ctx = plant.GetMyMutableContextFromRoot(context)
    for arm in arms:
        plant.SetPositions(plant_ctx, arm.model, arm.q0)
        arm.diff_ik.SetPositions(
            arm.diff_ik.GetMyMutableContextFromRoot(context), arm.q0
        )
        interp = diagram.GetSubsystemByName(f"{arm.name}_interp")
        interp.set_initial_position(interp.GetMyMutableContextFromRoot(context), arm.q0)


def add_visualizer(builder, scene_graph, meshcat):
    return MeshcatVisualizer.AddToBuilder(builder, scene_graph, meshcat)


class StartAfter(LeafSystem):
    """Outputs False until time t0, then True (a 'start' signal for a routine)."""

    def __init__(self, t0):
        super().__init__()
        self.DeclareAbstractOutputPort(
            "start",
            lambda: AbstractValue.Make(False),
            lambda context, out: out.set_value(context.get_time() >= t0),
        )


class FollowFrame(LeafSystem):
    """Keeps a Meshcat path attached to a moving frame.

    CartesianRoutine draws its path once, at planning time. With
    moving_reference=True the reference keeps moving, so this re-places the
    drawing at the current reference pose. The update also goes into the
    Meshcat recording, so the replay shows the path moving.
    """

    def __init__(self, meshcat, path, period=1 / 64):
        super().__init__()
        self._meshcat, self._path = meshcat, path
        self.DeclareAbstractInputPort("X_WRef", AbstractValue.Make(RigidTransform()))
        self.DeclarePeriodicPublishEvent(period, 0.0, self._publish)

    def _publish(self, context):
        self._meshcat.SetTransform(
            self._path,
            self.get_input_port().Eval(context),
            time_in_recording=context.get_time(),
        )
