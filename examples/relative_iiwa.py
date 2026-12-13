"""Two iiwas: B follows a routine expressed relative to A's tool.

Arm A follows a small, slow routine in world frame: its tool points towards
arm B and drifts around. Arm B's routine is written in A's tool frame
(reference_rt = A's measured tool pose, moving_reference=True): B's tool comes
in to face A's tool and traces a square around it, while A keeps moving.

B starts after START_B seconds, while A is already moving.

Run:  python examples/relative_iiwa.py   (open the Meshcat URL that is printed)
      add --fast to run as fast as possible instead of real time
"""

import argparse

import numpy as np
from pydrake.all import (
    AbstractValue,
    ConstantValueSource,
    RigidTransform,
    RollPitchYaw,
    RotationMatrix,
    Simulator,
    StartMeshcat,
)

from common import (
    TOL,
    Arm,
    FollowFrame,
    StartAfter,
    add_arm_controller,
    add_visualizer,
    build_scene,
    initialize,
)
from cartesian_routine import CartesianRoutine, Target, Wait

START_B = 2.0  # [s]

# Both arms start with the tool horizontal, 0.65 m in front of the base
# (closer in, a horizontal tool runs joint 4 into its limit)
Q_READY = np.array([0.0, 0.382, 0.0, -1.863, 0.0, -0.673, 0.0])

# ---- Arm A: world frame, tool z axis pointing at arm B (+x) ----
R_A = RollPitchYaw(0, np.pi / 2, 0)


def a_pose(y, z):
    return RigidTransform(R_A, [0.65, y, z])


ROUTINE_A = [
    Target(a_pose(0.0, 0.5), speed=0.2),  # approach, stop
    Wait(1.0),
    Target(a_pose(0.1, 0.55), speed=0.04, zone=0.03),  # slow drift
    Target(a_pose(-0.1, 0.55), speed=0.04, zone=0.03),
    Target(a_pose(-0.1, 0.45), speed=0.04, zone=0.03),
    Target(a_pose(0.1, 0.45), speed=0.04, zone=0.03),
    Target(a_pose(0.0, 0.5), speed=0.04),
]

# ---- Arm B: in A's tool frame. Tool faces back at A (z flipped) ----
R_B = RotationMatrix.MakeXRotation(np.pi)


def b_pose(x, y, dist):
    """Pose `dist` in front of A's tool, offset (x, y) in A's tool plane."""
    return RigidTransform(R_B, [x, y, dist])


ROUTINE_B = [
    Target(b_pose(0.0, 0.0, 0.25), speed=0.2),  # come in front of A's tool
    Target(b_pose(0.0, 0.0, 0.12), speed=0.05),  # close in
    Wait(0.5),
    Target(b_pose(0.06, 0.06, 0.12), speed=0.1, zone=0.02),  # square around it
    Target(b_pose(-0.06, 0.06, 0.12), speed=0.1, zone=0.02),
    Target(b_pose(-0.06, -0.06, 0.12), speed=0.1, zone=0.02),
    Target(b_pose(0.06, -0.06, 0.12), speed=0.1, zone=0.02),
    Target(b_pose(0.0, 0.0, 0.12), speed=0.1),
    Target(b_pose(0.0, 0.0, 0.25), speed=0.1),  # back off
]


def main(fast=False, timeout=40.0):
    meshcat = StartMeshcat()
    arm_a = Arm("iiwa_a", None, RigidTransform(), Q_READY)
    # B stands 1.55 m away, facing A
    arm_b = Arm("iiwa_b", None, RigidTransform(RollPitchYaw(0, 0, np.pi), [1.55, 0, 0]), Q_READY)
    arms = [arm_a, arm_b]
    builder, plant, scene_graph = build_scene(arms)

    # Arm A: plain world-frame routine, started right away
    X_desired_a = add_arm_controller(builder, plant, arm_a)
    routine_a = builder.AddNamedSystem(
        "routine_a",
        CartesianRoutine(
            ROUTINE_A, a_max=0.5, w_max=0.8, meshcat=meshcat, name="iiwa_a", tolerance=TOL
        ),
    )
    start_a = builder.AddSystem(ConstantValueSource(AbstractValue.Make(True)))
    builder.Connect(start_a.get_output_port(), routine_a.GetInputPort("start"))
    builder.Connect(arm_a.tool_pose.get_output_port(), routine_a.GetInputPort("current_rt"))
    builder.Connect(routine_a.GetOutputPort("output_rt"), X_desired_a)

    # Arm B: routine relative to A's measured tool pose, re-read every step
    X_desired_b = add_arm_controller(builder, plant, arm_b)
    routine_b = builder.AddNamedSystem(
        "routine_b",
        CartesianRoutine(
            ROUTINE_B, a_max=0.5, w_max=0.8, meshcat=meshcat, name="iiwa_b",
            moving_reference=True, tolerance=TOL,
        ),
    )
    start_b = builder.AddSystem(StartAfter(START_B))
    builder.Connect(start_b.get_output_port(), routine_b.GetInputPort("start"))
    builder.Connect(arm_b.tool_pose.get_output_port(), routine_b.GetInputPort("current_rt"))
    builder.Connect(arm_a.tool_pose.get_output_port(), routine_b.GetInputPort("reference_rt"))
    builder.Connect(routine_b.GetOutputPort("output_rt"), X_desired_b)

    # Keep B's drawn path attached to A's tool
    follow = builder.AddSystem(FollowFrame(meshcat, "routine/iiwa_b"))
    builder.Connect(arm_a.tool_pose.get_output_port(), follow.get_input_port())

    visualizer = add_visualizer(builder, scene_graph, meshcat)
    diagram = builder.Build()

    simulator = Simulator(diagram)
    initialize(diagram, simulator.get_mutable_context(), plant, arms)
    simulator.set_target_realtime_rate(0.0 if fast else 1.0)
    visualizer.StartRecording()

    root = simulator.get_context()
    routines = {"A": routine_a, "B": routine_b}
    done_at = {}
    t = 0.0
    while t < timeout and len(done_at) < len(routines):
        t += 0.1
        simulator.AdvanceTo(t)
        for name, r in routines.items():
            if name not in done_at and r.GetOutputPort("path_done").Eval(r.GetMyContextFromRoot(root)):
                done_at[name] = t
                print(f"Routine {name} done at t = {t:.1f} s")

    visualizer.PublishRecording()
    for name in routines:
        if name not in done_at:
            print(f"Routine {name} not done after {timeout:.0f} s")
    return done_at


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="don't wait for real time")
    args = parser.parse_args()
    main(fast=args.fast)
    if not args.fast:
        input("Press Enter to quit (the recording stays playable in Meshcat until then)")
