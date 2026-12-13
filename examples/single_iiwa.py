"""One iiwa following a routine in world frame.

The tool (pointing down) moves to a fine point, waits, then traces a rectangle
with fly-by corners at different speeds, and ends with a fine point.

Run:  python examples/single_iiwa.py   (open the Meshcat URL that is printed)
      add --fast to run as fast as possible instead of real time
"""

import argparse

import numpy as np
from pydrake.all import (
    AbstractValue,
    ConstantValueSource,
    RigidTransform,
    RollPitchYaw,
    Simulator,
    StartMeshcat,
)

from common import (
    TOL,
    Arm,
    Q_HOME,
    add_arm_controller,
    add_visualizer,
    build_scene,
    initialize,
)
from cartesian_routine import CartesianRoutine, Target, Wait



def pose(x, y, z, yaw=0.0):
    return RigidTransform(RollPitchYaw(np.pi, 0, yaw), [x, y, z])


ROUTINE = [
    Target(pose(0.55, 0.0, 0.35), speed=0.2, zone=0.0),  # approach, stop
    Wait(0.5),
    Target(pose(0.55, 0.0, 0.25), speed=0.1, zone=0.0),  # slow plunge
    Target(pose(0.55, 0.2, 0.25), speed=0.25, zone=0.05),  # fly-by corners
    Target(pose(0.70, 0.2, 0.25, yaw=0.5), speed=0.25, zone=0.05),
    Target(pose(0.70, -0.2, 0.25, yaw=-0.5), speed=0.4, zone=0.05),
    Target(pose(0.55, -0.2, 0.25), speed=0.25, zone=0.05),
    Target(pose(0.55, 0.0, 0.25), speed=0.25, zone=0.0),  # back, stop
    Wait(0.5),
    Target(pose(0.55, 0.0, 0.35), speed=0.1, zone=0.0),  # retract
]


def main(fast=False, timeout=30.0):
    meshcat = StartMeshcat()
    arm = Arm("iiwa", None, RigidTransform(), Q_HOME)
    builder, plant, scene_graph = build_scene([arm])
    X_desired = add_arm_controller(builder, plant, arm)

    routine = builder.AddNamedSystem(
        "routine", CartesianRoutine(
            ROUTINE, a_max=1.0, w_max=1.0, meshcat=meshcat, name="iiwa", tolerance=TOL
        )
    )
    start = builder.AddSystem(ConstantValueSource(AbstractValue.Make(True)))
    builder.Connect(start.get_output_port(), routine.GetInputPort("start"))
    builder.Connect(arm.tool_pose.get_output_port(), routine.GetInputPort("current_rt"))
    builder.Connect(routine.GetOutputPort("output_rt"), X_desired)
    # reference_rt left unconnected: the routine is in world frame

    visualizer = add_visualizer(builder, scene_graph, meshcat)
    diagram = builder.Build()

    simulator = Simulator(diagram)
    initialize(diagram, simulator.get_mutable_context(), plant, [arm])
    simulator.set_target_realtime_rate(0.0 if fast else 1.0)
    visualizer.StartRecording()

    done = routine.GetOutputPort("path_done")
    routine_ctx = routine.GetMyContextFromRoot(simulator.get_context())
    t = 0.0
    while t < timeout and not done.Eval(routine_ctx):
        t += 0.1
        simulator.AdvanceTo(t)

    visualizer.PublishRecording()
    if done.Eval(routine_ctx):
        print(f"Routine done at t = {t:.1f} s")
    else:
        print(f"Routine not done after {timeout:.0f} s")
    return done.Eval(routine_ctx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="don't wait for real time")
    args = parser.parse_args()
    main(fast=args.fast)
    if not args.fast:
        input("Press Enter to quit (the recording stays playable in Meshcat until then)")
