# DrakeRoutine

A [Drake](https://drake.mit.edu) `LeafSystem` that turns a list of Cartesian
targets into a tool path, in the style of an industrial robot controller
(similar to ABB `MoveL` with speed and zone data).

## Disclaimer

This project was written mostly with the help of AI. It is not affiliated with,
endorsed by, or supported by the Drake project, MIT, the Toyota Research
Institute, or KUKA. It is provided as is, and no support is guaranteed.

It has only been tested on Fedora Linux. Other distributions, macOS and Windows
may or may not work.

## Installation

```bash
git clone https://github.com/pnagels2004/DrakeRoutine.git
pip install drake numpy
```

There is no package to install: everything is in the single file
`cartesian_routine.py`. Copy it into your project, or add this repository's
folder to `PYTHONPATH`.

## Concepts

Each `Target` has a pose, a TCP speed, a zone radius and optionally its own acceleration and deceleration:

| Field   | Meaning |
|---------|---------|
| `pose`  | `RigidTransform` of the tool |
| `speed` | TCP speed [m/s] used while moving *to* this target (default `0.25`) |
| `zone`  | Blend radius [m]. `0` = fine point (the robot stops exactly at the pose); `r > 0` = fly-by (the corner is rounded from `r` before to `r` after the pose, without stopping) |
| `accel` | Optional acceleration [m/s²] while moving *to* this target. Default and cap: `a_max` |
| `decel` | Optional deceleration [m/s²] while moving *to* this target (e.g. stopping at it). Default and cap: `a_max` |

<img src="docs/target.svg" alt="Fine point vs. fly-by zone" width="560">

A `Wait(duration)` item makes the robot stop at the preceding target (even if
it has a zone) and hold still for `duration` seconds.

Zones are automatically reduced to at most half of each neighbouring segment.

## How the path is built

1. **Geometry**: straight lines between targets. Inside each zone the corner is
   replaced by a quadratic Bézier curve, tangent to both lines. Orientation is
   slerped with a smoothstep so the angular velocity ramps instead of jumping.
2. **Speed profile** along the arc length, limited by:
   - the programmed speed of the target being approached,
   - centripetal acceleration in corners (`v <= sqrt(a_max * radius)`),
   - the tool's angular speed (`w_max`),
   - linear acceleration (forward/backward pass, trapezoidal profile),

   with stops at fine points, before waits and at the end.
3. **Time sampling** into a Drake `PiecewisePose`.

## The `CartesianRoutine` system

```python
CartesianRoutine(routine, a_max, w_max, meshcat, name="path", moving_reference=False, tolerance=1e-4)
```

| Argument           | Meaning |
|--------------------|---------|
| `routine`          | list of `Target` and `Wait` items |
| `a_max`            | max linear and centripetal acceleration [m/s²] |
| `w_max`            | max angular speed of the tool [rad/s] |
| `meshcat`          | `Meshcat` instance used to draw the planned path (required) |
| `name`             | name of the path in Meshcat (`routine/<name>`) |
| `moving_reference` | if `True`, the reference frame is re-read every step instead of being frozen at planning time |
| `tolerance`        | how close (max element error of the pose matrix) the measured pose must be to the final pose for `path_done` (default `1e-4`) |

### Ports

| Port           | Direction | Type            | Description |
|----------------|-----------|-----------------|-------------|
| `start`        | input     | `bool`          | Rising to `True` starts the routine; going back to `False` resets it to idle |
| `stop`         | input     | `bool`          | Optional. While moving, `True` makes the tool slow down along its path at `a_max`; `path_done` goes high once it stands still. High together with `start` before moving: done without moving. Releasing it does not resume |
| `current_rt`   | input     | `RigidTransform`| Current tool pose; used as the start of the path and to detect arrival |
| `reference_rt` | input     | `RigidTransform`| Optional frame the targets are expressed in (identity if unconnected): the commanded pose is `X_W_tool = X_W_ref @ target`. Frozen at planning time unless `moving_reference=True` |
| `output_rt`    | output    | `RigidTransform`| Commanded tool pose |
| `path_done`    | output    | `bool`          | `True` once the plan (or the stop) has finished and the tool reached the final pose |

### State machine

`IDLE` → (`start`) → `PLANNING` → `MOVING` → `DONE`

`MOVING` → (`stop`) → `STOPPING` → `DONE`

The system updates every 4 ms. In `IDLE` and `PLANNING`, `output_rt` passes
through `current_rt`, so the robot holds its pose; from `MOVING` on it follows
the plan (or the stop trajectory), and in `DONE` it holds the final pose.

## Example

```python
import numpy as np
from pydrake.all import (
    AbstractValue, ConstantValueSource, DiagramBuilder, RigidTransform,
    RollPitchYaw, StartMeshcat,
)
from cartesian_routine import CartesianRoutine, Target, Wait

builder = DiagramBuilder()
meshcat = StartMeshcat()
R = RollPitchYaw(np.pi, 0, 0)

routine = [
    Target(RigidTransform(R, [0.5, 0.0, 0.3]), speed=0.2, zone=0.0),   # fine point
    Wait(1.0),
    Target(RigidTransform(R, [0.5, 0.2, 0.3]), speed=0.3, zone=0.05),  # fly-by
    Target(RigidTransform(R, [0.3, 0.2, 0.3]), speed=0.3, zone=0.05),
    Target(RigidTransform(R, [0.3, 0.0, 0.3]), speed=0.1),
]

routine_sys = builder.AddSystem(
    CartesianRoutine(routine, a_max=1.0, w_max=1.0, meshcat=meshcat, name="square")
)

# start: here always True, so the routine starts right away (use a sequencer or
# a state machine to start it later)
start = builder.AddSystem(ConstantValueSource(AbstractValue.Make(True)))
builder.Connect(start.get_output_port(), routine_sys.GetInputPort("start"))

# current_rt: the measured tool pose, e.g. from forward kinematics
builder.Connect(tool_pose_port, routine_sys.GetInputPort("current_rt"))

# output_rt: the commanded tool pose, into your IK / Cartesian controller
builder.Connect(routine_sys.GetOutputPort("output_rt"), controller_input_port)

# reference_rt left unconnected: the targets are in world frame
```

`tool_pose_port` and `controller_input_port` stand for ports of your own
diagram; `examples/common.py` shows a complete setup for a KUKA iiwa.

`ZonePath` can also be used on its own, without the `LeafSystem`:

```python
from cartesian_routine import Target, ZonePath

start_pose = RigidTransform(R, [0.4, 0.0, 0.4])  # where the tool is now
path = ZonePath([Target(start_pose), *routine], a_max=1.0, w_max=1.0)
traj = path.to_piecewise_pose()  # a Drake PiecewisePose
print(f"{path.duration():.2f} s")
```

The first item must be a `Target` with the start pose; its `speed` and `zone`
are ignored. The other items are the routine, as for `CartesianRoutine`.

## Examples

Both use a KUKA iiwa from `drake_models`, controlled by differential IK and an
inverse dynamics controller (see `examples/common.py`). Run them from the repo
root and open the Meshcat URL that is printed; add `--fast` to skip real-time
pacing (the run is recorded, so you can replay it in Meshcat afterwards).

The iiwa model comes from `drake_models`, which Drake downloads the first time
it is used, so the first run needs an internet connection.

- `python examples/single_iiwa.py`: one arm following a routine in world
  frame (fine points, fly-by corners, waits, different speeds).

  <img src="docs/single_iiwa.png" alt="single_iiwa example" width="400">

- `python examples/relative_iiwa.py`: arm A follows a small routine in world
  frame; arm B's routine is expressed in A's tool frame
  (`reference_rt` = A's tool pose, `moving_reference=True`), so B traces a
  square around A's tool while A keeps moving.

  <img src="docs/relative_iiwa.gif" alt="relative_iiwa example" width="560">

## Requirements

- Python ≥ 3.10 (uses `match`)
- [`drake`](https://pypi.org/project/drake/) (`pip install drake`)
- `numpy`

There are no automated tests; the two examples are the way to check that
everything works.

## License

DrakeRoutine is released under the [BSD 3-Clause License](LICENSE), the same
license as Drake. Drake, `drake_models` (including the KUKA iiwa model) and the
other dependencies keep their own licenses.
