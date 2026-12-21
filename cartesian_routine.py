"""Industrial-robot-style Cartesian paths in Drake (like ABB MoveL with zones).

Each target has a pose, a TCP speed and a zone radius:
  zone = 0     -> fine point: the robot stops exactly at the pose
  zone = r > 0 -> fly-by: the corner is rounded, starting r before the pose
                  and ending r after it, without stopping

The path is built in three steps:
  1. Geometry: straight lines between targets. Inside each zone the corner is
     replaced by a quadratic Bezier curve (tangent to both lines, so the
     velocity direction is continuous).
  2. Speed profile along the arc length, limited by
       - the programmed speed of the target being approached (as on ABB),
       - centripetal acceleration in the corners: v <= sqrt(a_max * radius),
       - angular speed of the tool,
       - linear acceleration and deceleration (forward/backward pass,
         trapezoidal profile): the target's accel/decel if given, else a_max,
         and never more than a_max,
     and stopping at fine points and at the end.
  3. Time-sampling into a Drake PiecewisePose.

A Wait(seconds) item in the target list makes the robot stop at the target
before it (even if that target has a zone) and hold still for that long.
"""

from dataclasses import dataclass
from enum import Enum
import numpy as np
from pydrake.math import RigidTransform, RotationMatrix
from pydrake.trajectories import PiecewisePose, PiecewiseQuaternionSlerp
from pydrake.all import LeafSystem, Quaternion, Value, AbstractValue, Meshcat, Rgba
import copy


@dataclass
class Target:
    pose: RigidTransform
    speed: float = 0.25  # [m/s] TCP speed used while moving TO this target
    zone: float = 0.0  # [m] blend radius; 0 = fine point (stop)
    # [m/s^2] speeding up / slowing down while moving TO this target.
    # None = use a_max; values above a_max are capped at a_max.
    accel: float | None = None
    decel: float | None = None

    def __post_init__(self):
        for name in ("accel", "decel"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"Target.{name} must be > 0, got {value}")


@dataclass
class Wait:
    duration: float  # [s] hold still at the previous target


def _resolve(value, a_max):
    """Per-target acceleration: a_max when not given, and at most a_max."""
    return a_max if value is None else min(value, a_max)


def _slerp(R0, R1, u):
    return RotationMatrix(PiecewiseQuaternionSlerp([0.0, 1.0], [R0, R1]).orientation(u))


def _angle(R0, R1):
    return (R0.inverse() @ R1).ToAngleAxis().angle()


class _Motion:
    """One continuous motion between stops (no Wait items inside)."""

    def __init__(self, targets, a_max=1.0, w_max=1.0, ds=1e-3):
        """targets: list of Target; the first one is the start pose (its speed/zone are ignored).
        a_max: [m/s^2] max linear (and centripetal) acceleration
        w_max: [rad/s] max angular speed of the tool
        ds:    [m] arc-length resolution of the speed profile
        """
        assert len(targets) >= 2
        self.targets = targets
        self.a_max, self.w_max, self.ds = a_max, w_max, ds
        self._build_geometry()
        self._build_speed_profile()

    # ---------- 1. geometry ----------
    def _build_geometry(self):
        T = self.targets
        P = [t.pose.translation() for t in T]
        R = [t.pose.rotation() for t in T]
        n = len(T)
        seg_len = [np.linalg.norm(P[i + 1] - P[i]) for i in range(n - 1)]

        # Effective zone per corner: at most half of each neighbouring segment
        # (ABB does a similar automatic reduction).
        r = [0.0] * n
        for i in range(1, n - 1):
            r[i] = min(T[i].zone, 0.5 * seg_len[i - 1], 0.5 * seg_len[i])

        def on_seg(i, d):
            """Point and orientation at distance d along segment i (P[i] -> P[i+1]).
            Orientation uses a smoothstep in the segment fraction, so the tool's
            angular velocity ramps up/down instead of jumping at the targets."""
            u = d / seg_len[i] if seg_len[i] > 1e-12 else 1.0
            u_rot = 3 * u**2 - 2 * u**3
            return P[i] + u * (P[i + 1] - P[i]), _slerp(R[i], R[i + 1], u_rot)

        # Densely sample the whole path, keeping for each sample:
        # position, orientation, speed limit (programmed + corner limit),
        # and the acceleration / deceleration of the target being approached
        pts, rots, vlim, acc, dec = [], [], [], [], []

        def add(p, Rm, v, target):
            pts.append(p)
            rots.append(Rm)
            vlim.append(v)
            acc.append(_resolve(target.accel, self.a_max))
            dec.append(_resolve(target.decel, self.a_max))

        for i in range(n - 1):
            v_prog = T[i + 1].speed
            d0 = r[i]  # line starts after the previous zone
            d1 = seg_len[i] - r[i + 1]  # and ends where the next zone begins
            # Straight part
            # At least 3 samples: with only the two (stopped) end points a very
            # short segment would get zero speed and a near-infinite duration
            m = max(3, int(np.ceil((d1 - d0) / self.ds)) + 1)
            for d in np.linspace(d0, d1, m):
                if pts and np.linalg.norm(on_seg(i, d)[0] - pts[-1]) < 1e-12:
                    continue
                add(*on_seg(i, d), v_prog, T[i + 1])
            # Blend into the next segment
            if i + 1 < n - 1 and r[i + 1] > 1e-9:
                A, RA = on_seg(i, seg_len[i] - r[i + 1])
                B, RB = P[i + 1], R[i + 1]
                C, RC = on_seg(i + 1, r[i + 1])
                v_next = T[i + 2].speed
                # Approx. length of the Bezier curve to pick the sample count
                m = max(4, int(np.ceil(2 * r[i + 1] / self.ds)))
                for u in np.linspace(0, 1, m)[1:]:
                    p = (1 - u) ** 2 * A + 2 * u * (1 - u) * B + u**2 * C
                    d1p = 2 * (1 - u) * (B - A) + 2 * u * (C - B)
                    d2p = 2 * (A - 2 * B + C)
                    sp = np.linalg.norm(d1p)
                    k = np.linalg.norm(np.cross(d1p, d2p)) / max(
                        sp**3, 1e-12
                    )  # curvature
                    v_corner = np.sqrt(self.a_max / k) if k > 1e-9 else np.inf
                    # Orientation: mix the incoming and outgoing segment orientations
                    # (distances match the Bezier's own projection on both lines,
                    #  so the angular velocity is continuous at the zone edges)
                    R_in = on_seg(i, seg_len[i] - r[i + 1] * (1 - u) ** 2)[1]
                    R_out = on_seg(i + 1, r[i + 1] * u**2)[1]
                    Rm = _slerp(R_in, R_out, 3 * u**2 - 2 * u**3)
                    add(
                        p,
                        Rm,
                        min(max(v_prog, v_next) if u > 0.5 else v_prog, v_corner),
                        T[i + 2] if u > 0.5 else T[i + 1],
                    )

        self.pts = np.array(pts)
        self.rots = rots
        self.vlim = np.array(vlim)
        self.acc = np.array(acc)
        self.dec = np.array(dec)
        steps = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(steps)])

        # Indices where the robot must stop: start, end and fine points
        self.stop_idx = {0, len(pts) - 1}
        for i in range(1, n - 1):
            if r[i] <= 1e-9:
                self.stop_idx.add(
                    int(np.argmin(np.linalg.norm(self.pts - P[i], axis=1)))
                )

    # ---------- 2. speed profile ----------
    def _build_speed_profile(self):
        N = len(self.s)
        v = self.vlim.copy()
        # Angular speed limit: v <= w_max * ds / dtheta
        for k in range(N - 1):
            dth = _angle(self.rots[k], self.rots[k + 1])
            dsk = self.s[k + 1] - self.s[k]
            if dth > 1e-12:
                v[k] = min(v[k], self.w_max * dsk / dth)
                v[k + 1] = min(v[k + 1], self.w_max * dsk / dth)
        for k in self.stop_idx:
            v[k] = 0.0
        # Forward pass (acceleration), backward pass (deceleration).
        # Step k -> k+1 uses the limits of sample k+1 (the segment moved through).
        for k in range(N - 1):
            dsk = self.s[k + 1] - self.s[k]
            v[k + 1] = min(v[k + 1], np.sqrt(v[k] ** 2 + 2 * self.acc[k + 1] * dsk))
        for k in range(N - 2, -1, -1):
            dsk = self.s[k + 1] - self.s[k]
            v[k] = min(v[k], np.sqrt(v[k + 1] ** 2 + 2 * self.dec[k + 1] * dsk))
        self.v = v
        # Time at each sample (trapezoidal rule on 1/v, v is linear-in-s^2 per step)
        dt = np.diff(self.s) / np.maximum(0.5 * (v[:-1] + v[1:]), 1e-9)
        self.t = np.concatenate([[0.0], np.cumsum(dt)])

    # ---------- 3. time sampling ----------
    def duration(self):
        return self.t[-1]

    def sample(self, dt):
        """Poses at (roughly) uniform times from 0 to duration()."""
        ts = np.linspace(0.0, self.t[-1], max(2, int(np.ceil(self.t[-1] / dt)) + 1))
        # Sample index of each time (dense, so nearest-neighbour + local lerp is enough)
        poses = []
        for tq in ts:
            k = min(np.searchsorted(self.t, tq, side="right") - 1, len(self.t) - 2)
            # Constant acceleration within one path step: s = v0*tau + a*tau^2/2
            v0, v1 = self.v[k], self.v[k + 1]
            dsk = self.s[k + 1] - self.s[k]
            a = (v1**2 - v0**2) / (2 * dsk)
            tau = tq - self.t[k]
            u = np.clip((v0 * tau + 0.5 * a * tau**2) / dsk, 0.0, 1.0)
            p = (1 - u) * self.pts[k] + u * self.pts[k + 1]
            Rm = _slerp(self.rots[k], self.rots[k + 1], u)
            poses.append(RigidTransform(Rm, p))
        return ts, poses


class ZonePath:
    def __init__(self, targets, a_max=1.0, w_max=1.0, ds=1e-3):
        """targets: list of Target and Wait items; the first item must be a Target
        (the start pose, its speed/zone are ignored).
        a_max: [m/s^2] max linear (and centripetal) acceleration
        w_max: [rad/s] max angular speed of the tool
        ds:    [m] arc-length resolution of the speed profile
        """
        assert targets and isinstance(
            targets[0], Target
        ), "first item must be the start Target"
        # Split into ("move", [targets]) and ("wait", seconds) pieces.
        # The last target before a Wait ends a motion, so the robot stops there.
        self.pieces = []
        chunk = [targets[0]]
        for item in targets[1:]:
            if isinstance(item, Wait):
                if len(chunk) > 1:
                    self.pieces.append(("move", _Motion(chunk, a_max, w_max, ds)))
                    chunk = [chunk[-1]]
                if self.pieces and self.pieces[-1][0] == "wait":
                    self.pieces[-1] = ("wait", self.pieces[-1][1] + item.duration)
                else:
                    self.pieces.append(("wait", item.duration))
            elif isinstance(item, Target):
                chunk.append(item)
            else:
                raise TypeError(f"expected Target or Wait, got {type(item).__name__}")
        if len(chunk) > 1:
            self.pieces.append(("move", _Motion(chunk, a_max, w_max, ds)))
        self.start_pose = targets[0].pose

    def duration(self):
        return sum(p.duration() if kind == "move" else p for kind, p in self.pieces)

    def to_piecewise_pose(self, start_time=0.0, dt=0.01):
        """Sample in time and return a PiecewisePose (cubic positions, slerp orientation)."""
        times, poses = [0.0], [self.start_pose]
        for kind, piece in self.pieces:
            t0 = times[-1]
            if kind == "move":
                ts, ps = piece.sample(dt)
            else:  # hold the last pose, sampled so the spline stays flat
                n = max(2, int(np.ceil(piece / dt)) + 1)
                ts, ps = np.linspace(0.0, piece, n), [poses[-1]] * n
            times += list(t0 + ts[1:])  # first sample equals the previous end
            poses += ps[1:]
        if len(times) == 1:  # nothing to do: stand still briefly
            times, poses = [0.0, dt], [self.start_pose] * 2
        return PiecewisePose.MakeCubicLinearWithEndLinearVelocity(
            [start_time + t for t in times], poses, np.zeros(3), np.zeros(3)
        )


class _Shared:
    """Holds an object that is never modified, so copies can share it.

    Drake copies the whole abstract state on every update event; for a
    long PiecewisePose that deep copy dominated the run time.
    """

    def __init__(self, obj):
        self.obj = obj

    def __deepcopy__(self, memo):
        return self


class RoutineState(Enum):
    IDLE = 0
    PLANNING = 1
    MOVING = 2
    DONE = 3
    STOPPING = 4


def _stop_trajectory(plan, t0, a_max, dt=0.004):
    """Stop along `plan` from time t0: same path, tool speed falling at a_max.

    Time-scales the plan: the plan time tau advances at rate sigma <= 1, chosen
    so the tool speed drops by a_max*dt every step until it reaches zero.
    """
    v = np.linalg.norm(plan.GetVelocity(t0)[3:])
    tau, times, poses = t0, [t0], [plan.GetPose(t0)]
    while v > 0.0 and tau < plan.end_time():
        v = max(v - a_max * dt, 0.0)
        v_plan = np.linalg.norm(plan.GetVelocity(tau)[3:])
        if v_plan < 1e-9:  # the plan itself is at rest here
            break
        tau = min(tau + min(1.0, v / v_plan) * dt, plan.end_time())
        times.append(times[-1] + dt)
        poses.append(plan.GetPose(tau))
    if len(times) < 2:  # already standing still
        times, poses = [t0, t0 + dt], [poses[0]] * 2
    return PiecewisePose.MakeCubicLinearWithEndLinearVelocity(
        times,
        poses,
        plan.GetVelocity(t0)[3:] if len(poses) > 2 else np.zeros(3),
        np.zeros(3),
    )


class CartesianRoutine(LeafSystem):
    """
    Makes a path out of list of targets. This can include speeds, zones, and waits.
    This path can be in world frame, or relative to a frame which is held constant
    internally after the planning step. Or when moving reference is true, the
    relative frame is updated every step

    Setting the `stop` input high while moving makes the tool slow down along
    its path at a_max; `path_done` goes high once it stands still. With `start` and
    `stop` both high before moving, it goes to done without moving. Releasing
    `stop` does not resume: set `start` low and high again to rerun.
    """

    def __init__(
        self,
        routine: list,
        a_max: float,
        w_max: float,
        meshcat: Meshcat,
        name: str = "path",
        moving_reference: bool = False,
        tolerance: float = 1e-4,
    ):
        super().__init__()
        self.routine = routine
        self.meshcat = meshcat
        self.name = name
        self.moving_reference = moving_reference
        self.tolerance = tolerance  # max pose-matrix error to count as arrived
        self.a_max = a_max
        self.w_max = w_max

        self.start = self.DeclareAbstractInputPort("start", Value(False))

        self.current_rt = self.DeclareAbstractInputPort(
            "current_rt", Value(RigidTransform())
        )

        self.reference_rt = self.DeclareAbstractInputPort(
            "reference_rt", Value(RigidTransform())
        )

        self.stop = self.DeclareAbstractInputPort("stop", Value(False))

        self.output_rt = self.DeclareAbstractOutputPort(
            "output_rt",
            lambda: Value(RigidTransform()),
            self.OutputRt,
            prerequisites_of_calc={self.all_state_ticket()},
        )

        self.path_done = self.DeclareAbstractOutputPort(
            "path_done",
            lambda: Value(False),
            self.Done,
            prerequisites_of_calc={self.all_state_ticket()},
        )

        # Placeholder; the real plan is built from the current pose when started
        traj = ZonePath([Target(RigidTransform())]).to_piecewise_pose(0.0)

        self.arrived_state = self.DeclareAbstractState(Value(False))
        # Reference frame frozen at planning time (used when moving_reference is False)
        self.offset_state = self.DeclareAbstractState(Value(RigidTransform()))
        self.state = self.DeclareAbstractState(AbstractValue.Make(RoutineState.IDLE))
        self.plan = self.DeclareAbstractState(AbstractValue.Make(_Shared(traj)))

        self.DeclarePeriodicUnrestrictedUpdateEvent(0.004, 0, self.Update)

    def _live_reference(self, context):
        return (
            self.reference_rt.Eval(context)
            if self.reference_rt.HasValue(context)
            else RigidTransform()
        )

    def _reference(self, context):
        """X_W_ref: the frame the plan is expressed in."""
        if self.moving_reference:
            return self._live_reference(context)
        return context.get_abstract_state(int(self.offset_state)).get_value()

    def OutputRt(self, context, output):
        state = context.get_abstract_state(int(self.state)).get_value()
        plan = context.get_abstract_state(int(self.plan)).get_value().obj

        # While moving, and after finishing (hold the final pose instead of
        # chasing the measured pose, which would drift)
        if state in (RoutineState.MOVING, RoutineState.STOPPING, RoutineState.DONE):
            context_t = context.get_time()
            planned_rt = plan.GetPose(context_t)
            rt = self._reference(context) @ planned_rt

        else:
            rt = (
                self.current_rt.Eval(context)
                if self.current_rt.HasValue(context)
                else RigidTransform()
            )

        output.set_value(rt)

    def Done(self, context, output):
        state = context.get_abstract_state(int(self.state)).get_value()
        if state == RoutineState.DONE:
            output.set_value(True)
        else:
            output.set_value(False)

    def VisualizePath(
        self,
        traj,
        meshcat,
        name,
        n_samples=200,
        frame_every=0.5,
        frame_length=0.01,
        rgba=Rgba(1, 1, 1, 0.8),
    ):
        # SetLine needs a 3xN array of points, so sample the trajectory
        ts = np.linspace(traj.start_time(), traj.end_time(), n_samples)
        pts = np.column_stack([traj.GetPose(t).translation() for t in ts])

        meshcat.Delete("routine/" + name)  # clear an older version of this path
        meshcat.SetLine("routine/" + name + "/line", pts, line_width=2.0, rgba=rgba)

        # Small x/y/z axes (red/green/blue) every frame_every seconds
        if frame_every:
            colors = [Rgba(1, 0, 0, 1), Rgba(0, 1, 0, 1), Rgba(0, 0, 1, 1)]
            for i, t in enumerate(
                np.arange(traj.start_time(), traj.end_time(), frame_every)
            ):
                frame = f"routine/{name}/frames/{i}"
                for axis, color in enumerate(colors):
                    tip = np.zeros(3)
                    tip[axis] = frame_length
                    meshcat.SetLine(
                        f"{frame}/{'xyz'[axis]}",
                        np.column_stack([np.zeros(3), tip]),
                        line_width=2.0,
                        rgba=color,
                    )
                meshcat.SetTransform(frame, traj.GetPose(t))

    def _arrived(self, context, plan, current_rt):
        """Plan finished and the measured pose is at its end pose."""
        # Plan times are absolute, so compare against its end time directly
        end_frame = self._reference(context) @ plan.GetPose(plan.end_time())
        return context.get_time() >= plan.end_time() and end_frame.IsNearlyEqualTo(
            current_rt, self.tolerance
        )

    def Update(self, context, state):
        start = self.start.Eval(context) if self.start.HasValue(context) else False
        stop = self.stop.Eval(context) if self.stop.HasValue(context) else False
        mode = context.get_abstract_state(int(self.state)).get_value()
        current_rt = self.current_rt.Eval(context)
        plan = context.get_abstract_state(int(self.plan)).get_value().obj

        match mode:
            case RoutineState.IDLE:
                if start and stop:
                    # Stopped before moving: hold the current pose and report done
                    X_W_ref = self._live_reference(context)
                    state.get_mutable_abstract_state(int(self.offset_state)).set_value(
                        X_W_ref
                    )
                    hold = ZonePath([Target(X_W_ref.inverse() @ current_rt)])
                    state.get_mutable_abstract_state(int(self.plan)).set_value(
                        _Shared(hold.to_piecewise_pose(context.get_time()))
                    )
                    state.get_mutable_abstract_state(int(self.state)).set_value(
                        RoutineState.DONE
                    )
                elif start:
                    state.get_mutable_abstract_state(int(self.state)).set_value(
                        RoutineState.PLANNING
                    )

            case RoutineState.PLANNING:
                X_W_ref = self._live_reference(context)
                state.get_mutable_abstract_state(int(self.offset_state)).set_value(
                    X_W_ref
                )
                # Plan in the reference frame: start from the current pose expressed there
                targets = [Target(X_W_ref.inverse() @ current_rt), *self.routine]
                path = ZonePath(targets, a_max=self.a_max, w_max=self.w_max)
                context_t = context.get_time()
                traj = path.to_piecewise_pose(context_t)
                self.VisualizePath(traj, self.meshcat, self.name)
                # The path is drawn in the reference frame; place it in the world
                self.meshcat.SetTransform("routine/" + self.name, X_W_ref)
                state.get_mutable_abstract_state(int(self.plan)).set_value(
                    _Shared(traj)
                )

                state.get_mutable_abstract_state(int(self.state)).set_value(
                    RoutineState.MOVING
                )

            case RoutineState.MOVING:
                if stop:
                    # Decelerate along the current path, then report done
                    stop_traj = _stop_trajectory(plan, context.get_time(), self.a_max)
                    state.get_mutable_abstract_state(int(self.plan)).set_value(
                        _Shared(stop_traj)
                    )
                    state.get_mutable_abstract_state(int(self.state)).set_value(
                        RoutineState.STOPPING
                    )
                elif self._arrived(context, plan, current_rt):
                    state.get_mutable_abstract_state(int(self.state)).set_value(
                        RoutineState.DONE
                    )

            case RoutineState.STOPPING:
                if self._arrived(context, plan, current_rt):
                    state.get_mutable_abstract_state(int(self.state)).set_value(
                        RoutineState.DONE
                    )

        if not start and mode != RoutineState.IDLE:
            state.get_mutable_abstract_state(int(self.state)).set_value(
                RoutineState.IDLE
            )
            self.meshcat.Delete("routine/" + self.name)
