"""Camera-driven interception with jaw-feedback grasp verification."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pxr import UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from piper_sim_bridge import ARM_JOINTS, ARM_MAX_RATE, TCP_LENGTH
from rolling_catch_scene import ARM, DT, INTERCEPT_X, TABLE_EDGE, TABLE_Z

FINGERS = [ARM + "/gripper_link1", ARM + "/gripper_link2"]
CONTROL_DT = 5 * DT
READY_X = INTERCEPT_X + .02
CLOSE_MIN_X = min(INTERCEPT_X, TABLE_EDGE + .022)
MAX_CLOSE_FRAME_AGE = .20


def rotation(q):
    return Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()


class Kinematics:
    """Evaluate the official USD joint frames and solve a grasp pose in world metres."""

    def __init__(self, stage):
        cache = UsdGeom.XformCache()
        base = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(ARM + "/base_link"))
        self.base_position = np.array(base.ExtractTranslation())
        self.base_rotation = rotation(base.ExtractRotationQuat())
        self.chain = []
        self.bounds = []
        for name in ARM_JOINTS:
            prim = stage.GetPrimAtPath(f"{ARM}/joints/{name}")
            joint = UsdPhysics.RevoluteJoint(prim)
            axis = np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())]
            self.chain.append((
                np.array(joint.GetLocalPos0Attr().Get()), rotation(joint.GetLocalRot0Attr().Get()),
                np.array(joint.GetLocalPos1Attr().Get()), rotation(joint.GetLocalRot1Attr().Get()).T,
                axis,
            ))
            self.bounds.append(np.deg2rad([joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]))
        fixed = UsdPhysics.FixedJoint(stage.GetPrimAtPath(ARM + "/joints/gripper_base_joint"))
        self.tool_rotation = rotation(fixed.GetLocalRot0Attr().Get()) @ rotation(fixed.GetLocalRot1Attr().Get()).T
        self.tool_offset = np.array(fixed.GetLocalPos0Attr().Get()) + self.tool_rotation @ (
            np.array([0, 0, TCP_LENGTH]) - np.array(fixed.GetLocalPos1Attr().Get())
        )
        self.lower, self.upper = np.array(self.bounds).T

    def pose(self, q):
        p, r = self.base_position, self.base_rotation
        axes, origins = [], []
        for angle, (p0, r0, p1, inverse_r1, axis) in zip(q, self.chain):
            origin = p + r @ p0
            r = r @ r0
            axes.append(r @ axis)
            origins.append(origin)
            r = r @ Rotation.from_rotvec(angle * axis).as_matrix() @ inverse_r1
            p = origin - r @ p1
        p = p + r @ self.tool_offset
        r = r @ self.tool_rotation
        axes = np.array(axes)
        linear = np.cross(axes, p - np.array(origins))
        return p, r, np.hstack((linear, axes)).T

    def solve(self, position, orientation, q, iterations=10):
        q = np.clip(q, self.lower + 0.002, self.upper - 0.002)
        for _ in range(iterations):
            p, r, jacobian = self.pose(q)
            linear = position - p
            angular = Rotation.from_matrix(orientation @ r.T).as_rotvec()
            if np.linalg.norm(linear) < 0.001 and np.linalg.norm(angular) < 0.015:
                break
            err = np.r_[linear, 0.2 * angular]
            jacobian[3:] *= 0.2
            dq = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + np.eye(6) * 0.0004, err)
            q = np.clip(q + np.clip(dq, -0.20, 0.20), self.lower + 0.002, self.upper - 0.002)
        return q


class CatchPolicy:
    def __init__(self, stage, arm_api, gripper_api, read_tcp, read_width):
        self.arm_api = arm_api
        self.gripper_api = gripper_api
        self.tcp = read_tcp
        self.width = read_width
        self.stage = stage
        self.heading = np.column_stack(([-.9063, 0, -.4226], [0, 1, 0], [.4226, 0, -.9063]))
        self.ready = np.array([READY_X, 0, TABLE_Z + .105])
        self.worker = None

    def reset(self):
        self.kinematics = Kinematics(self.stage)
        self.phase = "wait"
        self.outcome = "miss"
        self.target = None
        self.hold_since = None
        self.report_at = 0.0
        self.last_observation = None
        self.target_velocity = None
        self.target_acceleration_x = 0.0
        self.plan = None
        self.last_command_time = None
        self.commanded = None
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rolling-ik")
        seed = np.deg2rad([0, 50, -65, 0, 50, -90])
        self.ready_plan = self.worker.submit(self.kinematics.solve, self.ready, self.heading, seed, 90)
        self.gripper_api.move_gripper_m(value=.098, force=10.0)

    def prepare(self):
        if self.commanded is None and self.ready_plan.done():
            self.commanded = self.ready_plan.result()
            self.arm_api.move_j(self.commanded.tolist())
            print(f"ARM_READY_TARGET q={np.round(self.commanded, 3)}", flush=True)

    def close(self):
        if self.worker is not None:
            self.worker.shutdown(wait=False, cancel_futures=True)
            self.worker = None

    def move(self, position, now):
        if self.plan is not None and self.plan.done():
            goal = self.plan.result()
            if now - self.plan_time <= .14:
                gap = CONTROL_DT if self.last_command_time is None else min(.06, now - self.last_command_time)
                self.last_command_time = now
                rates = ARM_MAX_RATE * gap
                self.commanded += np.clip(goal - self.commanded, -rates, rates)
                self.arm_api.move_j(self.commanded.tolist())
            self.plan = None
        if self.plan is None:
            self.plan_time = now
            self.plan = self.worker.submit(self.kinematics.solve, position.copy(), self.heading, self.commanded.copy())

    def step(self, now, tracks):
        if self.phase in ("done", "miss"):
            return
        if self.phase == "wait":
            moving = [(name, track) for name, track in tracks.items()
                      if track.displacement > .008 and track.velocity[0] < -.065]
            if not moving:
                return
            self.target = max(moving, key=lambda item: item[1].displacement)[0]
            self.phase = "intercept"
            print(f"VISION_DETECTED t={now:.3f} object={self.target}", flush=True)

        track = tracks.get(self.target)
        # Short extrapolation uses the camera timestamp, including capture/processing latency.
        if track is not None:
            previous = self.last_observation
            if previous is None or track.time > previous.time:
                velocity = track.velocity.copy()
                if previous is not None:
                    gap = track.time - previous.time
                    if .032 <= gap <= .24:
                        # Weight the latest displacement so the fit responds
                        # to acceleration on the approach to the short edge window.
                        recent_x = (track.position[0] - previous.position[0]) / gap
                        velocity[0] = .25 * velocity[0] + .75 * recent_x if velocity[0] else recent_x
                        measured_ax = (velocity[0] - self.target_velocity[0]) / gap
                        self.target_acceleration_x = np.clip(measured_ax, -2.5, 0.0)
                self.target_velocity = np.clip(velocity, -1.5, 1.5)
                self.last_observation = track
            velocity = self.target_velocity
            age = now - track.time
            position = track.position + velocity * age
            position[0] += .5 * self.target_acceleration_x * age ** 2
            if self.phase == "intercept" and position[0] < TABLE_EDGE:
                self.phase = "miss"
                return

        if self.phase == "intercept":
            if track is None:
                return
            tcp = self.tcp()
            # Meet the observed rolling path near the table edge.
            until_intercept = np.clip((position[0] - INTERCEPT_X) / max(.12, -velocity[0]), 0, .28)
            desired = position + velocity * until_intercept
            desired[0] = INTERCEPT_X
            desired[2] = TABLE_Z + track.height / 2 + .007
            if now >= self.report_at:
                print(f"VISION_TRACK t={now:.3f} age={age:.3f} p={np.round(position, 3)} "
                      f"v={np.round(velocity, 3)} tcp={np.round(tcp, 3)}", flush=True)
                self.report_at = now + .15
            grasp_width = track.width
            times, openings = np.asarray(self.closure_samples).T
            close_lead = float(np.interp(grasp_width, openings, times))
            # Acceleration is estimated explicitly. Keep a short allowance for the control tick.
            lookahead = close_lead + .012
            closing_target = position + velocity * lookahead
            closing_target[0] += self.target_acceleration_x * lookahead * (age + .5 * lookahead)
            if (age < MAX_CLOSE_FRAME_AGE and velocity[0] < -.065
                    and abs(tcp[0] - INTERCEPT_X) < .012
                    and -.025 < closing_target[0] - tcp[0] < .009
                    and np.linalg.norm(desired[1:] - tcp[1:]) < .028):
                self.gripper_api.move_gripper_m(value=0.0, force=10.0)
                self.phase = "close"
                self.close_time = now
                self.grasp_height = desired[2]
                self.close_width = self.width()
                self.width_stable_since = now
                self.close_position = desired.copy()
                self.close_position[0] = np.clip(position[0] + velocity[0] * .10, CLOSE_MIN_X, READY_X)
                print(f"VISION_CLOSE t={now:.3f} age={age:.3f} p={np.round(position, 3)} "
                      f"tcp={np.round(tcp, 3)} width={grasp_width:.3f} close_s={close_lead:.3f}", flush=True)
            self.move(self.close_position if self.phase == "close" else desired, now)
        elif self.phase == "close":
            if track is not None:
                follow = position[:2] + np.clip(velocity[:2], -1.2, 1.2) * .07
                self.close_position[0] = follow[0]
                self.close_position[1] += .35 * (follow[1] - self.close_position[1])
                self.close_position[0] = np.clip(self.close_position[0], CLOSE_MIN_X, READY_X)
            self.move(self.close_position, now)
            width = self.width()
            if abs(width - self.close_width) > .002:
                self.close_width = width
                self.width_stable_since = now
            if now - self.close_time >= .12 and width < .010:
                self.phase = "miss"
            elif .010 <= width < .093 and now - self.width_stable_since >= .045:
                self.lift = self.tcp()
                self.phase = "lift"
                print(f"VISION_LIFT t={now:.3f} width={self.width():.3f}", flush=True)
        elif self.phase == "lift":
            self.lift[2] = min(self.lift[2] + .0025, self.grasp_height + .093)
            self.move(self.lift, now)
            tcp = self.tcp()
            visible = (track is not None and track.position[2] > self.grasp_height + .023
                       and np.linalg.norm(track.position - tcp) < .05)
            width = self.width()
            # The wrist can hide small props after contact. Once clear of the
            # table, a stable opening under a fully closed command confirms grip.
            held = tcp[2] > self.grasp_height + .043 and abs(width - self.close_width) < .006
            if held:
                if self.hold_since is None:
                    self.hold_since = now
                if now >= self.report_at:
                    print(f"GRIP_HOLD t={now:.3f} width={width:.3f} visible={visible} "
                          f"tcp={np.round(tcp, 3)}", flush=True)
                    self.report_at = now + .25
                if now - self.hold_since >= 1.0:
                    self.outcome = "caught"
                    self.phase = "done"
                    print(f"VISION_CAUGHT t={now:.3f} object={self.target}", flush=True)
            else:
                self.hold_since = None
