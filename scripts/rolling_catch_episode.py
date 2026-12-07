"""Shared release, sensing and outcome logic for the standalone and Play entry points."""

import random
from dataclasses import replace

import numpy as np
from isaacsim.core.prims import RigidPrim
from pxr import UsdGeom, UsdPhysics

from piper_sim_bridge import PiperSimBridge
from rolling_catch_policy import CatchPolicy, FINGERS
from rolling_catch_vision import RollingCamera
from rolling_catch_scene import OBJECTS, TABLE_EDGE, TABLE_Z, object_path


class Episode:
    def __init__(self, stage, *, seed=None, passive=False, world=None):
        self.stage = stage
        contact = {} if passive else {
            "track_contact_forces": True,
            "prepare_contact_sensors": False,
            "contact_filter_prim_paths_expr": [FINGERS],
            "max_contact_count": 64,
        }
        self.objects = {
            name: RigidPrim(object_path(name), name=name, reset_xform_properties=False, **contact)
            for name in OBJECTS
        }
        if world is not None:
            for obj in self.objects.values():
                world.scene.add(obj)
        self.rig = None if passive else PiperSimBridge(world)
        self.policy = None if passive else CatchPolicy(
            stage, self.rig.arm_api, self.rig.gripper_api, self.rig.tcp, self.rig.gripper_width
        )
        self.rng = random.Random(seed)
        self.vision = None

    def initialize(self, *, release_object=None):
        self.release_time = self.rng.uniform(2.0, 4.0)
        self.target = self.rng.choice(tuple(self.objects)) if release_object is None else release_object
        self.released = self.crossed = False
        self.fastest = 0.0
        self.intercept_ages = []
        self.gripper_phase = "opening"
        self.closure_samples = []
        for obj in self.objects.values():
            obj.initialize()
        if self.policy:
            self.rig.initialize()
            self.policy.reset()
            self.rig.apply_commands()
            self.vision = RollingCamera(self.stage)

    def arm_ready(self, now):
        if self.rig is None:
            return True
        self.policy.prepare()
        self.rig.apply_commands()
        if (self.policy.commanded is None or
                np.max(np.abs(self.rig.joint_angles() - self.policy.commanded)) >= .035):
            return False
        width = self.rig.gripper_width()
        if self.gripper_phase == "opening" and width >= .093:
            self.gripper_started = now
            self.gripper_phase = "measuring"
            self.closure_samples.append((0.0, width))
            self.rig.gripper_api.move_gripper_m(value=0.0, force=10.0)
            self.rig.apply_commands()
        elif self.gripper_phase == "measuring":
            if width < self.closure_samples[-1][1]:
                self.closure_samples.append((now - self.gripper_started, width))
            if width <= .018:
                self.policy.closure_samples = tuple(reversed(self.closure_samples))
                self.gripper_phase = "reopening"
                self.rig.gripper_api.move_gripper_m(value=.098, force=10.0)
                self.rig.apply_commands()
                print(f"GRIPPER_TIMING open_to_18mm={now-self.gripper_started:.3f}s", flush=True)
        return self.gripper_phase == "reopening" and width >= .093

    def close(self):
        if self.rig is not None:
            self.rig.close()
            self.policy.close()
        if self.vision is not None:
            self.vision.close()
            self.vision = None

    def positions(self):
        return {name: np.asarray(obj.get_world_poses()[0])[0].copy() for name, obj in self.objects.items()}

    def begin(self, vision_time=0.0):
        self.vision_time = vision_time
        self.start_positions = self.positions()

    def release(self, now):
        if now < self.release_time or self.released:
            return
        peg = self.stage.GetPrimAtPath(object_path(self.target) + "Peg")
        UsdPhysics.CollisionAPI(peg).GetCollisionEnabledAttr().Set(False)
        UsdGeom.Imageable(peg).MakeInvisible()
        self.released = True
        print(f"RELEASE t={now:.3f} object={self.target}", flush=True)

    def observe(self, now, preview=False):
        return self.vision.step(now + self.vision_time, preview)

    def control(self, now, preview=False):
        # Privileged state is for metrics only. The policy receives timestamped camera tracks.
        obj = self.objects[self.target]
        position = np.asarray(obj.get_world_poses()[0])[0]
        velocity = np.asarray(obj.get_linear_velocities())[0]
        self.fastest = max(self.fastest, float(np.linalg.norm(velocity)))
        if self.released and not self.crossed and position[0] <= TABLE_EDGE:
            self.crossed = True
            print(f"EDGE_CROSSED t={now:.3f} object={self.target}", flush=True)
        if self.policy:
            tracks = {name: replace(track, time=track.time - self.vision_time)
                      for name, track in self.observe(now, preview).items()}
            if self.policy.phase == "intercept" and self.policy.target in tracks:
                self.intercept_ages.append(now - tracks[self.policy.target].time)
            self.policy.step(now, tracks)
            self.rig.apply_commands()

    def finish(self):
        positions = self.positions()
        drift = max(np.linalg.norm(positions[name] - self.start_positions[name])
                    for name in self.objects if name != self.target)
        end = positions[self.target]
        outcome = "passive" if self.policy is None else self.policy.outcome
        print(f"EPISODE_RESULT outcome={outcome} released={self.released} crossed={self.crossed} "
              f"peak_speed={self.fastest:.3f} other_drift={drift:.4f} end_height={end[2]:.3f} "
              f"end_x={end[0]:.3f} table_height={TABLE_Z:.3f}", flush=True)
        if self.policy:
            contact = np.linalg.norm(self.objects[self.target].get_contact_force_matrix(dt=.004)[0], axis=-1)
            gt_secured = end[2] > TABLE_Z + OBJECTS[self.target]["d"] / 2 + .015 and np.all(contact > .1)
            print(f"VISION_EVALUATION frames={self.vision.frames} detected={self.policy.target} "
                  f"released={self.target} gt_secured={bool(gt_secured)}", flush=True)
            if self.intercept_ages:
                print(f"VISION_LATENCY age_p95_ms={1000 * np.percentile(self.intercept_ages, 95):.0f}",
                      flush=True)
        if self.rig is not None:
            counts = self.rig.frame_counts
            print(f"PIPER_SDK_COMMANDS joint={counts['joint']} gripper={counts['gripper']}", flush=True)
        return outcome
