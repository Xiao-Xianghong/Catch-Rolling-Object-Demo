"""Isaac Sim device on a private virtual CAN channel speaking PiPER commands."""

import struct
import sys
from pathlib import Path
from uuid import uuid4

import numpy as np
from isaacsim.core.prims import Articulation, RigidPrim
from scipy.spatial.transform import Rotation

from rolling_catch_scene import ARM

dependencies = str(Path(__file__).resolve().parents[1] / "third_party/python")
sys.path.insert(0, dependencies)
try:
    import can
    from pyAgxArm import AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config
finally:
    sys.path.remove(dependencies)

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
JAWS = ("gripper_joint1", "gripper_joint2")
TCP_LENGTH = 0.121  # Inside the finger pads, whose collision tips reach 0.136 m.
ARM_MAX_RATE = np.deg2rad([180, 195, 180, 225, 225, 225])
JOINT_FRAME_IDS = (0x155, 0x156, 0x157)
GRIPPER_FRAME_ID = 0x159


class PiperSimBridge:
    def __init__(self, world=None):
        self.robot = Articulation(ARM, name="piper", reset_xform_properties=False)
        if world is not None:
            world.scene.add(self.robot)
        self.tool = RigidPrim(ARM + "/gripper_base", name="gripper_base", reset_xform_properties=False)
        self.channel = f"rolling-catch-{uuid4().hex}"
        config = create_agx_arm_config(
            robot=ArmModel.PIPER, firmeware_version=PiperFW.DEFAULT, interface="virtual",
            channel=self.channel, enable_check_can=False,
        )
        self.arm_api = AgxArmFactory.create_arm(config)
        self.gripper_api = self.arm_api.init_effector(self.arm_api.OPTIONS.EFFECTOR.AGX_GRIPPER)
        self.bus = None

    def initialize(self):
        self.robot.initialize()
        self.tool.initialize()
        self.arm = np.array([self.robot.get_dof_index(joint) for joint in ARM_JOINTS])
        self.jaws = np.array([self.robot.get_dof_index(joint) for joint in JAWS])
        self.robot.set_gains(
            kps=np.array([[780, 760, 650, 290, 260, 140]]),
            kds=np.array([[45, 40, 36, 15, 12, 7]]), joint_indices=self.arm,
        )
        self.robot.set_max_joint_velocities(ARM_MAX_RATE[None, :], joint_indices=self.arm)
        self.bus = can.Bus(channel=self.channel, interface="virtual")
        self.arm_api.connect(start_read_thread=False)
        self.joint_pairs = {}
        self.frame_counts = {"joint": 0, "gripper": 0}
        print("PIPER_SDK_READY transport=virtual-can model=piper", flush=True)

    def apply_commands(self):
        while (frame := self.bus.recv(timeout=0)) is not None:
            if frame.arbitration_id in JOINT_FRAME_IDS:
                self.joint_pairs[frame.arbitration_id] = struct.unpack(">ii", frame.data)
                if len(self.joint_pairs) == len(JOINT_FRAME_IDS):
                    mdeg = [angle for frame_id in JOINT_FRAME_IDS for angle in self.joint_pairs[frame_id]]
                    self.robot.set_joint_position_targets(np.deg2rad([mdeg]) / 1000, joint_indices=self.arm)
                    self.joint_pairs.clear()
                    self.frame_counts["joint"] += 1
            elif frame.arbitration_id == GRIPPER_FRAME_ID:
                width_um, force_mn, status, _ = struct.unpack(">iHBB", frame.data)
                if status == 1:
                    half_width = width_um / 2e6
                    self.robot.set_max_efforts(np.full((1, 2), force_mn / 1000), joint_indices=self.jaws)
                    self.robot.set_joint_position_targets(
                        np.array([[half_width, -half_width]]), joint_indices=self.jaws
                    )
                    self.frame_counts["gripper"] += 1

    def joint_angles(self):
        return np.asarray(self.robot.get_joint_positions(joint_indices=self.arm))[0]

    def gripper_width(self):
        joints = np.asarray(self.robot.get_joint_positions(joint_indices=self.jaws))[0]
        return float(joints[0] - joints[1])

    def tcp(self):
        positions, quaternions = self.tool.get_world_poses()
        q = quaternions[0]
        return positions[0] + Rotation.from_quat(q[[1, 2, 3, 0]]).apply([0, 0, TCP_LENGTH])

    def close(self):
        self.arm_api.disconnect()
        if self.bus is not None:
            self.bus.shutdown()
            self.bus = None
