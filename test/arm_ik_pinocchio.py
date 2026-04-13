#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Pinocchio-based dual-arm IK node for Televuer.

Requirements collected from the user conversation:
1. Reuse the current VR pose topics and publish `/ik/dual_arm_q14`.
2. Prefer quaternion wrist input to avoid Euler discontinuities.
3. Keep left/right arm behavior symmetric for mirrored motions.
4. Make the solved posture more human-like, especially around elbow and forearm twist.
5. Reduce weird path changes during motions like "arms open -> chest -> naturally down".
6. Avoid getting stuck near joint limits; when necessary, relax orientation tracking instead of
   forcing awkward poses.
7. Add a light weighted moving average on the final q14 output to reduce fine-grained jitter.
8. Keep useful debug topics for target pose, FK pose, and pose error.

This file is intentionally independent from `test/arm_ik.py` so the Pinocchio solver can be
evaluated side by side with the current finite-difference solver.
"""

import math
import os
import sys
import time
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Float64MultiArray

try:
    import pinocchio as pin
except Exception as exc:  # pragma: no cover - import availability depends on runtime env
    pin = None
    PINOCCHIO_IMPORT_ERROR = exc
else:
    PINOCCHIO_IMPORT_ERROR = None


# =========================
# Topics
# =========================
INPUT_TOPIC_LEFT = "/vr/left_wrist/xyz_rpy"
INPUT_TOPIC_RIGHT = "/vr/right_wrist/xyz_rpy"
INPUT_TOPIC_LEFT_QUAT = "/vr/left_wrist/xyz_quat"
INPUT_TOPIC_RIGHT_QUAT = "/vr/right_wrist/xyz_quat"
OUTPUT_TOPIC_Q14 = "/ik/dual_arm_q14"

DEBUG_TARGET_TOPIC_LEFT = "/debug/pin_ik/left_target_xyz_quat"
DEBUG_TARGET_TOPIC_RIGHT = "/debug/pin_ik/right_target_xyz_quat"
DEBUG_FK_TOPIC_LEFT = "/debug/pin_ik/left_fk_xyz_quat"
DEBUG_FK_TOPIC_RIGHT = "/debug/pin_ik/right_fk_xyz_quat"
DEBUG_ERR_TOPIC_LEFT = "/debug/pin_ik/left_err_pos_rotvec"
DEBUG_ERR_TOPIC_RIGHT = "/debug/pin_ik/right_err_pos_rotvec"

# =========================
# Runtime config
# =========================
CTRL_HZ = 60.0
TARGET_STALE_SEC = 0.30
INPUT_RPY_IN_DEG = False
BASE_LINK_NAME = "Trunk"

# Upstream `tv_wrapper.py` is assumed to have already applied static frame alignment.
LEFT_INPUT_RPY_SIGN = np.array([1.0, 1.0, 1.0], dtype=np.float64)
RIGHT_INPUT_RPY_SIGN = np.array([1.0, 1.0, 1.0], dtype=np.float64)
LEFT_INPUT_FRAME_RPY_OFFSET = (0.0, 0.0, 0.0)
RIGHT_INPUT_FRAME_RPY_OFFSET = (0.0, 0.0, 0.0)

# =========================
# Target / command smoothing
# =========================
POS_TAU = 0.08
ROT_TAU = 0.12
MAX_POS_STEP = 0.022
MAX_ROT_STEP = 0.18
POS_DEADBAND = 0.0015
ROT_DEADBAND = math.radians(0.8)

JOINT_CMD_TAU = 0.08
JOINT_MAX_STEP = 0.060
JOINT_DEADBAND = math.radians(0.12)
WEIGHTED_JOINT_FILTER_WEIGHTS = np.array([0.5, 0.3, 0.2], dtype=np.float64)

# =========================
# IK parameters
# =========================
PIN_IK_ITERS = 12
PIN_IK_DAMPING = 0.045
PIN_POS_WEIGHT = 1.0
PIN_ROT_WEIGHT = 0.70
PIN_STEP_LIMIT = 0.10

ROT_WEIGHT_MIN_SCALE = 0.12
ROT_REACH_RELAX_START = 0.40
ROT_REACH_RELAX_END = 0.82
ROT_LIMIT_MARGIN_FULL = 0.22

NULLSPACE_GAIN = 0.08
POSTURE_WEIGHTS_ARM = np.array([1.0, 1.15, 0.65, 0.90, 0.25, 0.22, 0.18], dtype=np.float64)
TRAJ_CONTINUITY_GAIN = 0.16
TRAJ_CONTINUITY_WEIGHTS_ARM = np.array([0.50, 0.60, 0.35, 1.60, 0.45, 1.05, 0.95], dtype=np.float64)
TWIST_GUIDE_GAIN = 0.18
TWIST_POSTURE_WEIGHTS_ARM = np.array([0.0, 0.0, 0.10, 2.20, 0.35, 1.50, 1.15], dtype=np.float64)
JOINT_LIMIT_AVOID_GAIN = 0.18
JOINT_LIMIT_AVOID_WEIGHTS_ARM = np.array([0.20, 1.00, 0.20, 1.30, 1.40, 1.10, 0.95], dtype=np.float64)

ELBOW_GUIDE_GAIN = 0.24
ELBOW_GUIDE_DAMPING = 0.040
ELBOW_PREF_CURRENT_BLEND = 0.45
ELBOW_PREF_LEFT = np.array([0.0, 1.0, -0.40], dtype=np.float64)
ELBOW_PREF_RIGHT = np.array([0.0, -1.0, -0.40], dtype=np.float64)

# Keep the same output semantics as the current solver.
LEFT_EE_FRAME_CANDIDATES = ["left_hand_link", "left_base_link"]
RIGHT_EE_FRAME_CANDIDATES = ["right_hand_link", "right_base_link"]
LEFT_SHOULDER_GUIDE_FRAME = "AL2"
RIGHT_SHOULDER_GUIDE_FRAME = "AR2"
LEFT_ELBOW_GUIDE_FRAME = "AL4"
RIGHT_ELBOW_GUIDE_FRAME = "AR4"

HOME_LEFT_Q = np.array([
    0.5628671646118164,
    -1.1192728281021118,
    0.09212634712457657,
    -1.6157397031784058,
    -0.00400543212890625,
    0.034142062067985535,
    -0.01239776611328125,
], dtype=np.float64)

HOME_RIGHT_Q = np.array([
    0.5586709380149841,
    1.1627610921859741,
    0.06694895774126053,
    1.6348134279251099,
    0.00057220458984375,
    -0.04634927958250046,
    0.00667572021484375,
], dtype=np.float64)

LEFT_ARM_JOINTS_EXPECTED = [
    "Left_Shoulder_Pitch",
    "Left_Shoulder_Roll",
    "Left_Elbow_Pitch",
    "Left_Elbow_Yaw",
    "Left_Wrist_Pitch",
    "Left_Wrist_Yaw",
    "Left_Hand_Roll",
]

RIGHT_ARM_JOINTS_EXPECTED = [
    "Right_Shoulder_Pitch",
    "Right_Shoulder_Roll",
    "Right_Elbow_Pitch",
    "Right_Elbow_Yaw",
    "Right_Wrist_Pitch",
    "Right_Wrist_Yaw",
    "Right_Hand_Roll",
]


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def smoothstep01(x: float) -> float:
    x = clamp(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def euler_extr_xyz_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def axis_angle_to_rot(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    x, y, z = axis
    c = math.cos(angle)
    s = math.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ], dtype=np.float64)


def rot_to_rotvec(R: np.ndarray) -> np.ndarray:
    tr = float(np.trace(R))
    cos_theta = clamp((tr - 1.0) * 0.5, -1.0, 1.0)
    theta = math.acos(cos_theta)
    if theta < 1e-9:
        return np.zeros(3, dtype=np.float64)
    denom = 2.0 * math.sin(theta)
    if abs(denom) < 1e-12:
        return np.zeros(3, dtype=np.float64)
    wx = (R[2, 1] - R[1, 2]) / denom
    wy = (R[0, 2] - R[2, 0]) / denom
    wz = (R[1, 0] - R[0, 1]) / denom
    return theta * np.array([wx, wy, wz], dtype=np.float64)


def quat_xyzw_to_rot(q: Sequence[float]) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def rot_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    return q / max(np.linalg.norm(q), 1e-12)


class WeightedMovingFilter:
    """Adapted from teleop/utils/weighted_moving_filter.py."""

    def __init__(self, weights: Sequence[float], data_size: int):
        self._weights = np.asarray(weights, dtype=np.float64)
        if self._weights.ndim != 1 or self._weights.size == 0:
            raise ValueError("weights must be a non-empty 1D array")
        if not np.isclose(np.sum(self._weights), 1.0):
            raise ValueError("weights must sum to 1.0")
        self._data_size = int(data_size)
        self._window_size = int(self._weights.size)
        self._filtered_data = np.zeros(self._data_size, dtype=np.float64)
        self._queue: List[np.ndarray] = []

    def add_data(self, new_data: np.ndarray):
        new_data = np.asarray(new_data, dtype=np.float64)
        if new_data.shape != (self._data_size,):
            raise ValueError(f"expected shape {(self._data_size,)}, got {new_data.shape}")
        if self._queue and np.array_equal(new_data, self._queue[-1]):
            return
        if len(self._queue) >= self._window_size:
            self._queue.pop(0)
        self._queue.append(new_data.copy())
        self._filtered_data = self._apply_filter()

    def _apply_filter(self) -> np.ndarray:
        if len(self._queue) < self._window_size:
            return self._queue[-1].copy()
        data = np.stack(self._queue, axis=0)
        return np.tensordot(self._weights, data, axes=(0, 0)).astype(np.float64)

    @property
    def filtered_data(self) -> np.ndarray:
        return self._filtered_data.copy()


@dataclass
class TargetFrame:
    pos: np.ndarray
    rot: np.ndarray


class PoseFilter:
    def __init__(self, pos_tau: float = POS_TAU, rot_tau: float = ROT_TAU):
        self.pos_tau = float(pos_tau)
        self.rot_tau = float(rot_tau)
        self._prev: Optional[TargetFrame] = None

    def update(self, cur: TargetFrame, dt: float) -> TargetFrame:
        if self._prev is None:
            self._prev = TargetFrame(cur.pos.copy(), cur.rot.copy())
            return self._prev

        a_pos = dt / (self.pos_tau + dt)
        dp = cur.pos - self._prev.pos
        if np.linalg.norm(dp) < POS_DEADBAND:
            pos_next = self._prev.pos.copy()
        else:
            pos_step = a_pos * dp
            step_norm = np.linalg.norm(pos_step)
            if step_norm > MAX_POS_STEP:
                pos_step *= MAX_POS_STEP / step_norm
            pos_next = self._prev.pos + pos_step

        R_err = cur.rot @ self._prev.rot.T
        rv = rot_to_rotvec(R_err)
        if np.linalg.norm(rv) < ROT_DEADBAND:
            rot_next = self._prev.rot.copy()
        else:
            a_rot = dt / (self.rot_tau + dt)
            rv_step = a_rot * rv
            step_ang = np.linalg.norm(rv_step)
            if step_ang > MAX_ROT_STEP:
                rv_step *= MAX_ROT_STEP / step_ang
                step_ang = MAX_ROT_STEP
            if step_ang < 1e-12:
                rot_next = self._prev.rot.copy()
            else:
                rot_next = axis_angle_to_rot(rv_step / step_ang, step_ang) @ self._prev.rot

        self._prev = TargetFrame(pos_next, rot_next)
        return self._prev


class PinocchioDualArmIK:
    def __init__(self, urdf_path: str):
        if pin is None:
            raise ImportError(
                "pinocchio is required for test/arm_ik_pinocchio.py "
                f"but is not available: {PINOCCHIO_IMPORT_ERROR!r}"
            )

        self.urdf_path = urdf_path
        self.model_dir = os.path.dirname(os.path.abspath(urdf_path))
        self._build_reduced_robot()
        self._init_joint_mappings()
        self._init_frames()

        self.q_home_q14 = np.concatenate([HOME_LEFT_Q, HOME_RIGHT_Q], axis=0).astype(np.float64)
        self.q_home = self.q14_to_model(self.q_home_q14)

        self.posture_weights = self.q14_to_model(np.concatenate([POSTURE_WEIGHTS_ARM, POSTURE_WEIGHTS_ARM], axis=0))
        self.cont_weights = self.q14_to_model(np.concatenate([TRAJ_CONTINUITY_WEIGHTS_ARM, TRAJ_CONTINUITY_WEIGHTS_ARM], axis=0))
        self.twist_weights = self.q14_to_model(np.concatenate([TWIST_POSTURE_WEIGHTS_ARM, TWIST_POSTURE_WEIGHTS_ARM], axis=0))
        self.limit_weights = self.q14_to_model(np.concatenate([JOINT_LIMIT_AVOID_WEIGHTS_ARM, JOINT_LIMIT_AVOID_WEIGHTS_ARM], axis=0))

        self.q_lo = self.model.lowerPositionLimit.copy()
        self.q_hi = self.model.upperPositionLimit.copy()
        self.left_segment_lengths = self._measure_segment_lengths(self.q_home, "left")
        self.right_segment_lengths = self._measure_segment_lengths(self.q_home, "right")

    def _build_reduced_robot(self):
        # Only the kinematic model is needed for IK. Avoid RobotWrapper.BuildFromURDF here,
        # because it also tries to build visual/collision geometry and will fail if meshes are
        # not locally resolvable.
        full_model = pin.buildModelFromUrdf(self.urdf_path)
        arm_joint_set = set(LEFT_ARM_JOINTS_EXPECTED + RIGHT_ARM_JOINTS_EXPECTED)
        joints_to_lock_ids: List[int] = []
        for joint_name in full_model.names[1:]:
            jid = full_model.getJointId(joint_name)
            if jid <= 0:
                continue
            if full_model.joints[jid].nq == 0:
                continue
            if joint_name in arm_joint_set:
                continue
            joints_to_lock_ids.append(int(jid))

        ref_q = np.zeros(full_model.nq, dtype=np.float64)
        reduced_model = pin.buildReducedModel(
            full_model,
            joints_to_lock_ids,
            ref_q,
        )
        self.model = reduced_model
        self.data = self.model.createData()

    def _joint_index(self, joint_name: str) -> int:
        jid = self.model.getJointId(joint_name)
        if jid <= 0:
            raise RuntimeError(f"Joint not found in reduced Pinocchio model: {joint_name}")
        joint = self.model.joints[jid]
        if joint.nq != 1:
            raise RuntimeError(f"Only 1-DoF arm joints are supported, got {joint_name} nq={joint.nq}")
        return int(joint.idx_q)

    def _frame_id(self, candidates: Sequence[str]) -> int:
        for name in candidates:
            try:
                frame_id = self.model.getFrameId(name)
            except Exception:
                continue
            if frame_id < self.model.nframes:
                return int(frame_id)
        raise RuntimeError(f"None of the candidate frames exist: {list(candidates)}")

    def _init_joint_mappings(self):
        self.left_q_indices = np.array([self._joint_index(name) for name in LEFT_ARM_JOINTS_EXPECTED], dtype=np.int64)
        self.right_q_indices = np.array([self._joint_index(name) for name in RIGHT_ARM_JOINTS_EXPECTED], dtype=np.int64)
        self.q14_indices = np.concatenate([self.left_q_indices, self.right_q_indices], axis=0)

        reduced_joint_names = []
        for jid in range(1, self.model.njoints):
            if self.model.joints[jid].nq > 0:
                reduced_joint_names.append(self.model.names[jid])
        expected = LEFT_ARM_JOINTS_EXPECTED + RIGHT_ARM_JOINTS_EXPECTED
        if reduced_joint_names != expected:
            raise RuntimeError(
                "Reduced Pinocchio model joint order mismatch.\n"
                f"expected: {expected}\n"
                f"got     : {reduced_joint_names}"
            )

    def _init_frames(self):
        self.left_ee_frame = self._frame_id(LEFT_EE_FRAME_CANDIDATES)
        self.right_ee_frame = self._frame_id(RIGHT_EE_FRAME_CANDIDATES)
        self.left_shoulder_frame = self._frame_id([LEFT_SHOULDER_GUIDE_FRAME])
        self.right_shoulder_frame = self._frame_id([RIGHT_SHOULDER_GUIDE_FRAME])
        self.left_elbow_frame = self._frame_id([LEFT_ELBOW_GUIDE_FRAME])
        self.right_elbow_frame = self._frame_id([RIGHT_ELBOW_GUIDE_FRAME])

    def q14_to_model(self, q14: np.ndarray) -> np.ndarray:
        q14 = np.asarray(q14, dtype=np.float64)
        if q14.shape != (14,):
            raise ValueError(f"expected q14 shape (14,), got {q14.shape}")
        q = np.zeros(self.model.nq, dtype=np.float64)
        q[self.left_q_indices] = q14[:7]
        q[self.right_q_indices] = q14[7:]
        return q

    def model_to_q14(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        return np.concatenate([q[self.left_q_indices], q[self.right_q_indices]], axis=0).astype(np.float64)

    def _forward(self, q: np.ndarray):
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)

    def _frame_pose(self, frame_id: int) -> Tuple[np.ndarray, np.ndarray]:
        placement = self.data.oMf[frame_id]
        return placement.translation.copy(), placement.rotation.copy()

    def _frame_jacobian(self, q: np.ndarray, frame_id: int) -> np.ndarray:
        return pin.computeFrameJacobian(
            self.model,
            self.data,
            q,
            frame_id,
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        ).copy()

    def _measure_segment_lengths(self, q: np.ndarray, side: str) -> Tuple[float, float]:
        self._forward(q)
        if side == "left":
            sh = self.data.oMf[self.left_shoulder_frame].translation
            el = self.data.oMf[self.left_elbow_frame].translation
            ee = self.data.oMf[self.left_ee_frame].translation
        else:
            sh = self.data.oMf[self.right_shoulder_frame].translation
            el = self.data.oMf[self.right_elbow_frame].translation
            ee = self.data.oMf[self.right_ee_frame].translation
        return float(np.linalg.norm(el - sh)), float(np.linalg.norm(ee - el))

    def _arm_state(self, side: str) -> Dict[str, np.ndarray]:
        if side == "left":
            ee_p, ee_R = self._frame_pose(self.left_ee_frame)
            sh_p, _ = self._frame_pose(self.left_shoulder_frame)
            el_p, _ = self._frame_pose(self.left_elbow_frame)
            ee_J = self._frame_jacobian(self.current_q, self.left_ee_frame)
            el_J = self._frame_jacobian(self.current_q, self.left_elbow_frame)[:3, :]
            q_idx = self.left_q_indices
            seg = self.left_segment_lengths
            elbow_pref = ELBOW_PREF_LEFT
        else:
            ee_p, ee_R = self._frame_pose(self.right_ee_frame)
            sh_p, _ = self._frame_pose(self.right_shoulder_frame)
            el_p, _ = self._frame_pose(self.right_elbow_frame)
            ee_J = self._frame_jacobian(self.current_q, self.right_ee_frame)
            el_J = self._frame_jacobian(self.current_q, self.right_elbow_frame)[:3, :]
            q_idx = self.right_q_indices
            seg = self.right_segment_lengths
            elbow_pref = ELBOW_PREF_RIGHT
        return {
            "ee_pos": ee_p,
            "ee_rot": ee_R,
            "ee_jac": ee_J,
            "shoulder_pos": sh_p,
            "elbow_pos": el_p,
            "elbow_jac": el_J,
            "q_idx": q_idx,
            "seg": seg,
            "elbow_pref": elbow_pref,
        }

    def _adaptive_rot_weight(
        self,
        shoulder_pos: np.ndarray,
        wrist_target_pos: np.ndarray,
        q_slice: np.ndarray,
        q_lo_slice: np.ndarray,
        q_hi_slice: np.ndarray,
    ) -> float:
        total_len = max(sum(self.current_seg_lengths), 1e-6)
        reach_ratio = float(np.linalg.norm(wrist_target_pos - shoulder_pos) / total_len)
        reach_alpha = smoothstep01(
            (reach_ratio - ROT_REACH_RELAX_START) / max(ROT_REACH_RELAX_END - ROT_REACH_RELAX_START, 1e-6)
        )

        q_span = np.maximum(q_hi_slice - q_lo_slice, 1e-6)
        limit_margin = np.minimum((q_slice - q_lo_slice) / q_span, (q_hi_slice - q_slice) / q_span)
        limit_alpha = smoothstep01(float(np.min(limit_margin)) / max(ROT_LIMIT_MARGIN_FULL, 1e-6))

        scale = ROT_WEIGHT_MIN_SCALE + (1.0 - ROT_WEIGHT_MIN_SCALE) * reach_alpha * limit_alpha
        return PIN_ROT_WEIGHT * scale

    def _desired_elbow_pos(
        self,
        elbow_pref: np.ndarray,
        seg_lengths: Tuple[float, float],
        shoulder_pos: np.ndarray,
        elbow_pos: np.ndarray,
        wrist_target_pos: np.ndarray,
    ) -> np.ndarray:
        upper_len, fore_len = seg_lengths
        sw = wrist_target_pos - shoulder_pos
        d = float(np.linalg.norm(sw))
        if d < 1e-8:
            pref = elbow_pref / max(np.linalg.norm(elbow_pref), 1e-12)
            return shoulder_pos + upper_len * pref

        u = sw / d
        d_eff = clamp(d, abs(upper_len - fore_len) + 1e-6, upper_len + fore_len - 1e-6)
        a = (upper_len * upper_len - fore_len * fore_len + d_eff * d_eff) / (2.0 * d_eff)
        h_sq = max(upper_len * upper_len - a * a, 0.0)
        h = math.sqrt(h_sq)

        pref_fixed = elbow_pref / max(np.linalg.norm(elbow_pref), 1e-12)
        cur_dir = elbow_pos - shoulder_pos
        if np.linalg.norm(cur_dir) > 1e-8:
            cur_dir = cur_dir / np.linalg.norm(cur_dir)
            pref = (1.0 - ELBOW_PREF_CURRENT_BLEND) * pref_fixed + ELBOW_PREF_CURRENT_BLEND * cur_dir
        else:
            pref = pref_fixed

        n = pref - u * float(np.dot(pref, u))
        if np.linalg.norm(n) < 1e-8:
            fallback = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            n = fallback - u * float(np.dot(fallback, u))
        if np.linalg.norm(n) < 1e-8:
            n = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        n = n / max(np.linalg.norm(n), 1e-12)

        center = shoulder_pos + a * u
        return center + h * n

    def _joint_limit_avoidance_step(self, q: np.ndarray, N: np.ndarray) -> np.ndarray:
        q_mid = 0.5 * (self.q_lo + self.q_hi)
        q_half = 0.5 * np.maximum(self.q_hi - self.q_lo, 1e-6)
        normalized = (q - q_mid) / q_half
        denom = np.maximum(1.0 - np.clip(normalized * normalized, 0.0, 0.98), 0.02)
        barrier_grad = normalized / denom
        return -JOINT_LIMIT_AVOID_GAIN * (N @ (self.limit_weights * barrier_grad))

    def solve(self, q_seed: np.ndarray, left_target: TargetFrame, right_target: TargetFrame) -> np.ndarray:
        q = np.asarray(q_seed, dtype=np.float64).copy()
        for _ in range(PIN_IK_ITERS):
            self.current_q = q
            self._forward(q)

            left = self._arm_state("left")
            right = self._arm_state("right")

            self.current_seg_lengths = left["seg"]
            rot_w_left = self._adaptive_rot_weight(
                left["shoulder_pos"],
                left_target.pos,
                q[left["q_idx"]],
                self.q_lo[left["q_idx"]],
                self.q_hi[left["q_idx"]],
            )
            self.current_seg_lengths = right["seg"]
            rot_w_right = self._adaptive_rot_weight(
                right["shoulder_pos"],
                right_target.pos,
                q[right["q_idx"]],
                self.q_lo[right["q_idx"]],
                self.q_hi[right["q_idx"]],
            )

            e_pos_l = left_target.pos - left["ee_pos"]
            e_rot_l = rot_to_rotvec(left_target.rot @ left["ee_rot"].T)
            e_pos_r = right_target.pos - right["ee_pos"]
            e_rot_r = rot_to_rotvec(right_target.rot @ right["ee_rot"].T)

            if (
                np.linalg.norm(e_pos_l) < 8e-4 and np.linalg.norm(e_pos_r) < 8e-4 and
                np.linalg.norm(e_rot_l) < math.radians(1.0) and np.linalg.norm(e_rot_r) < math.radians(1.0)
            ):
                break

            J_task = np.vstack([
                left["ee_jac"][:3, :],
                left["ee_jac"][3:, :],
                right["ee_jac"][:3, :],
                right["ee_jac"][3:, :],
            ])
            e_task = np.concatenate([e_pos_l, e_rot_l, e_pos_r, e_rot_r], axis=0)
            w_task = np.array(
                [PIN_POS_WEIGHT] * 3 +
                [rot_w_left] * 3 +
                [PIN_POS_WEIGHT] * 3 +
                [rot_w_right] * 3,
                dtype=np.float64,
            )
            JW = w_task[:, None] * J_task
            eW = w_task * e_task

            A = JW @ JW.T + (PIN_IK_DAMPING ** 2) * np.eye(JW.shape[0], dtype=np.float64)
            J_pinv = JW.T @ np.linalg.solve(A, np.eye(JW.shape[0], dtype=np.float64))
            dq_task = J_pinv @ eW
            N = np.eye(self.model.nq, dtype=np.float64) - J_pinv @ JW

            dq_posture = NULLSPACE_GAIN * (N @ (self.posture_weights * (self.q_home - q)))
            dq_cont = TRAJ_CONTINUITY_GAIN * (N @ (self.cont_weights * (q_seed - q)))
            dq_twist = TWIST_GUIDE_GAIN * (N @ (self.twist_weights * (self.q_home - q)))
            dq_limit = self._joint_limit_avoidance_step(q, N)

            elbow_des_l = self._desired_elbow_pos(
                left["elbow_pref"], left["seg"], left["shoulder_pos"], left["elbow_pos"], left_target.pos
            )
            elbow_des_r = self._desired_elbow_pos(
                right["elbow_pref"], right["seg"], right["shoulder_pos"], right["elbow_pos"], right_target.pos
            )
            e_elbow = np.concatenate([
                elbow_des_l - left["elbow_pos"],
                elbow_des_r - right["elbow_pos"],
            ], axis=0)
            J_elbow = np.vstack([left["elbow_jac"], right["elbow_jac"]])
            JN = J_elbow @ N
            A_elbow = JN @ JN.T + (ELBOW_GUIDE_DAMPING ** 2) * np.eye(JN.shape[0], dtype=np.float64)
            dq_elbow = ELBOW_GUIDE_GAIN * (JN.T @ np.linalg.solve(A_elbow, e_elbow))

            dq = dq_task + dq_posture + dq_cont + dq_twist + dq_limit + dq_elbow
            dq = np.clip(dq, -PIN_STEP_LIMIT, PIN_STEP_LIMIT)
            q += dq
            q = np.minimum(np.maximum(q, self.q_lo), self.q_hi)

        return q

    def fk_for_debug(self, q: np.ndarray, side: str) -> Tuple[np.ndarray, np.ndarray]:
        self._forward(q)
        if side == "left":
            return self._frame_pose(self.left_ee_frame)
        return self._frame_pose(self.right_ee_frame)


class PinocchioArmIKNode(Node):
    def __init__(self, urdf_path: str):
        super().__init__("dual_arm_ik_pinocchio")

        self.solver = PinocchioDualArmIK(urdf_path)
        self.sub_left = self.create_subscription(Float32MultiArray, INPUT_TOPIC_LEFT, self._cb_left, 10)
        self.sub_right = self.create_subscription(Float32MultiArray, INPUT_TOPIC_RIGHT, self._cb_right, 10)
        self.sub_left_quat = self.create_subscription(Float64MultiArray, INPUT_TOPIC_LEFT_QUAT, self._cb_left_quat, 10)
        self.sub_right_quat = self.create_subscription(Float64MultiArray, INPUT_TOPIC_RIGHT_QUAT, self._cb_right_quat, 10)
        self.pub_q14 = self.create_publisher(Float64MultiArray, OUTPUT_TOPIC_Q14, 10)
        self.pub_left_target = self.create_publisher(Float64MultiArray, DEBUG_TARGET_TOPIC_LEFT, 10)
        self.pub_right_target = self.create_publisher(Float64MultiArray, DEBUG_TARGET_TOPIC_RIGHT, 10)
        self.pub_left_fk = self.create_publisher(Float64MultiArray, DEBUG_FK_TOPIC_LEFT, 10)
        self.pub_right_fk = self.create_publisher(Float64MultiArray, DEBUG_FK_TOPIC_RIGHT, 10)
        self.pub_left_err = self.create_publisher(Float64MultiArray, DEBUG_ERR_TOPIC_LEFT, 10)
        self.pub_right_err = self.create_publisher(Float64MultiArray, DEBUG_ERR_TOPIC_RIGHT, 10)
        self.timer = self.create_timer(1.0 / CTRL_HZ, self._on_timer)

        self._lock = threading.Lock()
        self._left_raw: Optional[TargetFrame] = None
        self._right_raw: Optional[TargetFrame] = None
        self._left_raw_t = 0.0
        self._right_raw_t = 0.0
        self._left_use_quat = False
        self._right_use_quat = False
        self._last_t = time.time()

        self.left_filter = PoseFilter()
        self.right_filter = PoseFilter()
        self.q_model = self.solver.q_home.copy()
        self.q14_filter = WeightedMovingFilter(WEIGHTED_JOINT_FILTER_WEIGHTS, 14)

        self.get_logger().info(f"urdf_path = {urdf_path}")
        self.get_logger().info(f"left ee frame id = {self.solver.left_ee_frame}")
        self.get_logger().info(f"right ee frame id = {self.solver.right_ee_frame}")
        self.get_logger().info(f"left segment lengths = {self.solver.left_segment_lengths}")
        self.get_logger().info(f"right segment lengths = {self.solver.right_segment_lengths}")
        self.get_logger().info(f"WEIGHTED_JOINT_FILTER_WEIGHTS = {WEIGHTED_JOINT_FILTER_WEIGHTS.tolist()}")
        self.get_logger().info(f"PIN_IK_ITERS = {PIN_IK_ITERS}")
        self.get_logger().info(f"PIN_ROT_WEIGHT = {PIN_ROT_WEIGHT}")
        self.get_logger().info(f"ROT_WEIGHT_MIN_SCALE = {ROT_WEIGHT_MIN_SCALE}")
        self.get_logger().info(f"JOINT_LIMIT_AVOID_GAIN = {JOINT_LIMIT_AVOID_GAIN}")
        self.get_logger().info(f"ELBOW_GUIDE_GAIN = {ELBOW_GUIDE_GAIN}")
        self.get_logger().info(f"TWIST_GUIDE_GAIN = {TWIST_GUIDE_GAIN}")
        self.get_logger().info(f"TRAJ_CONTINUITY_GAIN = {TRAJ_CONTINUITY_GAIN}")

    def _controller_rpy_to_target_rot(self, roll: float, pitch: float, yaw: float, side: str) -> np.ndarray:
        sign = LEFT_INPUT_RPY_SIGN if side == "left" else RIGHT_INPUT_RPY_SIGN
        rpy = sign * np.array([roll, pitch, yaw], dtype=np.float64)
        ro, po, yo = LEFT_INPUT_FRAME_RPY_OFFSET if side == "left" else RIGHT_INPUT_FRAME_RPY_OFFSET
        return euler_extr_xyz_to_rot(float(rpy[0]), float(rpy[1]), float(rpy[2])) @ euler_extr_xyz_to_rot(ro, po, yo)

    def _controller_quat_to_target_rot(self, qx: float, qy: float, qz: float, qw: float, side: str) -> np.ndarray:
        ro, po, yo = LEFT_INPUT_FRAME_RPY_OFFSET if side == "left" else RIGHT_INPUT_FRAME_RPY_OFFSET
        return quat_xyzw_to_rot([qx, qy, qz, qw]) @ euler_extr_xyz_to_rot(ro, po, yo)

    def _parse_pose_msg(self, msg: Float32MultiArray, side: str) -> Optional[TargetFrame]:
        if msg.data is None or len(msg.data) < 6:
            return None
        x, y, z, roll, pitch, yaw = [float(v) for v in msg.data[:6]]
        if INPUT_RPY_IN_DEG:
            roll = math.radians(roll)
            pitch = math.radians(pitch)
            yaw = math.radians(yaw)
        return TargetFrame(
            pos=np.array([x, y, z], dtype=np.float64),
            rot=self._controller_rpy_to_target_rot(roll, pitch, yaw, side),
        )

    def _parse_pose_quat_msg(self, msg: Float64MultiArray, side: str) -> Optional[TargetFrame]:
        if msg.data is None or len(msg.data) < 7:
            return None
        x, y, z, qx, qy, qz, qw = [float(v) for v in msg.data[:7]]
        return TargetFrame(
            pos=np.array([x, y, z], dtype=np.float64),
            rot=self._controller_quat_to_target_rot(qx, qy, qz, qw, side),
        )

    def _cb_left(self, msg: Float32MultiArray):
        if self._left_use_quat:
            return
        target = self._parse_pose_msg(msg, "left")
        if target is None:
            return
        with self._lock:
            self._left_raw = target
            self._left_raw_t = time.time()

    def _cb_right(self, msg: Float32MultiArray):
        if self._right_use_quat:
            return
        target = self._parse_pose_msg(msg, "right")
        if target is None:
            return
        with self._lock:
            self._right_raw = target
            self._right_raw_t = time.time()

    def _cb_left_quat(self, msg: Float64MultiArray):
        target = self._parse_pose_quat_msg(msg, "left")
        if target is None:
            return
        with self._lock:
            self._left_raw = target
            self._left_raw_t = time.time()
            self._left_use_quat = True

    def _cb_right_quat(self, msg: Float64MultiArray):
        target = self._parse_pose_quat_msg(msg, "right")
        if target is None:
            return
        with self._lock:
            self._right_raw = target
            self._right_raw_t = time.time()
            self._right_use_quat = True

    def _publish_pose_xyz_quat(self, pub, pos: np.ndarray, rot: np.ndarray):
        q = rot_to_quat_xyzw(rot)
        msg = Float64MultiArray()
        msg.data = [float(pos[0]), float(pos[1]), float(pos[2]), float(q[0]), float(q[1]), float(q[2]), float(q[3])]
        pub.publish(msg)

    def _publish_pose_error(self, pub, target: TargetFrame, fk_pos: np.ndarray, fk_rot: np.ndarray):
        e_pos = target.pos - fk_pos
        e_rot = rot_to_rotvec(target.rot @ fk_rot.T)
        msg = Float64MultiArray()
        msg.data = [float(e_pos[0]), float(e_pos[1]), float(e_pos[2]), float(e_rot[0]), float(e_rot[1]), float(e_rot[2])]
        pub.publish(msg)

    def _on_timer(self):
        now = time.time()
        dt = max(now - self._last_t, 1.0 / CTRL_HZ)
        self._last_t = now

        with self._lock:
            left_raw = self._left_raw
            right_raw = self._right_raw
            left_fresh = left_raw is not None and (now - self._left_raw_t) <= TARGET_STALE_SEC
            right_fresh = right_raw is not None and (now - self._right_raw_t) <= TARGET_STALE_SEC

        if not left_fresh or not right_fresh or left_raw is None or right_raw is None:
            return

        left_target = self.left_filter.update(left_raw, dt)
        right_target = self.right_filter.update(right_raw, dt)

        q_seed = self.q_model.copy()
        q_model_next = self.solver.solve(q_seed, left_target, right_target)
        q14_target = self.solver.model_to_q14(q_model_next)

        q14_seed = self.solver.model_to_q14(self.q_model)
        a = dt / (JOINT_CMD_TAU + dt)
        dq = a * (q14_target - q14_seed)
        dq = np.where(np.abs(dq) < JOINT_DEADBAND, 0.0, dq)
        dq = np.clip(dq, -JOINT_MAX_STEP, JOINT_MAX_STEP)
        q14_cmd = q14_seed + dq

        self.q14_filter.add_data(q14_cmd)
        q14_cmd = self.q14_filter.filtered_data
        self.q_model = self.solver.q14_to_model(q14_cmd)

        left_fk_pos, left_fk_rot = self.solver.fk_for_debug(self.q_model, "left")
        right_fk_pos, right_fk_rot = self.solver.fk_for_debug(self.q_model, "right")

        self._publish_pose_xyz_quat(self.pub_left_target, left_target.pos, left_target.rot)
        self._publish_pose_xyz_quat(self.pub_right_target, right_target.pos, right_target.rot)
        self._publish_pose_xyz_quat(self.pub_left_fk, left_fk_pos, left_fk_rot)
        self._publish_pose_xyz_quat(self.pub_right_fk, right_fk_pos, right_fk_rot)
        self._publish_pose_error(self.pub_left_err, left_target, left_fk_pos, left_fk_rot)
        self._publish_pose_error(self.pub_right_err, right_target, right_fk_pos, right_fk_rot)

        out = Float64MultiArray()
        out.data = q14_cmd.astype(np.float64).tolist()
        self.pub_q14.publish(out)


def default_urdf_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "T1_7dof_arms_with_gripper.urdf")


def main():
    urdf_path = sys.argv[1] if len(sys.argv) >= 2 else default_urdf_path()
    if not os.path.exists(urdf_path):
        raise FileNotFoundError(f"URDF not found: {urdf_path}")

    rclpy.init()
    node = PinocchioArmIKNode(urdf_path)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
