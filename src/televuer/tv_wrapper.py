import numpy as np
from .televuer import TeleVuer
from dataclasses import dataclass, field
from typing import Literal

"""
改动说明：
1. 默认不做任何经验性 wrist 静态姿态补偿，先用 FK 对比把真实偏差量量出来。
2. 保留 OpenXR -> Robot basis 变换和 arm convention 变换。
3. 保留“只减 head 平移，再加 waist 平移偏置”的位置语义，避免一下子改太多。
4. 额外把 world pose 和 waist pose 都保留下来，方便调试。
"""


def safe_mat_update(prev_mat, mat):
    det = np.linalg.det(mat)
    if not np.isfinite(det) or np.isclose(det, 0.0, atol=1e-6):
        return prev_mat, False
    return mat, True


def fast_mat_inv(mat):
    ret = np.eye(4)
    ret[:3, :3] = mat[:3, :3].T
    ret[:3, 3] = -mat[:3, :3].T @ mat[:3, 3]
    return ret


def safe_rot_update(prev_rot_array, rot_array):
    dets = np.linalg.det(rot_array)
    if not np.all(np.isfinite(dets)) or np.any(np.isclose(dets, 0.0, atol=1e-6)):
        return prev_rot_array, False
    return rot_array, True


# ===== 固定变换 =====
T_TO_UNITREE_HUMANOID_LEFT_ARM = np.array([[1, 0, 0, 0],
                                           [0, 0, -1, 0],
                                           [0, 1, 0, 0],
                                           [0, 0, 0, 1]], dtype=np.float64)

T_TO_UNITREE_HUMANOID_RIGHT_ARM = np.array([[1, 0, 0, 0],
                                            [0, 0, 1, 0],
                                            [0, -1, 0, 0],
                                            [0, 0, 0, 1]], dtype=np.float64)

T_TO_UNITREE_HAND = np.array([[0, 0, 1, 0],
                              [-1, 0, 0, 0],
                              [0, -1, 0, 0],
                              [0, 0, 0, 1]], dtype=np.float64)

T_ROBOT_OPENXR = np.array([[0, 0, -1, 0],
                           [-1, 0, 0, 0],
                           [0, 1, 0, 0],
                           [0, 0, 0, 1]], dtype=np.float64)

T_OPENXR_ROBOT = np.array([[0, -1, 0, 0],
                           [0, 0, 1, 0],
                           [-1, 0, 0, 0],
                           [0, 0, 0, 1]], dtype=np.float64)

R_ROBOT_OPENXR = T_ROBOT_OPENXR[:3, :3]
R_OPENXR_ROBOT = T_OPENXR_ROBOT[:3, :3]

CONST_HEAD_POSE = np.array([[1, 0, 0, 0],
                            [0, 1, 0, 1.5],
                            [0, 0, 1, -0.2],
                            [0, 0, 0, 1]], dtype=np.float64)

CONST_RIGHT_ARM_POSE = np.array([[1, 0, 0, 0.15],
                                 [0, 1, 0, 1.13],
                                 [0, 0, 1, -0.3],
                                 [0, 0, 0, 1]], dtype=np.float64)

CONST_LEFT_ARM_POSE = np.array([[1, 0, 0, -0.15],
                                [0, 1, 0, 1.13],
                                [0, 0, 1, -0.3],
                                [0, 0, 0, 1]], dtype=np.float64)

CONST_HAND_ROT = np.tile(np.eye(3, dtype=np.float64)[None, :, :], (25, 1, 1))


# ===== wrist frame 对齐 =====
def quat_wxyz_to_rot(q_wxyz):
    q = np.asarray(q_wxyz, dtype=np.float64)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def rot_to_T(R):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    return T


# 使用经验性 wrist 静态姿态补偿，把输入 wrist frame 对齐到机器人末端 frame。
Q_OFFSET_LEFT_WXYZ = (0.508251670, -0.491759776, -0.507653026, -0.492078213) 
Q_OFFSET_RIGHT_WXYZ = (0.508129325, 0.491909811, -0.507071507, 0.492653848)

T_WRIST_OFFSET_LEFT = rot_to_T(quat_wxyz_to_rot(Q_OFFSET_LEFT_WXYZ))
T_WRIST_OFFSET_RIGHT = rot_to_T(quat_wxyz_to_rot(Q_OFFSET_RIGHT_WXYZ))


@dataclass
class TeleData:
    head_pose: np.ndarray
    left_wrist_pose: np.ndarray
    right_wrist_pose: np.ndarray

    # 新增：方便调试不同层级的 pose
    left_wrist_pose_world: np.ndarray = None
    right_wrist_pose_world: np.ndarray = None
    left_wrist_pose_head: np.ndarray = None
    right_wrist_pose_head: np.ndarray = None

    left_hand_pos: np.ndarray = None
    right_hand_pos: np.ndarray = None
    left_hand_rot: np.ndarray = None
    right_hand_rot: np.ndarray = None

    left_hand_pinch: bool = False
    left_hand_pinchValue: float = 10.0
    left_hand_squeeze: bool = False
    left_hand_squeezeValue: float = 0.0
    right_hand_pinch: bool = False
    right_hand_pinchValue: float = 10.0
    right_hand_squeeze: bool = False
    right_hand_squeezeValue: float = 0.0

    left_ctrl_trigger: bool = False
    left_ctrl_triggerValue: float = 10.0
    left_ctrl_squeeze: bool = False
    left_ctrl_squeezeValue: float = 0.0
    left_ctrl_aButton: bool = False
    left_ctrl_bButton: bool = False
    left_ctrl_thumbstick: bool = False
    left_ctrl_thumbstickValue: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))

    right_ctrl_trigger: bool = False
    right_ctrl_triggerValue: float = 10.0
    right_ctrl_squeeze: bool = False
    right_ctrl_squeezeValue: float = 0.0
    right_ctrl_aButton: bool = False
    right_ctrl_bButton: bool = False
    right_ctrl_thumbstick: bool = False
    right_ctrl_thumbstickValue: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))


class TeleVuerWrapper:
    def __init__(self, use_hand_tracking: bool, binocular: bool = True, img_shape: tuple = (480, 1280),
                 display_fps: float = 30.0, display_mode: Literal["immersive", "pass-through", "ego"] = "immersive",
                 zmq: bool = False, webrtc: bool = False, webrtc_url: str = None,
                 cert_file: str = None, key_file: str = None, return_hand_rot_data: bool = False,
                 apply_wrist_calib_offset: bool = True,
                 waist_x_offset: float = 0.0,
                 waist_z_offset: float = 0.42):
        self.use_hand_tracking = use_hand_tracking
        self.return_hand_rot_data = return_hand_rot_data
        self.apply_wrist_calib_offset = apply_wrist_calib_offset
        self.waist_x_offset = float(waist_x_offset)
        self.waist_z_offset = float(waist_z_offset)

        self.tvuer = TeleVuer(
            use_hand_tracking=use_hand_tracking,
            binocular=binocular,
            img_shape=img_shape,
            display_fps=display_fps,
            display_mode=display_mode,
            zmq=zmq,
            webrtc=webrtc,
            webrtc_url=webrtc_url,
            cert_file=cert_file,
            key_file=key_file,
        )

    def _maybe_apply_wrist_offset(self, side: str, T: np.ndarray) -> np.ndarray:
        if not self.apply_wrist_calib_offset:
            return T
        return T @ (T_WRIST_OFFSET_LEFT if side == "left" else T_WRIST_OFFSET_RIGHT)

    def _to_head_origin_only(self, T_world_arm: np.ndarray, T_world_head: np.ndarray) -> np.ndarray:
        T_head_arm = T_world_arm.copy()
        T_head_arm[:3, 3] = T_head_arm[:3, 3] - T_world_head[:3, 3]
        return T_head_arm

    def _head_to_waist_origin_only(self, T_head_arm: np.ndarray) -> np.ndarray:
        T = T_head_arm.copy()
        T[0, 3] += self.waist_x_offset
        T[2, 3] += self.waist_z_offset
        return T

    def get_tele_data(self):
        Bxr_world_head, _ = safe_mat_update(CONST_HEAD_POSE, self.tvuer.head_pose)
        Brobot_world_head = T_ROBOT_OPENXR @ Bxr_world_head @ T_OPENXR_ROBOT

        if self.use_hand_tracking:
            left_raw, left_valid = safe_mat_update(CONST_LEFT_ARM_POSE, self.tvuer.left_arm_pose)
            right_raw, right_valid = safe_mat_update(CONST_RIGHT_ARM_POSE, self.tvuer.right_arm_pose)

            left_world = T_ROBOT_OPENXR @ left_raw @ T_OPENXR_ROBOT
            right_world = T_ROBOT_OPENXR @ right_raw @ T_OPENXR_ROBOT

            left_world = left_world @ (T_TO_UNITREE_HUMANOID_LEFT_ARM if left_valid else np.eye(4, dtype=np.float64))
            right_world = right_world @ (T_TO_UNITREE_HUMANOID_RIGHT_ARM if right_valid else np.eye(4, dtype=np.float64))

            left_world = self._maybe_apply_wrist_offset("left", left_world)
            right_world = self._maybe_apply_wrist_offset("right", right_world)

            left_head = self._to_head_origin_only(left_world, Brobot_world_head)
            right_head = self._to_head_origin_only(right_world, Brobot_world_head)

            left_waist = self._head_to_waist_origin_only(left_head)
            right_waist = self._head_to_waist_origin_only(right_head)

            if left_valid and right_valid:
                left_hand_pos_world = np.concatenate([
                    self.tvuer.left_hand_positions.T,
                    np.ones((1, self.tvuer.left_hand_positions.shape[0]), dtype=np.float64)
                ])
                right_hand_pos_world = np.concatenate([
                    self.tvuer.right_hand_positions.T,
                    np.ones((1, self.tvuer.right_hand_positions.shape[0]), dtype=np.float64)
                ])

                left_hand_pos_robot = T_ROBOT_OPENXR @ left_hand_pos_world
                right_hand_pos_robot = T_ROBOT_OPENXR @ right_hand_pos_world

                left_hand_pos_arm = fast_mat_inv(left_world) @ left_hand_pos_robot
                right_hand_pos_arm = fast_mat_inv(right_world) @ right_hand_pos_robot

                left_hand_pos = (T_TO_UNITREE_HAND @ left_hand_pos_arm)[0:3, :].T
                right_hand_pos = (T_TO_UNITREE_HAND @ right_hand_pos_arm)[0:3, :].T
            else:
                left_hand_pos = np.zeros((25, 3), dtype=np.float64)
                right_hand_pos = np.zeros((25, 3), dtype=np.float64)

            if self.return_hand_rot_data:
                left_rot_world, left_rot_valid = safe_rot_update(CONST_HAND_ROT, self.tvuer.left_hand_orientations)
                right_rot_world, right_rot_valid = safe_rot_update(CONST_HAND_ROT, self.tvuer.right_hand_orientations)
                if left_rot_valid and right_rot_valid:
                    left_rot_arm_xr = np.einsum('ij,njk->nik', left_raw[:3, :3].T, left_rot_world)
                    right_rot_arm_xr = np.einsum('ij,njk->nik', right_raw[:3, :3].T, right_rot_world)
                    left_hand_rot = np.einsum('ij,njk,kl->nil', R_ROBOT_OPENXR, left_rot_arm_xr, R_OPENXR_ROBOT)
                    right_hand_rot = np.einsum('ij,njk,kl->nil', R_ROBOT_OPENXR, right_rot_arm_xr, R_OPENXR_ROBOT)
                else:
                    left_hand_rot = left_rot_world
                    right_hand_rot = right_rot_world
            else:
                left_hand_rot = None
                right_hand_rot = None

            return TeleData(
                head_pose=Brobot_world_head,
                left_wrist_pose=left_waist,
                right_wrist_pose=right_waist,
                left_wrist_pose_world=left_world,
                right_wrist_pose_world=right_world,
                left_wrist_pose_head=left_head,
                right_wrist_pose_head=right_head,
                left_hand_pos=left_hand_pos,
                right_hand_pos=right_hand_pos,
                left_hand_rot=left_hand_rot,
                right_hand_rot=right_hand_rot,
                left_hand_pinch=self.tvuer.left_hand_pinch,
                left_hand_pinchValue=self.tvuer.left_hand_pinchValue * 100.0,
                left_hand_squeeze=self.tvuer.left_hand_squeeze,
                left_hand_squeezeValue=self.tvuer.left_hand_squeezeValue,
                right_hand_pinch=self.tvuer.right_hand_pinch,
                right_hand_pinchValue=self.tvuer.right_hand_pinchValue * 100.0,
                right_hand_squeeze=self.tvuer.right_hand_squeeze,
                right_hand_squeezeValue=self.tvuer.right_hand_squeezeValue,
            )

        else:
            # controller tracking: raw arm pose 已经符合 Unitree arm 初始姿态约定
            left_raw, _ = safe_mat_update(CONST_LEFT_ARM_POSE, self.tvuer.left_arm_pose)
            right_raw, _ = safe_mat_update(CONST_RIGHT_ARM_POSE, self.tvuer.right_arm_pose)

            left_world = T_ROBOT_OPENXR @ left_raw @ T_OPENXR_ROBOT
            right_world = T_ROBOT_OPENXR @ right_raw @ T_OPENXR_ROBOT

            left_world = self._maybe_apply_wrist_offset("left", left_world)
            right_world = self._maybe_apply_wrist_offset("right", right_world)

            left_head = self._to_head_origin_only(left_world, Brobot_world_head)
            right_head = self._to_head_origin_only(right_world, Brobot_world_head)

            left_waist = self._head_to_waist_origin_only(left_head)
            right_waist = self._head_to_waist_origin_only(right_head)

            return TeleData(
                head_pose=Brobot_world_head,
                left_wrist_pose=left_waist,
                right_wrist_pose=right_waist,
                left_wrist_pose_world=left_world,
                right_wrist_pose_world=right_world,
                left_wrist_pose_head=left_head,
                right_wrist_pose_head=right_head,
                left_ctrl_trigger=self.tvuer.left_ctrl_trigger,
                left_ctrl_triggerValue=10.0 - self.tvuer.left_ctrl_triggerValue * 10.0,
                left_ctrl_squeeze=self.tvuer.left_ctrl_squeeze,
                left_ctrl_squeezeValue=self.tvuer.left_ctrl_squeezeValue,
                left_ctrl_aButton=self.tvuer.left_ctrl_aButton,
                left_ctrl_bButton=self.tvuer.left_ctrl_bButton,
                left_ctrl_thumbstick=self.tvuer.left_ctrl_thumbstick,
                left_ctrl_thumbstickValue=self.tvuer.left_ctrl_thumbstickValue,
                right_ctrl_trigger=self.tvuer.right_ctrl_trigger,
                right_ctrl_triggerValue=10.0 - self.tvuer.right_ctrl_triggerValue * 10.0,
                right_ctrl_squeeze=self.tvuer.right_ctrl_squeeze,
                right_ctrl_squeezeValue=self.tvuer.right_ctrl_squeezeValue,
                right_ctrl_aButton=self.tvuer.right_ctrl_aButton,
                right_ctrl_bButton=self.tvuer.right_ctrl_bButton,
                right_ctrl_thumbstick=self.tvuer.right_ctrl_thumbstick,
                right_ctrl_thumbstickValue=self.tvuer.right_ctrl_thumbstickValue,
            )

    def render_to_xr(self, img):
        self.tvuer.render_to_xr(img)

    def close(self):
        self.tvuer.close()
