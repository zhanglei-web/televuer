#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
import threading
import math
import numpy as np

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray, Float64MultiArray

this_file = os.path.abspath(__file__)
project_root = os.path.abspath(os.path.join(os.path.dirname(this_file), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from televuer import TeleVuerWrapper
from teleimager.image_client import ImageClient


def rot_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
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
    q /= max(np.linalg.norm(q), 1e-12)
    return q


def quat_xyzw_to_rot(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q /= max(np.linalg.norm(q), 1e-12)
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w),     2 * (x*z + y*w)],
        [2 * (x*y + z*w),     1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w),     2 * (y*z + x*w),     1 - 2 * (x*x + y*y)],
    ], dtype=np.float64)


def quat_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = q0 / max(np.linalg.norm(q0), 1e-12)
    q1 = q1 / max(np.linalg.norm(q1), 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        q = q0 + alpha * (q1 - q0)
        return q / max(np.linalg.norm(q), 1e-12)
    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * alpha
    sin_theta = math.sin(theta)
    s0 = math.cos(theta) - dot * sin_theta / max(sin_theta_0, 1e-12)
    s1 = sin_theta / max(sin_theta_0, 1e-12)
    q = s0 * q0 + s1 * q1
    return q / max(np.linalg.norm(q), 1e-12)


def mat4_to_xyz_rpy(T: np.ndarray, degrees: bool = False):
    x, y, z = T[0, 3], T[1, 3], T[2, 3]
    R = T[:3, :3]
    pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    if abs(np.cos(pitch)) < 1e-6:
        roll = 0.0
        yaw = np.arctan2(-R[0, 1], R[1, 1])
    else:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    if degrees:
        roll, pitch, yaw = np.degrees([roll, pitch, yaw])
    return float(x), float(y), float(z), float(roll), float(pitch), float(yaw)


class PoseFilter:
    def __init__(self, pos_tau=0.06, rot_tau=0.08, deadband_pos=0.002):
        self.pos_tau = float(pos_tau)
        self.rot_tau = float(rot_tau)
        self.deadband_pos = float(deadband_pos)
        self.p = None
        self.q = None
        self.last_t = None

    def update(self, T: np.ndarray) -> np.ndarray:
        now = time.time()
        p = T[:3, 3].copy()
        q = rot_to_quat_xyzw(T[:3, :3])
        if self.p is None:
            self.p = p
            self.q = q
            self.last_t = now
        else:
            dt = max(now - self.last_t, 1e-3)
            self.last_t = now
            ap = dt / (self.pos_tau + dt)
            ar = dt / (self.rot_tau + dt)
            dp = p - self.p
            if np.linalg.norm(dp) < self.deadband_pos:
                p = self.p.copy()
            else:
                self.p = self.p + ap * dp
                p = self.p.copy()
            self.q = quat_slerp(self.q, q, ar)
            q = self.q.copy()
        Tout = np.eye(4, dtype=np.float64)
        Tout[:3, 3] = p
        Tout[:3, :3] = quat_xyzw_to_rot(q)
        return Tout


class TeleVuerToRos2Node(Node):
    def __init__(self):
        super().__init__("televuer_to_ros2_pose_debug_smooth")
        self.teleimager_host = "192.168.10.102"
        self.rate_hz = 60.0
        self.use_hand_track = False
        self.rpy_degrees = False
        self.apply_wrist_calib_offset = True

        self.pub_left_wrist_rpy = self.create_publisher(Float32MultiArray, "/vr/left_wrist/xyz_rpy", 10)
        self.pub_right_wrist_rpy = self.create_publisher(Float32MultiArray, "/vr/right_wrist/xyz_rpy", 10)
        self.pub_left_wrist_quat = self.create_publisher(Float64MultiArray, "/vr/left_wrist/xyz_quat", 10)
        self.pub_right_wrist_quat = self.create_publisher(Float64MultiArray, "/vr/right_wrist/xyz_quat", 10)
        self.pub_left_wrist_world_rpy = self.create_publisher(Float32MultiArray, "/debug/vr/left_wrist_world/xyz_rpy", 10)
        self.pub_right_wrist_world_rpy = self.create_publisher(Float32MultiArray, "/debug/vr/right_wrist_world/xyz_rpy", 10)
        self.pub_left_gripper = self.create_publisher(Float32, "/vr/left_gripper", 10)
        self.pub_right_gripper = self.create_publisher(Float32, "/vr/right_gripper", 10)

        self.img_client = ImageClient(host=self.teleimager_host)
        camera_config = self.img_client.get_cam_config()
        self.tv = TeleVuerWrapper(
            use_hand_tracking=self.use_hand_track,
            binocular=camera_config["head_camera"]["binocular"],
            img_shape=camera_config["head_camera"]["image_shape"],
            display_mode="immersive",
            display_fps=camera_config["head_camera"]["fps"],
            zmq=camera_config["head_camera"]["enable_zmq"],
            webrtc=camera_config["head_camera"]["enable_webrtc"],
            webrtc_url=f"https://{self.teleimager_host}:{camera_config['head_camera']['webrtc_port']}/offer",
            apply_wrist_calib_offset=self.apply_wrist_calib_offset,
        )

        self.left_filter = PoseFilter()
        self.right_filter = PoseFilter()

        self._stop_evt = threading.Event()
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()
        self.get_logger().info(f"started rate={self.rate_hz} apply_wrist_calib_offset={self.apply_wrist_calib_offset}")

    def _publish_pose_rpy(self, T: np.ndarray, pub):
        x, y, z, r, p, yw = mat4_to_xyz_rpy(T, degrees=self.rpy_degrees)
        msg = Float32MultiArray()
        msg.data = [x, y, z, r, p, yw]
        pub.publish(msg)

    def _publish_pose_quat(self, T: np.ndarray, pub):
        q = rot_to_quat_xyzw(T[:3, :3])
        msg = Float64MultiArray()
        msg.data = [float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), float(q[0]), float(q[1]), float(q[2]), float(q[3])]
        pub.publish(msg)

    def _publish_gripper(self, tele):
        if self.use_hand_track:
            lg = float(getattr(tele, "left_hand_pinchValue", 0.0))
            rg = float(getattr(tele, "right_hand_pinchValue", 0.0))
        else:
            lg = float(getattr(tele, "left_ctrl_triggerValue", 0.0))
            rg = float(getattr(tele, "right_ctrl_triggerValue", 0.0))
        m1 = Float32(); m1.data = lg * 100.0
        m2 = Float32(); m2.data = rg * 100.0
        self.pub_left_gripper.publish(m1)
        self.pub_right_gripper.publish(m2)

    def _loop(self):
        period = 1.0 / max(self.rate_hz, 1e-6)
        while not self._stop_evt.is_set():
            t0 = time.time()
            try:
                img, _ = self.img_client.get_head_frame()
                self.tv.render_to_xr(img)
                tele = self.tv.get_tele_data()

                if getattr(tele, "left_wrist_pose", None) is not None:
                    T = self.left_filter.update(np.asarray(tele.left_wrist_pose, dtype=np.float64))
                    self._publish_pose_rpy(T, self.pub_left_wrist_rpy)
                    self._publish_pose_quat(T, self.pub_left_wrist_quat)

                if getattr(tele, "right_wrist_pose", None) is not None:
                    T = self.right_filter.update(np.asarray(tele.right_wrist_pose, dtype=np.float64))
                    self._publish_pose_rpy(T, self.pub_right_wrist_rpy)
                    self._publish_pose_quat(T, self.pub_right_wrist_quat)

                if getattr(tele, "left_wrist_pose_world", None) is not None:
                    self._publish_pose_rpy(np.asarray(tele.left_wrist_pose_world, dtype=np.float64), self.pub_left_wrist_world_rpy)
                if getattr(tele, "right_wrist_pose_world", None) is not None:
                    self._publish_pose_rpy(np.asarray(tele.right_wrist_pose_world, dtype=np.float64), self.pub_right_wrist_world_rpy)

                self._publish_gripper(tele)
            except Exception as e:
                self.get_logger().warn(f"loop exception: {repr(e)}")
            dt = time.time() - t0
            time.sleep(max(0.0, period - dt))

    def destroy_node(self):
        self._stop_evt.set()
        try:
            if self._thr.is_alive():
                self._thr.join(timeout=1.0)
        except Exception:
            pass
        try:
            self.tv.close()
        except Exception:
            pass
        super().destroy_node()


def main():
    rclpy.init()
    node = TeleVuerToRos2Node()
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
