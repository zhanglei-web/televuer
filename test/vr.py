#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys, time, threading
import numpy as np

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray

# === 你项目里的路径 hack（沿用你的写法）===
this_file = os.path.abspath(__file__)
project_root = os.path.abspath(os.path.join(os.path.dirname(this_file), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from televuer import TeleVuerWrapper
from teleimager.image_client import ImageClient


def mat4_to_xyz_rpy(T: np.ndarray, degrees: bool = False):
    """
    从 4x4 pose 矩阵中取出 xyz + rpy
    采用 ZYX (yaw-pitch-roll) 分解：
        R = Rz(yaw) * Ry(pitch) * Rx(roll)
    返回 (x, y, z, roll, pitch, yaw)

    注意：欧拉角有奇异点（pitch 接近 ±90°）时会退化，这是正常的。
    """
    assert T.shape == (4, 4)
    x, y, z = T[0, 3], T[1, 3], T[2, 3]
    R = T[:3, :3]

    pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    if abs(np.cos(pitch)) < 1e-6:
        # gimbal lock
        roll = 0.0
        yaw = np.arctan2(-R[0, 1], R[1, 1])
    else:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw  = np.arctan2(R[1, 0], R[0, 0])

    if degrees:
        roll, pitch, yaw = np.degrees([roll, pitch, yaw])

    return float(x), float(y), float(z), float(roll), float(pitch), float(yaw)


def safe_float(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return float(default)


class TeleVuerToRos2Node(Node):
    """
    从 TeleVuerWrapper 读取 head / 左右手腕 pose，转 xyz+rpy 发布到 ROS2；
    同时发布左右 gripper 值（默认用 trigger/pinch 作为 gripper proxy）。
    """

    def __init__(self):
        super().__init__("televuer_to_ros2_rpy_gripper")

        # ===== 你只改这里 =====
        self.teleimager_host = "192.168.10.102"
        self.rate_hz = 60.0
        self.use_hand_track = False  # True 时用 pinch 作为 gripper，False 用 trigger 作为 gripper
        self.rpy_degrees = False     # True 输出角度制；False 输出弧度
        # =====================

        # --- publishers ---
        # pose: [x,y,z, roll,pitch,yaw]
        self.pub_head_rpy        = self.create_publisher(Float32MultiArray, "/vr/head/xyz_rpy", 10)
        self.pub_left_wrist_rpy  = self.create_publisher(Float32MultiArray, "/vr/left_wrist/xyz_rpy", 10)
        self.pub_right_wrist_rpy = self.create_publisher(Float32MultiArray, "/vr/right_wrist/xyz_rpy", 10)

        # gripper: scalar
        self.pub_left_gripper  = self.create_publisher(Float32, "/vr/left_gripper", 10)
        self.pub_right_gripper = self.create_publisher(Float32, "/vr/right_gripper", 10)

        # init teleimager + televuer（沿用你稳定写法：从 teleimager 取 config）
        self.get_logger().info("Init ImageClient + TeleVuerWrapper ...")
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
        )

        self._stop_evt = threading.Event()
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()

        self.get_logger().info(f"Node started. rate={self.rate_hz}Hz")

    def _publish_pose_rpy(self, T, pub: rclpy.publisher.Publisher):
        T = np.array(T, dtype=np.float64)
        if T.shape != (4, 4):
            return
        x, y, z, roll, pitch, yaw = mat4_to_xyz_rpy(T, degrees=self.rpy_degrees)
        msg = Float32MultiArray()
        msg.data = [x, y, z, roll, pitch, yaw]
        pub.publish(msg)

    def _publish_gripper(self, tele):
        """
        默认映射：
        - 控制器模式：triggerValue 当 gripper
        - 手势模式：pinchValue 当 gripper
        """
        if self.use_hand_track:
            lg = safe_float(getattr(tele, "left_hand_pinchValue", 0.0), 0.0)
            rg = safe_float(getattr(tele, "right_hand_pinchValue", 0.0), 0.0)
        else:
            lg = safe_float(getattr(tele, "left_ctrl_triggerValue", 0.0), 0.0)
            rg = safe_float(getattr(tele, "right_ctrl_triggerValue", 0.0), 0.0)

        m1 = Float32(); m1.data = lg*100
        m2 = Float32(); m2.data = rg*100
        self.pub_left_gripper.publish(m1)
        self.pub_right_gripper.publish(m2)

    def _loop(self):
        period = 1.0 / max(self.rate_hz, 1e-6)

        while not self._stop_evt.is_set():
            t0 = time.time()
            try:
                # 沿用你的写法：每帧拉图像 -> render_to_xr -> get_tele_data
                img, _ = self.img_client.get_head_frame()
                self.tv.render_to_xr(img)

                tele = self.tv.get_tele_data()

                # head xyz+rpy
                if getattr(tele, "head_pose", None) is not None:
                    self._publish_pose_rpy(tele.head_pose, self.pub_head_rpy)

                # wrists xyz+rpy
                if getattr(tele, "left_wrist_pose", None) is not None:
                    self._publish_pose_rpy(tele.left_wrist_pose, self.pub_left_wrist_rpy)

                if getattr(tele, "right_wrist_pose", None) is not None:
                    self._publish_pose_rpy(tele.right_wrist_pose, self.pub_right_wrist_rpy)

                # gripper scalar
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
