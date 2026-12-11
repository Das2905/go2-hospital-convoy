#!/usr/bin/env python3
"""KISS-ICP LiDAR odometry for the Go2.

The kiss_icp ROS 2 package is not built for macOS, so this node wraps the algorithm from the kiss-icp Python package
(1.3.0):

    /lidar_points (PointCloud2, hesai_lidar)  ->  /kiss/odometry (nav_msgs/Odometry, odom -> base_link)
                                                  /kiss/frame    (PointCloud2, hesai_lidar: the cloud for the 2D scan)

Settings for the hospital's long corridors (55 m and more): long flat walls, floor and ceiling give ICP nothing along a
corridor, and the 16 rings' hits on them move with the robot, so a coarse voxel map pulls every scan back to "no
motion". Three changes, each tested on a straight 21.4 m corridor walk (Sim, tools/kiss_corridor_test.py,
results/kiss_corridor.txt):
  * floor and ceiling returns removed (below 0.12 m / above 2.7 m from the floor);
  * KISS-ICP's own default voxel for a 10 m range (0.1 m, 20 points per voxel);
  * the Go2's built-in odometry (/utlidar/robot_odom) as the motion prior instead of constant velocity.
Error on that walk: 1.7 % (the prior alone has 3 %). Also:
  * the cloud's own robot returns (body, legs, mast) are cut with a self-filter box (x -0.45 .. 0.20 m,
    |y| <= 0.28 m, as scan_qos_relay) before registration;
  * no deskewing: Gazebo's LiDAR captures a whole revolution at one instant, so there is no motion distortion;
  * /kiss/frame carries the whole self-filtered cloud, not KISS-ICP's frame cut at its 10 m max_range, so that the 2D
    scan for SLAM Toolbox reaches the corridors' end walls (scan range_max, launch file).
The pose is published for base_link (the static base_link -> hesai_lidar mount is a pure translation).
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2 as pc2
from kiss_icp.kiss_icp import KissICP
from kiss_icp.config import KISSConfig

LIDAR_IN_BASE = np.array([0.171, 0.0, 0.0908])            # LiDAR mount in base_link (no rotation)


def kiss_config():
    c = KISSConfig()
    c.data.deskew = False                                   # see module doc
    c.data.max_range, c.data.min_range = 10.0, 0.15
    c.mapping.voxel_size, c.mapping.max_points_per_voxel = 0.1, 20
    c.adaptive_threshold.initial_threshold, c.adaptive_threshold.min_motion_th = 2.0, 0.1
    c.registration.max_num_iterations, c.registration.convergence_criterion = 100, 0.001
    c.registration.max_num_threads = 0
    return c


def quat_from_R(R):
    w = np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    x = np.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2.0
    y = np.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2.0
    z = np.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2.0
    x = np.copysign(x, R[2, 1] - R[1, 2]); y = np.copysign(y, R[0, 2] - R[2, 0]); z = np.copysign(z, R[1, 0] - R[0, 1])
    return x, y, z, w


class KissIcpNode(Node):
    def __init__(self):
        super().__init__("kiss_icp_node")
        self.declare_parameter("self_filter_body_x_min", -0.45)
        self.declare_parameter("self_filter_body_x_max", 0.20)
        self.declare_parameter("self_filter_body_y_abs", 0.28)
        g = lambda n: float(self.get_parameter(n).value)       # noqa: E731
        # the box is given in the body frame (scan frame = hesai_lidar, x-forward, same axes)
        self.box = (g("self_filter_body_x_min"), g("self_filter_body_x_max"), g("self_filter_body_y_abs"))
        self.icp = KissICP(kiss_config())
        self.leg = []                                           # (t, 4x4) built-in odometry, for the motion prior
        self.leg_prev = None
        self.create_subscription(Odometry, "/utlidar/robot_odom", self.on_leg, 50)
        self.T_bl = np.eye(4); self.T_bl[:3, 3] = LIDAR_IN_BASE
        self.T_lb = np.linalg.inv(self.T_bl)
        self.prev = None
        self.odom_pub = self.create_publisher(Odometry, "/kiss/odometry", 10)
        self.frame_pub = self.create_publisher(PointCloud2, "/kiss/frame", qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "/lidar_points", self.on_cloud, qos_profile_sensor_data)
        self.get_logger().info("KISS-ICP: /lidar_points -> /kiss/odometry, /kiss/frame")

    def on_leg(self, m):
        p = m.pose.pose; a = 2 * np.arctan2(p.orientation.z, p.orientation.w)
        T = np.eye(4); T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]; T[:2, 3] = p.position.x, p.position.y
        self.leg.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, T)); self.leg = self.leg[-200:]

    def leg_at(self, t):
        """Built-in odometry pose closest to time t (50 Hz: within 10 ms)."""
        if not self.leg:
            return None
        k = min(range(len(self.leg)), key=lambda i: abs(self.leg[i][0] - t))
        return self.leg[k][1] if abs(self.leg[k][0] - t) < 0.05 else None

    def on_cloud(self, msg):
        p = pc2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True).astype(np.float64)
        p = p[np.isfinite(p).all(1)]
        x0, x1, ya = self.box
        p = p[~((p[:, 0] >= x0) & (p[:, 0] <= x1) & (np.abs(p[:, 1]) <= ya))]
        p = p[(p[:, 2] > -0.30) & (p[:, 2] < 2.3)]               # floor and ceiling out (lidar 0.42 m above the floor)
        if len(p) < 100:
            return
        t_cloud = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        L = self.leg_at(t_cloud)
        if L is not None and self.leg_prev is not None:
            D = np.linalg.inv(self.leg_prev) @ L                          # body motion since the last cloud
            self.icp.last_delta = self.T_lb @ D @ self.T_bl               # ... as lidar motion
        self.leg_prev = L if L is not None else self.leg_prev
        self.icp.register_frame(p, np.zeros(len(p)))
        T = self.T_bl @ self.icp.last_pose @ self.T_lb                # base_link in odom (odom = first base_link)
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        o = Odometry(); o.header.stamp = msg.header.stamp; o.header.frame_id = "odom"; o.child_frame_id = "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = T[:3, 3]
        q = quat_from_R(T[:3, :3])
        o.pose.pose.orientation.x, o.pose.pose.orientation.y, o.pose.pose.orientation.z, o.pose.pose.orientation.w = q
        if self.prev is not None and t > self.prev[0]:
            dt = t - self.prev[0]; D = np.linalg.inv(self.prev[1]) @ T          # motion in the previous body frame
            o.twist.twist.linear.x, o.twist.twist.linear.y = D[0, 3] / dt, D[1, 3] / dt
            o.twist.twist.angular.z = np.arctan2(D[1, 0], D[0, 0]) / dt
        self.prev = (t, T)
        self.odom_pub.publish(o)
        fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]
        # the 2D scan gets the whole (self-filtered) cloud. KISS-ICP's frame is cut at its 10 m max_range, so the scan
        # would never see further than 10 m whatever its own range_max; in a 65 m corridor SLAM then has nothing to
        # hold the position along the corridor, and the map came out ~2 % short (Sim, see the README)
        self.frame_pub.publish(pc2.create_cloud(msg.header, fields, p.astype(np.float32)))


def main():
    rclpy.init()
    n = KissIcpNode()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
