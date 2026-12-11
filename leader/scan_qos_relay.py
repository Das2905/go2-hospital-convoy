#!/usr/bin/env python3
# From my Go2 navigation code, unchanged (use_sim_time is set by launch/leader.launch.py).
"""
Relay /scan_raw (BEST_EFFORT) → /scan (RELIABLE).

pointcloud_to_laserscan hardcodes BEST_EFFORT QoS on its publisher.
This relay subscribes with BEST_EFFORT and republishes with RELIABLE
so that both slam_toolbox and RViz can receive /scan without QoS issues.

It can also remove very close rear-sector returns caused by robot-mounted
hardware. This is a self-filter for attachments such as the rear orange
board; those points move with the robot and should not be treated as map
features or costmap obstacles.
"""
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import LaserScan


class ScanQoSRelay(Node):
    def __init__(self):
        super().__init__('scan_qos_relay')

        self.declare_parameter('enable_self_filter', True)
        self.declare_parameter('self_filter_max_range', 0.45)
        self.declare_parameter('self_filter_rear_angle_min_deg', 120.0)
        self.declare_parameter('self_filter_body_x_min', -0.45)
        self.declare_parameter('self_filter_body_x_max', 0.20)
        self.declare_parameter('self_filter_body_y_abs', 0.28)

        self.enable_self_filter = self.get_parameter(
            'enable_self_filter'
        ).value
        self.self_filter_max_range = self.get_parameter(
            'self_filter_max_range'
        ).value
        rear_angle_deg = self.get_parameter(
            'self_filter_rear_angle_min_deg'
        ).value
        self.self_filter_rear_angle_min = math.radians(rear_angle_deg)
        self.self_filter_body_x_min = self.get_parameter(
            'self_filter_body_x_min'
        ).value
        self.self_filter_body_x_max = self.get_parameter(
            'self_filter_body_x_max'
        ).value
        self.self_filter_body_y_abs = self.get_parameter(
            'self_filter_body_y_abs'
        ).value
        self._last_filter_log = 0.0

        # Subscribe to /scan_raw with BEST_EFFORT (matches pointcloud_to_laserscan)
        sub_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        self.sub = self.create_subscription(
            LaserScan, '/scan_raw', self.callback, sub_qos
        )

        # Publish to /scan with RELIABLE (works with RViz and slam_toolbox)
        pub_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        self.pub = self.create_publisher(LaserScan, '/scan', pub_qos)

        self.get_logger().info(
            'Relaying /scan_raw (BEST_EFFORT) → /scan (RELIABLE)'
        )
        if self.enable_self_filter:
            self.get_logger().info(
                'Self-filter enabled: removing rear returns with '
                f'|angle| >= {rear_angle_deg:.1f} deg and '
                f'range <= {self.self_filter_max_range:.2f} m'
            )
            self.get_logger().info(
                'Self-filter body box: '
                f'x=[{self.self_filter_body_x_min:.2f}, '
                f'{self.self_filter_body_x_max:.2f}] m, '
                f'|y| <= {self.self_filter_body_y_abs:.2f} m'
            )

    def callback(self, msg: LaserScan):
        if not self.enable_self_filter:
            self.pub.publish(msg)
            return

        out = LaserScan()
        out.header = msg.header
        out.angle_min = msg.angle_min
        out.angle_max = msg.angle_max
        out.angle_increment = msg.angle_increment
        out.time_increment = msg.time_increment
        out.scan_time = msg.scan_time
        out.range_min = msg.range_min
        out.range_max = msg.range_max
        out.ranges = list(msg.ranges)
        out.intensities = list(msg.intensities)

        filtered = 0
        for i, r in enumerate(out.ranges):
            if not math.isfinite(r) or r > self.self_filter_max_range:
                continue
            angle = msg.angle_min + i * msg.angle_increment
            angle = math.atan2(math.sin(angle), math.cos(angle))
            x = r * math.cos(angle)
            y = r * math.sin(angle)

            inside_body_box = (
                self.self_filter_body_x_min <= x <= self.self_filter_body_x_max
                and abs(y) <= self.self_filter_body_y_abs
            )
            in_rear_sector = abs(angle) >= self.self_filter_rear_angle_min

            if inside_body_box or in_rear_sector:
                out.ranges[i] = float('inf')
                filtered += 1

        now = time.monotonic()
        if filtered > 0 and now - self._last_filter_log > 5.0:
            self.get_logger().info(
                f'Self-filter removed {filtered} close rear scan returns'
            )
            self._last_filter_log = now

        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = ScanQoSRelay()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
