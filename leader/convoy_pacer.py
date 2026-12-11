#!/usr/bin/env python3
"""Convoy pacer: the Go2 keeps to its follower's pace using its own LiDAR, still without any link between the two
robots. Without it the leader walks its route whatever the follower does, and a follower that loses the tag in a
sharp turn stays lost.

The Go2 looks behind itself in its XT16 cloud (/lidar_points: rear sector, +-REAR_HALF_DEG around 180 deg, beyond
the self-filter, from Z_BAND above the floor) and takes the nearest return as the follower's gap. Not the 2D /scan:
that keeps only returns from the LiDAR's own height up (z >= -0.04 m), and most of a hospital bed is below
the Go2's LiDAR (0.43 m up): only a narrow part of the bed reached /scan, and it dropped in and out as the body bobs
(measured: 18 beams; the pacer flickered between "follow" and "wait" every second). Nav2's velocity command (the velocity smoother's
output, remapped to /cmd_vel_nav2) is scaled before it reaches the Sport API bridge (/cmd_vel):

    gap <= GAP_OK                full speed
    GAP_OK .. GAP_STOP           linearly down to 0
    beyond GAP_STOP or nothing   stand and wait (turning on the spot allowed at half rate: it helps the follower
                                 find the tag again); after LOST_S the state is "lost" (an alarm for the staff): the
                                 Go2 still waits, it never walks away from the patient's bed

    ./run.sh python leader/convoy_pacer.py --ros-args -p use_sim_time:=true [-p enabled:=false]
"""
import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from std_msgs.msg import String

REAR_HALF_DEG = 35.0
MIN_R = 0.55                  # self-filter range (the scan's rear self-filter, 0.55 m)
LIDAR_Z = 0.43                # XT16 above the floor (measured: the floor at z -0.43 m in hesai_lidar)
Z_BAND = (0.15, 1.30)         # m above the floor: the bed's frame, bumper, mattress and foot board
GAP_OK, GAP_STOP = 2.4, 3.6   # m from the LiDAR (0.52 m ahead of the Go2's tail): bumper gap ~1.9 / 3.1 m
LOST_S = 30.0


class ConvoyPacer(Node):
    def __init__(self):
        super().__init__("convoy_pacer")
        self.declare_parameter("enabled", True)
        self.enabled = self.get_parameter("enabled").value
        self.create_subscription(PointCloud2, "/lidar_points", self.on_cloud,
                                 QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=2))
        self.create_subscription(Twist, "/cmd_vel_nav2", self.on_cmd, 10)
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.state_pub = self.create_publisher(String, "/convoy/pacer", 10)
        self.gap = None; self.wait_since = None; self.last_state = None
        self.get_logger().info(f"convoy pacer {'on' if self.enabled else 'off (pass-through)'}")

    def on_cloud(self, m):
        p = pc2.read_points_numpy(m, field_names=("x", "y", "z"), skip_nans=True)
        if not len(p):
            self.gap = None; return
        x, y, z = p[:, 0], p[:, 1], p[:, 2] + LIDAR_Z
        r = np.hypot(x, y)
        rear = (x < 0) & (np.abs(y) <= -x * math.tan(math.radians(REAR_HALF_DEG)))          # +-REAR_HALF_DEG about 180 deg
        ok = rear & (r > MIN_R) & (z > Z_BAND[0]) & (z < Z_BAND[1])
        self.gap = float(r[ok].min()) if ok.any() else None

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_cmd(self, c):
        out = Twist(); out.linear.x, out.linear.y, out.angular.z = c.linear.x, c.linear.y, c.angular.z
        state = "off"
        if self.enabled:
            g = self.gap
            if g is not None and g <= GAP_OK:
                k, state = 1.0, "follow"; self.wait_since = None
            elif g is not None and g < GAP_STOP:
                k, state = (GAP_STOP - g) / (GAP_STOP - GAP_OK), "slow"; self.wait_since = None
            else:
                if self.wait_since is None:
                    self.wait_since = self.now()
                waited = self.now() - self.wait_since
                k, state = 0.0, ("wait" if waited < LOST_S else "lost")
            out.linear.x *= k; out.linear.y *= k
            if state in ("wait", "lost"):
                out.angular.z *= 0.5
        self.pub.publish(out)
        if state != self.last_state:
            self.state_pub.publish(String(data=state)); self.last_state = state
            self.get_logger().info(f"pacer: {state} (gap {self.gap if self.gap is None else round(self.gap, 2)})")


def main():
    rclpy.init(); n = ConvoyPacer()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
