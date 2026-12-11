"""Log the Go2's estimated poses against Gazebo's true pose (evaluation only): CSV with sim time, true pose
(relative to the start pose, i.e. in the odom/map frame the robot starts with), KISS-ICP odometry (/odom) and the
map pose (TF map -> base_link) with the stamp of that transform (map_t: SLAM Toolbox's map -> odom can lag seconds
behind while it optimises a large graph; tools/pose_stats.py compares the map pose with the truth at map_t and
reports the lag separately).

    ./run.sh python task/pose_logger.py out/eval/mapping_poses.csv            # truth relative to its first pose
    ./run.sh python task/pose_logger.py out/eval/nav_poses.csv map            # truth in the saved map's frame
"""
import csv, math, os, sys
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from nav_msgs.msg import Odometry, Path
import numpy as np
from tf2_ros import Buffer, TransformListener


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class PoseLogger(Node):
    def __init__(self, path, origin=None):
        super().__init__("pose_logger", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.f = open(path, "w", newline=""); self.w = csv.writer(self.f)
        self.w.writerow(["t", "true_x", "true_y", "true_yaw", "odom_x", "odom_y", "odom_yaw", "map_x", "map_y", "map_yaw", "map_t", "xtrack"])
        self.t0 = origin; self.odom = None; self.n = 0
        self.tf = Buffer(); TransformListener(self.tf, self)
        self.create_subscription(Odometry, "/odom", lambda m: setattr(self, "odom", m), 10)
        self.plan = None                                            # Nav2's latest global plan (map frame), for the
        self.create_subscription(Path, "/plan", self.on_plan, 10)   # cross-track error of the true pose
        self.create_subscription(Odometry, "/go2/truth", self.on_truth, 10)

    def on_plan(self, m):
        self.plan = np.array([[p.pose.position.x, p.pose.position.y] for p in m.poses]) if len(m.poses) > 1 else None

    def xtrack(self, x, y):
        """Distance from (x, y) to the plan polyline (m); only while a plan is being followed."""
        P = self.plan
        if P is None or self.t0 is None:
            return ""
        a, b = P[:-1], P[1:]; ab = b - a; L2 = np.maximum((ab ** 2).sum(1), 1e-12)
        u = np.clip(((np.array([x, y]) - a) * ab).sum(1) / L2, 0, 1)
        return f"{np.min(np.hypot(*(a + u[:, None] * ab - (x, y)).T)):.4f}"

    def on_truth(self, m):
        p = m.pose.pose; x, y, yaw = p.position.x, p.position.y, yaw_of(p.orientation)
        if self.t0 is None:
            self.t0 = (x, y, yaw)
        x0, y0, a0 = self.t0; c, s = math.cos(a0), math.sin(a0)
        rx, ry = c * (x - x0) + s * (y - y0), -s * (x - x0) + c * (y - y0)
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.n += 1
        if self.n % 10:                                             # 5 Hz of the 50 Hz truth
            return
        row = [f"{t:.2f}", f"{rx:.4f}", f"{ry:.4f}", f"{math.remainder(yaw - a0, 2 * math.pi):.4f}"]
        if self.odom is not None:
            o = self.odom.pose.pose; row += [f"{o.position.x:.4f}", f"{o.position.y:.4f}", f"{yaw_of(o.orientation):.4f}"]
        else:
            row += ["", "", ""]
        try:
            ts = self.tf.lookup_transform("map", "base_link", Time()); tr = ts.transform
            row += [f"{tr.translation.x:.4f}", f"{tr.translation.y:.4f}", f"{yaw_of(tr.rotation):.4f}",
                    f"{ts.header.stamp.sec + ts.header.stamp.nanosec * 1e-9:.2f}"]
        except Exception:
            row += ["", "", "", ""]
        row.append(self.xtrack(rx, ry))
        self.w.writerow(row); self.f.flush()


def main():
    origin = None
    if len(sys.argv) > 2 and sys.argv[2] == "map":                  # the mapping drive's start (launch/sim.launch.py)
        origin = (58.1, -0.5, math.pi)
    rclpy.init(); n = PoseLogger(sys.argv[1] if len(sys.argv) > 1 else "out/eval/poses.csv", origin)
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
