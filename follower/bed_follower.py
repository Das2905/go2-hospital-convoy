#!/usr/bin/env python3
"""The hospital bed follows the Go2 by its AprilTag. No map, no planner, no link to the Go2: one camera image in,
one velocity command out. The control law comes from my earlier camera-only follower for a small two-wheeled robot.

The law: tag36h11 ids 0 (centre), 1 (left), 2 (right), centre preferred, side-tag aim shift 85 px; size
w = sqrt(area of the corner quadrilateral); steering deadband 0.12, gain 0.25, edge gain 0.55 beyond 0.30 with speed
x0.65, clamp 0.18; speed law with the 44 px set point: back off (-0.12) at 79 px, hold from 44 px, 0.12..0.52 between
27 and 44 px, 0.52 below; wheels v +- steer, clamped to [-0.3, 1.0], no reversed wheel while the tag is seen; 0.35 s
coast (one-wheel turn 0.08 towards the last side, or 0.06 straight on) then stop; raw grayscale first,
adaptive-threshold image as the fallback; per-frame log (follow_<tag>.csv).

On the bed:
  * wheel commands -> bed velocity: v = K_V (L + R) / 2, w = K_V (R - L) / TRACK (K_V 0.9 m/s per unit: top 0.47 m/s,
    the Go2 walks 0.30 m/s; TRACK 0.82 m, the bed's wheel track: at most 0.40 rad/s from steering);
  * the detector is pupil-apriltags (the AprilTag 3 library).

Extensions, each switchable:
  * search:      after the coast, turn on the spot towards the side the tag was last seen (0.25 rad/s, up to 90 deg)
                 instead of stopping; stop if that finds nothing;
  * lidar_guard: the bed's own LiDARs stop it if anything is in its path within 0.45 m of the bumper (forward
                 command only), whatever the camera says (the Go2's legs, a person stepping in between);
  * range_m:     metric distance to the tag from its size, f s / w (f from camera_info, s = 0.12 m), logged.

    ./run.sh python follower/bed_follower.py --ros-args -p use_sim_time:=true [-p search:=false] [-p lidar_guard:=false]
                                                         [-p log:=out/follow/run1]
"""
import csv, math, os, time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import String
from pupil_apriltags import Detector

# ---------------- follower law ----------------
CAM_W, CAM_H = 640, 480
CENTER_TAG_ID, LEFT_TAG_ID, RIGHT_TAG_ID = 0, 1, 2
TRACK_TAG_IDS = (CENTER_TAG_ID, LEFT_TAG_ID, RIGHT_TAG_ID)
SIDE_TAG_CENTER_OFFSET_PX = 85.0
TARGET_WIDTH = 44
WIDTH_TOO_CLOSE = 79
DETECT_ADAPTIVE_FALLBACK = True
STEER_GAIN_NORMAL, STEER_GAIN_EDGE = 0.25, 0.55
MAX_STEER, EDGE_OFFSET, EDGE_SPEED_SCALE = 0.18, 0.30, 0.65
STEER_DEADBAND, LAST_DIR_OFFSET = 0.12, 0.10
MAX_FORWARD_SPEED, MIN_TRACK_SPEED = 0.52, 0.12
LOST_SEARCH_S, COAST_TURN_RATE, COAST_FORWARD_RATE = 0.35, 0.08, 0.06
# ---------------- bed ----------------
K_V, TRACK = 0.9, 0.82
TAG_SIZE = 0.12
SEARCH_RATE, SEARCH_MAX_RAD = 0.25, math.pi / 2
GUARD_DIST, GUARD_HALF_W = 0.45, 0.58
BED_FRONT = 1.07


def select_target_tag(results):
    """Centre tag first, then a side tag with the aim shifted to the leader's centre line."""
    visible = {tag.tag_id: tag for tag in results if tag.tag_id in TRACK_TAG_IDS}
    if CENTER_TAG_ID in visible:
        return visible[CENTER_TAG_ID], 0.0
    if LEFT_TAG_ID in visible:
        return visible[LEFT_TAG_ID], SIDE_TAG_CENTER_OFFSET_PX
    if RIGHT_TAG_ID in visible:
        return visible[RIGHT_TAG_ID], -SIDE_TAG_CENTER_OFFSET_PX
    return None, 0.0


def tag_width(c):
    """Tag size: sqrt of the corner quadrilateral's area (shoelace)."""
    area = 0.5 * abs((c[0, 0] * c[1, 1] - c[1, 0] * c[0, 1]) + (c[1, 0] * c[2, 1] - c[2, 0] * c[1, 1])
                     + (c[2, 0] * c[3, 1] - c[3, 0] * c[2, 1]) + (c[3, 0] * c[0, 1] - c[0, 0] * c[3, 1]))
    return float(np.sqrt(area))


def speed_from_width(w):
    """Forward speed from the tag size (44 px set point)."""
    if w >= WIDTH_TOO_CLOSE:
        return -0.12
    if w >= TARGET_WIDTH:
        return 0.0
    if w < 27:
        return MAX_FORWARD_SPEED
    gap = (TARGET_WIDTH - w) / max(TARGET_WIDTH - 27, 1)
    return MIN_TRACK_SPEED + gap * (MAX_FORWARD_SPEED - MIN_TRACK_SPEED)


class BedFollower(Node):
    def __init__(self):
        super().__init__("bed_follower")
        self.declare_parameter("search", True)
        self.declare_parameter("lidar_guard", True)
        self.declare_parameter("log", "")
        self.search = self.get_parameter("search").value
        self.guard = self.get_parameter("lidar_guard").value
        self.det = Detector(families="tag36h11", nthreads=2, quad_decimate=1.0, refine_edges=1)
        self.cmd = self.create_publisher(Twist, "/bed/cmd_vel", 10)
        self.state_pub = self.create_publisher(String, "/bed/follower/state", 10)
        self.create_subscription(Image, "/bed/follow_camera/image", self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/bed/follow_camera/camera_info", self.on_info, qos_profile_sensor_data)
        self.fx = None
        self.blocked_until = 0.0
        if self.guard:
            import sys
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "description"))
            from bed import LIDARS
            self.lidars = LIDARS
            for ln in LIDARS:
                self.create_subscription(LaserScan, f"/bed/{ln}/scan", lambda m, n=ln: self.on_scan(n, m), qos_profile_sensor_data)
        self.locked = False; self.last_dir = 0.0; self.last_seen = 0.0
        self.search_turned = 0.0; self.last_t = None; self.last_log_state = None
        self.t0 = None
        log = self.get_parameter("log").value
        self.writer = None
        if log:
            os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
            self.logf = open(f"{log}.csv", "w", newline=""); self.writer = csv.writer(self.logf)
            self.writer.writerow(["t_s", "detected", "tag_id", "raw_cx", "aim_cx", "w", "offset", "state", "L", "R",
                                  "adaptive", "v_mps", "w_rps", "range_m", "guard"])
        self.get_logger().info(f"bed follower: search {self.search}, lidar_guard {self.guard}")

    def on_info(self, m):
        self.fx = m.k[0]

    def on_scan(self, name, m):
        """lidar_guard: anything in the bed's path within GUARD_DIST of the foot-end bumper blocks forward motion."""
        lx, ly, _, yaw = self.lidars[name]
        r = np.asarray(m.ranges, float); a = m.angle_min + np.arange(len(r)) * m.angle_increment
        ok = np.isfinite(r) & (r > m.range_min)
        x = lx + r[ok] * np.cos(a[ok] + yaw); y = ly + r[ok] * np.sin(a[ok] + yaw)
        hit = (x > BED_FRONT) & (x < BED_FRONT + GUARD_DIST) & (np.abs(y) < GUARD_HALF_W)
        if hit.any():
            self.blocked_until = self.now() + 0.3

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_image(self, msg):
        now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.t0 is None:
            self.t0 = now
        dt = 0.0 if self.last_t is None else max(0.0, min(0.2, now - self.last_t)); self.last_t = now
        rgb = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)[:, :, :3]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        adaptive = 0
        results = self.det.detect(gray)
        target, shift = select_target_tag(results)
        if target is None and DETECT_ADAPTIVE_FALLBACK:
            g2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
            target, shift = select_target_tag(self.det.detect(g2)); adaptive = int(target is not None)
        raw_cx = aim_cx = w = offset = rng = float("nan"); tag_id = -1
        if target is not None:
            raw_cx = float(target.center[0]); aim_cx = raw_cx + shift; tag_id = target.tag_id
            w = tag_width(np.asarray(target.corners)); offset = (aim_cx - CAM_W / 2.0) / (CAM_W / 2.0)
            if self.fx:
                rng = self.fx * TAG_SIZE / w
            self.locked = True; self.search_turned = 0.0
            self.last_dir = 0.0 if abs(offset) <= LAST_DIR_OFFSET else (1.0 if offset > 0 else -1.0)
            self.last_seen = now
            if abs(offset) < STEER_DEADBAND:
                steer, scale, state = 0.0, 1.0, "OBS"
            elif abs(offset) > EDGE_OFFSET:
                steer, scale, state = max(min(STEER_GAIN_EDGE * offset, MAX_STEER), -MAX_STEER), EDGE_SPEED_SCALE, "OBS-EDGE"
            else:
                steer, scale, state = max(min(STEER_GAIN_NORMAL * offset, MAX_STEER), -MAX_STEER), 1.0, "OBS"
            speed = speed_from_width(w) * scale
            L = max(min(speed + steer, 1.0), -0.3); R = max(min(speed - steer, 1.0), -0.3)
            if speed >= 0.0:
                L, R = max(L, 0.0), max(R, 0.0)
        else:
            lost = (now - self.last_seen) if self.locked else 999.0
            if self.locked and lost < LOST_SEARCH_S:
                if self.last_dir != 0.0:
                    L, R = (COAST_TURN_RATE, 0.0) if self.last_dir > 0 else (0.0, COAST_TURN_RATE)
                    state = f"COAST-TURN({lost:.2f}s)"
                else:
                    L = R = COAST_FORWARD_RATE; state = f"COAST-FWD({lost:.2f}s)"
            elif self.search and self.locked and self.last_dir != 0.0 and self.search_turned < SEARCH_MAX_RAD:
                L = R = 0.0; state = "SEARCH"
            else:
                L = R = 0.0; state = "STOP" if not self.locked else f"STOP/lost_tag({lost:.2f}s)"
        v = K_V * (L + R) / 2.0
        wz = K_V * (R - L) / TRACK
        if state == "SEARCH":                                   # extension: turn on the spot towards the last side
            wz = -self.last_dir * SEARCH_RATE; self.search_turned += SEARCH_RATE * dt
        guard = int(self.guard and v > 0.0 and self.now() < self.blocked_until)
        if guard:
            v = 0.0; state = state + "+GUARD"
        t = Twist(); t.linear.x = v; t.angular.z = wz
        self.cmd.publish(t)
        base = state.split("(")[0]
        if base != (self.last_log_state or "").split("(")[0]:
            self.get_logger().info(f"[{now:.2f}] {state} id={tag_id} w={w:5.1f} offset={offset:+.2f} v={v:+.2f} w={wz:+.2f}")
            self.state_pub.publish(String(data=base))
            self.last_log_state = state
        if self.writer:
            f = lambda x: "" if isinstance(x, float) and math.isnan(x) else (f"{x:.4f}" if isinstance(x, float) else x)  # noqa: E731
            self.writer.writerow([f"{now - self.t0:.3f}", int(target is not None), tag_id, f(raw_cx), f(aim_cx), f(w),
                                  f(offset), state, f"{L:.3f}", f"{R:.3f}", adaptive, f"{v:.3f}", f"{wz:.3f}", f(rng), guard])
            self.logf.flush()


def main():
    rclpy.init()
    n = BedFollower()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            n.cmd.publish(Twist())
        except Exception:
            pass


if __name__ == "__main__":
    main()
