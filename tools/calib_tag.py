"""Tag-size calibration (Sim vs Calc): the bed is placed at known distances straight behind the standing Go2 and the
follow camera's image is run through the follower's own detector and size measure (w = sqrt(area)).

Calc: pinhole w = f s / d with f from camera_info and s = 0.12 m, so the follower's set point of 44 px is d = f 0.12 / 44.
Sim: the measured w, detection, and the metric range f s / w the follower logs (extension) against the true d.

Needs the simulation with the bed and nothing else driving it:
    ./run.sh ros2 launch launch/sim.launch.py gui:=false bed:=true &
    ./run.sh python tools/calib_tag.py            -> out/eval/calib_tag.txt
"""
import math, os, sys, time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from gz.transport13 import Node as GzNode
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.boolean_pb2 import Boolean

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "follower"), os.path.join(ROOT, "description")]
from bed_follower import select_target_tag, tag_width, TARGET_WIDTH, WIDTH_TOO_CLOSE  # noqa: E402
from go2 import MAST_X  # noqa: E402
from bed import FOLLOW_CAM  # noqa: E402
from pupil_apriltags import Detector  # noqa: E402

GO2 = (58.1, -0.5, math.pi)            # the Go2 stands facing west in the main corridor (launch/sim.launch.py default)
DISTS = [0.6, 0.8, 1.0, 1.15, 1.3, 1.5, 1.8, 2.1, 2.5, 3.0, 3.5, 4.0, 5.0]


class Cal(Node):
    def __init__(self):
        super().__init__("calib_tag", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.img = None; self.fx = None
        self.create_subscription(Image, "/bed/follow_camera/image", lambda m: setattr(self, "img", m), qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/bed/follow_camera/camera_info", lambda m: setattr(self, "fx", m.k[0]),
                                 qos_profile_sensor_data)

    def stamp(self, m):
        return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def set_pose(gz, name, x, y, yaw):
    p = Pose(); p.name = name; p.position.x, p.position.y, p.position.z = x, y, 0.0
    p.orientation.z, p.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    gz.request("/world/hospital/set_pose", p, Pose, Boolean, 2000)


def main():
    rclpy.init(); n = Cal(); gz = GzNode(); det = Detector(families="tag36h11", nthreads=2, quad_decimate=1.0, refine_edges=1)
    while n.fx is None or n.img is None:
        rclpy.spin_once(n, timeout_sec=0.1)
    f = n.fx; gx, gy, gyaw = GO2
    tag_x = gx + math.cos(gyaw) * MAST_X                        # the tag face, world x (the Go2 faces -x)
    rows = []
    for d in DISTS:
        bx = tag_x - math.cos(gyaw) * (d + FOLLOW_CAM[0])        # the bed behind, facing the same way
        set_pose(gz, "hospital_bed", bx, gy, gyaw)
        t_set = n.get_clock().now().nanoseconds * 1e-9
        ws = []; seen = 0; frames = 0
        while frames < 10:
            rclpy.spin_once(n, timeout_sec=0.1)
            if n.img is None or n.stamp(n.img) < t_set + 0.8:
                continue
            m = n.img; n.img = None; frames += 1
            g = cv2.cvtColor(np.ascontiguousarray(np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[:, :, :3]), cv2.COLOR_RGB2GRAY)
            tag, _ = select_target_tag(det.detect(g))
            if tag is not None:
                seen += 1; ws.append(tag_width(np.asarray(tag.corners)))
        w = float(np.mean(ws)) if ws else math.nan
        rows.append((d, f * 0.12 / d, w, seen / frames, f * 0.12 / w if ws else math.nan))
        print(f"d {d:4.2f} m  w Calc {f * 0.12 / d:5.1f} px  Sim {w:5.1f} px  detected {seen}/{frames}", flush=True)
    set_pose(gz, "hospital_bed", 58.1, -6.4, math.pi / 2)
    lines = ["Tag size vs distance — follow camera, tag36h11 120 mm (Calc: pinhole; Sim: measured in Gazebo)",
             f"f = {f:.1f} px; set point 44 px <=> {f * 0.12 / TARGET_WIDTH:.2f} m, too close 79 px <=> "
             f"{f * 0.12 / WIDTH_TOO_CLOSE:.2f} m, full speed below 27 px <=> beyond {f * 0.12 / 27:.2f} m (Calc)", "",
             "  d [m]   w Calc [px]   w Sim [px]   detected   range f*s/w [m] (Sim)"]
    lines += [f"  {d:5.2f}   {wc:8.1f}     {ws:8.1f}     {100 * r:5.0f} %    {rg:6.3f}" for d, wc, ws, r, rg in rows]
    ok = [(d, rg) for d, _, _, _, rg in rows if np.isfinite(rg)]
    if ok:
        e = np.array([rg - d for d, rg in ok]); lines.append(f"\nrange error (Sim): mean {e.mean():+.3f} m, max |e| {np.abs(e).max():.3f} m")
    txt = "\n".join(lines); print(txt)
    os.makedirs(os.path.join(ROOT, "out", "eval"), exist_ok=True)
    open(os.path.join(ROOT, "out", "eval", "calib_tag.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
