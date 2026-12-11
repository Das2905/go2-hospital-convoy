"""Convoy missions: the Go2 leads, the bed follows its tag. The mission gives the Go2 its goals the way an operator
does, as RViz goals on /rviz_goal_pose, so the approach-goal wrapper and wait-and-replan node handle them
unchanged. Arrival is judged on the Go2's own localization (TF map -> base_link). The bed gets nothing
from here: it only sees the tag.

Goals are written in the world (Gazebo) frame and turned into the map frame: the map was made from the mapping
drive's start pose (launch/sim.launch.py GO2_START), so map = GO2_START^-1 * world.

    ./run.sh python task/convoy_mission.py --mission ct_mri [--log out/eval/run1]
"""
import argparse, json, math, os, sys, time
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "launch"))
MAP_ORIGIN = (58.1, -0.5, math.pi)          # GO2_START of the mapping drive (world frame)
YM = -0.5
E, W, N, S = 0.0, math.pi, math.pi / 2, -math.pi / 2



def corner(jx, jy, h_in, h_out, R=4.0, step_deg=30.0, then=None):
    """Waypoints of a continuous arc through the junction at (jx, jy), from heading h_in to h_out: starts R before the
    junction centre, ends R after it. All are 'through' waypoints (the next goal is given before the Go2 stops) except
    the last; with then=(x, y, heading), the arc runs on into that final goal without a stop."""
    s = 1.0 if math.remainder(h_out - h_in, 2 * math.pi) > 0 else -1.0
    sx, sy = jx - R * math.cos(h_in), jy - R * math.sin(h_in)
    cx, cy = sx + R * math.cos(h_in + s * math.pi / 2), sy + R * math.sin(h_in + s * math.pi / 2)
    n = int(round(90.0 / step_deg)); wps = [(sx, sy, h_in, True)]
    for k in range(1, n + 1):
        h = h_in + s * math.radians(step_deg * k)
        wps.append((cx - R * math.cos(h + s * math.pi / 2), cy - R * math.sin(h + s * math.pi / 2), h, k < n or bool(then)))
    return wps + ([tuple(then)] if then else [])


# mission: list of (label, [(x, y, heading[, through]), ...]) legs, world frame. Bed-delivery poses put the bed (2.5 m behind
# the Go2's centre at the follow distance) beside the exam room's door on the corridor's centre line.
BED_BEHIND = 0.35 + 1.07 + 1.07
MISSIONS = {
    # leave the bed store (2.0 m door, straight on the door axis, turn only once the bed is out), west along the main
    # corridor, bed handed over at the CT door, on to the MRI door (the Go2 stays out of MR zone IV: 3 m away)
    "ct_mri": [
        ("out of the bed store", [(58.1, 1.0, N)]),
        ("main corridor west", [(50.0, YM, W)]),
        ("bed to the CT door", [(36.94 - BED_BEHIND, YM, W)]),
        ("bed to the MRI door", [(18.56 - BED_BEHIND, YM, W)]),
    ],
    # around two corners: main corridor -> cross corridor (north) -> north corridor (east), bed to room 36's door.
    # The Go2 walks each corner as one continuous R 4 m arc (corner() above), not a square turn: turning on the spot
    # in the middle of a junction swings the tag away from a follower still in the corridor behind (the bed lost it
    # for good, Sim), and a diagonal chord makes the bed cut the corner into the wall. A follower d = 2.6 m behind
    # (tag to the bed's axle) on an arc of radius R settles on radius sqrt(R^2 - d^2): 3.0 m for R 4 m, which keeps
    # the bed ~1.1 m clear of the inner wall corner (Calc).
    "ward_36": [
        ("out of the bed store", [(58.1, 1.0, N)]),
        ("main corridor west", [(50.0, YM, W), (36.0, YM, W)]),
        ("into the cross corridor", corner(27.45, YM, W, N, then=(27.45, 8.0, N))),
        ("into the north corridor", corner(27.45, 15.7, N, E)),
        ("bed to room 36's door", [(36.64 + BED_BEHIND, 15.7, E)]),
    ],
    # the Go2 alone (no bed): doorways of the imaging department. In through X-ray room 42's 1.4 m door and the CT
    # room's 2.0 m door, out again; never into the MRI room (MR zone IV: no ferromagnetic robot)
    "go2_imaging": [
        ("out of the bed store", [(58.1, 1.0, N)]),
        ("into X-ray room 42", [(48.8, -1.0, S), (48.8, -5.8, S)]),
        ("out to the corridor", [(48.8, -0.5, N)]),
        ("into the CT room", [(36.94, -0.5, W), (36.94, 4.6, N)]),
        ("out to the corridor", [(36.94, -0.5, S)]),
        ("to the MRI door (outside)", [(18.56, -0.5, W)]),
    ],
}
START = {"ct_mri": ((58.1, -5.0, N), (58.1, -7.5, N)), "ward_36": ((58.1, -5.0, N), (58.1, -7.5, N)),
         "go2_imaging": ((58.1, -5.0, N), None)}


def world_to_map(x, y, a):
    x0, y0, a0 = MAP_ORIGIN; c, s = math.cos(a0), math.sin(a0); dx, dy = x - x0, y - y0
    return c * dx + s * dy, -s * dx + c * dy, math.remainder(a - a0, 2 * math.pi)


class Mission(Node):
    def __init__(self):
        super().__init__("convoy_mission", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.goal_pub = self.create_publisher(PoseStamped, "/rviz_goal_pose", 10)
        self.status = self.create_publisher(String, "/mission/status", 10)
        self.tf = Buffer(); TransformListener(self.tf, self)
        self.nav_status = None; self.resends = 0; self.goals = []; self.t_sent = 0.0; self.prev_through = False
        from action_msgs.msg import GoalStatusArray
        self.create_subscription(GoalStatusArray, "/navigate_through_poses/_action/status", self.on_nav_status, 10)

    def on_nav_status(self, m):
        """Status of the newest goal, and only of one accepted after the last send: a preempted goal's late 'succeeded'
        or 'canceled' must not count for the new one."""
        new = [s for s in m.status_list if s.goal_info.stamp.sec + s.goal_info.stamp.nanosec * 1e-9 >= self.t_sent - 0.2]
        if new:
            self.nav_status = max(new, key=lambda s: (s.goal_info.stamp.sec, s.goal_info.stamp.nanosec)).status
            # 2 executing, 4 succeeded, 5 canceled, 6 aborted

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def pose(self):
        try:
            t = self.tf.lookup_transform("map", "base_link", Time()).transform
        except Exception:
            return None
        q = t.rotation
        return t.translation.x, t.translation.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def spin_for(self, s):
        t0 = time.time()
        while time.time() - t0 < s:
            rclpy.spin_once(self, timeout_sec=0.05)

    def go(self, wx, wy, wa, through=False, timeout=600.0, max_resends=5):
        """Send the goal (as an RViz click) once Nav2 is idle, and wait until the Go2's own localization is within
        0.35 m. A 'through' goal (on a corner arc) counts as reached within 1.0 m, and the goal after it is sent at once,
        so Nav2 switches to it while the Go2 keeps walking. If Nav2 ends the goal without the Go2 there, send it again
        after 2 s, as the operator would click again (counted in self.resends and logged)."""
        mx, my, ma = world_to_map(wx, wy, wa); tol = 1.0 if through else 0.35
        t_wait = self.now()
        while (rclpy.ok() and not self.prev_through and self.nav_status not in (None, 4, 5, 6)
               and self.now() - t_wait < 15.0):
            rclpy.spin_once(self, timeout_sec=0.1)                  # the previous goal is still being finished

        def send():
            g = PoseStamped(); g.header.frame_id = "map"; g.header.stamp = self.get_clock().now().to_msg()
            g.pose.position.x, g.pose.position.y = mx, my
            g.pose.orientation.z, g.pose.orientation.w = math.sin(ma / 2), math.cos(ma / 2)
            self.nav_status = None; self.t_sent = self.now(); self.goal_pub.publish(g)
        send(); t0 = self.now(); ended_at = None; n = 0
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            p = self.pose()
            if p and math.hypot(p[0] - mx, p[1] - my) < tol:
                self.goals.append(dict(goal_map=[round(mx, 3), round(my, 3), round(ma, 4)], goal_world=[wx, wy, wa],
                                       through=through, t_sent=round(t0, 2), t_reached=round(self.now(), 2), resends=n))
                self.prev_through = through
                return True, self.now() - t0
            if self.nav_status == 2:
                ended_at = None
            if self.nav_status in (4, 6) and ended_at is None:
                ended_at = self.now()
            if ended_at is not None and self.now() - ended_at > 2.0:
                if n >= max_resends:
                    return False, self.now() - t0
                n += 1; self.resends += 1; ended_at = None
                why = "aborted" if self.nav_status == 6 else "ended"
                print(f"  Nav2 {why} the goal short of it: sent again ({n})", flush=True); send()
            if self.now() - t0 > timeout:
                return False, self.now() - t0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mission", default="ct_mri", choices=list(MISSIONS))
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    rclpy.init(); m = Mission()
    from nav_msgs.msg import OccupancyGrid                   # start once Nav2's global costmap is up (an operator
    from rclpy.qos import QoSProfile, DurabilityPolicy       # clicks once RViz shows it); earlier goals are aborted
    got = []                                                 # with "Costmap timed out waiting for update"
    m.create_subscription(OccupancyGrid, "/global_costmap/costmap", lambda msg: got.append(1),
                          QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    while rclpy.ok() and (m.pose() is None or not got):
        m.spin_for(0.5)
    m.spin_for(5.0)
    results = []
    for label, wps in MISSIONS[a.mission]:
        m.status.publish(String(data=json.dumps({"leg": label, "state": "start"})))
        t_leg = 0.0; ok = True
        for wp in wps:
            ok, dt = m.go(*wp); t_leg += dt
            if not ok:
                break
        results.append({"leg": label, "ok": ok, "t_s": round(t_leg, 1), "resends_total": m.resends})
        m.status.publish(String(data=json.dumps({"leg": label, "state": "done" if ok else "failed", "t_s": t_leg})))
        print(f"{label:28s} {'ok' if ok else 'FAILED'} {t_leg:6.1f} s", flush=True)
        if not ok:
            break
        m.spin_for(4.0)                                 # the bed closes up before the next leg
    if a.log:
        os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
        json.dump(dict(mission=a.mission, legs=results, goals=m.goals, resends=m.resends),
                  open(f"{a.log}_mission.json", "w"), indent=1)


if __name__ == "__main__":
    main()
