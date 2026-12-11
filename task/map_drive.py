"""The mapping drive: the simulated operator walks the Go2 through the hospital while SLAM Toolbox maps it, as an
operator would teleoperate the real Go2 for mapping. Like an operator with a
joystick, this script watches the robot (Gazebo's true pose, /go2/truth) and sends Sport API Move commands
directly; the robot's own stack (KISS-ICP, SLAM) never sees the route or the true pose.

At the end it saves the map: maps/hospital_go2.{pgm,yaml} (occupancy grid) and maps/hospital_go2.{posegraph,data}
(SLAM Toolbox's serialized graph, which localization mode loads).

    ./run.sh python task/map_drive.py [--speed 0.4]      # with launch/sim.launch.py + launch/leader.launch.py mode:=mapping
"""
import argparse, json, math, os, sys, time
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from nav_msgs.msg import Odometry

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YM, YS, YN, XC = -0.5, -15.7, 15.7, 27.45          # corridor centre lines (task/hospital.py)


sys.path.insert(0, os.path.join(ROOT, "task"))
from hospital import H  # noqa: E402

BOXES = [(b["min"][0], b["min"][1], b["max"][0], b["max"][1]) for b in H["walls"] + H["collide"]
         if len(b["min"]) < 3 or b["min"][2] < 0.8]                 # what the Go2's body can hit (not door lintels)
NO_ENTRY = {"14"}            # MRI: no ferromagnetic robot in MR zone IV; mapped from its doors only


def clearance(x, y):
    return min(math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1)) for x0, y0, x1, y1 in BOXES)


def visit(room, corridor_y):
    """Into a room through its door on the corridor at corridor_y, as deep along the door axis as the room's
    equipment allows (0.45 m clear along the way, 0.6 m where it turns, at most 5 m), and back out to the corridor's centre line."""
    d = next(d for d in H["doors"] if d.get("room") == room and d["kind"] == "door"
             and abs(d["centre"][1] + 3.1 * d["into_corridor"][1] - corridor_y) < 0.3)
    (cx, cy), (ux, uy) = d["centre"], d["into_corridor"]
    corr = (cx + 3.1 * ux, cy + 3.1 * uy); best = None
    for k in range(13, 51, 2):                                      # 1.3 .. 5.0 m into the room
        depth = k / 10
        path = [(cx - ux * s / 10, cy - uy * s / 10) for s in range(0, k + 1)]
        if all(clearance(x, y) >= 0.45 for x, y in path) and clearance(*path[-1]) >= 0.6:   # walks 0.31 m wide;
                                                                                               # turns (0.38 m) at the end
            best = path[-1]
        else:
            break
    return [corr, best, corr] if best else [corr]


# corridor centre lines; every room is entered once (rooms with doors on two corridors from the first), the MRI room
# is not; the walk closes the loop back at its start for SLAM Toolbox's loop closure. The cross corridor's south
# end stops 2 m short of the reception desk (a doctor and a visitor stand in front of it)
E_MAIN, W_END = 66.0, 1.5
ROUTE = ([(58.1, YM)] + visit("A1", YM) + visit("A3", YM) + [(64.1, YM)] + visit("A2", YM) + visit("A4", YM)
         + [(E_MAIN, YM), (48.8, YM)] + visit("42", YM) + visit("44", YM)
         + [(36.64, YM)] + visit("32", YM) + [(36.94, YM)] + visit("34", YM)
         + [(18.26, YM)] + visit("12", YM) + [(6.1, YM)] + visit("02", YM) + visit("04", YM) + [(W_END, YM)]
         + [(XC, YM), (XC, YN), (18.26, YN)] + visit("16", YN) + [(6.1, YN)] + visit("06", YN) + [(W_END, YN)]
         + [(36.64, YN)] + visit("36", YN) + [(48.8, YN)] + visit("46", YN) + [(53.5, YN), (XC, YN), (XC, 26.5)]
         + [(XC, YS), (36.64, YS)] + visit("30", YS) + [(48.8, YS)] + visit("40", YS) + [(53.5, YS)]
         + [(18.26, YS)] + visit("10", YS) + [(6.1, YS)] + visit("00", YS) + [(W_END, YS), (XC, YS), (XC, -21.5)]
         + [(XC, YM), (58.1, YM)])

TEST_ROUTE = [(58.1, YM), (E_MAIN, YM), (W_END, YM), (58.1, YM)]   # 130 m along the 65 m main corridor


class Operator(Node):
    def __init__(self, speed):
        super().__init__("map_operator", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.pub = self.create_publisher(String, "/api/sport/request", 10)
        self.pose = None; self.speed = speed
        self.create_subscription(Odometry, "/go2/truth", self.on_truth, 10)

    def on_truth(self, m):
        q = m.pose.pose.orientation
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y,
                     math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def move(self, vx, wz):
        self.pub.publish(String(data=json.dumps({"api_id": 1008, "parameter": json.dumps({"x": round(vx, 2), "y": 0.0, "z": round(wz, 2)})})))

    def stop(self):
        self.pub.publish(String(data=json.dumps({"api_id": 1003, "parameter": ""})))

    def goto(self, gx, gy, tol=0.25):
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.pose is None:
                continue
            x, y, yaw = self.pose
            d = math.hypot(gx - x, gy - y)
            if d < tol:
                return
            err = math.remainder(math.atan2(gy - y, gx - x) - yaw, 2 * math.pi)
            if abs(err) > 0.35:                           # turn on the spot first (slowly: the LiDAR maps while turning)
                self.move(0.0, math.copysign(0.6, err))
            else:
                self.move(min(self.speed, 0.3 + 0.5 * d), max(-0.6, min(0.6, 1.5 * err)))


def call(node, srv_type, name, req, timeout=60.0):
    cli = node.create_client(srv_type, name)
    if not cli.wait_for_service(timeout_sec=10.0):
        raise RuntimeError(f"no service {name}")
    fut = cli.call_async(req); t0 = time.time()
    while rclpy.ok() and not fut.done() and time.time() - t0 < timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
    return fut.result()


def save(node, name="hospital_go2"):
    from slam_toolbox.srv import SerializePoseGraph, SaveMap
    base = os.path.join(ROOT, "maps", name); os.makedirs(os.path.dirname(base), exist_ok=True)
    r = SaveMap.Request(); r.name.data = base
    print("save_map:", call(node, SaveMap, "/slam_toolbox/save_map", r))
    r = SerializePoseGraph.Request(); r.filename = base
    print("serialize:", call(node, SerializePoseGraph, "/slam_toolbox/serialize_map", r))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--speed", type=float, default=0.4)
    ap.add_argument("--save-only", action="store_true")
    ap.add_argument("--route", choices=["full", "corridor"], default="full")   # corridor: main corridor out and back (test)
    ap.add_argument("--out", default="hospital_go2")
    a = ap.parse_args()
    rclpy.init(); op = Operator(a.speed)
    if not a.save_only:
        t0 = time.time()
        route = ROUTE if a.route == "full" else TEST_ROUTE
        for i, (x, y) in enumerate(route):
            op.goto(x, y)
            print(f"[{time.time() - t0:6.0f} s] waypoint {i + 1}/{len(route)} ({x:.1f}, {y:.1f})", flush=True)
        for _ in range(20):
            op.stop(); rclpy.spin_once(op, timeout_sec=0.05)
        time.sleep(3.0)
    save(op, a.out)


if __name__ == "__main__":
    main()
