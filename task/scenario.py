"""Dynamic hospital traffic for a convoy run (Sim), plus the ground-truth log the evaluation reads.

Placed when the scenario starts (not in the saved map, so the costmaps meet them for the first time):
  * equipment: a wheelchair and a parked bed along the main corridor's walls.
Triggered by the Go2's true position (Gazebo actors walk a fixed script in sim time; they do not react to robots):
  * doctor_oncoming   walks east on the south side of the main corridor (their right), passing the convoy;
  * nurse_crossing    steps into the main corridor 5 m ahead of the Go2, stops on its line for 10 s, walks on;
  * patient_slow      walks slowly east on the south side towards the convoy;
  * visitor_cross     (ward_36) walks down the cross corridor towards the convoy.

Truth log (never used for driving): <log>_truth.csv with the Go2's and the bed's true poses at 10 Hz (world frame)
and <log>_scene.json with every actor's waypoints and every obstacle's footprint, for tools/eval_convoy.py.

    ./run.sh python task/scenario.py --mission ct_mri --log out/eval/run1 [--no-people] [--no-equipment]
"""
import argparse, csv, json, math, os, sys, time
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task"))
from hospital import Y_MAIN, Y_NORTH, X_CROSS  # noqa: E402
from people import actor_sdf, walk, spawn, obstacle_sdf  # noqa: E402

EQUIPMENT = {
    "ct_mri": [("wheelchair_1", "wheelchair", 30.0, Y_MAIN - 2.55, 0.0),
               ("parked_bed_1", "bed", 25.5, Y_MAIN + 2.45, 0.0)],
    "ward_36": [("wheelchair_1", "wheelchair", X_CROSS + 2.3, 6.0, math.pi / 2),
                ("parked_bed_1", "bed", 44.0, Y_MAIN + 2.45, 0.0)],
}


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Scenario(Node):
    def __init__(self, mission, log, people=True, equipment=True):
        super().__init__("scenario", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.mission, self.people = mission, people
        self.go2 = self.bed = None; self.t = None
        self.scene = dict(mission=mission, actors={}, obstacles={}); self.fired = set(); self.procs = []
        self.scene_path = f"{log}_scene.json"
        os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
        self.f = open(f"{log}_truth.csv", "w", newline=""); self.w = csv.writer(self.f)
        self.w.writerow(["t", "go2_x", "go2_y", "go2_yaw", "bed_x", "bed_y", "bed_yaw"])
        self.create_subscription(Odometry, "/go2/truth", self.on_go2, 10)
        self.create_subscription(Odometry, "/bed/truth", lambda m: setattr(self, "bed", self.pose(m)), 10)
        self.create_timer(0.1, self.tick)
        if equipment:
            for name, kind, x, y, yaw in EQUIPMENT[mission]:
                sdf, fp = obstacle_sdf(name, kind, x, y, yaw)
                self.scene["obstacles"][name] = dict(kind=kind, footprint=[round(v, 3) for v in fp])
                self.procs.append(spawn(sdf, name))
        if people:                                              # loads the walking mesh before it is needed
            self.person("warmup", [(0.0, 64.0, 6.3, -math.pi / 2)], "warm-up (annex A4, out of the way)")
        self.dump()

    @staticmethod
    def pose(m):
        p = m.pose.pose
        return p.position.x, p.position.y, yaw_of(p.orientation)

    def on_go2(self, m):
        self.go2 = self.pose(m); self.t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    def dump(self):
        json.dump(self.scene, open(self.scene_path, "w"), indent=1)

    def person(self, name, wps, what):
        self.scene["actors"][name] = dict(what=what, wps=[[round(v, 3) for v in w] for w in wps])
        self.procs.append(spawn(actor_sdf(name, wps), name)); self.dump()
        self.get_logger().info(f"[{self.t or 0:7.1f} s] {what}")

    def once(self, key, cond):
        if key not in self.fired and cond:
            self.fired.add(key); return True
        return False

    def tick(self):
        if self.go2 is None or self.t is None:
            return
        x, y, yaw = self.go2; b = self.bed or (math.nan, math.nan, math.nan)
        self.w.writerow([f"{self.t:.2f}"] + [f"{v:.4f}" for v in (x, y, yaw, *b)]); self.f.flush()
        if not self.people:
            return
        t = self.t; west = math.cos(yaw) < -0.7; in_main = abs(y - Y_MAIN) < 2.5
        if self.mission == "ct_mri":
            if self.once("oncoming", in_main and west and x < 55.0):
                self.person("doctor_oncoming", walk(t + 0.5, [(x - 16.0, Y_MAIN - 2.0), (x + 12.0, Y_MAIN - 2.0)], speed=1.1),
                            "a doctor walking east on the south side of the main corridor (their right)")
            if self.once("crossing", in_main and west and x < 46.0):
                xc = x - 5.0                                     # steps into the corridor 5 m ahead, stops on the
                w = walk(t + 0.5, [(xc, Y_MAIN - 2.7), (xc, Y_MAIN)], speed=0.9)      # Go2's line for 10 s (talking
                w.append((w[-1][0] + 10.0, xc, Y_MAIN, w[-1][3]))                     # to a colleague), then goes on
                w += walk(w[-1][0] + 1.0, [(xc, Y_MAIN), (xc, Y_MAIN + 2.4), (xc - 8.0, Y_MAIN + 2.4)], speed=1.0)
                self.person("nurse_crossing", w, "a nurse steps into the corridor ahead of the Go2 and stops there for 10 s")
            if self.once("slow", in_main and west and x < 40.0):
                self.person("patient_slow", walk(t + 0.5, [(x - 12.0, Y_MAIN - 1.9), (x + 14.0, Y_MAIN - 1.9)], speed=0.6),
                            "a patient walking slowly east on the south side")
        elif self.mission == "ward_36":
            if self.once("oncoming", in_main and west and x < 55.0):
                self.person("doctor_oncoming", walk(t + 0.5, [(x - 16.0, Y_MAIN - 2.0), (x + 12.0, Y_MAIN - 2.0)], speed=1.1),
                            "a doctor walking east on the south side of the main corridor (their right)")
            north = math.sin(yaw) > 0.7 and abs(x - X_CROSS) < 2.0
            if self.once("cross", north and y > Y_MAIN + 2.0):
                xo = X_CROSS - 1.9
                self.person("visitor_cross", walk(t + 0.5, [(xo, min(y + 13.0, Y_NORTH + 2.0)), (xo, Y_MAIN - 2.0)], speed=1.0),
                            "a visitor walking down the cross corridor towards the convoy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mission", default="ct_mri", choices=list(EQUIPMENT))
    ap.add_argument("--log", default=os.path.join(ROOT, "out", "eval", "scenario"))
    ap.add_argument("--no-people", action="store_true"); ap.add_argument("--no-equipment", action="store_true")
    a = ap.parse_args()
    rclpy.init(); n = Scenario(a.mission, a.log, not a.no_people, not a.no_equipment)
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        n.f.close()


if __name__ == "__main__":
    main()
