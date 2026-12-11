"""Simulated Go2 Sport API: the stand-in for the Go2's own locomotion controller (on the real robot a black box that
the leader stack drives through /api/sport/request, see leader/cmd_vel_bridge.py).

  /api/sport/request (std_msgs/String, JSON {"api_id": .., "parameter": ".."})   [real robot: unitree_api/Request]
      1004 StandUp, 1002 BalanceStand, 1003 StopMove, 1005 StandDown, 1008 Move {"x": vx, "y": vy, "z": wz}

Behaviour, modelled on the real Go2 (cmd_vel_bridge.py comments):
  * a Move is a short-lived set point: without a new one within MOVE_HOLD_S the robot slows to a stop;
  * the gait does not start for tiny commands: forward/sideways below LIN_FLOOR or a pure turn below ANG_FLOOR
    leave it standing;
  * velocity follows the set point with a lag (TAU) and acceleration limits.
It also publishes the Go2's built-in odometry, /utlidar/robot_odom (the real robot's leg + L1 LiDAR estimate): the true body motion integrated with an assumed error of ODOM_SCALE in distance,
ODOM_YAW_SCALE in turning and white noise (assumed values: a few per cent is typical of legged odometry).
The body is moved by Gazebo's VelocityControl (body frame); its height and level are held with the true pose (the
real robot's own state estimation does that job). A trot animates the 12 joints (diagonal pairs, GAIT_HZ, foot
lift FOOT_LIFT, strides from each foot's velocity) and bobs the body by BOB; the planar odom->base_link TF of the
leader stack (leader/odom_to_tf.py) removes that bob, as on the real robot.

    ./run.sh python task/go2_sport_sim.py          (started by launch/sim.launch.py)
"""
import json, math, os, sys, threading
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from gz.transport13 import Node as GzNode
from gz.msgs10.twist_pb2 import Twist as GzTwist
from gz.msgs10.double_pb2 import Double
from gz.msgs10.odometry_pb2 import Odometry as GzOdom
from nav_msgs.msg import Odometry

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "description"))
from go2 import JOINTS, STAND, STAND_Z  # noqa: E402

L = 0.213                                 # thigh and calf length (go2_description)
HIP_X, HIP_Y = 0.1934, 0.0465             # hip joints from base_link
THIGH_Y = 0.0955                          # thigh joint beside the hip
MOVE_HOLD_S = 0.25
LIN_FLOOR, ANG_FLOOR = 0.15, 0.45
TAU = 0.25
A_LIN, A_ANG = 1.0, 2.0                   # m/s^2, rad/s^2
V_MAX, VY_MAX, W_MAX = 1.0, 0.5, 1.5      # caps of this stand-in (Nav2 limits the leader to 0.30 m/s, 0.5 rad/s)
GAIT_HZ, FOOT_LIFT, BOB = 2.4, 0.06, 0.008
RATE = 100.0
ODOM_SCALE, ODOM_YAW_SCALE, ODOM_NOISE = 1.03, 1.02, 0.02     # built-in odometry error model (assumed)


def leg_ik(fx, fy, fz):
    """Hip, thigh, calf angles for a foot at (fx, fy, fz) from the thigh joint (fz < 0); the Go2's knees point back."""
    hip = math.atan2(fy, -fz)
    h = math.hypot(fy, fz)
    px, pz = -fx, h
    d2 = min(px * px + pz * pz, (2 * L) ** 2 * 0.999)
    c2 = max(-1.0, min(1.0, (d2 - 2 * L * L) / (2 * L * L)))
    calf = -math.acos(c2)
    thigh = math.atan2(px, pz) - math.atan2(L * math.sin(calf), L + L * math.cos(calf))
    return hip, thigh, calf


def _foot_stand():
    th, ca = STAND["thigh"], STAND["calf"]
    return -L * math.sin(th) - L * math.sin(th + ca), -L * math.cos(th) - L * math.cos(th + ca)


FX0, FZ0 = _foot_stand()


class SportSim(Node):
    def __init__(self):
        super().__init__("go2_sport_sim", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.create_subscription(String, "/api/sport/request", self.on_request, 20)
        self.gz = GzNode()
        self.twist_pub = self.gz.advertise("/go2/body_twist", GzTwist)
        self.joint_pub = {j: self.gz.advertise(f"/go2/joint/{j}/cmd", Double) for j in JOINTS}
        self.lock = threading.Lock()
        self.truth = None; self.truth_tw = None
        self.odom_pub = self.create_publisher(Odometry, "/utlidar/robot_odom", 20)
        self.odom = [0.0, 0.0, 0.0]; self.rng = __import__("random").Random(7); self.n_odom = 0
        self.gz.subscribe(GzOdom, "/go2/truth", self.on_truth)
        self.standing = True
        self.target = (0.0, 0.0, 0.0); self.t_move = -1e9
        self.v = [0.0, 0.0, 0.0]
        self.phase = 0.0; self.gait_amp = 0.0
        self.last = None
        self.create_timer(1.0 / RATE, self.step)
        self.get_logger().info("Go2 Sport API stand-in ready (/api/sport/request)")

    def on_truth(self, msg):
        p, q = msg.pose.position, msg.pose.orientation
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        with self.lock:
            self.truth = (p.z, roll, pitch)
            tw = msg.twist; self.truth_tw = (tw.linear.x, tw.linear.y, tw.angular.z)

    def on_request(self, msg):
        try:
            req = json.loads(msg.data); api = int(req.get("api_id", 0)); par = req.get("parameter") or "{}"
            par = json.loads(par) if isinstance(par, str) and par else (par or {})
        except (ValueError, TypeError):
            self.get_logger().warn(f"bad request {msg.data!r}"); return
        now = self.get_clock().now().nanoseconds * 1e-9
        if api in (1004, 1002):
            self.standing = True
        elif api == 1005:
            self.standing = False; self.target = (0.0, 0.0, 0.0)
        elif api == 1003:
            self.target = (0.0, 0.0, 0.0); self.t_move = now
        elif api == 1008:
            self.target = (float(par.get("x", 0.0)), float(par.get("y", 0.0)), float(par.get("z", 0.0))); self.t_move = now

    def step(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.last is None or now <= self.last:
            self.last = now; return
        dt = min(now - self.last, 0.05); self.last = now
        vx, vy, wz = self.target if (now - self.t_move) < MOVE_HOLD_S and self.standing else (0.0, 0.0, 0.0)
        if abs(vx) < LIN_FLOOR and abs(vy) < LIN_FLOOR:          # gait floors (see module doc)
            vx = vy = 0.0
            if abs(wz) < ANG_FLOOR:
                wz = 0.0
        tgt = (max(-V_MAX, min(V_MAX, vx)), max(-VY_MAX, min(VY_MAX, vy)), max(-W_MAX, min(W_MAX, wz)))
        for i, (a_max) in enumerate((A_LIN, A_LIN, A_ANG)):
            dv = (tgt[i] - self.v[i]) * min(1.0, dt / TAU)
            self.v[i] += max(-a_max * dt, min(a_max * dt, dv))
            if abs(self.v[i]) < 1e-3 and tgt[i] == 0.0:
                self.v[i] = 0.0
        moving = any(abs(c) > 0.02 for c in self.v)
        self.gait_amp += ((1.0 if moving else 0.0) - self.gait_amp) * min(1.0, dt / 0.15)
        if self.gait_amp > 0.01:
            self.phase = (self.phase + GAIT_HZ * dt) % 1.0
        # ---- body: velocity in the body frame + height / level hold (true pose) + trot bob ----
        with self.lock:
            truth = self.truth
        z_ref = STAND_Z + BOB * self.gait_amp * math.cos(4 * math.pi * self.phase)
        t = GzTwist()
        t.linear.x, t.linear.y, t.angular.z = self.v
        if truth is not None:
            z, roll, pitch = truth
            t.linear.z = 8.0 * (z_ref - z); t.angular.x = -8.0 * roll; t.angular.y = -8.0 * pitch
        self.twist_pub.publish(t)
        self.publish_odom(dt)
        # ---- legs: trot (FL + RR, FR + RL), stance time = half a cycle ----
        t_st = 0.5 / GAIT_HZ
        for leg in ("FL", "FR", "RL", "RR"):
            sx = 1 if leg[0] == "F" else -1; sy = 1 if leg[1] == "L" else -1
            px, py = sx * HIP_X, sy * (HIP_Y + THIGH_Y)
            fvx = self.v[0] - self.v[2] * py; fvy = self.v[1] + self.v[2] * px     # the foot's ground speed
            sx_len, sy_len = fvx * t_st, fvy * t_st
            ph = (self.phase + (0.0 if leg in ("FL", "RR") else 0.5)) % 1.0
            if ph < 0.5:                                         # swing: forward and up
                s = ph / 0.5; k = -math.cos(math.pi * s); lift = FOOT_LIFT * math.sin(math.pi * s)
            else:                                                # stance: backwards on the floor
                s = (ph - 0.5) / 0.5; k = 1 - 2 * s; lift = 0.0
            a = self.gait_amp
            fx = FX0 + a * k * sx_len / 2
            fy = a * k * sy_len / 2
            fz = FZ0 - (z_ref - STAND_Z) + a * lift                # feet stay on the floor while the body bobs
            hip, thigh, calf = leg_ik(fx, fy, fz)
            for j, ang in (("hip", hip), ("thigh", thigh), ("calf", calf)):
                m = Double(); m.data = ang
                self.joint_pub[f"{leg}_{j}_joint"].publish(m)

    def publish_odom(self, dt):
        """Built-in odometry: integrate the true body velocity with the error model (see module doc), 50 Hz."""
        with self.lock:
            tw = self.truth_tw
        if tw is None:
            return
        vx, vy, wz = tw
        n = lambda: 1.0 + self.rng.gauss(0.0, ODOM_NOISE)                    # noqa: E731
        vx, vy, wz = vx * ODOM_SCALE * n(), vy * ODOM_SCALE * n(), wz * ODOM_YAW_SCALE * n()
        x, y, a = self.odom
        self.odom = [x + (vx * math.cos(a) - vy * math.sin(a)) * dt, y + (vx * math.sin(a) + vy * math.cos(a)) * dt,
                     math.remainder(a + wz * dt, 2 * math.pi)]
        self.n_odom += 1
        if self.n_odom % 2:
            return
        o = Odometry(); o.header.stamp = self.get_clock().now().to_msg(); o.header.frame_id = "odom"; o.child_frame_id = "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y = self.odom[0], self.odom[1]
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(self.odom[2] / 2), math.cos(self.odom[2] / 2)
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = vx, vy, wz
        self.odom_pub.publish(o)


def main():
    rclpy.init()
    n = SportSim()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
