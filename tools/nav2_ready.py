"""Wait until Nav2 is usable before a mission starts (used by tools/run_mission.sh).

Ready = the localization's map -> base_link transform is fresh (within 1 s of the clock) and the global costmap has
been published. If the costmap does not come within 40 s although the transform is fresh, Nav2's lifecycle is reset
and started up again (what an operator does from RViz's Nav2 panel), up to 5 times. Under load the global costmap
sometimes came up active but never published; a reset while SLAM Toolbox's transform was still stale (it is late
after start-up with a large pose graph) did not help, hence the freshness check first. Every reset is logged.

    ./run.sh python tools/nav2_ready.py [log file for resets]
"""
import sys, time
import rclpy
import rclpy.parameter
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from nav_msgs.msg import OccupancyGrid
from nav2_msgs.srv import ManageLifecycleNodes
from tf2_ros import Buffer, TransformListener


class Ready(Node):
    def __init__(self):
        super().__init__("nav2_ready", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.tf = Buffer(); TransformListener(self.tf, self)
        self.got = False; self.sub = None; self.subscribe()
        self.cli = self.create_client(ManageLifecycleNodes, "/lifecycle_manager_navigation/manage_nodes")

    def subscribe(self):
        if self.sub is not None:
            self.destroy_subscription(self.sub)
        self.got = False
        self.sub = self.create_subscription(OccupancyGrid, "/global_costmap/costmap", lambda m: setattr(self, "got", True),
                                            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                                       reliability=ReliabilityPolicy.RELIABLE))

    def spin(self, s):
        t0 = time.time()
        while time.time() - t0 < s:
            rclpy.spin_once(self, timeout_sec=0.1)

    def tf_fresh(self):
        try:
            t = self.tf.lookup_transform("map", "base_link", Time())
        except Exception:
            return False
        now = self.get_clock().now().nanoseconds * 1e-9
        return now > 0 and abs(now - (t.header.stamp.sec + t.header.stamp.nanosec * 1e-9)) < 1.0

    def manage(self, cmd):
        self.cli.wait_for_service(timeout_sec=10.0)
        fut = self.cli.call_async(ManageLifecycleNodes.Request(command=cmd)); t0 = time.time()
        while not fut.done() and time.time() - t0 < 90:
            rclpy.spin_once(self, timeout_sec=0.1)


def main():
    log = sys.argv[1] if len(sys.argv) > 1 else None
    rclpy.init(); n = Ready()
    for attempt in range(6):
        t0 = time.time()
        while not n.tf_fresh() and time.time() - t0 < 180:        # localization settled
            n.spin(0.5)
        t0 = time.time()
        while not n.got and time.time() - t0 < 40:
            n.spin(0.5)
        if n.got:
            print(f"Nav2 ready (resets: {attempt})", flush=True); return
        if attempt == 5:
            break
        msg = f"{time.strftime('%H:%M:%S')} global costmap not published: Nav2 lifecycle reset + start-up ({attempt + 1})"
        print(msg, flush=True)
        if log:
            open(log, "a").write(msg + "\n")
        n.manage(ManageLifecycleNodes.Request.RESET); n.manage(ManageLifecycleNodes.Request.STARTUP)
        n.subscribe()
    print("Nav2 NOT ready after 5 resets", flush=True)


if __name__ == "__main__":
    main()
