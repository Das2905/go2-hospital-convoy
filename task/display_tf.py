"""For RViz and the video only: places the bed in the Go2's map (TF map -> bed/odom) from Gazebo's true poses. The bed
does not localize in that map (it only follows the tag) and no node that drives either robot reads bed/odom in
the map frame; without this TF, RViz could show the bed only in its own odometry frame.

    map = MAP_ORIGIN^-1 * world (the mapping drive's start);  bed/odom = the bed's start pose (DiffDrive odometry)
    -> map -> bed/odom = map(world bed pose) * (bed/odom -> bed/base_link)^-1, published at 10 Hz
"""
import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from tf2_ros import TransformBroadcaster

MAP_ORIGIN = (58.1, -0.5, math.pi)


def compose(a, b):
    x, y, t = a; c, s = math.cos(t), math.sin(t)
    return x + c * b[0] - s * b[1], y + s * b[0] + c * b[1], t + b[2]


def inverse(a):
    x, y, t = a; c, s = math.cos(t), math.sin(t)
    return -c * x - s * y, s * x - c * y, -t


def planar(m):
    p = m.pose.pose; q = p.orientation
    return p.position.x, p.position.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class DisplayTF(Node):
    def __init__(self):
        super().__init__("display_tf", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.br = TransformBroadcaster(self); self.truth = self.odom = None
        self.create_subscription(Odometry, "/bed/truth", lambda m: setattr(self, "truth", m), 10)
        self.create_subscription(Odometry, "/bed/odom", lambda m: setattr(self, "odom", m), 10)
        self.create_timer(0.1, self.tick)

    def tick(self):
        if self.truth is None or self.odom is None:
            return
        bed_map = compose(inverse(MAP_ORIGIN), planar(self.truth))
        T = compose(bed_map, inverse(planar(self.odom)))
        t = TransformStamped(); t.header.stamp = self.odom.header.stamp; t.header.frame_id = "map"; t.child_frame_id = "bed/odom"
        t.transform.translation.x, t.transform.translation.y = T[0], T[1]
        t.transform.rotation.z, t.transform.rotation.w = math.sin(T[2] / 2), math.cos(T[2] / 2)
        self.br.sendTransform(t)


def main():
    rclpy.init(); n = DisplayTF()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
