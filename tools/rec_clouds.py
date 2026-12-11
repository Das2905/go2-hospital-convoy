"""Records /lidar_points with the Go2's true pose (/go2/truth) for <seconds> -> out/clouds.npz (used by
tools/kiss_corridor_record.py)."""
import rclpy, numpy as np, sys, time
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import Odometry
from sensor_msgs_py import point_cloud2 as pc2
rclpy.init(); n = Node("rec", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
C, T = [], []; tr = {}
def oc(m):
    p = pc2.read_points_numpy(m, field_names=("x","y","z"), skip_nans=True).astype(np.float32)
    C.append(p[np.isfinite(p).all(1)]); T.append(tr.get("p"))
n.create_subscription(PointCloud2, "/lidar_points", oc, qos_profile_sensor_data)
def ot(m):
    p=m.pose.pose; tr["p"]=(p.position.x,p.position.y,p.position.z,p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w)
n.create_subscription(Odometry, "/go2/truth", ot, 10)
t0=time.time()
while time.time()-t0 < float(sys.argv[1]): rclpy.spin_once(n, timeout_sec=0.05)
np.savez_compressed("out/clouds.npz", truth=np.array([t if t else [np.nan]*7 for t in T]), **{f"c{i}": c for i, c in enumerate(C)})
print(len(C))
