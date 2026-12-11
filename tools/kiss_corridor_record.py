"""KISS-ICP corridor test, step 1 (Sim): walk the standing Go2 straight along the main corridor at 0.4 m/s through the
Sport API for <seconds> while tools/rec_clouds.py records every XT16 cloud with Gazebo's true pose -> out/clouds.npz.

    ./run.sh ros2 launch launch/sim.launch.py gui:=false          (Go2 only, at its start pose facing west)
    ./run.sh python tools/kiss_corridor_record.py 60
"""
import json, subprocess, sys, threading, time, rclpy
from rclpy.node import Node
from std_msgs.msg import String
rclpy.init(); n = Node("walker"); pub = n.create_publisher(String, "/api/sport/request", 10)
rec = subprocess.Popen([sys.executable, "tools/rec_clouds.py", sys.argv[1]])
time.sleep(3); t0 = time.time()
while time.time() - t0 < float(sys.argv[1]) - 6:
    pub.publish(String(data=json.dumps({"api_id": 1008, "parameter": json.dumps({"x": 0.4, "y": 0.0, "z": 0.0})}))); time.sleep(0.033)
rec.wait()
