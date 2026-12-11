"""The Go2 leader's software on the simulated robot: KISS-ICP LiDAR odometry, a 2D scan from the LiDAR cloud, SLAM
Toolbox (mapping, or localization on the saved map), Nav2, YOLO people detection with stop / wait / replan, and the
convoy pacer.

    ./run.sh ros2 launch launch/leader.launch.py mode:=mapping        # KISS-ICP + scan + SLAM Toolbox (mapping)
    ./run.sh ros2 launch launch/leader.launch.py mode:=navigation     # + localization on maps/hospital_go2, Nav2,
                                                                      #   YOLO obstacles, wait-and-replan, approach goals
Settings:
  * KISS-ICP: leader/kiss_icp_node.py. It publishes the whole self-filtered cloud on /kiss/frame (KISS-ICP's own frame
    is cut at 10 m, which capped every scan at 10 m: in a corridor that sees only the side walls, and the map came out
    ~2 % short);
  * 2D scan: from /kiss/frame, up to 60 m while mapping (the simulated XT16's range; env MAP_RANGE), so the scan
    reaches a corridor's end walls and fixes the position along it; 25 m while localizing;
  * SLAM Toolbox: config/slam_toolbox_mapping.yaml and config/slam_toolbox_localization.yaml (see their headers).
    While navigating, Nav2's /map comes from the saved map file (nav2_map_server) and SLAM Toolbox's own grid goes to
    /slam_map, rebuilt only every 3600 s (env LOC_MAP_UPDATE): rebuilding it from the every-room graph (60 m scans)
    held SLAM Toolbox's scan processing for seconds, map->odom went stale and Nav2's controller aborted goals;
  * convoy:=true (default): Nav2's velocity goes through leader/convoy_pacer.py to the Sport API bridge;
  * Nav2: config/nav2_go2.yaml.
"""
import os, sys

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetRemap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = {"use_sim_time": True}
PY = sys.executable
ENV_OVERRIDES = {"mapping": {"max_laser_range": os.environ.get("MAP_RANGE")},
                 "navigation": {"map_update_interval": os.environ.get("LOC_MAP_UPDATE")}}
SCAN_RANGE = {"mapping": float(os.environ.get("MAP_RANGE", "60.0")), "navigation": 25.0}


def slam_params(name, mode, extra=()):
    """config/<name>.yaml with the environment's overrides (MAP_RANGE, LOC_MAP_UPDATE) and extra (old, new) text
    replacements, written to out/<name>.yaml."""
    import re
    t = open(os.path.join(ROOT, "config", f"{name}.yaml")).read()
    for old, new in extra:
        t = t.replace(old, new)
    for k, v in ENV_OVERRIDES[mode].items():
        if v is not None:
            t, n = re.subn(rf"^(\s*{k}:\s*)[^#\n]*", rf"\g<1>{v}", t, flags=re.M)
            assert n == 1, (name, k, n)
    path = os.path.join(ROOT, "out", f"{name}.yaml"); os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(t)
    return path


def script(name, *params, **kw):
    """A node script (leader/<name>.py) with use_sim_time and extra -p parameters."""
    args = [PY, os.path.join(ROOT, "leader", f"{name}.py"), "--ros-args", "-p", "use_sim_time:=true"]
    for p in params:
        args += ["-p", p]
    return ExecuteProcess(cmd=args, output="screen", name=name, **kw)


def setup(context):
    mode = LaunchConfiguration("mode").perform(context)
    convoy = LaunchConfiguration("convoy").perform(context).lower() == "true"
    # ---- phase 2 (t = 2 s): KISS-ICP odometry, odom -> base_link TF, cmd_vel bridge ----
    p2 = [script("kiss_icp_node"), script("odom_to_tf"), script("cmd_vel_bridge")]
    # ---- phase 3 (t = 5 s): cloud -> 2D scan, QoS relay + self-filter ----
    p3 = [Node(package="pointcloud_to_laserscan", executable="pointcloud_to_laserscan_node", name="pointcloud_to_laserscan",
               remappings=[("cloud_in", "/kiss/frame"), ("scan", "/scan_raw")], output="log",
               parameters=[{"target_frame": "hesai_lidar", "transform_tolerance": 0.2, "min_height": -0.04, "max_height": 1.5,
                            "angle_min": -3.14159, "angle_max": 3.14159, "angle_increment": 0.00314159, "scan_time": 0.1,
                            "range_min": 0.15, "range_max": SCAN_RANGE[mode], "use_inf": True, "inf_epsilon": 1.0, **SIM}]),
          script("scan_qos_relay", "enable_self_filter:=true", "self_filter_max_range:=0.55",
                 "self_filter_rear_angle_min_deg:=105.0", "self_filter_body_x_min:=-0.45",
                 "self_filter_body_x_max:=0.20", "self_filter_body_y_abs:=0.28")]
    acts = [TimerAction(period=2.0, actions=p2), TimerAction(period=5.0, actions=p3)]
    # SLAM Toolbox 2.8 is a lifecycle node: its own launch files configure and activate it
    slam_launch = lambda f, params: IncludeLaunchDescription(                             # noqa: E731
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("slam_toolbox"), "launch", f)),
        launch_arguments={"slam_params_file": params, "use_sim_time": "true"}.items())
    if mode == "mapping":
        acts.append(TimerAction(period=7.0, actions=[slam_launch("online_async_launch.py", slam_params("slam_toolbox_mapping", mode))]))
    else:
        loc_path = slam_params("slam_toolbox_localization", mode, [('"maps/hospital_go2"',
                                                                    '"' + os.path.join(ROOT, "maps", "hospital_go2") + '"')])
        # The map for Nav2 comes from the saved map file (nav2_map_server, published once), and SLAM Toolbox's own
        # grid goes to /slam_map, rebuilt rarely: rebuilding it from the every-room graph (60 m scans) took seconds
        # and held SLAM Toolbox's scan processing, so map->odom went stale and Nav2's controller aborted its goal.
        mapsrv = [Node(package="nav2_map_server", executable="map_server", name="map_server", output="log",
                       parameters=[{"yaml_filename": os.path.join(ROOT, "maps", "hospital_go2.yaml"), **SIM}]),
                  Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_map",
                       output="log", parameters=[{"autostart": True, "node_names": ["map_server"], **SIM}])]
        acts.append(TimerAction(period=10.0, actions=[GroupAction([
            SetRemap(src="/map", dst="/slam_map"), SetRemap(src="/map_metadata", dst="/slam_map_metadata"),
            slam_launch("localization_launch.py", loc_path)])] + mapsrv))
        # phase 3.5 (t = 12 s): YOLOv8n obstacles from the D435i (the model on OpenCV DNN)
        acts.append(TimerAction(period=12.0, actions=[script(
            "yolo_obstacle_projector_node", f"model_path:={os.path.join(ROOT, 'models', 'yolov8n.onnx')}")]))
        # phase 4.5 (t = 13 s): global scan-to-map initial pose (leader/auto_localize.py), on the simulated map
        loc = script("auto_localize", f"map_yaml:={os.path.join(ROOT, 'maps', 'hospital_go2.yaml')}",
                     "enable_scan_self_filter:=true", "self_filter_max_range:=0.55", "self_filter_rear_angle_min_deg:=105.0")
        acts.append(TimerAction(period=13.0, actions=[loc]))
        # phase 5: 2 s after auto_localize has published the initial pose and exited, however long that took. Nav2 brought
        # up before the map frame existed (auto_localize took ~50 s on the busy simulation host) left both costmaps
        # active but never publishing, so no goal could be planned.
        # The seven Nav2 servers (as in navigation_launch.py, with its cmd_vel remaps)
        nav = os.path.join(ROOT, "config", "nav2_go2.yaml")
        servers = [("nav2_controller", "controller_server", [("cmd_vel", "cmd_vel_nav")]),
                   ("nav2_smoother", "smoother_server", []), ("nav2_planner", "planner_server", []),
                   ("nav2_behaviors", "behavior_server", []), ("nav2_bt_navigator", "bt_navigator", []),
                   ("nav2_waypoint_follower", "waypoint_follower", []),
                   ("nav2_velocity_smoother", "velocity_smoother",
                    [("cmd_vel", "cmd_vel_nav"), ("cmd_vel_smoothed", "cmd_vel_nav2" if convoy else "cmd_vel")])]
        nodes = [Node(package=p, executable=e, name=e, output="log", parameters=[nav], remappings=r) for p, e, r in servers]
        nodes.append(Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation",
                          output="log", parameters=[nav]))
        after = [TimerAction(period=2.0, actions=nodes)]
        # phase 5.5 (3 s after Nav2): human stop / wait / replan, approach-goal wrapper
        after.append(TimerAction(period=5.0, actions=[script("obstacle_wait_replan"), script("approach_goal_wrapper")]))
        if convoy:          # new: the leader keeps to the follower's pace (leader/convoy_pacer.py, its own LiDAR)
            after.append(TimerAction(period=2.0, actions=[script("convoy_pacer")]))
        acts.append(RegisterEventHandler(OnProcessExit(target_action=loc, on_exit=after)))
    return acts


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument("mode", default_value="navigation"),
                              DeclareLaunchArgument("convoy", default_value="true"), OpaqueFunction(function=setup)])
