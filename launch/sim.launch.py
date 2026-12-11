"""The hospital imaging department in Gazebo with the Unitree Go2 leader (and the hospital bed follower), bridged to ROS 2.

    ./run.sh ros2 launch launch/sim.launch.py [gui:=true|false] [bed:=true|false] [side_tags:=false]
                                              [go2_x:= go2_y:= go2_yaw:=] [bed_x:= bed_y:= bed_yaw:=]

* both robots are written into a copy of the world (out/convoy_run.sdf) and loaded in one go (no spawn service);
* Go2 (description/go2.py): ROS frames without prefix (map, odom, base_link, hesai_lidar, camera_d435i_*), the
  real driver's topic names: /lidar_points (PointCloud2, frame hesai_lidar), /d435i/camera/color/image_raw, /d435i/camera/
  aligned_depth_to_color/image_raw (+ camera_info), /joint_states; task/go2_sport_sim.py is its Sport API;
* bed (description/bed.py): everything under /bed (topics) and bed/ (frames); the follower is camera-only;
* /go2/truth and /bed/truth (Gazebo's true poses) are for the evaluation and the video only: no controller reads them
  (except the Go2 Sport API stand-in, which holds the body's height with it, as the real robot's own estimator does).
"""
import math, os, subprocess, sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "description")); sys.path.insert(0, os.path.join(ROOT, "task"))
import go2  # noqa: E402

GO2_START = (58.1, -0.5, math.pi)          # main corridor, in front of the bed store's door, facing west
BED_START = (58.1, -6.4, math.pi / 2)      # in the bed store A1, foot end (front) towards its door


def world_with_robots(world, go2_pose, bed_pose, side_tags):
    models = [go2.sdf_model(go2.urdf(side_tags=side_tags), "go2", go2_pose)]
    bed_urdf = None
    if bed_pose is not None:
        import bed
        bed_urdf = bed.urdf()
        models.append(bed.sdf_model(bed_urdf, bed_pose))
    txt = open(world).read(); k = txt.rindex("</world>")
    path = os.path.join(ROOT, "out", "convoy_run.sdf")
    open(path, "w").write(txt[:k] + "\n".join(models) + "\n" + txt[k:])
    return bed_urdf, path


def setup(context):
    arg = lambda n: LaunchConfiguration(n).perform(context)          # noqa: E731
    pose = lambda p, d: tuple(float(arg(f"{p}_{n}")) if arg(f"{p}_{n}") else v for n, v in zip(("x", "y", "yaw"), d))  # noqa: E731
    with_bed = arg("bed").lower() == "true"
    side_tags = arg("side_tags").lower() == "true"
    bed_urdf, world_run = world_with_robots(os.path.join(ROOT, "worlds", "hospital.sdf"), pose("go2", GO2_START),
                                            pose("bed", BED_START) if with_bed else None, side_tags)
    sim = {"use_sim_time": True}
    acts = [SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", os.path.join(ROOT, "worlds", "models")),
            ExecuteProcess(cmd=["gz", "sim", "-s", "-r", "-v", "2", world_run], output="screen", name="gz_server")]
    if arg("gui").lower() == "true":
        gui_cfg = ["--gui-config", os.environ["GZ_GUI_CONFIG"]] if os.environ.get("GZ_GUI_CONFIG") else []   # video layout
        acts.append(ExecuteProcess(cmd=["gz", "sim", "-g", "-v", "1"] + gui_cfg, output="log", name="gz_gui"))
    acts.append(Node(package="ros_gz_bridge", executable="parameter_bridge", name="clock_bridge", output="log",
                     parameters=[sim], arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"]))
    # ---- Go2 ----
    acts.append(Node(package="robot_state_publisher", executable="robot_state_publisher", name="go2_state_publisher",
                     output="log", parameters=[{"robot_description": go2.urdf(side_tags=side_tags), **sim}]))
    acts.append(Node(package="ros_gz_bridge", executable="parameter_bridge", name="go2_bridge", output="log",
                     parameters=[sim],
                     arguments=["/go2/lidar/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked",
                                "/go2/d435i/color/image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
                                "/go2/d435i/color/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                                "/go2/d435i/aligned_depth_to_color/image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
                                "/go2/d435i/aligned_depth_to_color/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                                "/go2/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
                                "/go2/truth@nav_msgs/msg/Odometry[gz.msgs.Odometry"],
                     remappings=[("/go2/lidar/points", "/lidar_points"),
                                 ("/go2/d435i/color/image_raw", "/d435i/camera/color/image_raw"),
                                 ("/go2/d435i/color/camera_info", "/d435i/camera/color/camera_info"),
                                 ("/go2/d435i/aligned_depth_to_color/image_raw", "/d435i/camera/aligned_depth_to_color/image_raw"),
                                 ("/go2/d435i/aligned_depth_to_color/camera_info", "/d435i/camera/aligned_depth_to_color/camera_info"),
                                 ("/go2/joint_states", "/joint_states")]))
    acts.append(ExecuteProcess(cmd=[sys.executable, os.path.join(ROOT, "task", "go2_sport_sim.py")], output="screen",
                               name="go2_sport_sim"))
    # ---- hospital bed (follower) ----
    if with_bed:
        acts.append(Node(package="robot_state_publisher", executable="robot_state_publisher", name="bed_state_publisher",
                         namespace="bed", output="log",
                         parameters=[{"robot_description": bed_urdf, "frame_prefix": "bed/", **sim}],
                         remappings=[("/tf", "/tf"), ("/tf_static", "/tf_static")]))
        acts.append(Node(package="ros_gz_bridge", executable="parameter_bridge", name="bed_bridge", output="log",
                         parameters=[sim],
                         arguments=["/bed/lidar_front/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
                                    "/bed/lidar_rear/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
                                    "/bed/follow_camera/image@sensor_msgs/msg/Image[gz.msgs.Image",
                                    "/bed/follow_camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                                    "/bed/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
                                    "/bed/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
                                    "/bed/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
                                    "/bed/truth@nav_msgs/msg/Odometry[gz.msgs.Odometry",
                                    "/bed/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist"],
                         remappings=[("/bed/tf", "/tf")]))
    if arg("rviz").lower() == "true":
        acts.append(Node(package="rviz2", executable="rviz2", output="log", parameters=[sim],
                         arguments=["-d", os.environ.get("RVIZ_CONFIG", os.path.join(ROOT, "config", "convoy.rviz"))]))
    return acts


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("bed", default_value="false"),
        DeclareLaunchArgument("side_tags", default_value="false"),
        *[DeclareLaunchArgument(f"{r}_{n}", default_value="") for r in ("go2", "bed") for n in ("x", "y", "yaw")],
        OpaqueFunction(function=setup),
    ])
