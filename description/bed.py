"""The autonomous hospital bed (follower), from my autonomous-hospital-bed project (description/bed/urdf.py: the bed
CAD, 2.14 x 1.01 m, 160 kg, central diff drive, two 270 deg LiDARs at opposite corners), set up as the convoy's
follower:

  * follow_camera  the follower's camera: one monocular colour camera, 640 x 480 at 15 Hz,
                   on the foot-end bumper (the bed's front) at the height of the Go2's tag (0.48 m) so the tag sits
                   in the middle of the image at the follow distance. Horizontal field of view 68 deg: f = 477 px,
                   so the follower's 44 px tag
                   set point is a 1.30 m camera-to-tag distance (Calc: 477 px x 0.12 m / 44 px), about 1.1 m from the
                   bed's bumper to the Go2's tail;
  * the two LiDARs stay (safety stop and the leader-gap check); the bed's own RGB-D cameras and the patient joint of
    the bed project are left out (not used by the convoy);
  * everything under the bed/ prefix: Gazebo topics /bed/..., ROS frames bed/... (robot_state_publisher frame_prefix).
"""
import math, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "bed"))
import urdf as _bed  # noqa: E402  (description/bed/urdf.py, from the bed project)

FOOTPRINT = _bed.FOOTPRINT
LIDARS = _bed.LIDARS
FOLLOW_CAM = (1.085, 0.0, 0.482)          # m, base_link (foot-end bumper front at 1.07 m)
FOLLOW_W, FOLLOW_H, FOLLOW_HFOV = 640, 480, 1.1825   # 67.75 deg
FOLLOW_F = FOLLOW_W / 2 / math.tan(FOLLOW_HFOV / 2)  # 477 px


def urdf():
    u = _bed.urdf("hospital_bed")
    u = re.sub(r'<gazebo reference="camera_link">.*?</gazebo>', "", u, flags=re.S)
    u = re.sub(r'<gazebo reference="camera_rear_link">.*?</gazebo>', "", u, flags=re.S)
    u = re.sub(r'<plugin filename="gz-sim-detachable-joint-system".*?</plugin>', "", u, flags=re.S)
    for ln in LIDARS:
        u = u.replace(f"<topic>{ln}/scan</topic>", f"<topic>/bed/{ln}/scan</topic>")
    u = u.replace("<topic>imu</topic>", "<topic>/bed/imu</topic>")
    u = u.replace("<topic>cmd_vel</topic><odom_topic>odom</odom_topic><tf_topic>tf</tf_topic>",
                  "<topic>/bed/cmd_vel</topic><odom_topic>/bed/odom</odom_topic><tf_topic>/bed/tf</tf_topic>")
    u = u.replace("<frame_id>odom</frame_id><child_frame_id>base_link</child_frame_id>",
                  "<frame_id>bed/odom</frame_id><child_frame_id>bed/base_link</child_frame_id>")
    u = u.replace("<topic>joint_states</topic>", "<topic>/bed/joint_states</topic>")
    u = re.sub(r"<gz_frame_id>([^<]+)</gz_frame_id>", r"<gz_frame_id>bed/\1</gz_frame_id>", u)
    x, y, z = FOLLOW_CAM
    cam = f"""
  <link name="follow_camera_link"><visual><origin xyz="-0.015 0 0"/><geometry><box size="0.03 0.06 0.03"/></geometry>
    <material name="follow_cam"><color rgba="0.1 0.1 0.11 1"/></material></visual></link>
  <joint name="follow_camera_joint" type="fixed"><parent link="base_link"/><child link="follow_camera_link"/><origin xyz="{x} {y} {z}"/></joint>
  <link name="follow_camera_optical_frame"/>
  <joint name="follow_camera_optical_joint" type="fixed"><parent link="follow_camera_link"/><child link="follow_camera_optical_frame"/><origin rpy="-1.5708 0 -1.5708"/></joint>
  <gazebo reference="follow_camera_link"><sensor name="follow_camera" type="camera"><topic>/bed/follow_camera/image</topic>
    <gz_frame_id>bed/follow_camera_optical_frame</gz_frame_id><update_rate>15</update_rate><always_on>1</always_on>
    <camera><camera_info_topic>/bed/follow_camera/camera_info</camera_info_topic><horizontal_fov>{FOLLOW_HFOV}</horizontal_fov>
      <image><width>{FOLLOW_W}</width><height>{FOLLOW_H}</height><format>R8G8B8</format></image><clip><near>0.05</near><far>30</far></clip>
      <noise><type>gaussian</type><mean>0</mean><stddev>0.007</stddev></noise></camera></sensor></gazebo>
  <gazebo><plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
    <odom_frame>truth_odom</odom_frame><robot_base_frame>base_link</robot_base_frame><dimensions>2</dimensions>
    <odom_publish_frequency>50</odom_publish_frequency><odom_topic>/bed/truth</odom_topic><tf_topic>/bed/truth_tf</tf_topic></plugin></gazebo>
"""
    k = u.rindex("</robot>")
    return u[:k] + cam + u[k:]


def sdf_model(urdf_text, pose):
    tmp = os.path.join(ROOT, "out", "hospital_bed.urdf")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    open(tmp, "w").write(urdf_text)
    s = subprocess.run(["gz", "sdf", "-p", tmp], capture_output=True, text=True, check=True).stdout
    s = s[s.index("<model"):s.rindex("</model>") + len("</model>")]
    return re.sub(r"<model name='[^']*'>", f"<model name='hospital_bed'><pose>{pose[0]} {pose[1]} 0.002 0 0 {pose[2]}</pose>", s, count=1)


if __name__ == "__main__":
    print(urdf())
