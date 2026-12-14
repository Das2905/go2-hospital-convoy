"""Unitree Go2 EDU leader: Unitree's go2_description (links, masses, inertias, joint limits, meshes; BSD-3,
thirdparty/go2_description) + the sensor payload at its mounting transforms:

  * hesai_lidar                 Hesai PandarXT-16 at x 0.171, z 0.0908 from base_link, no rotation (the driver turns the
                                cloud by 90 deg so the frame is x-forward): 16 channels -15..+15 deg, 360 deg,
                                0.18 deg at 10 Hz (2000 points per channel), 0.05-120 m, +-1 cm (datasheet)
  * camera_d435i_camera_link    Intel RealSense D435i at x 0.355, z 0.085, yaw 30 deg; colour and depth 424 x 240 at 15 Hz,
                                depth aligned to colour (align_depth.enable: same field of view here;
                                no depth noise: Gazebo's depth noise pass crashes ogre2 on Metal)
  * marker_mast                 my PLA marker mast (rev. A, 3D-printed) on top of the body, tag face to the
                                rear: tag36h11 id 0, 120 mm (description/go2/make_assets.py). Optional side tags 1 / 2
                                (three markers across the rear), off by default
  * payload masses              LiDAR 0.80 kg, D435i 0.072 kg, brackets and cables 0.35 kg (est.), mast 0.077 kg

The frame names are base_link, hesai_lidar and camera_d435i_camera_link; the URDF's root "base" is
renamed base_link. Locomotion (see task/go2_sport_sim.py): the body is driven by Gazebo's VelocityControl like the
Sport API's Move command drives the real one, and the 12 leg joints follow a trot by position control (animation,
not legged dynamics): every link has gravity off and only the body and head collide.
"""
import math, os, re, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GO2 = os.path.join(ROOT, "thirdparty", "go2_description")
ASSETS = os.path.join(HERE, "go2", "meshes")

LIDAR_XYZ = (0.171, 0.0, 0.0908)                        # LiDAR mount
CAMERA_XYZ, CAMERA_YAW = (0.355, 0.0, 0.085), math.radians(30.0)   # camera mount
BODY_TOP = 0.057                                        # top of the body box (0.114 m high, centred on base_link)
MAST_X = -0.12                                          # mast clip on the body's rear half (est.)
MAST_TAG_Z = 0.092                                      # tag centre above the clip underside (from the mast CAD)
STAND_Z = 0.333                                         # base_link above the floor standing (thigh 0.8, calf -1.5 rad)
STAND = {"hip": 0.0, "thigh": 0.8, "calf": -1.5}
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = [f"{l}_{j}_joint" for l in LEGS for j in ("hip", "thigh", "calf")]
FOOTPRINT = [[0.35, 0.155], [0.35, -0.155], [-0.35, -0.155], [-0.35, 0.155]]   # Nav2 footprint


def _tag_quad(name, centre, normal, size=0.15):
    """OBJ quad with UVs for a tag texture, facing `normal` (bottom-left, bottom-right, top-right, top-left)."""
    import numpy as np
    n = np.array([normal[0], normal[1], 0.0]); right = np.cross(-n, [0, 0, 1.0]); c = np.array(centre, float)
    q = [c - right * size / 2 - [0, 0, size / 2], c + right * size / 2 - [0, 0, size / 2],
         c + right * size / 2 + [0, 0, size / 2], c - right * size / 2 + [0, 0, size / 2]]
    path = os.path.join(ASSETS, f"{name}.obj")
    with open(path, "w") as o:
        o.write("vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n")
        for p in q:
            o.write(f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
        o.write(f"vn {n[0]:.4f} {n[1]:.4f} 0\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n")
    return path


def _inertial(m, sx, sy, sz):
    return (f'<inertial><mass value="{m}"/><inertia ixx="{m * (sy * sy + sz * sz) / 12:.6f}" ixy="0" ixz="0" '
            f'iyy="{m * (sx * sx + sz * sz) / 12:.6f}" iyz="0" izz="{m * (sx * sx + sy * sy) / 12:.6f}"/></inertial>')


def urdf(side_tags=False, lidar_samples=2000):
    src = open(os.path.join(GO2, "go2_description.urdf")).read()
    src = src.replace("package://go2_description/dae/", "file://" + os.path.join(GO2, "dae") + "/")
    src = re.sub(r'<link name="base">', '<link name="base_link">', src)
    src = src.replace('<parent link="base" />', '<parent link="base_link" />').replace('<parent link="base"/>', '<parent link="base_link"/>')
    # legs: visual only (animated, see module doc); keep the body and head collisions
    def strip_leg_collisions(m):
        name = m.group(1)
        body = m.group(2)
        if name.split("_")[0] in LEGS:
            body = re.sub(r"<collision>.*?</collision>", "", body, flags=re.S)
        return f'<link name="{name}">{body}</link>'
    src = re.sub(r'<link name="([^"]+)">(.*?)</link>', strip_leg_collisions, src, flags=re.S)
    head, tail = src[:src.rindex("</robot>")], "</robot>\n"
    lx, ly, lz = LIDAR_XYZ; cx, cy, cz = CAMERA_XYZ
    x = [head]
    # ---- Hesai PandarXT-16 (103 x 76 mm) ----
    x.append(f"""
  <link name="hesai_lidar">{_inertial(0.80, 0.103, 0.103, 0.076)}
    <visual><geometry><cylinder radius="0.0515" length="0.076"/></geometry><material name="xt16"><color rgba="0.12 0.12 0.13 1"/></material></visual>
    <collision><geometry><cylinder radius="0.0515" length="0.076"/></geometry></collision></link>
  <joint name="hesai_lidar_joint" type="fixed"><parent link="base_link"/><child link="hesai_lidar"/><origin xyz="{lx} {ly} {lz}" rpy="0 0 0"/></joint>
  <gazebo reference="hesai_lidar"><sensor name="hesai_xt16" type="gpu_lidar"><topic>/go2/lidar</topic>
    <gz_frame_id>hesai_lidar</gz_frame_id><update_rate>10</update_rate><always_on>1</always_on><visualize>false</visualize>
    <lidar><scan><horizontal><samples>{lidar_samples}</samples><resolution>1</resolution><min_angle>-3.14159</min_angle><max_angle>3.14159</max_angle></horizontal>
      <vertical><samples>16</samples><resolution>1</resolution><min_angle>-0.261799</min_angle><max_angle>0.261799</max_angle></vertical></scan>
      <range><min>0.05</min><max>60</max><resolution>0.005</resolution></range>
      <noise><type>gaussian</type><mean>0</mean><stddev>0.01</stddev></noise></lidar></sensor></gazebo>""")
    # ---- Intel RealSense D435i (90 x 25 x 25 mm) + optical frame ----
    x.append(f"""
  <link name="camera_d435i_camera_link">{_inertial(0.072, 0.025, 0.09, 0.025)}
    <visual><origin xyz="-0.0125 0 0"/><geometry><box size="0.025 0.09 0.025"/></geometry><material name="d435"><color rgba="0.15 0.15 0.17 1"/></material></visual></link>
  <joint name="camera_d435i_joint" type="fixed"><parent link="base_link"/><child link="camera_d435i_camera_link"/><origin xyz="{cx} {cy} {cz}" rpy="0 0 {CAMERA_YAW:.6f}"/></joint>
  <link name="camera_d435i_optical_frame"/>
  <joint name="camera_d435i_optical_joint" type="fixed"><parent link="camera_d435i_camera_link"/><child link="camera_d435i_optical_frame"/><origin rpy="-1.5708 0 -1.5708"/></joint>
  <gazebo reference="camera_d435i_camera_link">
    <sensor name="d435i_color" type="camera"><topic>/go2/d435i/color/image_raw</topic><gz_frame_id>camera_d435i_optical_frame</gz_frame_id>
      <update_rate>15</update_rate><always_on>1</always_on><camera><camera_info_topic>/go2/d435i/color/camera_info</camera_info_topic>
      <horizontal_fov>1.2112</horizontal_fov><image><width>424</width><height>240</height><format>R8G8B8</format></image>
      <clip><near>0.1</near><far>40</far></clip></camera></sensor>
    <sensor name="d435i_depth" type="depth_camera"><topic>/go2/d435i/aligned_depth_to_color/image_raw</topic><gz_frame_id>camera_d435i_optical_frame</gz_frame_id>
      <update_rate>15</update_rate><always_on>1</always_on><camera><camera_info_topic>/go2/d435i/aligned_depth_to_color/camera_info</camera_info_topic>
      <horizontal_fov>1.2112</horizontal_fov><image><width>424</width><height>240</height><format>R_FLOAT32</format></image>
      <clip><near>0.105</near><far>10</far></clip></camera></sensor></gazebo>""")
    # ---- brackets, cables (est. 0.35 kg, between the sensors) ----
    x.append(f"""
  <link name="payload_brackets">{_inertial(0.35, 0.20, 0.08, 0.02)}</link>
  <joint name="payload_brackets_joint" type="fixed"><parent link="base_link"/><child link="payload_brackets"/><origin xyz="0.20 0 {BODY_TOP + 0.01}"/></joint>""")
    # ---- marker mast (rev. A) + tag 0; optional side tags 1 (left) and 2 (right) ----
    tag0 = _tag_quad("tag_centre", (-0.0006, 0.0, MAST_TAG_Z), (-1.0, 0.0))
    x.append(f"""
  <link name="marker_mast">{_inertial(0.077, 0.0175, 0.15, 0.168)}
    <visual name="mast"><geometry><mesh filename="file://{ASSETS}/marker_mast.stl"/></geometry><material name="pla"><color rgba="0.95 0.95 0.94 1"/></material></visual>
    <visual name="tag_0"><geometry><mesh filename="file://{tag0}"/></geometry></visual></link>
  <joint name="marker_mast_joint" type="fixed"><parent link="base_link"/><child link="marker_mast"/><origin xyz="{MAST_X} 0 {BODY_TOP}"/></joint>
  <link name="marker_tag_0"/>
  <joint name="marker_tag_0_joint" type="fixed"><parent link="marker_mast"/><child link="marker_tag_0"/><origin xyz="-0.0006 0 {MAST_TAG_Z}" rpy="0 0 3.14159"/></joint>""")
    if side_tags:
        for i, sgn in ((1, 1.0), (2, -1.0)):     # rear corners of the body, turned 45 deg outwards
            yaw = math.pi + sgn * -math.radians(45)
            c = (-0.20, sgn * 0.10, 0.0)
            q = _tag_quad(f"tag_side_{i}", (0, 0, 0), (-1.0, 0.0), size=0.15)
            x.append(f"""
  <link name="marker_tag_{i}"><visual name="tag_{i}"><origin rpy="0 0 {sgn * -math.radians(45):.4f}"/><geometry><mesh filename="file://{q}"/></geometry></visual></link>
  <joint name="marker_tag_{i}_joint" type="fixed"><parent link="base_link"/><child link="marker_tag_{i}"/><origin xyz="{c[0]} {c[1]} {BODY_TOP + 0.09}"/></joint>""")
    # ---- Gazebo: body velocity (Sport API Move), leg joint position control, joint states, true odometry ----
    plugins = ['<gazebo>',
               '<plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl">'
               '<topic>/go2/body_twist</topic></plugin>',
               '<plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher">'
               '<topic>/go2/joint_states</topic></plugin>',
               '<plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">'
               '<odom_frame>truth_odom</odom_frame><robot_base_frame>base_link</robot_base_frame><dimensions>3</dimensions>'
               '<odom_publish_frequency>50</odom_publish_frequency><odom_topic>/go2/truth</odom_topic>'
               '<tf_topic>/go2/truth_tf</tf_topic></plugin>']
    for j in JOINTS:
        plugins.append('<plugin filename="gz-sim-joint-position-controller-system" name="gz::sim::systems::JointPositionController">'
                       f'<joint_name>{j}</joint_name><topic>/go2/joint/{j}/cmd</topic><use_velocity_commands>true</use_velocity_commands>'
                       f'<p_gain>40</p_gain><cmd_max>30</cmd_max><cmd_min>-30</cmd_min>'
                       f'<initial_position>{STAND[j.split("_")[1]]}</initial_position></plugin>')
    plugins.append('</gazebo>')
    x.append("\n  " + "\n  ".join(plugins))
    x.append(tail)
    return "\n".join(x)


def sdf_model(urdf_text, name="go2", pose=(0.0, 0.0, 0.0)):
    """The model's SDF (gz sdf -p) with gravity off on every link and the tags' textures as PBR albedo maps."""
    tmp = os.path.join(ROOT, "out", f"{name}.urdf")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    open(tmp, "w").write(urdf_text)
    s = subprocess.run(["gz", "sdf", "-p", tmp], capture_output=True, text=True, check=True).stdout
    s = s[s.index("<model"):s.rindex("</model>") + len("</model>")]
    s = re.sub(r"<model name='[^']*'>", f"<model name='{name}'><pose>{pose[0]} {pose[1]} {STAND_Z} 0 0 {pose[2]}</pose>", s, count=1)
    s = re.sub(r"(<link name='[^']*'>)", r"\1<gravity>false</gravity>", s)

    def tex(m):
        v = m.group(0); f = re.search(r"tag_(centre|side_1|side_2)\.obj", v)
        if not f:
            return v
        png = {"centre": 0, "side_1": 1, "side_2": 2}[f.group(1)]
        mat = (f"<material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0.05 0.05 0.05 1</specular>"
               f"<pbr><metal><albedo_map>file://{ASSETS}/tag36h11_{png}.png</albedo_map><roughness>0.9</roughness>"
               f"<metalness>0</metalness></metal></pbr></material>")
        v = re.sub(r"<material>.*?</material>", "", v, flags=re.S)
        return v.replace("</visual>", mat + "</visual>")
    s = re.sub(r"<visual name='[^']*'>.*?</visual>", tex, s, flags=re.S)
    return s


if __name__ == "__main__":
    print(urdf())
