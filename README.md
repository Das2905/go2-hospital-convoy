# Go2 hospital convoy · Following a quadruped by camera

[![CI](https://github.com/Das2905/go2-hospital-convoy/actions/workflows/ci.yml/badge.svg)](https://github.com/Das2905/go2-hospital-convoy/actions/workflows/ci.yml)

**The simulated hospital bed completed all 18 route legs across four Gazebo runs.** AprilTag detection ranged from 98.7% to 100% across the four runs.

The Go2 navigates with LiDAR and Nav2. The bed steers from the tag’s position and adjusts speed from its apparent size. The robots exchange no messages, so the Go2 uses its own LiDAR to check whether the bed has fallen behind.

In my master’s thesis I built this approach in simulation first and then tested it on a real Go2 leading a real JetBot ([what changed on the real robots, the problems and the videos](#real-hardware-masters-thesis)). This repository is the simulation side, taken into a hospital: I replaced the JetBot with my [autonomous hospital bed](https://github.com/Das2905/autonomous-hospital-bed) and added corridor traffic. The real-robot code is not published here.

[Simulation results](#simulation-results) · [How the simulation works](#how-the-simulation-works) · [Run it](#run-it) · [Real robots and videos](#real-hardware-masters-thesis) · [Convoy simulation](https://das2905.github.io/projects/go2-convoy.html) · [All projects](https://github.com/Das2905)

### Real hardware vs this simulation

| | Real hardware: my master's thesis | This repository: simulation |
|---|---|---|
| Leader | physical Unitree Go2 EDU with a Hesai XT16 LiDAR, a RealSense D435i and a Jetson Orin NX | simulated Go2 (Unitree's model) with simulated XT16 and D435i |
| Follower | physical NVIDIA JetBot with one camera | simulated autonomous hospital bed with one camera and a LiDAR guard |
| Where | an office, A to B around chairs and furniture | a hospital imaging department in Gazebo Harmonic, built from my CAD |
| Software | ROS 2 Foxy (Go2) and Humble (Jetson), three computers over the network | ROS 2 Jazzy on one Mac; the Go2 nodes are adapted from the thesis code |
| In this repository | a summary, the problems I solved and videos ([Real hardware](#real-hardware-masters-thesis)); no hardware code | all code, settings, results and videos |
| Results | labelled **Real**, raw data excluded | every number labelled Sim or Calc, measured against Gazebo's true poses |

![ROS 2 Jazzy](https://img.shields.io/badge/ROS_2-Jazzy-22314E?logo=ros)
![Nav2](https://img.shields.io/badge/Nav2-1.3-1A73E8)
![Gazebo Harmonic](https://img.shields.io/badge/Gazebo-Harmonic-F58113)
![SLAM Toolbox](https://img.shields.io/badge/SLAM_Toolbox-2.8-555555)
![KISS-ICP](https://img.shields.io/badge/KISS--ICP-1.3-555555)
![AprilTag](https://img.shields.io/badge/AprilTag-36h11-555555)
![YOLOv8n](https://img.shields.io/badge/YOLOv8n-ONNX-00A67E)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

<p align="center"><b>Simulation</b> (Gazebo Harmonic), not real hardware</p>
<p align="center">
  <img src="docs/media/demo.gif" width="100%" alt="A nurse steps into the main corridor ahead of the Go2; YOLO finds her, the Go2 stops and waits while the bed holds its distance behind, then the convoy walks on; the bed's camera view with the tag, the Go2's YOLO view, the floor plan, the convoy gap and both speeds are shown beside it">
</p>

<table>
  <tr>
    <td width="33%"><img src="docs/media/store_exit.jpg" alt="The Go2 leads the bed out of the bed store through its 2.0 m door; the bed's camera sees the tag on the Go2's mast at 35 px"></td>
    <td width="33%"><img src="docs/media/person_stop.jpg" alt="A nurse stands in the Go2's path: YOLO has found her, the Go2 has stopped (wait-and-replan) and the bed has slowed behind it"></td>
    <td width="33%"><img src="docs/media/patient_pass.jpg" alt="A slow patient walks past the bed's side 0.7 m away, with a wheelchair parked against the wall ahead"></td>
  </tr>
  <tr>
    <td align="center"><sub>Out of the bed store, following the tag</sub></td>
    <td align="center"><sub>A nurse in the Go2's path: stop, wait, replan</sub></td>
    <td align="center"><sub>Passing a patient and a parked wheelchair</sub></td>
  </tr>
</table>

---

## Real hardware (master's thesis)

**Real hardware** · Master’s thesis for FAU Erlangen-Nürnberg, carried out in industry, November 2025 – August 2026.
Every number in this section is labelled **Real**: measured on the physical robots. The code that ran on them is
not in this repository; only what I did and what I learned is described here.

### What I did

In the thesis a sensor-rich quadruped guides a sensor-light robot that follows it by vision alone, with no
communication between the robots. I worked simulation first: the Go2's navigation stack and the follower law were
built and checked in Gazebo, then moved onto a physical **Unitree Go2 EDU** leading a physical **NVIDIA JetBot**.

**Leader: Unitree Go2 EDU**
- Designed the sensor mount and a 95 g clip-on AprilTag mast in Fusion 360 and 3D-printed them; wired a Hesai XT16
  LiDAR, a RealSense D435i and a Jetson Orin NX, and checked payload and centre of gravity.
- Built the mapping and navigation pipeline in ROS 2: KISS-ICP LiDAR odometry, SLAM Toolbox (mapping and
  localization), Nav2 with NavFn (A*) and Regulated Pure Pursuit, layered costmaps from LiDAR and depth.
- People detection: YOLOv8n on the Jetson GPU turns detections plus depth into 3D obstacles for the costmaps;
  a wait-and-replan node stops the robot when a person blocks its path, waits 5 s, then replans.
- Auto-localization: scan-to-map matching sets the start pose by itself.
- A bridge from Nav2's velocity commands to the Go2's Sport API.

**Follower: NVIDIA JetBot (one camera, nothing else)**
- Follows the AprilTag on the Go2's back: speed from the tag's size (44 px set point), steering from its position in
  the image, with deadbands, forward-only motion and a stop when the tag is lost.

**Integration and testing**
- Networking between the robot, the Jetson and a workstation; remote visualisation (RViz2, Foxglove); Docker.
- Tested the real Go2 and the real JetBot together in an office: mapping, localization, Nav2 goals, walking around
  furniture, and leader-follower runs.

### How the real robots differ from the simulation

| | Simulation | Real robots (thesis) |
|---|---|---|
| Walking | legs animated, body moved by a velocity controller; no foot slip or gait shake | a real trot: the body rolls, pitches and bounces, and the vibration reaches every sensor and connector |
| Sensors | ideal: mounted exactly where the model says, no noise, a LiDAR sweep taken in one instant | mounting errors, a LiDAR driver with its own axis convention, camera noise, real lighting on the tag |
| Tag detection | the tag is seen almost always (98.7–100 %, Sim) | 4 % of 250 frames with the first marker; 88 % only after a redesign and image preprocessing |
| Computers | one machine, one ROS 2 version | three computers (Go2, Jetson, workstation) and two ROS 2 versions talking over the network |
| Moving the Go2 | a stand-in for the Sport API | the Go2's real Sport API, its gait's minimum speeds and its lag |
| Start pose | known | unknown: the robot has to find itself on the saved map |
| Sharp turns | fixed with arc corners, a search turn, a three-tag mast and the convoy pacer | the tag turned out of the follower's view; one manual recovery |
| Measuring | Gazebo's true poses | the robots' own logs; no ground truth |

### Problems on the real robots and how I solved them

| Problem on the real robot | How I solved it | Result (Real) |
|---|---|---|
| Vibration from the Go2's trot caused sensor drop-outs while it walked | Rugged connectors and power and data cables re-routed with strain relief | no drop-outs in the later walking tests |
| LiDAR scans were turned 90° against the robot's body, and the camera view did not line up with the map | Corrected the LiDAR's yaw in its driver (Y-forward to X-forward), adjusted the camera mount and measured every sensor again from `base_link` as static transforms | scans and camera aligned with the map |
| The follower found the first marker in only 4 % of 250 frames | Redesigned the marker (size, material, contrast, mounting) on a stiff 95 g mast, and added CLAHE, adaptive thresholding and a tag-ID filter to the follower's camera | 88 % of 250 frames |
| Three computers on two ROS 2 versions (Foxy on the Go2, Humble on the Jetson, a WSL2 workstation) had to work as one system | CycloneDDS on all three with matched QoS settings; RViz2 and Foxglove for remote viewing; Docker for deployment | one ROS 2 graph across the three computers |
| Nav2 sends velocity commands, but the Go2 only accepts Sport API requests | Wrote a bridge from Nav2's `cmd_vel` to the Sport API | every Nav2 goal reached; longest global plan 2.1 ms |
| Navigation needs the Go2's start pose on the saved map | Scan-to-map auto-localization that sets the pose itself and turns the robot when the match is ambiguous | no manual pose setting; 1.3 % map error on the room's diagonal |
| Chairs and people in the Go2's path | YOLOv8n with depth puts them into the costmaps; the wait-and-replan node stops, waits 5 s and replans | 0.89 m closest clearance to furniture |
| In a sharp turn the tag left the JetBot's view, and the follower stopped | Not solved on the hardware: documented, and taken into the simulation | 83.0 % of frames in the two-goal run (94.7 % without the one manual recovery); gap held at 43.6 px against 44 px (σ 3.3 px) |

The last problem is why this simulation exists in its current form. Here the Go2 walks corners as 4 m arcs, the
follower searches after a loss, the mast can carry three tags, and the Go2 waits for the bed with its own LiDAR
(the convoy pacer). With the three-tag mast the bed never lost the tag on the ward route (Sim).

### Videos from the real robots

All clips are **Real**: the physical Go2 and JetBot in the office, or RViz recordings from the real robot's sensors.
The previews are sped up; click one for the full video.

<table>
  <tr>
    <td width="50%"><a href="docs/media/real/go2_leader_real.mp4"><img src="docs/media/real/go2_leader_real.gif" alt="Real: the JetBot follows the AprilTag on the real Go2's mast with its single camera, with no network link between the robots"></a></td>
    <td width="50%"><a href="docs/media/real/go2_rviz_real.mp4"><img src="docs/media/real/go2_rviz_real.gif" alt="Real: RViz shows the saved office map and the Go2's localized pose next to the camera view of the real Go2 walking the same route"></a></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Real</b> · Leader-follower run: the JetBot follows the tag (0:28)</sub></td>
    <td align="center"><sub><b>Real</b> · Live map next to the real Go2 (0:25)</sub></td>
  </tr>
  <tr>
    <td><a href="docs/media/real/go2_obstacle_real.mp4"><img src="docs/media/real/go2_obstacle_real.gif" alt="Real: Nav2 plans around a chair and the Go2 walks around it"></a></td>
    <td><a href="docs/media/real/go2_slam_real.mp4"><img src="docs/media/real/go2_slam_real.gif" alt="Real: SLAM Toolbox builds the office map from the real Go2's XT16 LiDAR, shown in RViz at 4x speed"></a></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Real</b> · The Go2 walks around a chair (0:25)</sub></td>
    <td align="center"><sub><b>Real</b> · Mapping the office with SLAM Toolbox (0:34, 4×)</sub></td>
  </tr>
  <tr>
    <td><a href="docs/media/real/go2_autoloc_real.mp4"><img src="docs/media/real/go2_autoloc_real.gif" alt="Real: the real robot's scan is matched to the saved map before navigation starts, shown in RViz at 4x speed"></a></td>
    <td><a href="docs/media/real/go2_planning_real.mp4"><img src="docs/media/real/go2_planning_real.gif" alt="Real: Nav2 goals sent to the real Go2, with the global plan and the driven path in RViz"></a></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Real</b> · Auto-localization on the saved map (0:38, 4×)</sub></td>
    <td align="center"><sub><b>Real</b> · Nav2 goals on the office map (0:41)</sub></td>
  </tr>
</table>

More photos and plots from the hardware tests: [hardware case study](https://das2905.github.io/projects/go2-leader-follower.html).

**What this simulation adds:** a hospital instead of an office, an autonomous hospital bed instead of the JetBot,
corridor-length settings for KISS-ICP and SLAM Toolbox, the convoy pacer and arc corners, and logged runs measured
against Gazebo's true poses.

---

## How numbers are labelled

Every number says where it comes from:

| Label | Meaning |
|---|---|
| **Sim** | Measured in this simulation against Gazebo's true poses, which no robot reads. |
| **Calc** | Computed, e.g. a tag's size in pixels from the camera's focal length. |
| **Real** | Measured on the physical robots in the thesis; used only in [Real hardware](#real-hardware-masters-thesis). |

## Simulation results

Four logged convoy runs (`tools/run_mission.sh`; every run's output is in [`results/`](results)), 49–62 m each, with people and equipment in all but the
first:

| Run | Route | Legs | Tag detection | Tag losses (longest) | Closest gap, tag to bumper | Bed's closest wall | Closest person to the bed |
|---|---|---|---|---|---|---|---|
| `ct_mri_clean` | store → CT → MRI, no traffic | 4 / 4 | 98.7 % | 2 (2.3 s) | 0.81 m | 0.49 m | – |
| `ct_mri_traffic` | the same, with doctor, nurse, patient, wheelchair, parked bed | 4 / 4 | 99.7 % | 4 (0.4 s) | 0.54 m | 0.49 m | 1.13 m |
| `ward_36` | store → two 90° junctions → ward 36, with traffic | 5 / 5 | 99.0 % | 2 (2.2 s) | 0.78 m | 0.49 m | 1.58 m |
| `ward_36_side` | the same, mast with three tags | 5 / 5 | 100 % | 0 | 0.65 m | 0.48 m | 1.42 m |

All four ran on the current map (below), and no goal had to be sent twice. The closest gaps came in turns, mostly
the one out of the bed store: the Go2 turns west right in front of the bed, which is still in the store's door.
The same turn caused the two longer tag losses (2.2 and 2.3 s): the tag on the Go2's back turns edge-on to the
bed's camera, and the follower's search finds it again. Over each whole run the mean gap was 1.28–1.54 m. The bed's
closest wall, 0.48–0.49 m, is its pass through the bed store's 2.0 m door. In the traffic run a nurse stepped into
the Go2's path and stood there. YOLO saw her, the Go2 stopped, waited 5 s and replanned around her (the
wait-and-replan node), twice. The Go2 alone also walked into X-ray room 42 through its 1.4 m door, into the CT room
and out of both (`go2_imaging`, 6 / 6 legs). Leaving room 42, Nav2 gave up on one goal short of the corridor and the
mission sent it again, the only re-send in all five runs.
`results/demo_*` belongs to the video above. It was recorded on the first map, which had the corridors but not
the rooms (100 % detection, no tag loss, closest gap 0.50 m).

### The Go2's map

The simulated operator walks the Go2 through every corridor and into every room while SLAM Toolbox maps, as an
operator would with the real robot. Map 3 is the one in use: every room, wall corner and door opening of the CAD is in it, with
the walls 4.1 cm from the CAD on average and 1.9 % of the building's inside left unknown, mostly behind equipment
(Sim, [`results/map_check.txt`](results/map_check.txt), [map against the CAD](results/map_vs_truth.png)). Maps 1 and
2 were wrong by up to 0.5 m because the 2D scan was capped at 10 m; [How it works](docs/HOW_IT_WORKS.md) explains why.

<p align="center"><img src="docs/media/map_before_after.png" width="100%" alt="Three SLAM maps of the hospital, north up: corridors only, every room with the scan capped at 10 m, and every room with the full-range scan, which shows every room and wall corner"></p>

### Calibration of the bed's camera (Calc vs Sim)

`tools/calib_tag.py` measures the tag's size at known distances in Gazebo: it places the bed behind the standing Go2
and runs the follower's own detector.

| Distance | 0.72 m | 1.00 m | 1.30 m | 2.10 m | 3.00 m | 5.00 m |
|---|---|---|---|---|---|---|
| Tag size, Calc (f 476.6 px, 120 mm tag) | 79 px | 57.2 px | 44.0 px | 27.2 px | 19.1 px | 11.4 px |
| Tag size, Sim | – | 56.8 px | 43.6 px | 26.7 px | 18.8 px | 12.0 px |

Detection was 100 % at every distance from 0.6 to 5 m. So the follower's 44 px set point means 1.30 m from camera to tag
on this bed.

---

## How the simulation works

```
                    Go2 (leader)                                                bed (follower)
 XT16 LiDAR ─► KISS-ICP ─► 2D scan ─► SLAM Toolbox localization ─► Nav2          foot-end camera
 D435i ─► YOLOv8n + depth ─► people in path ─► wait 5 s and replan    │                 │
                                                                      ▼                 ▼
          XT16 cloud, rear sector ─► convoy pacer: slow / wait for the bed     AprilTag 36h11
                                                                      │        size + offset
                                                          Sport API Move       │
                                                                      ▼        ▼
                                                                Go2 ═══ tag ═══ follower law ─► bed drive
                                                                                LiDAR guard (0.45 m) ─┘
```

1. **The Go2.** Unitree's go2_description model, with the Hesai XT16, the D435i and my 3D-printed marker mast. Its
   software: KISS-ICP LiDAR odometry, a 2D scan, SLAM Toolbox (one mapping walk, then localization), Nav2 with NavFn
   and Regulated Pure Pursuit at 0.30 m/s, YOLOv8n with depth for people and furniture, the wait-and-replan node, the
   approach-goal wrapper and the cmd_vel to Sport API bridge.
2. **The bed follows the tag.** Tag size `sqrt(quad area)` against the 44 px set point gives the speed, and the image
   offset gives the steering, with deadbands and a short lost-tag coast. Three additions, each switchable: a search
   turn after a loss, a LiDAR stop for anything within 0.45 m of the bumper, and a metric range from the tag size.
3. **The Go2 waits for the bed.** A leader that walks its route whatever the follower does leaves a follower that has
   lost the tag behind. Here the Go2 finds the bed in its own LiDAR cloud, behind it: it slows beyond 1.9 m, stops
   beyond 3.1 m, and raises an alarm after 30 s. It never walks away from a patient's bed.
4. **Corners as arcs.** A tag follower cuts every corner. When the Go2 crossed a junction diagonally, the bed hit
   the wall corner. When it turned on the spot, the tag turned away and the bed never found it again. The Go2 now
   walks each junction as one 4 m radius arc, so a follower 2.6 m behind settles on a 3.0 m radius, about 1 m clear of
   the corner (Calc).

The full explanation, with every parameter, is in **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)**.

### Design decisions, and why

| Change | Why |
|---|---|
| Legs animated, body moved by a velocity controller (the Sport API's Move) | No legged physics: the Go2's own locomotion controller is a black box on the real robot too. The simulated Sport API copies the real one's behaviour (short-lived set points, the gait's minimum speeds, lag) |
| KISS-ICP: floor and ceiling removed, voxel 0.1 m, leg odometry as the motion prior | A 55 m corridor gives ICP nothing along its length. On a 21.4 m corridor walk, voxel 0.1 alone was 61 % short, with floor and ceiling removed 21 %, with the leg-odometry prior 1.7 % (Sim, [`results/kiss_corridor.txt`](results/kiss_corridor.txt)) |
| SLAM Toolbox: scan from the whole LiDAR cloud, 60 m range for mapping and 25 m for localization, map updates every 10 s while mapping, Nav2's map served from the saved file during navigation, 3 m loop-search window | KISS-ICP cuts its own cloud at 10 m, so a scan made from it sees only the side walls in a corridor and the map came out 2.3 % short. Rebuilding a hospital-sized map stalled scan processing (with the every-room map, enough for Nav2 to abort goals), and an 8 m window snapped matches 2.6 m along the self-similar corridors |
| Nav2 starts after `auto_localize` | Costmaps that start before localization never publish |
| The follower drives a 160 kg, 2.14 m bed | The law's two wheel commands become forward and turning speed |
| Convoy pacer, arc corners, mission re-sends | See above |

---

## Run it

Tested on macOS (Apple Silicon). ROS 2 Jazzy, Nav2, SLAM Toolbox and Gazebo Harmonic come from one project-local
[pixi](https://pixi.sh) environment built from [RoboStack](https://robostack.github.io).

```bash
pixi install                                        # once: creates .pixi/ in the project folder
tools/get_detector.sh                               # once: YOLOv8n -> models/yolov8n.onnx (Ultralytics, AGPL-3.0)
```

**One-time mapping.** The SLAM Toolbox pose graph (~410 MB) is too large for the repository. The occupancy map is
committed, but localization needs the graph, so make it once (a 673 m walk through every corridor and room, about
35 minutes):

```bash
./run.sh ros2 launch launch/sim.launch.py bed:=false gui:=false
./run.sh ros2 launch launch/leader.launch.py mode:=mapping           # second terminal
./run.sh python task/map_drive.py                                    # third terminal: saves maps/hospital_go2.*
./stop.sh
```

**A convoy run**, logged and evaluated:

```bash
tools/run_mission.sh ct_mri ct_mri_traffic                           # store -> CT -> MRI with people and equipment
tools/run_mission.sh ward_36 ward_36                                 # two corners to ward 36
GUI=true RVIZ=true tools/run_mission.sh ward_36 ward_36              # with the Gazebo window and RViz
PACER=false tools/run_mission.sh ward_36 ward_nopacer                # without the convoy pacer
SIDE_TAGS=true tools/run_mission.sh ward_36 ward_36_side             # mast with three tags
```

Each run writes `out/eval/<run>_nav.txt` (localization, path tracking, goals) and `out/eval/<run>_eval.txt` (convoy
gap, clearances, people, follower statistics). `./stop.sh` stops everything this project started.

| Command | What it does |
|---|---|
| `./run.sh python tools/check_map.py` | The SLAM map against the true hospital geometry |
| `./run.sh python tools/calib_tag.py` | Tag size against distance on the bed's camera (Calc vs Sim) |
| `REC=true tools/run_mission.sh ct_mri demo` then `./run.sh python tools/render_video.py demo` | Record and render the video |
| `tools/record_gui_video.sh ward_36 gui_video` | Record the Gazebo and RViz windows during a run and combine them into one video, with the bed's and the Go2's camera views |

`run.sh` runs a command in the pixi environment with CycloneDDS (FastDDS delivered no data between processes on macOS)
and its own Gazebo partition.

## Tests

Unit tests cover the parts that do not need ROS 2 or Gazebo: the follower law (tag choice, tag size, speed and
steering, `follower/follower_law.py`), the hospital frames, bed clearance and parking poses on the real CAD
(`task/hospital.py`), and the gap geometry used by the convoy evaluation (`tools/eval_convoy.py`). GitHub Actions runs
them with a lint check on every push and pull request.

```bash
pip install -r tests/requirements.txt
pytest
```

The tests check the code's logic. They do not replace the Gazebo runs above, which test the full system.

### C++ port of the follower's camera front-end

`ws/src/tag_preprocess` is a C++17 ROS 2 package (`rclcpp`, OpenCV, the AprilTag 3 C library) that ports the bed
follower's camera front-end: grayscale conversion, optional CLAHE, tag36h11 detection with the same detector settings,
the adaptive-threshold fallback (Gaussian, 11 px block, C = 2) and tag-ID filtering (centre tag first, side tags with
the 85 px aim shift). The node publishes the chosen tag as `vision_msgs/Detection2DArray` on `/tag_preprocess/target`
(aim point, tag width in px, tag ID, raw or adaptive) and the image it was found in on `/tag_preprocess/image`.

The results above come from the Python follower (`follower/bed_follower.py`). The C++ node runs next to it and does
not drive the bed. GoogleTest tests cover the preprocessing, tag selection, fallback logic and detector on rendered
tags. Test vectors generated from `follower_law.py` (`tests/test_cpp_parity.py`) keep the tag size and tag selection
in step with the Python follower. CI builds and tests the package with colcon in a ROS 2 Jazzy container.

```bash
./run.sh bash -c "cd ws && colcon build && colcon test && colcon test-result --verbose"
./run.sh bash -c "source ws/install/setup.bash && ros2 run tag_preprocess tag_preprocess_node --ros-args -p use_sim_time:=true"
```

On macOS the build uses the Xcode Command Line Tools compiler (`xcode-select --install`).

---

## Repository layout

```
cad/            hospital.json and robot.json from my CAD models (via the autonomous-hospital-bed project)
description/    Go2 (go2_description + sensor payload + marker mast) and the bed with its follow camera
worlds/         Gazebo world of the hospital imaging department
maps/           the Go2's SLAM map (the pose graph is made locally, see above)
config/         SLAM Toolbox (mapping, localization), Nav2, RViz, video layouts
launch/         sim.launch.py (Gazebo, both robots, bridges), leader.launch.py (the Go2's stack)
leader/         the Go2's nodes: KISS-ICP, scan relay, localization, YOLO, wait-and-replan, convoy pacer
follower/       the AprilTag follower on the bed (control law in follower_law.py, ROS-free)
ws/src/         tag_preprocess: C++ ROS 2 port of the follower's camera front-end (GoogleTest, colcon)
task/           Sport API stand-in, missions, traffic scenario, loggers, recorder, mapping walk
tools/          run script, Nav2 readiness check, evaluation, calibration, map check, KISS-ICP corridor test, videos
results/        the output of every evaluated run, the calibration, the map check and the KISS-ICP corridor test
docs/           HOW_IT_WORKS.md and the images used here
tests/          unit tests (pytest), run by GitHub Actions (.github/workflows/ci.yml)
thirdparty/     Unitree go2_description (BSD-3-Clause)
```

---

## Limitations of the simulation

- **Simulation only.** All hospital convoy results come from Gazebo. The physical follower was a JetBot.
- **The map just misses my own strict check.** Every room is mapped and the walls are 4.1 cm from the CAD on
  average, but 83 % of the map's wall cells are within 10 cm and the check asks for 90 %
  ([`results/map_check.txt`](results/map_check.txt), [picture](results/map_vs_truth.png)). Most of the rest is a
  0.18° turn of the whole map about its start point, up to 6 cm at the far end. The MRI room is mapped from its doors
  only, and what stands behind equipment stays unknown.
- **The bed trails further than its set point.** The proportional speed law needs an error to make speed, so the bed
  settles at about 37 px (1.5 m tag to bumper) instead of 44 px (1.1 m).
- **Sharp turns still cost the tag briefly.** In the turn out of the bed store the tag turns edge-on to the bed's
  camera, and in two runs it was lost for 2.2–2.3 s before the follower's search found it again. Everywhere else,
  the two arc corners included, no loss lasted longer than 0.4 s.
- **Guarded ahead only.** The bed's LiDAR guard and the Go2's YOLO look forward. The scripted people do not react to
  the robots, and a slow patient passed 1.1 m from the bed's side.
- **Corners need the arc.** The fix lives in the mission's waypoints. A leader that turns on the spot in a junction
  still loses its follower, so a real deployment would put the arc into the planner.
- **Legs and sensors are idealised.** No foot slip or gait dynamics. No depth-camera noise (Gazebo's noise pass
  crashes on Apple Metal). The LiDAR captures a whole revolution at one instant.

## License

[MIT](LICENSE) for my code. `thirdparty/go2_description` is Unitree's (BSD-3-Clause, its own LICENSE). The YOLOv8n
weights are not included: `tools/get_detector.sh` downloads and exports them (Ultralytics, AGPL-3.0).
