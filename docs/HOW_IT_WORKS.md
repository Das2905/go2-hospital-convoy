# How it works

> **This document describes the simulation.** Nothing in it was run on real robots. My real-hardware work (a
> physical Unitree Go2 EDU leading a physical NVIDIA JetBot, my master's thesis) is summarised in the
> [README](../README.md#background-the-real-robots-masters-thesis).

A Unitree Go2 walks ahead through a hospital imaging department and an autonomous hospital bed follows it,
steering only by an AprilTag on the Go2's back. The two robots share no link: the bed sees the tag, and the Go2
sees the bed in its LiDAR.

The Go2 side is adapted from my master's thesis work on a physical Go2 and set up here for a hospital's long corridors. The
bed is the one from my autonomous hospital bed project, and it follows the Go2 with a camera-only AprilTag
follower.

Every number in this repository carries one of two labels:

| Label | Meaning |
|---|---|
| **Sim** | Measured in this Gazebo simulation against Gazebo's true poses, which no robot reads. |
| **Calc** | Computed, e.g. a tag's size in pixels from the camera's focal length. |

---

## 1. The world and the robots

**Hospital.** The imaging department comes from my hospital CAD model (via the autonomous-hospital-bed project:
`cad/hospital.json`, `worlds/build_world.py`): 6 m corridors, X-ray, CT and MRI rooms, wards, door signs, fixtures.
Gazebo Harmonic runs it. The convoy runs use these routes:

| Mission | Route | Doors / corners |
|---|---|---|
| `ct_mri` | bed store → main corridor west → bed handed over at the CT door → on to the MRI door | 2.0 m store door, 49 m |
| `ward_36` | bed store → main corridor → cross corridor north → north corridor east → room 36's door | 2 junction corners (90°), 62 m |
| `go2_imaging` | Go2 alone: into X-ray room 42 (1.4 m door) and out, into the CT room and out, to the MRI door | never into the MRI room (MR zone IV) |

**Go2** (`description/go2.py`). Links, masses, inertias, joint limits and meshes are Unitree's `go2_description`
(BSD-3). The sensor payload sits at these mounting transforms:

| Frame | Sensor | Mount (from base_link) | Simulated as |
|---|---|---|---|
| `hesai_lidar` | Hesai PandarXT-16 | x 0.171, z 0.0908 | 16 rings −15..+15°, 360°, 2000 points per ring, 10 Hz, ±1 cm |
| `camera_d435i_camera_link` | Intel RealSense D435i | x 0.355, z 0.085, yaw 30° | colour + aligned depth 424 × 240, 15 Hz |
| `marker_mast` | my 3D-printed PLA marker mast (rev. A) | on the body's rear half, tag face to the rear | tag36h11 id 0, 120 mm (side tags 1 / 2 optional) |

The Go2 has no legged physics here. Gazebo's VelocityControl moves the body, as the Sport API's Move command does on
the real robot, and a trot pattern animates the 12 leg joints (`task/go2_sport_sim.py`). The simulated Sport API
behaves like the real one: a Move is a short-lived set point, the gait does not start below
0.20 m/s or 0.5 rad/s, and velocity follows the command with a lag. It also publishes the Go2's built-in leg odometry
with an assumed few-per-cent error.

**Bed** (`description/bed.py`). The 2.14 × 1.01 m, 160 kg bed with a central differential drive and two 270° LiDARs,
from the bed project. For the convoy it gets one monocular colour camera on the foot-end bumper, at the tag's height
(0.48 m): 640 × 480 at 15 Hz, 68° field of view, f = 477 px. The bed's RGB-D cameras are left out: the follower
uses one plain camera.

## 2. The Go2: navigation stack (`launch/leader.launch.py`)

```
 /lidar_points ─► KISS-ICP ─► /kiss/odometry ─► odom→base_link
       │             └──► /kiss/frame ─► pointcloud_to_laserscan ─► scan_qos_relay ─► /scan
       │                                                                              │
       │                                     SLAM Toolbox (mapping once / localization) ◄┘ ─► map→odom
       │                                                                              │
 D435i ─► YOLOv8n + depth ─► people / furniture obstacles ─► Nav2 costmaps            │
                     └──► /yolo/human_in_path ─► obstacle_wait_replan ─► /nav_emergency_stop
                                                                                       ▼
 /rviz_goal_pose ─► approach_goal_wrapper ─► Nav2 (NavFn + Regulated Pure Pursuit 0.30 m/s)
                                                    │ /cmd_vel_nav2
                                     convoy_pacer ◄── /lidar_points (rear sector)
                                                    │ /cmd_vel
                                            cmd_vel_bridge ─► Sport API (Move 1008) ─► Go2
```

The settings are in `config/` and `leader/kiss_icp_node.py`, and the launch file explains each one in its docstring:

| Part | Setting | Why |
|---|---|---|
| KISS-ICP | the algorithm (kiss-icp 1.3.0) in a small node; floor and ceiling returns removed, voxel 0.1 m, the Go2's leg odometry as the motion prior | No macOS build of the ROS 2 package. Long flat corridor walls give ICP nothing along the corridor: on a 21.4 m corridor walk, voxel 0.1 alone came out 61 % short, with floor and ceiling removed 21 %, with the leg-odometry prior 1.7 % (Sim, `tools/kiss_corridor_test.py`, `results/kiss_corridor.txt`) |
| 2D scan, SLAM Toolbox | scan from the whole cloud; mapping at 60 m with 10 s map updates; localization at 25 m, with Nav2's map served from the saved file (`nav2_map_server`) and SLAM Toolbox's own grid rebuilt only hourly; loop-search window 3 m (`config/slam_toolbox_*.yaml`) | KISS-ICP's 10 m crop limited every scan to 10 m, which sees only the side walls in a corridor: the map came out 2.3 % short. Rebuilding the hospital's grid stalled the scan processing: with the every-room map even every 60 s took long enough for Nav2's controller to abort 3–6 goals a run ("extrapolation into the future"). Nav2 needs the map once, so it now comes from the file. An 8 m search window let a match snap 2.6 m along the self-similar corridors |
| Nav2 | ROS 2 Jazzy, NavFn (A*) and Regulated Pure Pursuit at 0.30 m/s (`config/nav2_go2.yaml`) | |
| Start-up | Nav2 starts once `auto_localize` has placed the Go2 on the map; `tools/nav2_ready.py` then waits until the map→base_link transform is fresh and the global costmap has published; if the costmap is still missing after 40 s, it resets and restarts Nav2's lifecycle (logged in `<run>_nav2_reset.log`) | Costmaps that started before the first map→odom transform never published. Under extra load (the video recorder) it happened once more, and the lifecycle reset, as from RViz's Nav2 panel, cleared it. With the larger every-room map, SLAM Toolbox's transform is late after start-up; in one evaluation run (ward_36) three resets made while the transform was still stale did not help, and a reset once it was fresh did. Hence the freshness check before any reset |
| Convoy | `convoy_pacer` | see section 4 |

**Map.** The simulated operator walks the Go2 along every corridor and into every room through its door
(`task/map_drive.py`, 673 m) while SLAM Toolbox maps, as an operator would with the real robot. The MRI
room is mapped from its doors only: a ferromagnetic robot stays out of MR zone IV. The first walk kept to the
corridors, and the rooms came out as grey fans seen through the doors. Entering every room cut the unknown share of
the building's inside from 43 % to 14 %, but the walls were still 23.6 cm off on average, and 49 cm at the far
west end.

The cause was a crop, not the scan matcher. The 2D scan is made from KISS-ICP's output cloud (`/kiss/frame`), and
KISS-ICP cuts that cloud at its own 10 m `max_range`. So the scan never reached further than 10 m,
whatever its range setting said. In a 65 m corridor with 10 m of view, nothing fixes the position along the corridor:
the map took on the odometry's distance error and came out 2.3 % short (a similarity fit to the CAD on a corridor test
walk; once scaled, that walk's map fitted to 3.4 cm). The KISS-ICP node now passes the whole self-filtered cloud
to the scan, mapped at 60 m (the simulated XT16's range), so the scan sees the corridors' end walls. Map
updates during mapping are every 10 s instead of every 1 s, so SLAM Toolbox keeps up: its lag was up to 10 s before
and is under 3 s now.

The map is from a 673 m walk (Sim, `tools/check_map.py`, `results/map_check.txt`, `results/map_vs_truth.png`,
`docs/media/map_before_after.png`):

| | Every room, scan capped at 10 m (before) | Every room, full-range scan (now) |
|---|---|---|
| Mean distance of the map's walls from the CAD | 23.6 cm | 4.1 cm |
| Map cells within 10 cm of a CAD surface | 48 % | 83 % |
| Corridor walls present in the map | 49 % | 91 % |
| Unknown share of the building's inside | 14 % | 1.9 % |
| Scale error (similarity fit to the CAD) | 1.7 % | 0.16 % |
| SLAM pose error during the walk (RMS) | 0.64 m | 0.13 m |

What remains is mostly a 0.18° turn of
the whole map about its start point (2.4 cm mean once removed): 1 cm at the start, up to 6 cm at the far west end.
It still misses my own strict check (90 % of cells within 10 cm). What is still grey is behind equipment, plus parts of
the MRI room.

**People.** YOLOv8n (stock COCO weights, exported to ONNX at 416 px) runs on the D435i image.
Depth places each person and each piece of furniture in `base_link`, and they go into the costmaps as small point
clouds. A person in the Go2's path within 3 m raises `/nav_emergency_stop`. The wait-and-replan node stops
the Go2, waits 5 s, and sends the goal again, so Nav2 replans around a person who stays.

**Goals.** The mission (`task/convoy_mission.py`) sends goals the way an operator does, as RViz goals on
`/rviz_goal_pose`. The approach-goal wrapper turns each one into an approach pose 1 m short plus the goal,
so the Go2 arrives facing the right way without spinning on the spot. Arrival is judged on the Go2's own
localization. If Nav2 gives up short of a goal, the mission sends it again, as the operator would click again. It
counts every re-send, and there were none in the evaluation runs.

## 3. The bed: AprilTag follower (`follower/bed_follower.py`)

No map, no planner: one camera image in, one velocity command out. The control law:

* **Detect.** AprilTag 36h11 with the AprilTag 3 library (raw grey image first, adaptive threshold as a fallback).
  Centre tag 0 preferred; side tags 1 / 2 shift the aim by 85 px to the Go2's centre line.
* **Distance from size.** `w = sqrt(area of the tag's corner quadrilateral)`. Set point 44 px, which is a 1.30 m
  camera-to-tag distance on the bed's camera (Calc; 43.6 px measured in Gazebo at 1.30 m, Sim,
  `tools/calib_tag.py`). Back off at 79 px (0.72 m). Speed rises from 0.12 to 0.52 between 44 and 27 px.
* **Steer.** Image offset from the centre with a 0.12 deadband, gain 0.25 (0.55 near the image edge, where speed drops
  to 65 %), clamp 0.18.
* **Lost tag.** Coast for 0.35 s (a gentle turn towards the last side), then stop.

The law's two wheel commands become the bed's forward and turning speed (0.9 m/s per unit command, the bed's 0.82 m
track). Three additions, each can be switched off (`-p search:=false`, `-p lidar_guard:=false`):

* **search:** after the coast, turn on the spot towards the side the tag was last seen (up to 90°) instead of stopping;
* **LiDAR guard:** the bed's own LiDARs stop it for anything within 0.45 m ahead of the bumper, whatever the camera
  says (a person stepping in between, the Go2's legs);
* **metric range** `f · s / w`, logged only. On the convoy runs it reads 0.12–0.15 m long on average with the single tag (RMS 0.23–0.28 m; 0.27 m long with the three-tag mast)
  against the true camera-to-tag distance; head-on at a standstill it is within 1 cm on average (Sim). A tag seen at an angle
  looks smaller, so the range reads long.

The bed settles at about 37 px, not 44: a proportional speed law needs an error to produce speed, and the Go2 walks
at 0.30 m/s. So the bed trails at about 1.5 m tag-to-bumper rather than 1.1 m (Sim; a steady state of ~35 px, Calc).
That is how the law behaves, kept as it is.

## 4. The Go2 waits for the bed (`leader/convoy_pacer.py`)

A leader that walks its route whatever happens behind it leaves a follower that has lost the tag in a sharp turn
behind for good. A hospital transport cannot leave a patient's bed behind, so the Go2 watches the bed with its own
LiDAR, still with no link between the robots:

* the nearest point in the XT16 cloud within ±35° of straight back, 0.15–1.3 m above the floor, is the bed;
* up to 2.4 m from the LiDAR (about 1.9 m bumper to tail) the Go2 walks at full speed, from 2.4 to 3.6 m it slows
  linearly, and beyond that it stands and waits (turning on the spot is allowed, which helps the bed find the tag);
* after 30 s of waiting the state becomes `lost`, an alarm for the staff. The Go2 still waits: it never walks away.

The pacer reads the 3D cloud, not the 2D `/scan`. The scan keeps only returns from the LiDAR's own height up, and most
of a hospital bed is below the Go2's LiDAR (0.43 m). Only 18 beams of the bed reached the scan, and they dropped in
and out as the body bobbed, so the pacer flickered between follow and wait every second (Sim).

## 5. Corners: the Go2 walks an arc

A tag follower steers straight at the tag, so it cuts every corner the leader takes. Two failures in the simulation
set the corner geometry:

1. The Go2 crossed a junction diagonally: the bed cut the chord and ran into the wall corner.
2. The Go2 turned 90° on the spot in the middle of the junction: the tag turned away from the bed, still in the
   corridor behind, and the bed never found it again (Sim).

A follower a distance `d` behind a leader on a circle of radius `R` settles on a circle of radius `sqrt(R² − d²)`. With
`d` ≈ 2.6 m (tag to the bed's axle), the leader needs `R` ≥ 3.9 m for the bed to stay about 1 m clear of the inner
corner (Calc). The mission therefore walks each junction as one R 4 m arc. The intermediate arc points are
"through" goals: the next goal is sent 1 m before each one, so Nav2 switches path while the Go2 keeps walking.

With the arcs, the route with two corners runs with 99.0–100 % tag detection, and the bed kept the tag through both
junction corners: the only losses were in the turn out of the bed store (Sim, `ward_36` and `ward_36_side`).

## 6. Evaluation

`tools/run_mission.sh <mission> <run> [scenario flags]` starts the simulation and the Go2's stack and waits
for localization and Nav2. Then it starts the pose logger, the follower, the traffic scenario and the mission. At the
end it stops everything and runs the two evaluations:

* `tools/nav_stats.py`: localization (map pose vs truth, walking and standing), how closely the Go2 tracks Nav2's
  plan, every goal's time, arrival error and re-sends;
* `tools/eval_convoy.py`: the convoy gap (tag face to bumper, and outline to outline), wall clearance of both robots'
  true outlines, every person's and every piece of equipment's closest approach, and the follower's statistics
  (detection rate, tag size, steering offset, losses).

The traffic (`task/scenario.py`): a wheelchair and a parked bed along the corridor walls, placed after mapping so the
costmaps meet them for the first time. A doctor walks towards the convoy, a nurse steps into the Go2's path and
stands there for 10 s, a slow patient walks towards the convoy, and a visitor comes down the cross corridor. The people
are Gazebo actors on a fixed script: they do not react to the robots.

`tools/calib_tag.py` places the bed behind the standing Go2 at known distances and runs the follower's own detection:
100 % detection from 0.6 to 5 m, and Calc and Sim tag sizes within 0.6 px (Sim, `results/calib_tag.txt`).

## 7. Simulation limits

* The legs are animated, not simulated: no foot slip, no gait dynamics. The LiDAR and camera move with a planar body
  plus a small bob.
* Gazebo's depth camera has no noise (its noise pass crashes on Apple's Metal), and the LiDAR captures a whole
  revolution at one instant, so KISS-ICP's deskewing has nothing to do.
* The people are scripted. They walk into a robot's path whether or not it is there.
* The bed's LiDAR guard looks forward only. A person or object passing beside the bed is not guarded.
