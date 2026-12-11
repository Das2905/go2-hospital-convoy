#!/bin/bash
# One complete, logged convoy run (Sim): simulation (Go2 + bed), the Go2's navigation stack, the bed's tag follower,
# hospital traffic, ground-truth loggers and the mission; then everything is stopped and evaluated.
#
#   tools/run_mission.sh <mission> <run name> [scenario flags...]
#   tools/run_mission.sh ct_mri ct_mri_1
#   tools/run_mission.sh ct_mri ct_mri_quiet --no-people
#   GUI=true RVIZ=true tools/run_mission.sh ward_36 ward_1        (with the Gazebo window and RViz)
#   SIDE_TAGS=true tools/run_mission.sh ward_36 ward_side         (the mast with side tags 1 and 2)
#   PACER=false tools/run_mission.sh ward_36 ward_nopacer         (no convoy pacer: the Go2 does not wait for the bed)
#   FOLLOWER_ARGS="-p search:=false -p lidar_guard:=false" tools/run_mission.sh ward_36 ward_plain   (follower law only)
#   REC=true tools/run_mission.sh ct_mri demo                     (also record for the video: task/recorder.py)
#
# Logs: out/logs/<run>_*.log; results: out/eval/<run>_{mission.json,poses.csv,truth.csv,scene.json,follow.csv,
# nav.txt,eval.txt}.
set -u
cd "$(dirname "$0")/.."
MISSION=$1; RUN=$2; shift 2
EV=out/eval/$RUN; LG=out/logs/$RUN; mkdir -p out/eval out/logs
read GX GY GYAW BX BY BYAW < <(./run.sh python -c "
import sys; sys.path.insert(0, 'task'); from convoy_mission import START
g, b = START['$MISSION']; b = b or (g[0], g[1] - 30.0, g[2])
print(*g, *b)" 2>/dev/null | tail -1)
BED=true; [ "$MISSION" = go2_imaging ] && BED=false

./stop.sh > /dev/null
./run.sh ros2 launch launch/sim.launch.py gui:=${GUI:-false} rviz:=${RVIZ:-false} bed:=$BED side_tags:=${SIDE_TAGS:-false} \
    go2_x:=$GX go2_y:=$GY go2_yaw:=$GYAW bed_x:=$BX bed_y:=$BY bed_yaw:=$BYAW > ${LG}_sim.log 2>&1 &
sleep 20
./run.sh ros2 launch launch/leader.launch.py mode:=navigation convoy:=$([ $BED = true ] && echo ${PACER:-true} || echo false) > ${LG}_leader.log 2>&1 &
until grep -q "Publishing to /initialpose" ${LG}_leader.log; do sleep 2; done
until grep -q "Managed nodes are active" ${LG}_leader.log; do sleep 2; done   # Nav2 starts after auto_localize
sleep 4
# Wait until localization's map->base_link is fresh and the global costmap is published; under load it sometimes
# came up active but never published, and tools/nav2_ready.py then resets + restarts Nav2 (logged when used).
./run.sh python tools/nav2_ready.py ${LG}_nav2_reset.log
./run.sh python task/pose_logger.py ${EV}_poses.csv map > ${LG}_poses.log 2>&1 &
if [ $BED = true ]; then
  ./run.sh python follower/bed_follower.py --ros-args -p use_sim_time:=true ${FOLLOWER_ARGS:-} -p log:=${EV}_follow \
      > ${LG}_follower.log 2>&1 &
  ./run.sh python task/scenario.py --mission $MISSION --log $EV "$@" > ${LG}_scenario.log 2>&1 &
fi
[ "${REC:-false}" = true ] && { ./run.sh python task/recorder.py > ${LG}_recorder.log 2>&1 & sleep 8; }
sleep 3
./run.sh python -u task/convoy_mission.py --mission $MISSION --log $EV 2>&1 | grep -v "LOCALHOST\|localhost_only" | tee ${LG}_mission.log
sleep 3
./stop.sh > /dev/null
./run.sh python tools/nav_stats.py $EV 2>&1 | grep -v "LOCALHOST\|localhost_only"
[ $BED = true ] && ./run.sh python tools/eval_convoy.py $EV 2>&1 | grep -v "LOCALHOST\|localhost_only"
exit 0
