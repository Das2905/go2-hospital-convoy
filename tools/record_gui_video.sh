#!/bin/bash
# One run with the Gazebo and RViz windows side by side on the main display, recorded and composed into one video:
#
#   tools/record_gui_video.sh [mission] [run name]          (default: ward_36 gui_video)
#
# Gazebo (left) and RViz (right) are placed by config/video/gazebo_gui.config and config/video/rviz.rviz (made for a
# 1470 x 956 pt display). Keep the main display free while it records: whatever covers the windows is recorded too.
# Output: out/screen/<run>/ (raw recording) and out/<run>.mp4 (tools/compose_gui_video.py).
cd "$(dirname "$0")/.."
MISSION=${1:-ward_36}; RUN=${2:-gui_video}; OUT=out/screen/$RUN
rm -rf $OUT; mkdir -p $OUT out/logs
caffeinate -dimsu -w $$ &                                 # no screen saver or display sleep while recording
export GUI=true RVIZ=true GZ_GUI_CONFIG=$PWD/config/video/gazebo_gui.config RVIZ_CONFIG=$PWD/config/video/rviz.rviz
tools/run_mission.sh $MISSION $RUN > out/logs/set_$RUN.txt 2>&1 &
RM=$!
until pgrep -f rviz2 > /dev/null && pgrep -f "gz sim -g" > /dev/null; do sleep 2; done
sleep 15                                                  # the GUI loads the hospital
# the recorders stop with the run: run_mission's stop.sh sends them SIGTERM when the mission is over. The ROS side
# is restarted if it ends early, so a fault there costs a few camera frames, not the recording.
( while kill -0 $RM 2>/dev/null; do ./run.sh python tools/record_screen.py $OUT ros >> out/logs/${RUN}_ros.log 2>&1
  sleep 1; done ) &
LOOP=$!
./run.sh python tools/record_screen.py $OUT screen > out/logs/${RUN}_screen.log 2>&1 &
wait $RM
kill $LOOP 2>/dev/null; sleep 2; pkill -f "record_screen.py $OUT" 2>/dev/null; sleep 3
cat out/logs/set_$RUN.txt | grep -E "^legs|walking|detection|losses"
./run.sh python tools/compose_gui_video.py $OUT out/$RUN.mp4
