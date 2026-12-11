#!/bin/bash
# Stop everything this project started (simulation, leader stack, follower, task scripts): only processes whose
# command line names this project's folder or its launch files.
HERE="$(cd "$(dirname "$0")" && pwd)"
pids=$( (pgrep -f "$HERE/"; pgrep -f "launch/sim.launch.py"; pgrep -f "launch/leader.launch.py"; pgrep -f "out/convoy_run.sdf") | sort -u | grep -v "^$$\$")
[ -z "$pids" ] && { echo "nothing running"; exit 0; }
kill $pids 2>/dev/null; sleep 3
left=$(for p in $pids; do kill -0 "$p" 2>/dev/null && echo "$p"; done)
[ -n "$left" ] && kill -9 $left 2>/dev/null
echo "stopped $(echo $pids | wc -w | tr -d ' ') processes"
