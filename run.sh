#!/usr/bin/env bash
# Run a command inside the project's pixi env (ROS 2 Jazzy + Nav2 + Gazebo Harmonic).
#   ./run.sh ros2 launch launch/sim.launch.py [gui:=false]
cd "$(dirname "$0")"
export GZ_IP=127.0.0.1                      # multicast discovery breaks after network changes
export GZ_PARTITION=${GZ_PARTITION:-convoy}        # own partition: other Gazebo runs on this Mac do not cross-talk
export ROS_LOCALHOST_ONLY=1
# CycloneDDS, not FastDDS: on this Mac FastDDS ended up discovering topics but delivering no data at all, even
# between two fresh processes (shared memory or UDP alike); CycloneDDS over loopback works and suits Nav2 well
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
# camera frames are 1-3 MB: with macOS's default 768 kB UDP receive buffer a best-effort frame loses a fragment and
# never arrives -> ask for 4 MB (kern.ipc.maxsockbuf is 8 MB)
# localhost-only discovery gives each process a participant index, by default at most 10 of them: a GUI run with RViz
# and the screen recorder needs more ("Failed to find a free participant index") -> allow 40
export CYCLONEDDS_URI='<CycloneDDS><Domain><Internal><SocketReceiveBufferSize min="4MB"/></Internal><Discovery><MaxAutoParticipantIndex>40</MaxAutoParticipantIndex></Discovery></Domain></CycloneDDS>'
exec pixi run "$@"
