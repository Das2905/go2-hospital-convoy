#!/usr/bin/env python3
# From my Go2 navigation code (cmd_vel_bridge.py). Changes for the simulation, nothing else:
#   * the Sport API request is a std_msgs/String with JSON {"api_id": .., "parameter": ".."} for
#     task/go2_sport_sim.py (the real robot's unitree_api/Request message is not available off the robot);
#   * the start-up pause between StandUp and BalanceStand no longer blocks the executor (sim time).
"""
cmd_vel → Go2 Sport API Bridge.

Subscribes to /cmd_vel (geometry_msgs/Twist) from Nav2.
Subscribes to /nav_emergency_stop (std_msgs/Bool) from obstacle_wait_replan.py.
Publishes to /api/sport/request (unitree_api/Request) to move the Go2.

API command IDs (confirmed via go2_ros2_sdk):
  1002 = BalanceStand   (stand in balance mode, ready for movement)
  1003 = StopMove       (stop all movement)
  1004 = StandUp        (stand up from sitting/lying)
  1005 = StandDown      (sit down)
  1008 = Move           (velocity command: {"x": vx, "y": vy, "z": vyaw})

The Go2 Sport API treats each Move(1008) as a short-lived velocity setpoint
that decays quickly.  A 30 Hz re-publish timer ensures the last commanded
velocity is sent continuously to the robot, preventing the internal controller
from decelerating between sparse Nav2 cmd_vel messages (~10 Hz).

Startup sequence: StandUp(1004) → BalanceStand(1002) ensures the robot
is standing and ready before Nav2 sends velocity commands.

Must source ~/unitree_ros2/cyclonedds_ws/install/setup.bash before running.
"""

import json
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool, String


class CmdVelBridge(Node):

    # API command IDs (from go2_ros2_sdk robot_commands.py)
    API_BALANCE_STAND = 1002
    API_STOP_MOVE = 1003
    API_STAND_UP = 1004
    API_STAND_DOWN = 1005
    API_MOVE = 1008

    def __init__(self):
        super().__init__("cmd_vel_bridge")

        # Direct Nav2 command path. Human emergency stops are handled by
        # obstacle_wait_replan.py through /nav_emergency_stop.
        self.declare_parameter("input_topic", "/cmd_vel")
        self.declare_parameter("emergency_stop_topic", "/nav_emergency_stop")
        self.declare_parameter("min_command_linear_x", 0.20)
        # Go2 in-place rotation gait threshold is around 0.50 rad/s.
        # Empirically verified: manual `ros2 topic pub` with z=0.5 rotates
        # the dog, but z=0.3 does not. Below 0.5 the legs don't actually
        # initiate stepping during pure-rotation commands (x=0, y=0).
        # Same pattern as the linear gait floor (0.20 m/s) — small RPP
        # commands are lifted to a walkable value so Nav2's final-heading
        # rotation actually executes.
        self.declare_parameter("min_command_angular_z", 0.50)
        self.declare_parameter("linear_command_deadband", 0.03)
        self.declare_parameter("angular_command_deadband", 0.05)
        input_topic = self.get_parameter("input_topic").value
        emergency_stop_topic = self.get_parameter("emergency_stop_topic").value
        self.min_command_linear_x = self.get_parameter(
            "min_command_linear_x"
        ).value
        self.min_command_angular_z = self.get_parameter(
            "min_command_angular_z"
        ).value
        self.linear_command_deadband = self.get_parameter(
            "linear_command_deadband"
        ).value
        self.angular_command_deadband = self.get_parameter(
            "angular_command_deadband"
        ).value

        # Publisher to Go2 sport API
        self.sport_pub = self.create_publisher(
            String, "/api/sport/request", 10
        )

        self.emergency_stop_active = False

        # Subscribe directly to Nav2 velocity commands.
        self.cmd_vel_sub = self.create_subscription(
            Twist, input_topic, self.cmd_vel_callback, 10
        )
        self.get_logger().info(f"Subscribed to {input_topic}")

        self.emergency_stop_sub = self.create_subscription(
            Bool, emergency_stop_topic, self.emergency_stop_callback, 10
        )
        self.get_logger().info(f"Subscribed to {emergency_stop_topic}")

        # Cached latest velocity for re-publishing at high frequency
        self.latest_vx = 0.0
        self.latest_vy = 0.0
        self.latest_vyaw = 0.0

        # Safety: send stop if no cmd_vel received for 0.5s
        self.last_cmd_time = self.get_clock().now()
        self.is_moving = False
        self.safety_timer = self.create_timer(0.1, self.safety_check)

        # High-frequency re-publish timer (30 Hz)
        # The Go2 Sport API Move command is short-lived; the robot's internal
        # controller decelerates if commands stop arriving.  Re-sending the
        # last velocity at 30 Hz keeps the robot moving smoothly.
        self.republish_timer = self.create_timer(
            1.0 / 30.0, self._republish_velocity
        )

        # Startup: ensure robot is standing and ready for Nav2 commands
        # Delay slightly to allow publisher to connect
        self.startup_timer = self.create_timer(2.0, self._startup_sequence)

        self.get_logger().info("cmd_vel → Go2 Sport API bridge started.")

    def _startup_sequence(self):
        """Send StandUp + BalanceStand to prepare robot for navigation."""
        # Only run once
        self.startup_timer.cancel()

        self.get_logger().info("Sending StandUp(1004) command...")
        self._send_api_command(self.API_STAND_UP)

        # Small delay between commands (go2_ros2_sdk sends them sequentially)
        self.balance_timer = self.create_timer(1.0, self._balance_stand)

    def _balance_stand(self):
        self.balance_timer.cancel()
        self.get_logger().info("Sending BalanceStand(1002) command...")
        self._send_api_command(self.API_BALANCE_STAND)

        self.get_logger().info(
            "Robot ready for navigation. Listening for Nav2 velocity commands."
        )

    def _send_api_command(self, api_id, parameter=""):
        """Send a command to the Go2 Sport API."""
        self.sport_pub.publish(String(data=json.dumps({"api_id": api_id, "parameter": parameter})))

    def emergency_stop_callback(self, msg: Bool):
        """Hardware-level stop gate controlled by obstacle_wait_replan.py."""
        self.emergency_stop_active = bool(msg.data)
        if self.emergency_stop_active:
            self._force_stop()

    def _force_stop(self):
        """Clear cached motion and send StopMove if the robot may be moving."""
        had_velocity = (
            self.latest_vx != 0.0
            or self.latest_vy != 0.0
            or self.latest_vyaw != 0.0
        )
        self.latest_vx = 0.0
        self.latest_vy = 0.0
        self.latest_vyaw = 0.0
        if self.is_moving or had_velocity:
            self._send_api_command(self.API_STOP_MOVE)
        self.is_moving = False

    def cmd_vel_callback(self, msg: Twist):
        """Cache latest velocity from Nav2. Actual API calls happen in the
        30 Hz re-publish timer."""
        self.last_cmd_time = self.get_clock().now()

        if self.emergency_stop_active:
            self._force_stop()
            return

        # Round velocities to 2 decimal places (matches go2_ros2_sdk).
        # The Go2 Sport API often ignores tiny nonzero velocity commands,
        # so lift already-safe nonzero linear commands to a practical walking
        # floor. True zeros from Nav2 or emergency stop remain zeros.
        raw_vx = float(msg.linear.x)
        raw_vyaw = float(msg.angular.z)

        self.latest_vx = round(
            self._apply_min_command(
                raw_vx,
                self.min_command_linear_x,
                self.linear_command_deadband,
            ),
            2,
        )
        self.latest_vy = round(float(msg.linear.y), 2)

        # Do not lift normal steering commands while driving forward.
        # Raising every tiny angular.z to the Go2's in-place rotation floor
        # makes path following look jerky and can cause excessive heading
        # changes. Only apply the angular floor when Nav2 is asking for a
        # pure rotation with almost no forward motion.
        if abs(raw_vx) > self.linear_command_deadband:
            if abs(raw_vyaw) < self.angular_command_deadband:
                self.latest_vyaw = 0.0
            else:
                self.latest_vyaw = round(raw_vyaw, 2)
        else:
            self.latest_vyaw = round(
                self._apply_min_command(
                    raw_vyaw,
                    self.min_command_angular_z,
                    self.angular_command_deadband,
                ),
                2,
            )

        if (
            self.latest_vx != 0.0
            or self.latest_vy != 0.0
            or self.latest_vyaw != 0.0
        ):
            self.is_moving = True
            self._publish_current_move()

    def _republish_velocity(self):
        """Re-send the latest velocity to the Go2 at 30 Hz."""
        if self.emergency_stop_active:
            self._force_stop()
            return

        if not self.is_moving:
            return

        self._publish_current_move()

    def _publish_current_move(self):
        vx = self.latest_vx
        vy = self.latest_vy
        vyaw = self.latest_vyaw

        if vx == 0.0 and vy == 0.0 and vyaw == 0.0:
            return

        param = json.dumps({"x": vx, "y": vy, "z": vyaw})
        self._send_api_command(self.API_MOVE, param)

    def safety_check(self):
        """Stop robot if no cmd_vel received recently."""
        if self.emergency_stop_active:
            self._force_stop()
            return

        elapsed = (self.get_clock().now() - self.last_cmd_time).nanoseconds / 1e9

        # Check if we have non-zero velocity cached
        has_velocity = (
            self.latest_vx != 0.0
            or self.latest_vy != 0.0
            or self.latest_vyaw != 0.0
        )

        if has_velocity:
            if not self.is_moving:
                self.is_moving = True
        else:
            if self.is_moving:
                # Zero velocity received — send explicit stop
                self._send_api_command(self.API_STOP_MOVE)
                self.is_moving = False

        # Safety timeout: stop if no cmd_vel for >0.5s
        if elapsed > 0.5 and self.is_moving:
            self._send_api_command(self.API_STOP_MOVE)
            self.is_moving = False
            self.latest_vx = 0.0
            self.latest_vy = 0.0
            self.latest_vyaw = 0.0
            self.get_logger().debug("Safety stop: no cmd_vel for >0.5s")

    @staticmethod
    def _apply_min_command(value, minimum, deadband):
        if abs(value) < deadband:
            return 0.0
        if abs(value) < minimum:
            return minimum if value > 0.0 else -minimum
        return value


def main():
    rclpy.init()
    node = CmdVelBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        # Executor can race with rclpy.shutdown() during Ctrl+C and raise
        # RuntimeError from take_message; swallow it so we still clean up.
        pass
    finally:
        # Try to send a final StopMove BEFORE rclpy is fully torn down.
        # If the context is already invalid, just skip the publish.
        try:
            if rclpy.ok():
                node.get_logger().info("Shutting down: sending StopMove...")
                node._send_api_command(CmdVelBridge.API_STOP_MOVE)
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
