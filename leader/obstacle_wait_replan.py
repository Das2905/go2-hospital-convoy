#!/usr/bin/env python3
# From my Go2 navigation code, unchanged (use_sim_time is set by launch/leader.launch.py).
"""
Human-triggered wait and replan node for Go2 Nav2 navigation.

The node listens to /yolo/human_in_path. When a person blocks the forward
path, it raises /nav_emergency_stop so cmd_vel_bridge.py stops the Go2
immediately, cancels active Nav2 goals, waits, and then either continues or
resends the original goal.

Resends use NavigateThroughPoses with an approach pose plus the final pose.
That matches approach_goal_wrapper.py, so the robot can arrive facing the RViz
goal arrow by driving the last segment instead of spinning at the goal.
"""

import math
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from action_msgs.srv import CancelGoal
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateThroughPoses
from nav_msgs.msg import Path
from std_msgs.msg import Bool, String


class ObstacleWaitReplan(Node):
    NAVIGATING = 0
    WAITING = 1
    REPLANNING = 2

    def __init__(self):
        super().__init__("obstacle_wait_replan")

        self.declare_parameter("wait_duration", 5.0)
        self.declare_parameter("check_rate", 10.0)
        self.declare_parameter("human_topic", "/yolo/human_in_path")
        self.declare_parameter("emergency_stop_topic", "/nav_emergency_stop")
        self.declare_parameter("goal_topic", "/rviz_goal_pose")
        self.declare_parameter("plan_topic", "/plan")
        self.declare_parameter("human_clear_grace_s", 1.0)
        self.declare_parameter("post_replan_stop_suppression_s", 3.0)
        # Kept equal to approach_goal_wrapper.py's approach_distance_m (1.0)
        # so a goal resent after a human-clear arrives with the same
        # heading-settling run-in as a normal goal.
        self.declare_parameter("approach_distance_m", 1.0)
        self.declare_parameter("min_approach_distance_m", 0.35)

        self.wait_duration = float(self.get_parameter("wait_duration").value)
        check_rate = float(self.get_parameter("check_rate").value)
        human_topic = self.get_parameter("human_topic").value
        emergency_stop_topic = self.get_parameter("emergency_stop_topic").value
        goal_topic = self.get_parameter("goal_topic").value
        plan_topic = self.get_parameter("plan_topic").value
        self.human_clear_grace_s = float(
            self.get_parameter("human_clear_grace_s").value
        )
        self.post_replan_stop_suppression_s = float(
            self.get_parameter("post_replan_stop_suppression_s").value
        )
        self.approach_distance_m = float(
            self.get_parameter("approach_distance_m").value
        )
        self.min_approach_distance_m = float(
            self.get_parameter("min_approach_distance_m").value
        )

        self.state = self.NAVIGATING
        self.wait_start_time = None
        self.current_goal = None
        self.goal_handle = None
        self.last_human_seen_time = 0.0
        self.human_detected_now = False
        self.stop_suppressed_until = 0.0

        self.nav_client = ActionClient(
            self, NavigateThroughPoses, "navigate_through_poses"
        )

        # Cancel both action servers. RViz's default Nav2 Goal can use
        # NavigateToPose, while approach_goal_wrapper.py uses
        # NavigateThroughPoses.
        self.navigate_to_pose_cancel_client = self.create_client(
            CancelGoal, "/navigate_to_pose/_action/cancel_goal"
        )
        self.navigate_through_poses_cancel_client = self.create_client(
            CancelGoal, "/navigate_through_poses/_action/cancel_goal"
        )

        self.human_sub = self.create_subscription(
            Bool, human_topic, self.human_callback, 10
        )
        self.stop_pub = self.create_publisher(Bool, emergency_stop_topic, 10)

        # Track the same RViz-only goal topic that approach_goal_wrapper.py
        # consumes. Do not use /goal_pose here because bt_navigator also
        # listens to it directly and would start a competing NavigateToPose.
        self.goal_sub = self.create_subscription(
            PoseStamped, goal_topic, self.goal_pose_callback, 10
        )
        # Fallback for action-only goals: track the final pose from /plan.
        self.plan_sub = self.create_subscription(
            Path, plan_topic, self.plan_callback, 10
        )

        self.guide_pub = self.create_publisher(String, "/guide/cmd", 10)
        self.timer = self.create_timer(1.0 / check_rate, self.state_machine_tick)

        self.get_logger().info(
            "HumanWaitReplan ready: "
            f"trigger={human_topic}, stop_topic={emergency_stop_topic}, "
            f"goal_topic={goal_topic}, "
            f"wait={self.wait_duration:.1f}s, "
            f"approach_distance={self.approach_distance_m:.2f}m"
        )

    def human_callback(self, msg: Bool):
        self.human_detected_now = bool(msg.data)
        if self.human_detected_now:
            self.last_human_seen_time = time.time()
            if (
                self.current_goal is not None
                and self.state == self.NAVIGATING
                and time.time() >= self.stop_suppressed_until
            ):
                self._enter_waiting()

    def _human_currently_blocking(self) -> bool:
        if self.human_detected_now:
            return True
        if self.last_human_seen_time == 0.0:
            return False
        return (time.time() - self.last_human_seen_time) < self.human_clear_grace_s

    def goal_pose_callback(self, msg: PoseStamped):
        self.current_goal = msg
        self.state = self.NAVIGATING
        self.get_logger().info("New RViz goal received for obstacle handling.")

    def plan_callback(self, msg: Path):
        if not msg.poses:
            return

        plan_goal = msg.poses[-1]
        if not plan_goal.header.frame_id:
            plan_goal.header.frame_id = msg.header.frame_id

        if self.current_goal is None:
            self.current_goal = plan_goal
            self.get_logger().info("Tracking active goal from /plan.")
            return

        if self.state == self.NAVIGATING and self._goal_changed(
            self.current_goal, plan_goal
        ):
            self.current_goal = plan_goal
            self.get_logger().info("Updated tracked goal from /plan.")

    def state_machine_tick(self):
        if self.current_goal is None:
            self.publish_emergency_stop(False)
            return

        blocking = self._human_currently_blocking()
        stop_allowed = time.time() >= self.stop_suppressed_until

        if self.state == self.NAVIGATING:
            if blocking and stop_allowed:
                self._enter_waiting()

        elif self.state == self.WAITING:
            self.publish_emergency_stop(True)
            elapsed = time.time() - self.wait_start_time

            if not blocking:
                self.get_logger().info(
                    "Human cleared during wait; resuming to original goal."
                )
                self.publish_emergency_stop(False)
                self.state = self.NAVIGATING
                self.resend_goal()
                self.publish_guide("continue")

            elif elapsed >= self.wait_duration:
                self.get_logger().warn(
                    f"Waited {self.wait_duration:.1f}s; human still blocking. "
                    "Replanning from current pose to original goal."
                )
                self.publish_emergency_stop(False)
                self.stop_suppressed_until = (
                    time.time() + self.post_replan_stop_suppression_s
                )
                self.state = self.REPLANNING
                self.resend_goal()
                self.publish_guide("replan")

        elif self.state == self.REPLANNING:
            self.state = self.NAVIGATING

    def _enter_waiting(self):
        if self.state != self.NAVIGATING:
            return
        self.get_logger().warn("YOLO human in path; stopping immediately.")
        self.state = self.WAITING
        self.wait_start_time = time.time()
        self.publish_emergency_stop(True)
        self.cancel_nav_goal()
        self.publish_guide("stop")

    def cancel_nav_goal(self):
        cancelled_any = False
        for name, client in (
            ("NavigateToPose", self.navigate_to_pose_cancel_client),
            ("NavigateThroughPoses", self.navigate_through_poses_cancel_client),
        ):
            if client.service_is_ready():
                self.get_logger().info(f"Cancelling {name} goal.")
                client.call_async(CancelGoal.Request())
                cancelled_any = True

        if not cancelled_any and self.goal_handle is not None:
            self.get_logger().warn(
                "Cancel services not ready; falling back to stored goal handle."
            )
            self.goal_handle.cancel_goal_async()

        self.goal_handle = None

    def resend_goal(self):
        if self.current_goal is None:
            return

        if not self.nav_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().error("NavigateThroughPoses action server unavailable.")
            return

        approach, final = self._make_approach_goal(self.current_goal)
        goal_msg = NavigateThroughPoses.Goal()
        goal_msg.poses = [approach, final]

        yaw = self._yaw_from_quaternion(final.pose.orientation)
        self.get_logger().info(
            "Resending approach-shaped goal: "
            f"approach=({approach.pose.position.x:.2f}, "
            f"{approach.pose.position.y:.2f}), "
            f"final=({final.pose.position.x:.2f}, "
            f"{final.pose.position.y:.2f}, yaw={math.degrees(yaw):.1f} deg)"
        )
        future = self.nav_client.send_goal_async(goal_msg)
        future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        self.goal_handle = future.result()
        if not self.goal_handle.accepted:
            self.get_logger().warn("Nav2 rejected the replanned goal.")
            self.goal_handle = None

    def publish_guide(self, command: str):
        msg = String()
        msg.data = command
        self.guide_pub.publish(msg)
        self.get_logger().info(f"Guide command: {command}")

    def publish_emergency_stop(self, active: bool):
        msg = Bool()
        msg.data = active
        self.stop_pub.publish(msg)

    def _make_approach_goal(self, final_goal: PoseStamped):
        final = PoseStamped()
        final.header.frame_id = final_goal.header.frame_id or "map"
        final.header.stamp = self.get_clock().now().to_msg()
        final.pose = final_goal.pose

        yaw = self._yaw_from_quaternion(final.pose.orientation)
        approach_distance = max(
            self.min_approach_distance_m, self.approach_distance_m
        )

        approach = PoseStamped()
        approach.header.frame_id = final.header.frame_id
        approach.header.stamp = final.header.stamp
        approach.pose.position.x = (
            final.pose.position.x - approach_distance * math.cos(yaw)
        )
        approach.pose.position.y = (
            final.pose.position.y - approach_distance * math.sin(yaw)
        )
        approach.pose.position.z = final.pose.position.z
        approach.pose.orientation = final.pose.orientation
        return approach, final

    @staticmethod
    def _yaw_from_quaternion(q):
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    @staticmethod
    def _goal_changed(old_goal: PoseStamped, new_goal: PoseStamped) -> bool:
        if old_goal.header.frame_id != new_goal.header.frame_id:
            return True
        dx = old_goal.pose.position.x - new_goal.pose.position.x
        dy = old_goal.pose.position.y - new_goal.pose.position.y
        return (dx * dx + dy * dy) > (0.05 * 0.05)


def main():
    rclpy.init()
    node = ObstacleWaitReplan()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
