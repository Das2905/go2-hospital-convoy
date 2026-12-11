#!/usr/bin/env python3
# From my Go2 navigation code, unchanged (use_sim_time is set by launch/leader.launch.py).
"""
Convert a final RViz goal pose into an approach-shaped Nav2 goal.

The Go2 should not rotate in place at the destination, but it should arrive
facing the RViz goal arrow. This node receives a PoseStamped goal, creates an
approach pose behind that goal along the opposite direction of the requested
yaw, then sends Nav2 a NavigateThroughPoses action:

    approach pose -> final pose

With PositionGoalChecker and rotate_to_heading disabled, Nav2 stops by final
position only. The final heading is produced naturally by driving along the
last segment instead of spinning after arrival.
"""

import math

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateThroughPoses


class ApproachGoalWrapper(Node):
    def __init__(self):
        super().__init__("approach_goal_wrapper")

        # Do not use /goal_pose here: bt_navigator subscribes to /goal_pose
        # directly, which would start a competing NavigateToPose goal.
        self.declare_parameter("input_topic", "/rviz_goal_pose")
        # Length of the straight final run-in placed behind the goal along
        # the goal heading.  1.0 m (was 0.60) gives the Go2 a longer
        # straight segment to settle its heading onto the goal arrow before
        # it reaches the goal point, so it arrives less tilted.  The goal
        # must have ~1 m of navigable space on its approach side.
        self.declare_parameter("approach_distance_m", 1.0)
        self.declare_parameter("min_approach_distance_m", 0.35)
        self.declare_parameter("nav_action_name", "navigate_through_poses")

        self.input_topic = self.get_parameter("input_topic").value
        self.approach_distance_m = float(
            self.get_parameter("approach_distance_m").value
        )
        self.min_approach_distance_m = float(
            self.get_parameter("min_approach_distance_m").value
        )
        nav_action_name = self.get_parameter("nav_action_name").value

        self.nav_client = ActionClient(
            self, NavigateThroughPoses, nav_action_name
        )
        self.goal_sub = self.create_subscription(
            PoseStamped, self.input_topic, self.goal_callback, 10
        )

        self.get_logger().info(
            "Approach goal wrapper ready: "
            f"input={self.input_topic}, action={nav_action_name}, "
            f"approach_distance={self.approach_distance_m:.2f} m"
        )

    def goal_callback(self, final_goal: PoseStamped):
        if not final_goal.header.frame_id:
            final_goal.header.frame_id = "map"

        yaw = self._yaw_from_quaternion(final_goal.pose.orientation)
        approach_distance = max(
            self.min_approach_distance_m, self.approach_distance_m
        )

        approach = PoseStamped()
        approach.header.frame_id = final_goal.header.frame_id
        approach.header.stamp = self.get_clock().now().to_msg()
        approach.pose.position.x = (
            final_goal.pose.position.x - approach_distance * math.cos(yaw)
        )
        approach.pose.position.y = (
            final_goal.pose.position.y - approach_distance * math.sin(yaw)
        )
        approach.pose.position.z = final_goal.pose.position.z
        approach.pose.orientation = final_goal.pose.orientation

        final = PoseStamped()
        final.header.frame_id = final_goal.header.frame_id
        final.header.stamp = approach.header.stamp
        final.pose = final_goal.pose

        if not self.nav_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().error("NavigateThroughPoses action not available")
            return

        goal_msg = NavigateThroughPoses.Goal()
        goal_msg.poses = [approach, final]

        self.get_logger().info(
            "Sending approach-shaped goal: "
            f"approach=({approach.pose.position.x:.2f}, "
            f"{approach.pose.position.y:.2f}), "
            f"final=({final.pose.position.x:.2f}, "
            f"{final.pose.position.y:.2f}, yaw={math.degrees(yaw):.1f} deg)"
        )
        self.nav_client.send_goal_async(goal_msg)

    @staticmethod
    def _yaw_from_quaternion(q):
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)


def main(args=None):
    rclpy.init(args=args)
    node = ApproachGoalWrapper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
