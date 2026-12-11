#!/usr/bin/env python3
# From my Go2 navigation code, unchanged (use_sim_time is set by launch/leader.launch.py).
import math
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster


class OdomToTF(Node):
    def __init__(self):
        super().__init__('odom_to_tf_bridge')
        self.br = TransformBroadcaster(self)

        self.subscription = self.create_subscription(
            Odometry,
            '/kiss/odometry',
            self.odom_callback,
            10
        )

        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)

        self.get_logger().info(
            'Publishing planar TF odom->base_link and /odom from /kiss/odometry'
        )

    def odom_callback(self, msg: Odometry):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        qx = msg.pose.pose.orientation.x
        qy = msg.pose.pose.orientation.y
        qz = msg.pose.pose.orientation.z
        qw = msg.pose.pose.orientation.w

        siny_cosp = 2.0 * (qw * qz + qx * qy)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        half_yaw = yaw * 0.5
        planar_qz = math.sin(half_yaw)
        planar_qw = math.cos(half_yaw)

        # TF: odom -> base_link
        t = TransformStamped()
        t.header.stamp = msg.header.stamp
        t.header.frame_id = 'odom'
        t.child_frame_id = 'base_link'
        t.transform.translation.x = x
        t.transform.translation.y = y
        t.transform.translation.z = 0.0
        t.transform.rotation.x = 0.0
        t.transform.rotation.y = 0.0
        t.transform.rotation.z = planar_qz
        t.transform.rotation.w = planar_qw
        self.br.sendTransform(t)

        # Corrected odometry topic for Nav2
        odom_msg = Odometry()
        odom_msg.header.stamp = msg.header.stamp
        odom_msg.header.frame_id = 'odom'
        odom_msg.child_frame_id = 'base_link'
        odom_msg.pose.pose.position.x = x
        odom_msg.pose.pose.position.y = y
        odom_msg.pose.pose.position.z = 0.0
        odom_msg.pose.pose.orientation.x = 0.0
        odom_msg.pose.pose.orientation.y = 0.0
        odom_msg.pose.pose.orientation.z = planar_qz
        odom_msg.pose.pose.orientation.w = planar_qw
        odom_msg.twist.twist.linear.x = msg.twist.twist.linear.x
        odom_msg.twist.twist.linear.y = msg.twist.twist.linear.y
        odom_msg.twist.twist.linear.z = 0.0
        odom_msg.twist.twist.angular.x = 0.0
        odom_msg.twist.twist.angular.y = 0.0
        odom_msg.twist.twist.angular.z = msg.twist.twist.angular.z
        odom_msg.pose.covariance = msg.pose.covariance
        odom_msg.twist.covariance = msg.twist.covariance
        self.odom_pub.publish(odom_msg)


def main(args=None):
    rclpy.init(args=args)
    node = OdomToTF()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
