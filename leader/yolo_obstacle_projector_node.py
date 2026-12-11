#!/usr/bin/env python3
# From my Go2 navigation code (yolo_obstacle_projector_node.py). Only change for the simulation: a model path
# ending in .onnx loads leader/yolo_onnx.py (the same YOLOv8n weights on OpenCV DNN) instead of Ultralytics.
"""
Project YOLOv8 + aligned-depth detections into lightweight Nav2 obstacles.

This project does not currently publish a separate YOLO detection message
topic. To keep the pipeline simple, this node runs YOLOv8 directly on the
D435i RGB image, samples the aligned depth image inside each bounding box,
projects the detection into base_link, and publishes small artificial
PointCloud2 boundaries for Nav2.

Inputs:
  /d435i/camera/color/image_raw
  /d435i/camera/aligned_depth_to_color/image_raw
  /d435i/camera/aligned_depth_to_color/camera_info

Outputs:
  /yolo/furniture_obstacles  PointCloud2 in base_link
  /yolo/human_obstacles      PointCloud2 in base_link
  /yolo/human_in_path        Bool
"""

import math
import struct
from threading import Lock

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import Bool

import tf2_ros


# Classes that share table-like geometry: a flat horizontal surface
# supported by legs.  COCO YOLO has no "desk" class; office desks are
# almost always classified as one of these labels, so we treat them all
# uniformly (table-sized disk + three lower-support points).
TABLE_LIKE_CLASSES = ("table", "desk", "tv", "monitor", "laptop")


class YoloObstacleProjector(Node):
    def __init__(self):
        super().__init__("yolo_obstacle_projector_node")

        self.declare_parameter("model_path", "models/yolov8n.onnx")
        self.declare_parameter("confidence_threshold", 0.30)
        self.declare_parameter("inference_rate_hz", 8.0)
        self.declare_parameter("inference_image_size", 416)
        self.declare_parameter("rgb_topic", "/d435i/camera/color/image_raw")
        self.declare_parameter(
            "depth_topic", "/d435i/camera/aligned_depth_to_color/image_raw"
        )
        self.declare_parameter(
            "camera_info_topic",
            "/d435i/camera/aligned_depth_to_color/camera_info",
        )
        self.declare_parameter("publish_frame", "base_link")
        self.declare_parameter("furniture_obstacles_topic", "/yolo/furniture_obstacles")
        self.declare_parameter("human_obstacles_topic", "/yolo/human_obstacles")
        self.declare_parameter("human_in_path_topic", "/yolo/human_in_path")

        self.declare_parameter("detection_range_m", 3.00)
        self.declare_parameter("min_valid_depth_m", 0.15)
        self.declare_parameter("max_valid_depth_m", 3.00)
        self.declare_parameter("human_corridor_width_m", 0.45)

        # Furniture boundaries are intentionally modest and already include
        # their own compact safety size. Nav2 inflates this YOLO layer, so keep
        # furniture radii small enough that valid narrow passages stay open.
        # Bumped 2 cm beyond the bare physical radius (chair 0.225, table 0.27)
        # to compensate for the reduced footprint_padding in nav2_params.yaml
        # (0.06 -> 0.04).  Net hard-exclusion zone around obstacles is
        # unchanged from the previous patch.  Do not reduce further: 0.20 m
        # for chair and 0.24 m for table are the hard collision floor.
        self.declare_parameter("human_radius_m", 0.35)
        self.declare_parameter("chair_radius_m", 0.24)
        self.declare_parameter("table_radius_m", 0.28)
        self.declare_parameter("leg_radius_m", 0.16)
        self.declare_parameter("default_obstacle_radius_m", 0.20)
        self.declare_parameter("boundary_point_spacing_m", 0.04)

        self.declare_parameter(
            "furniture_classes",
            [
                "chair",
                "table",
                "dining_table",
                "desk",
                "tv",
                "monitor",
                "laptop",
                "chair_leg",
                "table_leg",
            ],
        )
        self.declare_parameter("human_classes", ["person", "human"])

        model_path = self.get_parameter("model_path").value
        self.confidence_threshold = float(
            self.get_parameter("confidence_threshold").value
        )
        rate_hz = float(self.get_parameter("inference_rate_hz").value)
        self.inference_image_size = int(
            self.get_parameter("inference_image_size").value
        )
        self.publish_frame = self.get_parameter("publish_frame").value
        self.detection_range_m = float(self.get_parameter("detection_range_m").value)
        self.min_valid_depth_m = float(self.get_parameter("min_valid_depth_m").value)
        self.max_valid_depth_m = float(self.get_parameter("max_valid_depth_m").value)
        self.human_corridor_width_m = float(
            self.get_parameter("human_corridor_width_m").value
        )
        self.human_radius_m = float(self.get_parameter("human_radius_m").value)
        self.chair_radius_m = float(self.get_parameter("chair_radius_m").value)
        self.table_radius_m = float(self.get_parameter("table_radius_m").value)
        self.leg_radius_m = float(self.get_parameter("leg_radius_m").value)
        self.default_obstacle_radius_m = float(
            self.get_parameter("default_obstacle_radius_m").value
        )
        self.boundary_point_spacing_m = float(
            self.get_parameter("boundary_point_spacing_m").value
        )
        self.furniture_classes = {
            self._normalize_name(name)
            for name in self.get_parameter("furniture_classes").value
        }
        self.human_classes = {
            self._normalize_name(name)
            for name in self.get_parameter("human_classes").value
        }

        try:
            if model_path.endswith(".onnx"):         # simulation: same weights on OpenCV DNN (leader/yolo_onnx.py)
                from yolo_onnx import YOLO
            else:
                from ultralytics import YOLO
        except ImportError:
            self.get_logger().error(
                "ultralytics is not installed: pip3 install ultralytics (or use an .onnx model)"
            )
            raise

        self.get_logger().info(f"Loading YOLO model: {model_path}")
        self.model = YOLO(model_path)
        self.class_lookup = self._build_class_lookup()
        self.get_logger().info(f"YOLO target classes: {self.class_lookup}")

        self.bridge = CvBridge()
        self.lock = Lock()
        self.latest_rgb = None
        self.latest_depth = None
        self.camera_k = None
        self.depth_frame = None
        self.last_human_in_path = False

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )
        self.create_subscription(
            Image,
            self.get_parameter("rgb_topic").value,
            self._rgb_callback,
            sensor_qos,
        )
        self.create_subscription(
            Image,
            self.get_parameter("depth_topic").value,
            self._depth_callback,
            sensor_qos,
        )
        self.create_subscription(
            CameraInfo,
            self.get_parameter("camera_info_topic").value,
            self._camera_info_callback,
            sensor_qos,
        )

        self.furniture_pub = self.create_publisher(
            PointCloud2, self.get_parameter("furniture_obstacles_topic").value, 5
        )
        self.human_pub = self.create_publisher(
            PointCloud2, self.get_parameter("human_obstacles_topic").value, 5
        )
        self.human_in_path_pub = self.create_publisher(
            Bool, self.get_parameter("human_in_path_topic").value, 10
        )
        # Annotated RGB with YOLO boxes, class label, and confidence.  Subscribe
        # in rqt_image_view or add an RViz "Image" display on /yolo/debug_image
        # to see exactly what the model is detecting.
        self.debug_image_pub = self.create_publisher(Image, "/yolo/debug_image", 1)

        self.timer = self.create_timer(1.0 / max(rate_hz, 0.1), self._tick)

    @staticmethod
    def _normalize_name(name):
        return str(name).strip().lower().replace(" ", "_").replace("-", "_")

    def _build_class_lookup(self):
        names = getattr(self.model, "names", {})
        items = names.items() if isinstance(names, dict) else enumerate(names)
        lookup = {}
        for class_id, raw_name in items:
            name = self._normalize_name(raw_name)
            if name == "dining_table":
                name = "table"
            if name in self.furniture_classes or name in self.human_classes:
                lookup[int(class_id)] = name
        if not lookup:
            self.get_logger().warn(
                "No matching YOLO classes found. Default yolov8n.pt supports "
                "person, chair, and dining table; leg classes need a custom model."
            )
        if "chair_leg" not in lookup.values() or "table_leg" not in lookup.values():
            self.get_logger().warn(
                "This model does not expose chair_leg/table_leg classes. "
                "Use a custom trained model for true leg detection."
            )
        return lookup

    def _rgb_callback(self, msg):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().warn(f"RGB conversion failed: {exc}")
            return
        with self.lock:
            self.latest_rgb = image

    def _depth_callback(self, msg):
        try:
            depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        except Exception as exc:
            self.get_logger().warn(f"Depth conversion failed: {exc}")
            return
        with self.lock:
            self.latest_depth = depth
            self.depth_frame = msg.header.frame_id
            # Keep the acquisition time so the obstacle cloud is stamped with
            # WHEN the depth was observed, not when it is published.  This lets
            # the costmap transform the points using the robot pose at capture
            # time, removing the forward "smear" of camera marks while moving.
            self.depth_stamp = msg.header.stamp

    def _camera_info_callback(self, msg):
        with self.lock:
            self.camera_k = msg.k

    def _tick(self):
        with self.lock:
            rgb = None if self.latest_rgb is None else self.latest_rgb.copy()
            depth = None if self.latest_depth is None else self.latest_depth.copy()
            camera_k = self.camera_k
            depth_frame = self.depth_frame

        if rgb is None or depth is None or camera_k is None or depth_frame is None:
            return

        try:
            detections = self.model.predict(
                rgb,
                conf=self.confidence_threshold,
                verbose=False,
                imgsz=self.inference_image_size,
            )
        except Exception as exc:
            self.get_logger().error(f"YOLO inference failed: {exc}")
            return

        try:
            transform = self.tf_buffer.lookup_transform(
                self.publish_frame,
                depth_frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.2),
            )
        except Exception as exc:
            self.get_logger().warn(f"Missing TF {self.publish_frame} <- {depth_frame}: {exc}")
            return

        furniture_points = []
        human_points = []
        human_in_path = False
        total_detections = 0
        valid_obstacles = 0
        ignored_invalid_depth = 0
        ignored_range = 0
        ignored_class = 0
        ignored_class_names = set()
        # Per-detection diagnostics so a "valid=0" cycle is debuggable.
        # rejection_summaries lists detections that produced ZERO points.
        # recovery_summaries lists detections whose center depth failed but
        # were rescued by the bbox-region fallback projections.
        rejection_summaries = []
        recovery_summaries = []

        # Annotated canvas for /yolo/debug_image: green = class accepted by the
        # filter, orange = class ignored.  Built only when at least one node is
        # subscribed so the visualisation has zero cost when nobody is looking.
        annotated = (
            rgb.copy()
            if self.debug_image_pub.get_subscription_count() > 0
            else None
        )

        fx, fy = camera_k[0], camera_k[4]
        cx, cy = camera_k[2], camera_k[5]

        for result in detections:
            if result.boxes is None:
                continue
            total_detections += len(result.boxes)
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                raw_name = getattr(self.model, "names", {}).get(class_id, str(class_id))
                xyxy = box.xyxy[0].cpu().numpy()

                if annotated is not None:
                    x1b, y1b, x2b, y2b = [int(v) for v in xyxy]
                    accepted = class_id in self.class_lookup
                    color = (0, 255, 0) if accepted else (0, 165, 255)  # BGR
                    cv2.rectangle(annotated, (x1b, y1b), (x2b, y2b), color, 2)
                    label = f"{raw_name} {conf:.2f}"
                    cv2.putText(
                        annotated,
                        label,
                        (x1b, max(12, y1b - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        1,
                        cv2.LINE_AA,
                    )

                if class_id not in self.class_lookup:
                    ignored_class += 1
                    ignored_class_names.add(self._normalize_name(raw_name))
                    continue

                class_name = self.class_lookup[class_id]

                # Step 1: try to project the bbox-center as the "main disk"
                # representative point.  If the center has no valid depth OR
                # the center projects out of range, we skip the main disk but
                # KEEP TRYING the bbox-region fallbacks below.  This rescues
                # detections where (a) the center pixel hits a reflective
                # surface like a monitor screen, or (b) most of the chair is
                # in range but the bbox center happens to project just past
                # detection_range_m.
                depth_sample = self._sample_detection_depth(depth, xyxy)
                main_disk_points = []
                main_disk_reason = None
                x_base = y_base = z_base = None
                depth_m = None

                if depth_sample is None:
                    main_disk_reason = "no_valid_center_depth"
                else:
                    u, v, depth_m = depth_sample
                    x_cam = (u - cx) * depth_m / fx
                    y_cam = (v - cy) * depth_m / fy
                    z_cam = depth_m
                    x_base, y_base, z_base = self._transform_point(
                        (x_cam, y_cam, z_cam), transform
                    )
                    distance_xy = math.hypot(x_base, y_base)
                    if x_base <= 0.0:
                        main_disk_reason = f"behind_robot(x={x_base:.2f})"
                    elif distance_xy > self.detection_range_m:
                        main_disk_reason = (
                            f"out_of_range({distance_xy:.2f}m > "
                            f"{self.detection_range_m:.2f}m)"
                        )
                    else:
                        radius = self._radius_for_class(class_name)
                        main_disk_points = self._make_boundary_points(
                            x_base, y_base, z_base, radius
                        )

                # Step 2: always run the bbox-region fallbacks.  Each samples
                # its own pixels and applies per-point range checks, so they
                # can recover detections whose center sample failed but whose
                # bbox interior still has valid in-range pixels.  fallback
                # depth defaults to max_valid_depth_m when the center failed.
                fallback_depth_m = (
                    depth_m if depth_m is not None else self.max_valid_depth_m
                )
                fallback_points = []
                fallback_points.extend(
                    self._make_bbox_region_points(
                        depth,
                        xyxy,
                        class_name,
                        fallback_depth_m,
                        transform,
                        fx,
                        fy,
                        cx,
                        cy,
                    )
                )
                fallback_points.extend(
                    self._make_bottom_edge_points(
                        depth,
                        xyxy,
                        class_name,
                        fallback_depth_m,
                        transform,
                        fx,
                        fy,
                        cx,
                        cy,
                    )
                )
                if class_name not in self.human_classes:
                    fallback_points.extend(
                        self._make_lower_support_points(
                            depth,
                            xyxy,
                            class_name,
                            fallback_depth_m,
                            transform,
                            fx,
                            fy,
                            cx,
                            cy,
                        )
                    )

                points = main_disk_points + fallback_points

                if not points:
                    # Detection produced zero usable points after all attempts.
                    final_reason = main_disk_reason or "all_fallbacks_empty"
                    if "depth" in final_reason:
                        ignored_invalid_depth += 1
                    else:
                        ignored_range += 1
                    rejection_summaries.append(
                        f"{class_name}({conf:.2f}, {final_reason})"
                    )
                    continue

                # At least one projection method produced points.
                if main_disk_reason is not None:
                    # Main disk failed but a fallback rescued the detection.
                    recovery_summaries.append(
                        f"{class_name}({conf:.2f}, main_failed: {main_disk_reason}, "
                        f"fallback_points={len(fallback_points)})"
                    )

                valid_obstacles += 1

                if class_name in self.human_classes:
                    human_points.extend(points)
                    # Use the average XY of all human points so we still
                    # detect humans in path even when the bbox-center depth
                    # failed.  Previously this check relied on x_base which
                    # could be None if main disk was skipped.
                    avg_x = sum(p[0] for p in points) / len(points)
                    avg_y = sum(p[1] for p in points) / len(points)
                    if (
                        0.0 <= avg_x <= self.detection_range_m
                        and abs(avg_y) <= self.human_corridor_width_m
                    ):
                        human_in_path = True
                else:
                    furniture_points.extend(points)

        if annotated is not None:
            img_msg = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
            img_msg.header.stamp = self.get_clock().now().to_msg()
            img_msg.header.frame_id = depth_frame
            self.debug_image_pub.publish(img_msg)

        self._publish_cloud(self.furniture_pub, furniture_points)
        self._publish_cloud(self.human_pub, human_points)
        self.human_in_path_pub.publish(Bool(data=human_in_path))

        if human_in_path != self.last_human_in_path:
            self.get_logger().warn(f"/yolo/human_in_path -> {human_in_path}")
            self.last_human_in_path = human_in_path

        ignored_class_labels = (
            ",".join(sorted(ignored_class_names)) if ignored_class_names else "none"
        )
        summary = (
            "YOLO projector: "
            f"detections={total_detections}, valid={valid_obstacles}, "
            f"furniture_points={len(furniture_points)}, human_points={len(human_points)}, "
            f"ignored_depth={ignored_invalid_depth}, ignored_range={ignored_range}, "
            f"ignored_class={ignored_class}, ignored_class_labels={ignored_class_labels}"
        )
        # Append per-detection diagnostics when something interesting happened
        # this cycle.  Lets you tell which specific chair/table was rejected
        # and why, instead of only seeing the aggregated count.
        if rejection_summaries:
            summary += " | rejected: " + "; ".join(rejection_summaries)
        if recovery_summaries:
            summary += " | recovered: " + "; ".join(recovery_summaries)
        self.get_logger().info(summary)

    def _sample_detection_depth(self, depth, xyxy):
        h, w = depth.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w - 1, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))
        if x2 <= x1 or y2 <= y1:
            return None

        # Use the lower-middle part of the box, which is usually closer to
        # chair/table legs and human feet than the box center.
        box_w = x2 - x1
        box_h = y2 - y1
        rx1 = int(x1 + 0.35 * box_w)
        rx2 = int(x1 + 0.65 * box_w)
        ry1 = int(y1 + 0.55 * box_h)
        ry2 = int(y1 + 0.85 * box_h)

        patch = depth[ry1:ry2, rx1:rx2]
        if patch.size == 0:
            return None

        if depth.dtype == np.uint16:
            values = patch[patch > 0].astype(np.float32) * 0.001
        else:
            values = patch[np.isfinite(patch) & (patch > 0)].astype(np.float32)

        values = values[
            (values >= self.min_valid_depth_m)
            & (values <= self.max_valid_depth_m)
        ]
        if values.size == 0:
            return None

        u = int((rx1 + rx2) * 0.5)
        v = int((ry1 + ry2) * 0.5)
        return u, v, float(np.median(values))

    def _sample_depth_near(self, depth, u, v, fallback_depth_m):
        value = self._sample_valid_depth_near(depth, u, v)
        if value is None:
            return fallback_depth_m
        return value

    def _sample_valid_depth_near(self, depth, u, v):
        h, w = depth.shape[:2]
        u = max(0, min(w - 1, int(u)))
        v = max(0, min(h - 1, int(v)))
        r = 4
        x1 = max(0, u - r)
        x2 = min(w, u + r + 1)
        y1 = max(0, v - r)
        y2 = min(h, v + r + 1)
        patch = depth[y1:y2, x1:x2]
        if patch.size == 0:
            return None

        if depth.dtype == np.uint16:
            values = patch[patch > 0].astype(np.float32) * 0.001
        else:
            values = patch[np.isfinite(patch) & (patch > 0)].astype(np.float32)

        values = values[
            (values >= self.min_valid_depth_m)
            & (values <= self.max_valid_depth_m)
        ]
        if values.size == 0:
            return None
        return float(np.median(values))

    def _make_lower_support_points(
        self, depth, xyxy, class_name, fallback_depth_m, transform, fx, fy, cx, cy
    ):
        """Add compact floor-level support disks for furniture legs.

        COCO YOLO usually detects the whole chair/table, not individual legs.
        These points project the lower part of the box so Nav2 also avoids the
        likely leg contact area without turning the entire object into a huge
        obstacle blob.
        """
        if class_name == "chair":
            x_fractions = (0.25, 0.75)
        elif class_name in TABLE_LIKE_CLASSES:
            # Table-like detections include actual tables and the COCO
            # classes that office desks are typically misclassified as
            # (tv, monitor, laptop, dining_table renamed to table).
            x_fractions = (0.18, 0.50, 0.82)
        else:
            return []

        h, w = depth.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w - 1, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))
        if x2 <= x1 or y2 <= y1:
            return []

        box_w = x2 - x1
        box_h = y2 - y1
        # Sample near the very bottom of the bounding box (was 0.82).
        # Closer to the actual leg-to-floor contact, with a 2-pixel safety
        # margin so we never run off the image edge.
        v = int(y1 + 0.92 * box_h)
        v = min(v, y2 - 2)

        support_points = []
        for fraction in x_fractions:
            u = int(x1 + fraction * box_w)
            depth_m = self._sample_depth_near(depth, u, v, fallback_depth_m)
            x_cam = (u - cx) * depth_m / fx
            y_cam = (v - cy) * depth_m / fy
            z_cam = depth_m
            x_base, y_base, z_base = self._transform_point(
                (x_cam, y_cam, z_cam), transform
            )
            distance_xy = math.hypot(x_base, y_base)
            if x_base <= 0.0 or distance_xy > self.detection_range_m:
                continue
            support_points.extend(
                self._make_boundary_points(x_base, y_base, z_base, self.leg_radius_m)
            )
        return support_points

    def _make_bbox_region_points(
        self, depth, xyxy, class_name, fallback_depth_m, transform, fx, fy, cx, cy
    ):
        """Sample the full YOLO bounding box as a compact obstacle region.

        Nav2's ObstacleLayer consumes points, not YOLO boxes or polygons.  To
        make the full detection footprint visible to the costmap, sample a
        small grid over the box and publish compact disks at valid projected
        depth locations.  This keeps the obstacle region complete without
        creating a huge inflated blob in narrow indoor passages.
        """
        h, w = depth.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w - 1, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))
        if x2 <= x1 or y2 <= y1:
            return []

        box_w = x2 - x1
        box_h = y2 - y1
        if class_name in self.human_classes:
            y_start = int(y1 + 0.25 * box_h)
            sample_radius = min(self.human_radius_m, 0.16)
        elif class_name == "chair":
            y_start = int(y1 + 0.35 * box_h)
            sample_radius = min(self.leg_radius_m, 0.08)
        elif class_name in TABLE_LIKE_CLASSES:
            y_start = int(y1 + 0.35 * box_h)
            sample_radius = min(self.leg_radius_m, 0.08)
        else:
            return []

        y_end = min(int(y1 + 0.95 * box_h), y2 - 2)
        if y_end <= y_start:
            return []

        # Sample real depth pixels inside the YOLO box. Furniture gets a
        # sparser grid than humans so chair/table detections do not merge into
        # one large blocked blob when there is a real passable gap nearby.
        if class_name in self.human_classes:
            stride = max(8, min(14, int(max(8, min(box_w, box_h) / 5.0))))
        else:
            stride = max(16, min(24, int(max(16, min(box_w, box_h) / 3.0))))
        candidates = []
        for v in range(y_start, y_end + 1, stride):
            for u in range(x1 + 2, x2 - 1, stride):
                depth_m = self._sample_valid_depth_near(depth, u, v)
                if depth_m is not None:
                    candidates.append((u, v, depth_m))

        if not candidates:
            return []

        depth_values = np.array([item[2] for item in candidates], dtype=np.float32)
        foreground_depth = float(np.percentile(depth_values, 30))
        if class_name in self.human_classes:
            max_depth = min(self.max_valid_depth_m, foreground_depth + 0.35)
        else:
            max_depth = min(self.max_valid_depth_m, foreground_depth + 0.25)
        min_depth = max(self.min_valid_depth_m, foreground_depth - 0.20)

        region_points = []
        for u, v, depth_m in candidates:
            if depth_m < min_depth or depth_m > max_depth:
                continue
            x_cam = (u - cx) * depth_m / fx
            y_cam = (v - cy) * depth_m / fy
            z_cam = depth_m
            x_base, y_base, z_base = self._transform_point(
                (x_cam, y_cam, z_cam), transform
            )
            distance_xy = math.hypot(x_base, y_base)
            if x_base <= 0.0 or distance_xy > self.detection_range_m:
                continue
            region_points.extend(
                self._make_boundary_points(x_base, y_base, z_base, sample_radius)
            )
        return region_points

    def _make_bottom_edge_points(
        self, depth, xyxy, class_name, fallback_depth_m, transform, fx, fy, cx, cy
    ):
        """Create a denser floor-level obstacle band from the YOLO box bottom.

        The main detection point is only a single depth sample. This band uses
        several samples along the lower bounding-box edge so chairs, tables,
        and people are represented as a wider costmap obstacle instead of only
        a center disk.
        """
        if class_name in self.human_classes:
            x_fractions = (0.35, 0.50, 0.65)
            band_radius = min(self.human_radius_m, 0.22)
        elif class_name == "chair":
            x_fractions = (0.20, 0.40, 0.60, 0.80)
            band_radius = self.leg_radius_m
        elif class_name in TABLE_LIKE_CLASSES:
            x_fractions = (0.15, 0.35, 0.65, 0.85)
            band_radius = self.leg_radius_m
        else:
            return []

        h, w = depth.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w - 1, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))
        if x2 <= x1 or y2 <= y1:
            return []

        box_w = x2 - x1
        box_h = y2 - y1
        v = int(y1 + 0.94 * box_h)
        v = min(v, y2 - 2)

        edge_points = []
        for fraction in x_fractions:
            u = int(x1 + fraction * box_w)
            depth_m = self._sample_depth_near(depth, u, v, fallback_depth_m)
            x_cam = (u - cx) * depth_m / fx
            y_cam = (v - cy) * depth_m / fy
            z_cam = depth_m
            x_base, y_base, z_base = self._transform_point(
                (x_cam, y_cam, z_cam), transform
            )
            distance_xy = math.hypot(x_base, y_base)
            if x_base <= 0.0 or distance_xy > self.detection_range_m:
                continue
            edge_points.extend(
                self._make_boundary_points(x_base, y_base, z_base, band_radius)
            )
        return edge_points

    def _radius_for_class(self, class_name):
        if class_name in self.human_classes:
            return self.human_radius_m
        if class_name == "chair":
            return self.chair_radius_m
        if class_name in TABLE_LIKE_CLASSES:
            # Office desks are typically misclassified by COCO YOLO as
            # tv, monitor, or laptop; group them with table so they all
            # receive a proper table-sized disk and leg supports.
            return self.table_radius_m
        if class_name in ("chair_leg", "table_leg"):
            return self.leg_radius_m
        return self.default_obstacle_radius_m

    def _make_boundary_points(self, x, y, z, radius):
        """Publish a small filled disk so the post-inflation YOLO layer
        remains controlled without leaving large gaps between sparse points."""
        points = []
        z_out = max(z, 0.05)
        spacing = max(0.04, self.boundary_point_spacing_m)
        steps = int(math.ceil(radius / spacing))
        for ix in range(-steps, steps + 1):
            px = ix * spacing
            for iy in range(-steps, steps + 1):
                py = iy * spacing
                if math.hypot(px, py) <= radius:
                    points.append((x + px, y + py, z_out))
        if not points:
            points.append((x, y, z_out))
        return points

    @staticmethod
    def _transform_point(point, transform):
        t = transform.transform.translation
        q = transform.transform.rotation
        px, py, pz = point
        x, y, z, w = q.x, q.y, q.z, q.w
        rot = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        result = rot @ np.array([px, py, pz]) + np.array([t.x, t.y, t.z])
        return float(result[0]), float(result[1]), float(result[2])

    def _publish_cloud(self, publisher, points):
        msg = PointCloud2()
        # Stamp with the source depth-image time when available (falls back to
        # now() before the first depth frame arrives).
        depth_stamp = getattr(self, "depth_stamp", None)
        msg.header.stamp = (
            depth_stamp if depth_stamp is not None
            else self.get_clock().now().to_msg()
        )
        msg.header.frame_id = self.publish_frame
        msg.height = 1
        msg.width = len(points)
        msg.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 12
        msg.row_step = msg.point_step * msg.width
        msg.is_dense = True
        msg.data = b"".join(struct.pack("fff", *point) for point in points)
        publisher.publish(msg)


def main():
    rclpy.init()
    node = YoloObstacleProjector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
