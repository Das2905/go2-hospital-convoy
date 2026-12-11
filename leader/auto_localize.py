#!/usr/bin/env python3
# From my Go2 navigation code (auto_localize.py). Only change for the simulation: Sport API requests are
# std_msgs/String JSON for task/go2_sport_sim.py instead of unitree_api/Request (not available off the robot).
"""
Auto-localization for Unitree Go2 EDU — SLAM Toolbox localization mode.

Problem:  SLAM Toolbox localization mode needs an initial pose hint.
          Without it, it assumes map_start_pose (origin) which is wrong
          when the robot starts at an arbitrary position.

Primary approach (robot stays still):
  Scan-to-map matching.
  1. Load the existing 2D occupancy map (.pgm + .yaml)
  2. Grab ONE laser scan from /scan
  3. Try thousands of candidate poses (x, y, yaw) across free space
  4. Score each by projecting scan rays onto the map
  5. Refine the winner on a finer grid
  6. Publish to /initialpose → SLAM Toolbox locks on immediately

Rotation fallback (only if primary approach is uncertain):
  If the best match score is low OR the top two candidates are close
  (ambiguity — e.g., symmetric environment), the robot rotates in place
  while collecting more scans. The best match across all scans wins.
  Rotation uses the Go2 Sport API directly to bypass velocity_smoother.

Usage:
  python3 auto_localize.py
"""

import json
import math
import os
import time

import numpy as np
from PIL import Image

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import PoseWithCovarianceStamped
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

import yaml


class AutoLocalizer(Node):

    # Go2 Sport API command IDs
    API_STOP_MOVE = 1003
    API_MOVE = 1008

    def __init__(self):
        super().__init__("auto_localizer")

        # ── Parameters ────────────────────────────────────────────
        self.declare_parameter(
            "map_yaml",
            "maps/hospital_go2.yaml",
        )
        self.declare_parameter("coarse_step", 0.5)
        self.declare_parameter("yaw_steps", 12)
        self.declare_parameter("refine_radius", 0.6)
        self.declare_parameter("refine_step", 0.1)
        self.declare_parameter("refine_yaw_step", 0.087)
        self.declare_parameter("max_scan_rays", 200)
        self.declare_parameter("lidar_x_offset", 0.171)
        self.declare_parameter("lidar_y_offset", 0.0)
        self.declare_parameter("enable_scan_self_filter", True)
        self.declare_parameter("self_filter_max_range", 0.45)
        self.declare_parameter("self_filter_rear_angle_min_deg", 120.0)

        # Stronger scan-to-map scoring. Endpoint-only scoring can lock
        # onto a lookalike area of the map. The likelihood field rewards
        # endpoints near mapped walls, while ray tracing penalizes poses
        # where the laser beam would pass through an occupied wall before
        # reaching the measured endpoint.
        self.declare_parameter("likelihood_sigma_m", 0.12)
        self.declare_parameter("endpoint_miss_distance_m", 0.45)
        self.declare_parameter("endpoint_miss_penalty", 0.20)
        self.declare_parameter("out_of_bounds_penalty", 1.0)
        self.declare_parameter("enable_raytrace_scoring", True)
        self.declare_parameter("raytrace_top_candidates", 20000)
        self.declare_parameter("raytrace_step_m", 0.20)
        self.declare_parameter("raytrace_endpoint_margin_m", 0.25)
        self.declare_parameter("raytrace_max_range_m", 6.0)
        self.declare_parameter("raytrace_occupied_penalty", 1.25)
        self.declare_parameter("refine_top_candidates", 8)
        self.declare_parameter("second_best_min_distance_m", 1.0)
        self.declare_parameter("top_pose_log_count", 5)

        # Safety: do not publish an ambiguous global match unless the
        # operator explicitly allows it. A wrong /initialpose is worse
        # than no /initialpose because SLAM Toolbox can lock onto the
        # wrong map location.
        self.declare_parameter("publish_low_confidence", False)

        # Optional search window. Use this when the robot starts in a
        # known area: click the real start area in RViz (/clicked_point),
        # then pass a min/max window around that point with --ros-args.
        self.declare_parameter("restrict_search_area", False)
        self.declare_parameter("search_min_x", 0.0)
        self.declare_parameter("search_max_x", 0.0)
        self.declare_parameter("search_min_y", 0.0)
        self.declare_parameter("search_max_y", 0.0)

        # Rotation fallback parameters
        self.declare_parameter("enable_rotation_fallback", True)
        self.declare_parameter("confidence_ratio_threshold", 0.40)   # best_score / num_rays
        self.declare_parameter("ambiguity_margin_threshold", 1.50)   # best / 2nd_best
        self.declare_parameter("strong_match_ratio_threshold", 0.80)
        self.declare_parameter("strong_match_margin_threshold", 1.10)
        self.declare_parameter("rotation_api_z", 1.0)                # Go2 API z value
        self.declare_parameter("rotation_duration", 15.0)            # total seconds
        self.declare_parameter("scans_during_rotation", 4)           # re-matches while rotating
        self.declare_parameter("wait_for_initialpose_subscriber", True)
        self.declare_parameter("initialpose_subscriber_timeout", 10.0)
        self.declare_parameter("abort_if_external_initialpose", True)

        self.map_yaml_path = self.get_parameter("map_yaml").value
        self.coarse_step = self.get_parameter("coarse_step").value
        self.yaw_steps = self.get_parameter("yaw_steps").value
        self.refine_radius = self.get_parameter("refine_radius").value
        self.refine_step = self.get_parameter("refine_step").value
        self.refine_yaw_step = self.get_parameter("refine_yaw_step").value
        self.max_scan_rays = self.get_parameter("max_scan_rays").value
        self.lidar_x = self.get_parameter("lidar_x_offset").value
        self.lidar_y = self.get_parameter("lidar_y_offset").value
        self.enable_scan_self_filter = self.get_parameter(
            "enable_scan_self_filter"
        ).value
        self.self_filter_max_range = self.get_parameter(
            "self_filter_max_range"
        ).value
        self.self_filter_rear_angle_min = math.radians(
            self.get_parameter("self_filter_rear_angle_min_deg").value
        )
        self.likelihood_sigma_m = self.get_parameter("likelihood_sigma_m").value
        self.endpoint_miss_distance_m = self.get_parameter(
            "endpoint_miss_distance_m"
        ).value
        self.endpoint_miss_penalty = self.get_parameter(
            "endpoint_miss_penalty"
        ).value
        self.out_of_bounds_penalty = self.get_parameter(
            "out_of_bounds_penalty"
        ).value
        self.enable_raytrace_scoring = self.get_parameter(
            "enable_raytrace_scoring"
        ).value
        self.raytrace_top_candidates = self.get_parameter(
            "raytrace_top_candidates"
        ).value
        self.raytrace_step_m = self.get_parameter("raytrace_step_m").value
        self.raytrace_endpoint_margin_m = self.get_parameter(
            "raytrace_endpoint_margin_m"
        ).value
        self.raytrace_max_range_m = self.get_parameter(
            "raytrace_max_range_m"
        ).value
        self.raytrace_occupied_penalty = self.get_parameter(
            "raytrace_occupied_penalty"
        ).value
        self.refine_top_candidates = self.get_parameter(
            "refine_top_candidates"
        ).value
        self.second_best_min_distance_m = self.get_parameter(
            "second_best_min_distance_m"
        ).value
        self.top_pose_log_count = self.get_parameter("top_pose_log_count").value
        self.publish_low_confidence = self.get_parameter(
            "publish_low_confidence"
        ).value
        self.restrict_search_area = self.get_parameter(
            "restrict_search_area"
        ).value
        self.search_min_x = self.get_parameter("search_min_x").value
        self.search_max_x = self.get_parameter("search_max_x").value
        self.search_min_y = self.get_parameter("search_min_y").value
        self.search_max_y = self.get_parameter("search_max_y").value

        self.enable_fallback = self.get_parameter("enable_rotation_fallback").value
        self.conf_threshold = self.get_parameter("confidence_ratio_threshold").value
        self.margin_threshold = self.get_parameter("ambiguity_margin_threshold").value
        self.strong_match_ratio_threshold = self.get_parameter(
            "strong_match_ratio_threshold"
        ).value
        self.strong_match_margin_threshold = self.get_parameter(
            "strong_match_margin_threshold"
        ).value
        self.rotation_api_z = self.get_parameter("rotation_api_z").value
        self.rotation_duration = self.get_parameter("rotation_duration").value
        self.scans_during_rotation = self.get_parameter("scans_during_rotation").value
        self.wait_for_initialpose_subscriber = self.get_parameter(
            "wait_for_initialpose_subscriber"
        ).value
        self.initialpose_subscriber_timeout = self.get_parameter(
            "initialpose_subscriber_timeout"
        ).value
        self.abort_if_external_initialpose = self.get_parameter(
            "abort_if_external_initialpose"
        ).value
        self.done = False
        self.external_initialpose_seen = False
        self._publishing_auto_pose = False

        # ── Load map ──────────────────────────────────────────────
        self.map_data, self.map_info = self._load_map(self.map_yaml_path)
        self.obstacle_distance_m = self._build_obstacle_distance_field()
        self.get_logger().info(
            f"Map loaded: {self.map_info['width']}x{self.map_info['height']} "
            f"@ {self.map_info['resolution']} m/px"
        )

        # ── Publisher: /initialpose ───────────────────────────────
        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, "/initialpose", 10
        )
        self.initialpose_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            "/initialpose",
            self._initialpose_callback,
            10,
        )

        # ── Publisher: Go2 Sport API (for rotation fallback) ──────
        self.sport_pub = self.create_publisher(String, "/api/sport/request", 10)

        # ── Subscriber: /scan ─────────────────────────────────────
        self.scan_data = None
        self.scan_count = 0

        scan_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            depth=1,
        )
        self.scan_sub = self.create_subscription(
            LaserScan, "/scan", self._scan_callback, scan_qos
        )

        self.get_logger().info("=" * 60)
        self.get_logger().info("  AUTO-LOCALIZATION (Scan-to-Map Matching)")
        self.get_logger().info("=" * 60)
        self.get_logger().info("Waiting for laser scan on /scan ...")

        self.timer = self.create_timer(0.5, self._check_and_run)

    # ==============================================================
    # MAP LOADING
    # ==============================================================

    def _load_map(self, yaml_path):
        with open(yaml_path, "r") as f:
            meta = yaml.safe_load(f)

        map_dir = os.path.dirname(os.path.abspath(yaml_path))
        pgm_path = os.path.join(map_dir, meta["image"])

        img = np.array(Image.open(pgm_path)).astype(np.float32)
        img = np.flipud(img)

        resolution = meta["resolution"]
        origin = meta["origin"]
        occ_thresh = meta.get("occupied_thresh", 0.65)
        free_thresh = meta.get("free_thresh", 0.25)
        negate = meta.get("negate", 0)

        # Nav2 map convention: with negate=0, p = (255 - pixel) / 255
        # → black pixel (0) = occupied (p=1.0), white pixel (255) = free (p=0)
        if negate:
            prob = img / 255.0
        else:
            prob = 1.0 - img / 255.0

        occ_grid = np.full(prob.shape, -1, dtype=np.int8)
        occ_grid[prob >= occ_thresh] = 1
        occ_grid[prob <= free_thresh] = 0

        n_occ = int(np.sum(occ_grid == 1))
        n_free = int(np.sum(occ_grid == 0))
        n_unk = int(np.sum(occ_grid == -1))
        print(f"[map] cells: occupied={n_occ}, free={n_free}, unknown={n_unk}")

        info = {
            "resolution": resolution,
            "origin_x": origin[0],
            "origin_y": origin[1],
            "origin_yaw": origin[2] if len(origin) > 2 else 0.0,
            "width": img.shape[1],
            "height": img.shape[0],
        }

        return occ_grid, info

    def _build_obstacle_distance_field(self):
        h = self.map_info["height"]
        w = self.map_info["width"]
        res = self.map_info["resolution"]

        inf = 1.0e6
        dist = np.full((h, w), inf, dtype=np.float32)
        dist[self.map_data == 1] = 0.0

        diag = math.sqrt(2.0)

        for y in range(h):
            for x in range(w):
                best = dist[y, x]
                if y > 0:
                    best = min(best, dist[y - 1, x] + 1.0)
                    if x > 0:
                        best = min(best, dist[y - 1, x - 1] + diag)
                    if x + 1 < w:
                        best = min(best, dist[y - 1, x + 1] + diag)
                if x > 0:
                    best = min(best, dist[y, x - 1] + 1.0)
                dist[y, x] = best

        for y in range(h - 1, -1, -1):
            for x in range(w - 1, -1, -1):
                best = dist[y, x]
                if y + 1 < h:
                    best = min(best, dist[y + 1, x] + 1.0)
                    if x > 0:
                        best = min(best, dist[y + 1, x - 1] + diag)
                    if x + 1 < w:
                        best = min(best, dist[y + 1, x + 1] + diag)
                if x + 1 < w:
                    best = min(best, dist[y, x + 1] + 1.0)
                dist[y, x] = best

        return dist * res

    def _world_to_grid(self, wx, wy):
        res = self.map_info["resolution"]
        gx = int((wx - self.map_info["origin_x"]) / res)
        gy = int((wy - self.map_info["origin_y"]) / res)
        return gx, gy

    def _in_bounds(self, gx, gy):
        return 0 <= gx < self.map_info["width"] and 0 <= gy < self.map_info["height"]

    def _is_free(self, gx, gy):
        return self._in_bounds(gx, gy) and self.map_data[gy, gx] == 0

    # ==============================================================
    # SCAN CALLBACK
    # ==============================================================

    def _scan_callback(self, msg: LaserScan):
        self.scan_data = msg
        self.scan_count += 1

    def _initialpose_callback(self, _msg: PoseWithCovarianceStamped):
        if self._publishing_auto_pose:
            return
        if not self.external_initialpose_seen:
            self.get_logger().warn(
                "External /initialpose received; auto-localizer will not "
                "override manual RViz pose."
            )
        self.external_initialpose_seen = True

    def _wait_for_fresh_scan(self, timeout=2.0):
        start_count = self.scan_count
        t_start = time.time()
        while time.time() - t_start < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.scan_count > start_count:
                return True
        return False

    # ==============================================================
    # GO2 SPORT API (rotation commands)
    # ==============================================================

    def _send_move(self, vx, vy, vyaw):
        param = json.dumps({
            "x": round(vx, 2),
            "y": round(vy, 2),
            "z": round(vyaw, 2),
        })
        self.sport_pub.publish(String(data=json.dumps({"api_id": self.API_MOVE, "parameter": param})))

    def _send_stop(self):
        self.sport_pub.publish(String(data=json.dumps({"api_id": self.API_STOP_MOVE, "parameter": ""})))

    # ==============================================================
    # MAIN LOGIC
    # ==============================================================

    def _check_and_run(self):
        if self.abort_if_external_initialpose and self.external_initialpose_seen:
            self.get_logger().warn(
                "Manual /initialpose already received; auto-localization skipped."
            )
            self.timer.cancel()
            self.done = True
            return
        if self.scan_data is None:
            return
        self.timer.cancel()
        self._run_localization()

    def _run_localization(self):
        try:
            # ── Step 1: Static scan-to-map match ─────────────────
            self.get_logger().info("Step 1/3: Static scan-to-map match ...")
            try:
                best_pose, best_score, second_best_score, num_rays = (
                    self._match_current_scan()
                )
            except RuntimeError as exc:
                self.get_logger().error(str(exc))
                self.get_logger().error(
                    "Auto-localization aborted; no pose published."
                )
                return

            rx, ry, ryaw = best_pose
            self.get_logger().info(
                f"  Best: x={rx:.2f}, y={ry:.2f}, "
                f"yaw={math.degrees(ryaw):.1f}°"
            )
            self.get_logger().info(
                f"  Score={best_score:.1f}, 2nd={second_best_score:.1f}, "
                f"rays={num_rays}"
            )

            # ── Step 2: Confidence check → fallback if needed ────
            confident = self._is_confident(
                best_score, second_best_score, num_rays
            )

            if confident:
                self.get_logger().info(
                    "  Confidence OK — skipping rotation fallback."
                )
            else:
                self.get_logger().warn(
                    "  LOW CONFIDENCE — rotation fallback required."
                )
                if self.enable_fallback:
                    (best_pose, best_score,
                     second_best_score, num_rays) = self._rotation_fallback(
                        best_pose, best_score, second_best_score, num_rays
                    )
                    rx, ry, ryaw = best_pose
                    # Re-evaluate confidence with the post-fallback values.
                    confident = self._is_confident(
                        best_score, second_best_score, num_rays
                    )
                else:
                    self.get_logger().warn("  Rotation fallback disabled.")

            # ── Step 2.5: Safety gate — refuse ambiguous matches ──
            # A wrong /initialpose is worse than no /initialpose,
            # because SLAM Toolbox will lock onto the wrong location.
            # Operator can override with publish_low_confidence:=true.
            if not confident and not self.publish_low_confidence:
                self.get_logger().error("=" * 60)
                self.get_logger().error(
                    "  REFUSING TO PUBLISH — match is still low-confidence."
                )
                self.get_logger().error(
                    "  Use RViz '2D Pose Estimate' to set the pose manually,"
                )
                self.get_logger().error(
                    "  or relaunch with: "
                    "--ros-args -p publish_low_confidence:=true"
                )
                self.get_logger().error("=" * 60)
                return

            if (
                self.abort_if_external_initialpose
                and self.external_initialpose_seen
            ):
                self.get_logger().warn(
                    "  Manual /initialpose was received while matching; "
                    "auto-localizer will not publish over it."
                )
                return

            # ── Step 3: Publish to /initialpose ──────────────────
            self.get_logger().info("Step 3/3: Publishing to /initialpose ...")
            if not confident:
                self.get_logger().warn(
                    "  Publishing LOW-CONFIDENCE match (operator override)."
                )
            self._publish_pose(rx, ry, ryaw)

            self.get_logger().info("=" * 60)
            self.get_logger().info("  AUTO-LOCALIZATION COMPLETE")
            self.get_logger().info(
                f"  Pose: x={rx:.2f}, y={ry:.2f}, "
                f"yaw={math.degrees(ryaw):.1f}°  (score={best_score:.1f})"
            )
            self.get_logger().info(
                "  SLAM Toolbox should lock on within a few scan frames."
            )
            self.get_logger().info("=" * 60)
        finally:
            self.done = True

    # ==============================================================
    # CONFIDENCE
    # ==============================================================

    def _is_confident(self, best_score, second_best_score, num_rays):
        if num_rays == 0:
            return False
        ratio = best_score / num_rays
        margin = best_score / max(second_best_score, 1.0)
        strict_ok = (
            ratio >= self.conf_threshold
            and margin >= self.margin_threshold
        )
        strong_match_ok = (
            ratio >= self.strong_match_ratio_threshold
            and margin >= self.strong_match_margin_threshold
        )

        self.get_logger().info(
            f"  Confidence: ratio={ratio:.2f} (need {self.conf_threshold:.2f}), "
            f"margin={margin:.2f} (need {self.margin_threshold:.2f})"
        )
        if strong_match_ok and not strict_ok:
            self.get_logger().warn(
                "  Accepting strong absolute scan match despite map ambiguity: "
                f"ratio={ratio:.2f} >= {self.strong_match_ratio_threshold:.2f}, "
                f"margin={margin:.2f} >= {self.strong_match_margin_threshold:.2f}"
            )
        return strict_ok or strong_match_ok

    # ==============================================================
    # MATCH CURRENT SCAN
    # ==============================================================

    def _match_current_scan(self):
        scan = self.scan_data
        angles, ranges = self._preprocess_scan(scan)
        num_rays = len(angles)

        candidates = self._generate_candidates()
        if not candidates:
            raise RuntimeError(
                "No free-space candidate poses found. Check map and search window."
            )
        scores = self._score_candidates(candidates, angles, ranges)
        if not np.any(np.isfinite(scores)):
            raise RuntimeError(
                "No candidate poses survived full scan scoring. "
                "Check raytrace scoring parameters and scan/map alignment."
            )

        self._log_top_candidates(candidates, scores)

        top_indices = self._select_top_separated_indices(
            candidates,
            scores,
            max_count=max(int(self.refine_top_candidates), 1),
            min_distance=self.second_best_min_distance_m,
        )
        if not top_indices:
            raise RuntimeError(
                "No finite candidate poses found after scan scoring."
            )

        refined_results = []
        for idx in top_indices:
            bx, by, byaw = candidates[idx]
            refined = self._refine_around(bx, by, byaw, angles, ranges)
            ref_score = self._score_single(*refined, angles, ranges)
            coarse_score = float(scores[idx])
            if ref_score < coarse_score:
                refined = (bx, by, byaw)
                ref_score = coarse_score
            refined_results.append((refined, ref_score, idx))

        refined_results.sort(key=lambda item: item[1], reverse=True)
        self._log_refined_candidates(refined_results)

        best_pose, best_score, _ = refined_results[0]
        second_best = self._find_second_best_for_pose(
            candidates, np.array(scores), best_pose
        )
        for pose, score, _ in refined_results[1:]:
            if (
                self._pose_xy_distance(pose, best_pose)
                >= self.second_best_min_distance_m
            ):
                second_best = max(second_best, float(score))

        return best_pose, best_score, second_best, num_rays

    def _find_second_best_for_pose(self, candidates, scores, best_pose):
        bx, by, _ = best_pose
        mask = np.isfinite(scores)
        for i, (cx, cy, _) in enumerate(candidates):
            if (
                (cx - bx) ** 2 + (cy - by) ** 2
                < self.second_best_min_distance_m ** 2
            ):
                mask[i] = False
        if not np.any(mask):
            return 0.0
        return float(np.max(scores[mask]))

    def _select_top_separated_indices(
        self, candidates, scores, max_count, min_distance
    ):
        finite_indices = np.flatnonzero(np.isfinite(scores))
        if finite_indices.size == 0:
            return []

        order = finite_indices[np.argsort(scores[finite_indices])][::-1]
        selected = []
        min_dist_sq = min_distance ** 2
        for idx in order:
            cx, cy, _ = candidates[int(idx)]
            too_close = False
            for selected_idx in selected:
                sx, sy, _ = candidates[int(selected_idx)]
                if (cx - sx) ** 2 + (cy - sy) ** 2 < min_dist_sq:
                    too_close = True
                    break
            if too_close:
                continue
            selected.append(int(idx))
            if len(selected) >= max_count:
                break
        return selected

    def _pose_xy_distance(self, pose_a, pose_b):
        ax, ay, _ = pose_a
        bx, by, _ = pose_b
        return math.hypot(ax - bx, ay - by)

    # ==============================================================
    # ROTATION FALLBACK
    # ==============================================================

    def _rotation_fallback(self, initial_best_pose, initial_best_score,
                           initial_second_best, initial_num_rays):
        self.get_logger().info("=" * 60)
        self.get_logger().info(
            f"  ROTATION FALLBACK: rotating {self.rotation_duration:.0f}s "
            f"at api_z={self.rotation_api_z}"
        )
        self.get_logger().info("=" * 60)

        best_pose = initial_best_pose
        best_score = initial_best_score
        best_second_best = initial_second_best
        best_num_rays = initial_num_rays

        interval = self.rotation_duration / max(self.scans_during_rotation, 1)
        start_time = time.time()

        for i in range(self.scans_during_rotation):
            # Rotate for one interval
            interval_start = time.time()
            while time.time() - interval_start < interval:
                self._send_move(0.0, 0.0, self.rotation_api_z)
                rclpy.spin_once(self, timeout_sec=0.05)
                time.sleep(0.05)

            # Brief stop to get a clean scan
            self._send_stop()
            rclpy.spin_once(self, timeout_sec=0.1)
            time.sleep(0.3)

            # Wait for fresh scan
            self._wait_for_fresh_scan(timeout=2.0)

            # Re-match
            self.get_logger().info(
                f"  Re-match {i+1}/{self.scans_during_rotation} "
                f"(t={time.time() - start_time:.1f}s) ..."
            )
            pose, score, second_best, num_rays = self._match_current_scan()
            px, py, pyaw = pose
            self.get_logger().info(
                f"    candidate: x={px:.2f}, y={py:.2f}, "
                f"yaw={math.degrees(pyaw):.1f}°  score={score:.1f}"
            )

            if score > best_score:
                best_score = score
                best_pose = pose
                best_second_best = second_best
                best_num_rays = num_rays
                self.get_logger().info("    → NEW BEST")

        # Final stop
        self._send_stop()
        rclpy.spin_once(self, timeout_sec=0.1)
        time.sleep(0.5)
        self._send_stop()

        self.get_logger().info("=" * 60)
        self.get_logger().info("  ROTATION FALLBACK COMPLETE")
        self.get_logger().info(f"  Best overall score: {best_score:.1f}")
        self.get_logger().info("=" * 60)

        return best_pose, best_score, best_second_best, best_num_rays

    # ==============================================================
    # SCAN PREPROCESSING
    # ==============================================================

    def _preprocess_scan(self, scan: LaserScan):
        all_ranges = np.array(scan.ranges)
        n = len(all_ranges)
        all_angles = scan.angle_min + np.arange(n) * scan.angle_increment

        valid = (all_ranges >= scan.range_min) & (all_ranges <= scan.range_max)
        valid &= np.isfinite(all_ranges)

        if self.enable_scan_self_filter:
            rear_self_return = (
                (all_ranges <= self.self_filter_max_range)
                & (
                    np.abs(
                        np.arctan2(np.sin(all_angles), np.cos(all_angles))
                    )
                    >= self.self_filter_rear_angle_min
                )
            )
            valid &= ~rear_self_return

        angles = all_angles[valid]
        ranges = all_ranges[valid]

        if len(angles) > self.max_scan_rays:
            step = len(angles) // self.max_scan_rays
            angles = angles[::step]
            ranges = ranges[::step]

        return angles, ranges

    # ==============================================================
    # CANDIDATE GENERATION
    # ==============================================================

    def _generate_candidates(self):
        res = self.map_info["resolution"]
        ox = self.map_info["origin_x"]
        oy = self.map_info["origin_y"]
        w = self.map_info["width"]
        h = self.map_info["height"]

        x_min = ox
        x_max = ox + w * res
        y_min = oy
        y_max = oy + h * res

        # Optional: clip the search to a known startup region.
        # Use this when you can mark the approximate start area in RViz
        # — passing a tight window prevents the matcher from locking
        # onto a similar-looking region elsewhere in the map.
        if self.restrict_search_area:
            sx_min = min(self.search_min_x, self.search_max_x)
            sx_max = max(self.search_min_x, self.search_max_x)
            sy_min = min(self.search_min_y, self.search_max_y)
            sy_max = max(self.search_min_y, self.search_max_y)
            x_min = max(x_min, sx_min)
            x_max = min(x_max, sx_max)
            y_min = max(y_min, sy_min)
            y_max = min(y_max, sy_max)
            self.get_logger().info(
                f"  Restricted search window: "
                f"x=[{x_min:.2f},{x_max:.2f}] y=[{y_min:.2f},{y_max:.2f}]"
            )
            if x_min >= x_max or y_min >= y_max:
                self.get_logger().error(
                    "  Restricted search window is empty — check parameters. "
                    "Auto-localization will abort."
                )
                return []

        yaw_angles = np.linspace(0, 2 * math.pi, self.yaw_steps, endpoint=False)

        candidates = []
        x = x_min
        while x <= x_max:
            y = y_min
            while y <= y_max:
                gx, gy = self._world_to_grid(x, y)
                if self._is_free(gx, gy):
                    for yaw in yaw_angles:
                        candidates.append((x, y, yaw))
                y += self.coarse_step
            x += self.coarse_step

        self.get_logger().info(
            f"  Candidate poses: {len(candidates)} "
            f"({len(candidates) // max(self.yaw_steps, 1)} xy cells)"
        )
        return candidates

    # ==============================================================
    # SCORING
    # ==============================================================

    def _score_candidates(self, candidates, angles, ranges):
        endpoint_scores = np.zeros(len(candidates), dtype=np.float32)
        for i, (cx, cy, cyaw) in enumerate(candidates):
            endpoint_scores[i] = self._score_endpoint_only(
                cx, cy, cyaw, angles, ranges
            )

        if not self.enable_raytrace_scoring:
            return endpoint_scores

        top_n = min(
            max(int(self.raytrace_top_candidates), 1),
            len(candidates),
        )
        if top_n == len(candidates):
            top_indices = np.arange(len(candidates))
        else:
            top_indices = np.argpartition(endpoint_scores, -top_n)[-top_n:]

        scores = np.full(len(candidates), -np.inf, dtype=np.float32)
        for i in top_indices:
            cx, cy, cyaw = candidates[int(i)]
            scores[int(i)] = self._score_single(cx, cy, cyaw, angles, ranges)
        return scores

    def _score_single(self, cx, cy, cyaw, angles, ranges):
        endpoint_score, lx, ly, world_angles = self._endpoint_score_and_geometry(
            cx, cy, cyaw, angles, ranges
        )
        if not self.enable_raytrace_scoring:
            return endpoint_score
        return endpoint_score - self._raytrace_penalty(
            lx, ly, world_angles, ranges
        )

    def _score_endpoint_only(self, cx, cy, cyaw, angles, ranges):
        score, _, _, _ = self._endpoint_score_and_geometry(
            cx, cy, cyaw, angles, ranges
        )
        return score

    def _endpoint_score_and_geometry(self, cx, cy, cyaw, angles, ranges):
        res = self.map_info["resolution"]

        lx = cx + self.lidar_x * math.cos(cyaw) - self.lidar_y * math.sin(cyaw)
        ly = cy + self.lidar_x * math.sin(cyaw) + self.lidar_y * math.cos(cyaw)

        world_angles = angles + cyaw
        ex = lx + ranges * np.cos(world_angles)
        ey = ly + ranges * np.sin(world_angles)

        gx = np.floor((ex - self.map_info["origin_x"]) / res).astype(np.int32)
        gy = np.floor((ey - self.map_info["origin_y"]) / res).astype(np.int32)

        w = self.map_info["width"]
        h = self.map_info["height"]
        in_bounds = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)

        score = -float(np.count_nonzero(~in_bounds)) * self.out_of_bounds_penalty
        if np.any(in_bounds):
            d = self.obstacle_distance_m[gy[in_bounds], gx[in_bounds]]
            sigma = max(float(self.likelihood_sigma_m), 1.0e-3)
            likelihood = np.exp(-0.5 * np.square(d / sigma))
            score += float(np.sum(likelihood))
            score -= (
                float(np.count_nonzero(d > self.endpoint_miss_distance_m))
                * self.endpoint_miss_penalty
            )

        return score, lx, ly, world_angles

    def _raytrace_penalty(self, lx, ly, world_angles, ranges):
        step = float(self.raytrace_step_m)
        if step <= 0.0 or len(ranges) == 0:
            return 0.0

        margin = max(float(self.raytrace_endpoint_margin_m), 0.0)
        max_range = max(float(self.raytrace_max_range_m), step)
        usable_ranges = np.minimum(ranges, max_range)
        sample_limit = float(np.max(usable_ranges - margin))
        if sample_limit <= step:
            return 0.0

        samples = np.arange(step, sample_limit, step, dtype=np.float32)
        if samples.size == 0:
            return 0.0

        cos_a = np.cos(world_angles)
        sin_a = np.sin(world_angles)

        sx = lx + samples[:, None] * cos_a[None, :]
        sy = ly + samples[:, None] * sin_a[None, :]
        active = samples[:, None] < (usable_ranges[None, :] - margin)

        res = self.map_info["resolution"]
        gx = np.floor((sx - self.map_info["origin_x"]) / res).astype(np.int32)
        gy = np.floor((sy - self.map_info["origin_y"]) / res).astype(np.int32)

        w = self.map_info["width"]
        h = self.map_info["height"]
        in_bounds = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
        active_in_bounds = active & in_bounds

        penalty = 0.0
        if np.any(active_in_bounds):
            hit_values = self.map_data[gy[active_in_bounds], gx[active_in_bounds]]
            penalty += (
                float(np.count_nonzero(hit_values == 1))
                * self.raytrace_occupied_penalty
            )

        active_out_of_bounds = active & ~in_bounds
        penalty += (
            float(np.count_nonzero(active_out_of_bounds))
            * self.out_of_bounds_penalty
            * 0.25
        )
        return penalty

    def _log_top_candidates(self, candidates, scores):
        count = max(int(self.top_pose_log_count), 0)
        finite_indices = np.flatnonzero(np.isfinite(scores))
        if count == 0 or finite_indices.size == 0:
            return

        ranked = finite_indices[np.argsort(scores[finite_indices])][-count:][::-1]
        self.get_logger().info("  Top weighted scan-map candidates:")
        for rank, idx in enumerate(ranked, start=1):
            x, y, yaw = candidates[int(idx)]
            self.get_logger().info(
                f"    #{rank}: x={x:.2f}, y={y:.2f}, "
                f"yaw={math.degrees(yaw):.1f}°, score={scores[int(idx)]:.1f}"
            )

    def _log_refined_candidates(self, refined_results):
        count = min(max(int(self.top_pose_log_count), 0), len(refined_results))
        if count == 0:
            return

        self.get_logger().info("  Top refined scan-map candidates:")
        for rank, (pose, score, _) in enumerate(
            refined_results[:count], start=1
        ):
            x, y, yaw = pose
            self.get_logger().info(
                f"    #{rank}: x={x:.2f}, y={y:.2f}, "
                f"yaw={math.degrees(yaw):.1f}°, score={score:.1f}"
            )

    # ==============================================================
    # REFINEMENT
    # ==============================================================

    def _refine_around(self, cx, cy, cyaw, angles, ranges):
        best_score = -float("inf")
        best_pose = (cx, cy, cyaw)

        r = self.refine_radius
        step = self.refine_step
        yaw_step = self.refine_yaw_step

        xs = np.arange(cx - r, cx + r + step, step)
        ys = np.arange(cy - r, cy + r + step, step)
        yaws = np.arange(cyaw - 0.35, cyaw + 0.35 + yaw_step, yaw_step)

        for x in xs:
            for y in ys:
                gx, gy = self._world_to_grid(x, y)
                if not self._is_free(gx, gy):
                    continue
                for yaw in yaws:
                    s = self._score_single(x, y, yaw, angles, ranges)
                    if s > best_score:
                        best_score = s
                        best_pose = (x, y, yaw)
        return best_pose

    # ==============================================================
    # PUBLISH POSE
    # ==============================================================

    def _publish_pose(self, x, y, yaw):
        if self.wait_for_initialpose_subscriber:
            start = time.time()
            while (
                self.pose_pub.get_subscription_count() == 0
                and time.time() - start < self.initialpose_subscriber_timeout
            ):
                rclpy.spin_once(self, timeout_sec=0.1)

            if self.pose_pub.get_subscription_count() == 0:
                self.get_logger().warn(
                    "  No /initialpose subscriber found before timeout; "
                    "publishing anyway."
                )

        msg = PoseWithCovarianceStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"

        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.position.z = 0.0

        msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.pose.orientation.w = math.cos(yaw / 2.0)

        cov = [0.0] * 36
        cov[0] = 0.1
        cov[7] = 0.1
        cov[35] = 0.05
        msg.pose.covariance = cov

        self._publishing_auto_pose = True
        try:
            for _ in range(5):
                self.pose_pub.publish(msg)
                rclpy.spin_once(self, timeout_sec=0.1)
        finally:
            self._publishing_auto_pose = False

        self.get_logger().info("  Published to /initialpose (5x)")


def main():
    rclpy.init()
    node = AutoLocalizer()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
