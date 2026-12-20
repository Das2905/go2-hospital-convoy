// AprilTag tag36h11 detector (AprilTag 3 C library) with the Python follower's settings (pupil-apriltags:
// nthreads 2, quad_decimate 1.0, quad_sigma 0.0, refine_edges 1, decode_sharpening 0.25).
#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "tag_preprocess/preprocess.hpp"

struct apriltag_detector;
struct apriltag_family;

namespace tag_preprocess
{

struct DetectorConfig
{
  int threads = 2;
  float quad_decimate = 1.0f;
  float quad_sigma = 0.0f;
  bool refine_edges = true;
  double decode_sharpening = 0.25;
};

class AprilTagDetector
{
public:
  explicit AprilTagDetector(const DetectorConfig & config = DetectorConfig());
  ~AprilTagDetector();
  AprilTagDetector(const AprilTagDetector &) = delete;
  AprilTagDetector & operator=(const AprilTagDetector &) = delete;

  // Every tag36h11 tag in an 8-bit grayscale image.
  std::vector<TagObservation> detect(const cv::Mat & gray);

private:
  apriltag_family * family_;
  apriltag_detector * detector_;
};

}  // namespace tag_preprocess
