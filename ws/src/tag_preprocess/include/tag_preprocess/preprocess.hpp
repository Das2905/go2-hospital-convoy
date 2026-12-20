// The bed follower's camera front-end, free of ROS so it can be unit-tested.
// A C++ port of the Python follower (follower/bed_follower.py, follower/follower_law.py): same tag IDs, aim shift,
// tag-size measure and adaptive-threshold fallback. tests/test_cpp_parity.py and test/test_parity.cpp check the two
// against shared test vectors.
#pragma once

#include <array>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace tag_preprocess
{

constexpr int kCenterTagId = 0;
constexpr int kLeftTagId = 1;
constexpr int kRightTagId = 2;
constexpr double kSideTagCenterOffsetPx = 85.0;  // aim shift from a side tag to the leader's centre line
constexpr int kAdaptiveBlockSize = 11;           // cv2.adaptiveThreshold(gray, 255, GAUSSIAN_C, BINARY, 11, 2)
constexpr double kAdaptiveC = 2.0;

struct TagObservation
{
  int id = -1;
  cv::Point2d center;
  std::array<cv::Point2d, 4> corners;
};

struct Target
{
  TagObservation tag;
  double shift_px = 0.0;

  double aim_x() const {return tag.center.x + shift_px;}
};

// Grayscale image from a ROS image encoding (mono8, rgb8, bgr8, rgba8, bgra8); throws std::invalid_argument otherwise.
cv::Mat to_gray(const cv::Mat & image, const std::string & encoding);

// Contrast-limited adaptive histogram equalisation (optional, off by default: the Python follower does not use it).
cv::Mat apply_clahe(const cv::Mat & gray, double clip_limit = 2.0, int tile = 8);

// The fallback image: Gaussian adaptive threshold, 11 px block, C = 2.
cv::Mat adaptive_binarize(const cv::Mat & gray);

bool is_tracked_id(int id);

// Centre tag first, then the left, then the right tag with the aim shifted to the leader's centre line. If a tag ID
// is seen twice, the last detection wins (as in the Python follower's dict).
std::optional<Target> select_target_tag(const std::vector<TagObservation> & tags);

// Tag size in pixels: square root of the corner quadrilateral's area (shoelace formula).
double tag_width(const std::array<cv::Point2d, 4> & corners);

struct Options
{
  bool clahe = false;
  double clahe_clip = 2.0;
  int clahe_tile = 8;
  bool adaptive_fallback = true;
};

struct FrameResult
{
  std::optional<Target> target;
  bool adaptive = false;  // the target came from the adaptive-threshold image
  cv::Mat image;          // the image the target was found in (or the first image tried)
};

using DetectFn = std::function<std::vector<TagObservation>(const cv::Mat &)>;

// One frame: detect on the (optionally equalised) gray image; if no tracked tag is found, detect again on the
// adaptive-threshold image.
FrameResult process_frame(const cv::Mat & gray, const DetectFn & detect, const Options & options = Options());

}  // namespace tag_preprocess
