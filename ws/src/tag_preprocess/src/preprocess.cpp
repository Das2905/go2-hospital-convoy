#include "tag_preprocess/preprocess.hpp"

#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace tag_preprocess
{

cv::Mat to_gray(const cv::Mat & image, const std::string & encoding)
{
  cv::Mat gray;
  if (encoding == "mono8") {
    CV_Assert(image.type() == CV_8UC1);
    return image.clone();
  } else if (encoding == "rgb8") {
    CV_Assert(image.type() == CV_8UC3);
    cv::cvtColor(image, gray, cv::COLOR_RGB2GRAY);
  } else if (encoding == "bgr8") {
    CV_Assert(image.type() == CV_8UC3);
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  } else if (encoding == "rgba8") {
    CV_Assert(image.type() == CV_8UC4);
    cv::cvtColor(image, gray, cv::COLOR_RGBA2GRAY);
  } else if (encoding == "bgra8") {
    CV_Assert(image.type() == CV_8UC4);
    cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
  } else {
    throw std::invalid_argument("unsupported image encoding: " + encoding);
  }
  return gray;
}

cv::Mat apply_clahe(const cv::Mat & gray, double clip_limit, int tile)
{
  CV_Assert(gray.type() == CV_8UC1);
  cv::Mat out;
  cv::createCLAHE(clip_limit, cv::Size(tile, tile))->apply(gray, out);
  return out;
}

cv::Mat adaptive_binarize(const cv::Mat & gray)
{
  CV_Assert(gray.type() == CV_8UC1);
  cv::Mat out;
  cv::adaptiveThreshold(
    gray, out, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY, kAdaptiveBlockSize, kAdaptiveC);
  return out;
}

bool is_tracked_id(int id)
{
  return id == kCenterTagId || id == kLeftTagId || id == kRightTagId;
}

std::optional<Target> select_target_tag(const std::vector<TagObservation> & tags)
{
  std::array<std::optional<TagObservation>, 3> visible;  // indexed by tag ID 0, 1, 2
  for (const auto & tag : tags) {
    if (is_tracked_id(tag.id)) {
      visible[tag.id] = tag;
    }
  }
  if (visible[kCenterTagId]) {
    return Target{*visible[kCenterTagId], 0.0};
  }
  if (visible[kLeftTagId]) {
    return Target{*visible[kLeftTagId], kSideTagCenterOffsetPx};
  }
  if (visible[kRightTagId]) {
    return Target{*visible[kRightTagId], -kSideTagCenterOffsetPx};
  }
  return std::nullopt;
}

double tag_width(const std::array<cv::Point2d, 4> & c)
{
  // Same terms in the same order as follower_law.tag_width, so both give the same floating-point result.
  const double area = 0.5 * std::abs(
    (c[0].x * c[1].y - c[1].x * c[0].y) + (c[1].x * c[2].y - c[2].x * c[1].y) +
    (c[2].x * c[3].y - c[3].x * c[2].y) + (c[3].x * c[0].y - c[0].x * c[3].y));
  return std::sqrt(area);
}

FrameResult process_frame(const cv::Mat & gray, const DetectFn & detect, const Options & options)
{
  FrameResult result;
  result.image = options.clahe ? apply_clahe(gray, options.clahe_clip, options.clahe_tile) : gray;
  result.target = select_target_tag(detect(result.image));
  if (!result.target && options.adaptive_fallback) {
    cv::Mat binary = adaptive_binarize(result.image);
    auto target = select_target_tag(detect(binary));
    if (target) {
      result.target = target;
      result.adaptive = true;
      result.image = binary;
    }
  }
  return result;
}

}  // namespace tag_preprocess
