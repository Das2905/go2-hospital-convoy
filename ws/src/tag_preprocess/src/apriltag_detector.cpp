#include "tag_preprocess/apriltag_detector.hpp"

#include <stdexcept>

#include <apriltag.h>
#include <tag36h11.h>

namespace tag_preprocess
{

AprilTagDetector::AprilTagDetector(const DetectorConfig & config)
: family_(tag36h11_create()), detector_(apriltag_detector_create())
{
  if (family_ == nullptr || detector_ == nullptr) {
    if (detector_ != nullptr) {
      apriltag_detector_destroy(detector_);
    }
    if (family_ != nullptr) {
      tag36h11_destroy(family_);
    }
    throw std::runtime_error("could not create the AprilTag detector");
  }
  apriltag_detector_add_family(detector_, family_);
  detector_->nthreads = config.threads;
  detector_->quad_decimate = config.quad_decimate;
  detector_->quad_sigma = config.quad_sigma;
  detector_->refine_edges = config.refine_edges;
  detector_->decode_sharpening = config.decode_sharpening;
}

AprilTagDetector::~AprilTagDetector()
{
  apriltag_detector_destroy(detector_);
  tag36h11_destroy(family_);
}

std::vector<TagObservation> AprilTagDetector::detect(const cv::Mat & gray)
{
  CV_Assert(gray.type() == CV_8UC1);
  image_u8_t image{
    gray.cols, gray.rows, static_cast<int32_t>(gray.step[0]), const_cast<uint8_t *>(gray.ptr<uint8_t>())};
  zarray_t * detections = apriltag_detector_detect(detector_, &image);

  std::vector<TagObservation> tags;
  tags.reserve(static_cast<size_t>(zarray_size(detections)));
  for (int i = 0; i < zarray_size(detections); ++i) {
    apriltag_detection_t * det = nullptr;
    zarray_get(detections, i, &det);
    TagObservation tag;
    tag.id = det->id;
    tag.center = {det->c[0], det->c[1]};
    for (size_t k = 0; k < 4; ++k) {
      tag.corners[k] = {det->p[k][0], det->p[k][1]};
    }
    tags.push_back(tag);
  }
  apriltag_detections_destroy(detections);
  return tags;
}

}  // namespace tag_preprocess
