// Preprocessing, tag selection, tag size and the per-frame fallback logic (no ROS, no real detector).
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "tag_preprocess/preprocess.hpp"

using tag_preprocess::TagObservation;

namespace
{

TagObservation tag(int id, double cx = 320.0)
{
  TagObservation t;
  t.id = id;
  t.center = {cx, 240.0};
  return t;
}

std::array<cv::Point2d, 4> square(double side, double angle = 0.0, double cx = 320.0, double cy = 240.0)
{
  const double h = side / 2.0;
  const double c = std::cos(angle), s = std::sin(angle);
  std::array<cv::Point2d, 4> pts{cv::Point2d{-h, -h}, {h, -h}, {h, h}, {-h, h}};
  for (auto & p : pts) {
    p = {cx + c * p.x - s * p.y, cy + s * p.x + c * p.y};
  }
  return pts;
}

}  // namespace

// ---- grayscale ----

TEST(ToGray, ColourOrderFollowsTheEncoding)
{
  const cv::Mat rgb(2, 2, CV_8UC3, cv::Scalar(255, 0, 0));  // pure red in RGB order
  const cv::Mat bgr(2, 2, CV_8UC3, cv::Scalar(0, 0, 255));  // pure red in BGR order
  EXPECT_EQ(tag_preprocess::to_gray(rgb, "rgb8").at<uint8_t>(0, 0), 76);
  EXPECT_EQ(tag_preprocess::to_gray(bgr, "bgr8").at<uint8_t>(0, 0), 76);
}

TEST(ToGray, AlphaIsIgnored)
{
  const cv::Mat rgba(2, 2, CV_8UC4, cv::Scalar(255, 0, 0, 0));
  EXPECT_EQ(tag_preprocess::to_gray(rgba, "rgba8").at<uint8_t>(1, 1), 76);
}

TEST(ToGray, Mono8IsCopied)
{
  const cv::Mat mono(3, 4, CV_8UC1, cv::Scalar(42));
  const cv::Mat gray = tag_preprocess::to_gray(mono, "mono8");
  EXPECT_EQ(gray.size(), mono.size());
  EXPECT_EQ(cv::countNonZero(gray != 42), 0);
  EXPECT_NE(gray.data, mono.data);
}

TEST(ToGray, UnsupportedEncodingThrows)
{
  const cv::Mat depth(2, 2, CV_16UC1, cv::Scalar(0));
  EXPECT_THROW(tag_preprocess::to_gray(depth, "16UC1"), std::invalid_argument);
}

// ---- adaptive threshold and CLAHE ----

TEST(AdaptiveBinarize, UsesThePythonFollowerSettings)
{
  EXPECT_EQ(tag_preprocess::kAdaptiveBlockSize, 11);
  EXPECT_DOUBLE_EQ(tag_preprocess::kAdaptiveC, 2.0);
}

TEST(AdaptiveBinarize, UniformImageIsWhite)
{
  const cv::Mat flat(40, 40, CV_8UC1, cv::Scalar(90));
  EXPECT_EQ(cv::countNonZero(tag_preprocess::adaptive_binarize(flat)), 40 * 40);
}

TEST(AdaptiveBinarize, DarkMarkSurvivesAnIlluminationGradient)
{
  cv::Mat img(60, 200, CV_8UC1);
  for (int x = 0; x < img.cols; ++x) {
    img.col(x).setTo(40 + x);  // background from 40 to 239
  }
  cv::rectangle(img, {150, 25}, {156, 31}, cv::Scalar(140), cv::FILLED);  // brighter than the left background
  const cv::Mat bin = tag_preprocess::adaptive_binarize(img);
  EXPECT_EQ(bin.at<uint8_t>(28, 153), 0);   // the mark is black
  EXPECT_EQ(bin.at<uint8_t>(28, 20), 255);  // the darker background far left is white
  EXPECT_EQ(cv::countNonZero((bin != 0) & (bin != 255)), 0);
}

TEST(Clahe, RaisesContrastAndKeepsTheSize)
{
  cv::Mat img(64, 64, CV_8UC1);
  cv::randu(img, cv::Scalar(100), cv::Scalar(120));
  const cv::Mat out = tag_preprocess::apply_clahe(img);
  cv::Scalar mean_in, std_in, mean_out, std_out;
  cv::meanStdDev(img, mean_in, std_in);
  cv::meanStdDev(out, mean_out, std_out);
  EXPECT_EQ(out.size(), img.size());
  EXPECT_EQ(out.type(), CV_8UC1);
  EXPECT_GT(std_out[0], std_in[0]);
}

// ---- tag selection ----

TEST(SelectTargetTag, CentreTagPreferredOverSideTags)
{
  const auto t = tag_preprocess::select_target_tag({tag(1), tag(0), tag(2)});
  ASSERT_TRUE(t);
  EXPECT_EQ(t->tag.id, 0);
  EXPECT_DOUBLE_EQ(t->shift_px, 0.0);
}

TEST(SelectTargetTag, SideTagsShiftTheAim)
{
  const auto left = tag_preprocess::select_target_tag({tag(1, 300.0)});
  const auto right = tag_preprocess::select_target_tag({tag(2, 300.0)});
  ASSERT_TRUE(left && right);
  EXPECT_DOUBLE_EQ(left->aim_x(), 385.0);
  EXPECT_DOUBLE_EQ(right->aim_x(), 215.0);
}

TEST(SelectTargetTag, LeftTagWinsOverRightTag)
{
  const auto t = tag_preprocess::select_target_tag({tag(2), tag(1)});
  ASSERT_TRUE(t);
  EXPECT_EQ(t->tag.id, 1);
}

TEST(SelectTargetTag, UntrackedTagsAreIgnored)
{
  EXPECT_FALSE(tag_preprocess::select_target_tag({}));
  EXPECT_FALSE(tag_preprocess::select_target_tag({tag(3), tag(7), tag(42), tag(-1)}));
}

TEST(SelectTargetTag, LastDetectionOfAnIdWins)
{
  const auto t = tag_preprocess::select_target_tag({tag(0, 100.0), tag(0, 200.0)});
  ASSERT_TRUE(t);
  EXPECT_DOUBLE_EQ(t->tag.center.x, 200.0);
}

// ---- tag size ----

TEST(TagWidth, SquareGivesItsSide)
{
  EXPECT_NEAR(tag_preprocess::tag_width(square(44.0)), 44.0, 1e-9);
}

TEST(TagWidth, IgnoresRotationAndCornerOrder)
{
  for (double angle : {0.3, 1.0, M_PI / 4, 2.5}) {
    EXPECT_NEAR(tag_preprocess::tag_width(square(30.0, angle)), 30.0, 1e-9);
  }
  auto c = square(50.0);
  const double w = tag_preprocess::tag_width(c);
  std::reverse(c.begin(), c.end());
  EXPECT_NEAR(tag_preprocess::tag_width(c), w, 1e-12);
}

TEST(TagWidth, RectangleGivesTheRootOfItsArea)
{
  const std::array<cv::Point2d, 4> c{cv::Point2d{0, 0}, {40, 0}, {40, 10}, {0, 10}};
  EXPECT_NEAR(tag_preprocess::tag_width(c), 20.0, 1e-12);
}

// ---- one frame with the fallback ----

namespace
{

struct FakeDetector
{
  std::vector<std::vector<TagObservation>> replies;  // one reply per call
  std::vector<cv::Mat> seen;

  tag_preprocess::DetectFn fn()
  {
    return [this](const cv::Mat & img) {
             seen.push_back(img.clone());
             const size_t i = seen.size() - 1;
             return i < replies.size() ? replies[i] : std::vector<TagObservation>{};
           };
  }
};

cv::Mat test_gray()
{
  cv::Mat img(48, 64, CV_8UC1);
  cv::randu(img, cv::Scalar(100), cv::Scalar(120));
  return img;
}

}  // namespace

TEST(ProcessFrame, RawDetectionNeedsNoFallback)
{
  FakeDetector det{{{tag(0)}}, {}};
  const cv::Mat gray = test_gray();
  const auto r = tag_preprocess::process_frame(gray, det.fn());
  ASSERT_TRUE(r.target);
  EXPECT_FALSE(r.adaptive);
  ASSERT_EQ(det.seen.size(), 1u);
  EXPECT_EQ(cv::countNonZero(det.seen[0] != gray), 0);
}

TEST(ProcessFrame, FallsBackToTheAdaptiveImage)
{
  FakeDetector det{{{}, {tag(2)}}, {}};
  const cv::Mat gray = test_gray();
  const auto r = tag_preprocess::process_frame(gray, det.fn());
  ASSERT_TRUE(r.target);
  EXPECT_EQ(r.target->tag.id, 2);
  EXPECT_TRUE(r.adaptive);
  ASSERT_EQ(det.seen.size(), 2u);
  EXPECT_EQ(cv::countNonZero(det.seen[1] != tag_preprocess::adaptive_binarize(gray)), 0);
  EXPECT_EQ(cv::countNonZero(r.image != det.seen[1]), 0);
}

TEST(ProcessFrame, UntrackedTagsTriggerTheFallback)
{
  FakeDetector det{{{tag(7)}, {}}, {}};
  const auto r = tag_preprocess::process_frame(test_gray(), det.fn());
  EXPECT_FALSE(r.target);
  EXPECT_FALSE(r.adaptive);
  EXPECT_EQ(det.seen.size(), 2u);
}

TEST(ProcessFrame, FallbackCanBeSwitchedOff)
{
  FakeDetector det{{{}, {tag(0)}}, {}};
  tag_preprocess::Options opt;
  opt.adaptive_fallback = false;
  const auto r = tag_preprocess::process_frame(test_gray(), det.fn(), opt);
  EXPECT_FALSE(r.target);
  EXPECT_EQ(det.seen.size(), 1u);
}

TEST(ProcessFrame, ClaheChangesTheImageTheDetectorSees)
{
  FakeDetector det{{{tag(0)}}, {}};
  const cv::Mat gray = test_gray();
  tag_preprocess::Options opt;
  opt.clahe = true;
  tag_preprocess::process_frame(gray, det.fn(), opt);
  ASSERT_EQ(det.seen.size(), 1u);
  EXPECT_EQ(cv::countNonZero(det.seen[0] != tag_preprocess::apply_clahe(gray)), 0);
  EXPECT_GT(cv::countNonZero(det.seen[0] != gray), 0);
}
