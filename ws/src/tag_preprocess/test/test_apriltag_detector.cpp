// The AprilTag wrapper on rendered tag36h11 tags, alone and through the full frame pipeline.
#include <gtest/gtest.h>

#include <algorithm>

#include <apriltag.h>
#include <tag36h11.h>
#include <opencv2/imgproc.hpp>

#include "tag_preprocess/apriltag_detector.hpp"
#include "tag_preprocess/preprocess.hpp"

namespace
{

constexpr int kScale = 16;  // pixels per tag cell: the black square (8 cells) is 128 px wide

// White canvas with tag `id` drawn so that its black square's top-left corner is at (x, y).
void draw_tag(cv::Mat & canvas, int id, int x, int y)
{
  apriltag_family_t * family = tag36h11_create();
  image_u8_t * im = apriltag_to_image(family, static_cast<uint32_t>(id));
  const cv::Mat cells(im->height, im->width, CV_8UC1, im->buf, im->stride);
  cv::Mat big;
  cv::resize(cells, big, cv::Size(), kScale, kScale, cv::INTER_NEAREST);
  const int border = (family->total_width - family->width_at_border) / 2 * kScale;
  big.copyTo(canvas(cv::Rect(x - border, y - border, big.cols, big.rows)));
  image_u8_destroy(im);
  tag36h11_destroy(family);
}

cv::Mat blank(int w = 640, int h = 480)
{
  return cv::Mat(h, w, CV_8UC1, cv::Scalar(255));
}

}  // namespace

TEST(AprilTagDetector, FindsARenderedTagWithItsCentreAndSize)
{
  cv::Mat img = blank();
  draw_tag(img, 0, 256, 176);  // black square spans x 256..384, y 176..304: centre (320, 240)
  tag_preprocess::AprilTagDetector detector;
  const auto tags = detector.detect(img);
  ASSERT_EQ(tags.size(), 1u);
  EXPECT_EQ(tags[0].id, 0);
  EXPECT_NEAR(tags[0].center.x, 320.0, 1.0);
  EXPECT_NEAR(tags[0].center.y, 240.0, 1.0);
  EXPECT_NEAR(tag_preprocess::tag_width(tags[0].corners), 128.0, 1.5);
}

TEST(AprilTagDetector, FindsSeveralTags)
{
  cv::Mat img = blank();
  draw_tag(img, 1, 40, 176);
  draw_tag(img, 2, 472, 176);
  tag_preprocess::AprilTagDetector detector;
  auto tags = detector.detect(img);
  ASSERT_EQ(tags.size(), 2u);
  std::sort(tags.begin(), tags.end(), [](const auto & a, const auto & b) {return a.id < b.id;});
  EXPECT_EQ(tags[0].id, 1);
  EXPECT_EQ(tags[1].id, 2);
  EXPECT_LT(tags[0].center.x, tags[1].center.x);
}

TEST(AprilTagDetector, EmptyImageHasNoTags)
{
  tag_preprocess::AprilTagDetector detector;
  EXPECT_TRUE(detector.detect(blank()).empty());
}

TEST(AprilTagDetector, WorksOnARegionOfInterest)
{
  cv::Mat img = blank(800, 600);
  draw_tag(img, 0, 336, 236);
  const cv::Mat roi = img(cv::Rect(80, 60, 640, 480));  // not continuous: row step 800
  ASSERT_FALSE(roi.isContinuous());
  tag_preprocess::AprilTagDetector detector;
  const auto tags = detector.detect(roi);
  ASSERT_EQ(tags.size(), 1u);
  EXPECT_NEAR(tags[0].center.x, 320.0, 1.0);
}

TEST(Pipeline, CentreTagChosenFromARealFrame)
{
  cv::Mat img = blank();
  draw_tag(img, 2, 40, 176);
  draw_tag(img, 0, 256, 176);
  tag_preprocess::AprilTagDetector detector;
  const auto r = tag_preprocess::process_frame(img, [&](const cv::Mat & m) {return detector.detect(m);});
  ASSERT_TRUE(r.target);
  EXPECT_EQ(r.target->tag.id, 0);
  EXPECT_FALSE(r.adaptive);
  EXPECT_NEAR(r.target->aim_x(), 320.0, 1.0);
}

TEST(Pipeline, SideTagAimIsShiftedToTheCentreLine)
{
  cv::Mat img = blank();
  draw_tag(img, 1, 100, 176);  // centre x 164
  tag_preprocess::AprilTagDetector detector;
  const auto r = tag_preprocess::process_frame(img, [&](const cv::Mat & m) {return detector.detect(m);});
  ASSERT_TRUE(r.target);
  EXPECT_EQ(r.target->tag.id, 1);
  EXPECT_NEAR(r.target->aim_x(), 164.0 + tag_preprocess::kSideTagCenterOffsetPx, 1.0);
}
