// ROS 2 node: the bed follower's camera front-end in C++.
//
// Subscribes to the follow camera, converts each frame to grayscale (optionally CLAHE), detects tag36h11 tags with
// an adaptive-threshold fallback, keeps only the leader's tags (IDs 0, 1, 2; centre first) and publishes
//   ~/target  vision_msgs/Detection2DArray: zero or one detection; bbox centre = aim point (side-tag shift applied),
//             bbox size = tag width (px), results[0].hypothesis.class_id = tag ID, id = "raw" or "adaptive"
//   ~/image   sensor_msgs/Image (mono8): the image the target was found in (publish_image:=true)
//
//   ros2 run tag_preprocess tag_preprocess_node --ros-args -p use_sim_time:=true [-p clahe:=true]

#include <cstdint>
#include <memory>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

#include "tag_preprocess/apriltag_detector.hpp"
#include "tag_preprocess/preprocess.hpp"

namespace tag_preprocess
{
namespace
{

int cv_type_for(const std::string & encoding)
{
  if (encoding == "mono8") {
    return CV_8UC1;
  }
  if (encoding == "rgb8" || encoding == "bgr8") {
    return CV_8UC3;
  }
  if (encoding == "rgba8" || encoding == "bgra8") {
    return CV_8UC4;
  }
  return -1;
}

}  // namespace

class TagPreprocessNode : public rclcpp::Node
{
public:
  explicit TagPreprocessNode(const rclcpp::NodeOptions & node_options = rclcpp::NodeOptions())
  : Node("tag_preprocess", node_options)
  {
    const auto topic = declare_parameter<std::string>("image_topic", "/bed/follow_camera/image");
    options_.clahe = declare_parameter<bool>("clahe", false);
    options_.clahe_clip = declare_parameter<double>("clahe_clip", 2.0);
    options_.clahe_tile = static_cast<int>(declare_parameter<int64_t>("clahe_tile", 8));
    options_.adaptive_fallback = declare_parameter<bool>("adaptive_fallback", true);
    DetectorConfig config;
    config.threads = static_cast<int>(declare_parameter<int64_t>("threads", 2));
    detector_ = std::make_unique<AprilTagDetector>(config);

    target_pub_ = create_publisher<vision_msgs::msg::Detection2DArray>("~/target", 10);
    if (declare_parameter<bool>("publish_image", true)) {
      image_pub_ = create_publisher<sensor_msgs::msg::Image>("~/image", rclcpp::SensorDataQoS());
    }
    image_sub_ = create_subscription<sensor_msgs::msg::Image>(
      topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::Image::ConstSharedPtr msg) {on_image(*msg);});

    RCLCPP_INFO(
      get_logger(), "tag_preprocess on %s: CLAHE %s, adaptive fallback %s", topic.c_str(),
      options_.clahe ? "on" : "off", options_.adaptive_fallback ? "on" : "off");
  }

private:
  void on_image(const sensor_msgs::msg::Image & msg)
  {
    const int type = cv_type_for(msg.encoding);
    if (type < 0) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000, "unsupported image encoding '%s'", msg.encoding.c_str());
      return;
    }
    if (msg.data.size() < static_cast<size_t>(msg.step) * msg.height) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "image smaller than step x height");
      return;
    }
    const cv::Mat view(
      static_cast<int>(msg.height), static_cast<int>(msg.width), type,
      const_cast<uint8_t *>(msg.data.data()), msg.step);
    const FrameResult result = process_frame(
      to_gray(view, msg.encoding), [this](const cv::Mat & image) {return detector_->detect(image);},
      options_);

    vision_msgs::msg::Detection2DArray out;
    out.header = msg.header;
    if (result.target) {
      const Target & target = *result.target;
      const double width = tag_width(target.tag.corners);
      vision_msgs::msg::Detection2D det;
      det.header = msg.header;
      det.id = result.adaptive ? "adaptive" : "raw";
      det.bbox.center.position.x = target.aim_x();
      det.bbox.center.position.y = target.tag.center.y;
      det.bbox.size_x = width;
      det.bbox.size_y = width;
      vision_msgs::msg::ObjectHypothesisWithPose hypothesis;
      hypothesis.hypothesis.class_id = std::to_string(target.tag.id);
      hypothesis.hypothesis.score = 1.0;
      det.results.push_back(hypothesis);
      out.detections.push_back(det);
    }
    target_pub_->publish(out);

    if (image_pub_) {
      const cv::Mat image = result.image.isContinuous() ? result.image : result.image.clone();
      sensor_msgs::msg::Image img;
      img.header = msg.header;
      img.height = static_cast<uint32_t>(image.rows);
      img.width = static_cast<uint32_t>(image.cols);
      img.encoding = "mono8";
      img.is_bigendian = 0;
      img.step = static_cast<uint32_t>(image.cols);
      img.data.assign(image.datastart, image.dataend);
      image_pub_->publish(img);
    }
  }

  Options options_;
  std::unique_ptr<AprilTagDetector> detector_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr target_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
};

}  // namespace tag_preprocess

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<tag_preprocess::TagPreprocessNode>());
  rclcpp::shutdown();
  return 0;
}
