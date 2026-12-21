/************************************************************************************************
  Composable ROS 2 node for a RoboSense lidar, built on rs_driver directly (no NodeManager, no
  rslidar_msg). Publishes each frame on "points_raw" as x, y, z, intensity (float32), ring (uint16),
  time (float32, seconds relative to the cloud stamp, which is the frame's last point), NaN points
  dropped, as unique_ptr so intra-process subscribers in the same container share it. With
  imu_port set, the lidar's IMU goes out on "imu" in m/s^2 and rad/s, rotated into the point frame
  with the IMU extrinsic the lidar reports in its DIFOP packets.
  Optional per-ring range offsets (range_offsets, meters, subtracted along each beam) and deskew
  (rotation from the IMU gyro, translation from deskew_velocity_topic), as in the Hesai driver.
************************************************************************************************/
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Geometry>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <rs_driver/api/lidar_driver.hpp>
#include <rs_driver/msg/point_cloud_msg.hpp>
#include <rs_driver/utility/sync_queue.hpp>

#include "scan_deskew.hpp"

namespace rslidar_sdk
{

using namespace robosense::lidar;
using RsCloud = PointCloudT<PointXYZIRT>;

struct CloudPoint
{
  float x;
  float y;
  float z;
  float intensity;
  uint16_t ring;
  uint16_t padding;
  float time;
};
static_assert(sizeof(CloudPoint) == 24, "CloudPoint is the published point_step");

constexpr double STANDARD_GRAVITY = 9.80665;

builtin_interfaces::msg::Time ToStamp(double seconds)
{
  builtin_interfaces::msg::Time stamp;
  stamp.sec = static_cast<int32_t>(std::floor(seconds));
  stamp.nanosec = static_cast<uint32_t>(std::round((seconds - std::floor(seconds)) * 1e9));
  if (stamp.nanosec >= 1000000000u) {
    stamp.sec += 1;
    stamp.nanosec -= 1000000000u;
  }
  return stamp;
}

std::unique_ptr<sensor_msgs::msg::PointCloud2> EmptyCloud(const std::string& frame_id, double stamp, size_t capacity)
{
  using sensor_msgs::msg::PointField;
  auto field = [](const char* name, uint32_t offset, uint8_t datatype) {
    PointField f;
    f.name = name;
    f.offset = offset;
    f.datatype = datatype;
    f.count = 1;
    return f;
  };
  auto cloud = std::make_unique<sensor_msgs::msg::PointCloud2>();
  cloud->header.frame_id = frame_id;
  cloud->header.stamp = ToStamp(stamp);
  cloud->fields = {field("x", offsetof(CloudPoint, x), PointField::FLOAT32),
                   field("y", offsetof(CloudPoint, y), PointField::FLOAT32),
                   field("z", offsetof(CloudPoint, z), PointField::FLOAT32),
                   field("intensity", offsetof(CloudPoint, intensity), PointField::FLOAT32),
                   field("ring", offsetof(CloudPoint, ring), PointField::UINT16),
                   field("time", offsetof(CloudPoint, time), PointField::FLOAT32)};
  cloud->height = 1;
  cloud->point_step = sizeof(CloudPoint);
  cloud->is_bigendian = false;
  cloud->is_dense = true;
  cloud->data.resize(capacity * sizeof(CloudPoint));
  return cloud;
}

class RslidarComponent : public rclcpp::Node
{
public:
  explicit RslidarComponent(const rclcpp::NodeOptions& options)
  : rclcpp::Node("rslidar_sdk_node", options)
  {
    frame_id_ = declare_parameter<std::string>("frame_id", "rslidar");
    const RSDriverParam param = DriverParam();
    for (double offset : declare_parameter<std::vector<double>>("range_offsets", std::vector<double>{})) {
      range_offsets_.push_back(static_cast<float>(offset));
    }
    deskew_ = declare_parameter<bool>("deskew", false);
    const std::string velocity_topic = declare_parameter<std::string>("deskew_velocity_topic", "");
    if (deskew_ && param.input_param.imu_port == 0) {
      RCLCPP_WARN(get_logger(), "deskew needs the lidar's gyro (imu_port), not deskewing");
      deskew_ = false;
    }
    if (deskew_ && !velocity_topic.empty()) {
      tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
      // Not static only: the base frame the wheels report in (base_footprint_tilted) hangs off a dynamic IMU-tilt transform
      tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_, this, false);
      velocity_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        velocity_topic, rclcpp::SensorDataQoS(), [this](nav_msgs::msg::Odometry::ConstSharedPtr odom) {
          std::lock_guard<std::mutex> lock(velocity_mutex_);
          base_velocity_ = Eigen::Vector3d(odom->twist.twist.linear.x, odom->twist.twist.linear.y, odom->twist.twist.linear.z);
          base_frame_ = odom->child_frame_id;
          velocity_time_ = rclcpp::Time(odom->header.stamp).seconds();
        });
    }

    cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("points_raw", rclcpp::SensorDataQoS());
    if (param.input_param.imu_port != 0) {
      imu_pub_ = create_publisher<sensor_msgs::msg::Imu>("imu", rclcpp::SensorDataQoS());
    }

    driver_.regPointCloudCallback([this]() { return FreeCloud(); }, [this](std::shared_ptr<RsCloud> cloud) { clouds_.push(cloud); });
    driver_.regExceptionCallback([this](const Error& error) { OnDriverError(error); });
    if (imu_pub_) {
      driver_.regImuDataCallback([this]() { return FreeImu(); }, [this](const std::shared_ptr<ImuData>& imu) { imus_.push(imu); });
    }
    if (!driver_.init(param)) {
      throw std::runtime_error("RoboSense driver failed to initialize (lidar_type, ports in use?)");
    }
    cloud_thread_ = std::thread([this]() { PublishClouds(); });
    if (imu_pub_) {
      imu_thread_ = std::thread([this]() { PublishImus(); });
    }
    driver_.start();
  }

  ~RslidarComponent() override
  {
    driver_.stop();
    stopping_ = true;
    if (cloud_thread_.joinable()) {
      cloud_thread_.join();
    }
    if (imu_thread_.joinable()) {
      imu_thread_.join();
    }
  }

private:
  RSDriverParam DriverParam()
  {
    RSDriverParam param;
    param.lidar_type = strToLidarType(declare_parameter<std::string>("lidar_type", "RSAIRY"));
    param.input_type = InputType::ONLINE_LIDAR;
    param.frame_id = frame_id_;
    param.input_param.msop_port = static_cast<uint16_t>(declare_parameter<int>("msop_port", 6699));
    param.input_param.difop_port = static_cast<uint16_t>(declare_parameter<int>("difop_port", 7788));
    param.input_param.imu_port = static_cast<uint16_t>(declare_parameter<int>("imu_port", 0));
    param.input_param.host_address = declare_parameter<std::string>("host_address", "0.0.0.0");
    param.input_param.group_address = declare_parameter<std::string>("group_address", "0.0.0.0");
    param.input_param.socket_recv_buf = static_cast<uint32_t>(declare_parameter<int>("socket_recv_buf", 4 * 1024 * 1024));
    param.decoder_param.min_distance = static_cast<float>(declare_parameter<double>("min_distance", 0.1));
    param.decoder_param.max_distance = static_cast<float>(declare_parameter<double>("max_distance", 60.0));
    param.decoder_param.use_lidar_clock = declare_parameter<bool>("use_lidar_clock", true);
    param.decoder_param.start_angle = static_cast<float>(declare_parameter<double>("start_angle", 0.0));
    param.decoder_param.end_angle = static_cast<float>(declare_parameter<double>("end_angle", 360.0));
    param.decoder_param.split_angle = static_cast<float>(declare_parameter<double>("split_angle", 0.0));
    param.decoder_param.dense_points = false;
    param.decoder_param.ts_first_point = false;
    param.print();
    return param;
  }

  std::shared_ptr<RsCloud> FreeCloud()
  {
    std::shared_ptr<RsCloud> cloud = free_clouds_.pop();
    return cloud ? cloud : std::make_shared<RsCloud>();
  }

  std::shared_ptr<ImuData> FreeImu()
  {
    std::shared_ptr<ImuData> imu = free_imus_.pop();
    return imu ? imu : std::make_shared<ImuData>();
  }

  void PublishClouds()
  {
    while (!stopping_) {
      std::shared_ptr<RsCloud> cloud = clouds_.popWait(100000);
      if (!cloud) {
        continue;
      }
      cloud_pub_->publish(ToCloud(*cloud));
      free_clouds_.push(cloud);
    }
  }

  // Range offsets taken off along each beam, then, when deskewing, every point moved to the sensor pose at the stamp (last point)
  std::unique_ptr<sensor_msgs::msg::PointCloud2> ToCloud(const RsCloud& in)
  {
    auto cloud = EmptyCloud(frame_id_, in.timestamp, in.points.size());
    double start_time = in.timestamp;
    for (const PointXYZIRT& point : in.points) {
      start_time = std::min(start_time, point.timestamp);
    }
    const bool deskew = PrepareDeskew(start_time, in.timestamp);
    size_t count = 0;
    for (const PointXYZIRT& point : in.points) {
      if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
        continue;
      }
      CloudPoint out{point.x, point.y, point.z, static_cast<float>(point.intensity), point.ring, 0,
                     static_cast<float>(point.timestamp - in.timestamp)};
      TakeOffRangeOffset(out);
      if (deskew) {
        scan_deskew_.Apply(point.timestamp, out.x, out.y, out.z);
      }
      std::memcpy(cloud->data.data() + count * sizeof(CloudPoint), &out, sizeof(out));
      ++count;
    }
    cloud->data.resize(count * sizeof(CloudPoint));
    cloud->width = static_cast<uint32_t>(count);
    cloud->row_step = cloud->width * cloud->point_step;
    return cloud;
  }

  void TakeOffRangeOffset(CloudPoint& point) const
  {
    if (point.ring >= range_offsets_.size()) {
      return;
    }
    const float range = std::sqrt(point.x * point.x + point.y * point.y + point.z * point.z);
    if (range <= 0.0f) {
      return;
    }
    const float scale = (range - range_offsets_[point.ring]) / range;
    point.x *= scale;
    point.y *= scale;
    point.z *= scale;
  }

  void PublishImus()
  {
    while (!stopping_) {
      std::shared_ptr<ImuData> imu = imus_.popWait(100000);
      if (!imu) {
        continue;
      }
      Eigen::Quaterniond lidar_from_imu;
      if (LidarFromImu(lidar_from_imu)) {
        PublishImu(*imu, lidar_from_imu);
      }
      imu->state = false;
      free_imus_.push(imu);
    }
  }

  // The IMU's rotation into the point frame, from the lidar's DIFOP packets; false until the first one is decoded.
  // An Airy reports a 180 deg turn, its own inverse, so the direction of the quaternion cannot be told from that unit
  bool LidarFromImu(Eigen::Quaterniond& lidar_from_imu)
  {
    if (!have_imu_extrinsic_) {
      DeviceInfo info;
      if (!driver_.getDeviceInfo(info)) {
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000, "holding back the IMU until the lidar reports its IMU extrinsic");
        return false;
      }
      Eigen::Quaterniond q(info.qw, info.qx, info.qy, info.qz);
      if (!(q.norm() > 0.9 && q.norm() < 1.1)) {
        RCLCPP_WARN(get_logger(), "IMU extrinsic quaternion (%f %f %f %f) is not a rotation, using identity", info.qx, info.qy, info.qz,
                    info.qw);
        q = Eigen::Quaterniond::Identity();
      }
      imu_extrinsic_ = q.normalized();
      have_imu_extrinsic_ = true;
      RCLCPP_INFO(get_logger(), "IMU extrinsic from the lidar: q (x %.4f y %.4f z %.4f w %.4f)", imu_extrinsic_.x(), imu_extrinsic_.y(),
                  imu_extrinsic_.z(), imu_extrinsic_.w());
    }
    lidar_from_imu = imu_extrinsic_;
    return true;
  }

  void PublishImu(const ImuData& imu, const Eigen::Quaterniond& lidar_from_imu)
  {
    const Eigen::Vector3d rate =
      lidar_from_imu * Eigen::Vector3d(imu.angular_velocity_x, imu.angular_velocity_y, imu.angular_velocity_z);
    // rs_driver reports acceleration in g
    const Eigen::Vector3d acceleration =
      lidar_from_imu * Eigen::Vector3d(imu.linear_acceleration_x, imu.linear_acceleration_y, imu.linear_acceleration_z) * STANDARD_GRAVITY;
    if (deskew_) {
      std::lock_guard<std::mutex> lock(deskew_mutex_);
      scan_deskew_.AddGyro(imu.timestamp, rate);
    }
    auto msg = std::make_unique<sensor_msgs::msg::Imu>();
    msg->header.frame_id = frame_id_;
    msg->header.stamp = ToStamp(imu.timestamp);
    msg->orientation_covariance[0] = -1.0;
    msg->angular_velocity.x = rate.x();
    msg->angular_velocity.y = rate.y();
    msg->angular_velocity.z = rate.z();
    msg->linear_acceleration.x = acceleration.x();
    msg->linear_acceleration.y = acceleration.y();
    msg->linear_acceleration.z = acceleration.z();
    imu_pub_->publish(std::move(msg));
  }

  bool PrepareDeskew(double start_time, double end_time)
  {
    if (!deskew_) {
      return false;
    }
    const Eigen::Vector3d velocity = SensorVelocity(start_time, end_time);
    std::lock_guard<std::mutex> lock(deskew_mutex_);
    if (scan_deskew_.Prepare(start_time, end_time, velocity)) {
      return true;
    }
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "not deskewing: the lidar's gyro does not cover the scan");
    return false;
  }

  // The lidar's velocity in its own frame from the base's wheel velocity and the gyro turn rate, or zero without a recent velocity
  Eigen::Vector3d SensorVelocity(double start_time, double end_time)
  {
    if (!tf_buffer_) {
      return Eigen::Vector3d::Zero();
    }
    Eigen::Vector3d base_velocity;
    std::string base_frame;
    {
      std::lock_guard<std::mutex> lock(velocity_mutex_);
      if (base_frame_.empty() || std::abs(end_time - velocity_time_) > 0.2) {
        return Eigen::Vector3d::Zero();
      }
      base_velocity = base_velocity_;
      base_frame = base_frame_;
    }
    Eigen::Vector3d sensor_rate;
    {
      std::lock_guard<std::mutex> lock(deskew_mutex_);
      sensor_rate = scan_deskew_.MeanRate(start_time, end_time);
    }
    try {
      const auto t = tf_buffer_->lookupTransform(base_frame, frame_id_, tf2::TimePointZero).transform;
      const Eigen::Quaterniond base_from_sensor(t.rotation.w, t.rotation.x, t.rotation.y, t.rotation.z);
      const Eigen::Vector3d sensor_in_base(t.translation.x, t.translation.y, t.translation.z);
      const Eigen::Vector3d base_rate = base_from_sensor * sensor_rate;
      return base_from_sensor.inverse() * (base_velocity + base_rate.cross(sensor_in_base));
    } catch (const tf2::TransformException& ex) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "deskew without translation: %s", ex.what());
      return Eigen::Vector3d::Zero();
    }
  }

  void OnDriverError(const Error& error)
  {
    if (error.error_code_type == ErrCodeType::INFO_CODE) {
      RCLCPP_INFO(get_logger(), "%s", error.toString().c_str());
    } else {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "%s", error.toString().c_str());
    }
  }

  std::string frame_id_;
  std::vector<float> range_offsets_;
  bool deskew_ = false;
  std::mutex deskew_mutex_;
  ScanDeskew scan_deskew_;
  bool have_imu_extrinsic_ = false;
  Eigen::Quaterniond imu_extrinsic_ = Eigen::Quaterniond::Identity();
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr velocity_sub_;
  std::mutex velocity_mutex_;
  Eigen::Vector3d base_velocity_ = Eigen::Vector3d::Zero();
  std::string base_frame_;
  double velocity_time_ = 0.0;
  LidarDriver<RsCloud> driver_;
  SyncQueue<std::shared_ptr<RsCloud>> free_clouds_;
  SyncQueue<std::shared_ptr<RsCloud>> clouds_;
  SyncQueue<std::shared_ptr<ImuData>> free_imus_;
  SyncQueue<std::shared_ptr<ImuData>> imus_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu_pub_;
  std::thread cloud_thread_;
  std::thread imu_thread_;
  std::atomic<bool> stopping_{false};
};

}  // namespace rslidar_sdk

RCLCPP_COMPONENTS_REGISTER_NODE(rslidar_sdk::RslidarComponent)
