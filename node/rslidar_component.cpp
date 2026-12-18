/************************************************************************************************
  Composable ROS 2 node for a RoboSense lidar, built on rs_driver directly (no NodeManager, no
  rslidar_msg). Publishes each frame on "points_raw" as x, y, z, intensity (float32), ring (uint16),
  time (float32, seconds relative to the cloud stamp, which is the frame's last point), NaN points
  dropped, as unique_ptr so intra-process subscribers in the same container share it. With
  imu_port set, the lidar's IMU goes out on "imu" in m/s^2 and rad/s.
************************************************************************************************/
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <rs_driver/api/lidar_driver.hpp>
#include <rs_driver/msg/point_cloud_msg.hpp>
#include <rs_driver/utility/sync_queue.hpp>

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

std::unique_ptr<sensor_msgs::msg::PointCloud2> ToCloud(const RsCloud& in, const std::string& frame_id)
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
  cloud->header.stamp = ToStamp(in.timestamp);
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
  cloud->data.resize(in.points.size() * sizeof(CloudPoint));

  size_t count = 0;
  for (const PointXYZIRT& point : in.points) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
      continue;
    }
    const CloudPoint out{point.x, point.y, point.z, static_cast<float>(point.intensity), point.ring, 0,
                         static_cast<float>(point.timestamp - in.timestamp)};
    std::memcpy(cloud->data.data() + count * sizeof(CloudPoint), &out, sizeof(out));
    ++count;
  }
  cloud->data.resize(count * sizeof(CloudPoint));
  cloud->width = static_cast<uint32_t>(count);
  cloud->row_step = cloud->width * cloud->point_step;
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
      cloud_pub_->publish(ToCloud(*cloud, frame_id_));
      free_clouds_.push(cloud);
    }
  }

  void PublishImus()
  {
    while (!stopping_) {
      std::shared_ptr<ImuData> imu = imus_.popWait(100000);
      if (!imu) {
        continue;
      }
      auto msg = std::make_unique<sensor_msgs::msg::Imu>();
      msg->header.frame_id = frame_id_;
      msg->header.stamp = ToStamp(imu->timestamp);
      msg->orientation_covariance[0] = -1.0;
      msg->angular_velocity.x = imu->angular_velocity_x;
      msg->angular_velocity.y = imu->angular_velocity_y;
      msg->angular_velocity.z = imu->angular_velocity_z;
      // rs_driver reports acceleration in g
      msg->linear_acceleration.x = imu->linear_acceleration_x * STANDARD_GRAVITY;
      msg->linear_acceleration.y = imu->linear_acceleration_y * STANDARD_GRAVITY;
      msg->linear_acceleration.z = imu->linear_acceleration_z * STANDARD_GRAVITY;
      imu_pub_->publish(std::move(msg));
      imu->state = false;
      free_imus_.push(imu);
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
