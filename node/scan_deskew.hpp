/************************************************************************************************
  Copyright (C) 2026 Simbe Robotics, Inc.
  All rights reserved.

  Copied from SimbeRobotics/hesai_ros_driver (src/manager/scan_deskew.hpp), so both lidars deskew the same way.
  Motion correction for one rotation of a spinning lidar: every point is moved to where it would
  have been seen from the sensor pose at the scan's last point. Rotation comes from the lidar's own
  gyro, integrated over the scan; translation from a sensor-frame velocity, when one is known.
************************************************************************************************/
#pragma once

#include <Eigen/Geometry>
#include <algorithm>
#include <deque>
#include <vector>

namespace rslidar_sdk
{

class ScanDeskew
{
public:
  // Gyro sample at time (seconds, the point clock) in rad/s, sensor frame
  void AddGyro(double time, const Eigen::Vector3d& rate)
  {
    gyro_.push_back({time, rate});
    while (gyro_.size() > 1 && gyro_.back().time - gyro_.front().time > kGyroHistorySeconds) gyro_.pop_front();
  }

  // Corrections for points taken in [start_time, end_time], expressed in the sensor frame at end_time; false (nothing applied)
  // when the gyro does not cover the scan
  bool Prepare(double start_time, double end_time, const Eigen::Vector3d& sensor_velocity)
  {
    ready_ = false;
    if (!(end_time > start_time) || gyro_.empty() || gyro_.front().time > start_time + kGyroMarginSeconds ||
        gyro_.back().time < end_time - kGyroMarginSeconds) {
      return false;
    }
    start_time_ = start_time;
    bin_seconds_ = (end_time - start_time) / (kBins - 1);
    rotations_.assign(kBins, Eigen::Matrix3f::Identity());
    offsets_.assign(kBins, Eigen::Vector3f::Zero());
    // Backwards from the reference: the frame at t - dt is the frame at t turned back by the rate over dt
    Eigen::Matrix3d reference_from_sensor = Eigen::Matrix3d::Identity();
    for (int bin = kBins - 2; bin >= 0; --bin) {
      const double t = start_time + (bin + 0.5) * bin_seconds_;
      const Eigen::Vector3d step = -RateAt(t) * bin_seconds_;
      if (step.norm() > 1e-12) reference_from_sensor = reference_from_sensor * Eigen::AngleAxisd(step.norm(), step.normalized()).toRotationMatrix();
      rotations_[bin] = reference_from_sensor.cast<float>();
      offsets_[bin] = (-sensor_velocity * (end_time - (start_time + bin * bin_seconds_))).cast<float>();
    }
    ready_ = true;
    return true;
  }

  // Mean gyro rate over [start_time, end_time], rad/s, sensor frame
  Eigen::Vector3d MeanRate(double start_time, double end_time) const
  {
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    int count = 0;
    for (const Sample& sample : gyro_) {
      if (sample.time >= start_time && sample.time <= end_time) {
        sum += sample.rate;
        ++count;
      }
    }
    return count > 0 ? Eigen::Vector3d(sum / count) : Eigen::Vector3d::Zero();
  }

  void Apply(double time, float& x, float& y, float& z) const
  {
    if (!ready_) return;
    const int bin = std::clamp(static_cast<int>((time - start_time_) / bin_seconds_ + 0.5), 0, kBins - 1);
    const Eigen::Vector3f moved = rotations_[bin] * Eigen::Vector3f(x, y, z) + offsets_[bin];
    x = moved.x();
    y = moved.y();
    z = moved.z();
  }

private:
  struct Sample
  {
    double time;
    Eigen::Vector3d rate;
  };

  // The sample at or before t, the first one before any
  Eigen::Vector3d RateAt(double t) const
  {
    auto after = std::upper_bound(gyro_.begin(), gyro_.end(), t, [](double time, const Sample& s) { return time < s.time; });
    return (after == gyro_.begin()) ? after->rate : std::prev(after)->rate;
  }

  static constexpr int kBins = 64;
  static constexpr double kGyroHistorySeconds = 1.0;
  static constexpr double kGyroMarginSeconds = 0.01;
  std::deque<Sample> gyro_;
  std::vector<Eigen::Matrix3f> rotations_;
  std::vector<Eigen::Vector3f> offsets_;
  double start_time_ = 0.0;
  double bin_seconds_ = 1.0;
  bool ready_ = false;
};

}  // namespace rslidar_sdk
