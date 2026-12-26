// MIT License
//
// Copyright (c) 2025 Meher V.R. Malladi.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// LIO::forget_poses and OfflineDriver::stream_tum: a run that drops its old poses goes on exactly
// like one that keeps them, and its trajectory file has the same bytes.

#include "rko_lio/driver/offline_driver.hpp"
#include "synthetic_clouds.hpp"
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <unistd.h>
#include <vector>

using rko_lio::core::GRAVITY_MAG;
using rko_lio::core::LIO;
using rko_lio::core::Nsec;
using rko_lio::core::TimestampVector;
using rko_lio::driver::DriverConfig;
using rko_lio::driver::OfflineDriver;
using rko_lio::driver::OdometryOutput;
using rko_lio::driver::PointCloudView;
using rko_lio::driver::PointField;
using rko_lio::tests::make_hollow_cube;
namespace fs = std::filesystem;

namespace {
Nsec ns(const double s) { return Nsec(static_cast<int64_t>(std::llround(s * 1e9))); }

// The sensor sways along x: its position at t, and its acceleration.
double sway(const double t) { return 0.1 * (1.0 - std::cos(t)); }
double sway_acceleration(const double t) { return 0.1 * std::cos(t); }

rko_lio::core::Vector3dVector cube_seen_at(const double t) {
  auto cloud = make_hollow_cube();
  for (auto& point : cloud) point.x() -= sway(t);
  return cloud;
}

struct Directory {
  fs::path path;
  Directory() {
    static int count = 0;
    path = fs::temp_directory_path() / ("rko_lio_pose_history_" + std::to_string(::getpid()) + "_" + std::to_string(count++));
    fs::create_directories(path);
  }
  ~Directory() { fs::remove_all(path); }
  std::string operator/(const std::string& name) const { return (path / name).string(); }
};

std::string content(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(file), {}};
}

struct Run {
  std::vector<OdometryOutput> outputs;
  std::vector<std::string> warnings;
  std::string tum;
  std::size_t most_in_memory = 0;
};

Run drive(const std::string& write_path,
          const std::string& stream_path,
          const std::size_t block,
          const std::function<void(DriverConfig&)>& change = {},
          const std::function<void(int)>& before_scan = {}) {
  DriverConfig config;
  config.extrinsic_imu2base = {true, Sophus::SE3d()};
  config.extrinsic_lidar2base = {true, Sophus::SE3d()};
  config.imu_acceleration_unit = "mps2";
  config.lio.deskew = false;
  config.lio.initialization_phase = true;
  if (change) change(config);
  Run run;
  OfflineDriver driver(
      config, [&run](const OdometryOutput& output) { run.outputs.push_back(output); }, [](const std::string&) {},
      [&run](const std::string& text) { run.warnings.push_back(text); });
  if (!stream_path.empty()) driver.stream_tum(stream_path, block);
  for (int k = 1; k <= 60; ++k) {
    if (before_scan) before_scan(k);
    const double t = 0.1 * k;
    std::vector<float> data;
    for (const auto& point : cube_seen_at(t)) {
      for (int axis = 0; axis < 3; ++axis) data.push_back(static_cast<float>(point(axis)));
    }
    PointCloudView cloud;
    cloud.height = 1;
    cloud.width = static_cast<uint32_t>(data.size() / 3);
    cloud.point_step = 12;
    cloud.fields = {{"x", 0, PointField::FLOAT32, 1}, {"y", 4, PointField::FLOAT32, 1}, {"z", 8, PointField::FLOAT32, 1}};
    cloud.data = reinterpret_cast<const uint8_t*>(data.data());
    cloud.data_size = data.size() * sizeof(float);
    driver.add_lidar(cloud, ns(t));
    for (int i = 1; i <= 10; ++i) {
      const double at = t + 0.01 * i;
      driver.add_imu(ns(at), {sway_acceleration(at), 0.0, GRAVITY_MAG}, Eigen::Vector3d::Zero());
    }
    run.most_in_memory = std::max(run.most_in_memory, driver.lio().poses_with_timestamps.size());
  }
  driver.write_tum(write_path);
  run.tum = content(write_path);
  driver.write_tum(write_path); // again: the same file
  REQUIRE(content(write_path) == run.tum);
  return run;
}

void require_same(const Run& a, const Run& b) {
  REQUIRE(a.tum == b.tum);
  REQUIRE(a.outputs.size() == b.outputs.size());
  for (std::size_t i = 0; i < a.outputs.size(); ++i) {
    REQUIRE(a.outputs[i].time == b.outputs[i].time);
    REQUIRE(a.outputs[i].pose.matrix() == b.outputs[i].pose.matrix());
    REQUIRE(a.outputs[i].velocity == b.outputs[i].velocity);
  }
}
} // namespace

TEST_CASE("A streamed trajectory has the same bytes and poses", "[pose_history]") {
  const std::vector<std::function<void(DriverConfig&)>> options{
      [](DriverConfig&) {},
      [](DriverConfig& c) { c.lio.velocity_window_sec = 0.5; },
      [](DriverConfig& c) { c.lio.output_filter_position_sigma = 0.02; }};
  for (std::size_t i = 0; i < options.size(); ++i) {
    CAPTURE(i);
    Directory dir;
    std::ofstream(dir / "streamed.tum") << "left by an earlier run\n";
    const Run whole = drive(dir / "whole.tum", "", 0, options[i]);
    const Run streamed = drive(dir / "streamed.tum", dir / "streamed.tum", 8, options[i]);
    const Run elsewhere = drive(dir / "copy.tum", dir / "part.tum", 8, options[i]);
    REQUIRE(whole.outputs.size() > 50);
    REQUIRE(whole.most_in_memory > 50);
    REQUIRE(streamed.most_in_memory <= 16);
    REQUIRE(streamed.warnings == whole.warnings);
    require_same(whole, streamed);
    require_same(whole, elsewhere);
  }
}

TEST_CASE("Poses that cannot be written stay in memory", "[pose_history]") {
  Directory dir;
  const Run whole = drive(dir / "whole.tum", "", 0);
  // the directory never exists
  const Run never = drive(dir / "a.tum", dir / "missing/part.tum", 8);
  REQUIRE(never.warnings.size() == whole.warnings.size() + 1);
  REQUIRE(never.most_in_memory == whole.most_in_memory);
  require_same(whole, never);
  // it appears after a while
  const Run late = drive(dir / "b.tum", dir / "late/part.tum", 8, {}, [&dir](const int k) {
    if (k == 30) fs::create_directories(dir / "late");
  });
  REQUIRE(late.most_in_memory < 40);
  require_same(whole, late);
  // the file cannot grow for a while, and a part of a line is at its end afterwards
  const std::string part = dir / "part.tum";
  const Run hole = drive(dir / "c.tum", part, 8, {}, [&part](const int k) {
    if (k == 30) {
      fs::rename(part, part + ".away");
      fs::create_directory(part);
    }
    if (k == 50) {
      fs::remove(part);
      fs::rename(part + ".away", part);
      std::ofstream(part, std::ios::app) << "3.1 0.5";
    }
  });
  REQUIRE(hole.warnings.size() == whole.warnings.size() + 1);
  require_same(whole, hole);
}

TEST_CASE("Options that search every pose keep them", "[pose_history]") {
  Directory dir;
  const auto kidnap = [](DriverConfig& c) { c.lio.enable_kidnap_relocalization = true; };
  const Run whole = drive(dir / "whole.tum", "", 0, kidnap);
  const Run streamed = drive(dir / "streamed.tum", dir / "streamed.tum", 8, kidnap);
  REQUIRE(streamed.most_in_memory == whole.most_in_memory);
  require_same(whole, streamed);
}

TEST_CASE("The gravity of a moving start is the same when poses are dropped", "[pose_history]") {
  const auto run = [](const bool forget) {
    LIO::Config config;
    config.initialization_phase = true;
    config.initialization_max_gyro_rad_s = 0.02;
    config.moving_start_gravity_window_sec = 1.0;
    LIO lio(config);
    const Sophus::SO3d attitude = Sophus::SO3d::exp(Eigen::Vector3d(10.0 * M_PI / 180.0, 0.0, 0.0));
    const Eigen::Vector3d standing = attitude.inverse() * Eigen::Vector3d(0.0, 0.0, GRAVITY_MAG);
    const auto cloud = make_hollow_cube();
    for (int k = 1; k <= 35; ++k) {
      const double t = 0.1 * k;
      for (int i = 0; k > 1 && i < 10; ++i) {
        rko_lio::core::ImuControl imu;
        imu.time = ns(t - 0.09 + 0.01 * i);
        imu.acceleration = standing + (k == 2 ? Eigen::Vector3d(2.0, 0.0, 0.0) : Eigen::Vector3d(0.0, 0.0, 0.0));
        imu.angular_velocity = Eigen::Vector3d(0.0, 0.0, k == 2 ? 0.1 : 0.0);
        lio.add_imu_measurement(imu);
      }
      lio.register_scan(cloud, TimestampVector(cloud.size(), ns(t)));
      if (forget) lio.forget_poses(lio.poses_with_timestamps.size());
    }
    return lio;
  };
  const LIO kept = run(false);
  const LIO dropped = run(true);
  REQUIRE(kept.moving_start_gravity_tilt_deg > 5.0);
  REQUIRE(dropped.moving_start_gravity_tilt_deg == kept.moving_start_gravity_tilt_deg);
  REQUIRE(dropped.lidar_state.pose.matrix() == kept.lidar_state.pose.matrix());
  REQUIRE(kept.poses_with_timestamps.size() > 30);
  REQUIRE(dropped.poses_with_timestamps.size() == 1);
}

TEST_CASE("The distance from the start is measured from the first pose of the run", "[pose_history]") {
  // Steps of 0.3 m: the point-to-point terms start with the scan after 0.5 m, which is less than
  // that from any pose still in memory.
  const auto run = [](const bool forget, const double start_distance) {
    LIO::Config config;
    config.bump_image_registration = true;
    config.voxel_size = 0.1;
    config.bump_image_point_to_point_weight = 1.0;
    config.bump_image_point_to_point_start_distance = start_distance;
    LIO lio(config);
    const auto cloud = make_hollow_cube(0.1);
    for (int k = 0; k <= 3; ++k) {
      const double t = 0.1 + k;
      if (k > 0) {
        for (int i = 1; i <= 9; ++i) {
          rko_lio::core::ImuControl imu;
          imu.time = ns(t - 1.0 + 0.1 * i);
          imu.acceleration = {k == 1 ? 0.6 : 0.0, 0.0, GRAVITY_MAG};
          imu.angular_velocity.setZero();
          lio.add_imu_measurement(imu);
        }
      }
      rko_lio::core::Vector3dVector seen = cloud;
      for (auto& point : seen) point.x() -= 0.3 * k;
      lio.register_scan(seen, TimestampVector(seen.size(), ns(t)));
      if (forget) lio.forget_poses(lio.poses_with_timestamps.size());
    }
    return lio.lidar_state.pose.matrix();
  };
  const auto kept = run(false, 0.5);
  REQUIRE(kept != run(false, 100.0));
  REQUIRE(run(true, 0.5) == kept);
}
