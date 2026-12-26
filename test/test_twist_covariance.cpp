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

// TwistCovarianceConfig: the metric covariance of nav_msgs/Odometry's twist.

#include "rko_lio/driver/offline_driver.hpp"
#include <Eigen/Geometry>
#include <gtest/gtest.h>

namespace {
using RowMajor6d = Eigen::Matrix<double, 6, 6, Eigen::RowMajor>;

RowMajor6d twist_covariance(const rko_lio::core::State& state, const Sophus::SE3d& lidar2base, const double scale) {
  rko_lio::driver::TwistCovarianceConfig config;
  config.from_hessian = true;
  config.scale = scale;
  const std::array<double, 36> flat = rko_lio::driver::twist_covariance_from_state(state, lidar2base, config);
  return Eigen::Map<const RowMajor6d>(flat.data());
}

RowMajor6d fixed_covariance(const rko_lio::core::State& state, const double linear, const double angular) {
  rko_lio::driver::TwistCovarianceConfig config;
  config.stddev_linear = linear;
  config.stddev_angular = angular;
  const std::array<double, 36> flat = rko_lio::driver::twist_covariance_from_state(state, {}, config);
  return Eigen::Map<const RowMajor6d>(flat.data());
}

rko_lio::core::State state_with_hessian(const Eigen::Vector6d& information) {
  rko_lio::core::State state;
  rko_lio::core::IcpDiagnostics diagnostics;
  diagnostics.plane_computed = true;
  diagnostics.plane_correspondences = 100;
  diagnostics.plane_H = information.asDiagonal();
  diagnostics.interval_sec = 0.1;
  state.icp_diagnostics = diagnostics;
  return state;
}
} // namespace

TEST(TwistCovariance, ZeroWhenOff) {
  EXPECT_TRUE(twist_covariance(state_with_hessian(Eigen::Vector6d::Ones()), {}, 0.0).isZero(0.0));
}

TEST(TwistCovariance, ScalesTheInverseHessianByTheInterval) {
  Eigen::Vector6d information;
  information << 0.5, 0.25, 1.0, 10.0, 20.0, 40.0;
  const Eigen::Matrix6d expected = (1e-5 / 0.01 * information.cwiseInverse()).asDiagonal();
  EXPECT_TRUE(twist_covariance(state_with_hessian(information), {}, 1e-5).isApprox(expected, 1e-9));
}

TEST(TwistCovariance, WeakWorldDirectionIsReportedInTheBaseFrame) {
  Eigen::Vector6d information = Eigen::Vector6d::Ones();
  information(0) = 0.01; // the world x axis is weak
  rko_lio::core::State state = state_with_hessian(information);
  state.pose.so3() = Sophus::SO3d::rotZ(M_PI / 2.0); // the base's y axis points along -x of the world
  const RowMajor6d covariance = twist_covariance(state, {}, 1.0);
  EXPECT_NEAR(covariance(1, 1), 100.0 * 100.0, 1e-6);
  EXPECT_NEAR(covariance(0, 0), 100.0, 1e-6);
}

// The covariance at the base origin is that of the base's own motion for a random motion about the sensor.
TEST(TwistCovariance, LeverArmOfTheSensor) {
  Eigen::Vector6d information;
  information << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;
  rko_lio::core::State state = state_with_hessian(information);
  state.pose = Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(0.2, -0.3, 1.1)), Eigen::Vector3d(5.0, -2.0, 1.0));
  const Sophus::SE3d lidar2base(Sophus::SO3d::exp(Eigen::Vector3d(0.1, 0.0, 0.4)), Eigen::Vector3d(1.5, 0.3, 2.0));
  const Eigen::Vector3d sensor = (state.pose * lidar2base).translation();
  Eigen::Matrix6d expected = Eigen::Matrix6d::Zero();
  for (int k = 0; k < 6; ++k) {
    Eigen::Vector6d twist = Eigen::Vector6d::Zero();
    twist(k) = 1.0 / std::sqrt(information(k));
    Eigen::Vector6d base_twist;
    base_twist.head<3>() = state.pose.so3().inverse() *
                           (twist.head<3>() + twist.tail<3>().cross(state.pose.translation() - sensor));
    base_twist.tail<3>() = state.pose.so3().inverse() * twist.tail<3>();
    expected += base_twist * base_twist.transpose();
  }
  EXPECT_TRUE(twist_covariance(state, lidar2base, 0.01).isApprox(expected, 1e-9));
}

TEST(TwistCovariance, NoInformationIsALargeDiagonal) {
  const Eigen::Matrix6d fallback = 1e6 * Eigen::Matrix6d::Identity();
  EXPECT_TRUE(twist_covariance({}, {}, 1e-5).isApprox(fallback));
  rko_lio::core::State state = state_with_hessian(Eigen::Vector6d::Ones());
  state.icp_diagnostics->plane_correspondences = 0;
  EXPECT_TRUE(twist_covariance(state, {}, 1e-5).isApprox(fallback));
}

TEST(TwistCovariance, FixedWithoutTheHessian) {
  rko_lio::core::State state;
  state.icp_diagnostics = rko_lio::core::IcpDiagnostics{}; // registered, no point-to-plane Hessian
  Eigen::Vector6d expected;
  expected << 0.25, 0.25, 0.25, 0.01, 0.01, 0.01;
  EXPECT_TRUE(fixed_covariance(state, 0.5, 0.1).isApprox(Eigen::Matrix6d(expected.asDiagonal())));
  EXPECT_TRUE(fixed_covariance(state, 0.0, 0.0).isZero(0.0));
  // A scan that was not registered says nothing about the motion.
  EXPECT_TRUE(fixed_covariance({}, 0.5, 0.1).isApprox(1e6 * Eigen::Matrix6d::Identity()));
}

TEST(TwistCovariance, NeverZeroByDefault) {
  rko_lio::driver::TwistCovarianceConfig config;
  EXPECT_FALSE(config.is_zero());
  config.from_hessian = true;
  EXPECT_FALSE(config.is_zero());
  config.scale = 0.0;
  EXPECT_TRUE(config.is_zero());
}

TEST(TwistIntervalStart, IsThePreviousScansTime) {
  rko_lio::core::State state = state_with_hessian(Eigen::Vector6d::Ones());
  // Epoch times: the interval must come back to the nanosecond.
  const rko_lio::core::Nsec previous{1621218775722973600};
  state.time = previous + rko_lio::core::Nsec{100123457};
  state.icp_diagnostics->interval_sec = 0.100123457;
  EXPECT_EQ(rko_lio::driver::twist_interval_start(state), previous);
  state.icp_diagnostics.reset();
  EXPECT_FALSE(rko_lio::driver::twist_interval_start(state).has_value());
}
