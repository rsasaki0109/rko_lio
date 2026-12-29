/*
 * MIT License
 *
 * Copyright (c) 2026 Sasaki
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
#include "rko_lio/core/gravity_alignment.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

using Catch::Matchers::WithinAbs;
using rko_lio::core::OwnAcceleration;

TEST_CASE("Gravity alignment: braking to a stop is no tilt", "[gravity_alignment]") {
  constexpr double kGravity = 9.81;
  OwnAcceleration own;
  Eigen::Vector3d with = Eigen::Vector3d::Zero(), without = Eigen::Vector3d::Zero();
  constexpr int kScans = 200;
  own.update(Eigen::Vector3d(11.0, 0.0, 0.0), 0.1);
  for (int i = 1; i <= kScans; ++i) {
    const Eigen::Vector3d velocity(std::max(0.0, 11.0 - 0.2 * i), 0.0, 0.0); // 2 m/s^2
    const Eigen::Vector3d accelerometer(velocity.x() > 0.0 ? -2.0 : 0.0, 0.0, kGravity);
    without += accelerometer / kScans;
    with += (accelerometer - own.update(velocity, 0.1)) / kScans;
  }
  const auto tilt_deg = [&](const Eigen::Vector3d& mean) {
    const auto alignment = rko_lio::core::compute_gravity_alignment_correction(mean, kGravity, 0.05, 1.0, 0.785);
    REQUIRE(alignment.valid);
    return alignment.tilt_rad * 180.0 / M_PI;
  };
  REQUIRE(tilt_deg(without) > 3.0);
  REQUIRE_THAT(tilt_deg(with), WithinAbs(0.0, 0.1));
}

TEST_CASE("Gravity alignment: the own acceleration survives a turn of the world frame", "[gravity_alignment]") {
  OwnAcceleration own;
  const Eigen::Vector3d velocity(10.0, 0.0, 0.0);
  REQUIRE(own.update(velocity, 0.1).isZero()); // nothing to compare with
  const Sophus::SO3d turn = Sophus::SO3d::rotY(0.05);
  own.rotate(turn);
  REQUIRE(own.update(turn * velocity, 0.1).norm() < 1e-9);
  own.reset();
  REQUIRE(own.update(Eigen::Vector3d::Zero(), 0.1).isZero());
}

TEST_CASE("Gravity alignment: the gyro bias is what registration and levelling undo", "[gravity_alignment]") {
  // The gyro turns the pose by its bias; the map holds it, but pulls the pitch by 0.1 deg/s, which the
  // levelling takes back. Only the bias may be learned, and no yaw.
  const Eigen::Vector3d bias(5e-3, -3e-3, 4e-3);
  const Sophus::SO3d pull = Sophus::SO3d::rotX(0.01 * M_PI / 180.0);
  Eigen::Vector3d estimate = Eigen::Vector3d::Zero();
  const Sophus::SO3d pose = Sophus::SO3d::rotZ(0.7);
  for (int i = 0; i < 1000; ++i) {
    const Sophus::SO3d predicted = pose * Sophus::SO3d::exp((bias - estimate) * 0.1);
    const Sophus::SO3d registered = pose * pull;
    const Sophus::SO3d levelled = registered * pull.inverse();
    estimate -= rko_lio::core::gyro_bias_step(predicted, levelled, 20.0);
  }
  REQUIRE_THAT(estimate.x(), WithinAbs(bias.x(), 1e-4));
  REQUIRE_THAT(estimate.y(), WithinAbs(bias.y(), 1e-4));
  REQUIRE_THAT(estimate.z(), WithinAbs(0.0, 1e-6));
}
