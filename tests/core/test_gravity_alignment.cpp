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
