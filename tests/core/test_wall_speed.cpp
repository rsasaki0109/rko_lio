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
#include "rko_lio/core/wall_speed.hpp"
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace {
using rko_lio::core::WallSpeed;
using rko_lio::core::WallSpeedConfig;

// A 16-beam LiDAR on a car in a tunnel with walls 4 m to each side. The walls' brightness changes
// every 0.4 m (`contrast`), and each beam has its own bias, which travels with the sensor.
class Tunnel {
public:
  explicit Tunnel(const double contrast) : _contrast(contrast) {
    std::mt19937 random(7);
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    for (float& t : _texture)
      t = unit(random);
    for (float& b : _bias)
      b = 30.0F * unit(random);
  }

  WallSpeed::Result scan(WallSpeed& walls, const double speed, const double registered) {
    std::vector<Eigen::Vector3d> points;
    std::vector<double> seconds;
    std::vector<float> intensities;
    for (int a = 0; a < 1800; ++a) {
      const double azimuth = a * 2.0 * M_PI / 1800.0, t = a * 0.1 / 1800.0;
      const double x = position + speed * t;
      for (int beam = 0; beam < 16; ++beam) {
        const double elevation = (2.0 * beam - 15.0) * M_PI / 180.0;
        const Eigen::Vector3d ray(std::cos(elevation) * std::cos(azimuth), std::cos(elevation) * std::sin(azimuth),
                                  std::sin(elevation));
        if (std::abs(ray.y()) < 0.15)
          continue;
        const Eigen::Vector3d p = ray * (4.0 / std::abs(ray.y()));
        const int patch = static_cast<int>(std::floor(((traffic ? 0.0 : x) + p.x()) / 0.4)) + 1000;
        const int side = p.y() > 0.0 ? 1 : 0;
        points.push_back(p);
        seconds.push_back(time + t);
        intensities.push_back(static_cast<float>(_contrast) * _texture[(2 * patch + side) % 4096] + _bias[beam]);
        if (invalid_intensities && a % 7 == 0)
          intensities.back() = std::numeric_limits<float>::quiet_NaN();
      }
    }
    position += speed * 0.1;
    time += 0.1;
    const double acceleration = (speed - _speed) / 0.1;
    _speed = speed;
    return walls.update(points, seconds, intensities, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity(),
                        Eigen::Vector3d::UnitX(), registered, acceleration, WallSpeedConfig{});
  }

  double position = 0.0, time = 0.0;
  bool invalid_intensities = false;
  bool traffic = false; // cars on both sides keep up with the car and hide the walls

private:
  double _contrast, _speed = 0.0;
  float _texture[4096], _bias[16];
};

TEST_CASE("Wall speed: a registration that agrees is left alone", "[wall_speed]") {
  Tunnel tunnel(20.0);
  tunnel.invalid_intensities = true; // must not spoil the mean
  WallSpeed walls;
  WallSpeed::Result result;
  for (int i = 0; i < 80; ++i)
    result = tunnel.scan(walls, 10.0, 10.0);
  REQUIRE(result.measured);
  REQUIRE_THAT(result.speed, Catch::Matchers::WithinAbs(10.0, 0.2));
  REQUIRE(walls.correction_count == 0U);
}

TEST_CASE("Wall speed: follows the walls through a stall", "[wall_speed]") {
  Tunnel tunnel(20.0);
  WallSpeed walls;
  for (int i = 0; i < 60; ++i)
    tunnel.scan(walls, 10.0, 10.0);
  double speed = 10.0;
  WallSpeed::Result result;
  for (int i = 0; i < 80; ++i) {
    speed += 0.05; // 0.5 m/s^2
    result = tunnel.scan(walls, speed, 0.0);
    if (i >= 15) {
      REQUIRE(result.correct);
      REQUIRE_THAT(result.speed, Catch::Matchers::WithinAbs(speed, 0.4));
    }
  }
  // The registration has recovered: hand back to it.
  for (int i = 0; i < 40; ++i)
    result = tunnel.scan(walls, speed, speed);
  REQUIRE_FALSE(result.correct);
  REQUIRE(walls.correction_count == 1U);
}

TEST_CASE("Wall speed: blank walls give no speed", "[wall_speed]") {
  Tunnel tunnel(0.0);
  WallSpeed walls;
  for (int i = 0; i < 60; ++i)
    tunnel.scan(walls, 10.0, 10.0);
  for (int i = 0; i < 60; ++i)
    REQUIRE_FALSE(tunnel.scan(walls, 10.0, 0.0).correct);
}

TEST_CASE("Wall speed: the car may stop", "[wall_speed]") {
  Tunnel tunnel(20.0);
  WallSpeed walls;
  for (int i = 0; i < 60; ++i)
    tunnel.scan(walls, 8.0, 8.0);
  for (int i = 0; i < 120; ++i) {
    const double speed = std::max(0.0, 8.0 - 0.2 * i); // 2 m/s^2
    REQUIRE_FALSE(tunnel.scan(walls, speed, speed).correct);
  }
}

TEST_CASE("Wall speed: follows a stop in the tunnel and the start after it", "[wall_speed]") {
  Tunnel tunnel(20.0);
  WallSpeed walls;
  for (int i = 0; i < 60; ++i)
    tunnel.scan(walls, 10.0, 10.0);
  // The registration stalls for good.
  for (int i = 0; i < 20; ++i)
    tunnel.scan(walls, 10.0, 0.0);
  double speed = 10.0;
  const auto drive = [&](const double acceleration, const int scans) {
    for (int i = 0; i < scans; ++i) {
      speed = std::clamp(speed + 0.1 * acceleration, 0.0, 10.0);
      const WallSpeed::Result result = tunnel.scan(walls, speed, 0.0);
      REQUIRE(result.correct);
      REQUIRE_THAT(result.speed, Catch::Matchers::WithinAbs(speed, 0.6));
    }
  };
  drive(-3.0, 40);
  drive(0.0, 80); // longer than the mean's 4 s
  drive(2.0, 80);
}

TEST_CASE("Wall speed: traffic that keeps up is not taken for a stop", "[wall_speed]") {
  Tunnel tunnel(20.0);
  WallSpeed walls;
  for (int i = 0; i < 60; ++i)
    tunnel.scan(walls, 5.0, 5.0);
  tunnel.traffic = true;
  for (int i = 0; i < 100; ++i)
    REQUIRE_FALSE(tunnel.scan(walls, 5.0, 5.0).correct);
}
} // namespace
