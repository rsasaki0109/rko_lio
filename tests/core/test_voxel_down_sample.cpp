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

#include "rko_lio/core/voxel_down_sample.hpp"
#include <algorithm>
#include <random>
#include <catch2/catch_test_macros.hpp>
#include <set>
#include <tuple>
#include <vector>

using rko_lio::core::point_to_voxel;
using rko_lio::core::VoxelHash;
using rko_lio::core::voxel_down_sample;
using rko_lio::core::voxel_down_sample_centered;
using rko_lio::core::voxel_down_sample_legacy;
using rko_lio::core::voxel_down_sample_near_mean;
using rko_lio::core::voxel_down_sample_sorted;

namespace {
std::set<std::tuple<int, int, int>> as_voxel_set(const std::vector<Eigen::Vector3d>& points, double voxel_size) {
  std::set<std::tuple<int, int, int>> out;
  for (const auto& p : points) {
    out.emplace(static_cast<int>(std::floor(p.x() / voxel_size)),
                static_cast<int>(std::floor(p.y() / voxel_size)),
                static_cast<int>(std::floor(p.z() / voxel_size)));
  }
  return out;
}
} // namespace

TEST_CASE("voxel_down_sample: empty input -> empty output", "[voxel_down_sample]") {
  const std::vector<Eigen::Vector3d> empty;
  const auto result = voxel_down_sample(empty, 0.5);
  REQUIRE(result.empty());
}

TEST_CASE("voxel_down_sample: all points within one voxel -> 1 output", "[voxel_down_sample]") {
  const double voxel_size = 1.0;
  const std::vector<Eigen::Vector3d> points = {
      {0.1, 0.1, 0.1}, {0.2, 0.3, 0.4}, {0.5, 0.5, 0.5}, {0.99, 0.99, 0.99}};
  const auto result = voxel_down_sample(points, voxel_size);
  REQUIRE(result.size() == 1);
}

TEST_CASE("voxel_down_sample: N well-separated points -> N outputs", "[voxel_down_sample]") {
  const double voxel_size = 0.5;
  const std::vector<Eigen::Vector3d> points = {
      {0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, {0.0, 10.0, 0.0}, {0.0, 0.0, 10.0}, {10.0, 10.0, 10.0}};
  const auto result = voxel_down_sample(points, voxel_size);
  REQUIRE(result.size() == points.size());
}

TEST_CASE("voxel_down_sample: order independence", "[voxel_down_sample]") {
  const double voxel_size = 0.5;
  std::vector<Eigen::Vector3d> a = {{0.1, 0.1, 0.1}, {3.2, 1.1, 0.7}, {7.5, 4.5, 2.3}, {0.4, 0.4, 0.4}};
  std::vector<Eigen::Vector3d> b = a;
  std::reverse(b.begin(), b.end());

  const auto ra = voxel_down_sample(a, voxel_size);
  const auto rb = voxel_down_sample(b, voxel_size);

  // The picked representative may differ per voxel; the set of occupied voxels must not.
  REQUIRE(as_voxel_set(ra, voxel_size) == as_voxel_set(rb, voxel_size));
  REQUIRE(ra.size() == rb.size());
}

TEST_CASE("voxel_down_sample: doubling voxel size collapses points", "[voxel_down_sample]") {
  const std::vector<Eigen::Vector3d> points = {{0.1, 0.1, 0.1}, {0.7, 0.1, 0.1}};
  const auto small = voxel_down_sample(points, 0.5);
  const auto large = voxel_down_sample(points, 1.0);
  REQUIRE(small.size() == 2);
  REQUIRE(large.size() == 1);
}

TEST_CASE("voxel_down_sample_legacy: keeps the first representative per voxel", "[voxel_down_sample]") {
  const double voxel_size = 1.0;
  const std::vector<Eigen::Vector3d> points{{0.1, 0.1, 0.1}, {0.9, 0.9, 0.9}, {1.1, 0.1, 0.1}};
  const auto result = voxel_down_sample_legacy(points, voxel_size);
  const auto contains = [&](const Eigen::Vector3d& expected) {
    return std::any_of(result.begin(), result.end(), [&](const Eigen::Vector3d& actual) {
      return actual.isApprox(expected);
    });
  };

  REQUIRE(result.size() == 2);
  REQUIRE(contains(points[0]));
  REQUIRE_FALSE(contains(points[1]));
  REQUIRE(contains(points[2]));
}

TEST_CASE("voxel_down_sample_sorted: empty input -> empty output", "[voxel_down_sample_sorted]") {
  const std::vector<Eigen::Vector3d> empty;
  const auto result = voxel_down_sample_sorted(empty, 0.5);
  REQUIRE(result.empty());
}

TEST_CASE("voxel_down_sample_sorted: same occupied voxels as voxel_down_sample", "[voxel_down_sample_sorted]") {
  const double voxel_size = 0.5;
  const std::vector<Eigen::Vector3d> points = {{0.1, 0.1, 0.1}, {3.2, 1.1, 0.7}, {7.5, 4.5, 2.3},
                                               {0.4, 0.4, 0.4}, {3.3, 1.2, 0.8}, {-2.1, 5.6, -3.4}};
  const auto plain = voxel_down_sample(points, voxel_size);
  const auto sorted = voxel_down_sample_sorted(points, voxel_size);
  REQUIRE(plain.size() == sorted.size());
  REQUIRE(as_voxel_set(plain, voxel_size) == as_voxel_set(sorted, voxel_size));
}

TEST_CASE("voxel_down_sample_sorted: output is sorted by hash(voxel)", "[voxel_down_sample_sorted]") {
  const double voxel_size = 0.5;
  const double inv_voxel_size = 1.0 / voxel_size;
  // a spread of points across distinct voxels so the hash order isn't trivially monotonic in input order
  const std::vector<Eigen::Vector3d> points = {{0.1, 0.1, 0.1},  {3.2, 1.1, 0.7},  {7.5, 4.5, 2.3}, {-2.1, 5.6, -3.4},
                                               {1.7, -2.4, 4.0}, {-4.4, -4.4, 1.1}};
  const auto result = voxel_down_sample_sorted(points, voxel_size);
  REQUIRE(result.size() >= 2);
  const VoxelHash hasher{};
  for (std::size_t i = 1; i < result.size(); ++i) {
    REQUIRE(hasher(point_to_voxel(result[i - 1], inv_voxel_size)) <=
            hasher(point_to_voxel(result[i], inv_voxel_size)));
  }
}

TEST_CASE("voxel_down_sample_centered: keeps the point closest to each voxel centre", "[voxel_down_sample_centered]") {
  const double voxel_size = 1.0;
  // voxel (0,0,0) centre (0.5,0.5,0.5); voxel (2,0,0) centre (2.5,0.5,0.5)
  const std::vector<Eigen::Vector3d> points = {
      {0.05, 0.05, 0.05}, {2.9, 0.9, 0.9}, {0.45, 0.55, 0.5}, {0.9, 0.1, 0.2}, {2.5, 0.4, 0.6}};
  const auto result = voxel_down_sample_centered(points, voxel_size);
  REQUIRE(result.size() == 2);
  // voxels in first-seen order, each represented by its most central point
  REQUIRE(result[0].isApprox(Eigen::Vector3d(0.45, 0.55, 0.5)));
  REQUIRE(result[1].isApprox(Eigen::Vector3d(2.5, 0.4, 0.6)));
}

TEST_CASE("voxel_down_sample_centered: the representatives do not depend on the input order",
          "[voxel_down_sample_centered]") {
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> coordinate(-5.0, 5.0);
  std::vector<Eigen::Vector3d> points(2000);
  for (auto& p : points) p = {coordinate(rng), coordinate(rng), coordinate(rng)};
  const auto sorted_points = [](std::vector<Eigen::Vector3d> v) {
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
      return std::tie(a.x(), a.y(), a.z()) < std::tie(b.x(), b.y(), b.z());
    });
    return v;
  };
  const auto reference = sorted_points(voxel_down_sample_centered(points, 0.7));
  for (int trial = 0; trial < 3; ++trial) {
    std::shuffle(points.begin(), points.end(), rng);
    REQUIRE(sorted_points(voxel_down_sample_centered(points, 0.7)) == reference);
  }
  // one representative per occupied voxel, as the other samplers
  REQUIRE(as_voxel_set(reference, 0.7) == as_voxel_set(voxel_down_sample(points, 0.7), 0.7));
  REQUIRE(reference.size() == voxel_down_sample(points, 0.7).size());
}

TEST_CASE("voxel_down_sample_near_mean: keeps the point closest to the mean of each voxel",
          "[voxel_down_sample_near_mean]") {
  const double voxel_size = 1.0;
  // voxel (0,0,0): mean (0.3,0.25,0.35), nearest (0.25,0.3,0.35); (0.55,0.5,0.45) is nearest the centre;
  // voxel (2,0,0): a single point
  const std::vector<Eigen::Vector3d> points = {
      {0.1, 0.1, 0.1}, {2.9, 0.9, 0.9}, {0.25, 0.3, 0.35}, {0.55, 0.5, 0.45}, {0.3, 0.1, 0.5}};
  const auto result = voxel_down_sample_near_mean(points, voxel_size);
  REQUIRE(result.size() == 2);
  REQUIRE(result[0].isApprox(Eigen::Vector3d(0.25, 0.3, 0.35)));
  REQUIRE(result[1].isApprox(Eigen::Vector3d(2.9, 0.9, 0.9)));
  // the centred sampler would have picked the point nearest (0.5,0.5,0.5) instead
  REQUIRE(voxel_down_sample_centered(points, voxel_size)[0].isApprox(Eigen::Vector3d(0.55, 0.5, 0.45)));
}

TEST_CASE("voxel_down_sample_near_mean: the representatives do not depend on the input order",
          "[voxel_down_sample_near_mean]") {
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> coordinate(-5.0, 5.0);
  std::vector<Eigen::Vector3d> points(2000);
  for (auto& p : points)
    p = {coordinate(rng), coordinate(rng), coordinate(rng)};
  const auto sorted_points = [](std::vector<Eigen::Vector3d> v) {
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
      return std::tie(a.x(), a.y(), a.z()) < std::tie(b.x(), b.y(), b.z());
    });
    return v;
  };
  const auto reference = sorted_points(voxel_down_sample_near_mean(points, 0.7));
  for (int trial = 0; trial < 3; ++trial) {
    std::shuffle(points.begin(), points.end(), rng);
    REQUIRE(sorted_points(voxel_down_sample_near_mean(points, 0.7)) == reference);
  }
  REQUIRE(as_voxel_set(reference, 0.7) == as_voxel_set(voxel_down_sample(points, 0.7), 0.7));
  REQUIRE(reference.size() == voxel_down_sample(points, 0.7).size());
}
