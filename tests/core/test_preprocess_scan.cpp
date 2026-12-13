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

#include "rko_lio/core/preprocess_scan.hpp"
#include "rko_lio/core/voxel_down_sample.hpp"
#include <catch2/catch_test_macros.hpp>

using rko_lio::core::LIO;
using rko_lio::core::preprocess_scan;
using rko_lio::core::Vector3dVector;
using rko_lio::core::voxel_down_sample_centered;
using rko_lio::core::voxel_down_sample_legacy;
using rko_lio::core::voxel_down_sample_near_mean;

namespace {
LIO::Config default_config() {
  LIO::Config cfg;
  cfg.min_range = 0.5;
  cfg.max_range = 50.0;
  cfg.voxel_size = 0.5;
  cfg.double_downsample = true;
  cfg.deskew = true;
  return cfg;
}
} // namespace

TEST_CASE("preprocess_scan: clipping by min/max range", "[preprocess_scan]") {
  LIO::Config cfg = default_config();
  cfg.double_downsample = false;
  cfg.voxel_size = 0.05;

  Vector3dVector frame = {
      {0.1, 0.0, 0.0},
      {0.4, 0.0, 0.0},
      {1.0, 0.0, 0.0},
      {2.0, 0.0, 0.0},
      {49.0, 0.0, 0.0},
      {60.0, 0.0, 0.0},
      {100.0, 0.0, 0.0},
  };

  const auto result = preprocess_scan(frame, cfg);

  REQUIRE(result.filtered_frame.size() == 3);
  for (const auto& p : result.filtered_frame) {
    const double r = p.norm();
    REQUIRE(r > cfg.min_range);
    REQUIRE(r < cfg.max_range);
  }
}

TEST_CASE("preprocess_scan: double_downsample = false -> no map_frame", "[preprocess_scan]") {
  LIO::Config cfg = default_config();
  cfg.double_downsample = false;

  Vector3dVector frame;
  for (int i = 0; i < 20; ++i) {
    for (int j = 0; j < 20; ++j) {
      frame.emplace_back(2.0 + 0.05 * i, 2.0 + 0.05 * j, 1.0);
    }
  }

  const auto result = preprocess_scan(frame, cfg);
  REQUIRE(result.map_frame.empty());
  REQUIRE(result.keypoints.size() > 0);
  REQUIRE(result.filtered_frame.size() == frame.size());
}

TEST_CASE("preprocess_scan: legacy voxel mode preserves compatibility order", "[preprocess_scan]") {
  LIO::Config cfg = default_config();
  cfg.double_downsample = false;
  cfg.legacy_voxel_downsample = true;

  const Vector3dVector frame{
      {2.1, 0.1, 0.1}, {-3.1, 1.1, 0.1}, {4.1, -2.1, 1.1}, {2.2, 0.2, 0.2}};
  const auto expected = voxel_down_sample_legacy(frame, cfg.voxel_size);
  const auto result = preprocess_scan(frame, cfg);

  REQUIRE(result.keypoints.size() == expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    REQUIRE(result.keypoints[i].isApprox(expected[i]));
  }
}

TEST_CASE("preprocess_scan: legacy voxel mode covers both downsample passes", "[preprocess_scan]") {
  LIO::Config cfg = default_config();
  cfg.legacy_voxel_downsample = true;

  const Vector3dVector frame{
      {2.1, 0.1, 0.1}, {-3.1, 1.1, 0.1}, {4.1, -2.1, 1.1}, {2.2, 0.2, 0.2}};
  const auto expected_map = voxel_down_sample_legacy(frame, cfg.voxel_size * 0.5);
  const auto expected_keypoints =
      voxel_down_sample_legacy(expected_map, cfg.voxel_size * cfg.icp_keypoint_voxel_multiplier);
  const auto result = preprocess_scan(frame, cfg);

  REQUIRE(result.map_frame.size() == expected_map.size());
  for (std::size_t i = 0; i < expected_map.size(); ++i) {
    REQUIRE(result.map_frame[i].isApprox(expected_map[i]));
  }
  REQUIRE(result.keypoints.size() == expected_keypoints.size());
  for (std::size_t i = 0; i < expected_keypoints.size(); ++i) {
    REQUIRE(result.keypoints[i].isApprox(expected_keypoints[i]));
  }
}

TEST_CASE("preprocess_scan: the default keeps the point nearest the mean in the map pass and the most "
          "central point in the keypoint pass",
          "[preprocess_scan]") {
  LIO::Config cfg = default_config();
  REQUIRE(cfg.centered_voxel_downsample);
  REQUIRE(cfg.near_mean_map_downsample);
  REQUIRE_FALSE(cfg.legacy_voxel_downsample);

  const Vector3dVector frame{
      {2.1, 0.1, 0.1}, {-3.1, 1.1, 0.1}, {4.1, -2.1, 1.1}, {2.2, 0.2, 0.2}, {2.4, 0.4, 0.4}};
  const auto expected_map = voxel_down_sample_near_mean(frame, cfg.voxel_size * 0.5);
  const auto expected_keypoints =
      voxel_down_sample_centered(expected_map, cfg.voxel_size * cfg.icp_keypoint_voxel_multiplier);
  const auto result = preprocess_scan(frame, cfg);

  REQUIRE(result.map_frame.size() == expected_map.size());
  for (std::size_t i = 0; i < expected_map.size(); ++i) {
    REQUIRE(result.map_frame[i].isApprox(expected_map[i]));
  }
  REQUIRE(result.keypoints.size() == expected_keypoints.size());
  for (std::size_t i = 0; i < expected_keypoints.size(); ++i) {
    REQUIRE(result.keypoints[i].isApprox(expected_keypoints[i]));
  }
}

TEST_CASE("preprocess_scan: double_downsample = true -> all three populated", "[preprocess_scan]") {
  LIO::Config cfg = default_config();
  cfg.double_downsample = true;

  Vector3dVector frame;
  for (int i = 0; i < 30; ++i) {
    for (int j = 0; j < 30; ++j) {
      frame.emplace_back(2.0 + 0.05 * i, 2.0 + 0.05 * j, 1.0);
    }
  }

  const auto result = preprocess_scan(frame, cfg);
  REQUIRE_FALSE(result.map_frame.empty());
  REQUIRE(result.map_frame.size() >= result.keypoints.size());
  REQUIRE(result.filtered_frame.size() == frame.size());
}
