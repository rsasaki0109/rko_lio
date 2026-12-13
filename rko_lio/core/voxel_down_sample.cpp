// MIT License
//
// Copyright (c) 2022 Ignacio Vizzo, Tiziano Guadagnino, Benedikt Mersch, Cyrill
// Stachniss.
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

#include "voxel_down_sample.hpp"
#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <functional>
#include <tsl/robin_map.h>
#include <tsl/robin_set.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rko_lio::core {
// if you need even better runtime-performance, consider using Luca Lobefaro's version of one cycle downsampling here:
// https://github.com/PRBonn/kiss-icp/pull/347
// although it does lead to worse odometry performance in certain situations

std::vector<Eigen::Vector3d> voxel_down_sample(const std::vector<Eigen::Vector3d>& frame, const double voxel_size) {
  const double inv_voxel_size = 1.0 / voxel_size;
  tsl::robin_set<Eigen::Vector3i, VoxelHash> seen;
  seen.reserve(frame.size());
  std::vector<Eigen::Vector3d> frame_downsampled;
  frame_downsampled.reserve(frame.size());
  for (const auto& point : frame) {
    if (seen.insert(point_to_voxel(point, inv_voxel_size)).second) {
      frame_downsampled.emplace_back(point);
    }
  }
  return frame_downsampled;
}

std::vector<Eigen::Vector3d> voxel_down_sample_centered(const std::vector<Eigen::Vector3d>& frame,
                                                        const double voxel_size) {
  const double inv_voxel_size = 1.0 / voxel_size;
  tsl::robin_map<Eigen::Vector3i, std::size_t, VoxelHash> slot_of_voxel;
  slot_of_voxel.reserve(frame.size());
  std::vector<Eigen::Vector3d> frame_downsampled;
  std::vector<double> squared_distance_to_centre;
  frame_downsampled.reserve(frame.size());
  squared_distance_to_centre.reserve(frame.size());
  for (const auto& point : frame) {
    const Eigen::Vector3i voxel = point_to_voxel(point, inv_voxel_size);
    const Eigen::Vector3d centre = (voxel.cast<double>() + Eigen::Vector3d::Constant(0.5)) * voxel_size;
    const double squared_distance = (point - centre).squaredNorm();
    const auto [it, inserted] = slot_of_voxel.try_emplace(voxel, frame_downsampled.size());
    if (inserted) {
      frame_downsampled.emplace_back(point);
      squared_distance_to_centre.push_back(squared_distance);
    } else if (squared_distance < squared_distance_to_centre[it->second]) {
      // strict: of two points equally central, the first one seen stays
      frame_downsampled[it->second] = point;
      squared_distance_to_centre[it->second] = squared_distance;
    }
  }
  return frame_downsampled;
}

std::vector<Eigen::Vector3d> voxel_down_sample_legacy(const std::vector<Eigen::Vector3d>& frame,
                                                      const double voxel_size) {
  const double inv_voxel_size = 1.0 / voxel_size;
  std::unordered_map<Eigen::Vector3i, Eigen::Vector3d, VoxelHash> grid;
  grid.reserve(frame.size());
  for (const auto& point : frame) {
    grid.try_emplace(point_to_voxel(point, inv_voxel_size), point);
  }

  std::vector<Eigen::Vector3d> frame_downsampled;
  frame_downsampled.reserve(grid.size());
  for (const auto& [_, point] : grid) {
    frame_downsampled.emplace_back(point);
  }
  return frame_downsampled;
}

std::vector<Eigen::Vector3d> voxel_down_sample_sorted(const std::vector<Eigen::Vector3d>& frame,
                                                     const double voxel_size) {
  const double inv_voxel_size = 1.0 / voxel_size;
  tsl::robin_set<Eigen::Vector3i, VoxelHash> seen;
  seen.reserve(frame.size());
  std::vector<std::pair<std::size_t, Eigen::Vector3d>> hashed;
  hashed.reserve(frame.size());
  const VoxelHash hasher{};
  for (const auto& point : frame) {
    const auto voxel = point_to_voxel(point, inv_voxel_size);
    if (seen.insert(voxel).second) {
      hashed.emplace_back(hasher(voxel), point);
    }
  }
  std::sort(hashed.begin(), hashed.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

  std::vector<Eigen::Vector3d> frame_downsampled;
  frame_downsampled.reserve(hashed.size());
  for (auto& [_, v] : hashed) {
    frame_downsampled.emplace_back(std::move(v));
  }
  return frame_downsampled;
}

} // namespace rko_lio::core
