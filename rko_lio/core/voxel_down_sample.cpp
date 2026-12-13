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
#include <limits>
#include <tsl/robin_map.h>
#include <tsl/robin_set.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rko_lio::core {
namespace {
// Squared distance summed as x, then y, then z. Eigen's squaredNorm() may sum the three terms in
// another order when it vectorises (it does in WebAssembly with SIMD), which changes the last bit;
// the samplers compare these distances, and in a voxel with two points the two distances to the
// mean are equal but for that bit, so the order must be the same on every platform.
inline double squared_distance(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
  const double dx = a.x() - b.x();
  const double dy = a.y() - b.y();
  const double dz = a.z() - b.z();
  return dx * dx + dy * dy + dz * dz;
}
} // namespace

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
    const double point_distance = squared_distance(point, centre);
    const auto [it, inserted] = slot_of_voxel.try_emplace(voxel, frame_downsampled.size());
    if (inserted) {
      frame_downsampled.emplace_back(point);
      squared_distance_to_centre.push_back(point_distance);
    } else if (point_distance < squared_distance_to_centre[it->second]) {
      // strict: of two points equally central, the first one seen stays
      frame_downsampled[it->second] = point;
      squared_distance_to_centre[it->second] = point_distance;
    }
  }
  return frame_downsampled;
}

std::vector<Eigen::Vector3d> voxel_down_sample_near_mean(const std::vector<Eigen::Vector3d>& frame,
                                                         const double voxel_size) {
  const double inv_voxel_size = 1.0 / voxel_size;
  tsl::robin_map<Eigen::Vector3i, std::size_t, VoxelHash> slot_of_voxel;
  slot_of_voxel.reserve(frame.size());
  std::vector<std::size_t> slot_of_point;
  slot_of_point.reserve(frame.size());
  std::vector<std::size_t> count;
  for (const auto& point : frame) {
    const auto [it, inserted] = slot_of_voxel.try_emplace(point_to_voxel(point, inv_voxel_size), count.size());
    if (inserted)
      count.push_back(0);
    ++count[it->second];
    slot_of_point.push_back(it->second);
  }
  // Group the points by voxel (counting sort), then order each voxel's points by their coordinates.
  // The mean is summed in that order and ties go to the first point in it, so neither the mean (to
  // the last bit) nor the representative depends on the input order. In a voxel with two points
  // both are equally close to the mean, and the order decides.
  std::vector<std::size_t> begin(count.size() + 1, 0);
  for (std::size_t slot = 0; slot < count.size(); ++slot)
    begin[slot + 1] = begin[slot] + count[slot];
  std::vector<std::size_t> grouped(frame.size());
  {
    std::vector<std::size_t> next(begin.begin(), begin.end() - 1);
    for (std::size_t i = 0; i < frame.size(); ++i)
      grouped[next[slot_of_point[i]]++] = i;
  }
  const auto coordinates_less = [&frame](const std::size_t a, const std::size_t b) {
    const auto& p = frame[a];
    const auto& q = frame[b];
    if (p.x() != q.x())
      return p.x() < q.x();
    if (p.y() != q.y())
      return p.y() < q.y();
    return p.z() < q.z();
  };
  std::vector<Eigen::Vector3d> frame_downsampled(count.size());
  for (std::size_t slot = 0; slot < count.size(); ++slot) {
    const auto first = grouped.begin() + static_cast<std::ptrdiff_t>(begin[slot]);
    const auto last = grouped.begin() + static_cast<std::ptrdiff_t>(begin[slot + 1]);
    if (last - first == 1) {
      frame_downsampled[slot] = frame[*first];
      continue;
    }
    std::sort(first, last, coordinates_less);
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    for (auto it = first; it != last; ++it)
      sum += frame[*it];
    const Eigen::Vector3d mean = sum / static_cast<double>(count[slot]);
    double best = std::numeric_limits<double>::infinity();
    for (auto it = first; it != last; ++it) {
      const double point_distance = squared_distance(frame[*it], mean);
      if (point_distance < best) {
        best = point_distance;
        frame_downsampled[slot] = frame[*it];
      }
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
