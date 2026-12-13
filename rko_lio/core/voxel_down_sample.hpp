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
#pragma once

#include <Eigen/Core>
#include <cmath>
#include <sophus/se3.hpp>

namespace rko_lio::core {
/// Voxelize point cloud keeping the original coordinates
std::vector<Eigen::Vector3d> voxel_down_sample(const std::vector<Eigen::Vector3d>& frame, const double voxel_size);

// Compatibility implementation used by trajectories calibrated before the
// input-order-preserving sampler was introduced. It keeps the first point in
// each voxel and emits representatives in std::unordered_map iteration order.
std::vector<Eigen::Vector3d> voxel_down_sample_legacy(const std::vector<Eigen::Vector3d>& frame,
                                                      const double voxel_size);

// Keeps, in each voxel, the point closest to the voxel's centre; the voxels are emitted in the
// order they are first seen in the input. Which point represents a voxel does not depend on the
// input order or on the standard library, so the result is the same on every platform (native,
// WebAssembly, macOS); and the representative is the most central one, not the first or last
// point the sensor happened to return there.
std::vector<Eigen::Vector3d> voxel_down_sample_centered(const std::vector<Eigen::Vector3d>& frame,
                                                        const double voxel_size);

// Keeps, in each voxel, the point closest to the mean of the voxel's points; the voxels are emitted
// in the order they are first seen in the input. Unlike the centre of the voxel, the mean follows the
// surface the points lie on, so the representative is a typical point of that surface rather than
// the one that happens to be near an arbitrary grid position. Each voxel's points are put in
// coordinate order before the mean is summed, and of two points equally close the first in that
// order stays, so the representatives depend neither on the input order nor on the platform.
std::vector<Eigen::Vector3d> voxel_down_sample_near_mean(const std::vector<Eigen::Vector3d>& frame,
                                                         const double voxel_size);

// like voxel_down_sample but output sorted by hash(voxel). used when the output feeds another downsample pass.
// the spatial hash scatters adjacent voxels far apart, so the next pass's first-write-wins per voxel sees a
// diverse pick of points instead of one biased by the lidar sweep order, essentially breaking that regular pattern.
// leads to an improvement in registration performance, see https://github.com/PRBonn/rko_lio/pull/136
std::vector<Eigen::Vector3d> voxel_down_sample_sorted(const std::vector<Eigen::Vector3d>& frame,
                                                      const double voxel_size);

inline Eigen::Vector3i point_to_voxel(const Eigen::Vector3d& point, const double inv_voxel_size) {
  return {static_cast<int>(std::floor(point.x() * inv_voxel_size)),
          static_cast<int>(std::floor(point.y() * inv_voxel_size)),
          static_cast<int>(std::floor(point.z() * inv_voxel_size))};
}

struct VoxelHash {
  std::size_t operator()(const Eigen::Vector3i& voxel) const {
    const uint32_t* vec = reinterpret_cast<const uint32_t*>(voxel.data());
    return (vec[0] * 73856093 ^ vec[1] * 19349669 ^ vec[2] * 83492791);
  }
};
} // namespace rko_lio::core
