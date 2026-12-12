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

// Diagnostic point-to-plane Hessian of a registered scan (point_to_plane_diagnostics).
//
// The ICP of this package is point-to-point: each correspondence adds [I, -hat(p)]^T [I, -hat(p)]
// with p in the world frame. Averaged over the correspondences, the translation block of that
// Hessian is exactly the identity, so it cannot show that a corridor leaves the motion along its
// axis unconstrained, and its rotation block grows with the squared distance from the world
// origin. Eigenvalue-based degeneracy detection (Zhang, Kaess & Singh, ICRA 2016; X-ICP) needs the
// point-to-plane Hessian instead: each correspondence adds J^T J with J = [n^T, ((p - c) x n)^T],
// n the surface normal of the matched map voxel and c the sensor position. The twist is taken
// about the sensor on world-aligned axes, so the result does not depend on where the odometry
// started. Nothing here changes an estimate.

#pragma once

#include "rko_lio/core/voxel_hash_map.hpp"

#include <Eigen/Core>
#include <sophus/se3.hpp>

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace rko_lio::core {

struct PointToPlaneHessian {
  /** Mean of J^T J over the correspondences with a map normal; zero when there is none. */
  Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
  /** Correspondences that contributed. */
  std::size_t correspondences = 0;
};

/** Point-to-plane Hessian of `points` (scan frame) placed by `pose` against `map`, whose per-voxel
 *  normals must be maintained (VoxelHashMap::set_maintain_normals). A point contributes when its
 *  nearest map point is closer than `max_correspondence_distance` and that point's voxel has a
 *  normal. Serial, so the sum is the same on every run. */
inline PointToPlaneHessian point_to_plane_hessian(const std::vector<Eigen::Vector3d>& points,
                                                  const Sophus::SE3d& pose,
                                                  const VoxelHashMap& map,
                                                  const double max_correspondence_distance) {
  // Fixed chunks of points are summed in parallel, then the chunk sums in chunk order: the result
  // depends neither on the number of threads nor on their timing.
  constexpr std::size_t kChunkPoints = 256;
  const std::size_t chunks = (points.size() + kChunkPoints - 1) / kChunkPoints;
  std::vector<PointToPlaneHessian> partial(chunks);
  const Eigen::Vector3d centre = pose.translation();
  tbb::parallel_for(tbb::blocked_range<std::size_t>{0, chunks}, [&](const tbb::blocked_range<std::size_t>& r) {
    for (std::size_t chunk = r.begin(); chunk != r.end(); ++chunk) {
      PointToPlaneHessian& sum = partial[chunk];
      const std::size_t last = std::min(points.size(), (chunk + 1) * kChunkPoints);
      for (std::size_t i = chunk * kChunkPoints; i < last; ++i) {
        const Eigen::Vector3d world = pose * points[i];
        const auto [neighbor, distance] = map.get_closest_neighbor(world);
        if (!(distance < max_correspondence_distance)) {
          continue;
        }
        const auto normal = map.voxel_normal(neighbor);
        if (!normal.has_value()) {
          continue;
        }
        Eigen::Matrix<double, 6, 1> J;
        J.head<3>() = *normal;
        J.tail<3>() = (world - centre).cross(*normal);
        sum.H.noalias() += J * J.transpose();
        ++sum.correspondences;
      }
    }
  });
  PointToPlaneHessian result;
  for (const PointToPlaneHessian& sum : partial) {
    result.H += sum.H;
    result.correspondences += sum.correspondences;
  }
  if (result.correspondences > 0) {
    result.H /= static_cast<double>(result.correspondences);
  }
  return result;
}

} // namespace rko_lio::core
