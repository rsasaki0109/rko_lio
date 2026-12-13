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

#include "point_to_plane_diagnostics.hpp"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>

namespace rko_lio::core {

PointToPlaneHessian point_to_plane_hessian(const std::vector<Eigen::Vector3d>& points,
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
