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

#include <Eigen/Eigenvalues>
#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <tuple>

namespace rko_lio::core {

std::vector<unsigned char> sector_of_points(const std::vector<Eigen::Vector3d>& points) {
  constexpr double kTwoPi = 2.0 * M_PI;
  const std::size_t n = points.size();
  std::vector<unsigned char> sector(n, 0);
  if (n == 0) {
    return sector;
  }
  std::vector<double> azimuth(n);
  for (std::size_t i = 0; i < n; ++i) {
    azimuth[i] = std::atan2(points[i].y(), points[i].x());
  }
  std::vector<double> ordered = azimuth;
  std::sort(ordered.begin(), ordered.end());
  // The largest gap between neighbouring azimuths (around the turn) tells how much the scan covers.
  double largest_gap = ordered.front() + kTwoPi - ordered.back();
  std::size_t gap_end = 0; // index in `ordered` of the first azimuth after the largest gap
  for (std::size_t i = 1; i < n; ++i) {
    if (ordered[i] - ordered[i - 1] > largest_gap) {
      largest_gap = ordered[i] - ordered[i - 1];
      gap_end = i;
    }
  }
  const double width = kTwoPi / static_cast<double>(kConsistencySectors);
  if (kTwoPi - largest_gap > 1.5 * M_PI) {
    for (std::size_t i = 0; i < n; ++i) {
      const double shifted = azimuth[i] + 0.5 * width + kTwoPi; // > 0
      sector[i] = static_cast<unsigned char>(static_cast<std::size_t>(shifted / width) % kConsistencySectors);
    }
    return sector;
  }
  // Unwrap at the largest gap, then split by rank (ties keep the point order: stable).
  const double start = ordered[gap_end];
  std::vector<double> unwrapped(n);
  for (std::size_t i = 0; i < n; ++i) {
    unwrapped[i] = std::fmod(azimuth[i] - start + 2.0 * kTwoPi, kTwoPi);
  }
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t a, std::size_t b) { return unwrapped[a] < unwrapped[b]; });
  for (std::size_t rank = 0; rank < n; ++rank) {
    sector[order[rank]] = static_cast<unsigned char>(rank * kConsistencySectors / n);
  }
  return sector;
}

SectorBounds sector_bounds(const std::vector<Eigen::Vector3d>& points) {
  constexpr double kTwoPi = 2.0 * M_PI;
  SectorBounds bounds;
  const std::size_t n = points.size();
  if (n == 0) {
    return bounds;
  }
  std::vector<double> ordered(n);
  for (std::size_t i = 0; i < n; ++i) {
    ordered[i] = std::atan2(points[i].y(), points[i].x());
  }
  std::sort(ordered.begin(), ordered.end());
  double largest_gap = ordered.front() + kTwoPi - ordered.back();
  std::size_t gap_end = 0;
  for (std::size_t i = 1; i < n; ++i) {
    if (ordered[i] - ordered[i - 1] > largest_gap) {
      largest_gap = ordered[i] - ordered[i - 1];
      gap_end = i;
    }
  }
  if (kTwoPi - largest_gap > 1.5 * M_PI) {
    return bounds;
  }
  bounds.equal_angle = false;
  bounds.start = ordered[gap_end];
  std::vector<double> unwrapped(n);
  for (std::size_t i = 0; i < n; ++i) {
    unwrapped[i] = std::fmod(ordered[i] - bounds.start + 2.0 * kTwoPi, kTwoPi);
  }
  std::sort(unwrapped.begin(), unwrapped.end());
  for (std::size_t k = 1; k < kConsistencySectors; ++k) {
    // The first rank sector_of_points puts in sector k: ceil(k n / sectors).
    const std::size_t rank = (k * n + kConsistencySectors - 1) / kConsistencySectors;
    bounds.cuts[k - 1] = unwrapped[std::min(rank, n - 1)];
  }
  return bounds;
}

unsigned char SectorBounds::sector(const Eigen::Vector3d& point) const {
  constexpr double kTwoPi = 2.0 * M_PI;
  const double azimuth = std::atan2(point.y(), point.x());
  if (equal_angle) {
    const double width = kTwoPi / static_cast<double>(kConsistencySectors);
    const double shifted = azimuth + 0.5 * width + kTwoPi;
    return static_cast<unsigned char>(static_cast<std::size_t>(shifted / width) % kConsistencySectors);
  }
  const double unwrapped = std::fmod(azimuth - start + 2.0 * kTwoPi, kTwoPi);
  unsigned char result = 0;
  for (const double cut : cuts) {
    result += unwrapped >= cut ? 1 : 0;
  }
  return result;
}

SectorConsistency sector_consistency(const PointToPlaneHessian& hessian,
                                     const double min_information_share,
                                     const std::size_t min_points) {
  SectorSums all;
  for (const SectorSums& s : hessian.sectors) {
    all.H += s.H;
    all.b += s.b;
    all.count += s.count;
  }
  SectorConsistency result;
  const Eigen::Matrix3d reg = 1e-6 * std::max(all.H.trace(), 1.0) * Eigen::Matrix3d::Identity();
  for (std::size_t s = 0; s < kConsistencySectors; ++s) {
    const SectorSums& own = hessian.sectors[s];
    if (own.count < min_points || all.count - own.count < min_points) {
      continue;
    }
    const Eigen::Matrix3d h_own = own.H + reg;
    const Eigen::Matrix3d h_rest = all.H - own.H + reg;
    const Eigen::Vector3d diff = h_rest.inverse() * (all.b - own.b) - h_own.inverse() * own.b;
    const Eigen::Matrix3d combined = (h_own.inverse() + h_rest.inverse()).inverse();
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(0.5 * (combined + combined.transpose()));
    const double largest = solver.eigenvalues().maxCoeff();
    double squared = 0.0;
    for (int k = 0; k < 3; ++k) {
      if (solver.eigenvalues()(k) >= min_information_share * largest) {
        const double along = solver.eigenvectors().col(k).dot(diff);
        squared += along * along;
      }
    }
    const double value = std::sqrt(squared);
    if (value > result.disagreement) {
      result.disagreement = value;
      result.sector = static_cast<int>(s);
    }
  }
  return result;
}

PointToPlaneHessian point_to_plane_hessian(const std::vector<Eigen::Vector3d>& points,
                                           const Sophus::SE3d& pose,
                                           const VoxelHashMap& map,
                                           const double max_correspondence_distance,
                                           const double sector_max_correspondence_distance) {
  // Fixed chunks of points are summed in parallel, then the chunk sums in chunk order: the result
  // depends neither on the number of threads nor on their timing.
  constexpr std::size_t kChunkPoints = 256;
  const std::size_t chunks = (points.size() + kChunkPoints - 1) / kChunkPoints;
  std::vector<PointToPlaneHessian> partial(chunks);
  const Eigen::Vector3d centre = pose.translation();
  const std::vector<unsigned char> sector = sector_of_points(points);
  const double sector_gate =
      sector_max_correspondence_distance > 0.0 ? sector_max_correspondence_distance : max_correspondence_distance;
  const double gate = std::max(max_correspondence_distance, sector_gate);
  // The 3x3x3 search finds the nearest point exactly when it is closer than one voxel. A wider gate
  // needs the widened search, done only for the points the first one leaves farther than that.
  const double voxel_size = map.voxel_size_;
  const int wide_radius = std::max(1, static_cast<int>(std::ceil(gate / std::max(voxel_size, 1e-6))));
  tbb::parallel_for(tbb::blocked_range<std::size_t>{0, chunks}, [&](const tbb::blocked_range<std::size_t>& r) {
    for (std::size_t chunk = r.begin(); chunk != r.end(); ++chunk) {
      PointToPlaneHessian& sum = partial[chunk];
      const std::size_t last = std::min(points.size(), (chunk + 1) * kChunkPoints);
      for (std::size_t i = chunk * kChunkPoints; i < last; ++i) {
        const Eigen::Vector3d world = pose * points[i];
        auto [neighbor, distance] = map.get_closest_neighbor(world);
        if (wide_radius > 1 && !(distance < voxel_size)) {
          std::tie(neighbor, distance) = map.get_closest_neighbor(world, wide_radius);
        }
        if (!(distance < gate)) {
          continue;
        }
        if (distance < max_correspondence_distance) {
          if (const auto normal = map.voxel_normal(neighbor); normal.has_value()) {
            Eigen::Matrix<double, 6, 1> J;
            J.head<3>() = *normal;
            J.tail<3>() = (world - centre).cross(*normal);
            sum.H.noalias() += J * J.transpose();
            ++sum.correspondences;
          }
        }
        if (distance < sector_gate) {
          // The normal of the map points nearest the neighbour, not the voxel's: a full voxel's
          // normal stays that of its first points, and on a moving object's trail those are the
          // wrong ones (a truck beside the robot read about half as much with them).
          if (const auto normal = map.local_normal(neighbor); normal.has_value()) {
            SectorSums& part = sum.sectors[sector[i]];
            part.H.noalias() += *normal * normal->transpose();
            part.b += *normal * normal->dot(world - neighbor);
            ++part.count;
          }
        }
      }
    }
  });
  PointToPlaneHessian result;
  for (const PointToPlaneHessian& sum : partial) {
    result.H += sum.H;
    result.correspondences += sum.correspondences;
    for (std::size_t s = 0; s < kConsistencySectors; ++s) {
      result.sectors[s].H += sum.sectors[s].H;
      result.sectors[s].b += sum.sectors[s].b;
      result.sectors[s].count += sum.sectors[s].count;
    }
  }
  if (result.correspondences > 0) {
    result.H /= static_cast<double>(result.correspondences);
  }
  return result;
}

} // namespace rko_lio::core
