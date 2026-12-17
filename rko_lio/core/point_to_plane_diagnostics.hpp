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

#include <array>
#include <cstddef>
#include <vector>

namespace rko_lio::core {

/** Azimuth sectors of the scan for the sector consistency check. */
inline constexpr std::size_t kConsistencySectors = 4;

/** Translation-only point-to-plane sums of one azimuth sector: sum of n n^T and of n r, with r the
 *  signed distance of the placed point from its map point along the map normal n (world frame). */
struct SectorSums {
  Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
  Eigen::Vector3d b = Eigen::Vector3d::Zero();
  std::size_t count = 0;
};

struct PointToPlaneHessian {
  /** Mean of J^T J over the correspondences with a map normal; zero when there is none. */
  Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
  /** Correspondences that contributed. */
  std::size_t correspondences = 0;
  /** The same correspondences by azimuth sector of the scan point (sector_of_points). */
  std::array<SectorSums, kConsistencySectors> sectors{};
};

/** How far one sector's translation correction disagrees with the rest of the scan's. */
struct SectorConsistency {
  /** Metres, along the directions the two sides' combined information observes; 0 when no
   *  sector has enough points on both sides. */
  double disagreement = 0.0;
  /** The sector with the largest disagreement, -1 when none. When only two sectors observe the
   *  direction in question, both disagree with the rest by the same amount and either is named. */
  int sector = -1;
};

/** Sector (0 .. kConsistencySectors - 1) of each point by its azimuth in the scan frame: equal
 *  angles when the points cover more than 270 degrees, else equal point counts (a forward-looking
 *  LiDAR would leave most angular sectors empty). */
std::vector<unsigned char> sector_of_points(const std::vector<Eigen::Vector3d>& points);

/** The sector boundaries sector_of_points draws for one point set, to place other points of the
 *  same scan (the map update's denser points) in the same sectors. Equal-count boundaries become
 *  azimuth cuts, so a point at a cut may fall in a different sector than the ranking would put
 *  it. */
struct SectorBounds {
  bool equal_angle = true;
  /** Azimuth (rad) where the unwrapped range starts: the end of the largest gap. */
  double start = 0.0;
  /** Unwrapped azimuths at which sectors 1 .. kConsistencySectors - 1 begin. */
  std::array<double, kConsistencySectors - 1> cuts{};
  unsigned char sector(const Eigen::Vector3d& point) const;
};

SectorBounds sector_bounds(const std::vector<Eigen::Vector3d>& points);

/** For each sector s with at least `min_points` correspondences, and as many in the rest r of the
 *  scan: the translation corrections delta = -H^-1 b of both, and their difference along the
 *  eigenvectors of A = (H_s^-1 + H_r^-1)^-1 whose eigenvalue is at least `min_information_share`
 *  of the largest. Directions neither side observes (a corridor's axis) are left out: their
 *  corrections are noise. A moving object that fills part of the scan pulls its sector one way
 *  and the static scene another. */
SectorConsistency sector_consistency(const PointToPlaneHessian& hessian,
                                     double min_information_share = 0.02,
                                     std::size_t min_points = 100);

/** Point-to-plane Hessian of `points` (scan frame) placed by `pose` against `map`, whose per-voxel
 *  normals must be maintained (VoxelHashMap::set_maintain_normals). A point contributes when its
 *  nearest map point is closer than `max_correspondence_distance` and that point's voxel has a
 *  normal. Also fills the per-sector sums for sector_consistency, from the points closer than
 *  `sector_max_correspondence_distance` (if positive; else `max_correspondence_distance`), with
 *  the normal of the map points nearest the neighbour (VoxelHashMap::local_normal): the points
 *  that disagree are those a tight ICP gate drops, and a full voxel's normal stays that of its
 *  first points, which on a moving object's trail are the wrong ones. Computed in parallel over fixed chunks of points that are summed in a fixed order,
 *  so the result is the same with any number of threads. */
PointToPlaneHessian point_to_plane_hessian(const std::vector<Eigen::Vector3d>& points,
                                           const Sophus::SE3d& pose,
                                           const VoxelHashMap& map,
                                           double max_correspondence_distance,
                                           double sector_max_correspondence_distance = 0.0);

} // namespace rko_lio::core
