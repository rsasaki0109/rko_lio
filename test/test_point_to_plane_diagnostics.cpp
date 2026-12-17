// Unit tests for the diagnostic point-to-plane Hessian (point_to_plane_diagnostics.hpp): it finds
// a corridor's unconstrained axis, sees nothing weak in a closed room, and does not depend on how
// far the scene is from the world origin (the point-to-point ICP Hessian does).
#include <gtest/gtest.h>

#include "rko_lio/core/point_to_plane_diagnostics.hpp"
#include "rko_lio/core/voxel_hash_map.hpp"

#include <Eigen/Eigenvalues>
#include <sophus/se3.hpp>
#include <tbb/global_control.h>

#include <cmath>
#include <vector>

namespace {

using rko_lio::core::kConsistencySectors;
using rko_lio::core::point_to_plane_hessian;
using rko_lio::core::PointToPlaneHessian;
using rko_lio::core::sector_bounds;
using rko_lio::core::sector_consistency;
using rko_lio::core::sector_of_points;
using rko_lio::core::SectorConsistency;
using rko_lio::core::VoxelHashMap;
using Matrix6d = Eigen::Matrix<double, 6, 6>;

// Points every 5 cm on the walls (y = +-1.5), floor (z = 0) and ceiling (z = 3) of a corridor
// along x, and with `end_walls` also on the walls x = +-half_length that close it.
std::vector<Eigen::Vector3d> corridor(double half_length, bool end_walls) {
  std::vector<Eigen::Vector3d> points;
  const double step = 0.05;
  for (double x = -half_length; x <= half_length + 1e-9; x += step) {
    for (double s = 0.0; s <= 3.0 + 1e-9; s += step) {
      points.emplace_back(x, -1.5, s);
      points.emplace_back(x, 1.5, s);
      points.emplace_back(x, s - 1.5, 0.0);
      points.emplace_back(x, s - 1.5, 3.0);
    }
  }
  if (end_walls) {
    for (double y = -1.5; y <= 1.5 + 1e-9; y += step) {
      for (double z = 0.0; z <= 3.0 + 1e-9; z += step) {
        points.emplace_back(-half_length, y, z);
        points.emplace_back(half_length, y, z);
      }
    }
  }
  return points;
}

PointToPlaneHessian hessian_at(const std::vector<Eigen::Vector3d>& scene, const Eigen::Vector3d& translation) {
  // Off the voxel boundaries, so that shifting the scene by whole voxels moves no point to another.
  const Eigen::Vector3d offset = translation + Eigen::Vector3d(0.13, 0.07, 0.11);
  std::vector<Eigen::Vector3d> world;
  world.reserve(scene.size());
  for (const auto& p : scene) {
    world.push_back(p + offset);
  }
  VoxelHashMap map(0.5, 1000.0, 20);
  map.set_maintain_normals(true);
  map.add_points(world);
  // The scan: every 7th scene point within 10 m of a sensor at (0, 0, 1.5), in the sensor frame.
  const Eigen::Vector3d sensor(0.0, 0.0, 1.5);
  std::vector<Eigen::Vector3d> scan;
  for (std::size_t i = 0; i < scene.size(); i += 7) {
    if ((scene[i] - sensor).norm() < 10.0) {
      scan.push_back(scene[i] - sensor);
    }
  }
  return point_to_plane_hessian(scan, Sophus::SE3d(Sophus::SO3d(), sensor + offset), map, 0.5);
}

TEST(PointToPlaneHessian, CorridorLeavesItsAxisUnconstrained) {
  const PointToPlaneHessian result = hessian_at(corridor(30.0, false), Eigen::Vector3d::Zero());
  ASSERT_GT(result.correspondences, 1000U);
  const Eigen::SelfAdjointEigenSolver<Matrix6d> solver(result.H);
  // Not zero: the voxels on the edges between the walls, the floor and the ceiling tilt their
  // normals a little. Still far below every other direction.
  const double share = solver.eigenvalues()(0) / result.H.trace();
  EXPECT_LT(share, 1e-4);
  EXPECT_LT(solver.eigenvalues()(0), 1e-2 * solver.eigenvalues()(1));
  // The weakest direction is the translation along the corridor.
  EXPECT_GT(std::abs(solver.eigenvectors()(0, 0)), 0.999);
  // Across the corridor and vertically, the walls, floor and ceiling constrain the motion.
  EXPECT_GT(result.H(1, 1), 0.1);
  EXPECT_GT(result.H(2, 2), 0.1);
}

TEST(PointToPlaneHessian, ClosedRoomConstrainsEveryDirection) {
  const PointToPlaneHessian result = hessian_at(corridor(4.0, true), Eigen::Vector3d::Zero());
  ASSERT_GT(result.correspondences, 1000U);
  const Eigen::SelfAdjointEigenSolver<Matrix6d> solver(result.H);
  EXPECT_GT(solver.eigenvalues()(0) / result.H.trace(), 1e-3);
}

TEST(PointToPlaneHessian, DoesNotDependOnTheDistanceFromTheOrigin) {
  const auto scene = corridor(4.0, true);
  const Eigen::Vector3d far_offset(100.0, -50.0, 0.0);
  const PointToPlaneHessian near = hessian_at(scene, Eigen::Vector3d::Zero());
  const PointToPlaneHessian far = hessian_at(scene, far_offset);
  // The map keeps a slightly different subset of the points at another absolute position, and so
  // finds a few other normals; the Hessian stays within a few percent.
  EXPECT_NEAR(static_cast<double>(far.correspondences), static_cast<double>(near.correspondences),
              0.02 * static_cast<double>(near.correspondences));
  EXPECT_LT((near.H - far.H).norm(), 0.1 * near.H.norm());
  // The point-to-point Hessian of the ICP, mean of [I, -hat(p)]^T [I, -hat(p)] over world points,
  // grows by orders of magnitude over the same 112 m.
  const auto point_to_point_rotation_trace = [&](const Eigen::Vector3d& offset) {
    double trace = 0.0;
    for (const auto& p : scene) {
      trace += 2.0 * (p + offset).squaredNorm(); // trace(|p|^2 I - p p^T)
    }
    return trace / static_cast<double>(scene.size());
  };
  EXPECT_GT(point_to_point_rotation_trace(far_offset), 100.0 * point_to_point_rotation_trace(Eigen::Vector3d::Zero()));
}

TEST(PointToPlaneHessian, EmptyWithoutNormals) {
  VoxelHashMap map(0.5, 100.0, 20); // normals not maintained
  map.add_points(corridor(4.0, true));
  const PointToPlaneHessian result = point_to_plane_hessian({Eigen::Vector3d(0.0, 1.5, 1.0)}, Sophus::SE3d(), map, 0.5);
  EXPECT_EQ(result.correspondences, 0U);
  EXPECT_TRUE(result.H.isZero(0.0));
}

TEST(PointToPlaneHessian, SameResultWithAnyNumberOfThreads) {
  const std::vector<Eigen::Vector3d> scene = corridor(30.0, true);
  PointToPlaneHessian single;
  {
    const tbb::global_control one(tbb::global_control::max_allowed_parallelism, 1);
    single = hessian_at(scene, Eigen::Vector3d::Zero());
  }
  ASSERT_GT(single.correspondences, 1000U);
  for (int run = 0; run < 3; ++run) {
    const PointToPlaneHessian parallel = hessian_at(scene, Eigen::Vector3d::Zero());
    EXPECT_EQ(parallel.correspondences, single.correspondences);
    EXPECT_TRUE(parallel.H == single.H); // bitwise: fixed chunks, summed in chunk order
    for (std::size_t s = 0; s < kConsistencySectors; ++s) {
      EXPECT_EQ(parallel.sectors[s].count, single.sectors[s].count);
      EXPECT_TRUE(parallel.sectors[s].H == single.sectors[s].H);
      EXPECT_TRUE(parallel.sectors[s].b == single.sectors[s].b);
    }
  }
}

// The scene in a map, and a scan of it from a sensor at (0, 0, 1.5) whose points in the sector
// around +x (azimuth within 45 degrees) are moved by `front_shift` (sensor frame), as if what is
// ahead had moved. `gate` and `sector_gate` are point_to_plane_hessian's two correspondence gates.
PointToPlaneHessian hessian_with_moved_front(const std::vector<Eigen::Vector3d>& scene,
                                             const Eigen::Vector3d& front_shift,
                                             const double gate = 0.5,
                                             const double sector_gate = 0.0,
                                             const double map_voxel = 0.5) {
  const Eigen::Vector3d offset(0.13, 0.07, 0.11);
  std::vector<Eigen::Vector3d> world;
  world.reserve(scene.size());
  for (const auto& p : scene) {
    world.push_back(p + offset);
  }
  VoxelHashMap map(map_voxel, 1000.0, 20);
  map.set_maintain_normals(true);
  map.add_points(world);
  const Eigen::Vector3d sensor(0.0, 0.0, 1.5);
  std::vector<Eigen::Vector3d> scan;
  for (std::size_t i = 0; i < scene.size(); i += 7) {
    Eigen::Vector3d p = scene[i] - sensor;
    if (p.norm() >= 10.0) {
      continue;
    }
    if (std::abs(std::atan2(p.y(), p.x())) < M_PI / 4.0) {
      p += front_shift;
    }
    scan.push_back(p);
  }
  return point_to_plane_hessian(scan, Sophus::SE3d(Sophus::SO3d(), sensor + offset), map, gate, sector_gate);
}

TEST(SectorConsistency, ARoomSeenWhereItIsAgreesWithItself) {
  const PointToPlaneHessian result = hessian_with_moved_front(corridor(4.0, true), Eigen::Vector3d::Zero());
  for (const auto& s : result.sectors) {
    EXPECT_GT(s.count, 100U);
  }
  EXPECT_LT(sector_consistency(result).disagreement, 0.02);
}

TEST(SectorConsistency, ASectorThatMovedDisagreesByItsShift) {
  // The end wall ahead moved 20 cm away: the front sector wants the sensor 20 cm further on.
  const PointToPlaneHessian result = hessian_with_moved_front(corridor(4.0, true), Eigen::Vector3d(0.2, 0.0, 0.0));
  const SectorConsistency consistency = sector_consistency(result);
  EXPECT_NEAR(consistency.disagreement, 0.2, 0.05);
  // Only the walls ahead and behind observe x, so the front sector against the rest and the back
  // sector against the rest disagree by the same amount: either may be named.
  EXPECT_TRUE(consistency.sector == 0 || consistency.sector == 2) << consistency.sector;
}

TEST(SectorConsistency, AWiderSectorGateKeepsWhatATightIcpGateDrops) {
  // The end wall ahead moved 45 cm: beyond a 0.25 m gate, whose sector sums then miss it. With
  // 0.2 m voxels the 3x3x3 search reaches 0.4 m at most, so the wide gate needs the widened one.
  const Eigen::Vector3d shift(0.45, 0.0, 0.0);
  const PointToPlaneHessian tight = hessian_with_moved_front(corridor(4.0, true), shift, 0.25, 0.0, 0.2);
  EXPECT_LT(sector_consistency(tight).disagreement, 0.1);
  const PointToPlaneHessian wide = hessian_with_moved_front(corridor(4.0, true), shift, 0.25, 0.6, 0.2);
  EXPECT_NEAR(sector_consistency(wide).disagreement, 0.45, 0.07);
  // The Hessian itself keeps the ICP's gate.
  EXPECT_EQ(wide.correspondences, tight.correspondences);
  EXPECT_TRUE(wide.H == tight.H);
}

TEST(SectorConsistency, AShiftAlongACorridorsAxisIsNotCounted) {
  // Without end walls nothing observes the axis: moving the front sector along it changes nothing
  // that could be measured, and the noise there is left out.
  const PointToPlaneHessian moved = hessian_with_moved_front(corridor(30.0, false), Eigen::Vector3d(0.2, 0.0, 0.0));
  EXPECT_LT(sector_consistency(moved).disagreement, 0.03);
  // Across the corridor the walls observe it.
  const PointToPlaneHessian across = hessian_with_moved_front(corridor(30.0, false), Eigen::Vector3d(0.0, 0.2, 0.0));
  EXPECT_GT(sector_consistency(across).disagreement, 0.1);
}

TEST(SectorConsistency, FullTurnUsesEqualAnglesForwardViewEqualCounts) {
  std::vector<Eigen::Vector3d> full;
  for (int deg = -180; deg < 180; ++deg) {
    const double a = deg * M_PI / 180.0;
    full.emplace_back(std::cos(a), std::sin(a), 0.0);
  }
  const auto full_sectors = sector_of_points(full);
  EXPECT_EQ(full_sectors[180], 0);      // azimuth 0: ahead
  EXPECT_EQ(full_sectors[180 + 90], 1); // 90 degrees: left
  EXPECT_EQ(full_sectors[0], 2);        // -180 degrees: behind
  EXPECT_EQ(full_sectors[90], 3);       // -90 degrees: right
  // A 70 degree forward view: four sectors of equal size, ordered by azimuth.
  std::vector<Eigen::Vector3d> forward;
  for (int i = 0; i < 400; ++i) {
    const double a = (-35.0 + 70.0 * i / 399.0) * M_PI / 180.0;
    forward.emplace_back(std::cos(a), std::sin(a), 0.0);
  }
  const auto forward_sectors = sector_of_points(forward);
  std::vector<int> counts(kConsistencySectors, 0);
  for (unsigned char s : forward_sectors) {
    ++counts[s];
  }
  for (int c : counts) {
    EXPECT_EQ(c, 100);
  }
  EXPECT_EQ(forward_sectors.front(), 0);
  EXPECT_EQ(forward_sectors.back(), 3);
}

TEST(SectorConsistency, BoundsPlaceOtherPointsInTheSameSectors) {
  // A 70 degree forward view: the bounds of a coarse set place the points of a denser set of the
  // same view in the sector the ranking of the dense set gives, except at the three cuts.
  std::vector<Eigen::Vector3d> coarse;
  std::vector<Eigen::Vector3d> dense;
  for (int i = 0; i < 400; ++i) {
    const double a = (-35.0 + 70.0 * i / 399.0) * M_PI / 180.0;
    coarse.emplace_back(std::cos(a), std::sin(a), 0.0);
  }
  for (int i = 0; i < 4000; ++i) {
    const double a = (-35.0 + 70.0 * i / 3999.0) * M_PI / 180.0;
    dense.emplace_back(2.0 * std::cos(a), 2.0 * std::sin(a), 1.0);
  }
  const auto bounds = sector_bounds(coarse);
  EXPECT_FALSE(bounds.equal_angle);
  const auto coarse_sectors = sector_of_points(coarse);
  for (std::size_t i = 0; i < coarse.size(); ++i) {
    EXPECT_EQ(bounds.sector(coarse[i]), coarse_sectors[i]) << i;
  }
  const auto dense_sectors = sector_of_points(dense);
  int differ = 0;
  for (std::size_t i = 0; i < dense.size(); ++i) {
    differ += bounds.sector(dense[i]) != dense_sectors[i] ? 1 : 0;
  }
  EXPECT_LE(differ, 3 * 10); // within a coarse step (10 dense points) of each cut
  // A full turn: equal angles, as sector_of_points.
  std::vector<Eigen::Vector3d> full;
  for (int deg = -180; deg < 180; ++deg) {
    const double a = deg * M_PI / 180.0;
    full.emplace_back(std::cos(a), std::sin(a), 0.0);
  }
  const auto full_bounds = sector_bounds(full);
  EXPECT_TRUE(full_bounds.equal_angle);
  const auto full_sectors = sector_of_points(full);
  for (std::size_t i = 0; i < full.size(); ++i) {
    EXPECT_EQ(full_bounds.sector(full[i]), full_sectors[i]) << i;
  }
}

} // namespace
