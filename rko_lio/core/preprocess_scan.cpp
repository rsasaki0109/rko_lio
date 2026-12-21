#include "preprocess_scan.hpp"
#include "voxel_down_sample.hpp"
#include <algorithm>
#include <cmath>

namespace rko_lio::core {

namespace {
Vector3dVector downsample_keypoints(const Vector3dVector& points, const double voxel_size, const LIO::Config& config) {
  if (config.legacy_voxel_downsample) return voxel_down_sample_legacy(points, voxel_size);
  if (config.centered_voxel_downsample) return voxel_down_sample_centered(points, voxel_size);
  return voxel_down_sample(points, voxel_size);
}
} // namespace

Vector3dVector correct_elevation_offset(const Vector3dVector& points, const double offset_rad) {
  Vector3dVector corrected;
  corrected.reserve(points.size());
  const double cos_offset = std::cos(offset_rad);
  const double sin_offset = std::sin(offset_rad);
  for (const auto& point : points) {
    const double horizontal = std::hypot(point.x(), point.y());
    if (horizontal < 1e-9) {
      corrected.emplace_back(point);
      continue;
    }
    // (h, z) rotated by -offset: elevation drops by the offset, the range is kept.
    const double new_horizontal = horizontal * cos_offset + point.z() * sin_offset;
    const double new_z = point.z() * cos_offset - horizontal * sin_offset;
    const double scale = new_horizontal / horizontal;
    corrected.emplace_back(point.x() * scale, point.y() * scale, new_z);
  }
  return corrected;
}

Vector3dVector
refine_keypoints(const PreprocessingResult& result, const LIO::Config& config, const double voxel_multiplier) {
  const Vector3dVector& source = config.double_downsample ? result.map_frame : result.filtered_frame;
  return downsample_keypoints(source, config.voxel_size * voxel_multiplier, config);
}

PreprocessingResult preprocess_scan(const Vector3dVector& frame, const LIO::Config& config) {
  Vector3dVector clipped_frame;
  clipped_frame.reserve(frame.size());

  std::for_each(frame.cbegin(), frame.cend(), [&](const auto& point) {
    const double point_range = point.norm();
    if (point_range > config.min_range && point_range < config.max_range) {
      clipped_frame.emplace_back(point);
    }
  });
  clipped_frame.shrink_to_fit();

  if (config.double_downsample) {
    // Compatibility mode must cover both passes: changing pass 1 changes both
    // the map input and the representatives available to pass 2.
    Vector3dVector downsampled_frame =
        config.legacy_voxel_downsample     ? voxel_down_sample_legacy(clipped_frame, config.voxel_size * 0.5)
        : config.centered_voxel_downsample ? voxel_down_sample_centered(clipped_frame, config.voxel_size * 0.5)
                                           : voxel_down_sample_sorted(clipped_frame, config.voxel_size * 0.5);
    // pass 2 feeds icp, so unsorted is fine.
    Vector3dVector keypoints = downsample_keypoints(
        downsampled_frame, config.voxel_size * std::max(0.5, config.icp_keypoint_voxel_multiplier), config);
    return {.filtered_frame = std::move(clipped_frame),
            .keypoints = std::move(keypoints),
            .map_frame = std::move(downsampled_frame)};
  }
  Vector3dVector keypoints = downsample_keypoints(clipped_frame, config.voxel_size, config);
  return {.filtered_frame = std::move(clipped_frame), .keypoints = std::move(keypoints), .map_frame = {}};
}

} // namespace rko_lio::core
