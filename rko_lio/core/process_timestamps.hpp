/*
 * MIT License
 *
 * Copyright (c) 2025 Meher V.R. Malladi.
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

/**
 * @file lio.hpp
 * Contains declarations for timestamp processing.
 */

#pragma once
#include "util.hpp"
#include <tuple>
#include <vector>

namespace rko_lio::core {

struct Timestamps {
  Nsec min;
  Nsec max;
  TimestampVector times;
};

/**
 * Configuration struct for timestamp processing.
 *
 * There was an attempt to have a one-size-fits-all approach before, but that lead to increasingly complicated branching
 * patterns. If the given defaults don't apply to your sensor for whatever reason, simply modify this config.
 */
struct TimestampProcessingConfig {
  double multiplier_to_seconds = 0;
  /** Fixed sensor-time correction applied after conversion to absolute time. */
  double offset_seconds = 0;
  bool force_absolute = false;
  bool force_relative = false;
  /**
   * For a spinning LiDAR whose clouds carry no per-point time (e.g. KITTI raw, or clouds converted
   * without the time field): derive each point's time from its azimuth in the LiDAR frame.
   * 0 = off, +1 = the head spins clockwise seen from above (azimuth decreases with time, e.g.
   * Velodyne), -1 = counter-clockwise. Only used when deskewing and the cloud has no time field.
   */
  int azimuth_spin = 0;
  /** One revolution, seconds (10 Hz sensor: 0.1). */
  double scan_period_seconds = 0.1;
  /**
   * Azimuth (degrees, LiDAR frame, 0 = +x, counter-clockwise positive) the head faced at the
   * header stamp. KITTI raw stamps each scan when the head faces forward: 0.
   */
  double azimuth_at_header_deg = 0.0;
};

/**
 * Per-point times from azimuth for a spinning LiDAR (config.azimuth_spin != 0): a point at the
 * header azimuth gets the header stamp; others are up to half a revolution before or after it.
 * config.offset_seconds is applied as in process_timestamps.
 * @throws std::invalid_argument when config.azimuth_spin is 0, the period is not positive or there
 * are no points.
 */
Timestamps timestamps_from_azimuth(const Vector3dVector& points,
                                   const Nsec header_stamp,
                                   const TimestampProcessingConfig& config);

/**
 * Process raw timestamps and calculates absolute timestamps in nanoseconds.
 *
 * The input timestamps can be either absolute or relative and may be in seconds or nanoseconds.
 * The function automatically detects whether the timestamps are in nanoseconds by checking the
 * duration spread and converts them to nanoseconds accordingly.
 * Then the case of absolute or relative time is disambiguated based on how close (or away) the min or max times are to
 * the header time.
 *
 * Alternatively you can specify `force_absolute` or `force_relative` in the config to skip the checks for automatic
 * conversion.
 *
 * @param raw_timestamps Vector of raw sensor timestamps as doubles, can be relative or absolute values.
 * @param header_stamp Reference absolute timestamp corresponding to the scan's header time.
 * @param config timestamp specific config to use in processing.
 * @return A struct containing:
 *   - The computed scan start time (absolute, Nsec),
 *   - The computed scan end time (absolute, Nsec),
 *   - A vector of all processed point timestamps converted to absolute nanoseconds (TimestampVector).
 * @throws std::runtime_error If the timestamp format or values are unrecognized or unsupported.
 */
Timestamps process_timestamps(const std::vector<double>& raw_timestamps,
                              const Nsec header_stamp,
                              const TimestampProcessingConfig& config);

} // namespace rko_lio::core
