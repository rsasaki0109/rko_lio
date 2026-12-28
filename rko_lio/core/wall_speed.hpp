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

// A vehicle's speed along a tunnel from the reflectivity of its walls.
//
// Between smooth walls the strongest pattern in a scan travels with the sensor: the curves its
// beams draw on the walls, each beam's own bias, the fall of the intensity with range and
// incidence. A registration sees that pattern stand still and stalls at zero speed. It is the same
// from scan to scan, so its mean over the last seconds, per beam direction, removes it. What is
// left belongs to the walls (joints, stains, signs, paint) and slides past at the true speed: two
// scans 0.2 s apart correlate at it. A vehicle's speed cannot jump, so the search stays near the
// speed so far, which keeps it off what is left of the pattern at zero.

#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <vector>

namespace rko_lio::core {

struct WallSpeedConfig {
  /** Work above this speed (m/s): below it, the walls themselves are in the mean. */
  double min_speed_mps = 2.0;
  /** Search this far (m/s) around the speed so far. */
  double search_mps = 1.6;
  /** Least correlation of a scan pair that counts. */
  double min_correlation = 0.2;
  /** Correct the registration once the walls contradict it by more than this (m/s)... */
  double enter_disagreement_mps = 0.7;
  /** ...and correlate better at their own speed than at its, by this. */
  double enter_correlation_margin = 0.1;
  /** Both over so many scans in a row; and as many of agreement end the correction. */
  int confirm_scans = 10;
  /** Agreement, to end it (m/s). */
  double exit_agreement_mps = 0.5;
};

class WallSpeed {
public:
  struct Result {
    double speed = 0.0;         // m/s along the axis
    double correlation = 0.0;   // at the speed
    double at_registered = 0.0; // correlation at the registration's speed
    bool measured = false;      // this scan pair counted
    bool correct = false;       // use `speed` in place of the registration's
  };

  /**
   * One scan. `points`, `seconds` (any common origin) and `intensities` belong together; the points
   * are in the body frame, `origin` is the LiDAR in it. `rotation`: the body's attitude at the
   * scan's end; `axis`: the unit direction of travel in the body frame; `registered_speed`: the
   * registration's speed along it.
   */
  template <typename Points>
  Result update(const Points& points,
                const std::vector<double>& seconds,
                const std::vector<float>& intensities,
                const Eigen::Vector3d& origin,
                const Eigen::Matrix3d& rotation,
                const Eigen::Vector3d& axis,
                const double registered_speed,
                const WallSpeedConfig& config) {
    Scan scan = make_scan(points, seconds, intensities, origin, rotation, axis);
    Result result;
    const bool long_enough = _scans.size() >= kHistory / 2;
    // Start from the registration, and again when the walls no longer tell or agree with it.
    if (!_speed || (!_correcting && (_missed > kMaxMissed || *_speed < config.min_speed_mps))) {
      _speed = registered_speed;
    }
    if (long_enough && *_speed >= config.min_speed_mps) {
      measure(scan, registered_speed, axis, config, result);
    }
    if (result.measured) {
      _missed = 0;
    } else {
      ++_missed;
    }
    result.speed = *_speed;
    const double disagreement = std::abs(*_speed - registered_speed);
    if (_correcting) {
      _agreements = disagreement < config.exit_agreement_mps ? _agreements + 1 : 0;
      if (_agreements >= config.confirm_scans || _missed > kMaxMissed || *_speed < config.min_speed_mps)
        reset_state();
    } else if (result.measured && disagreement > config.enter_disagreement_mps &&
               result.correlation > result.at_registered + config.enter_correlation_margin) {
      if (++_doubts >= config.confirm_scans) {
        _correcting = true;
        _agreements = 0;
        ++correction_count;
      }
    } else {
      _doubts = std::max(0, _doubts - 1);
      // The sensor's own pattern can win for a moment at zero speed; the truth wins for good.
      const bool refuted =
          result.measured && disagreement > config.enter_disagreement_mps && result.at_registered >= result.correlation;
      _refuted = refuted ? _refuted + 1 : 0;
      if (_refuted > kMaxMissed) {
        _speed = registered_speed;
        _refuted = 0;
      }
    }
    result.correct = _correcting;
    corrected_scan_count += _correcting ? 1U : 0U;
    push(std::move(scan));
    return result;
  }

  bool correcting() const { return _correcting; }

  std::size_t correction_count = 0;
  std::size_t corrected_scan_count = 0;

private:
  static constexpr std::size_t kHistory = 40; // scans of the mean (4 s at 10 Hz)
  static constexpr std::size_t kLag = 2;      // scans between the two compared
  static constexpr int kMaxMissed = 30;       // scans without a measurement after which the walls' speed is dropped
  static constexpr double kReach = 25.0;      // m ahead and behind
  static constexpr double kNear = 2.5, kFar = 12.0; // m to the side
  static constexpr double kLow = -1.2, kHigh = 2.4; // m above the LiDAR: no road, no ceiling
  static constexpr double kCell = 0.1;              // m along the axis
  static constexpr int kAround = 72;                // cells around the axis
  static constexpr int kAlong = 700;
  static constexpr int kSmooth = 15;                        // cells to each side taken as the local mean
  static constexpr int kElevations = 720, kAzimuths = 1800; // directions of the mean: 0.25 x 0.2 degrees

  struct Scan {
    std::vector<int32_t> pixel;
    std::vector<float> value, along, around, time; // time: s before the scan's end
    double end = 0.0;
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    std::vector<Eigen::Vector3f> point;
  };

  template <typename Points>
  Scan make_scan(const Points& points,
                 const std::vector<double>& seconds,
                 const std::vector<float>& intensities,
                 const Eigen::Vector3d& origin,
                 const Eigen::Matrix3d& rotation,
                 const Eigen::Vector3d& axis) const {
    Scan scan;
    scan.rotation = rotation;
    scan.end = seconds.empty() ? 0.0 : *std::max_element(seconds.begin(), seconds.end());
    const Eigen::Vector3d up = rotation.transpose() * Eigen::Vector3d::UnitZ();
    const Eigen::Vector3d across = up.cross(axis).normalized();
    for (std::size_t i = 0; i < points.size(); ++i) {
      if (!std::isfinite(intensities[i]))
        continue; // would stay in the mean for good
      const Eigen::Vector3d ray = points[i] - origin;
      const double along = ray.dot(axis);
      if (!(std::abs(along) < kReach))
        continue;
      const double height = ray.dot(up), side = std::abs(ray.dot(across));
      if (height < kLow || height > kHigh || side < kNear || side > kFar)
        continue;
      const double elevation = std::asin(std::clamp(ray.z() / ray.norm(), -1.0, 1.0));
      const double azimuth = std::atan2(ray.y(), ray.x());
      const int e = std::clamp(static_cast<int>((elevation / M_PI + 0.5) * kElevations), 0, kElevations - 1);
      const int a = static_cast<int>((azimuth / (2.0 * M_PI) + 0.5) * kAzimuths) % kAzimuths;
      scan.pixel.push_back(e * kAzimuths + a);
      scan.value.push_back(intensities[i]);
      scan.time.push_back(static_cast<float>(seconds[i] - scan.end));
      scan.point.push_back(ray.cast<float>());
    }
    return scan;
  }

  void add(const Scan& scan, const float sign) {
    if (_sum.empty()) {
      _sum.assign(static_cast<std::size_t>(kElevations) * kAzimuths, 0.0F);
      _count.assign(_sum.size(), 0.0F);
    }
    for (std::size_t i = 0; i < scan.pixel.size(); ++i) {
      _sum[scan.pixel[i]] += sign * scan.value[i];
      _count[scan.pixel[i]] += sign;
    }
  }

  void push(Scan&& scan) {
    add(scan, 1.0F);
    _scans.push_back(std::move(scan));
    if (_scans.size() > kHistory) {
      add(_scans.front(), -1.0F);
      _scans.pop_front();
    }
  }

  /** The scan's intensities less their mean in the same direction, clipped; NaN where unknown. */
  std::vector<float> residuals(const Scan& scan) const {
    std::vector<float> out(scan.value.size(), std::numeric_limits<float>::quiet_NaN());
    std::vector<float> size;
    for (std::size_t i = 0; i < out.size(); ++i) {
      const int p = scan.pixel[i], row = p / kAzimuths * kAzimuths, a = p - row;
      float sum = 0.0F, count = 0.0F;
      for (const int q : {(a + kAzimuths - 1) % kAzimuths, a, (a + 1) % kAzimuths}) {
        sum += _sum[row + q];
        count += _count[row + q];
      }
      if (count < 8.5F)
        continue;
      out[i] = scan.value[i] - sum / count;
      size.push_back(std::abs(out[i]));
    }
    if (size.size() < 200)
      return {};
    const auto nth = size.begin() + static_cast<std::ptrdiff_t>(0.95 * static_cast<double>(size.size()));
    std::nth_element(size.begin(), nth, size.end());
    for (float& v : out)
      v = std::clamp(v, -*nth, *nth); // NaN stays NaN
    return out;
  }

  struct Grid {
    std::vector<float> value = std::vector<float>(static_cast<std::size_t>(kAround) * kAlong);
    std::vector<float> count = std::vector<float>(static_cast<std::size_t>(kAround) * kAlong);
  };

  /** Where the points lie along and around the axis of `reference`'s body. */
  static void unroll(Scan& scan, const Eigen::Matrix3d& reference, const Eigen::Vector3d& axis) {
    const Eigen::Matrix3f turn = (reference.transpose() * scan.rotation).cast<float>();
    const Eigen::Vector3f u = axis.cast<float>();
    const Eigen::Vector3f side = u.unitOrthogonal(), up = u.cross(side);
    scan.along.resize(scan.point.size());
    scan.around.resize(scan.point.size());
    for (std::size_t i = 0; i < scan.point.size(); ++i) {
      const Eigen::Vector3f p = turn * scan.point[i];
      scan.along[i] = p.dot(u);
      scan.around[i] = (std::atan2(p.dot(up), p.dot(side)) / static_cast<float>(2.0 * M_PI) + 0.5F) * kAround;
    }
  }

  /** The residuals on the walls, had the body gone at `speed`, less their mean over 3 m along. */
  static void fill(const Scan& scan,
                   const std::vector<float>& residual,
                   const double speed,
                   const double reference_time,
                   Grid& grid) {
    std::fill(grid.value.begin(), grid.value.end(), 0.0F);
    std::fill(grid.count.begin(), grid.count.end(), 0.0F);
    const auto v = static_cast<float>(speed);
    const auto offset = static_cast<float>(scan.end - reference_time);
    for (std::size_t i = 0; i < residual.size(); ++i) {
      if (!(residual[i] == residual[i]))
        continue;
      const int a =
          static_cast<int>((scan.along[i] + v * (scan.time[i] + offset)) / static_cast<float>(kCell)) + kAlong / 2;
      if (a < 0 || a >= kAlong)
        continue;
      const int r = std::min(kAround - 1, static_cast<int>(scan.around[i]));
      grid.value[r * kAlong + a] += residual[i];
      grid.count[r * kAlong + a] += 1.0F;
    }
    float line[kAlong];
    for (int r = 0; r < kAround; ++r) {
      float* const value = &grid.value[r * kAlong];
      const float* const count = &grid.count[r * kAlong];
      float sum = 0.0F, n = 0.0F;
      for (int a = 0; a < kSmooth; ++a) {
        sum += value[a];
        n += count[a];
      }
      for (int a = 0; a < kAlong; ++a) {
        if (a + kSmooth < kAlong) {
          sum += value[a + kSmooth];
          n += count[a + kSmooth];
        }
        if (a - kSmooth - 1 >= 0) {
          sum -= value[a - kSmooth - 1];
          n -= count[a - kSmooth - 1];
        }
        line[a] = count[a] > 0.5F ? value[a] / count[a] - sum / std::max(n, 1.0F) : 0.0F;
      }
      std::copy(line, line + kAlong, value);
    }
  }

  static double correlate(const Grid& a, const Grid& b) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    int n = 0;
    for (std::size_t i = 0; i < a.value.size(); ++i) {
      if (a.count[i] < 0.5F || b.count[i] < 0.5F)
        continue;
      ab += a.value[i] * b.value[i];
      aa += a.value[i] * a.value[i];
      bb += b.value[i] * b.value[i];
      ++n;
    }
    return n > 100 && aa > 0.0 && bb > 0.0 ? ab / std::sqrt(aa * bb) : 0.0;
  }

  void measure(Scan& scan,
               const double registered_speed,
               const Eigen::Vector3d& axis,
               const WallSpeedConfig& config,
               Result& result) {
    Scan& before = _scans[_scans.size() - kLag];
    const std::vector<float> now_values = residuals(scan), before_values = residuals(before);
    if (now_values.empty() || before_values.empty())
      return;
    unroll(scan, before.rotation, axis);
    unroll(before, before.rotation, axis);
    const auto at = [&](const double speed) {
      fill(before, before_values, speed, before.end, _a);
      fill(scan, now_values, speed, before.end, _b);
      return correlate(_a, _b);
    };
    constexpr double kStep = 0.1;
    const int half = static_cast<int>(std::lround(config.search_mps / kStep));
    std::vector<double> raw(2 * half + 1), score(2 * half + 1);
    int best = 0;
    for (int j = 0; j <= 2 * half; ++j) {
      const double d = (j - half) * kStep;
      raw[j] = at(*_speed + d);
      score[j] = raw[j] - 0.16 * d * d;
      if (score[j] > score[best])
        best = j;
    }
    result.correlation = raw[best];
    result.at_registered = at(registered_speed);
    const double peak = *_speed + (best - half) * kStep;
    if (raw[best] < config.min_correlation || best == 0 || best == 2 * half || std::abs(peak) < 0.3)
      return;
    const double curve = score[best - 1] - 2.0 * score[best] + score[best + 1];
    const double fine = curve < 0.0 ? 0.5 * kStep * (score[best - 1] - score[best + 1]) / curve : 0.0;
    *_speed += 0.3 * (peak + fine - *_speed);
    result.measured = true;
  }

  void reset_state() {
    _correcting = false;
    _doubts = _agreements = _refuted = 0;
  }

  std::deque<Scan> _scans;
  std::vector<float> _sum, _count;
  Grid _a, _b;
  std::optional<double> _speed;
  bool _correcting = false;
  int _doubts = 0, _agreements = 0, _missed = 0, _refuted = 0;
};

} // namespace rko_lio::core
