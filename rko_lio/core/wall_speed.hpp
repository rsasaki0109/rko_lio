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
//
// In stop-and-go traffic that is not enough: a car creeping at a false 0.5 m/s fills the mean with
// the walls it stands beside. So where the IMU is quiet enough to tell, a standstill sets the speed
// to zero and shows the accelerometer's bias, which then carries the speed through the start.

#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace rko_lio::core {

struct WallSpeedConfig {
  /** Start a correction above this speed (m/s). */
  double min_speed_mps = 0.5;
  /** Agreement ends one only above this speed: a stalled registration agrees with a slow car, too. */
  double exit_min_speed_mps = 2.0;
  /** Search this far (m/s) around the speed so far. */
  double search_mps = 1.6;
  /** Least correlation of a scan pair that counts. */
  double min_correlation = 0.2;
  /** Correct the registration once the walls are faster than it by more than this (m/s), or by this
   *  share of their speed if that is less... */
  double enter_disagreement_mps = 1.0;
  double enter_disagreement_share = 0.4;
  /** ...and the sum over the scans of how much better they correlate at their own speed reaches this. */
  double enter_evidence = 1.0;
  /** So many scans of agreement within `exit_agreement_mps` in a row end the correction. */
  int exit_scans = 30;
  double exit_agreement_mps = 0.5;
  /** So do so many of a registration faster than the walls: they are traffic, then. */
  int exit_slower_scans = 10;
};

/**
 * A vehicle at rest, from the IMU: over the last second neither gyroscope nor accelerometer moves.
 * A running engine or a noisy IMU hides that; then it never says so.
 */
class Standstill {
public:
  void add(const Eigen::Vector3d& gyroscope, const Eigen::Vector3d& accelerometer) {
    Sums& sums = _scans.back();
    ++sums.n;
    sums.gyroscope += gyroscope;
    sums.accelerometer += accelerometer;
    sums.gyroscope_squares += gyroscope.squaredNorm();
    sums.accelerometer_squares += accelerometer.squaredNorm();
  }

  /** At the end of each scan. */
  bool next_scan() {
    Sums all;
    bool complete = _scans.size() == kScans;
    for (const Sums& sums : _scans) {
      complete = complete && sums.n > 0;
      all.n += sums.n;
      all.gyroscope += sums.gyroscope;
      all.accelerometer += sums.accelerometer;
      all.gyroscope_squares += sums.gyroscope_squares;
      all.accelerometer_squares += sums.accelerometer_squares;
    }
    if (_scans.size() == kScans) {
      _scans.pop_front();
    }
    _scans.emplace_back();
    const auto quiet = [&all](const Eigen::Vector3d& sum, const double squares, const double deviation) {
      return squares / all.n - (sum / all.n).squaredNorm() < deviation * deviation;
    };
    return complete && quiet(all.gyroscope, all.gyroscope_squares, kGyroscope) &&
           quiet(all.accelerometer, all.accelerometer_squares, kAccelerometer);
  }

private:
  static constexpr std::size_t kScans = 10;
  static constexpr double kGyroscope = 0.001;    // rad/s
  static constexpr double kAccelerometer = 0.06; // m/s^2
  struct Sums {
    int n = 0;
    Eigen::Vector3d gyroscope = Eigen::Vector3d::Zero(), accelerometer = Eigen::Vector3d::Zero();
    double gyroscope_squares = 0.0, accelerometer_squares = 0.0;
  };
  std::deque<Sums> _scans{Sums{}};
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
   * registration's speed along it; `acceleration`: the accelerometer's; `standing`: known to be at rest.
   */
  template <typename Points>
  Result update(const Points& points,
                const std::vector<double>& seconds,
                const std::vector<float>& intensities,
                const Eigen::Vector3d& origin,
                const Eigen::Matrix3d& rotation,
                const Eigen::Vector3d& axis,
                const double registered_speed,
                const double acceleration,
                const bool standing,
                const WallSpeedConfig& config) {
    Scan scan = make_scan(points, seconds, intensities, origin, rotation, axis);
    Result result;
    if (standing && _speed) {
      // The one speed that is known for sure, and all the accelerometer shows is its bias.
      _speed = 0.0;
      _acceleration_bias += 0.1 * (acceleration - _acceleration_bias);
      _missed = 0;
      _evidence = 0.0;
      _agreements = _refuted = _slower = 0;
      _stood = scan.end;
      result.correct = _correcting;
      corrected_scan_count += _correcting ? 1U : 0U;
      push(std::move(scan), 0.0);
      return result;
    }
    const bool long_enough = _mean_scans.size() >= kHistory / 2;
    // Start from the registration, and again when the walls no longer tell or agree with it.
    if (!_speed || (!_correcting && (_missed > kMaxMissed || !long_enough))) {
      restart(registered_speed);
    }
    if (long_enough) {
      measure(scan, registered_speed, acceleration, axis, config, result);
    }
    if (result.measured) {
      _missed = 0;
    } else {
      ++_missed;
    }
    // Traffic alongside goes the car's way: taken for walls, it makes the car seem slower, never
    // faster. So walls faster than the registration are believed, slower ones are not.
    const double excess = *_speed - registered_speed;
    if (_correcting) {
      _speed = std::max(0.0, *_speed);
      // At a standstill a stalled registration agrees, too: that proves nothing.
      if (*_speed >= config.exit_min_speed_mps)
        _agreements = std::abs(excess) < config.exit_agreement_mps ? _agreements + 1 : 0;
      _slower = result.measured && excess < -config.enter_disagreement_mps ? _slower + 1 : 0;
      if (_agreements >= config.exit_scans || _slower >= config.exit_slower_scans || _missed > kMaxMissed)
        restart(registered_speed);
    } else {
      // How much better the walls fit their own speed than the registration's, summed up.
      const double enough = std::min(config.enter_disagreement_mps, config.enter_disagreement_share * *_speed);
      if (*_speed >= config.min_speed_mps && excess > enough) {
        _evidence = std::max(0.0, _evidence + std::clamp(result.correlation - result.at_registered, -0.1, 0.2));
      } else {
        _evidence = std::max(0.0, _evidence - 0.1);
      }
      _slower = excess < -config.enter_disagreement_mps ? _slower + 1 : 0;
      // The sensor's own pattern can win for a moment at zero speed; the truth wins for good.
      _refuted = result.measured && excess > enough && result.at_registered >= result.correlation ? _refuted + 1 : 0;
      if (_slower > 3 || _refuted > kMaxMissed) {
        restart(registered_speed);
      } else if (_evidence >= config.enter_evidence) {
        _correcting = true;
        _slower = 0;
        ++correction_count;
      }
    }
    result.speed = *_speed;
    result.correct = _correcting;
    corrected_scan_count += _correcting ? 1U : 0U;
    push(std::move(scan), std::abs(*_speed));
    return result;
  }

  bool correcting() const { return _correcting; }

  std::size_t correction_count = 0;
  std::size_t corrected_scan_count = 0;

private:
  static constexpr double kSpacing = 0.15;    // m at least between scans of the mean
  static constexpr std::size_t kHistory = 40; // scans of the mean (4 s at 10 Hz)
  static constexpr std::size_t kLag = 2;      // scans between the two compared
  static constexpr double kGain = 0.3, kBiasGain = 0.01;
  static constexpr double kMaxBias = 1.0; // m/s^2
  static constexpr int kMaxMissed = 30;   // scans without a measurement after which the walls' speed is dropped
  static constexpr double kReach = 25.0;  // m ahead and behind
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

  /** Only scans some way apart go into the mean: at a standstill the walls would, too, and could not
   *  be seen to move off again. */
  void push(Scan&& scan, const double speed) {
    const auto shared = std::make_shared<Scan>(std::move(scan));
    if (!_recent.empty()) {
      _travel += speed * (shared->end - _recent.back()->end);
    }
    _recent.push_back(shared);
    if (_recent.size() > kLag) {
      _recent.pop_front();
    }
    if (_travel < kSpacing) {
      return;
    }
    _travel = 0.0;
    add(*shared, 1.0F);
    _mean_scans.push_back(shared);
    if (_mean_scans.size() > kHistory) {
      add(*_mean_scans.front(), -1.0F);
      _mean_scans.pop_front();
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
    const Eigen::Vector3f side = (reference.transpose() * Eigen::Vector3d::UnitZ()).cast<float>().cross(u).normalized();
    const Eigen::Vector3f up = u.cross(side);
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

  /** Each side of the road counts the same: a lorry alongside has a stronger pattern than a wall. */
  static double correlate(const Grid& a, const Grid& b) {
    double sum = 0.0;
    int sides = 0;
    for (const bool left : {false, true}) {
      double ab = 0.0, aa = 0.0, bb = 0.0;
      int n = 0;
      for (int r = 0; r < kAround; ++r) {
        if ((r >= kAround / 4 && r < 3 * kAround / 4) != left)
          continue;
        for (int i = r * kAlong; i < (r + 1) * kAlong; ++i) {
          if (a.count[i] < 0.5F || b.count[i] < 0.5F)
            continue;
          ab += a.value[i] * b.value[i];
          aa += a.value[i] * a.value[i];
          bb += b.value[i] * b.value[i];
          ++n;
        }
      }
      if (n > 100 && aa > 0.0 && bb > 0.0) {
        sum += ab / std::sqrt(aa * bb);
        ++sides;
      }
    }
    return sides > 0 ? sum / sides : 0.0;
  }

  void measure(Scan& scan,
               const double registered_speed,
               const double acceleration,
               const Eigen::Vector3d& axis,
               const WallSpeedConfig& config,
               Result& result) {
    if (_recent.size() < kLag)
      return;
    Scan& before = *_recent.front();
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
    // Around the speed so far carried on by the accelerometer; wider once it is lost.
    const double dt = std::clamp(scan.end - _recent.back()->end, 0.0, 0.5);
    const double predicted = *_speed + (acceleration - _acceleration_bias) * dt;
    double reach = config.search_mps * (_correcting ? std::min(1.0 + 0.25 * _missed, 3.0) : 1.0);
    double slowing = 1.0;
    if (_stood) {
      // After a standstill the accelerometer, its bias just seen, tells the speed well for a while,
      // and what is left of the sensor's own pattern is still near: it draws the speed to zero, never up.
      slowing = std::min(1.0, (0.3 + 0.1 * (scan.end - *_stood)) / config.search_mps);
      reach *= slowing;
    }
    const int half = static_cast<int>(std::lround(reach / kStep));
    std::vector<double> raw(2 * half + 1), score(2 * half + 1);
    int best = 0;
    for (int j = 0; j <= 2 * half; ++j) {
      const double d = (j - half) * kStep;
      raw[j] = at(predicted + d);
      score[j] = raw[j] - 0.4 * (d / reach) * (d / reach);
      if (score[j] > score[best])
        best = j;
    }
    result.correlation = raw[best];
    result.at_registered = at(registered_speed);
    const double peak = predicted + (best - half) * kStep;
    if (raw[best] < config.min_correlation || best == 0 || best == 2 * half)
      return;
    const double curve = score[best - 1] - 2.0 * score[best] + score[best + 1];
    const double fine = curve < 0.0 ? 0.5 * kStep * (score[best - 1] - score[best + 1]) / curve : 0.0;
    const double innovation = peak + fine - predicted;
    const double weight = innovation < 0.0 ? slowing : 1.0;
    *_speed = predicted + weight * kGain * innovation;
    if (dt > 0.0) {
      _acceleration_bias = std::clamp(_acceleration_bias - weight * kBiasGain * innovation / dt, -kMaxBias, kMaxBias);
    }
    result.measured = true;
  }

  void restart(const double speed) {
    _speed = speed;
    _acceleration_bias = 0.0;
    _correcting = false;
    _evidence = 0.0;
    _agreements = _refuted = _slower = 0;
  }

  std::deque<std::shared_ptr<Scan>> _mean_scans, _recent;
  double _acceleration_bias = 0.0; // m/s^2, mostly gravity on a slope
  std::optional<double> _stood;    // s, the last scan at rest
  double _travel = 0.0;            // m since the last scan of the mean
  std::vector<float> _sum, _count;
  Grid _a, _b;
  std::optional<double> _speed;
  bool _correcting = false;
  double _evidence = 0.0;
  int _agreements = 0, _missed = 0, _refuted = 0, _slower = 0;
};

} // namespace rko_lio::core
