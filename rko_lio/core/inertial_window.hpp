/*
 * MIT License
 *
 * Copyright (c) 2026 rsasaki0109.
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

#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <sophus/se3.hpp>
#include <sophus/so3.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <vector>

namespace rko_lio::core {

/** IMU preintegration between two scans in the frame of the first (Forster et al.),
 *  with first-order corrections for changes of the accelerometer and gyroscope biases
 *  away from the ones the samples were integrated with. Gravity is not removed. */
struct ImuPreintegration {
  double dt = 0.0;
  Sophus::SO3d dR;
  Eigen::Vector3d dv = Eigen::Vector3d::Zero();
  Eigen::Vector3d dp = Eigen::Vector3d::Zero();
  Eigen::Matrix3d dR_dbg = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d dv_dba = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d dv_dbg = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d dp_dba = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d dp_dbg = Eigen::Matrix3d::Zero();
  /** Biases the samples were corrected with before add(). */
  Eigen::Vector3d accelerometer_bias = Eigen::Vector3d::Zero();
  Eigen::Vector3d gyroscope_bias = Eigen::Vector3d::Zero();

  /** Add one sample (bias-corrected angular velocity and specific force) held for ``step`` s. */
  void add(const Eigen::Vector3d& angular_velocity, const Eigen::Vector3d& specific_force, const double step) {
    if (step <= 0.0) {
      return;
    }
    const Eigen::Matrix3d R = dR.matrix();
    const Eigen::Matrix3d a_hat = Sophus::SO3d::hat(specific_force);
    dp += dv * step + 0.5 * R * specific_force * step * step;
    dp_dba += dv_dba * step - 0.5 * R * step * step;
    dp_dbg += dv_dbg * step - 0.5 * R * a_hat * dR_dbg * step * step;
    dv += R * specific_force * step;
    dv_dba -= R * step;
    dv_dbg -= R * a_hat * dR_dbg * step;
    const Eigen::Vector3d phi = angular_velocity * step;
    const Sophus::SO3d increment = Sophus::SO3d::exp(phi);
    dR_dbg = increment.inverse().matrix() * dR_dbg - right_jacobian(phi) * step;
    dR = dR * increment;
    dt += step;
  }

  static Eigen::Matrix3d right_jacobian(const Eigen::Vector3d& phi) {
    const double angle = phi.norm();
    const Eigen::Matrix3d phi_hat = Sophus::SO3d::hat(phi);
    if (angle < 1e-6) {
      return Eigen::Matrix3d::Identity() - 0.5 * phi_hat;
    }
    return Eigen::Matrix3d::Identity() - (1.0 - std::cos(angle)) / (angle * angle) * phi_hat +
           (angle - std::sin(angle)) / (angle * angle * angle) * phi_hat * phi_hat;
  }
};

/** BIEVR-LIO style inertial window: the registered poses of the last scans are held
 *  fixed, and the velocity at every scan and the accelerometer and gyroscope biases are
 *  solved from the IMU preintegration between them (Gauss-Newton). The registration
 *  never sees the IMU; the IMU only gives the next prediction and deskew a velocity and
 *  biases that agree with seconds of registered motion instead of the last few scans.
 *  The first velocity of the window is held at its previous estimate. */
class InertialWindow {
public:
  struct Config {
    /** Window length (s). */
    double length_sec = 10.0;
    /** Intervals needed before a solve. */
    std::size_t min_intervals = 10;
    /** Residual weights (1 / sigma) of the rotation (rad), velocity (m/s) and position (m). */
    double rotation_weight = 1.0;
    double velocity_weight = 1.0;
    double position_weight = 1.0;
    /** Weights (1 / sigma) of priors pulling the biases to their previous estimates. */
    double accelerometer_bias_prior_weight = 1.0;
    double gyroscope_bias_prior_weight = 10.0;
    /** Bias magnitude limits (0: none). */
    double max_accelerometer_bias = 1.0;
    double max_gyroscope_bias = 0.1;
    int iterations = 2;
  };

  struct State {
    double time = 0.0;
    Sophus::SE3d pose;
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
  };

  InertialWindow() = default;
  explicit InertialWindow(const Config& config) : _config(config) {}

  void reset() {
    _states.clear();
    _intervals.clear();
  }

  /** Start from the current biases (the ones the next samples will be corrected with). */
  void set_biases(const Eigen::Vector3d& accelerometer, const Eigen::Vector3d& gyroscope) {
    _accelerometer_bias = accelerometer;
    _gyroscope_bias = gyroscope;
  }

  /** Add a registered scan. ``preintegration`` covers the IMU since the previous scan and
   *  is ignored for the first state. ``velocity`` (world) seeds the new state. */
  void add(const double time, const Sophus::SE3d& pose, const Eigen::Vector3d& velocity,
           const ImuPreintegration& preintegration) {
    if (!_states.empty()) {
      _intervals.push_back(preintegration);
    }
    _states.push_back({time, pose, velocity});
    while (_states.size() > 2 && time - _states.front().time > _config.length_sec) {
      _states.pop_front();
      _intervals.pop_front();
    }
  }

  /** Solve; false when there are too few intervals (the estimates are unchanged). */
  bool solve(const Eigen::Vector3d& gravity) {
    const std::size_t m = _intervals.size();
    if (m < std::max<std::size_t>(1, _config.min_intervals)) {
      return false;
    }
    // Unknowns: velocities of states 1..m (state 0 is held), accelerometer bias, gyro bias. An
    // interval ties a velocity to the next one and to the biases only, so the normal equations
    // are block tridiagonal with a border for the biases, solved in time linear in m.
    const Eigen::Vector3d accelerometer_prior = _accelerometer_bias;
    const Eigen::Vector3d gyroscope_prior = _gyroscope_bias;
    for (int iteration = 0; iteration < std::max(1, _config.iterations); ++iteration) {
      _rows.assign(m, VelocityRow{});
      Matrix6d H_bias = Matrix6d::Zero();
      Vector6d b_bias = Vector6d::Zero();
      for (std::size_t k = 0; k < m; ++k) {
        const ImuPreintegration& pre = _intervals[k];
        const State& si = _states[k];
        const State& sj = _states[k + 1];
        const Eigen::Matrix3d Ri_T = si.pose.so3().inverse().matrix();
        const Eigen::Vector3d dba = _accelerometer_bias - pre.accelerometer_bias;
        const Eigen::Vector3d dbg = _gyroscope_bias - pre.gyroscope_bias;
        const double dt = pre.dt;
        // 9 residuals [rotation, velocity, position] and their Jacobians in the unknowns
        // that appear: v_i (if free), v_j, ba, bg.
        Eigen::Matrix<double, 9, 1> r;
        Eigen::Matrix<double, 9, 3> J_vi = Eigen::Matrix<double, 9, 3>::Zero();
        Eigen::Matrix<double, 9, 3> J_vj = Eigen::Matrix<double, 9, 3>::Zero();
        Eigen::Matrix<double, 9, 3> J_ba = Eigen::Matrix<double, 9, 3>::Zero();
        Eigen::Matrix<double, 9, 3> J_bg = Eigen::Matrix<double, 9, 3>::Zero();
        const Sophus::SO3d corrected = pre.dR * Sophus::SO3d::exp(pre.dR_dbg * dbg);
        r.segment<3>(0) = (corrected.inverse() * si.pose.so3().inverse() * sj.pose.so3()).log();
        J_bg.block<3, 3>(0, 0) = -pre.dR_dbg;
        r.segment<3>(3) = Ri_T * (sj.velocity - si.velocity - gravity * dt) - (pre.dv + pre.dv_dba * dba + pre.dv_dbg * dbg);
        J_vi.block<3, 3>(3, 0) = -Ri_T;
        J_vj.block<3, 3>(3, 0) = Ri_T;
        J_ba.block<3, 3>(3, 0) = -pre.dv_dba;
        J_bg.block<3, 3>(3, 0) = -pre.dv_dbg;
        r.segment<3>(6) = Ri_T * (sj.pose.translation() - si.pose.translation() - si.velocity * dt - 0.5 * gravity * dt * dt) -
                          (pre.dp + pre.dp_dba * dba + pre.dp_dbg * dbg);
        J_vi.block<3, 3>(6, 0) = -Ri_T * dt;
        J_ba.block<3, 3>(6, 0) = -pre.dp_dba;
        J_bg.block<3, 3>(6, 0) = -pre.dp_dbg;
        Eigen::Matrix<double, 9, 1> w;
        w << Eigen::Vector3d::Constant(_config.rotation_weight), Eigen::Vector3d::Constant(_config.velocity_weight),
            Eigen::Vector3d::Constant(_config.position_weight);
        r = w.asDiagonal() * r;
        J_vi = w.asDiagonal() * J_vi;
        J_vj = w.asDiagonal() * J_vj;
        J_ba = w.asDiagonal() * J_ba;
        J_bg = w.asDiagonal() * J_bg;
        Eigen::Matrix<double, 9, 6> J_bias;
        J_bias << J_ba, J_bg;
        VelocityRow& row_j = _rows[k];
        row_j.H.noalias() += J_vj.transpose() * J_vj;
        row_j.H_bias.noalias() += J_vj.transpose() * J_bias;
        row_j.b.noalias() += J_vj.transpose() * r;
        if (k > 0) {
          VelocityRow& row_i = _rows[k - 1];
          row_i.H.noalias() += J_vi.transpose() * J_vi;
          row_i.H_next.noalias() += J_vi.transpose() * J_vj;
          row_i.H_bias.noalias() += J_vi.transpose() * J_bias;
          row_i.b.noalias() += J_vi.transpose() * r;
        }
        H_bias.noalias() += J_bias.transpose() * J_bias;
        b_bias.noalias() += J_bias.transpose() * r;
      }
      // Bias priors.
      const double wa = _config.accelerometer_bias_prior_weight;
      const double wg = _config.gyroscope_bias_prior_weight;
      H_bias.diagonal().head<3>().array() += wa * wa;
      b_bias.head<3>() += wa * wa * (_accelerometer_bias - accelerometer_prior);
      H_bias.diagonal().tail<3>().array() += wg * wg;
      b_bias.tail<3>() += wg * wg * (_gyroscope_bias - gyroscope_prior);
      // Eliminate the velocities from the oldest on, then substitute back from the biases.
      for (std::size_t k = 0; k < m; ++k) {
        VelocityRow& row = _rows[k];
        const Eigen::LLT<Eigen::Matrix3d> llt(row.H);
        if (llt.info() != Eigen::Success) {
          return false;
        }
        const Eigen::Matrix<double, 3, 6> bias_part = llt.solve(row.H_bias);
        const Eigen::Vector3d b_part = llt.solve(row.b);
        if (k + 1 < m) {
          VelocityRow& next = _rows[k + 1];
          const Eigen::Matrix3d next_part = llt.solve(row.H_next);
          next.H.noalias() -= row.H_next.transpose() * next_part;
          next.H_bias.noalias() -= row.H_next.transpose() * bias_part;
          next.b.noalias() -= row.H_next.transpose() * b_part;
          row.H_next = next_part;
        }
        H_bias.noalias() -= row.H_bias.transpose() * bias_part;
        b_bias.noalias() -= row.H_bias.transpose() * b_part;
        row.H_bias = bias_part;
        row.b = b_part;
      }
      const Vector6d dx_bias = H_bias.ldlt().solve(-b_bias);
      for (std::size_t k = m; k-- > 0;) {
        VelocityRow& row = _rows[k];
        row.b = -row.b - row.H_bias * dx_bias;
        if (k + 1 < m) {
          row.b -= row.H_next * _rows[k + 1].b;
        }
        if (!row.b.allFinite()) {
          return false;
        }
      }
      if (!dx_bias.allFinite()) {
        return false;
      }
      for (std::size_t k = 1; k <= m; ++k) {
        _states[k].velocity += _rows[k - 1].b;
      }
      _accelerometer_bias += dx_bias.head<3>();
      _gyroscope_bias += dx_bias.tail<3>();
      clamp(_accelerometer_bias, _config.max_accelerometer_bias);
      clamp(_gyroscope_bias, _config.max_gyroscope_bias);
    }
    ++_solves;
    return true;
  }

  const std::deque<State>& states() const { return _states; }
  Eigen::Vector3d latest_velocity() const { return _states.empty() ? Eigen::Vector3d::Zero() : _states.back().velocity; }
  const Eigen::Vector3d& accelerometer_bias() const { return _accelerometer_bias; }
  const Eigen::Vector3d& gyroscope_bias() const { return _gyroscope_bias; }
  std::size_t solves() const { return _solves; }

private:
  using Matrix6d = Eigen::Matrix<double, 6, 6>;
  using Vector6d = Eigen::Matrix<double, 6, 1>;

  /** One velocity's rows of the normal equations (after the elimination: of the solution). */
  struct VelocityRow {
    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d H_next = Eigen::Matrix3d::Zero();
    Eigen::Matrix<double, 3, 6> H_bias = Eigen::Matrix<double, 3, 6>::Zero();
    Eigen::Vector3d b = Eigen::Vector3d::Zero();
  };

  static void clamp(Eigen::Vector3d& bias, const double limit) {
    if (limit > 0.0 && bias.norm() > limit) {
      bias *= limit / bias.norm();
    }
  }

  Config _config;
  std::deque<State> _states;
  std::deque<ImuPreintegration> _intervals;
  std::vector<VelocityRow> _rows;  // work space of solve()
  Eigen::Vector3d _accelerometer_bias = Eigen::Vector3d::Zero();
  Eigen::Vector3d _gyroscope_bias = Eigen::Vector3d::Zero();
  std::size_t _solves = 0;
};

} // namespace rko_lio::core
