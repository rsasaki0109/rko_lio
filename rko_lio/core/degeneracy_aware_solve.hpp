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

#pragma once

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "persistent_weak_direction.hpp"

namespace rko_lio::core {

struct DegeneracyAwareSolveConfig {
  double well_conditioned_ratio = 1.0e-6;
  double multiplicity_relative_gap = 1.0e-8;
  double degenerate_prior_weight = 0.25;
  /** Blend the prior only along the weakest pure translation (see
   *  translation_only_degeneracy_update); the rotation stays the ICP's. */
  bool translation_only = false;
  bool require_persistent_direction = false;
  double persistent_direction_min_absolute_cosine = 0.98;
  PersistentWeakDirectionState persistent_direction;
};

struct DegeneracyAwareSolveResult {
  Eigen::Matrix<double, 6, 1> update = Eigen::Matrix<double, 6, 1>::Zero();
  int degenerate_count = 0;
  int non_observable_count = 0;
  bool used_prior = false;
  bool intervention_applied = false;
  bool valid = false;
};

inline bool has_weak_information_direction(
    const Eigen::Matrix<double, 6, 6>& H,
    const double normalized_eigenvalue_threshold) {
  if (!H.allFinite()) {
    return false;
  }
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(
      0.5 * (H + H.transpose()));
  if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite()) {
    return false;
  }
  const double trace = solver.eigenvalues().sum();
  return trace > 1.0e-12 &&
         solver.eigenvalues().minCoeff() / trace <
             std::max(0.0, normalized_eigenvalue_threshold);
}

/** Smallest eigenvalue of the translation block of ``H`` (its first three coordinates) over the
 *  block's trace: how well the scan observes its weakest direction of translation, 1/3 when
 *  it observes every direction alike and near 0 along a tunnel's axis. NaN for an empty or
 *  non-finite system. (C++14: graph_based_slam includes this header.) */
inline double weakest_translation_share(const Eigen::Matrix<double, 6, 6>& H) {
  const Eigen::Matrix3d translation = 0.5 * (H.block<3, 3>(0, 0) + H.block<3, 3>(0, 0).transpose());
  if (!translation.allFinite()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(translation);
  const double trace = solver.eigenvalues().sum();
  if (solver.info() != Eigen::Success || !std::isfinite(trace) || trace <= 1.0e-12) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return solver.eigenvalues().minCoeff() / trace;
}

/** Translation information left once the rotation is free to adjust: the Schur complement
 *  H_tt - H_tr H_rr^-1 H_rt of ``H`` (translation first, rotation last). Its smallest
 *  eigenvector is the translation the scan observes least, a tunnel's axis, without the
 *  rotation-translation mix of the 6-DoF eigenvectors. */
inline Eigen::Matrix3d translation_schur_information(const Eigen::Matrix<double, 6, 6>& H) {
  const Eigen::Matrix<double, 6, 6> symmetric = 0.5 * (H + H.transpose());
  const Eigen::Matrix3d H_tt = symmetric.block<3, 3>(0, 0);
  const Eigen::Matrix3d H_tr = symmetric.block<3, 3>(0, 3);
  const Eigen::Matrix3d H_rr = symmetric.block<3, 3>(3, 3);
  const Eigen::Matrix3d schur = H_tt - H_tr * H_rr.ldlt().solve(H_tr.transpose());
  return 0.5 * (schur + schur.transpose());
}

/** Degeneracy-aware update that touches only a pure translation. ``update`` is the ICP's
 *  Gauss-Newton step; if the weakest eigenvalue of translation_schur_information(H) over its
 *  trace is below ``share_threshold``, the step's component along that translation axis e is
 *  replaced by (1 - w) x ICP + w x prior, and the other five coordinates take the least-cost
 *  adjustment for it (x += H^-1 e d / (e' H^-1 e)), so the rotation stays the ICP's best
 *  given the translation. Returns whether it intervened. */
inline bool translation_only_degeneracy_update(const Eigen::Matrix<double, 6, 6>& H,
                                               const Eigen::Matrix<double, 6, 1>& prior_update,
                                               const double share_threshold,
                                               const double prior_weight,
                                               Eigen::Matrix<double, 6, 1>& update) {
  const Eigen::Matrix3d schur = translation_schur_information(H);
  if (!schur.allFinite()) {
    return false;
  }
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(schur);
  const double trace = solver.eigenvalues().sum();
  if (solver.info() != Eigen::Success || !std::isfinite(trace) || trace <= 1.0e-12 ||
      solver.eigenvalues()(0) / trace >= share_threshold) {
    return false;
  }
  Eigen::Matrix<double, 6, 1> e = Eigen::Matrix<double, 6, 1>::Zero();
  e.head<3>() = solver.eigenvectors().col(0);
  const Eigen::Matrix<double, 6, 1> h_inv_e = (0.5 * (H + H.transpose())).ldlt().solve(e);
  const double denominator = e.dot(h_inv_e);
  if (!h_inv_e.allFinite() || !(denominator > 1.0e-12)) {
    return false;
  }
  const double weight = std::max(0.0, std::min(1.0, prior_weight));
  const double icp_component = e.dot(update);
  const double target = (1.0 - weight) * icp_component + weight * e.dot(prior_update);
  update += h_inv_e * ((target - icp_component) / denominator);
  return weight > 0.0;
}

inline DegeneracyAwareSolveResult solve_degeneracy_aware(
    const Eigen::Matrix<double, 6, 6>& H,
    const Eigen::Matrix<double, 6, 1>& b,
    const Eigen::Matrix<double, 6, 1>& prior_update,
    const DegeneracyAwareSolveConfig& config = {}) {
  DegeneracyAwareSolveResult result;
  if (!H.allFinite() || !b.allFinite() || !prior_update.allFinite()) {
    return result;
  }

  const Eigen::Matrix<double, 6, 6> symmetric = 0.5 * (H + H.transpose());
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(symmetric);
  if (solver.info() != Eigen::Success) {
    return result;
  }
  const Eigen::Matrix<double, 6, 1> eigenvalues = solver.eigenvalues();
  const Eigen::Matrix<double, 6, 6> eigenvectors = solver.eigenvectors();
  const double trace = eigenvalues.sum();
  constexpr double kEigenvalueFloor = 1.0e-12;
  if (!(trace > kEigenvalueFloor) || !eigenvalues.allFinite() || !eigenvectors.allFinite()) {
    return result;
  }

  std::array<double, 6> contribution{};
  std::array<bool, 6> weak{};
  std::array<int, 6> cluster{};
  std::array<int, 6> cluster_size{};
  for (int i = 0; i < 6; ++i) {
    contribution[i] = eigenvalues(i) / trace;
    weak[i] = contribution[i] < config.well_conditioned_ratio;
    if (i > 0) {
      const bool merge = weak[i] && weak[i - 1] &&
                         contribution[i] - contribution[i - 1] <= config.multiplicity_relative_gap;
      cluster[i] = merge ? cluster[i - 1] : cluster[i - 1] + 1;
    }
    ++cluster_size[cluster[i]];
  }

  const double prior_weight = std::max(0.0, std::min(1.0, config.degenerate_prior_weight));
  if (config.translation_only) {
    result.update = symmetric.ldlt().solve(-b);
    if (!result.update.allFinite()) {
      result.update.setZero();
      return result;
    }
    result.intervention_applied = translation_only_degeneracy_update(
        H, prior_update, config.well_conditioned_ratio, prior_weight, result.update);
    result.used_prior = result.intervention_applied;
    result.degenerate_count = result.intervention_applied ? 1 : 0;
    result.valid = result.update.allFinite();
    if (!result.valid) {
      result.update.setZero();
      result.used_prior = false;
      result.intervention_applied = false;
    }
    return result;
  }
  if (config.require_persistent_direction) {
    result.update = H.ldlt().solve(-b);
    if (!result.update.allFinite()) {
      result.update.setZero();
      return result;
    }
    if (config.persistent_direction.confirmed) {
      const double min_cosine =
          std::max(0.0, std::min(1.0, config.persistent_direction_min_absolute_cosine));
      for (int i = 0; i < 6; ++i) {
        const bool non_observable = weak[i] && cluster_size[cluster[i]] >= 2;
        if (!weak[i] || non_observable) {
          continue;
        }
        const Eigen::Matrix<double, 6, 1> axis = eigenvectors.col(i);
        if (std::abs(axis.dot(config.persistent_direction.axis)) < min_cosine) {
          continue;
        }
        const double legacy_component = axis.dot(result.update);
        const double geometric_component =
            eigenvalues(i) > kEigenvalueFloor ? -axis.dot(b) / eigenvalues(i) : 0.0;
        const double blended_component =
            (1.0 - prior_weight) * geometric_component + prior_weight * axis.dot(prior_update);
        result.update += (blended_component - legacy_component) * axis;
        result.used_prior = prior_weight > 0.0;
        result.intervention_applied = true;
        break;
      }
    }
    result.valid = result.update.allFinite();
    if (!result.valid) {
      result.update.setZero();
      result.used_prior = false;
      result.intervention_applied = false;
    }
    return result;
  }

  for (int i = 0; i < 6; ++i) {
    const Eigen::Matrix<double, 6, 1> axis = eigenvectors.col(i);
    const bool non_observable = weak[i] && cluster_size[cluster[i]] >= 2;
    double component = 0.0;
    if (!weak[i] && eigenvalues(i) > kEigenvalueFloor) {
      component = -axis.dot(b) / eigenvalues(i);
    } else if (non_observable) {
      ++result.non_observable_count;
    } else {
      ++result.degenerate_count;
      const double geometric_component =
          eigenvalues(i) > kEigenvalueFloor ? -axis.dot(b) / eigenvalues(i) : 0.0;
      component =
          (1.0 - prior_weight) * geometric_component + prior_weight * axis.dot(prior_update);
      result.used_prior = result.used_prior || prior_weight > 0.0;
      result.intervention_applied = true;
    }
    result.update += component * axis;
  }

  result.valid = result.update.allFinite();
  if (!result.valid) {
    result.update.setZero();
    result.used_prior = false;
    result.intervention_applied = false;
  }
  return result;
}

} // namespace rko_lio::core
