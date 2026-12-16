// MIT License
//
// Copyright (c) 2025 Meher V.R. Malladi.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "rko_lio/core/process_timestamps.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>

using rko_lio::core::Nsec;
using rko_lio::core::process_timestamps;
using rko_lio::core::to_seconds;
using rko_lio::core::TimestampProcessingConfig;
using Catch::Matchers::WithinAbs;

namespace {
std::vector<double> linspace(double start, double end, size_t n) {
  std::vector<double> out(n);
  if (n == 1) {
    out[0] = start;
    return out;
  }
  const double step = (end - start) / static_cast<double>(n - 1);
  for (size_t i = 0; i < n; ++i) {
    out[i] = start + step * static_cast<double>(i);
  }
  return out;
}

inline Nsec ns_from_seconds(double s) { return Nsec(static_cast<int64_t>(std::llround(s * 1e9))); }
} // namespace

TEST_CASE("process_timestamps: absolute seconds, header ~= min -> unchanged", "[process_timestamps]") {
  const auto raw = linspace(1234.0, 1234.1, 100);
  const Nsec header = ns_from_seconds(1234.0);
  const auto result = process_timestamps(raw, header, {});

  REQUIRE_THAT(to_seconds(result.min), WithinAbs(1234.0, 1e-9));
  REQUIRE_THAT(to_seconds(result.max), WithinAbs(1234.1, 1e-9));
  REQUIRE(result.times.size() == raw.size());
  REQUIRE_THAT(to_seconds(result.times.front()), WithinAbs(1234.0, 1e-9));
  REQUIRE_THAT(to_seconds(result.times.back()), WithinAbs(1234.1, 1e-9));
}

TEST_CASE("process_timestamps: relative seconds, min ~= 0 -> header offset added", "[process_timestamps]") {
  const auto raw = linspace(0.0, 0.1, 100);
  const Nsec header = ns_from_seconds(1234.5);
  const auto result = process_timestamps(raw, header, {});

  REQUIRE_THAT(to_seconds(result.min), WithinAbs(1234.5, 1e-9));
  REQUIRE_THAT(to_seconds(result.max), WithinAbs(1234.6, 1e-9));
  REQUIRE_THAT(to_seconds(result.times.front()), WithinAbs(1234.5, 1e-9));
  REQUIRE_THAT(to_seconds(result.times.back()), WithinAbs(1234.6, 1e-9));
}

TEST_CASE("process_timestamps: absolute nanoseconds -> heuristic infers ns source", "[process_timestamps]") {
  // Duration in ns is 1e8 > 100, which trips the nanosecond heuristic.
  const auto raw = linspace(1234.0e9, 1234.1e9, 100);
  const Nsec header = ns_from_seconds(1234.0);
  const auto result = process_timestamps(raw, header, {});

  REQUIRE_THAT(to_seconds(result.min), WithinAbs(1234.0, 1e-3));
  REQUIRE_THAT(to_seconds(result.max), WithinAbs(1234.1, 1e-3));
}

TEST_CASE("process_timestamps: relative nanoseconds", "[process_timestamps]") {
  const auto raw = linspace(0.0, 1.0e8, 100);
  const Nsec header = ns_from_seconds(1234.5);
  const auto result = process_timestamps(raw, header, {});

  REQUIRE_THAT(to_seconds(result.min), WithinAbs(1234.5, 1e-3));
  REQUIRE_THAT(to_seconds(result.max), WithinAbs(1234.6, 1e-3));
}

TEST_CASE("process_timestamps: force_absolute overrides heuristic", "[process_timestamps]") {
  // Stamps look relative (min ~= 0); force_absolute keeps them as-is.
  const auto raw = linspace(0.0, 0.1, 100);
  const Nsec header = ns_from_seconds(1234.5);
  TimestampProcessingConfig cfg;
  cfg.force_absolute = true;
  const auto result = process_timestamps(raw, header, cfg);

  REQUIRE_THAT(to_seconds(result.min), WithinAbs(0.0, 1e-9));
  REQUIRE_THAT(to_seconds(result.max), WithinAbs(0.1, 1e-9));
}

TEST_CASE("process_timestamps: force_relative overrides heuristic", "[process_timestamps]") {
  // Stamps that match neither absolute nor relative heuristic; force_relative routes them to relative.
  TimestampProcessingConfig cfg;
  cfg.force_relative = true;
  const auto raw = linspace(50.0, 50.1, 100);
  const Nsec header = ns_from_seconds(1000.0);
  const auto result = process_timestamps(raw, header, cfg);

  REQUIRE_THAT(to_seconds(result.min), WithinAbs(1050.0, 1e-9));
  REQUIRE_THAT(to_seconds(result.max), WithinAbs(1050.1, 1e-9));
}

TEST_CASE("process_timestamps: custom multiplier_to_seconds is honored", "[process_timestamps]") {
  const auto raw = linspace(0.0, 1.0e5, 100);
  const Nsec header = ns_from_seconds(1234.5);
  TimestampProcessingConfig cfg;
  cfg.multiplier_to_seconds = 1e-6;
  const auto result = process_timestamps(raw, header, cfg);

  REQUIRE_THAT(to_seconds(result.min), WithinAbs(1234.5, 1e-3));
  REQUIRE_THAT(to_seconds(result.max), WithinAbs(1234.6, 1e-3));
}

TEST_CASE("process_timestamps: ambiguous case throws", "[process_timestamps]") {
  const auto raw = linspace(50.0, 50.1, 100);
  const Nsec header = ns_from_seconds(1000.0);
  REQUIRE_THROWS_AS(process_timestamps(raw, header, {}), std::runtime_error);
}

TEST_CASE("process_timestamps: empty raw_timestamps throws instead of UB", "[process_timestamps]") {
  const std::vector<double> empty;
  const Nsec header = ns_from_seconds(1234.0);
  REQUIRE_THROWS_AS(process_timestamps(empty, header, {}), std::invalid_argument);
}

TEST_CASE("timestamps_from_azimuth: clockwise spin, header facing forward", "[process_timestamps]") {
  // 10 Hz, clockwise seen from above: left (+y) comes a quarter turn before forward, right after.
  TimestampProcessingConfig cfg;
  cfg.azimuth_spin = 1;
  cfg.scan_period_seconds = 0.1;
  const Nsec header(1'000'000'000'000LL);
  const rko_lio::core::Vector3dVector points = {
      {10.0, 0.0, 0.0}, {0.0, 10.0, 0.0}, {0.0, -10.0, 0.0}, {-10.0, 1e-9, 0.0}, {-10.0, -1e-9, 0.0}};
  const auto ts = rko_lio::core::timestamps_from_azimuth(points, header, cfg);
  REQUIRE(ts.times.size() == points.size());
  const auto rel = [&](std::size_t i) { return to_seconds(ts.times[i] - header); };
  REQUIRE_THAT(rel(0), WithinAbs(0.0, 1e-9));
  REQUIRE_THAT(rel(1), WithinAbs(-0.025, 1e-9));
  REQUIRE_THAT(rel(2), WithinAbs(0.025, 1e-9));
  // Just left of straight back is the start of the revolution, just right of it the end.
  REQUIRE_THAT(rel(3), WithinAbs(-0.05, 1e-6));
  REQUIRE_THAT(rel(4), WithinAbs(0.05, 1e-6));
  REQUIRE(ts.min == ts.times[3]);
  REQUIRE(ts.max == ts.times[4]);
}

TEST_CASE("timestamps_from_azimuth: counter-clockwise spin, header azimuth and offset", "[process_timestamps]") {
  TimestampProcessingConfig cfg;
  cfg.azimuth_spin = -1;
  cfg.scan_period_seconds = 0.2;
  cfg.azimuth_at_header_deg = 90.0;
  cfg.offset_seconds = 0.01;
  const Nsec header(5'000'000'000LL);
  const rko_lio::core::Vector3dVector points = {{0.0, 3.0, 0.0}, {3.0, 0.0, 1.0}, {-3.0, 0.0, -1.0}};
  const auto ts = rko_lio::core::timestamps_from_azimuth(points, header, cfg);
  const auto rel = [&](std::size_t i) { return to_seconds(ts.times[i] - header); };
  REQUIRE_THAT(rel(0), WithinAbs(0.01, 1e-9));
  // Counter-clockwise from +y: -x (180 deg) comes a quarter turn after, +x a quarter turn before.
  REQUIRE_THAT(rel(1), WithinAbs(0.01 - 0.05, 1e-9));
  REQUIRE_THAT(rel(2), WithinAbs(0.01 + 0.05, 1e-9));
}

TEST_CASE("timestamps_from_azimuth: rejects bad input", "[process_timestamps]") {
  TimestampProcessingConfig cfg;
  const rko_lio::core::Vector3dVector points = {{1.0, 0.0, 0.0}};
  REQUIRE_THROWS_AS(rko_lio::core::timestamps_from_azimuth(points, Nsec(0), cfg), std::invalid_argument);
  cfg.azimuth_spin = 1;
  cfg.scan_period_seconds = 0.0;
  REQUIRE_THROWS_AS(rko_lio::core::timestamps_from_azimuth(points, Nsec(0), cfg), std::invalid_argument);
  cfg.scan_period_seconds = 0.1;
  REQUIRE_THROWS_AS(rko_lio::core::timestamps_from_azimuth({}, Nsec(0), cfg), std::invalid_argument);
}
