#pragma once

#include <chrono>
#include <cstddef>
#include <string>
#include <vector>

namespace ff {

/// Collects durations (milliseconds) and reports mean and percentiles.
class TimingStats {
public:
    void add(double milliseconds) { samples_.push_back(milliseconds); }
    [[nodiscard]] std::size_t count() const noexcept { return samples_.size(); }
    [[nodiscard]] double mean() const;
    /// p in [0, 100], nearest-rank. 0 for no samples.
    [[nodiscard]] double percentile(double p) const;
    [[nodiscard]] double total() const;

private:
    std::vector<double> samples_;
};

/// Milliseconds since `start`.
[[nodiscard]] inline double millisecondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

} // namespace ff
