#include "core/Stats.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace ff {

double TimingStats::mean() const {
    return samples_.empty() ? 0.0 : total() / static_cast<double>(samples_.size());
}

double TimingStats::percentile(double p) const {
    if (samples_.empty()) {
        return 0.0;
    }
    std::vector<double> sorted = samples_;
    std::sort(sorted.begin(), sorted.end());
    const double rank = std::ceil(std::clamp(p, 0.0, 100.0) / 100.0 * static_cast<double>(sorted.size()));
    const auto index = static_cast<std::size_t>(std::max(rank, 1.0)) - 1;
    return sorted[index];
}

double TimingStats::total() const {
    return std::accumulate(samples_.begin(), samples_.end(), 0.0);
}

} // namespace ff
