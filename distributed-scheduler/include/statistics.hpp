#pragma once

#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <stdexcept>

struct SampleStatistics {
    double minimum;
    double maximum;
    double mean;
    double median;
    double p95;
    double standard_deviation;
    std::size_t sample_count;
};

inline SampleStatistics calculate_statistics(
    std::vector<double> samples
) {
    if (samples.empty()) {
        throw std::invalid_argument("No samples");
    }

    std::sort(samples.begin(), samples.end());

    const std::size_t n = samples.size();

    double mean = std::accumulate(
        samples.begin(),
        samples.end(),
        0.0
    ) / n;

    double median;

    if (n % 2 == 0) {
        median = (
            samples[n / 2 - 1] +
            samples[n / 2]
        ) / 2.0;
    } else {
        median = samples[n / 2];
    }

    std::size_t p95_index =
        static_cast<std::size_t>(
            std::ceil(0.95 * n)
        ) - 1;

    double variance = 0.0;

    for (double sample : samples) {
        double difference = sample - mean;
        variance += difference * difference;
    }

    variance /= n;

    return SampleStatistics{
        samples.front(),
        samples.back(),
        mean,
        median,
        samples[p95_index],
        std::sqrt(variance),
        n
    };
}
