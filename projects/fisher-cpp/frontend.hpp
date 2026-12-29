#pragma once

// The 8 kHz front end from Fisher Words. Tables are shared across calls.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace algodig {
namespace acoustic {
using Frame = std::array<double, 10>;
using Bands = std::array<double, 32>;
using Grid = std::array<std::array<float, 10>, 28>;
constexpr double pi = 3.14159265358979323846;

struct Tables {
    struct Tap { int bin; double weight; };
    std::array<double, 200> window{};
    std::array<int, 128> reverse{};
    std::array<double, 129> cosine{}, sine{};
    std::array<double, 128> wr{}, wi{};
    std::array<std::vector<Tap>, 32> bank{};
    std::array<Bands, 10> dct{};

    Tables() {
        for (int j = 0; j < 200; ++j)
            window[j] = .54 - .46 * std::cos(2*pi*j/199);
        for (int k = 0; k <= 128; ++k) {
            cosine[k] = std::cos(pi*k/128);
            sine[k] = std::sin(pi*k/128);
        }
        for (int k = 0; k < 128; ++k)
            for (int i = 0; i < 7; ++i)
                reverse[k] |= ((k >> i) & 1) << (6-i);
        for (int h = 1; h < 128; h *= 2)
            for (int j = 0; j < h; ++j) {
                wr[h+j] = cosine[128*j/h];
                wi[h+j] = -sine[128*j/h];
            }
        std::array<double, 34> edges{};
        for (int i = 0; i < 34; ++i)
            edges[i] = 760 * std::pow(4600.0 / 760, i / 33.0) - 700;
        for (int m = 0; m < 32; ++m) {
            for (int k = 0; k <= 128; ++k) {
                const double hz = k * 31.25;
                const double rise = (hz - edges[m]) / (edges[m+1] - edges[m]);
                const double fall = (edges[m+2] - hz) / (edges[m+2] - edges[m+1]);
                const double w = std::min(rise, fall);
                if (w > 0) bank[m].push_back({k, w});
            }
            for (int j = 1; j < 10; ++j)
                dct[j][m] = 0.25 * std::cos(pi * (m + .5) * j / 32);
        }
    }

    Bands spectrum(const double* frame) const {
        // Pack even and odd samples into a 128-point complex FFT. The final
        // real-input butterfly reconstructs the power of all 129 unique bins.
        std::array<double, 128> re{}, im{};
        for (int j = 0; j < 100; ++j) {
            re[reverse[j]] = frame[2*j] * window[2*j];
            im[reverse[j]] = frame[2*j+1] * window[2*j+1];
        }
        for (int h = 1; h < 128; h *= 2)
            for (int block = 0; block < 128; block += 2*h)
                for (int j = 0; j < h; ++j) {
                    const int a = block + j, b = a + h;
                    const double tr = wr[h+j]*re[b] - wi[h+j]*im[b];
                    const double ti = wr[h+j]*im[b] + wi[h+j]*re[b];
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
        std::array<double, 129> power{};
        for (int k = 0; k <= 128; ++k) {
            const int a = k & 127, b = (128-k) & 127;
            const double ox = im[a] + im[b], oy = re[b] - re[a];
            const double r = re[a] + re[b] + cosine[k]*ox + sine[k]*oy;
            const double i = im[a] - im[b] + cosine[k]*oy - sine[k]*ox;
            power[k] = .25 * (r*r + i*i);
        }
        Bands out{};
        for (int m = 0; m < 32; ++m)
            for (const Tap& tap : bank[m]) out[m] += tap.weight * power[tap.bin];
        return out;
    }
};

// Gaussian filter along time with half-sample symmetric reflection.
struct Gaussian {
    int radius;
    std::vector<double> kernel;
    explicit Gaussian(double sigma)
        : radius(static_cast<int>(4*sigma+.5)), kernel(radius+1) {
        double sum = 0;
        for (int j = 0; j <= radius; ++j) {
            kernel[j] = std::exp(-.5 * j * double(j) / (sigma*sigma));
            sum += (j == 0 ? 1 : 2) * kernel[j];
        }
        for (double& w : kernel) w /= sum;
    }
    static int reflect(int i, int n) {
        if (i >= 0 && i < n) return i;
        i %= 2*n;
        if (i < 0) i += 2*n;
        return i < n ? i : 2*n-i-1;
    }
    template<class Sequence>
    Frame at(const Sequence& x, int i) const {
        const int n = static_cast<int>(x.size());
        Frame result{};
        for (int j = 0; j < 10; ++j) result[j] = kernel[0] * x[i][j];
        for (int d = radius; d > 0; --d) {
            const auto& a = x[reflect(i-d, n)];
            const auto& b = x[reflect(i+d, n)];
            for (int j = 0; j < 10; ++j)
                result[j] += kernel[d] * (double(a[j]) + double(b[j]));
        }
        return result;
    }
};

inline Grid cepstra(const std::vector<double>& samples) {
    if (samples.size() < 200 || samples.size() > 8000u*600u)
        throw std::invalid_argument("Expected 25 ms to 10 minutes of 8 kHz audio");
    static const Tables t;
    const int n = static_cast<int>(samples.size());
    double sum = 0;
    for (const double sample : samples) {
        if (!std::isfinite(sample)) throw std::invalid_argument("Nonfinite samples");
        sum += sample * 32768.;
    }
    const double mean = sum / n;
    std::vector<double> x(n);
    double peak = 0;
    for (int i = 0; i < n; ++i) {
        x[i] = samples[i] * 32768. - mean;
        peak = std::max(peak, std::abs(x[i]));
    }
    if (!std::isfinite(peak) || peak == 0)
        throw std::invalid_argument("Invalid or silent audio");
    for (double& v : x) v /= peak + 1e-9;
    const int count = 1 + (n-200)/64;
    std::vector<double> energy(count);
    for (int frame = 0; frame < count; ++frame) {
        const auto p = x.data() + 64*frame;
        double s = 0;
        for (int j = 0; j < 200; ++j) s += p[j]*p[j];
        energy[frame] = s / 200.;
    }
    const double floor = .005 * *std::max_element(energy.begin(), energy.end());
    int first = 0, last = count-1;
    while (first < last && energy[first] < floor) ++first;
    while (last > first && energy[last] < floor) --last;
    if (first > 0) --first;
    if (last < count-1) ++last;
    for (int j = n-1; j > 0; --j) x[j] -= .97 * x[j-1];

    const int length = last-first+1;
    std::vector<Bands> mel(length);
    double maximum = 0;
    for (int i = 0; i < length; ++i) {
        mel[i] = t.spectrum(x.data()+64*(first+i));
        for (double value : mel[i]) maximum = std::max(maximum, value);
    }
    std::vector<Frame> c(length);
    for (int i = 0; i < length; ++i) {
        for (double& v : mel[i]) v = std::log(v + maximum*1e-5 + 1e-12);
        c[i][0] = 3 * std::log(energy[first+i] + 1e-8);
        for (int j = 1; j < 10; ++j) {
            double value = 0;
            for (int k = 0; k < 32; ++k) value += mel[i][k] * t.dct[j][k];
            c[i][j] = value;
        }
    }
    // Only the two smoothed frames surrounding each output position are used.
    const Gaussian smooth(std::max(.55, length / 28.0 * .42));
    Grid out{};
    for (int i = 0; i < 28; ++i) {
        const double pos = i == 27 ? length-1. : i * ((length-1.) / 27);
        const int k = static_cast<int>(pos);
        const auto a = smooth.at(c, k), b = smooth.at(c, std::min(k+1, length-1));
        for (int j = 0; j < 10; ++j)
            out[i][j] = static_cast<float>(a[j] + (b[j] - a[j]) * (pos-k));
    }
    return out;
}

// Eight-lane reductions reproduce the float32 means for the 28 energy
// coefficients and the 280 squared values in the reference normalizer.
inline float pair_sum(const float* x, int n) {
    if (n > 128) {
        const int half = n/16*8;
        return pair_sum(x, half) + pair_sum(x + half, n-half);
    }
    float lanes[8]{};
    int i = 0;
    for (; i+8 <= n; i += 8)
        for (int j = 0; j < 8; ++j) lanes[j] += x[i+j];
    float value = ((lanes[0]+lanes[1])+(lanes[2]+lanes[3]))
                + ((lanes[4]+lanes[5])+(lanes[6]+lanes[7]));
    for (; i < n; ++i) value += x[i];
    return value;
}
} // namespace acoustic

inline std::array<double, 560> extract_features(const std::vector<double>& samples) {
    auto x = acoustic::cepstra(samples);
    float energy[28]{}, means[10]{};
    for (int i = 0; i < 28; ++i) energy[i] = x[i][0];
    const float offset = acoustic::pair_sum(energy, 28) / 28.f;
    for (auto& row : x) {
        row[0] -= offset;
        for (int j = 0; j < 10; ++j) means[j] += row[j];
    }
    for (auto& row : x) {
        for (int j = 0; j < 10; ++j) {
            row[j] -= .5f * (means[j] / 28.f);
            if (j == 0) row[j] *= .55f;
            row[j] *= static_cast<float>(.85 + .7*j/9.);
        }
    }
    static const acoustic::Gaussian smooth(.8);
    acoustic::Grid y{};
    float squares[280]{};
    for (int i = 0; i < 28; ++i) {
        const auto f = smooth.at(x, i);
        for (int j = 0; j < 10; ++j) {
            y[i][j] = static_cast<float>(f[j]);
            squares[10*i+j] = y[i][j]*y[i][j];
        }
    }
    const float norm = std::max(1e-6f, std::sqrt(acoustic::pair_sum(squares, 280) / 280.f));
    for (auto& row : y)
        for (float& v : row) v /= norm;
    std::array<double, 560> out{};
    for (int i = 0; i < 28; ++i) {
        const auto& left = y[std::max(0, i-1)];
        const auto& right = y[std::min(27, i+1)];
        for (int j = 0; j < 10; ++j) {
            out[20*i+j] = y[i][j];
            out[20*i+j+10] = .5 * (double(right[j]) - double(left[j]));
        }
    }
    return out;
}
} // namespace algodig
