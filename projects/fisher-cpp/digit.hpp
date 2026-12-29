#pragma once
// Inference for the fixed 28 x 20 front end and 24-component diagonal mixture.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace algodig {

inline bool use_augmented(const std::vector<double>& x) {
    if (x.size() < 200 || x.size() > 80000)
        throw std::runtime_error("Expected 25 ms to 10 s of audio");
    if (!std::all_of(x.begin(), x.end(), [](double v){ return std::isfinite(v); }))
        throw std::runtime_error("Non-finite samples");
    const auto range = std::minmax_element(x.begin(), x.end());
    if (*range.first == *range.second) throw std::runtime_error("Constant signal");
    const size_t frames = 1 + (x.size() - 200) / 80;
    if (frames < 10) return false;
    const double mean = std::accumulate(x.begin(), x.end(), 0.0) / x.size();
    std::vector<double> energy(frames);
    double total = 0;
    for (size_t i = 0; i < frames; ++i) {
        double e = 0;
        for (size_t j = i * 80; j < i * 80 + 200; ++j) {
            const double sample = x[j] - mean;
            e += sample * sample;
        }
        total += (energy[i] = e / 200.);
    }
    std::sort(energy.begin(), energy.end());
    const double at = (frames - 1) * 0.1;
    const size_t lo = static_cast<size_t>(at);
    const double p10 = energy[lo] + (at - lo) * (energy[lo + 1] - energy[lo]);
    return p10 >= 0.1 * (total / frames);
}

inline uint32_t crc32_bytes(const unsigned char* p, size_t len) {
    uint32_t crc = 0xffffffffu;
    for (size_t i=0; i<len; ++i) {
        crc ^= p[i];
        for (int k=0; k<8; ++k) crc = (crc >> 1) ^ (0xedb88320u & (0u-(crc & 1u)));
    }
    return ~crc;
}

class DigitModel {
    static constexpr int dimensions=20, components=24, block=984;
    std::array<double, dimensions> center{}, scale{};
    std::array<double, components> mix{}, inv_mix{}, bias{};
    std::array<double, components*dimensions> mu{}, inv_std{};
    std::array<float, block*4*10> weights{};

public:
    explicit DigitModel(const std::filesystem::path& path, int arm) {
        static_assert(sizeof(float)==4 && sizeof(double)==8, "IEEE floats required");
        const uint32_t check = 1;
        if (*reinterpret_cast<const unsigned char*>(&check) != 1)
            throw std::runtime_error("Requires little-endian CPU");
        constexpr size_t payload = 8*(20+20+24+480+480) + 4*3936*10;
        std::vector<unsigned char> buf(16 + payload);
        std::ifstream file(path, std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(buf.data()), buf.size()) ||
            file.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Missing or truncated .fw model");
        uint32_t role, crc;
        std::memcpy(&role, buf.data()+8, 4);
        std::memcpy(&crc, buf.data()+12, 4);
        if (std::memcmp(buf.data(), "ALGDIG01", 8) || role != static_cast<uint32_t>(arm) ||
            crc32_bytes(buf.data()+16, payload) != crc)
            throw std::runtime_error("Wrong model type or damaged weights");
        size_t offset = 16;
        auto copy = [&](auto& a) {
            const size_t bytes = sizeof(a[0]) * a.size();
            std::memcpy(a.data(), buf.data()+offset, bytes);
            offset += bytes;
            for (const auto v : a) if (!std::isfinite(v)) throw std::runtime_error("Invalid model");
        };
        copy(center); copy(scale); copy(mix); copy(mu); copy(inv_std); copy(weights);
        for (double v : scale) if (v<=0) throw std::runtime_error("Bad scale");
        for (int k=0; k<components; ++k) {
            if (mix[k]<=0) throw std::runtime_error("Bad mixture weight");
            inv_mix[k] = 1.0 / std::sqrt(mix[k]);
            double logdet=0;
            for (int j=0; j<dimensions; ++j) {
                auto& v = inv_std[k*dimensions+j];
                if (v<=0) throw std::runtime_error("Bad variance");
                logdet += std::log(v);
                v = 1.0/std::sqrt(v);
            }
            bias[k] = std::log(mix[k]) - 0.5*logdet;
        }
    }

    int classify(const std::array<double, 560>& p) const {
        // Sum the same per-frame Fisher contributions into all applicable regions.
        std::array<std::array<double, block>, 4> sum{};
        constexpr int lo[] = {0,0,8,16}, hi[] = {28,12,20,28};
        for (int t=0; t<28; ++t) {
            double x[dimensions], z[components][dimensions], probs[components];
            for (int j=0; j<dimensions; ++j) x[j]=(p[t*dimensions+j]-center[j])/scale[j];
            for (int k=0; k<components; ++k) {
                double d2=0;
                for (int j=0; j<dimensions; ++j) {
                    const int idx=k*dimensions+j;
                    z[k][j]=(x[j]-mu[idx])*inv_std[idx];
                    d2 += z[k][j]*z[k][j];
                }
                probs[k]=bias[k]-0.5*d2;
            }
            const double peak=*std::max_element(probs, probs+components);
            double norm=0;
            for (double& v : probs) norm += (v=std::exp(v-peak));
            double h[block];
            for (int k=0; k<components; ++k) {
                const double resp=probs[k]/norm, a=resp*inv_mix[k];
                double* b = h+k*41;
                b[0]=(resp-mix[k])*inv_mix[k];
                for (int j=0; j<dimensions; ++j) {
                    const double q=z[k][j];
                    b[1+j]=a*q;
                    b[21+j]=a*(q*q-1.0)/std::sqrt(2.0);
                }
            }
            for (int r=0; r<4; ++r) if (lo[r]<=t && t<hi[r])
                for (int j=0; j<block; ++j) sum[r][j]+=h[j];
        }
        double scores[10]{};
        for (int r=0; r<4; ++r) {
            double ss=0;
            for (double& v:sum[r]) {
                v=std::copysign(std::sqrt(std::abs(v)/(hi[r]-lo[r])),v);
                ss+=v*v;
            }
            const double norm=std::max(std::sqrt(ss),1e-8);
            const double coef=std::sqrt(r==0 ? .6 : .4/3);
            for (int j=0; j<block; ++j) {
                const float a=static_cast<float>(sum[r][j]/norm*coef);
                const float* w=weights.data()+(r*block+j)*10;
                for (int d=0; d<10; ++d) scores[d]+=a*w[d];
            }
        }
        for (double v:scores) if (!std::isfinite(v)) throw std::runtime_error("Non-finite score");
        return static_cast<int>(std::max_element(scores,scores+10)-scores);
    }
};

struct Prediction { int arm, digit; };

class ModelPair {
    std::filesystem::path folder;
    std::unique_ptr<DigitModel> models[2];
public:
    explicit ModelPair(std::filesystem::path dir) : folder(std::move(dir)) {}
    const DigitModel& get(bool noisy) {
        auto& model=models[noisy];
        if (!model) model=std::make_unique<DigitModel>(
            folder/(noisy ? "augmented.fw" : "duplicate.fw"), noisy);
        return *model;
    }
};

}  // namespace algodig
