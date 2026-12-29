#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace algodig {
namespace wav_detail {

using Byte = unsigned char;

inline std::uint16_t le16(const Byte* p) {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}

inline std::uint32_t le32(const Byte* p) {
    return le16(p) | (std::uint32_t(le16(p + 2)) << 16);
}

inline double decode(const Byte* p, bool floating, unsigned bits) {
    if (floating) {
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
        if (bits == 32) {
            const auto word = le32(p);
            if ((word & 0x7f800000u) == 0x7f800000u)
                throw std::runtime_error("Nonfinite floating-point WAV sample");
            float sample;
            std::memcpy(&sample, &word, sizeof(sample));
            return sample;
        }
        const auto word = le32(p) | (std::uint64_t(le32(p + 4)) << 32);
        if ((word & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL)
            throw std::runtime_error("Nonfinite floating-point WAV sample");
        double sample;
        std::memcpy(&sample, &word, sizeof(sample));
        return sample;
    }
    if (bits == 8) return (int(p[0]) - 128) / 128.0;
    std::int64_t value = le16(p);
    if (bits >= 24) value |= std::int64_t(p[2]) << 16;
    if (bits == 32) value |= std::int64_t(p[3]) << 24;
    const std::int64_t sign = std::int64_t(1) << (bits - 1);
    if (value >= sign) value -= 2 * sign;
    return double(value) / double(sign);
}

// I0 evaluated as a power series in z = x*x/4, for 0 <= x <= 5.
inline double i0_series(double z) {
    double sum = 1, term = 1;
    for (int k = 1; k <= 24; ++k) {
        term *= z / (k * k);
        sum += term;
        if (term < 1.e-17 * sum) break;
    }
    return sum;
}

// Symmetric low-pass FIR, Kaiser beta 5, ten zero crossings per side.
// The I0(5) factor cancels during the DC normalization.
inline std::vector<double> half_filter(int up, int down) {
    constexpr double pi = 3.14159265358979323846;
    const int width = up > down ? up : down;
    const int half = 10 * width;
    std::vector<double> h(half + 1);
    h[0] = i0_series(6.25);
    double area = h[0];
    for (int k = 1; k <= half; ++k) {
        const double phase = pi * (double(k) / width);
        const double t = double(k) / half;
        h[k] = (std::sin(phase) / phase) * i0_series(6.25 * (1 - t * t));
        area += 2 * h[k];
    }
    for (double& x : h) x *= up / area;
    return h;
}

inline std::vector<double> to_8khz(std::vector<double> x, int rate) {
    if (rate == 8000) return x;
    const int g = std::gcd(8000, rate);
    const int up = 8000 / g, down = rate / g;
    using Index = std::int64_t;
    const auto h = half_filter(up, down);
    const Index radius = Index(h.size()) - 1;
    const Index n = Index(x.size());
    std::vector<double> out((n * up + down - 1) / down);
    // Evaluate the centered convolution only at output positions. Off-clip
    // samples are zero, including the tails at both ends of short files.
    for (Index j = 0; j < Index(out.size()); ++j) {
        const Index center = j * down;
        const Index first = center > radius ? (center - radius + up - 1) / up : 0;
        const Index last = (center + radius) / up;
        double sum = 0;
        for (Index i = first; i <= last && i < n; ++i) {
            const Index d = center - i * up;
            sum += x[i] * h[d >= 0 ? d : -d];
        }
        if (!std::isfinite(sum)) throw std::runtime_error("Invalid resampled signal");
        out[j] = sum;
    }
    return out;
}

}  // namespace wav_detail

// RIFF/WAVE, mono or stereo, 25 ms to 10 seconds. Preserve floating-point
// amplitudes, including values outside [-1, 1] in the evaluation mixtures.
inline std::vector<double> read_wav(const std::filesystem::path& path) {
    using namespace wav_detail;
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot open WAV file");
    const std::streamoff size = file.tellg();
    if (size < 12 || size > 64 * 1024 * 1024)
        throw std::runtime_error("Invalid WAV file size (64 MiB limit)");
    std::vector<Byte> bytes(static_cast<std::size_t>(size));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), size))
        throw std::runtime_error("Truncated WAV file");
    const Byte* raw = bytes.data();
    if (std::memcmp(raw, "RIFF", 4) || std::memcmp(raw + 8, "WAVE", 4) ||
        le32(raw + 4) != bytes.size() - 8)
        throw std::runtime_error("Expected a complete little-endian RIFF/WAVE file");

    const Byte *fmt = nullptr, *data = nullptr;
    std::size_t fmt_size = 0, data_size = 0;
    for (std::size_t off = 12; off < bytes.size();) {
        if (bytes.size() - off < 8) throw std::runtime_error("Truncated WAV chunk header");
        const Byte* header = raw + off;
        const std::size_t len = le32(header + 4);
        off += 8;
        if (len > bytes.size() - off) throw std::runtime_error("Truncated WAV chunk");
        if (!std::memcmp(header, "fmt ", 4)) {
            if (fmt) throw std::runtime_error("Repeated WAV format chunk");
            fmt = raw + off;
            fmt_size = len;
        } else if (!std::memcmp(header, "data", 4)) {
            if (data) throw std::runtime_error("Repeated WAV data chunk");
            data = raw + off;
            data_size = len;
        }
        off += len;
        // Some WAV writers omit the padding byte after the final odd chunk.
        if ((len & 1) && off < bytes.size()) ++off;
    }
    if (!data || !data_size || !fmt || fmt_size < 16 || fmt_size == 17 ||
        (fmt_size >= 18 && le16(fmt + 16) > fmt_size - 18))
        throw std::runtime_error("Empty WAV data or invalid format chunk");

    unsigned tag = le16(fmt), bits = le16(fmt + 14);
    const unsigned channels = le16(fmt + 2), rate = le32(fmt + 4);
    if (tag == 0xfffe) {
        // WAVE_FORMAT_EXTENSIBLE subformat GUID for PCM or IEEE float.
        constexpr Byte suffix[] = {0,0, 0,0, 0x10,0, 0x80,0, 0,0xaa,0,0x38,0x9b,0x71};
        if (fmt_size < 40 || le16(fmt + 16) < 22 || le16(fmt + 18) > bits ||
            std::memcmp(fmt + 26, suffix, sizeof(suffix)))
            throw std::runtime_error("Unsupported extensible WAV format");
        tag = le16(fmt + 24);
    }
    if (!((tag == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32)) ||
          (tag == 3 && (bits == 32 || bits == 64))))
        throw std::runtime_error("Expected PCM 8/16/24/32-bit or float 32/64-bit WAV");
    if ((channels != 1 && channels != 2) || rate < 1000 || rate > 384000)
        throw std::runtime_error("Expected mono or stereo WAV at 1 to 384 kHz");
    const unsigned stride = channels * (bits / 8);
    if (le16(fmt + 12) != stride || le32(fmt + 8) != rate * stride || data_size % stride)
        throw std::runtime_error("Invalid WAV sample alignment");
    const std::size_t frames = data_size / stride;
    if (frames * 40 < rate || frames > 10 * rate)
        throw std::runtime_error("Expected a 25 ms to 10 s WAV clip");

    std::vector<double> mono(frames);
    bool constant = true;
    for (std::size_t i = 0; i < frames; ++i, data += stride) {
        double v = decode(data, tag == 3, bits);
        if (channels == 2) v = 0.5 * (v + decode(data + bits / 8, tag == 3, bits));
        if (!std::isfinite(v) || std::abs(v) > 1e100)
            throw std::runtime_error("WAV sample magnitude out of range");
        mono[i] = v;
        if (v != mono[0]) constant = false;
    }
    if (constant) throw std::runtime_error("Silent or constant WAV clip");
    return to_8khz(std::move(mono), int(rate));
}

}  // namespace algodig
