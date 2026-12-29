// C++17 inference, with a native Windows file chooser and a portable command line.
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <commdlg.h>
#include <psapi.h>
#include <fcntl.h>
#include <io.h>
#endif
#include "wav.hpp"
#include "frontend.hpp"
#include "digit.hpp"
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>

namespace fs = std::filesystem;
using namespace algodig;

static Prediction predict(ModelPair& pair, const std::vector<double>& x) {
    const bool arm = use_augmented(x);
    auto p = extract_features(x);
    return {int(arm), pair.get(arm).classify(p)};
}

static int stream(ModelPair& pair) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    for (;;) {
        uint32_t n = 0;
        if (std::fread(&n, 1, 4, stdin) != 4) throw std::runtime_error("Invalid stream header");
        if (!n) return 0;
        if (n < 200 || n > 80000) throw std::runtime_error("Bad waveform length");
        std::vector<double> x(n);
        if (std::fread(x.data(), sizeof(double), n, stdin) != n)
            throw std::runtime_error("Truncated waveform");
        auto y = predict(pair, x);
        std::fputc(y.arm, stdout);
        std::fputc(y.digit, stdout);
        if (std::fflush(stdout)) throw std::runtime_error("Output stream failed");
    }
}

#ifdef _WIN32
static int dialog(ModelPair& pair) {
    constexpr auto title = L"算法考古局  |  Fisher Words";
    for (;;) {
        wchar_t file[32768]{};
        OPENFILENAMEW ofn{};
        ofn.lStructSize = sizeof ofn;
        ofn.lpstrFilter = L"WAV 音频 (*.wav)\0*.wav\0";
        ofn.lpstrTitle = L"选一条只读了一个英语数字的 WAV 录音";
        ofn.lpstrFile = file;
        ofn.nMaxFile = 32768;
        ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
        if (!GetOpenFileNameW(&ofn)) return CommDlgExtendedError() ? 1 : 0;
        try {
            const auto y = predict(pair, read_wav(file));
            const wchar_t* names[] = {L"zero",L"one",L"two",L"three",L"four",
                                      L"five",L"six",L"seven",L"eight",L"nine"};
            const std::wstring msg = L"识别结果    " + std::to_wstring(y.digit) + L"    " +
                names[y.digit] + L"\n\n" + fs::path(file).filename().wstring() +
                (y.arm ? L"\n已选择加噪训练版" : L"\n已选择原声训练版") +
                L"\n\n只识别英语数字 0–9。其他声音也会被分到一个数字。\n\n继续选择录音吗？";
            if (MessageBoxW(nullptr, msg.c_str(), title, MB_YESNO | MB_ICONINFORMATION) != IDYES)
                return 0;
        } catch (const std::exception& e) {
            std::wstring msg = L"无法识别。请检查 models 文件夹和录音格式。\n\n";
            msg += fs::u8path(e.what()).wstring();
            MessageBoxW(nullptr, msg.c_str(), title, MB_ICONWARNING);
        }
    }
}

static int benchmark(ModelPair& pair, const fs::path& folder, int probe, int cpu) {
    if (cpu < 0 || cpu >= 64 || !SetProcessAffinityMask(GetCurrentProcess(), DWORD_PTR(1)<<cpu))
        throw std::runtime_error("Processor selection failed");
    auto path = [&](int index) {
        if (index < 0 || index > 999) throw std::runtime_error("Bad test index");
        char name[16];
        std::snprintf(name, sizeof name, "%04d.wav", index);
        return folder / name;
    };
    const auto first = predict(pair, read_wav(path(probe)));
    std::cout << '[' << first.arm << ',' << first.digit << ']' << std::endl;
    pair.get(0); pair.get(1);
    std::vector<fs::path> files;
    for (int j=0, i; j<1000; ++j) {
        if (!(std::cin >> i)) throw std::runtime_error("Short test order");
        files.push_back(path(i));
    }
    for (int i=0; i<50; ++i) predict(pair, read_wav(files[i]));
    using Clock = std::chrono::steady_clock;
    std::vector<long long> times;
    std::vector<Prediction> results;
    times.reserve(1000);
    results.reserve(1000);
    for (const auto& file : files) {
        const auto start = Clock::now();
        const auto r = predict(pair, read_wav(file));
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start);
        times.push_back(ns.count());
        results.push_back(r);
    }
    PROCESS_MEMORY_COUNTERS_EX mem{};
    mem.cb=sizeof mem;
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&mem), sizeof mem))
        throw std::runtime_error("Memory counters unavailable");
    std::cout << "{\"rss\":" << mem.WorkingSetSize << ",\"peak\":" << mem.PeakWorkingSetSize
              << ",\"warm\":[";
    for (size_t i=0; i<times.size(); ++i) std::cout << (i ? "," : "") << times[i];
    std::cout << "],\"results\":[";
    for (size_t i=0; i<results.size(); ++i)
        std::cout << (i ? "," : "") << '[' << results[i].arm << ',' << results[i].digit << ']';
    std::cout << "]}" << std::endl;
    return 0;
}
#endif

static int program(const std::vector<fs::path>& args, fs::path models) {
    if (args.size() == 2 && args[0] == "--stream") {
        ModelPair pair(args[1]);
        return stream(pair);
    }
#ifdef _WIN32
    if (args.size() == 5 && args[0] == "--bench") {
        ModelPair pair(args[1]);
        return benchmark(pair, args[2], std::stoi(args[3].string()), std::stoi(args[4].string()));
    }
#endif
    size_t first=0;
    if (args.size()>=2 && args[0]=="--models") {
        models=args[1];
        first=2;
    }
    ModelPair pair(models);
#ifdef _WIN32
    if (args.size()==first || args[first]=="--gui") return dialog(pair);
#endif
    if (args.size()==first || args[first]=="--help") {
        std::cout << "FisherWords [--models DIR] WAV [WAV ...]\n"
                     "FisherWords [--models DIR] --stdin   (one UTF-8 WAV path per line)\n"
                     "Each recording should contain one English digit from 0 through 9.\n";
        return 0;
    }
    int status=0;
    auto one = [&](const fs::path& path) {
        try {
            auto y = predict(pair, read_wav(path));
            std::cout << "{\"model\":\"" << (y.arm ? "augmented" : "duplicate")
                      << "\",\"digit\":" << y.digit << "}" << std::endl;
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            std::cout << "{\"error\":\"prediction failed\"}" << std::endl;
            status=1;
        }
    };
    if (args[first]=="--stdin") {
        for (std::string line; std::getline(std::cin,line);) {
            if (!line.empty() && line.back()=='\r') line.pop_back();
            if (!line.empty()) one(fs::u8path(line));
        }
    } else {
        for (size_t i=first; i<args.size(); ++i) one(args[i]);
    }
    return status;
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
    wchar_t path[32768]{};
    const auto n=GetModuleFileNameW(nullptr, path, 32768);
    if (!n || n>=32768) throw std::runtime_error("Cannot locate application");
    return program(std::vector<fs::path>(argv+1, argv+argc), fs::path(path).parent_path()/"models");
#else
int main(int argc, char** argv) try {
    return program(std::vector<fs::path>(argv+1, argv+argc), fs::absolute(argv[0]).parent_path()/"models");
#endif
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
