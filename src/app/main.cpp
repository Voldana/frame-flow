// frameflow: GPU video pipeline (NVDEC -> CUDA -> NVENC) on raw H.264 / HEVC elementary streams.
//
//   frameflow generate out.h264 [--size 1920x1080] [--frames 300] [--fps 30] [--bitrate BPS] [--preset 1-7]
//   frameflow info     in.h264
//   frameflow frame    in.h264 out.png [--index N]
//   frameflow process  in.h264 out.hevc [--resize WxH] [--blur SIGMA] [--sharpen AMOUNT] [--bitrate BPS]
//                      [--preset 1-7] [--pool N] [--sequential]
//
// The output codec follows the output file's extension, so process also transcodes (H.264 <-> HEVC).
// Raw .h264 / .hevc files play in VLC and ffplay.

#include "codec/Bitstream.h"
#include "core/ImageCpu.h"
#include "core/Stats.h"
#include "pipeline/Pipeline.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ff;

constexpr const char* kUsage =
    "Usage:\n"
    "  frameflow generate <out.h264|out.hevc> [--size WxH] [--frames N] [--fps F] [--bitrate BPS] [--preset 1-7]\n"
    "  frameflow info     <in.h264|in.hevc>\n"
    "  frameflow frame    <in> <out.png> [--index N]\n"
    "  frameflow process  <in> <out> [--resize WxH] [--blur SIGMA] [--sharpen AMOUNT] [--bitrate BPS]\n"
    "                     [--preset 1-7] [--pool N] [--sequential]\n"
    "The codec of each file comes from its extension (.h264 / .264, .hevc / .h265 / .265).\n";

struct Args {
    std::vector<std::string> files;
    std::map<std::string, std::string> options;
    std::set<std::string> flags;

    [[nodiscard]] std::string get(const std::string& key, const std::string& fallback) const {
        const auto it = options.find(key);
        return it == options.end() ? fallback : it->second;
    }
    [[nodiscard]] bool has(const std::string& key) const { return options.contains(key) || flags.contains(key); }
};

Args parseArgs(int argc, char** argv, const std::set<std::string>& valueOptions, const std::set<std::string>& flags) {
    Args args;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--", 0) != 0) {
            args.files.push_back(arg);
        } else if (flags.contains(arg)) {
            args.flags.insert(arg);
        } else if (valueOptions.contains(arg)) {
            if (i + 1 >= argc) {
                throw std::invalid_argument(arg + " needs a value");
            }
            args.options[arg] = argv[++i];
        } else {
            throw std::invalid_argument("Unknown option " + arg);
        }
    }
    return args;
}

VideoCodec codecOf(const std::filesystem::path& path) {
    const auto codec = codecFromPath(path);
    if (!codec) {
        throw std::invalid_argument("Cannot tell the codec of '" + path.string() + "' from its extension");
    }
    return *codec;
}

Size sizeOption(const Args& args, const std::string& key, Size fallback) {
    if (!args.has(key)) {
        return fallback;
    }
    const auto size = parseSize(args.get(key, ""));
    if (!size || !size->even()) {
        throw std::invalid_argument(key + " needs an even size like 1920x1080");
    }
    return *size;
}

void applyEncoderOptions(const Args& args, codec::EncoderSettings& settings) {
    settings.bitrate = std::stoi(args.get("--bitrate", "0"));
    settings.preset = std::stoi(args.get("--preset", "4"));
}

double megabits(std::size_t bytes) {
    return static_cast<double>(bytes) * 8.0 / 1e6;
}

int commandGenerate(const Args& args) {
    if (args.files.size() != 1) {
        throw std::invalid_argument("generate needs one output file");
    }
    const std::filesystem::path out = args.files[0];
    codec::EncoderSettings settings;
    settings.codec = codecOf(out);
    settings.size = sizeOption(args, "--size", {1920, 1080});
    settings.frameRateNum = std::stoi(args.get("--fps", "30"));
    applyEncoderOptions(args, settings);
    const int frames = std::stoi(args.get("--frames", "300"));

    const auto start = std::chrono::steady_clock::now();
    const auto stream = pipeline::generateTestVideo(frames, settings);
    const double ms = millisecondsSince(start);
    codec::writeFile(out, stream);
    std::printf("Wrote %s: %d frames, %dx%d %s, %.1f MB (%.1f Mbit/s), rendered and encoded at %.0f fps\n",
                out.string().c_str(), frames, settings.size.width, settings.size.height, codecName(settings.codec),
                static_cast<double>(stream.size()) / 1e6,
                megabits(stream.size()) / (static_cast<double>(frames) / settings.frameRateNum),
                frames / (ms / 1000.0));
    return 0;
}

int commandInfo(const Args& args) {
    if (args.files.size() != 1) {
        throw std::invalid_argument("info needs one input file");
    }
    const std::filesystem::path in = args.files[0];
    const VideoCodec codec = codecOf(in);
    const auto stream = codec::readFile(in);

    // Stream structure from the bitstream itself (CPU only).
    int pictures = 0;
    int keyframes = 0;
    for (const auto& unit : codec::findNalUnits(stream, codec)) {
        pictures += codec::isPictureData(unit, codec) ? 1 : 0;
        keyframes += codec::isKeyFrame(unit, codec) ? 1 : 0;
    }
    std::printf("File:      %s (%.1f MB)\n", in.string().c_str(), static_cast<double>(stream.size()) / 1e6);
    std::printf("Codec:     %s, %d slice NAL units, %d keyframe NAL units\n", codecName(codec), pictures, keyframes);

    // Decode everything with NVDEC to count frames and measure decoding speed.
    codec::StreamInfo info;
    const auto start = std::chrono::steady_clock::now();
    const std::int64_t frames = pipeline::decodeStream(stream, codec, {}, &info);
    const double ms = millisecondsSince(start);
    std::printf("Video:     %dx%d, %s, %.3f fps declared\n", info.size.width, info.size.height,
                info.progressive ? "progressive" : "interlaced", info.frameRate);
    std::printf("Frames:    %lld, decoded with NVDEC in %.0f ms (%.0f fps)\n", static_cast<long long>(frames), ms,
                frames / (ms / 1000.0));
    return 0;
}

int commandFrame(const Args& args) {
    if (args.files.size() != 2) {
        throw std::invalid_argument("frame needs an input video and an output .png");
    }
    const std::filesystem::path in = args.files[0];
    const std::filesystem::path out = args.files[1];
    const std::int64_t wanted = std::stoll(args.get("--index", "0"));
    const auto stream = codec::readFile(in);

    ImageNv12 frame;
    pipeline::decodeStream(stream, codecOf(in), [&](gpu::Nv12View view, std::int64_t index) {
        if (index == wanted) {
            frame = gpu::downloadNv12(view);
        }
    });
    if (frame.data.empty()) {
        throw std::invalid_argument("The video has no frame " + std::to_string(wanted));
    }
    const ImageRgba rgba = nv12ToRgba(frame);
    if (stbi_write_png(out.string().c_str(), rgba.size.width, rgba.size.height, 4, rgba.pixels.data(),
                       rgba.size.width * 4) == 0) {
        throw std::runtime_error("Cannot write '" + out.string() + "'");
    }
    std::printf("Wrote frame %lld of %s to %s (%dx%d)\n", static_cast<long long>(wanted), in.string().c_str(),
                out.string().c_str(), rgba.size.width, rgba.size.height);
    return 0;
}

int commandProcess(const Args& args) {
    if (args.files.size() != 2) {
        throw std::invalid_argument("process needs an input and an output file");
    }
    const std::filesystem::path in = args.files[0];
    const std::filesystem::path out = args.files[1];
    const VideoCodec inputCodec = codecOf(in);

    pipeline::PipelineOptions options;
    if (args.has("--resize")) {
        options.processing.resize = sizeOption(args, "--resize", {});
    }
    options.processing.blurSigma = std::stof(args.get("--blur", "0"));
    options.processing.sharpenAmount = std::stof(args.get("--sharpen", "0"));
    options.encoder.codec = codecOf(out);
    applyEncoderOptions(args, options.encoder);
    options.poolSize = std::stoi(args.get("--pool", "4"));
    options.threaded = !args.has("--sequential");

    const auto input = codec::readFile(in);
    std::vector<std::uint8_t> output;
    const pipeline::PipelineReport report = pipeline::runPipeline(input, inputCodec, options, output);
    codec::writeFile(out, output);

    std::printf("Input:     %s, %dx%d %s\n", in.string().c_str(), report.input.size.width, report.input.size.height,
                codecName(inputCodec));
    std::printf("Steps:     %s\n", options.processing.describe().c_str());
    std::printf("Output:    %s, %dx%d %s, %.1f MB\n", out.string().c_str(), report.outputSize.width,
                report.outputSize.height, codecName(options.encoder.codec),
                static_cast<double>(report.outputBytes) / 1e6);
    std::printf("Pipeline:  %s, %lld frames in %.2f s = %.0f fps\n",
                options.threaded ? "3 threads (decode | process | encode)" : "sequential",
                static_cast<long long>(report.frames), report.seconds, report.framesPerSecond());
    std::printf("Per frame: process %.2f ms (p95 %.2f), encode %.2f ms (p95 %.2f)\n", report.processMs.mean(),
                report.processMs.percentile(95), report.encodeMs.mean(), report.encodeMs.percentile(95));
    std::printf("Latency:   decoded -> encoded %.2f ms median, %.2f ms p95\n", report.latencyMs.percentile(50),
                report.latencyMs.percentile(95));
    return 0;
}

int run(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
        std::printf("%s", kUsage);
        return argc < 2 ? 1 : 0;
    }
    const std::string command = argv[1];
    if (command == "generate") {
        return commandGenerate(parseArgs(argc, argv, {"--size", "--frames", "--fps", "--bitrate", "--preset"}, {}));
    }
    if (command == "info") {
        return commandInfo(parseArgs(argc, argv, {}, {}));
    }
    if (command == "frame") {
        return commandFrame(parseArgs(argc, argv, {"--index"}, {}));
    }
    if (command == "process") {
        return commandProcess(parseArgs(
            argc, argv, {"--resize", "--blur", "--sharpen", "--bitrate", "--preset", "--pool"}, {"--sequential"}));
    }
    throw std::invalid_argument("Unknown command '" + command + "'");
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "frameflow: %s\n\n%s", error.what(), kUsage);
        return 1;
    }
}
