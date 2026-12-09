// frameflow_bench: measures each stage on its own (decode, every kernel against its CPU reference,
// encode), then the whole pipeline sequentially and with three threads. Prints Markdown tables.
//
//   frameflow_bench [--size 1920x1080] [--frames 300] [--codec h264|hevc]

#include "codec/NvEncoder.h"
#include "core/ImageCpu.h"
#include "core/Motion.h"
#include "core/Stats.h"
#include "gpu/ImageKernels.h"
#include "gpu/MotionDetector.h"
#include "pipeline/Pipeline.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ff;
using Clock = std::chrono::steady_clock;

struct Options {
    Size size{1920, 1080};
    int frames = 300;
    VideoCodec codec = VideoCodec::H264;
};

Options parseOptions(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (i + 1 >= argc) {
            throw std::invalid_argument("Usage: frameflow_bench [--size WxH] [--frames N] [--codec h264|hevc]");
        }
        const std::string value = argv[++i];
        if (arg == "--size") {
            const auto size = parseSize(value);
            if (!size || !size->even()) {
                throw std::invalid_argument("--size needs an even size like 1920x1080");
            }
            options.size = *size;
        } else if (arg == "--frames") {
            options.frames = std::stoi(value);
        } else if (arg == "--codec") {
            options.codec = value == "hevc" ? VideoCodec::HEVC : VideoCodec::H264;
        } else {
            throw std::invalid_argument("Unknown option " + arg);
        }
    }
    return options;
}

/// Median GPU time of `runs` executions of `work` (after one warm-up), from CUDA events.
double gpuMedianMs(int runs, const std::function<void(cudaStream_t)>& work) {
    const gpu::Stream stream;
    gpu::GpuTimer timer;
    work(stream.get());
    stream.synchronize();
    TimingStats stats;
    for (int i = 0; i < runs; ++i) {
        timer.start(stream.get());
        work(stream.get());
        stats.add(static_cast<double>(timer.stop(stream.get())));
    }
    return stats.percentile(50);
}

double cpuMs(const std::function<void()>& work) {
    const auto start = Clock::now();
    work();
    return millisecondsSince(start);
}

void kernelRow(const char* name, double cpu, double gpu, int maxDiff) {
    std::printf("| %s | %.1f | %.3f | %.0fx | %d |\n", name, cpu, gpu, cpu / gpu, maxDiff);
}

int run(const Options& options) {
    cudaDeviceProp device{};
    FF_CUDA_CHECK(cudaGetDeviceProperties(&device, 0));
    const Size size = options.size;
    const Size smaller{size.width * 2 / 3 / 2 * 2, size.height * 2 / 3 / 2 * 2};
    std::printf("GPU: %s | CPU threads: %u | %dx%d %s, %d frames\n\n", device.name, std::thread::hardware_concurrency(),
                size.width, size.height, codecName(options.codec), options.frames);

    // ---- Test clip -----------------------------------------------------------------------------
    codec::EncoderSettings settings;
    settings.codec = options.codec;
    settings.size = size;
    auto start = Clock::now();
    const std::vector<std::uint8_t> clip = pipeline::generateTestVideo(options.frames, settings);
    const double generateMs = millisecondsSince(start);

    // ---- Decode only ---------------------------------------------------------------------------
    start = Clock::now();
    const std::int64_t decoded = pipeline::decodeStream(clip, options.codec);
    const double decodeMs = millisecondsSince(start);

    // ---- Encode only (one frame, repeatedly) ---------------------------------------------------
    double encodeFps = 0.0;
    {
        codec::NvEncoder encoder(settings);
        gpu::DeviceNv12 frame(size);
        frame.upload(rgbaToNv12(testPattern(size, 0)));
        std::vector<std::uint8_t> out;
        start = Clock::now();
        for (int i = 0; i < options.frames; ++i) {
            encoder.encode(frame.view(), out);
        }
        encodeFps = options.frames / (millisecondsSince(start) / 1000.0);
    }

    std::printf("| Stage on its own | Frames per second |\n|---|---|\n");
    std::printf("| Render test pattern + NVENC encode | %.0f |\n", options.frames / (generateMs / 1000.0));
    std::printf("| NVDEC decode | %.0f |\n", static_cast<double>(decoded) / (decodeMs / 1000.0));
    std::printf("| NVENC encode | %.0f |\n\n", encodeFps);

    // ---- Kernels against the CPU reference -----------------------------------------------------
    const ImageRgba rgba = testPattern(size, 7);
    const ImageNv12 nv12 = rgbaToNv12(rgba);
    gpu::DeviceRgba dRgba(size);
    gpu::DeviceRgba dTemp(size);
    gpu::DeviceRgba dOut(size);
    gpu::DeviceRgba dSmall(smaller);
    gpu::DeviceNv12 dNv12(size);
    dRgba.upload(rgba);
    dNv12.upload(nv12);
    constexpr int kRuns = 50;

    std::printf("| Kernel (%dx%d) | CPU reference, 1 thread (ms) | GPU (ms) | Speed-up | Max diff vs CPU |\n",
                size.width, size.height);
    std::printf("|---|---|---|---|---|\n");

    ImageRgba cpuRgba;
    double cpu = cpuMs([&] { cpuRgba = nv12ToRgba(nv12); });
    double gpuTime = gpuMedianMs(kRuns, [&](cudaStream_t s) { gpu::nv12ToRgba(dNv12.view(), dOut.view(), s); });
    kernelRow("NV12 -> RGBA (BT.709)", cpu, gpuTime, maxChannelDiff(cpuRgba, dOut.download()));

    ImageNv12 cpuNv12;
    cpu = cpuMs([&] { cpuNv12 = rgbaToNv12(rgba); });
    gpuTime = gpuMedianMs(kRuns, [&](cudaStream_t s) { gpu::rgbaToNv12(dRgba.view(), dNv12.view(), s); });
    const ImageNv12 gpuNv12 = dNv12.download();
    int nv12Diff = 0;
    for (std::size_t i = 0; i < cpuNv12.data.size(); ++i) {
        nv12Diff = std::max(nv12Diff, std::abs(static_cast<int>(cpuNv12.data[i]) - static_cast<int>(gpuNv12.data[i])));
    }
    kernelRow("RGBA -> NV12 (BT.709)", cpu, gpuTime, nv12Diff);

    char label[64];
    std::snprintf(label, sizeof(label), "Bilinear resize to %dx%d", smaller.width, smaller.height);
    cpu = cpuMs([&] { cpuRgba = resizeBilinear(rgba, smaller); });
    gpuTime = gpuMedianMs(kRuns, [&](cudaStream_t s) { gpu::resizeBilinear(dRgba.view(), dSmall.view(), s); });
    kernelRow(label, cpu, gpuTime, maxChannelDiff(cpuRgba, dSmall.download()));

    cpu = cpuMs([&] { cpuRgba = gaussianBlur(rgba, 2.0f); });
    gpuTime = gpuMedianMs(kRuns,
                          [&](cudaStream_t s) { gpu::gaussianBlur(dRgba.view(), dTemp.view(), dOut.view(), 2.0f, s); });
    kernelRow("Gaussian blur, sigma 2 (13 taps, 2 passes)", cpu, gpuTime, maxChannelDiff(cpuRgba, dOut.download()));

    cpu = cpuMs([&] { cpuRgba = unsharpMask(rgba, 1.0f, 0.8f); });
    gpuTime = gpuMedianMs(kRuns, [&](cudaStream_t s) {
        gpu::gaussianBlur(dRgba.view(), dOut.view(), dTemp.view(), 1.0f, s);
        gpu::unsharpMask(dRgba.view(), dTemp.view(), dOut.view(), 0.8f, s);
    });
    kernelRow("Unsharp mask, sigma 1, amount 0.8", cpu, gpuTime, maxChannelDiff(cpuRgba, dOut.download()));

    // ---- Motion detection on the motion scene -------------------------------------------------
    {
        const MotionParams params;
        MotionDetectorCpu cpuMotion(size, params);
        gpu::MotionDetector gpuMotion(size, params);
        gpu::DeviceNv12 motionFrame(size);
        ImageNv12 scene;
        for (int f = 0; f <= 30; ++f) { // Past the warm-up, so the frame has moving objects.
            scene = rgbaToNv12(testPattern(size, f, Scene::Motion));
            motionFrame.upload(scene);
            (void)cpuMotion.detect(scene);
            gpuMotion.detect(motionFrame.view(), nullptr);
        }
        std::vector<MotionBox> cpuBoxes;
        cpu = cpuMs([&] { cpuBoxes = cpuMotion.detect(scene); });
        gpuTime = gpuMedianMs(kRuns, [&](cudaStream_t s) { gpuMotion.detect(motionFrame.view(), s); });
        std::printf("| Motion detection (model, opening, labelling, %zu boxes) | %.1f | %.3f | %.0fx | - |\n",
                    cpuBoxes.size(), cpu, gpuTime, cpu / gpuTime);
    }

    // ---- Whole pipeline ----------------------------------------------------------------------
    pipeline::PipelineOptions pipelineOptions;
    pipelineOptions.processing.resize = smaller;
    pipelineOptions.processing.sharpenAmount = 0.8f;
    pipelineOptions.encoder.codec = options.codec;
    std::printf("\n| Pipeline: decode, %s, encode | Frames per second | Latency median / p95 (ms) |\n",
                pipelineOptions.processing.describe().c_str());
    std::printf("|---|---|---|\n");
    for (const bool threaded : {false, true}) {
        pipelineOptions.threaded = threaded;
        std::vector<std::uint8_t> out;
        const auto report = pipeline::runPipeline(clip, options.codec, pipelineOptions, out);
        std::printf("| %s | %.0f | %.2f / %.2f |\n", threaded ? "3 threads, 4-frame pools" : "Sequential (1 thread)",
                    report.framesPerSecond(), report.latencyMs.percentile(50), report.latencyMs.percentile(95));
    }

    // Motion detection in the pipeline, on a clip that actually moves.
    const std::vector<std::uint8_t> motionClip = pipeline::generateTestVideo(options.frames, settings, Scene::Motion);
    pipelineOptions.processing.detectMotion = true;
    pipelineOptions.threaded = true;
    std::vector<std::uint8_t> out;
    const auto report = pipeline::runPipeline(motionClip, options.codec, pipelineOptions, out);
    std::printf("| 3 threads, + motion detection and boxes (motion scene) | %.0f | %.2f / %.2f |\n",
                report.framesPerSecond(), report.latencyMs.percentile(50), report.latencyMs.percentile(95));
    std::printf("\nMotion scene: %lld of %lld frames with motion, %lld boxes; process stage %.2f ms per frame\n",
                static_cast<long long>(report.framesWithMotion), static_cast<long long>(report.frames),
                static_cast<long long>(report.motionBoxes), report.processMs.mean());

#ifdef FRAMEFLOW_WITH_ONNXRUNTIME
    // Object detection (YOLOX-S, 640x640) in the pipeline, when the model has been downloaded.
    const std::filesystem::path model = "models/yolox_s.onnx";
    if (std::filesystem::exists(model)) {
        pipelineOptions.processing.detectMotion = false;
        pipelineOptions.processing.objectModel = model;
        std::vector<std::uint8_t> detectOut;
        const auto detect = pipeline::runPipeline(motionClip, options.codec, pipelineOptions, detectOut);
        std::printf("\n| Object detection (YOLOX-S 640x640, ONNX Runtime CUDA) | Median (ms) | p95 (ms) |\n");
        std::printf("|---|---|---|\n");
        std::printf("| Letterbox + NV12 to planar BGR (CUDA kernel) | %.3f | %.3f |\n",
                    detect.detectPreprocessMs.percentile(50), detect.detectPreprocessMs.percentile(95));
        std::printf("| Inference | %.2f | %.2f |\n", detect.detectInferenceMs.percentile(50),
                    detect.detectInferenceMs.percentile(95));
        std::printf("| Decode (CUDA kernel) + NMS | %.3f | %.3f |\n", detect.detectPostprocessMs.percentile(50),
                    detect.detectPostprocessMs.percentile(95));
        std::printf("| Whole pipeline, 3 threads, + detection and boxes | %.0f fps | latency %.2f |\n",
                    detect.framesPerSecond(), detect.latencyMs.percentile(50));
    } else {
        std::printf("\nObject detection skipped: %s not found (see the README)\n", model.string().c_str());
    }
#endif
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(parseOptions(argc, argv));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "frameflow_bench: %s\n", error.what());
        return 1;
    }
}
