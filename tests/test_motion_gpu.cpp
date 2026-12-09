#include "codec/CodecApi.h"
#include "core/ImageCpu.h"
#include "core/Motion.h"
#include "gpu/DeviceImage.h"
#include "gpu/MotionDetector.h"
#include "pipeline/Pipeline.h"

#include <gtest/gtest.h>

#include <map>

using namespace ff;

#define REQUIRE_CUDA()                                                                                                 \
    if (!gpu::hasCudaDevice())                                                                                         \
    GTEST_SKIP() << "No CUDA device available"

#define REQUIRE_CODECS()                                                                                               \
    if (!codec::decoderAvailable() || !codec::encoderAvailable())                                                      \
    GTEST_SKIP() << "NVDEC/NVENC not available (needs an NVIDIA GPU and driver)"

namespace {

/// Runs the CPU and GPU detectors side by side and requires identical masks and boxes every frame.
void expectGpuMatchesCpu(Size size, int frames) {
    const MotionParams params;
    MotionDetectorCpu cpu(size, params);
    gpu::MotionDetector gpu(size, params);
    gpu::DeviceNv12 frame(size);
    int framesWithBoxes = 0;
    for (int f = 0; f < frames; ++f) {
        const ImageNv12 image = rgbaToNv12(testPattern(size, f, Scene::Motion));
        frame.upload(image);
        const auto expected = cpu.detect(image);
        gpu.detect(frame.view(), nullptr);
        const auto actual = gpu.boxes(nullptr);
        ASSERT_EQ(gpu.mask(), cpu.mask()) << "mask differs at frame " << f;
        ASSERT_EQ(actual, expected) << "boxes differ at frame " << f;
        framesWithBoxes += expected.empty() ? 0 : 1;
    }
    // The scene really moves after the warm-up, so the comparison is not vacuous.
    EXPECT_GE(framesWithBoxes, (frames - params.warmupFrames) * 3 / 4);
}

} // namespace

TEST(MotionGpu, MatchesTheCpuReferenceExactly) {
    REQUIRE_CUDA();
    expectGpuMatchesCpu({320, 240}, 60);
}

TEST(MotionGpu, MatchesAtHdWithManyThreadsMergingComponents) {
    REQUIRE_CUDA();
    expectGpuMatchesCpu({1280, 720}, 45);
}

TEST(MotionGpu, DrawsBoxOutlinesOnly) {
    REQUIRE_CUDA();
    const Size size{64, 64};
    gpu::DeviceRgba frame(size);
    ImageRgba black(size);
    for (auto& p : black.pixels) {
        p = packRgba(0, 0, 0);
    }
    frame.upload(black);
    const MotionBox box{16, 16, 32, 32, 10};
    gpu::DeviceBuffer<MotionBox> boxes(1);
    gpu::DeviceBuffer<int> count(1);
    const int one = 1;
    FF_CUDA_CHECK(cudaMemcpy(boxes.get(), &box, sizeof(box), cudaMemcpyHostToDevice));
    FF_CUDA_CHECK(cudaMemcpy(count.get(), &one, sizeof(one), cudaMemcpyHostToDevice));
    gpu::drawBoxes(frame.view(), boxes.get(), count.get(), 1, size, 2, make_uchar4(255, 0, 0, 255), nullptr);
    const ImageRgba out = frame.download();
    EXPECT_EQ(channel(out.at(16, 30), 0), 255); // Left edge.
    EXPECT_EQ(channel(out.at(47, 30), 0), 255); // Right edge.
    EXPECT_EQ(channel(out.at(30, 30), 0), 0);   // Inside stays untouched.
    EXPECT_EQ(channel(out.at(10, 10), 0), 0);   // Outside too.
}

TEST(MotionGpu, PipelineReportsMotionPerFrame) {
    REQUIRE_CODECS();
    codec::EncoderSettings settings;
    settings.size = {640, 360};
    settings.bitrate = 8'000'000;
    const auto clip = pipeline::generateTestVideo(60, settings, Scene::Motion);

    pipeline::PipelineOptions options;
    options.processing.detectMotion = true;
    std::map<std::int64_t, std::size_t> boxesPerFrame;
    options.onAnalysis = [&](std::int64_t frame, const pipeline::FrameAnalysis& analysis) {
        boxesPerFrame[frame] = analysis.motion.size();
    };
    std::vector<std::uint8_t> output;
    const auto report = pipeline::runPipeline(clip, VideoCodec::H264, options, output);

    EXPECT_EQ(boxesPerFrame.size(), 60u); // Called for every frame, in order.
    EXPECT_EQ(boxesPerFrame.begin()->first, 0);
    EXPECT_EQ(boxesPerFrame[3], 0u); // Still warming up.
    EXPECT_GT(report.framesWithMotion, 30);
    EXPECT_GE(report.motionBoxes, report.framesWithMotion);
}
