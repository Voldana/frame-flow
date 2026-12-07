#include "codec/CodecApi.h"
#include "core/ImageCpu.h"
#include "pipeline/Pipeline.h"

#include <gtest/gtest.h>

#include <stdexcept>

using namespace ff;

#define REQUIRE_CODECS()                                                                                               \
    if (!codec::decoderAvailable() || !codec::encoderAvailable())                                                      \
    GTEST_SKIP() << "NVDEC/NVENC not available (needs an NVIDIA GPU and driver)"

namespace {

std::vector<std::uint8_t> testClip(int frames, Size size = {320, 240}) {
    codec::EncoderSettings settings;
    settings.size = size;
    settings.bitrate = 6'000'000;
    return pipeline::generateTestVideo(frames, settings);
}

} // namespace

TEST(Pipeline, ProcessesEveryFrameInBothModes) {
    REQUIRE_CODECS();
    const auto clip = testClip(40);
    for (const bool threaded : {false, true}) {
        pipeline::PipelineOptions options;
        options.threaded = threaded;
        options.processing.resize = Size{160, 120};
        options.processing.sharpenAmount = 0.5f;
        options.chunkBytes = 4096; // Many small chunks: frames span chunk boundaries.
        std::vector<std::uint8_t> output;
        const auto report = pipeline::runPipeline(clip, VideoCodec::H264, options, output);
        EXPECT_EQ(report.frames, 40) << (threaded ? "threaded" : "sequential");
        EXPECT_EQ(report.outputSize, (Size{160, 120}));
        const auto frames = pipeline::decodeToHost(output, VideoCodec::H264);
        ASSERT_EQ(frames.size(), 40u);
        EXPECT_EQ(frames[0].size, (Size{160, 120}));
    }
}

TEST(Pipeline, ThreadedAndSequentialProduceTheSamePictures) {
    REQUIRE_CODECS();
    const auto clip = testClip(20);
    std::vector<std::vector<ImageNv12>> results;
    for (const bool threaded : {false, true}) {
        pipeline::PipelineOptions options;
        options.threaded = threaded;
        options.processing.blurSigma = 1.5f;
        std::vector<std::uint8_t> output;
        (void)pipeline::runPipeline(clip, VideoCodec::H264, options, output);
        results.push_back(pipeline::decodeToHost(output, VideoCodec::H264));
    }
    ASSERT_EQ(results[0].size(), results[1].size());
    for (std::size_t i = 0; i < results[0].size(); ++i) {
        // Same frames in the same order through the same encoder settings.
        EXPECT_GT(lumaPsnr(results[0][i], results[1][i]), 45.0) << "frame " << i;
    }
}

TEST(Pipeline, TranscodesH264ToHevc) {
    REQUIRE_CODECS();
    const auto clip = testClip(15);
    pipeline::PipelineOptions options;
    options.encoder.codec = VideoCodec::HEVC;
    std::vector<std::uint8_t> output;
    const auto report = pipeline::runPipeline(clip, VideoCodec::H264, options, output);
    EXPECT_EQ(report.frames, 15);
    EXPECT_EQ(pipeline::decodeToHost(output, VideoCodec::HEVC).size(), 15u);
}

TEST(Pipeline, WorksWithTheSmallestPoolAndRejectsSmallerOnes) {
    REQUIRE_CODECS();
    const auto clip = testClip(12);
    pipeline::PipelineOptions options;
    options.poolSize = 2;
    std::vector<std::uint8_t> output;
    EXPECT_EQ(pipeline::runPipeline(clip, VideoCodec::H264, options, output).frames, 12);
    options.poolSize = 1;
    EXPECT_THROW((void)pipeline::runPipeline(clip, VideoCodec::H264, options, output), std::invalid_argument);
}

TEST(Pipeline, ReportsAnErrorFromAStageInsteadOfHanging) {
    REQUIRE_CODECS();
    const auto clip = testClip(10, {320, 240});
    pipeline::PipelineOptions options;
    options.encoder.preset = 4;
    options.encoder.gopLength = 0; // Invalid: the encode stage throws while the others are running.
    std::vector<std::uint8_t> output;
    EXPECT_THROW((void)pipeline::runPipeline(clip, VideoCodec::H264, options, output), std::invalid_argument);
}
