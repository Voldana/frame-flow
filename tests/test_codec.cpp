#include "codec/Bitstream.h"
#include "codec/CodecApi.h"
#include "codec/NvEncoder.h"
#include "core/ImageCpu.h"
#include "pipeline/Pipeline.h"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

using namespace ff;

#define REQUIRE_CODECS()                                                                                               \
    if (!codec::decoderAvailable() || !codec::encoderAvailable())                                                      \
    GTEST_SKIP() << "NVDEC/NVENC not available (needs an NVIDIA GPU and driver)"

namespace {

codec::EncoderSettings settingsFor(VideoCodec codec, Size size) {
    codec::EncoderSettings settings;
    settings.codec = codec;
    settings.size = size;
    settings.gopLength = 10;
    settings.bitrate = 8'000'000;
    return settings;
}

} // namespace

class CodecRoundTrip : public ::testing::TestWithParam<VideoCodec> {};

TEST_P(CodecRoundTrip, DecodesWhatWasEncodedAtGoodQuality) {
    REQUIRE_CODECS();
    const Size size{640, 360};
    constexpr int kFrames = 25;
    const auto stream = pipeline::generateTestVideo(kFrames, settingsFor(GetParam(), size));
    ASSERT_FALSE(stream.empty());

    codec::StreamInfo info;
    std::int64_t frames = 0;
    double worstPsnr = INFINITY;
    pipeline::decodeStream(
        stream, GetParam(),
        [&](gpu::Nv12View frame, std::int64_t index) {
            const ImageNv12 decoded = gpu::downloadNv12(frame);
            const ImageNv12 original = rgbaToNv12(testPattern(size, static_cast<int>(index)));
            worstPsnr = std::min(worstPsnr, lumaPsnr(original, decoded));
            ++frames;
        },
        &info);
    EXPECT_EQ(frames, kFrames);
    EXPECT_EQ(info.size, size);
    EXPECT_GT(worstPsnr, 35.0); // Lossy, but close to the source: 8 Mbit/s for 360p is generous.
}

TEST_P(CodecRoundTrip, PlacesKeyframesAtTheGopLength) {
    REQUIRE_CODECS();
    const auto stream = pipeline::generateTestVideo(25, settingsFor(GetParam(), {320, 240}));
    int keyframes = 0;
    for (const auto& unit : codec::findNalUnits(stream, GetParam())) {
        keyframes += codec::isKeyFrame(unit, GetParam()) ? 1 : 0;
    }
    EXPECT_EQ(keyframes, 3); // Frames 0, 10 and 20.
}

INSTANTIATE_TEST_SUITE_P(Codecs, CodecRoundTrip, ::testing::Values(VideoCodec::H264, VideoCodec::HEVC),
                         [](const auto& info) { return info.param == VideoCodec::H264 ? "H264" : "HEVC"; });

TEST(Decoder, CropsCodedSizeToTheDisplaySize) {
    REQUIRE_CODECS();
    // 1080 is not a multiple of 16: H.264 codes 1088 rows and crops. The decoder must return 1080.
    const auto stream = pipeline::generateTestVideo(2, settingsFor(VideoCodec::H264, {1920, 1080}));
    const auto frames = pipeline::decodeToHost(stream, VideoCodec::H264);
    ASSERT_EQ(frames.size(), 2u);
    EXPECT_EQ(frames[0].size, (Size{1920, 1080}));
}

TEST(Decoder, RejectsDataWithoutAStream) {
    REQUIRE_CODECS();
    const std::vector<std::uint8_t> garbage(4096, 0x5A);
    EXPECT_THROW((void)pipeline::probeStream(garbage, VideoCodec::H264), std::runtime_error);
}

TEST(Encoder, RejectsFramesOfTheWrongSize) {
    REQUIRE_CODECS();
    codec::NvEncoder encoder(settingsFor(VideoCodec::H264, {320, 240}));
    gpu::DeviceNv12 frame(Size{160, 120});
    std::vector<std::uint8_t> out;
    EXPECT_THROW(encoder.encode(frame.view(), out), std::invalid_argument);
    EXPECT_THROW(codec::NvEncoder(settingsFor(VideoCodec::H264, {321, 240})), std::invalid_argument);
}
