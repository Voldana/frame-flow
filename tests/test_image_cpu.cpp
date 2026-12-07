#include "core/Image.h"
#include "core/ImageCpu.h"
#include "core/Stats.h"

#include <gtest/gtest.h>

#include <cmath>
#include <numeric>
#include <stdexcept>

using namespace ff;

TEST(Size, ParsesWidthByHeight) {
    EXPECT_EQ(parseSize("1920x1080"), (Size{1920, 1080}));
    EXPECT_FALSE(parseSize("1920"));
    EXPECT_FALSE(parseSize("0x10"));
    EXPECT_FALSE(parseSize("12x7a"));
}

TEST(Codec, ComesFromTheFileExtension) {
    EXPECT_EQ(codecFromPath("clip.h264"), VideoCodec::H264);
    EXPECT_EQ(codecFromPath("dir/CLIP.265"), VideoCodec::HEVC);
    EXPECT_EQ(codecFromPath("a.hevc"), VideoCodec::HEVC);
    EXPECT_FALSE(codecFromPath("movie.mp4"));
}

TEST(ColourConversion, MapsBlackAndWhiteToVideoRange) {
    ImageRgba image(Size{2, 2});
    image.at(0, 0) = image.at(1, 0) = packRgba(255, 255, 255);
    image.at(0, 1) = image.at(1, 1) = packRgba(0, 0, 0);
    const ImageNv12 nv12 = rgbaToNv12(image);
    EXPECT_EQ(nv12.luma()[0], 235);   // White.
    EXPECT_EQ(nv12.luma()[2], 16);    // Black.
    EXPECT_EQ(nv12.chroma()[0], 128); // Grey: no colour.
    EXPECT_EQ(nv12.chroma()[1], 128);
}

TEST(ColourConversion, RoundTripsSmoothImagesClosely) {
    // 4:2:0 loses chroma detail, so use a smooth image where neighbouring pixels have similar colour.
    ImageRgba image(Size{64, 48});
    for (int y = 0; y < 48; ++y) {
        for (int x = 0; x < 64; ++x) {
            image.at(x, y) = packRgba(static_cast<std::uint8_t>(x * 4), static_cast<std::uint8_t>(y * 5), 120);
        }
    }
    // Red changes by 4 per pixel and each chroma sample averages two columns, so up to about half a step
    // of colour is lost, plus rounding in both directions.
    EXPECT_LE(maxChannelDiff(image, nv12ToRgba(rgbaToNv12(image))), 6);
}

TEST(ColourConversion, RejectsOddSizes) {
    EXPECT_THROW((void)rgbaToNv12(ImageRgba(Size{3, 2})), std::invalid_argument);
}

TEST(Resize, SameSizeIsIdentityAndHalvingAverages) {
    const ImageRgba image = testPattern({40, 30}, 3);
    EXPECT_EQ(maxChannelDiff(image, resizeBilinear(image, image.size)), 0);

    ImageRgba stripes(Size{4, 2});
    for (int x = 0; x < 4; ++x) {
        for (int y = 0; y < 2; ++y) {
            stripes.at(x, y) = x % 2 == 0 ? packRgba(0, 0, 0) : packRgba(200, 200, 200);
        }
    }
    const ImageRgba half = resizeBilinear(stripes, {2, 1}); // Samples land between two columns.
    EXPECT_EQ(channel(half.at(0, 0), 0), 100);
    EXPECT_EQ(channel(half.at(1, 0), 0), 100);
}

TEST(Blur, KernelIsNormalizedAndClamped) {
    const auto weights = gaussianKernel(1.5f);
    EXPECT_EQ(weights.size(), 11u); // radius ceil(4.5) = 5.
    EXPECT_NEAR(std::accumulate(weights.begin(), weights.end(), 0.0f), 1.0f, 1e-6f);
    EXPECT_EQ(gaussianKernel(100.0f).size(), static_cast<std::size_t>(2 * kMaxBlurRadius + 1));
    EXPECT_THROW((void)gaussianKernel(0.0f), std::invalid_argument);
}

TEST(Blur, LeavesFlatImagesUnchangedAndSoftensEdges) {
    ImageRgba flat(Size{16, 16});
    for (auto& p : flat.pixels) {
        p = packRgba(90, 140, 30);
    }
    EXPECT_EQ(maxChannelDiff(flat, gaussianBlur(flat, 2.0f)), 0);
    EXPECT_EQ(maxChannelDiff(flat, unsharpMask(flat, 1.0f, 1.5f)), 0);

    ImageRgba edge(Size{16, 4});
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 16; ++x) {
            edge.at(x, y) = x < 8 ? packRgba(0, 0, 0) : packRgba(255, 255, 255);
        }
    }
    const ImageRgba soft = gaussianBlur(edge, 1.0f);
    EXPECT_GT(channel(soft.at(7, 1), 0), 0);
    EXPECT_LT(channel(soft.at(8, 1), 0), 255);
    const ImageRgba sharp = unsharpMask(soft, 1.0f, 1.0f);
    EXPECT_LT(channel(sharp.at(7, 1), 0), channel(soft.at(7, 1), 0)); // Edge contrast restored.
    EXPECT_GT(channel(sharp.at(8, 1), 0), channel(soft.at(8, 1), 0));
}

TEST(Psnr, IsInfiniteForIdenticalImagesAndFallsWithNoise) {
    const ImageNv12 a = rgbaToNv12(testPattern({32, 32}, 0));
    EXPECT_TRUE(std::isinf(lumaPsnr(a, a)));
    ImageNv12 b = a;
    b.luma()[5] = static_cast<std::uint8_t>(b.luma()[5] + 10);
    EXPECT_GT(lumaPsnr(a, b), 40.0);
    EXPECT_LT(lumaPsnr(a, b), 60.0);
}

TEST(TimingStats, ReportsMeanAndPercentiles) {
    TimingStats stats;
    EXPECT_EQ(stats.percentile(50), 0.0);
    for (int i = 1; i <= 100; ++i) {
        stats.add(i);
    }
    EXPECT_DOUBLE_EQ(stats.mean(), 50.5);
    EXPECT_DOUBLE_EQ(stats.percentile(50), 50.0);
    EXPECT_DOUBLE_EQ(stats.percentile(95), 95.0);
    EXPECT_DOUBLE_EQ(stats.percentile(100), 100.0);
}
