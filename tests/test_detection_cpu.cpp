#include "core/Detection.h"
#include "core/DetectionMath.h"
#include "core/ImageCpu.h"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

using namespace ff;

TEST(Detection, IntersectionOverUnion) {
    const Detection a{0, 0, 10, 10, 0, 1.0f};
    const Detection b{5, 0, 10, 10, 0, 1.0f};
    EXPECT_NEAR(intersectionOverUnion(a, b), 50.0f / 150.0f, 1e-6f);
    EXPECT_FLOAT_EQ(intersectionOverUnion(a, a), 1.0f);
    EXPECT_FLOAT_EQ(intersectionOverUnion(a, Detection{20, 20, 5, 5, 0, 1.0f}), 0.0f);
}

TEST(Detection, NonMaximumSuppressionIsPerClassAndKeepsTheBest) {
    const std::vector<Detection> candidates = {
        {0, 0, 10, 10, 16, 0.6f}, // Overlaps the next one heavily: dropped.
        {1, 0, 10, 10, 16, 0.9f},
        {1, 0, 10, 10, 1, 0.5f},  // Same place, other class: kept.
        {50, 50, 10, 10, 16, 0.4f},
    };
    const auto kept = nonMaximumSuppression(candidates, 0.45f);
    ASSERT_EQ(kept.size(), 3u);
    EXPECT_FLOAT_EQ(kept[0].score, 0.9f); // Sorted by score.
    EXPECT_EQ(kept[1].classId, 1);
    EXPECT_FLOAT_EQ(kept[2].score, 0.4f);
}

TEST(Detection, CocoNames) {
    EXPECT_EQ(cocoClassName(0), "person");
    EXPECT_EQ(cocoClassName(16), "dog");
    EXPECT_EQ(cocoClassName(79), "toothbrush");
    EXPECT_EQ(cocoClassName(80), "unknown");
}

TEST(Yolox, AnchorLayoutCoversThreeStrides) {
    EXPECT_EQ(yoloxAnchorCount(640), 6400 + 1600 + 400);
    int gx = 0, gy = 0, stride = 0;
    yoloxAnchor(0, 640, gx, gy, stride);
    EXPECT_EQ(stride, 8);
    yoloxAnchor(81, 640, gx, gy, stride);
    EXPECT_EQ(gx, 1);
    EXPECT_EQ(gy, 1);
    yoloxAnchor(6400, 640, gx, gy, stride);
    EXPECT_EQ(stride, 16);
    EXPECT_EQ(gx, 0);
    yoloxAnchor(8399, 640, gx, gy, stride);
    EXPECT_EQ(stride, 32);
    EXPECT_EQ(gx, 19);
    EXPECT_EQ(gy, 19);
}

TEST(Yolox, DecodesAnAnchorIntoFramePixels) {
    constexpr int kInput = 64; // 64 + 16 + 4 = 84 anchors.
    constexpr int kClasses = 3;
    std::vector<float> output(static_cast<std::size_t>(yoloxAnchorCount(kInput)) * (5 + kClasses), 0.0f);
    // Anchor 10 of the stride-8 grid is cell (2, 1). Box centre offset (0.5, 0.5), size exp(1) * 8.
    float* row = output.data() + 10 * (5 + kClasses);
    row[0] = 0.5f;
    row[1] = 0.5f;
    row[2] = 1.0f;
    row[3] = 1.0f;
    row[4] = 0.9f;  // Objectness.
    row[5 + 2] = 0.8f; // Class 2.
    const float scale = 0.5f; // The frame was twice the input size.
    const auto detections = decodeYolox(output, kInput, kClasses, scale, 0.3f);
    ASSERT_EQ(detections.size(), 1u);
    const Detection& d = detections[0];
    EXPECT_EQ(d.classId, 2);
    EXPECT_NEAR(d.score, 0.72f, 1e-6f);
    const float size = std::exp(1.0f) * 8.0f;
    EXPECT_NEAR(d.width, size / scale, 1e-3f);
    EXPECT_NEAR(d.x, ((2.5f * 8.0f) - size / 2.0f) / scale, 1e-3f);
    EXPECT_NEAR(d.y, ((1.5f * 8.0f) - size / 2.0f) / scale, 1e-3f);
}

TEST(Yolox, LetterboxPadsTheRightAndBottomWithGrey) {
    ImageRgba image(Size{40, 20});
    for (auto& p : image.pixels) {
        p = packRgba(200, 100, 50);
    }
    const auto tensor = letterboxToPlanarBgr(rgbaToNv12(image), 32); // Scale 0.8: 32 x 16 of image.
    const std::size_t plane = 32 * 32;
    EXPECT_NEAR(tensor[5 * 32 + 5], 50.0f, 2.0f);              // Blue plane first.
    EXPECT_NEAR(tensor[2 * plane + 5 * 32 + 5], 200.0f, 2.0f); // Red plane last.
    EXPECT_FLOAT_EQ(tensor[20 * 32 + 5], kLetterboxPad);       // Below the image.
}
