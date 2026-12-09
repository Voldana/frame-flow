#include "core/ImageCpu.h"
#include "core/Motion.h"

#include <gtest/gtest.h>

#include <vector>

using namespace ff;

namespace {

constexpr Size kSize{160, 120}; // 40 x 30 cells of 4x4 pixels.

struct Square {
    int x, y, size;
    std::uint8_t level;
};

/// Static textured background with +-3 noise per frame, plus the given squares.
ImageNv12 frameWith(int frame, const std::vector<Square>& squares) {
    ImageRgba image(kSize);
    for (int y = 0; y < kSize.height; ++y) {
        for (int x = 0; x < kSize.width; ++x) {
            const int base = 80 + ((x / 16 + y / 16) % 2) * 20;
            const unsigned hash = (static_cast<unsigned>(x) * 73856093u) ^ (static_cast<unsigned>(y) * 19349663u) ^
                                  (static_cast<unsigned>(frame) * 83492791u);
            const auto level = static_cast<std::uint8_t>(base + static_cast<int>((hash >> 7) % 7u) - 3);
            image.at(x, y) = packRgba(level, level, level);
        }
    }
    for (const Square& s : squares) {
        for (int y = s.y; y < s.y + s.size; ++y) {
            for (int x = s.x; x < s.x + s.size; ++x) {
                image.at(x, y) = packRgba(s.level, s.level, s.level);
            }
        }
    }
    return rgbaToNv12(image);
}

MotionParams params() {
    MotionParams p;
    p.warmupFrames = 10;
    return p;
}

/// Warms up on the empty background, then returns the boxes for one frame with the squares.
std::vector<MotionBox> detectAfterWarmup(const std::vector<Square>& squares) {
    MotionDetectorCpu detector(kSize, params());
    for (int f = 0; f < 12; ++f) {
        EXPECT_TRUE(detector.detect(frameWith(f, {})).empty());
    }
    return detector.detect(frameWith(12, squares));
}

bool contains(const MotionBox& box, int x, int y) {
    return x >= box.x && x < box.x + box.width && y >= box.y && y < box.y + box.height;
}

} // namespace

TEST(MotionCpu, IgnoresSensorNoiseOnAStillScene) {
    MotionDetectorCpu detector(kSize, params());
    for (int f = 0; f < 60; ++f) {
        EXPECT_TRUE(detector.detect(frameWith(f, {})).empty()) << "frame " << f;
    }
}

TEST(MotionCpu, FindsAMovingSquare) {
    const auto boxes = detectAfterWarmup({{60, 40, 24, 230}});
    ASSERT_EQ(boxes.size(), 1u);
    EXPECT_TRUE(contains(boxes[0], 72, 52)); // Centre of the square.
    EXPECT_LE(boxes[0].width, 32);           // Tight: at most one cell of slack on each side.
    EXPECT_GE(boxes[0].width, 20);
}

TEST(MotionCpu, SeparatesTwoObjects) {
    const auto boxes = detectAfterWarmup({{8, 8, 20, 230}, {110, 70, 20, 20}});
    ASSERT_EQ(boxes.size(), 2u);
    EXPECT_TRUE(contains(boxes[0], 18, 18)); // Sorted top to bottom.
    EXPECT_TRUE(contains(boxes[1], 120, 80));
}

TEST(MotionCpu, RemovesSpecksSmallerThanTheOpening) {
    // 6x6 pixels covers at most 2x2 cells: the 3x3 erosion removes it.
    EXPECT_TRUE(detectAfterWarmup({{80, 60, 6, 250}}).empty());
}

TEST(MotionCpu, JoinsObjectsTouchingAtACorner) {
    // Two 16x16 squares meeting diagonally are 8-connected: one region.
    const auto boxes = detectAfterWarmup({{40, 40, 16, 240}, {56, 56, 16, 240}});
    ASSERT_EQ(boxes.size(), 1u);
    EXPECT_TRUE(contains(boxes[0], 44, 44));
    EXPECT_TRUE(contains(boxes[0], 68, 68));
}

TEST(MotionCpu, WarmupReportsNothingEvenWithMotion) {
    MotionDetectorCpu detector(kSize, params());
    detector.detect(frameWith(0, {}));
    EXPECT_TRUE(detector.detect(frameWith(1, {{60, 40, 24, 230}})).empty());
}

TEST(MotionCpu, SortsBoxesTopToBottomThenLeftToRight) {
    std::vector<MotionBox> boxes = {{50, 10, 4, 4, 1}, {10, 10, 4, 4, 1}, {0, 5, 4, 4, 1}};
    sortBoxes(boxes);
    EXPECT_EQ(boxes[0].y, 5);
    EXPECT_EQ(boxes[1].x, 10);
    EXPECT_EQ(boxes[2].x, 50);
}

TEST(MotionCpu, KeepsDetectingASlowUniformObject) {
    // A large flat square creeping one pixel per frame: its interior cells stay covered for many frames.
    // Updating the variance of foreground cells used to inflate it until the square vanished.
    MotionDetectorCpu detector(kSize, params());
    for (int f = 0; f < 12; ++f) {
        (void)detector.detect(frameWith(f, {}));
    }
    std::vector<MotionBox> boxes;
    for (int f = 12; f < 112; ++f) {
        boxes = detector.detect(frameWith(f, {{20 + (f - 12) / 2, 30, 48, 220}}));
    }
    ASSERT_EQ(boxes.size(), 1u);
    EXPECT_TRUE(contains(boxes[0], 20 + 50 + 24, 54)); // Centre of the square at the last frame.
}

TEST(MotionCpu, AbsorbsAGhostLeftByAnObjectSeenDuringWarmup) {
    MotionParams p = params();
    p.absorbAfterFrames = 30;
    MotionDetectorCpu detector(kSize, p);
    const std::vector<Square> parked = {{60, 40, 24, 230}};
    for (int f = 0; f < 12; ++f) {
        (void)detector.detect(frameWith(f, parked)); // The model learns the square as background.
    }
    // The square leaves: the bare background now differs from the model, a "ghost".
    EXPECT_EQ(detector.detect(frameWith(12, {})).size(), 1u);
    std::vector<MotionBox> boxes;
    for (int f = 13; f < 13 + 35; ++f) {
        boxes = detector.detect(frameWith(f, {}));
    }
    EXPECT_TRUE(boxes.empty()); // After absorbAfterFrames the ghost became background again.
}
