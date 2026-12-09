#pragma once

// Pixel math shared by the CPU reference code and the CUDA kernels, so both compute the same thing.

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define FF_HD __host__ __device__
#else
#define FF_HD
#endif

namespace ff {

/// Rounds to the nearest integer and clamps to [0, 255].
FF_HD inline std::uint8_t toByte(float value) {
    const float clamped = value < 0.0f ? 0.0f : (value > 255.0f ? 255.0f : value);
    return static_cast<std::uint8_t>(clamped + 0.5f);
}

/// BT.709, limited ("video") range, the HD standard: Y in [16, 235], U and V in [16, 240].
/// RGB inputs and outputs are 0-255.
struct Yuv {
    float y, u, v;
};

FF_HD inline Yuv rgbToYuv709(float r, float g, float b) {
    const float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    return {16.0f + luma * (219.0f / 255.0f), 128.0f + (b - luma) * (224.0f / 255.0f / 1.8556f),
            128.0f + (r - luma) * (224.0f / 255.0f / 1.5748f)};
}

struct Rgb {
    float r, g, b;
};

FF_HD inline Rgb yuv709ToRgb(float y, float u, float v) {
    const float luma = (y - 16.0f) * (255.0f / 219.0f);
    const float cb = (u - 128.0f) * (255.0f / 224.0f);
    const float cr = (v - 128.0f) * (255.0f / 224.0f);
    return {luma + 1.5748f * cr, luma - 0.18732f * cb - 0.46812f * cr, luma + 1.8556f * cb};
}

/// Source coordinate for bilinear resampling: pixel centres of the output map onto pixel centres
/// of the input (the convention of most image libraries), clamped to the image.
FF_HD inline float sourceCoordinate(int destination, float scale, int sourceSize) {
    const float s = (static_cast<float>(destination) + 0.5f) * scale - 0.5f;
    const float maximum = static_cast<float>(sourceSize - 1);
    return s < 0.0f ? 0.0f : (s > maximum ? maximum : s);
}

/// Synthetic test video: a scrolling colour gradient, a moving disc, a band of fine stripes (to
/// make blur and sharpening visible) and a sweeping bar. Deterministic for a given frame number.
FF_HD inline void testPatternPixel(int x, int y, int width, int height, int frame, std::uint8_t& r, std::uint8_t& g,
                                   std::uint8_t& b) {
    const float u = static_cast<float>(x) / static_cast<float>(width);
    const float v = static_cast<float>(y) / static_cast<float>(height);
    const float t = static_cast<float>(frame) / 60.0f;

    float fr = 128.0f + 100.0f * sinf(6.2832f * (u + 0.25f * t));
    float fg = 128.0f + 100.0f * sinf(6.2832f * (v + 0.15f * t) + 2.0f);
    float fb = 128.0f + 100.0f * sinf(6.2832f * (u + v - 0.2f * t) + 4.0f);

    // Fine vertical stripes, two pixels wide, in the lower third.
    if (v > 0.66f && v < 0.8f) {
        const float stripe = ((x / 2) % 2 == 0) ? 230.0f : 25.0f;
        fr = fg = fb = stripe;
    }

    // A disc moving on a circle.
    const float cx = 0.5f + 0.3f * cosf(t * 1.3f);
    const float cy = 0.4f + 0.2f * sinf(t * 1.3f);
    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    const float dx = (u - cx) * aspect;
    const float dy = v - cy;
    if (dx * dx + dy * dy < 0.012f) {
        fr = 250.0f;
        fg = 210.0f;
        fb = 40.0f;
    }

    // A bar sweeping left to right.
    const float bar = fmodf(t * 0.4f, 1.2f) - 0.1f;
    if (fabsf(u - bar) < 0.01f) {
        fr = fg = fb = 255.0f;
    }

    r = toByte(fr);
    g = toByte(fg);
    b = toByte(fb);
}

/// Synthetic surveillance-style scene for motion detection: a fixed textured background with a little
/// per-frame sensor noise, and three objects moving at different speeds (a disc crossing left to right,
/// a box moving diagonally and bouncing, and a small square that appears from frame 120 on).
FF_HD inline void motionScenePixel(int x, int y, int width, int height, int frame, std::uint8_t& r, std::uint8_t& g,
                                   std::uint8_t& b) {
    const float u = static_cast<float>(x) / static_cast<float>(width);
    const float v = static_cast<float>(y) / static_cast<float>(height);

    // Static background: soft gradient plus floor tiles.
    const bool tile = ((static_cast<int>(u * 16.0f) + static_cast<int>(v * 9.0f)) & 1) != 0;
    float fr = 70.0f + 60.0f * v + (tile ? 12.0f : 0.0f);
    float fg = 80.0f + 40.0f * u + (tile ? 12.0f : 0.0f);
    float fb = 90.0f + 30.0f * (1.0f - v) + (tile ? 12.0f : 0.0f);

    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    const float f = static_cast<float>(frame);

    // Disc crossing left to right, wrapping around.
    const float discX = fmodf(0.002f * f, 1.3f) - 0.15f;
    const float dx = (u - discX) * aspect;
    const float dy = v - 0.35f;
    if (dx * dx + dy * dy < 0.008f) {
        // Orange, clearly brighter than the background: motion detection looks at luma only, so an object
        // with the background's brightness would be invisible to it, whatever its colour.
        fr = 250.0f;
        fg = 140.0f;
        fb = 40.0f;
    }

    // Box bouncing diagonally (triangle waves).
    const float tx = fmodf(0.0035f * f, 2.0f);
    const float ty = fmodf(0.0027f * f + 0.6f, 2.0f);
    const float boxX = 0.1f + 0.7f * (tx < 1.0f ? tx : 2.0f - tx);
    const float boxY = 0.5f + 0.35f * (ty < 1.0f ? ty : 2.0f - ty) - 0.1f;
    if (u > boxX && u < boxX + 0.08f && v > boxY && v < boxY + 0.12f) {
        fr = 40.0f;
        fg = 200.0f;
        fb = 90.0f;
    }

    // Small square appearing at frame 120, drifting up.
    if (frame >= 120) {
        const float sy = 0.9f - 0.0015f * (f - 120.0f);
        if (u > 0.82f && u < 0.85f && v > sy && v < sy + 0.05f) {
            fr = fg = fb = 240.0f;
        }
    }

    // Deterministic sensor noise of +-3 levels, different every frame.
    const unsigned hash = (static_cast<unsigned>(x) * 73856093u) ^ (static_cast<unsigned>(y) * 19349663u) ^
                          (static_cast<unsigned>(frame) * 83492791u);
    const float noise = static_cast<float>((hash >> 7) % 7u) - 3.0f;

    r = toByte(fr + noise);
    g = toByte(fg + noise);
    b = toByte(fb + noise);
}

enum class Scene { Pattern, Motion };

FF_HD inline void scenePixel(Scene scene, int x, int y, int width, int height, int frame, std::uint8_t& r,
                             std::uint8_t& g, std::uint8_t& b) {
    if (scene == Scene::Motion) {
        motionScenePixel(x, y, width, height, frame, r, g, b);
    } else {
        testPatternPixel(x, y, width, height, frame, r, g, b);
    }
}

} // namespace ff
