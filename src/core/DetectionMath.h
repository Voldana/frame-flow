#pragma once

// YOLOX pre- and post-processing math shared by the CPU reference and the CUDA kernels.

#include "core/PixelMath.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ff {

inline constexpr float kLetterboxPad = 114.0f;

/// RGB (0-255 floats) of an NV12 pixel, chroma from its 2x2 block.
FF_HD inline Rgb nv12Pixel(const std::uint8_t* luma, const std::uint8_t* chroma, std::size_t pitch, int x, int y) {
    const std::uint8_t* uv = chroma + pitch * static_cast<std::size_t>(y / 2) + static_cast<std::size_t>(x / 2) * 2;
    return yuv709ToRgb(luma[pitch * static_cast<std::size_t>(y) + static_cast<std::size_t>(x)], uv[0], uv[1]);
}

/// One letterboxed model-input pixel (x, y) as B, G, R: bilinear sample of the frame, or grey padding.
FF_HD inline void letterboxPixel(const std::uint8_t* luma, const std::uint8_t* chroma, std::size_t pitch, int width,
                                 int height, float scale, int x, int y, float& b, float& g, float& r) {
    const int scaledWidth = static_cast<int>(static_cast<float>(width) * scale);
    const int scaledHeight = static_cast<int>(static_cast<float>(height) * scale);
    if (x >= scaledWidth || y >= scaledHeight) {
        b = g = r = kLetterboxPad;
        return;
    }
    const float inverse = 1.0f / scale;
    const float sx = sourceCoordinate(x, inverse, width);
    const float sy = sourceCoordinate(y, inverse, height);
    const int x0 = static_cast<int>(sx);
    const int y0 = static_cast<int>(sy);
    const int x1 = x0 + 1 < width ? x0 + 1 : width - 1;
    const int y1 = y0 + 1 < height ? y0 + 1 : height - 1;
    const float fx = sx - static_cast<float>(x0);
    const float fy = sy - static_cast<float>(y0);
    const Rgb p00 = nv12Pixel(luma, chroma, pitch, x0, y0);
    const Rgb p10 = nv12Pixel(luma, chroma, pitch, x1, y0);
    const Rgb p01 = nv12Pixel(luma, chroma, pitch, x0, y1);
    const Rgb p11 = nv12Pixel(luma, chroma, pitch, x1, y1);
    const auto mix = [&](float a, float bb, float c, float d) {
        const float top = a + (bb - a) * fx;
        const float bottom = c + (d - c) * fx;
        const float value = top + (bottom - top) * fy;
        return value < 0.0f ? 0.0f : (value > 255.0f ? 255.0f : value);
    };
    r = mix(p00.r, p10.r, p01.r, p11.r);
    g = mix(p00.g, p10.g, p01.g, p11.g);
    b = mix(p00.b, p10.b, p01.b, p11.b);
}

/// Grid cell and stride of YOLOX anchor `index` for a square input (strides 8, 16, 32, row-major grids).
FF_HD inline void yoloxAnchor(int index, int inputSize, int& gridX, int& gridY, int& stride) {
    const int strides[3] = {8, 16, 32};
    for (int level = 0; level < 3; ++level) {
        const int cells = inputSize / strides[level];
        if (index < cells * cells) {
            gridX = index % cells;
            gridY = index / cells;
            stride = strides[level];
            return;
        }
        index -= cells * cells;
    }
    gridX = gridY = stride = 0;
}

/// Decodes one anchor row (cx, cy, w, h, objectness, class scores...). Returns the best class and its
/// score, and the box in frame pixels (divided by the letterbox scale).
FF_HD inline float yoloxDecodeRow(const float* row, int classes, int gridX, int gridY, int stride, float scale,
                                  int& bestClass, float& x, float& y, float& w, float& h) {
    const float objectness = row[4];
    bestClass = 0;
    float best = row[5];
    for (int c = 1; c < classes; ++c) {
        if (row[5 + c] > best) {
            best = row[5 + c];
            bestClass = c;
        }
    }
    const float cx = (row[0] + static_cast<float>(gridX)) * static_cast<float>(stride);
    const float cy = (row[1] + static_cast<float>(gridY)) * static_cast<float>(stride);
    const float bw = expf(row[2]) * static_cast<float>(stride);
    const float bh = expf(row[3]) * static_cast<float>(stride);
    x = (cx - 0.5f * bw) / scale;
    y = (cy - 0.5f * bh) / scale;
    w = bw / scale;
    h = bh / scale;
    return objectness * best;
}

} // namespace ff
