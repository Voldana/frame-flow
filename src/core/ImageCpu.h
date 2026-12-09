#pragma once

// CPU reference implementations of every GPU image operation. They are written for clarity, not
// speed: the GPU kernels are tested against them, and the benchmark compares against them.

#include "core/Image.h"
#include "core/PixelMath.h"

#include <vector>

namespace ff {

inline constexpr int kMaxBlurRadius = 16;

/// Normalized Gaussian weights, radius ceil(3 sigma) clamped to kMaxBlurRadius. Throws if sigma <= 0.
[[nodiscard]] std::vector<float> gaussianKernel(float sigma);

/// BT.709 limited range. Chroma is taken from the 2x2 block a pixel belongs to (no interpolation).
[[nodiscard]] ImageRgba nv12ToRgba(const ImageNv12& image);
/// BT.709 limited range. Each chroma sample is the average of its 2x2 block. Needs even sizes.
[[nodiscard]] ImageNv12 rgbaToNv12(const ImageRgba& image);

[[nodiscard]] ImageRgba resizeBilinear(const ImageRgba& image, Size size);
/// Separable Gaussian with clamp-to-edge borders; the intermediate result is rounded to 8 bits.
[[nodiscard]] ImageRgba gaussianBlur(const ImageRgba& image, float sigma);
/// Unsharp mask: out = in + amount * (in - blur(in)).
[[nodiscard]] ImageRgba unsharpMask(const ImageRgba& image, float sigma, float amount);

/// Synthetic test frame (see testPatternPixel and motionScenePixel in PixelMath.h).
[[nodiscard]] ImageRgba testPattern(Size size, int frame, Scene scene = Scene::Pattern);

/// Peak signal-to-noise ratio of the luma planes, in dB (infinity for identical images).
[[nodiscard]] double lumaPsnr(const ImageNv12& a, const ImageNv12& b);
/// Largest difference of any R, G or B value.
[[nodiscard]] int maxChannelDiff(const ImageRgba& a, const ImageRgba& b);

} // namespace ff
