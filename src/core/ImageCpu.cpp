#include "core/ImageCpu.h"

#include "core/PixelMath.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace ff {
namespace {

void requireSameSize(Size a, Size b, const char* what) {
    if (!(a == b)) {
        throw std::invalid_argument(std::string(what) + ": images must have the same size");
    }
}

/// One separable blur pass along x (horizontal) or y.
ImageRgba blurPass(const ImageRgba& in, const std::vector<float>& weights, bool horizontal) {
    ImageRgba out(in.size);
    const int radius = static_cast<int>(weights.size() / 2);
    const int w = in.size.width;
    const int h = in.size.height;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float sum[3] = {0.0f, 0.0f, 0.0f};
            for (int k = -radius; k <= radius; ++k) {
                const int sx = horizontal ? std::clamp(x + k, 0, w - 1) : x;
                const int sy = horizontal ? y : std::clamp(y + k, 0, h - 1);
                const std::uint32_t p = in.at(sx, sy);
                const float weight = weights[static_cast<std::size_t>(k + radius)];
                for (int c = 0; c < 3; ++c) {
                    sum[c] += weight * static_cast<float>(channel(p, c));
                }
            }
            out.at(x, y) = packRgba(toByte(sum[0]), toByte(sum[1]), toByte(sum[2]));
        }
    }
    return out;
}

} // namespace

std::vector<float> gaussianKernel(float sigma) {
    if (!(sigma > 0.0f)) {
        throw std::invalid_argument("gaussianKernel: sigma must be positive");
    }
    const int radius = std::clamp(static_cast<int>(std::ceil(3.0f * sigma)), 1, kMaxBlurRadius);
    std::vector<float> weights(static_cast<std::size_t>(2 * radius + 1));
    float total = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        const float w = std::exp(-static_cast<float>(i * i) / (2.0f * sigma * sigma));
        weights[static_cast<std::size_t>(i + radius)] = w;
        total += w;
    }
    for (float& w : weights) {
        w /= total;
    }
    return weights;
}

ImageRgba nv12ToRgba(const ImageNv12& image) {
    ImageRgba out(image.size);
    const int w = image.size.width;
    const auto luma = image.luma();
    const auto chroma = image.chroma();
    for (int y = 0; y < image.size.height; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t uv =
                static_cast<std::size_t>(y / 2) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x / 2) * 2;
            const Rgb rgb = yuv709ToRgb(static_cast<float>(luma[static_cast<std::size_t>(y) * w + x]),
                                        static_cast<float>(chroma[uv]), static_cast<float>(chroma[uv + 1]));
            out.at(x, y) = packRgba(toByte(rgb.r), toByte(rgb.g), toByte(rgb.b));
        }
    }
    return out;
}

ImageNv12 rgbaToNv12(const ImageRgba& image) {
    ImageNv12 out(image.size); // Throws for odd sizes.
    const int w = image.size.width;
    auto luma = out.luma();
    auto chroma = out.chroma();
    for (int by = 0; by < image.size.height / 2; ++by) {
        for (int bx = 0; bx < w / 2; ++bx) {
            float u = 0.0f;
            float v = 0.0f;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const int x = 2 * bx + dx;
                    const int y = 2 * by + dy;
                    const std::uint32_t p = image.at(x, y);
                    const Yuv yuv = rgbToYuv709(channel(p, 0), channel(p, 1), channel(p, 2));
                    luma[static_cast<std::size_t>(y) * w + x] = toByte(yuv.y);
                    u += yuv.u;
                    v += yuv.v;
                }
            }
            const std::size_t uv =
                static_cast<std::size_t>(by) * static_cast<std::size_t>(w) + static_cast<std::size_t>(bx) * 2;
            chroma[uv] = toByte(0.25f * u);
            chroma[uv + 1] = toByte(0.25f * v);
        }
    }
    return out;
}

ImageRgba resizeBilinear(const ImageRgba& image, Size size) {
    ImageRgba out(size);
    const float scaleX = static_cast<float>(image.size.width) / static_cast<float>(size.width);
    const float scaleY = static_cast<float>(image.size.height) / static_cast<float>(size.height);
    for (int y = 0; y < size.height; ++y) {
        const float sy = sourceCoordinate(y, scaleY, image.size.height);
        const int y0 = static_cast<int>(sy);
        const int y1 = std::min(y0 + 1, image.size.height - 1);
        const float fy = sy - static_cast<float>(y0);
        for (int x = 0; x < size.width; ++x) {
            const float sx = sourceCoordinate(x, scaleX, image.size.width);
            const int x0 = static_cast<int>(sx);
            const int x1 = std::min(x0 + 1, image.size.width - 1);
            const float fx = sx - static_cast<float>(x0);
            std::uint8_t result[3];
            for (int c = 0; c < 3; ++c) {
                const float top = static_cast<float>(channel(image.at(x0, y0), c)) * (1.0f - fx) +
                                  static_cast<float>(channel(image.at(x1, y0), c)) * fx;
                const float bottom = static_cast<float>(channel(image.at(x0, y1), c)) * (1.0f - fx) +
                                     static_cast<float>(channel(image.at(x1, y1), c)) * fx;
                result[c] = toByte(top * (1.0f - fy) + bottom * fy);
            }
            out.at(x, y) = packRgba(result[0], result[1], result[2]);
        }
    }
    return out;
}

ImageRgba gaussianBlur(const ImageRgba& image, float sigma) {
    const auto weights = gaussianKernel(sigma);
    return blurPass(blurPass(image, weights, true), weights, false);
}

ImageRgba unsharpMask(const ImageRgba& image, float sigma, float amount) {
    const ImageRgba blurred = gaussianBlur(image, sigma);
    ImageRgba out(image.size);
    for (std::size_t i = 0; i < image.pixels.size(); ++i) {
        std::uint8_t result[3];
        for (int c = 0; c < 3; ++c) {
            const float original = static_cast<float>(channel(image.pixels[i], c));
            const float soft = static_cast<float>(channel(blurred.pixels[i], c));
            result[c] = toByte(original + amount * (original - soft));
        }
        out.pixels[i] = packRgba(result[0], result[1], result[2]);
    }
    return out;
}

ImageRgba testPattern(Size size, int frame, Scene scene) {
    ImageRgba out(size);
    for (int y = 0; y < size.height; ++y) {
        for (int x = 0; x < size.width; ++x) {
            std::uint8_t r = 0;
            std::uint8_t g = 0;
            std::uint8_t b = 0;
            scenePixel(scene, x, y, size.width, size.height, frame, r, g, b);
            out.at(x, y) = packRgba(r, g, b);
        }
    }
    return out;
}

double lumaPsnr(const ImageNv12& a, const ImageNv12& b) {
    requireSameSize(a.size, b.size, "lumaPsnr");
    double squared = 0.0;
    const auto la = a.luma();
    const auto lb = b.luma();
    for (std::size_t i = 0; i < la.size(); ++i) {
        const double d = static_cast<double>(la[i]) - static_cast<double>(lb[i]);
        squared += d * d;
    }
    if (squared == 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    const double mse = squared / static_cast<double>(la.size());
    return 10.0 * std::log10(255.0 * 255.0 / mse);
}

int maxChannelDiff(const ImageRgba& a, const ImageRgba& b) {
    requireSameSize(a.size, b.size, "maxChannelDiff");
    int result = 0;
    for (std::size_t i = 0; i < a.pixels.size(); ++i) {
        for (int c = 0; c < 3; ++c) {
            result = std::max(result, std::abs(static_cast<int>(channel(a.pixels[i], c)) -
                                               static_cast<int>(channel(b.pixels[i], c))));
        }
    }
    return result;
}

} // namespace ff
