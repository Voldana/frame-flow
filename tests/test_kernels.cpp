#include "core/ImageCpu.h"
#include "gpu/DeviceImage.h"
#include "gpu/ImageKernels.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>

using namespace ff;

#define REQUIRE_CUDA()                                                                                                 \
    if (!gpu::hasCudaDevice())                                                                                         \
    GTEST_SKIP() << "No CUDA device available"

namespace {

int maxDiff(const ImageNv12& a, const ImageNv12& b) {
    int result = 0;
    for (std::size_t i = 0; i < a.data.size(); ++i) {
        result = std::max(result, std::abs(static_cast<int>(a.data[i]) - static_cast<int>(b.data[i])));
    }
    return result;
}

// Sizes that are not multiples of the 32x8 thread blocks.
constexpr Size kSizes[] = {{66, 38}, {130, 18}, {2, 2}};

} // namespace

// The GPU and CPU run the same formulas (core/PixelMath.h); results may differ by one level where
// the GPU fuses a multiply and an add and a value lands exactly on a rounding boundary.

TEST(Kernels, Nv12ToRgbaMatchesCpu) {
    REQUIRE_CUDA();
    for (const Size size : kSizes) {
        const ImageNv12 input = rgbaToNv12(testPattern(size, 2));
        gpu::DeviceNv12 in(size);
        gpu::DeviceRgba out(size);
        in.upload(input);
        gpu::nv12ToRgba(in.view(), out.view(), nullptr);
        EXPECT_LE(maxChannelDiff(nv12ToRgba(input), out.download()), 1) << size.width << "x" << size.height;
    }
}

TEST(Kernels, RgbaToNv12MatchesCpu) {
    REQUIRE_CUDA();
    for (const Size size : kSizes) {
        const ImageRgba input = testPattern(size, 5);
        gpu::DeviceRgba in(size);
        gpu::DeviceNv12 out(size);
        in.upload(input);
        gpu::rgbaToNv12(in.view(), out.view(), nullptr);
        EXPECT_LE(maxDiff(rgbaToNv12(input), out.download()), 1) << size.width << "x" << size.height;
    }
}

TEST(Kernels, ResizeMatchesCpuWhenShrinkingAndGrowing) {
    REQUIRE_CUDA();
    const ImageRgba input = testPattern({97, 61}, 1);
    gpu::DeviceRgba in(input.size);
    in.upload(input);
    for (const Size target : {Size{40, 26}, Size{150, 90}, Size{97, 61}}) {
        gpu::DeviceRgba out(target);
        gpu::resizeBilinear(in.view(), out.view(), nullptr);
        EXPECT_LE(maxChannelDiff(resizeBilinear(input, target), out.download()), 1)
            << target.width << "x" << target.height;
    }
}

TEST(Kernels, BlurAndUnsharpMatchCpu) {
    REQUIRE_CUDA();
    const ImageRgba input = testPattern({70, 45}, 9);
    gpu::DeviceRgba in(input.size);
    gpu::DeviceRgba temp(input.size);
    gpu::DeviceRgba blurred(input.size);
    gpu::DeviceRgba out(input.size);
    in.upload(input);
    for (const float sigma : {0.7f, 2.0f, 6.0f}) { // 6.0 hits the radius limit.
        gpu::gaussianBlur(in.view(), temp.view(), blurred.view(), sigma, nullptr);
        EXPECT_LE(maxChannelDiff(gaussianBlur(input, sigma), blurred.download()), 1) << "sigma " << sigma;
    }
    gpu::gaussianBlur(in.view(), temp.view(), blurred.view(), 1.0f, nullptr);
    gpu::unsharpMask(in.view(), blurred.view(), out.view(), 0.8f, nullptr);
    EXPECT_LE(maxChannelDiff(unsharpMask(input, 1.0f, 0.8f), out.download()), 2); // Two rounded steps.
}

TEST(Kernels, TestPatternMatchesCpu) {
    REQUIRE_CUDA();
    const Size size{160, 90};
    gpu::DeviceRgba out(size);
    gpu::drawTestPattern(out.view(), 42, nullptr);
    // sinf/cosf differ in the last bits between host and device: allow a couple of levels.
    EXPECT_LE(maxChannelDiff(testPattern(size, 42), out.download()), 2);
}

TEST(Kernels, RejectMismatchedSizes) {
    REQUIRE_CUDA();
    gpu::DeviceNv12 nv12(Size{16, 16});
    gpu::DeviceRgba rgba(Size{16, 8});
    EXPECT_THROW(gpu::nv12ToRgba(nv12.view(), rgba.view(), nullptr), std::invalid_argument);
}
