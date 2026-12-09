#include "gpu/ImageKernels.h"

#include "core/ImageCpu.h"
#include "core/PixelMath.h"

#include <stdexcept>

namespace ff::gpu {
namespace {

const dim3 kBlock(32, 8); // 32 threads along x: each warp reads one contiguous row segment.

dim3 gridFor(Size size, dim3 block = kBlock) {
    return dim3((static_cast<unsigned>(size.width) + block.x - 1) / block.x,
                (static_cast<unsigned>(size.height) + block.y - 1) / block.y);
}

template <typename T> __device__ inline T* row(T* base, std::size_t pitch, int y) {
    return reinterpret_cast<T*>(reinterpret_cast<unsigned char*>(base) + pitch * static_cast<std::size_t>(y));
}
template <typename T> __device__ inline const T* row(const T* base, std::size_t pitch, int y) {
    return reinterpret_cast<const T*>(reinterpret_cast<const unsigned char*>(base) +
                                      pitch * static_cast<std::size_t>(y));
}

__device__ inline uchar4 rgba(std::uint8_t r, std::uint8_t g, std::uint8_t b) {
    return make_uchar4(r, g, b, 255);
}

// ---------------------------------------------------------------------------------------------
// Colour conversion
// ---------------------------------------------------------------------------------------------

__global__ void nv12ToRgbaKernel(Nv12View in, RgbaView out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= in.size.width || y >= in.size.height) {
        return;
    }
    const float luma = row(in.data, in.pitch, y)[x];
    const std::uint8_t* uv = row(in.chroma(), in.pitch, y / 2) + (x / 2) * 2;
    const Rgb c = yuv709ToRgb(luma, uv[0], uv[1]);
    row(out.data, out.pitch, y)[x] = rgba(toByte(c.r), toByte(c.g), toByte(c.b));
}

/// One thread per 2x2 block: four luma samples and one averaged chroma pair.
__global__ void rgbaToNv12Kernel(RgbaView in, Nv12View out) {
    const int bx = blockIdx.x * blockDim.x + threadIdx.x;
    const int by = blockIdx.y * blockDim.y + threadIdx.y;
    if (bx >= in.size.width / 2 || by >= in.size.height / 2) {
        return;
    }
    float u = 0.0f;
    float v = 0.0f;
    for (int dy = 0; dy < 2; ++dy) {
        const int y = 2 * by + dy;
        const uchar4* src = row(in.data, in.pitch, y);
        std::uint8_t* dst = row(out.data, out.pitch, y);
        for (int dx = 0; dx < 2; ++dx) {
            const int x = 2 * bx + dx;
            const uchar4 p = src[x];
            const Yuv yuv = rgbToYuv709(p.x, p.y, p.z);
            dst[x] = toByte(yuv.y);
            u += yuv.u;
            v += yuv.v;
        }
    }
    std::uint8_t* uv = row(out.chroma(), out.pitch, by) + bx * 2;
    uv[0] = toByte(0.25f * u);
    uv[1] = toByte(0.25f * v);
}

// ---------------------------------------------------------------------------------------------
// Resampling and filtering
// ---------------------------------------------------------------------------------------------

__global__ void resizeKernel(RgbaView in, RgbaView out, float scaleX, float scaleY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= out.size.width || y >= out.size.height) {
        return;
    }
    // Same arithmetic as the CPU reference (not the texture unit, whose 8-bit weights differ).
    const float sx = sourceCoordinate(x, scaleX, in.size.width);
    const float sy = sourceCoordinate(y, scaleY, in.size.height);
    const int x0 = static_cast<int>(sx);
    const int y0 = static_cast<int>(sy);
    const int x1 = min(x0 + 1, in.size.width - 1);
    const int y1 = min(y0 + 1, in.size.height - 1);
    const float fx = sx - static_cast<float>(x0);
    const float fy = sy - static_cast<float>(y0);
    const uchar4 a = row(in.data, in.pitch, y0)[x0];
    const uchar4 b = row(in.data, in.pitch, y0)[x1];
    const uchar4 c = row(in.data, in.pitch, y1)[x0];
    const uchar4 d = row(in.data, in.pitch, y1)[x1];
    const auto mix = [&](float pa, float pb, float pc, float pd) {
        const float top = pa * (1.0f - fx) + pb * fx;
        const float bottom = pc * (1.0f - fx) + pd * fx;
        return toByte(top * (1.0f - fy) + bottom * fy);
    };
    row(out.data, out.pitch, y)[x] = rgba(mix(a.x, b.x, c.x, d.x), mix(a.y, b.y, c.y, d.y), mix(a.z, b.z, c.z, d.z));
}

/// Gaussian weights passed by value: every launch carries its own copy, so concurrent pipelines with
/// different sigmas on different streams cannot overwrite each other (unlike __constant__ memory).
struct BlurWeights {
    float w[2 * kMaxBlurRadius + 1];
    int radius;
};

template <bool Horizontal> __global__ void blurKernel(RgbaView in, RgbaView out, BlurWeights weights) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= in.size.width || y >= in.size.height) {
        return;
    }
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    for (int k = -weights.radius; k <= weights.radius; ++k) {
        const int sx = Horizontal ? min(max(x + k, 0), in.size.width - 1) : x;
        const int sy = Horizontal ? y : min(max(y + k, 0), in.size.height - 1);
        const uchar4 p = row(in.data, in.pitch, sy)[sx];
        const float w = weights.w[k + weights.radius];
        r += w * p.x;
        g += w * p.y;
        b += w * p.z;
    }
    row(out.data, out.pitch, y)[x] = rgba(toByte(r), toByte(g), toByte(b));
}

__global__ void unsharpKernel(RgbaView in, RgbaView blurred, RgbaView out, float amount) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= in.size.width || y >= in.size.height) {
        return;
    }
    const uchar4 p = row(in.data, in.pitch, y)[x];
    const uchar4 s = row(blurred.data, blurred.pitch, y)[x];
    const auto sharpen = [&](float original, float soft) { return toByte(original + amount * (original - soft)); };
    row(out.data, out.pitch, y)[x] = rgba(sharpen(p.x, s.x), sharpen(p.y, s.y), sharpen(p.z, s.z));
}

__global__ void testPatternKernel(RgbaView out, int frame, Scene scene) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= out.size.width || y >= out.size.height) {
        return;
    }
    std::uint8_t r = 0;
    std::uint8_t g = 0;
    std::uint8_t b = 0;
    scenePixel(scene, x, y, out.size.width, out.size.height, frame, r, g, b);
    row(out.data, out.pitch, y)[x] = rgba(r, g, b);
}

void requireSame(Size a, Size b, const char* what) {
    if (!(a == b)) {
        throw std::invalid_argument(std::string(what) + ": size mismatch");
    }
}

void checkLaunch() {
    FF_CUDA_CHECK(cudaGetLastError());
}

} // namespace

void nv12ToRgba(Nv12View in, RgbaView out, cudaStream_t stream) {
    requireSame(in.size, out.size, "nv12ToRgba");
    nv12ToRgbaKernel<<<gridFor(in.size), kBlock, 0, stream>>>(in, out);
    checkLaunch();
}

void rgbaToNv12(RgbaView in, Nv12View out, cudaStream_t stream) {
    requireSame(in.size, out.size, "rgbaToNv12");
    if (!in.size.even()) {
        throw std::invalid_argument("rgbaToNv12: size must be even");
    }
    rgbaToNv12Kernel<<<gridFor({in.size.width / 2, in.size.height / 2}), kBlock, 0, stream>>>(in, out);
    checkLaunch();
}

void resizeBilinear(RgbaView in, RgbaView out, cudaStream_t stream) {
    const float scaleX = static_cast<float>(in.size.width) / static_cast<float>(out.size.width);
    const float scaleY = static_cast<float>(in.size.height) / static_cast<float>(out.size.height);
    resizeKernel<<<gridFor(out.size), kBlock, 0, stream>>>(in, out, scaleX, scaleY);
    checkLaunch();
}

void gaussianBlur(RgbaView in, RgbaView temp, RgbaView out, float sigma, cudaStream_t stream) {
    requireSame(in.size, temp.size, "gaussianBlur");
    requireSame(in.size, out.size, "gaussianBlur");
    const auto kernel = gaussianKernel(sigma); // Same weights as the CPU reference.
    BlurWeights weights{};
    weights.radius = static_cast<int>(kernel.size() / 2);
    for (std::size_t i = 0; i < kernel.size(); ++i) {
        weights.w[i] = kernel[i];
    }
    blurKernel<true><<<gridFor(in.size), kBlock, 0, stream>>>(in, temp, weights);
    checkLaunch();
    blurKernel<false><<<gridFor(in.size), kBlock, 0, stream>>>(temp, out, weights);
    checkLaunch();
}

void unsharpMask(RgbaView in, RgbaView blurred, RgbaView out, float amount, cudaStream_t stream) {
    requireSame(in.size, blurred.size, "unsharpMask");
    requireSame(in.size, out.size, "unsharpMask");
    unsharpKernel<<<gridFor(in.size), kBlock, 0, stream>>>(in, blurred, out, amount);
    checkLaunch();
}

void drawTestPattern(RgbaView out, int frame, cudaStream_t stream, Scene scene) {
    testPatternKernel<<<gridFor(out.size), kBlock, 0, stream>>>(out, frame, scene);
    checkLaunch();
}

} // namespace ff::gpu
