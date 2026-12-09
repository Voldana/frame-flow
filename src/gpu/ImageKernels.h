#pragma once

#include "core/PixelMath.h"
#include "gpu/DeviceImage.h"

#include <cuda_runtime.h>

namespace ff::gpu {

// Every function enqueues work on `stream` and returns immediately. Each one has a CPU reference
// in core/ImageCpu.h that it is tested against.

/// BT.709 limited range; chroma taken from the pixel's 2x2 block.
void nv12ToRgba(Nv12View in, RgbaView out, cudaStream_t stream);
/// BT.709 limited range; each chroma sample averages its 2x2 block.
void rgbaToNv12(RgbaView in, Nv12View out, cudaStream_t stream);
/// Bilinear resampling to out.size.
void resizeBilinear(RgbaView in, RgbaView out, cudaStream_t stream);
/// Separable Gaussian, clamp-to-edge. `temp` holds the horizontal pass and must match in.size.
void gaussianBlur(RgbaView in, RgbaView temp, RgbaView out, float sigma, cudaStream_t stream);
/// out = in + amount * (in - blurred).
void unsharpMask(RgbaView in, RgbaView blurred, RgbaView out, float amount, cudaStream_t stream);
/// Synthetic test frame `frame` (same formula as the CPU testPattern()).
void drawTestPattern(RgbaView out, int frame, cudaStream_t stream, Scene scene = Scene::Pattern);

} // namespace ff::gpu
