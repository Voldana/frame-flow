#pragma once

#include "core/Detection.h"
#include "gpu/DeviceImage.h"

#include <cuda_runtime.h>

namespace ff::gpu {

/// NV12 frame -> planar BGR float tensor [3, inputSize, inputSize] for YOLOX: bilinear resize by
/// `scale` (see letterboxScale), grey (114) padding right and bottom. One thread per tensor pixel.
void letterboxToPlanarBgr(Nv12View frame, float* tensor, int inputSize, float scale, cudaStream_t stream);

/// Decodes a raw YOLOX output [anchors, 5 + classes] on the GPU, one thread per anchor, and appends the
/// anchors scoring above `scoreThreshold` to `candidates` (atomic counter `count`, which this function
/// resets first). Order is not deterministic; non-maximum suppression on the host sorts them.
void decodeYolox(const float* output, int inputSize, int classes, float scale, float scoreThreshold,
                 Detection* candidates, int* count, int maxCandidates, cudaStream_t stream);

/// Draws detection boxes onto an RGBA frame, colour by class. Boxes are in `source` pixels.
void drawDetections(RgbaView frame, const Detection* detections, int count, Size source, int thickness,
                    cudaStream_t stream);

} // namespace ff::gpu
