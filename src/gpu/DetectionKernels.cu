#include "gpu/DetectionKernels.h"

#include "core/DetectionMath.h"

namespace ff::gpu {
namespace {

const dim3 kBlock(32, 8);

dim3 gridFor(int width, int height) {
    return dim3((static_cast<unsigned>(width) + kBlock.x - 1) / kBlock.x,
                (static_cast<unsigned>(height) + kBlock.y - 1) / kBlock.y);
}

__global__ void letterboxKernel(Nv12View frame, float* tensor, int inputSize, float scale) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= inputSize || y >= inputSize) {
        return;
    }
    float b = 0.0f;
    float g = 0.0f;
    float r = 0.0f;
    letterboxPixel(frame.data, frame.chroma(), frame.pitch, frame.size.width, frame.size.height, scale, x, y, b, g, r);
    const std::size_t plane = static_cast<std::size_t>(inputSize) * static_cast<std::size_t>(inputSize);
    const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(inputSize) + static_cast<std::size_t>(x);
    tensor[i] = b; // Planar: all blue values, then all green, then all red (coalesced writes per plane).
    tensor[plane + i] = g;
    tensor[2 * plane + i] = r;
}

__global__ void decodeKernel(const float* output, int anchors, int inputSize, int classes, float scale,
                             float scoreThreshold, Detection* candidates, int* count, int maxCandidates) {
    const int a = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (a >= anchors) {
        return;
    }
    const float* row = output + static_cast<std::size_t>(a) * static_cast<std::size_t>(5 + classes);
    if (row[4] <= scoreThreshold) {
        return; // Objectness bounds the final score: most anchors stop here without reading their classes.
    }
    int gridX = 0;
    int gridY = 0;
    int stride = 0;
    yoloxAnchor(a, inputSize, gridX, gridY, stride);
    Detection d;
    d.score = yoloxDecodeRow(row, classes, gridX, gridY, stride, scale, d.classId, d.x, d.y, d.width, d.height);
    if (d.score > scoreThreshold) {
        const int slot = atomicAdd(count, 1);
        if (slot < maxCandidates) {
            candidates[slot] = d;
        }
    }
}

__device__ inline uchar4 classColour(int classId) {
    // A fixed, well-spread colour per class (golden-ratio hue steps).
    const float hue = fmodf(static_cast<float>(classId) * 0.618034f, 1.0f) * 6.0f;
    const float x = 1.0f - fabsf(fmodf(hue, 2.0f) - 1.0f);
    float r = 0.0f, g = 0.0f, b = 0.0f;
    const int sector = static_cast<int>(hue);
    if (sector == 0) { r = 1; g = x; }
    else if (sector == 1) { r = x; g = 1; }
    else if (sector == 2) { g = 1; b = x; }
    else if (sector == 3) { g = x; b = 1; }
    else if (sector == 4) { r = x; b = 1; }
    else { r = 1; b = x; }
    return make_uchar4(static_cast<unsigned char>(55 + 200 * r), static_cast<unsigned char>(55 + 200 * g),
                       static_cast<unsigned char>(55 + 200 * b), 255);
}

__global__ void drawDetectionsKernel(RgbaView frame, const Detection* detections, int count, float scaleX,
                                     float scaleY, int thickness) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= frame.size.width || y >= frame.size.height) {
        return;
    }
    for (int k = 0; k < count; ++k) {
        const Detection d = detections[k];
        const int left = static_cast<int>(d.x * scaleX);
        const int top = static_cast<int>(d.y * scaleY);
        const int right = static_cast<int>((d.x + d.width) * scaleX) - 1;
        const int bottom = static_cast<int>((d.y + d.height) * scaleY) - 1;
        const bool inside = x >= left && x <= right && y >= top && y <= bottom;
        const bool border =
            x < left + thickness || x > right - thickness || y < top + thickness || y > bottom - thickness;
        if (inside && border) {
            reinterpret_cast<uchar4*>(reinterpret_cast<unsigned char*>(frame.data) +
                                      frame.pitch * static_cast<std::size_t>(y))[x] = classColour(d.classId);
            return;
        }
    }
}

} // namespace

void letterboxToPlanarBgr(Nv12View frame, float* tensor, int inputSize, float scale, cudaStream_t stream) {
    letterboxKernel<<<gridFor(inputSize, inputSize), kBlock, 0, stream>>>(frame, tensor, inputSize, scale);
    FF_CUDA_CHECK(cudaGetLastError());
}

void decodeYolox(const float* output, int inputSize, int classes, float scale, float scoreThreshold,
                 Detection* candidates, int* count, int maxCandidates, cudaStream_t stream) {
    const int anchors = yoloxAnchorCount(inputSize);
    FF_CUDA_CHECK(cudaMemsetAsync(count, 0, sizeof(int), stream));
    constexpr int kThreads = 256;
    decodeKernel<<<(anchors + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        output, anchors, inputSize, classes, scale, scoreThreshold, candidates, count, maxCandidates);
    FF_CUDA_CHECK(cudaGetLastError());
}

void drawDetections(RgbaView frame, const Detection* detections, int count, Size source, int thickness,
                    cudaStream_t stream) {
    if (count <= 0) {
        return;
    }
    const float scaleX = static_cast<float>(frame.size.width) / static_cast<float>(source.width);
    const float scaleY = static_cast<float>(frame.size.height) / static_cast<float>(source.height);
    drawDetectionsKernel<<<gridFor(frame.size.width, frame.size.height), kBlock, 0, stream>>>(
        frame, detections, count, scaleX, scaleY, thickness);
    FF_CUDA_CHECK(cudaGetLastError());
}

} // namespace ff::gpu
