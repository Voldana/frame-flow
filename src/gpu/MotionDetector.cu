// Compiled with --fmad=false (see CMakeLists.txt): the background update must round exactly like the
// CPU reference, otherwise a cell sitting right at the threshold could be classified differently.

#include "gpu/MotionDetector.h"

#include <algorithm>
#include <climits>
#include <stdexcept>

namespace ff::gpu {
namespace {

const dim3 kBlock(32, 8);

dim3 gridFor(Size size) {
    return dim3((static_cast<unsigned>(size.width) + kBlock.x - 1) / kBlock.x,
                (static_cast<unsigned>(size.height) + kBlock.y - 1) / kBlock.y);
}

__device__ inline bool cellIndex(Size grid, int& x, int& y, int& i) {
    x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    i = y * grid.width + x;
    return x < grid.width && y < grid.height;
}

// 1. Background model -------------------------------------------------------------------------

__global__ void updateModelKernel(Nv12View frame, Size grid, MotionParams params, float* mean, float* variance,
                                  int* foregroundFrames, std::uint8_t* raw, bool initialise, bool warmup) {
    int x, y, i;
    if (!cellIndex(grid, x, y, i)) {
        return;
    }
    const int cell = params.cell;
    int sum = 0; // Exact integer sum, as on the CPU.
    for (int py = y * cell; py < (y + 1) * cell; ++py) {
        const std::uint8_t* row = frame.data + frame.pitch * static_cast<std::size_t>(py);
        for (int px = x * cell; px < (x + 1) * cell; ++px) {
            sum += row[px];
        }
    }
    const float value = static_cast<float>(sum) / static_cast<float>(cell * cell);
    float m = initialise ? value : mean[i];
    float v = initialise ? params.initialVariance : variance[i];
    int count = initialise ? 0 : foregroundFrames[i];
    raw[i] = updateBackground(value, m, v, count, params, warmup) ? 1 : 0;
    mean[i] = m;
    variance[i] = v;
    foregroundFrames[i] = count;
}

// 2-3. Opening --------------------------------------------------------------------------------

template <bool Erode> __global__ void morphologyKernel(const std::uint8_t* in, std::uint8_t* out, Size grid) {
    int x, y, i;
    if (!cellIndex(grid, x, y, i)) {
        return;
    }
    bool all = true;
    bool any = false;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int nx = x + dx;
            const int ny = y + dy;
            const bool set = nx >= 0 && ny >= 0 && nx < grid.width && ny < grid.height && in[ny * grid.width + nx] != 0;
            all = all && set;
            any = any || set;
        }
    }
    out[i] = (Erode ? all : any) ? 1 : 0;
}

// 4. Union-find labelling ---------------------------------------------------------------------

__global__ void initLabelsKernel(const std::uint8_t* mask, Size grid, int* labels, int4* extents, int* areas) {
    int x, y, i;
    if (!cellIndex(grid, x, y, i)) {
        return;
    }
    labels[i] = mask[i] != 0 ? i : -1;
    extents[i] = make_int4(INT_MAX, INT_MAX, -1, -1);
    areas[i] = 0;
}

/// Follows parent links to the root. Labels only ever decrease (atomicMin), so there are no cycles.
/// `volatile`: other threads change labels while we read them.
__device__ inline int findRoot(volatile int* labels, int x) {
    int parent = labels[x];
    while (parent != x) {
        x = parent;
        parent = labels[x];
    }
    return x;
}

/// Links the trees of a and b by pointing the larger root at the smaller one. If another thread
/// changed that root in the meantime, atomicMin returns its new parent and we retry from there.
__device__ inline void unite(int* labels, int a, int b) {
    bool done = false;
    while (!done) {
        a = findRoot(labels, a);
        b = findRoot(labels, b);
        if (a < b) {
            const int old = atomicMin(&labels[b], a);
            done = old == b;
            b = old;
        } else if (b < a) {
            const int old = atomicMin(&labels[a], b);
            done = old == a;
            a = old;
        } else {
            done = true;
        }
    }
}

__global__ void mergeKernel(const std::uint8_t* mask, Size grid, int* labels) {
    int x, y, i;
    if (!cellIndex(grid, x, y, i) || mask[i] == 0) {
        return;
    }
    // Left, up-left, up and up-right: together with every other cell's checks, all 8 neighbours.
    const int dxs[4] = {-1, -1, 0, 1};
    const int dys[4] = {0, -1, -1, -1};
    for (int k = 0; k < 4; ++k) {
        const int nx = x + dxs[k];
        const int ny = y + dys[k];
        if (nx >= 0 && ny >= 0 && nx < grid.width && mask[ny * grid.width + nx] != 0) {
            unite(labels, i, ny * grid.width + nx);
        }
    }
}

// 5. Box extents per component ----------------------------------------------------------------

__global__ void extentsKernel(const std::uint8_t* mask, Size grid, int* labels, int4* extents, int* areas) {
    int x, y, i;
    if (!cellIndex(grid, x, y, i) || mask[i] == 0) {
        return;
    }
    const int root = findRoot(labels, i);
    labels[i] = root; // Path compression: later reads are one step.
    atomicMin(&extents[root].x, x);
    atomicMin(&extents[root].y, y);
    atomicMax(&extents[root].z, x);
    atomicMax(&extents[root].w, y);
    atomicAdd(&areas[root], 1);
}

// 6. Compact large components into the box list ------------------------------------------------

__global__ void emitKernel(Size grid, MotionParams params, const int* labels, const int4* extents, const int* areas,
                           MotionBox* boxes, int* count) {
    int x, y, i;
    if (!cellIndex(grid, x, y, i) || labels[i] != i || areas[i] < params.minAreaCells) {
        return;
    }
    const int slot = atomicAdd(count, 1);
    if (slot < params.maxBoxes) {
        const int4 e = extents[i];
        const int cell = params.cell;
        boxes[slot] = MotionBox{e.x * cell, e.y * cell, (e.z - e.x + 1) * cell, (e.w - e.y + 1) * cell, areas[i]};
    }
}

// Overlay ---------------------------------------------------------------------------------------

__global__ void drawBoxesKernel(RgbaView frame, const MotionBox* boxes, const int* count, int maxBoxes, float scaleX,
                                float scaleY, int thickness, uchar4 colour) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= frame.size.width || y >= frame.size.height) {
        return;
    }
    const int n = min(*count, maxBoxes);
    for (int k = 0; k < n; ++k) {
        const MotionBox b = boxes[k];
        const int left = static_cast<int>(static_cast<float>(b.x) * scaleX);
        const int top = static_cast<int>(static_cast<float>(b.y) * scaleY);
        const int right = static_cast<int>(static_cast<float>(b.x + b.width) * scaleX) - 1;
        const int bottom = static_cast<int>(static_cast<float>(b.y + b.height) * scaleY) - 1;
        const bool inside = x >= left && x <= right && y >= top && y <= bottom;
        const bool border =
            x < left + thickness || x > right - thickness || y < top + thickness || y > bottom - thickness;
        if (inside && border) {
            reinterpret_cast<uchar4*>(reinterpret_cast<unsigned char*>(frame.data) +
                                      frame.pitch * static_cast<std::size_t>(y))[x] = colour;
            return;
        }
    }
}

void checkLaunch() {
    FF_CUDA_CHECK(cudaGetLastError());
}

} // namespace

MotionDetector::MotionDetector(Size frame, const MotionParams& params)
    : params_(params), frame_(frame),
      grid_{frame.width / std::max(params.cell, 1), frame.height / std::max(params.cell, 1)} {
    if (params.cell < 1 || !grid_.valid() || params.maxBoxes < 1) {
        throw std::invalid_argument("MotionDetector: the frame must be at least one cell, maxBoxes at least 1");
    }
    const std::size_t cells = grid_.pixels();
    mean_ = DeviceBuffer<float>(cells);
    variance_ = DeviceBuffer<float>(cells);
    foregroundFrames_ = DeviceBuffer<int>(cells);
    raw_ = DeviceBuffer<std::uint8_t>(cells);
    eroded_ = DeviceBuffer<std::uint8_t>(cells);
    mask_ = DeviceBuffer<std::uint8_t>(cells);
    labels_ = DeviceBuffer<int>(cells);
    extents_ = DeviceBuffer<int4>(cells);
    areas_ = DeviceBuffer<int>(cells);
    boxes_ = DeviceBuffer<MotionBox>(static_cast<std::size_t>(params.maxBoxes));
    boxCount_ = DeviceBuffer<int>(1);
    FF_CUDA_CHECK(cudaMemset(boxCount_.get(), 0, sizeof(int)));
}

void MotionDetector::detect(Nv12View frame, cudaStream_t stream) {
    if (!(frame.size == frame_)) {
        throw std::invalid_argument("MotionDetector: frame size does not match");
    }
    const dim3 grid = gridFor(grid_);
    updateModelKernel<<<grid, kBlock, 0, stream>>>(frame, grid_, params_, mean_.get(), variance_.get(),
                                                   foregroundFrames_.get(), raw_.get(), frames_ == 0,
                                                   frames_ < params_.warmupFrames);
    checkLaunch();
    ++frames_;
    morphologyKernel<true><<<grid, kBlock, 0, stream>>>(raw_.get(), eroded_.get(), grid_);
    checkLaunch();
    morphologyKernel<false><<<grid, kBlock, 0, stream>>>(eroded_.get(), mask_.get(), grid_);
    checkLaunch();
    initLabelsKernel<<<grid, kBlock, 0, stream>>>(mask_.get(), grid_, labels_.get(), extents_.get(), areas_.get());
    checkLaunch();
    mergeKernel<<<grid, kBlock, 0, stream>>>(mask_.get(), grid_, labels_.get());
    checkLaunch();
    extentsKernel<<<grid, kBlock, 0, stream>>>(mask_.get(), grid_, labels_.get(), extents_.get(), areas_.get());
    checkLaunch();
    FF_CUDA_CHECK(cudaMemsetAsync(boxCount_.get(), 0, sizeof(int), stream));
    emitKernel<<<grid, kBlock, 0, stream>>>(grid_, params_, labels_.get(), extents_.get(), areas_.get(), boxes_.get(),
                                            boxCount_.get());
    checkLaunch();
}

std::vector<MotionBox> MotionDetector::boxes(cudaStream_t stream) const {
    int count = 0;
    FF_CUDA_CHECK(cudaMemcpyAsync(&count, boxCount_.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));
    FF_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<MotionBox> result(static_cast<std::size_t>(std::min(count, params_.maxBoxes)));
    if (!result.empty()) {
        FF_CUDA_CHECK(cudaMemcpyAsync(result.data(), boxes_.get(), result.size() * sizeof(MotionBox),
                                      cudaMemcpyDeviceToHost, stream));
        FF_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    sortBoxes(result);
    return result;
}

void drawBoxes(RgbaView frame, const MotionBox* boxes, const int* count, int maxBoxes, Size source, int thickness,
               uchar4 colour, cudaStream_t stream) {
    const float scaleX = static_cast<float>(frame.size.width) / static_cast<float>(source.width);
    const float scaleY = static_cast<float>(frame.size.height) / static_cast<float>(source.height);
    drawBoxesKernel<<<gridFor(frame.size), kBlock, 0, stream>>>(frame, boxes, count, maxBoxes, scaleX, scaleY,
                                                                thickness, colour);
    checkLaunch();
}

} // namespace ff::gpu
