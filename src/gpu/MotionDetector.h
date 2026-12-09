#pragma once

#include "core/Motion.h"
#include "gpu/DeviceBuffer.h"
#include "gpu/DeviceImage.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace ff::gpu {

/// GPU motion detector: same algorithm as MotionDetectorCpu (core/Motion.h), producing the same
/// mask and boxes. The whole frame is handled by six small kernels:
///   1. per cell: average the luma, update the background model, threshold (one thread per cell)
///   2. erosion and 3. dilation (the 3x3 opening)
///   4. union-find connected-component labelling (Playne and Hawick, 2018): each foreground cell
///      merges with its foreground neighbours using atomicMin on the component roots, so every
///      component ends with its smallest cell index as its label
///   5. per component: bounding box and area with atomicMin / atomicMax / atomicAdd
///   6. compact the components that are large enough into a box list
/// Everything stays on the GPU; the box list can be drawn onto frames without a host round trip.
class MotionDetector {
public:
    MotionDetector(Size frame, const MotionParams& params);

    /// Enqueues detection for the next frame on `stream` and returns immediately.
    void detect(Nv12View frame, cudaStream_t stream);
    /// The boxes of the last detect(), sorted like the CPU version. Waits for `stream`.
    [[nodiscard]] std::vector<MotionBox> boxes(cudaStream_t stream) const;

    /// Device-side results of the last detect(), for drawing without a host round trip.
    [[nodiscard]] const MotionBox* deviceBoxes() const noexcept { return boxes_.get(); }
    [[nodiscard]] const int* deviceBoxCount() const noexcept { return boxCount_.get(); }

    [[nodiscard]] Size grid() const noexcept { return grid_; }
    [[nodiscard]] Size frameSize() const noexcept { return frame_; }
    /// Foreground mask after the opening (synchronous; for tests).
    [[nodiscard]] std::vector<std::uint8_t> mask() const { return mask_.download(); }

private:
    MotionParams params_;
    Size frame_;
    Size grid_;
    long long frames_ = 0;
    DeviceBuffer<float> mean_;
    DeviceBuffer<float> variance_;
    DeviceBuffer<int> foregroundFrames_;
    DeviceBuffer<std::uint8_t> raw_;
    DeviceBuffer<std::uint8_t> eroded_;
    DeviceBuffer<std::uint8_t> mask_;
    DeviceBuffer<int> labels_;
    DeviceBuffer<int4> extents_; ///< Per root cell: min x, min y, max x, max y.
    DeviceBuffer<int> areas_;
    DeviceBuffer<MotionBox> boxes_;
    DeviceBuffer<int> boxCount_;
};

/// Draws box outlines onto an RGBA frame. Boxes are in `source` pixels and are scaled to the frame,
/// so detection can run on the input while drawing happens on a resized output.
void drawBoxes(RgbaView frame, const MotionBox* boxes, const int* count, int maxBoxes, Size source, int thickness,
               uchar4 colour, cudaStream_t stream);

} // namespace ff::gpu
