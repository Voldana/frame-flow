#include "pipeline/Processor.h"

#include "gpu/DetectionKernels.h"
#include "gpu/ImageKernels.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace ff::pipeline {

std::string ProcessingOptions::describe() const {
    if (passthrough()) {
        return "none (copy)";
    }
    std::string steps;
    char text[64];
    const auto add = [&](const char* step) { steps += (steps.empty() ? "" : ", ") + std::string(step); };
    if (resize) {
        std::snprintf(text, sizeof(text), "resize to %dx%d", resize->width, resize->height);
        add(text);
    }
    if (blurSigma > 0.0f) {
        std::snprintf(text, sizeof(text), "blur sigma %.2g", static_cast<double>(blurSigma));
        add(text);
    }
    if (sharpenAmount > 0.0f) {
        std::snprintf(text, sizeof(text), "sharpen %.2g", static_cast<double>(sharpenAmount));
        add(text);
    }
    if (detectMotion) {
        add(drawMotion ? "motion detection (boxes drawn)" : "motion detection");
    }
    if (detectObjects()) {
        add((std::string("object detection with ") + objectModel.filename().string() +
             (drawObjects ? " (boxes drawn)" : ""))
                .c_str());
    }
    return steps;
}

Processor::Processor(Size input, const ProcessingOptions& options)
    : options_(options), input_(input), output_(options.resize.value_or(input)) {
    if (!input_.valid() || !input_.even() || !output_.valid() || !output_.even()) {
        throw std::invalid_argument("Processor: input and output sizes must be positive and even");
    }
    if (!options_.passthrough()) {
        rgbaIn_ = gpu::DeviceRgba(input_);
        for (auto& buffer : buffers_) {
            buffer = gpu::DeviceRgba(output_);
        }
    }
    if (options_.detectMotion) {
        motion_ = std::make_unique<gpu::MotionDetector>(input_, options_.motion);
    }
    if (options_.detectObjects()) {
        objects_ = std::make_unique<ml::ObjectDetector>(options_.objectModel, options_.detector);
    }
}

Processor::~Processor() = default;

FrameAnalysis Processor::analysis(cudaStream_t stream) const {
    FrameAnalysis result;
    if (motion_) {
        result.motion = motion_->boxes(stream);
    }
    result.objects = lastObjects_;
    return result;
}

void Processor::process(gpu::Nv12View in, gpu::Nv12View out, cudaStream_t stream) {
    if (!(in.size == input_) || !(out.size == output_)) {
        throw std::invalid_argument("Processor::process: frame sizes do not match the processor");
    }
    if (options_.passthrough()) {
        gpu::copyNv12Async(in, out, stream);
        return;
    }

    // An output-size buffer that is neither of the given ones. Three are enough: each step reads one
    // image and needs at most two others (a blur's temporary and its result).
    const auto freeBuffer = [&](const void* avoid, const void* alsoAvoid = nullptr) {
        for (const auto& buffer : buffers_) {
            const gpu::RgbaView view = buffer.view();
            if (view.data != avoid && view.data != alsoAvoid) {
                return view;
            }
        }
        throw std::logic_error("Processor: no free buffer");
    };

    if (motion_) {
        motion_->detect(in, stream); // On the input: boxes are in input pixels.
    }
    if (objects_) {
        lastObjects_ = objects_->detect(in, stream);
    }
    gpu::nv12ToRgba(in, rgbaIn_.view(), stream);
    gpu::RgbaView current = rgbaIn_.view();

    if (options_.resize) {
        const gpu::RgbaView resized = freeBuffer(current.data);
        gpu::resizeBilinear(current, resized, stream);
        current = resized;
    }
    if (options_.blurSigma > 0.0f) {
        const gpu::RgbaView temp = freeBuffer(current.data);
        const gpu::RgbaView blurred = freeBuffer(current.data, temp.data);
        gpu::gaussianBlur(current, temp, blurred, options_.blurSigma, stream);
        current = blurred;
    }
    if (options_.sharpenAmount > 0.0f) {
        const gpu::RgbaView blurred = freeBuffer(current.data);
        const gpu::RgbaView result = freeBuffer(current.data, blurred.data);
        gpu::gaussianBlur(current, result, blurred, options_.sharpenSigma, stream); // `result` is the temporary.
        gpu::unsharpMask(current, blurred, result, options_.sharpenAmount, stream);
        current = result;
    }
    if (motion_ && options_.drawMotion) {
        // Straight from the detector's device-side box list: no host round trip.
        const int thickness = std::max(2, output_.height / 360);
        gpu::drawBoxes(current, motion_->deviceBoxes(), motion_->deviceBoxCount(), options_.motion.maxBoxes, input_,
                       thickness, make_uchar4(255, 210, 0, 255), stream);
    }
    if (objects_ && options_.drawObjects) {
        gpu::drawDetections(current, objects_->deviceDetections(), objects_->lastCount(), input_,
                            std::max(2, output_.height / 300), stream);
    }
    gpu::rgbaToNv12(current, out, stream);
}

} // namespace ff::pipeline
