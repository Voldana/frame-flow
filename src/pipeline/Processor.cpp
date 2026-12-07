#include "pipeline/Processor.h"

#include "gpu/ImageKernels.h"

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
    gpu::rgbaToNv12(current, out, stream);
}

} // namespace ff::pipeline
