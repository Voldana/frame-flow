#include "pipeline/Pipeline.h"

#include "core/BoundedQueue.h"
#include "gpu/ImageKernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace ff::pipeline {
namespace {

using Clock = std::chrono::steady_clock;

struct FrameItem {
    int slot = -1;          ///< Index into the frame pool the item refers to.
    std::int64_t index = 0; ///< Frame number in display order.
    Clock::time_point decodedAt;
};

/// Keeps the first exception thrown by any stage.
class FirstError {
public:
    void set(std::exception_ptr error) {
        const std::lock_guard lock(mutex_);
        if (!error_) {
            error_ = std::move(error);
        }
    }
    void rethrowIfAny() const {
        if (error_) {
            std::rethrow_exception(error_);
        }
    }

private:
    std::mutex mutex_;
    std::exception_ptr error_;
};

/// All pipeline threads use device 0; each must make it current before touching CUDA.
void bindDevice() {
    FF_CUDA_CHECK(cudaSetDevice(0));
}

void feed(codec::NvDecoder& decoder, std::span<const std::uint8_t> input, std::size_t chunkBytes) {
    for (std::size_t offset = 0; offset < input.size(); offset += chunkBytes) {
        decoder.decode(input.subspan(offset, std::min(chunkBytes, input.size() - offset)));
    }
    decoder.flush();
}

codec::EncoderSettings encoderSettingsFor(const PipelineOptions& options, const codec::StreamInfo& info, Size size) {
    codec::EncoderSettings settings = options.encoder;
    settings.size = size;
    if (info.frameRate > 0.0) { // Keep the input's frame rate, e.g. 29.97 as 29970/1000.
        settings.frameRateNum = static_cast<int>(std::lround(info.frameRate * 1000.0));
        settings.frameRateDen = 1000;
    }
    return settings;
}

/// Collects what the analysis steps found in the frame just processed (its stream has finished).
void reportAnalysis(const PipelineOptions& options, const Processor& processor, cudaStream_t stream,
                    std::int64_t frame, PipelineReport& report) {
    if (!options.processing.detectMotion && !options.processing.detectObjects()) {
        return;
    }
    const FrameAnalysis analysis = processor.analysis(stream);
    report.framesWithMotion += analysis.motion.empty() ? 0 : 1;
    report.motionBoxes += static_cast<std::int64_t>(analysis.motion.size());
    report.framesWithObjects += analysis.objects.empty() ? 0 : 1;
    report.objects += static_cast<std::int64_t>(analysis.objects.size());
    if (options.onAnalysis) {
        options.onAnalysis(frame, analysis);
    }
}

PipelineReport runSequential(std::span<const std::uint8_t> input, VideoCodec inputCodec, const PipelineOptions& options,
                             Processor& processor, const codec::EncoderSettings& settings,
                             std::vector<std::uint8_t>& output) {
    PipelineReport report;
    codec::NvEncoder encoder(settings);
    gpu::DeviceNv12 processed(processor.outputSize());
    const gpu::Stream stream;
    codec::NvDecoder decoder(inputCodec, [&](gpu::Nv12View frame, std::int64_t index) {
        const auto decodedAt = Clock::now();
        processor.process(frame, processed.view(), stream.get());
        stream.synchronize();
        report.processMs.add(millisecondsSince(decodedAt));
        reportAnalysis(options, processor, stream.get(), index, report);
        const auto encodeStart = Clock::now();
        encoder.encode(processed.view(), output);
        report.encodeMs.add(millisecondsSince(encodeStart));
        report.latencyMs.add(millisecondsSince(decodedAt));
    });
    feed(decoder, input, options.chunkBytes);
    encoder.flush(output);
    report.frames = decoder.framesDecoded();
    return report;
}

PipelineReport runThreaded(std::span<const std::uint8_t> input, VideoCodec inputCodec, const PipelineOptions& options,
                           Processor& processor, const codec::EncoderSettings& settings,
                           std::vector<std::uint8_t>& output) {
    PipelineReport report;
    const auto poolSize = static_cast<std::size_t>(options.poolSize);

    // Two fixed pools of GPU frames. A frame's index travels through the queues; the frame itself
    // never leaves GPU memory. The free-lists bound how far one stage can run ahead of the next.
    std::vector<gpu::DeviceNv12> decodedPool;
    std::vector<gpu::DeviceNv12> processedPool;
    BoundedQueue<int> freeDecoded(poolSize);
    BoundedQueue<int> freeProcessed(poolSize);
    for (int i = 0; i < options.poolSize; ++i) {
        decodedPool.emplace_back(processor.inputSize());
        processedPool.emplace_back(processor.outputSize());
        freeDecoded.push(i);
        freeProcessed.push(i);
    }
    BoundedQueue<FrameItem> decoded(poolSize);
    BoundedQueue<FrameItem> processed(poolSize);

    FirstError error;
    const auto stopAll = [&] {
        freeDecoded.close();
        freeProcessed.close();
        decoded.close();
        processed.close();
    };
    const auto guard = [&](auto&& stage) {
        return [&error, &stopAll, stage]() mutable {
            try {
                stage();
            } catch (...) {
                error.set(std::current_exception());
                stopAll(); // Every other stage wakes up and finishes.
            }
        };
    };

    {
        std::jthread decodeThread(guard([&] {
            bindDevice();
            codec::NvDecoder* self = nullptr;
            codec::NvDecoder decoder(inputCodec, [&](gpu::Nv12View frame, std::int64_t index) {
                const auto slot = freeDecoded.pop(); // Blocks while every decoded frame is still in use.
                if (!slot) {
                    throw std::runtime_error("pipeline stopped");
                }
                gpu::copyNv12Async(frame, decodedPool[static_cast<std::size_t>(*slot)].view(), self->stream());
                FF_CUDA_CHECK(cudaStreamSynchronize(self->stream()));
                decoded.push({*slot, index, Clock::now()});
            });
            self = &decoder;
            feed(decoder, input, options.chunkBytes);
            decoded.close(); // End of stream for the next stage.
        }));

        std::jthread processThread(guard([&] {
            bindDevice();
            const gpu::Stream stream;
            while (const auto item = decoded.pop()) {
                const auto slot = freeProcessed.pop();
                if (!slot) {
                    break;
                }
                const auto start = Clock::now();
                processor.process(decodedPool[static_cast<std::size_t>(item->slot)].view(),
                                  processedPool[static_cast<std::size_t>(*slot)].view(), stream.get());
                stream.synchronize(); // NVENC reads the frame next, outside CUDA's stream ordering.
                report.processMs.add(millisecondsSince(start));
                reportAnalysis(options, processor, stream.get(), item->index, report);
                freeDecoded.push(item->slot);
                processed.push({*slot, item->index, item->decodedAt});
            }
            processed.close();
        }));

        std::jthread encodeThread(guard([&] {
            bindDevice();
            // Created and destroyed on this thread, before the pools it registered are freed.
            codec::NvEncoder encoder(settings);
            while (const auto item = processed.pop()) {
                const auto start = Clock::now();
                encoder.encode(processedPool[static_cast<std::size_t>(item->slot)].view(), output);
                report.encodeMs.add(millisecondsSince(start));
                report.latencyMs.add(millisecondsSince(item->decodedAt));
                freeProcessed.push(item->slot);
                ++report.frames;
            }
            encoder.flush(output);
        }));
    } // The jthreads join here.

    error.rethrowIfAny();
    return report;
}

} // namespace

codec::StreamInfo probeStream(std::span<const std::uint8_t> input, VideoCodec codec) {
    codec::NvDecoder decoder(codec, [](gpu::Nv12View, std::int64_t) {});
    constexpr std::size_t kChunk = 64 * 1024;
    for (std::size_t offset = 0; offset < input.size() && !decoder.info().size.valid(); offset += kChunk) {
        decoder.decode(input.subspan(offset, std::min(kChunk, input.size() - offset)));
    }
    if (!decoder.info().size.valid()) {
        throw std::runtime_error(std::string("No ") + codecName(codec) + " sequence header found in the input");
    }
    return decoder.info();
}

PipelineReport runPipeline(std::span<const std::uint8_t> input, VideoCodec inputCodec, const PipelineOptions& options,
                           std::vector<std::uint8_t>& output) {
    if (options.poolSize < 2) {
        throw std::invalid_argument("runPipeline: the pool needs at least 2 frames");
    }
    bindDevice();
    const codec::StreamInfo info = probeStream(input, inputCodec);
    Processor processor(info.size, options.processing);
    const codec::EncoderSettings settings = encoderSettingsFor(options, info, processor.outputSize());

    const std::size_t outputStart = output.size();
    const auto start = Clock::now();
    PipelineReport report = options.threaded ? runThreaded(input, inputCodec, options, processor, settings, output)
                                             : runSequential(input, inputCodec, options, processor, settings, output);
    report.seconds = millisecondsSince(start) / 1000.0;
    report.input = info;
    report.outputSize = processor.outputSize();
    if (const ml::ObjectDetector* detector = processor.objectDetector()) {
        report.detectPreprocessMs = detector->preprocessMs();
        report.detectInferenceMs = detector->inferenceMs();
        report.detectPostprocessMs = detector->postprocessMs();
    }
    report.outputBytes = output.size() - outputStart;
    return report;
}

std::int64_t decodeStream(std::span<const std::uint8_t> input, VideoCodec codec,
                          const std::function<void(gpu::Nv12View, std::int64_t)>& onFrame, codec::StreamInfo* info) {
    bindDevice();
    codec::NvDecoder decoder(codec, [&](gpu::Nv12View frame, std::int64_t index) {
        if (onFrame) {
            onFrame(frame, index);
        }
    });
    feed(decoder, input, 1 << 20);
    if (info != nullptr) {
        *info = decoder.info();
    }
    return decoder.framesDecoded();
}

std::vector<ImageNv12> decodeToHost(std::span<const std::uint8_t> input, VideoCodec codec) {
    std::vector<ImageNv12> frames;
    decodeStream(input, codec, [&](gpu::Nv12View frame, std::int64_t) { frames.push_back(gpu::downloadNv12(frame)); });
    return frames;
}

std::vector<std::uint8_t> generateFromImage(const ImageRgba& image, int frames, const codec::EncoderSettings& settings) {
    if (!(image.size == settings.size)) {
        throw std::invalid_argument("generateFromImage: the encoder size must match the image");
    }
    bindDevice();
    codec::NvEncoder encoder(settings);
    gpu::DeviceRgba rgba(image.size);
    gpu::DeviceNv12 nv12(image.size);
    rgba.upload(image);
    const gpu::Stream stream;
    gpu::rgbaToNv12(rgba.view(), nv12.view(), stream.get());
    stream.synchronize();
    std::vector<std::uint8_t> output;
    for (int i = 0; i < frames; ++i) {
        encoder.encode(nv12.view(), output);
    }
    encoder.flush(output);
    return output;
}

std::vector<std::uint8_t> generateTestVideo(int frames, const codec::EncoderSettings& settings, Scene scene) {
    bindDevice();
    codec::NvEncoder encoder(settings);
    const gpu::Stream stream;
    gpu::DeviceRgba rgba(settings.size);
    gpu::DeviceNv12 nv12(settings.size);
    std::vector<std::uint8_t> output;
    for (int i = 0; i < frames; ++i) {
        gpu::drawTestPattern(rgba.view(), i, stream.get(), scene);
        gpu::rgbaToNv12(rgba.view(), nv12.view(), stream.get());
        stream.synchronize();
        encoder.encode(nv12.view(), output);
    }
    encoder.flush(output);
    return output;
}

} // namespace ff::pipeline
