#pragma once

#include "codec/NvDecoder.h"
#include "codec/NvEncoder.h"
#include "core/Image.h"
#include "core/Stats.h"
#include "pipeline/Processor.h"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace ff::pipeline {

struct PipelineOptions {
    ProcessingOptions processing;
    codec::EncoderSettings encoder;   ///< codec, bitrate, preset, GOP; size and frame rate are filled in.
    int poolSize = 4;                 ///< GPU frames per pool; bounds memory and how far stages run ahead.
    bool threaded = true;             ///< false: decode, process and encode one frame at a time on one thread.
    std::size_t chunkBytes = 1 << 20; ///< How much of the input the decoder is fed at a time.
    /// Called for every frame when motion or object detection is on, from the processing thread, in frame order.
    std::function<void(std::int64_t frame, const FrameAnalysis& analysis)> onAnalysis;
};

struct PipelineReport {
    codec::StreamInfo input;
    Size outputSize;
    std::int64_t frames = 0;
    double seconds = 0.0;
    std::size_t outputBytes = 0;
    TimingStats processMs; ///< GPU work per frame (conversion and filters).
    TimingStats encodeMs;  ///< NVENC per frame.
    TimingStats latencyMs; ///< From "decoded" to "encoded", per frame: queueing included.
    std::int64_t framesWithMotion = 0;
    std::int64_t motionBoxes = 0;
    std::int64_t framesWithObjects = 0;
    std::int64_t objects = 0;
    TimingStats detectPreprocessMs; ///< Object detection stages, per frame.
    TimingStats detectInferenceMs;
    TimingStats detectPostprocessMs;

    [[nodiscard]] double framesPerSecond() const noexcept { return seconds > 0.0 ? frames / seconds : 0.0; }
};

/// Decodes `input` with NVDEC, processes every frame on the GPU and encodes the result with NVENC,
/// appending the output stream to `output`. Frames stay in GPU memory from decoder to encoder.
///
/// Threaded mode runs decode, process and encode on three threads connected by bounded queues and
/// two fixed pools of GPU frames (decoded, processed). A stage that falls behind blocks the stages
/// before it (backpressure), and an error in any stage closes every queue and is rethrown here.
PipelineReport runPipeline(std::span<const std::uint8_t> input, VideoCodec inputCodec, const PipelineOptions& options,
                           std::vector<std::uint8_t>& output);

/// Reads stream information (size, frame rate) from the first sequence header.
codec::StreamInfo probeStream(std::span<const std::uint8_t> input, VideoCodec codec);

/// Decodes the whole stream. `onFrame` (optional) sees each frame as decoder-owned GPU memory, as in
/// NvDecoder. Returns the number of frames.
std::int64_t decodeStream(std::span<const std::uint8_t> input, VideoCodec codec,
                          const std::function<void(gpu::Nv12View, std::int64_t)>& onFrame = {},
                          codec::StreamInfo* info = nullptr);

/// Decodes the whole stream into host memory (for tests and small clips).
std::vector<ImageNv12> decodeToHost(std::span<const std::uint8_t> input, VideoCodec codec);

/// Encodes a still image as a video of `frames` identical frames (settings.size must be the image size).
std::vector<std::uint8_t> generateFromImage(const ImageRgba& image, int frames, const codec::EncoderSettings& settings);

/// Renders the synthetic test pattern on the GPU and encodes `frames` frames with NVENC.
std::vector<std::uint8_t> generateTestVideo(int frames, const codec::EncoderSettings& settings,
                                            Scene scene = Scene::Pattern);

} // namespace ff::pipeline
