#pragma once

#include "codec/CodecApi.h"
#include "core/Image.h"
#include "gpu/DeviceImage.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace ff::codec {

struct EncoderSettings {
    VideoCodec codec = VideoCodec::H264;
    Size size;
    int frameRateNum = 30;
    int frameRateDen = 1;
    int bitrate = 0;    ///< Bits per second; 0 picks one from the resolution and frame rate.
    int gopLength = 60; ///< Frames between keyframes (each keyframe repeats the parameter sets).
    int preset = 4;     ///< NVENC preset P1 (fastest) to P7 (best quality).
};

/// Hardware video encoder (NVENC) for NV12 frames that are already in GPU memory, producing an
/// Annex-B H.264 or HEVC elementary stream. Synchronous, low-latency configuration without B-frames:
/// every encode() call returns the bitstream of that frame.
///
/// Input frames are registered with NVENC the first time they are seen and the registration is
/// reused, so a pipeline that cycles through a fixed pool of frames registers each one only once.
class NvEncoder {
public:
    explicit NvEncoder(const EncoderSettings& settings);
    ~NvEncoder();
    NvEncoder(const NvEncoder&) = delete;
    NvEncoder& operator=(const NvEncoder&) = delete;

    /// Encodes one frame (size must match the settings) and appends its bitstream to `out`.
    /// All GPU work that writes `frame` must have finished.
    void encode(gpu::Nv12View frame, std::vector<std::uint8_t>& out);
    /// Ends the stream and appends anything the encoder still holds.
    void flush(std::vector<std::uint8_t>& out);

    [[nodiscard]] const EncoderSettings& settings() const noexcept { return settings_; }
    [[nodiscard]] std::int64_t framesEncoded() const noexcept { return framesEncoded_; }

private:
    NV_ENC_REGISTERED_PTR registration(gpu::Nv12View frame);
    void appendBitstream(std::vector<std::uint8_t>& out);
    void release() noexcept;

    const NV_ENCODE_API_FUNCTION_LIST& api_;
    EncoderSettings settings_;
    void* encoder_ = nullptr;
    NV_ENC_OUTPUT_PTR bitstream_ = nullptr;
    std::unordered_map<const void*, NV_ENC_REGISTERED_PTR> registered_;
    std::int64_t framesEncoded_ = 0;
};

} // namespace ff::codec
