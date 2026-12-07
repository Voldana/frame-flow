#pragma once

#include "codec/CodecApi.h"
#include "core/Image.h"
#include "gpu/DeviceImage.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <span>
#include <string>

namespace ff::codec {

struct StreamInfo {
    VideoCodec codec = VideoCodec::H264;
    Size size;              ///< Displayed size (cropping applied).
    double frameRate = 0.0; ///< From the stream; 0 if it does not say.
    bool progressive = true;
};

/// Hardware video decoder (NVDEC) for 8-bit 4:2:0 H.264 and HEVC Annex-B elementary streams.
///
/// decode() feeds raw bytes in any chunk size; NVIDIA's parser finds the pictures. Each decoded frame
/// is handed to the callback as an NV12 view of decoder-owned GPU memory, ready to read on any
/// stream but valid only during the call: the callback copies what it needs before returning. Frames arrive in display
/// order on the thread that calls decode(), which must have the CUDA device current.
class NvDecoder {
public:
    using FrameCallback = std::function<void(gpu::Nv12View frame, std::int64_t index)>;

    NvDecoder(VideoCodec codec, FrameCallback onFrame);
    ~NvDecoder();
    NvDecoder(const NvDecoder&) = delete;
    NvDecoder& operator=(const NvDecoder&) = delete;

    void decode(std::span<const std::uint8_t> data);
    /// Signals the end of the stream and delivers the frames still buffered in the decoder.
    void flush();

    /// Valid once the first sequence header has been parsed.
    [[nodiscard]] const StreamInfo& info() const noexcept { return info_; }
    [[nodiscard]] std::int64_t framesDecoded() const noexcept { return framesDecoded_; }
    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_.get(); }

private:
    static int CUDAAPI handleSequence(void* self, CUVIDEOFORMAT* format);
    static int CUDAAPI handleDecode(void* self, CUVIDPICPARAMS* picture);
    static int CUDAAPI handleDisplay(void* self, CUVIDPARSERDISPINFO* display);
    int onSequence(const CUVIDEOFORMAT& format);
    void onDisplay(const CUVIDPARSERDISPINFO& display);
    void parse(const CUVIDSOURCEDATAPACKET& packet);

    const CuvidApi& api_;
    FrameCallback onFrame_;
    gpu::Stream stream_;
    CUvideoparser parser_ = nullptr;
    CUvideodecoder decoder_ = nullptr;
    StreamInfo info_;
    std::int64_t framesDecoded_ = 0;
    std::string callbackError_; ///< Callbacks run inside NVIDIA's C parser, so errors are rethrown afterwards.
};

} // namespace ff::codec
