#include "codec/NvDecoder.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ff::codec {
namespace {

cudaVideoCodec toCuvid(VideoCodec codec) {
    return codec == VideoCodec::H264 ? cudaVideoCodec_H264 : cudaVideoCodec_HEVC;
}

} // namespace

NvDecoder::NvDecoder(VideoCodec codec, FrameCallback onFrame) : api_(cuvid()), onFrame_(std::move(onFrame)) {
    (void)currentContext(); // The decoder is created on this thread's (primary) CUDA context.
    info_.codec = codec;

    CUVIDPARSERPARAMS params{};
    params.CodecType = toCuvid(codec);
    params.ulMaxNumDecodeSurfaces = 1; // Raised by the sequence callback once the stream is known.
    params.ulMaxDisplayDelay = 2;      // Lets decoding run ahead of display: better throughput.
    params.pUserData = this;
    params.pfnSequenceCallback = &NvDecoder::handleSequence;
    params.pfnDecodePicture = &NvDecoder::handleDecode;
    params.pfnDisplayPicture = &NvDecoder::handleDisplay;
    FF_CUVID_CHECK(api_.createVideoParser(&parser_, &params));
}

NvDecoder::~NvDecoder() {
    if (parser_ != nullptr) {
        api_.destroyVideoParser(parser_);
    }
    if (decoder_ != nullptr) {
        api_.destroyDecoder(decoder_);
    }
}

void NvDecoder::decode(std::span<const std::uint8_t> data) {
    if (data.empty()) {
        return;
    }
    CUVIDSOURCEDATAPACKET packet{};
    packet.payload = data.data();
    packet.payload_size = static_cast<tcu_ulong>(data.size());
    parse(packet);
}

void NvDecoder::flush() {
    CUVIDSOURCEDATAPACKET packet{};
    packet.flags = CUVID_PKT_ENDOFSTREAM;
    parse(packet);
}

void NvDecoder::parse(const CUVIDSOURCEDATAPACKET& packet) {
    const CUresult result = api_.parseVideoData(parser_, const_cast<CUVIDSOURCEDATAPACKET*>(&packet));
    if (!callbackError_.empty()) {
        throw std::runtime_error(std::exchange(callbackError_, {}));
    }
    FF_CUVID_CHECK(result);
}

int CUDAAPI NvDecoder::handleSequence(void* self, CUVIDEOFORMAT* format) {
    auto* decoder = static_cast<NvDecoder*>(self);
    try {
        return decoder->onSequence(*format);
    } catch (const std::exception& error) {
        decoder->callbackError_ = error.what();
        return 0; // Stops the parser.
    }
}

int CUDAAPI NvDecoder::handleDecode(void* self, CUVIDPICPARAMS* picture) {
    auto* decoder = static_cast<NvDecoder*>(self);
    if (decoder->decoder_ == nullptr) {
        decoder->callbackError_ = "Picture data before the sequence header";
        return 0;
    }
    if (decoder->api_.decodePicture(decoder->decoder_, picture) != CUDA_SUCCESS) {
        decoder->callbackError_ = "cuvidDecodePicture failed";
        return 0;
    }
    return 1;
}

int CUDAAPI NvDecoder::handleDisplay(void* self, CUVIDPARSERDISPINFO* display) {
    auto* decoder = static_cast<NvDecoder*>(self);
    try {
        if (display != nullptr) { // nullptr marks the end of the stream.
            decoder->onDisplay(*display);
        }
        return 1;
    } catch (const std::exception& error) {
        decoder->callbackError_ = error.what();
        return 0;
    }
}

int NvDecoder::onSequence(const CUVIDEOFORMAT& format) {
    const int width = format.display_area.right - format.display_area.left;
    const int height = format.display_area.bottom - format.display_area.top;
    if (decoder_ != nullptr) {
        if (width != info_.size.width || height != info_.size.height) {
            throw std::runtime_error("The stream changes resolution mid-way, which is not supported");
        }
        return 1;
    }
    if (format.bit_depth_luma_minus8 != 0 || format.chroma_format != cudaVideoChromaFormat_420) {
        throw std::runtime_error("Only 8-bit 4:2:0 video is supported");
    }

    CUVIDDECODECAPS caps{};
    caps.eCodecType = format.codec;
    caps.eChromaFormat = format.chroma_format;
    caps.nBitDepthMinus8 = format.bit_depth_luma_minus8;
    FF_CUVID_CHECK(api_.getDecoderCaps(&caps));
    if (!caps.bIsSupported || format.coded_width > caps.nMaxWidth || format.coded_height > caps.nMaxHeight) {
        throw std::runtime_error("This GPU cannot decode " + std::string(codecName(info_.codec)) + " at " +
                                 std::to_string(format.coded_width) + "x" + std::to_string(format.coded_height));
    }

    info_.size = {width, height};
    info_.progressive = format.progressive_sequence != 0;
    info_.frameRate = format.frame_rate.denominator != 0
                          ? static_cast<double>(format.frame_rate.numerator) / format.frame_rate.denominator
                          : 0.0;
    if (!info_.size.even()) {
        throw std::runtime_error("Odd frame sizes are not supported");
    }

    const unsigned surfaces = format.min_num_decode_surfaces + 4u; // Headroom for the display delay.
    CUVIDDECODECREATEINFO create{};
    create.CodecType = format.codec;
    create.ChromaFormat = format.chroma_format;
    create.OutputFormat = cudaVideoSurfaceFormat_NV12;
    create.bitDepthMinus8 = 0;
    create.DeinterlaceMode = info_.progressive ? cudaVideoDeinterlaceMode_Weave : cudaVideoDeinterlaceMode_Adaptive;
    create.ulWidth = format.coded_width;
    create.ulHeight = format.coded_height;
    create.ulMaxWidth = format.coded_width;
    create.ulMaxHeight = format.coded_height;
    create.ulNumDecodeSurfaces = surfaces;
    create.ulNumOutputSurfaces = 2;
    create.ulCreationFlags = cudaVideoCreate_PreferCUVID;
    // Crop to the display area (coded sizes are padded, e.g. 1080 -> 1088) and output exactly that size.
    create.display_area.left = static_cast<short>(format.display_area.left);
    create.display_area.top = static_cast<short>(format.display_area.top);
    create.display_area.right = static_cast<short>(format.display_area.right);
    create.display_area.bottom = static_cast<short>(format.display_area.bottom);
    create.ulTargetWidth = static_cast<tcu_ulong>(width);
    create.ulTargetHeight = static_cast<tcu_ulong>(height);
    FF_CUVID_CHECK(api_.createDecoder(&decoder_, &create));
    return static_cast<int>(surfaces); // Tells the parser how many surfaces it may cycle through.
}

void NvDecoder::onDisplay(const CUVIDPARSERDISPINFO& display) {
    CUVIDPROCPARAMS processing{};
    processing.progressive_frame = display.progressive_frame;
    processing.top_field_first = display.top_field_first;
    processing.unpaired_field = display.repeat_first_field < 0 ? 1 : 0;
    processing.output_stream = stream_.get();

    unsigned long long devicePointer = 0;
    unsigned int pitch = 0;
    FF_CUVID_CHECK(api_.mapVideoFrame(decoder_, display.picture_index, &devicePointer, &pitch, &processing));
    try {
        // Mapping finishes asynchronously on output_stream (it crops and converts the decoded picture
        // into the output surface). Wait for it, so the callback may read the frame on any stream:
        // reading it on another non-blocking stream without this wait can return the previous frame.
        stream_.synchronize();
        // The mapped surface is NV12 with chroma right after `height` luma rows at the same pitch.
        onFrame_(gpu::Nv12View{reinterpret_cast<std::uint8_t*>(devicePointer), pitch, info_.size}, framesDecoded_);
        stream_.synchronize(); // The callback's copies must finish before the surface is unmapped.
    } catch (...) {
        api_.unmapVideoFrame(decoder_, devicePointer);
        throw;
    }
    FF_CUVID_CHECK(api_.unmapVideoFrame(decoder_, devicePointer));
    ++framesDecoded_;
}

} // namespace ff::codec
