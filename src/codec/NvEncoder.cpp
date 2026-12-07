#include "codec/NvEncoder.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ff::codec {
namespace {

GUID presetGuid(int preset) {
    switch (std::clamp(preset, 1, 7)) {
    case 1:
        return NV_ENC_PRESET_P1_GUID;
    case 2:
        return NV_ENC_PRESET_P2_GUID;
    case 3:
        return NV_ENC_PRESET_P3_GUID;
    case 4:
        return NV_ENC_PRESET_P4_GUID;
    case 5:
        return NV_ENC_PRESET_P5_GUID;
    case 6:
        return NV_ENC_PRESET_P6_GUID;
    default:
        return NV_ENC_PRESET_P7_GUID;
    }
}

/// Signals BT.709 limited range in the stream, matching how FrameFlow converts RGB to YUV,
/// so players show the right colours.
template <typename Vui> void setColourDescription(Vui& vui) {
    vui.videoSignalTypePresentFlag = 1;
    vui.videoFormat = NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED;
    vui.videoFullRangeFlag = 0;
    vui.colourDescriptionPresentFlag = 1;
    vui.colourPrimaries = NV_ENC_VUI_COLOR_PRIMARIES_BT709;
    vui.transferCharacteristics = NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT709;
    vui.colourMatrix = NV_ENC_VUI_MATRIX_COEFFS_BT709;
}

} // namespace

NvEncoder::NvEncoder(const EncoderSettings& settings) : api_(nvenc()), settings_(settings) {
    if (!settings.size.valid() || !settings.size.even()) {
        throw std::invalid_argument("NvEncoder: size must be positive and even");
    }
    if (settings.frameRateNum <= 0 || settings.frameRateDen <= 0 || settings.gopLength <= 0) {
        throw std::invalid_argument("NvEncoder: frame rate and GOP length must be positive");
    }
    if (settings_.bitrate <= 0) {
        // About 0.1 bits per pixel per frame: ~6 Mbit/s for 1080p30, plenty for clean test footage.
        const double pixelsPerSecond =
            static_cast<double>(settings.size.pixels()) * settings.frameRateNum / settings.frameRateDen;
        settings_.bitrate = static_cast<int>(std::min(pixelsPerSecond * 0.1, 200e6));
    }

    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS session{};
    session.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    session.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    session.device = currentContext();
    session.apiVersion = NVENCAPI_VERSION;
    checkNvenc(api_.nvEncOpenEncodeSessionEx(&session, &encoder_), "nvEncOpenEncodeSessionEx");

    try {
        const GUID codecGuid = settings_.codec == VideoCodec::H264 ? NV_ENC_CODEC_H264_GUID : NV_ENC_CODEC_HEVC_GUID;
        const GUID preset = presetGuid(settings_.preset);
        const NV_ENC_TUNING_INFO tuning = NV_ENC_TUNING_INFO_LOW_LATENCY;

        // Start from NVIDIA's preset, then set the stream structure and rate control.
        NV_ENC_PRESET_CONFIG presetConfig{};
        presetConfig.version = NV_ENC_PRESET_CONFIG_VER;
        presetConfig.presetCfg.version = NV_ENC_CONFIG_VER;
        checkNvenc(api_.nvEncGetEncodePresetConfigEx(encoder_, codecGuid, preset, tuning, &presetConfig),
                   "nvEncGetEncodePresetConfigEx", encoder_);
        NV_ENC_CONFIG config = presetConfig.presetCfg;
        config.version = NV_ENC_CONFIG_VER;
        config.gopLength = static_cast<uint32_t>(settings_.gopLength);
        config.frameIntervalP = 1; // I and P frames only: frames come out in input order, one per call.
        config.rcParams.rateControlMode = NV_ENC_PARAMS_RC_VBR;
        config.rcParams.averageBitRate = static_cast<uint32_t>(settings_.bitrate);
        config.rcParams.maxBitRate = static_cast<uint32_t>(settings_.bitrate) / 2 * 3;
        if (settings_.codec == VideoCodec::H264) {
            auto& h264 = config.encodeCodecConfig.h264Config;
            h264.idrPeriod = config.gopLength;
            h264.repeatSPSPPS = 1; // A player can start at any keyframe.
            setColourDescription(h264.h264VUIParameters);
        } else {
            auto& hevc = config.encodeCodecConfig.hevcConfig;
            hevc.idrPeriod = config.gopLength;
            hevc.repeatSPSPPS = 1;
            setColourDescription(hevc.hevcVUIParameters);
        }

        NV_ENC_INITIALIZE_PARAMS init{};
        init.version = NV_ENC_INITIALIZE_PARAMS_VER;
        init.encodeGUID = codecGuid;
        init.presetGUID = preset;
        init.tuningInfo = tuning;
        init.encodeWidth = static_cast<uint32_t>(settings_.size.width);
        init.encodeHeight = static_cast<uint32_t>(settings_.size.height);
        init.darWidth = init.encodeWidth;
        init.darHeight = init.encodeHeight;
        init.maxEncodeWidth = init.encodeWidth;
        init.maxEncodeHeight = init.encodeHeight;
        init.frameRateNum = static_cast<uint32_t>(settings_.frameRateNum);
        init.frameRateDen = static_cast<uint32_t>(settings_.frameRateDen);
        init.enablePTD = 1;         // NVENC decides picture types.
        init.enableEncodeAsync = 0; // Synchronous: nvEncLockBitstream waits for the frame.
        init.encodeConfig = &config;
        checkNvenc(api_.nvEncInitializeEncoder(encoder_, &init), "nvEncInitializeEncoder", encoder_);

        NV_ENC_CREATE_BITSTREAM_BUFFER output{};
        output.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
        checkNvenc(api_.nvEncCreateBitstreamBuffer(encoder_, &output), "nvEncCreateBitstreamBuffer", encoder_);
        bitstream_ = output.bitstreamBuffer;
    } catch (...) {
        release();
        throw;
    }
}

NvEncoder::~NvEncoder() {
    release();
}

void NvEncoder::release() noexcept {
    if (encoder_ == nullptr) {
        return;
    }
    if (bitstream_ != nullptr) {
        api_.nvEncDestroyBitstreamBuffer(encoder_, bitstream_);
        bitstream_ = nullptr;
    }
    for (const auto& [pointer, registeredResource] : registered_) {
        api_.nvEncUnregisterResource(encoder_, registeredResource);
    }
    registered_.clear();
    api_.nvEncDestroyEncoder(encoder_);
    encoder_ = nullptr;
}

NV_ENC_REGISTERED_PTR NvEncoder::registration(gpu::Nv12View frame) {
    if (const auto it = registered_.find(frame.data); it != registered_.end()) {
        return it->second;
    }
    NV_ENC_REGISTER_RESOURCE resource{};
    resource.version = NV_ENC_REGISTER_RESOURCE_VER;
    resource.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    resource.width = static_cast<uint32_t>(frame.size.width);
    resource.height = static_cast<uint32_t>(frame.size.height);
    resource.pitch = static_cast<uint32_t>(frame.pitch);
    resource.resourceToRegister = frame.data;
    resource.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
    resource.bufferUsage = NV_ENC_INPUT_IMAGE;
    checkNvenc(api_.nvEncRegisterResource(encoder_, &resource), "nvEncRegisterResource", encoder_);
    registered_.emplace(frame.data, resource.registeredResource);
    return resource.registeredResource;
}

void NvEncoder::encode(gpu::Nv12View frame, std::vector<std::uint8_t>& out) {
    if (!(frame.size == settings_.size)) {
        throw std::invalid_argument("NvEncoder::encode: frame size does not match the encoder");
    }

    NV_ENC_MAP_INPUT_RESOURCE map{};
    map.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
    map.registeredResource = registration(frame);
    checkNvenc(api_.nvEncMapInputResource(encoder_, &map), "nvEncMapInputResource", encoder_);

    NV_ENC_PIC_PARAMS picture{};
    picture.version = NV_ENC_PIC_PARAMS_VER;
    picture.inputWidth = static_cast<uint32_t>(frame.size.width);
    picture.inputHeight = static_cast<uint32_t>(frame.size.height);
    picture.inputPitch = static_cast<uint32_t>(frame.pitch);
    picture.inputBuffer = map.mappedResource;
    picture.bufferFmt = map.mappedBufferFmt;
    picture.outputBitstream = bitstream_;
    picture.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
    picture.inputTimeStamp = static_cast<uint64_t>(framesEncoded_);

    const NVENCSTATUS status = api_.nvEncEncodePicture(encoder_, &picture);
    try {
        if (status == NV_ENC_SUCCESS) {
            appendBitstream(out);
        } else if (status != NV_ENC_ERR_NEED_MORE_INPUT) {
            checkNvenc(status, "nvEncEncodePicture", encoder_);
        }
    } catch (...) {
        api_.nvEncUnmapInputResource(encoder_, map.mappedResource);
        throw;
    }
    checkNvenc(api_.nvEncUnmapInputResource(encoder_, map.mappedResource), "nvEncUnmapInputResource", encoder_);
    ++framesEncoded_;
}

void NvEncoder::flush(std::vector<std::uint8_t>& out) {
    NV_ENC_PIC_PARAMS picture{};
    picture.version = NV_ENC_PIC_PARAMS_VER;
    picture.encodePicFlags = NV_ENC_PIC_FLAG_EOS;
    const NVENCSTATUS status = api_.nvEncEncodePicture(encoder_, &picture);
    if (status != NV_ENC_SUCCESS && status != NV_ENC_ERR_NEED_MORE_INPUT) {
        checkNvenc(status, "nvEncEncodePicture (end of stream)", encoder_);
    }
    (void)out; // Without B-frames nothing is held back: every frame was written by encode().
}

void NvEncoder::appendBitstream(std::vector<std::uint8_t>& out) {
    NV_ENC_LOCK_BITSTREAM lock{};
    lock.version = NV_ENC_LOCK_BITSTREAM_VER;
    lock.outputBitstream = bitstream_;
    checkNvenc(api_.nvEncLockBitstream(encoder_, &lock), "nvEncLockBitstream", encoder_);
    const auto* bytes = static_cast<const std::uint8_t*>(lock.bitstreamBufferPtr);
    out.insert(out.end(), bytes, bytes + lock.bitstreamSizeInBytes);
    checkNvenc(api_.nvEncUnlockBitstream(encoder_, bitstream_), "nvEncUnlockBitstream", encoder_);
}

} // namespace ff::codec
