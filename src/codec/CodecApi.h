#pragma once

// Function tables for NVDEC (nvcuvid) and NVENC, loaded from the NVIDIA driver at run time.

#include "codec/SharedLibrary.h"

// The codec headers use CUDA driver API types (CUresult, CUcontext, CUstream), so cuda.h comes first.
// Only the types are used: nothing links against the driver library.
#include <cuda.h>
#include <ffnvcodec/dynlink_cuviddec.h>
#include <ffnvcodec/dynlink_nvcuvid.h>
#include <ffnvcodec/nvEncodeAPI.h>

namespace ff::codec {

struct CuvidApi {
    tcuvidGetDecoderCaps* getDecoderCaps = nullptr;
    tcuvidCreateDecoder* createDecoder = nullptr;
    tcuvidDestroyDecoder* destroyDecoder = nullptr;
    tcuvidDecodePicture* decodePicture = nullptr;
    tcuvidMapVideoFrame64* mapVideoFrame = nullptr;
    tcuvidUnmapVideoFrame64* unmapVideoFrame = nullptr;
    tcuvidCreateVideoParser* createVideoParser = nullptr;
    tcuvidParseVideoData* parseVideoData = nullptr;
    tcuvidDestroyVideoParser* destroyVideoParser = nullptr;
};

/// Loaded once, on first use. Throws CodecUnavailable if the decoder library is missing.
[[nodiscard]] const CuvidApi& cuvid();
/// Loaded once, on first use. Throws CodecUnavailable if the encoder library is missing or the driver
/// is older than the NVENC API version these headers target.
[[nodiscard]] const NV_ENCODE_API_FUNCTION_LIST& nvenc();

/// For tests and tools: true if NVDEC / NVENC can be used on this machine.
[[nodiscard]] bool decoderAvailable() noexcept;
[[nodiscard]] bool encoderAvailable() noexcept;

/// The CUDA context the runtime API uses on this thread (the device's primary context).
/// NVENC and NVDEC need it; it is fetched through cudaGetDriverEntryPointByVersion so the program
/// does not link against the driver library.
[[nodiscard]] CUcontext currentContext();

void checkCuvid(CUresult result, const char* expression);
void checkNvenc(NVENCSTATUS status, const char* expression, void* encoder = nullptr);

} // namespace ff::codec

#define FF_CUVID_CHECK(expr) ::ff::codec::checkCuvid((expr), #expr)
