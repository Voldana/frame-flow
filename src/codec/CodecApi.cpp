#include "codec/CodecApi.h"

#include "gpu/Cuda.h"

#include <cuda_runtime.h>

#include <memory>
#include <string>

namespace ff::codec {
namespace {

#ifdef _WIN32
#define FF_DECODER_LIBRARIES {"nvcuvid.dll"}
#define FF_ENCODER_LIBRARIES {"nvEncodeAPI64.dll"}
#else
#define FF_DECODER_LIBRARIES {"libnvcuvid.so.1", "libnvcuvid.so"}
#define FF_ENCODER_LIBRARIES {"libnvidia-encode.so.1", "libnvidia-encode.so"}
#endif

struct LoadedDecoder {
    SharedLibrary library;
    CuvidApi api;
};

struct LoadedEncoder {
    SharedLibrary library;
    NV_ENCODE_API_FUNCTION_LIST api{};
};

/// Result of a one-time load: the API, or the error message to rethrow on every use.
template <typename T> struct LoadResult {
    std::unique_ptr<T> value;
    std::string error;
};

LoadResult<LoadedDecoder> loadDecoder() {
    LoadResult<LoadedDecoder> result;
    try {
        auto loaded = std::make_unique<LoadedDecoder>();
        loaded->library = SharedLibrary(FF_DECODER_LIBRARIES);
        const SharedLibrary& lib = loaded->library;
        CuvidApi& api = loaded->api;
        api.getDecoderCaps = lib.function<tcuvidGetDecoderCaps>("cuvidGetDecoderCaps");
        api.createDecoder = lib.function<tcuvidCreateDecoder>("cuvidCreateDecoder");
        api.destroyDecoder = lib.function<tcuvidDestroyDecoder>("cuvidDestroyDecoder");
        api.decodePicture = lib.function<tcuvidDecodePicture>("cuvidDecodePicture");
        api.mapVideoFrame = lib.function<tcuvidMapVideoFrame64>("cuvidMapVideoFrame64");
        api.unmapVideoFrame = lib.function<tcuvidUnmapVideoFrame64>("cuvidUnmapVideoFrame64");
        api.createVideoParser = lib.function<tcuvidCreateVideoParser>("cuvidCreateVideoParser");
        api.parseVideoData = lib.function<tcuvidParseVideoData>("cuvidParseVideoData");
        api.destroyVideoParser = lib.function<tcuvidDestroyVideoParser>("cuvidDestroyVideoParser");
        result.value = std::move(loaded);
    } catch (const std::exception& error) {
        result.error = error.what();
    }
    return result;
}

LoadResult<LoadedEncoder> loadEncoder() {
    using CreateInstance = NVENCSTATUS NVENCAPI(NV_ENCODE_API_FUNCTION_LIST*);
    using GetMaxVersion = NVENCSTATUS NVENCAPI(uint32_t*);
    LoadResult<LoadedEncoder> result;
    try {
        auto loaded = std::make_unique<LoadedEncoder>();
        loaded->library = SharedLibrary(FF_ENCODER_LIBRARIES);

        // The driver must support at least the API version these headers were written for.
        uint32_t driverVersion = 0;
        checkNvenc(loaded->library.function<GetMaxVersion>("NvEncodeAPIGetMaxSupportedVersion")(&driverVersion),
                   "NvEncodeAPIGetMaxSupportedVersion");
        const uint32_t required = (NVENCAPI_MAJOR_VERSION << 4) | NVENCAPI_MINOR_VERSION;
        if (driverVersion < required) {
            throw CodecUnavailable("The NVIDIA driver supports NVENC API " + std::to_string(driverVersion >> 4) + "." +
                                   std::to_string(driverVersion & 0xF) + ", but " +
                                   std::to_string(NVENCAPI_MAJOR_VERSION) + "." +
                                   std::to_string(NVENCAPI_MINOR_VERSION) + " is needed: update the driver");
        }

        loaded->api.version = NV_ENCODE_API_FUNCTION_LIST_VER;
        checkNvenc(loaded->library.function<CreateInstance>("NvEncodeAPICreateInstance")(&loaded->api),
                   "NvEncodeAPICreateInstance");
        result.value = std::move(loaded);
    } catch (const std::exception& error) {
        result.error = error.what();
    }
    return result;
}

const LoadResult<LoadedDecoder>& decoderLibrary() {
    static const LoadResult<LoadedDecoder> loaded = loadDecoder(); // Thread-safe one-time initialisation.
    return loaded;
}

const LoadResult<LoadedEncoder>& encoderLibrary() {
    static const LoadResult<LoadedEncoder> loaded = loadEncoder();
    return loaded;
}

} // namespace

const CuvidApi& cuvid() {
    const auto& loaded = decoderLibrary();
    if (!loaded.value) {
        throw CodecUnavailable("NVDEC unavailable: " + loaded.error);
    }
    return loaded.value->api;
}

const NV_ENCODE_API_FUNCTION_LIST& nvenc() {
    const auto& loaded = encoderLibrary();
    if (!loaded.value) {
        throw CodecUnavailable("NVENC unavailable: " + loaded.error);
    }
    return loaded.value->api;
}

bool decoderAvailable() noexcept {
    return gpu::hasCudaDevice() && decoderLibrary().value != nullptr;
}

bool encoderAvailable() noexcept {
    return gpu::hasCudaDevice() && encoderLibrary().value != nullptr;
}

CUcontext currentContext() {
    using CtxGetCurrent = CUresult CUDAAPI(CUcontext*);
    static CtxGetCurrent* getCurrent = [] {
        void* function = nullptr;
        cudaDriverEntryPointQueryResult status{};
        FF_CUDA_CHECK(
            cudaGetDriverEntryPointByVersion("cuCtxGetCurrent", &function, 12000, cudaEnableDefault, &status));
        if (status != cudaDriverEntryPointSuccess || function == nullptr) {
            throw CodecUnavailable("cuCtxGetCurrent is not available from the CUDA driver");
        }
        return reinterpret_cast<CtxGetCurrent*>(function);
    }();
    FF_CUDA_CHECK(cudaFree(nullptr)); // Makes the runtime create and bind the primary context.
    CUcontext context = nullptr;
    checkCuvid(getCurrent(&context), "cuCtxGetCurrent");
    if (context == nullptr) {
        throw std::runtime_error("No CUDA context is current on this thread");
    }
    return context;
}

void checkCuvid(CUresult result, const char* expression) {
    if (result != CUDA_SUCCESS) {
        throw std::runtime_error(std::string(expression) + " failed with CUDA error " +
                                 std::to_string(static_cast<int>(result)));
    }
}

void checkNvenc(NVENCSTATUS status, const char* expression, void* encoder) {
    if (status == NV_ENC_SUCCESS) {
        return;
    }
    std::string message =
        std::string(expression) + " failed with NVENC status " + std::to_string(static_cast<int>(status));
    if (encoder != nullptr && encoderLibrary().value && encoderLibrary().value->api.nvEncGetLastErrorString) {
        if (const char* detail = encoderLibrary().value->api.nvEncGetLastErrorString(encoder)) {
            message += std::string(": ") + detail;
        }
    }
    throw std::runtime_error(message);
}

} // namespace ff::codec
