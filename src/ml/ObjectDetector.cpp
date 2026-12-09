#include "ml/ObjectDetector.h"

#include "gpu/DetectionKernels.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace ff::ml {
namespace {

using Clock = std::chrono::steady_clock;

/// cuDNN ships as a separate download; it is found through PATH when ONNX Runtime's CUDA provider loads.
/// FRAMEFLOW_CUDNN_DIR (environment) overrides the directory found at configure time.
#ifdef _WIN32
std::string environmentVariable(const char* name) {
    const DWORD size = GetEnvironmentVariableA(name, nullptr, 0);
    if (size == 0) {
        return {};
    }
    std::string value(size, '\0');
    value.resize(GetEnvironmentVariableA(name, value.data(), size));
    return value;
}
#endif

void addCudnnToPath() {
#ifdef _WIN32
    static const bool done = [] {
        std::string directory = environmentVariable("FRAMEFLOW_CUDNN_DIR");
#ifdef FRAMEFLOW_CUDNN_DIR
        if (directory.empty()) {
            directory = FRAMEFLOW_CUDNN_DIR;
        }
#endif
        if (!directory.empty()) {
            const std::string path = directory + ";" + environmentVariable("PATH");
            SetEnvironmentVariableA("PATH", path.c_str());
        }
        return true;
    }();
    (void)done;
#endif
}

Ort::Env& environment() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "frameflow");
    return env;
}

} // namespace

struct ObjectDetector::Session {
    Ort::Session session{nullptr};
    Ort::MemoryInfo cudaMemory{nullptr};
    Ort::Value input{nullptr};
    Ort::Value output{nullptr};
    std::unique_ptr<Ort::IoBinding> binding;
    std::string inputName;
    std::string outputName;
};

ObjectDetector::ObjectDetector(const std::filesystem::path& model, const DetectorOptions& options)
    : options_(options), session_(std::make_unique<Session>()) {
    if (!std::filesystem::exists(model)) {
        throw std::runtime_error("Model not found: " + model.string());
    }
    addCudnnToPath();
    FF_CUDA_CHECK(cudaSetDevice(0));

    Ort::SessionOptions sessionOptions;
    sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    OrtCUDAProviderOptionsV2* cuda = nullptr;
    Ort::ThrowOnError(Ort::GetApi().CreateCUDAProviderOptions(&cuda));
    const char* keys[] = {"device_id", "cudnn_conv_algo_search"};
    const char* values[] = {"0", "HEURISTIC"};
    try {
        Ort::ThrowOnError(Ort::GetApi().UpdateCUDAProviderOptions(cuda, keys, values, 2));
        sessionOptions.AppendExecutionProvider_CUDA_V2(*cuda);
    } catch (...) {
        Ort::GetApi().ReleaseCUDAProviderOptions(cuda);
        throw;
    }
    Ort::GetApi().ReleaseCUDAProviderOptions(cuda);

    Session& s = *session_;
    s.session = Ort::Session(environment(), model.native().c_str(), sessionOptions);

    Ort::AllocatorWithDefaultOptions allocator;
    s.inputName = s.session.GetInputNameAllocated(0, allocator).get();
    s.outputName = s.session.GetOutputNameAllocated(0, allocator).get();
    const auto inputShape = s.session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const auto outputShape = s.session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (inputShape.size() != 4 || inputShape[1] != 3 || inputShape[2] != inputShape[3] || inputShape[2] <= 0 ||
        outputShape.size() != 3 || outputShape[2] <= 5) {
        throw std::runtime_error("Unexpected model shape: expected a YOLOX model with input [1, 3, N, N]");
    }
    inputSize_ = static_cast<int>(inputShape[2]);
    classes_ = static_cast<int>(outputShape[2] - 5);
    if (outputShape[1] != yoloxAnchorCount(inputSize_)) {
        throw std::runtime_error("Unexpected model output: the anchor count does not match YOLOX strides 8, 16, 32");
    }

    // GPU buffers bound to the model's input and output: inference reads and writes them in place.
    const std::vector<std::int64_t> in = {1, 3, inputSize_, inputSize_};
    const std::vector<std::int64_t> out = {1, outputShape[1], outputShape[2]};
    input_ = gpu::DeviceBuffer<float>(static_cast<std::size_t>(3 * inputSize_ * inputSize_));
    output_ = gpu::DeviceBuffer<float>(static_cast<std::size_t>(outputShape[1] * outputShape[2]));
    s.cudaMemory = Ort::MemoryInfo("Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault);
    s.input = Ort::Value::CreateTensor<float>(s.cudaMemory, input_.get(), input_.size(), in.data(), in.size());
    s.output = Ort::Value::CreateTensor<float>(s.cudaMemory, output_.get(), output_.size(), out.data(), out.size());
    s.binding = std::make_unique<Ort::IoBinding>(s.session);
    s.binding->BindInput(s.inputName.c_str(), s.input);
    s.binding->BindOutput(s.outputName.c_str(), s.output);

    candidates_ = gpu::DeviceBuffer<Detection>(static_cast<std::size_t>(options_.maxCandidates));
    candidateCount_ = gpu::DeviceBuffer<int>(1);
    kept_ = gpu::DeviceBuffer<Detection>(static_cast<std::size_t>(options_.maxCandidates));
}

ObjectDetector::~ObjectDetector() = default;

std::vector<Detection> ObjectDetector::detect(gpu::Nv12View frame, cudaStream_t stream) {
    const float scale = letterboxScale(frame.size, inputSize_);

    auto start = Clock::now();
    gpu::letterboxToPlanarBgr(frame, input_.get(), inputSize_, scale, stream);
    FF_CUDA_CHECK(cudaStreamSynchronize(stream)); // ONNX Runtime runs on its own stream.
    preprocessMs_.add(millisecondsSince(start));

    start = Clock::now();
    session_->session.Run(Ort::RunOptions{nullptr}, *session_->binding); // Returns once the output is ready.
    inferenceMs_.add(millisecondsSince(start));

    start = Clock::now();
    gpu::decodeYolox(output_.get(), inputSize_, classes_, scale, options_.scoreThreshold, candidates_.get(),
                     candidateCount_.get(), options_.maxCandidates, stream);
    int count = 0;
    FF_CUDA_CHECK(cudaMemcpyAsync(&count, candidateCount_.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));
    FF_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<Detection> candidates(static_cast<std::size_t>(std::min(count, options_.maxCandidates)));
    if (!candidates.empty()) {
        FF_CUDA_CHECK(cudaMemcpyAsync(candidates.data(), candidates_.get(), candidates.size() * sizeof(Detection),
                                      cudaMemcpyDeviceToHost, stream));
        FF_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    std::vector<Detection> kept = nonMaximumSuppression(std::move(candidates), options_.nmsThreshold);
    lastCount_ = static_cast<int>(kept.size());
    if (!kept.empty()) {
        FF_CUDA_CHECK(cudaMemcpyAsync(kept_.get(), kept.data(), kept.size() * sizeof(Detection),
                                      cudaMemcpyHostToDevice, stream));
        FF_CUDA_CHECK(cudaStreamSynchronize(stream)); // `kept` is a local: the copy must finish first.
    }
    postprocessMs_.add(millisecondsSince(start));
    return kept;
}

} // namespace ff::ml
