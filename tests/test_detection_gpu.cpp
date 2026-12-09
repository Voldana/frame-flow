#include "codec/CodecApi.h"
#include "core/Detection.h"
#include "core/ImageCpu.h"
#include "gpu/DetectionKernels.h"
#include "gpu/DeviceBuffer.h"
#include "gpu/DeviceImage.h"
#include "ml/ObjectDetector.h"
#include "pipeline/Pipeline.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#include <stb_image.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <random>

using namespace ff;

#define REQUIRE_CUDA()                                                                                                 \
    if (!gpu::hasCudaDevice())                                                                                         \
    GTEST_SKIP() << "No CUDA device available"

namespace {

const std::filesystem::path kModel = std::filesystem::path(FRAMEFLOW_SOURCE_DIR) / "models" / "yolox_s.onnx";
const std::filesystem::path kImage = std::filesystem::path(FRAMEFLOW_SOURCE_DIR) / "data" / "images" / "dog.jpg";

bool detectorReady(std::string& why) {
#ifndef FRAMEFLOW_WITH_ONNXRUNTIME
    why = "built without ONNX Runtime";
    return false;
#else
    if (!gpu::hasCudaDevice()) {
        why = "no CUDA device";
        return false;
    }
    if (!std::filesystem::exists(kModel) || !std::filesystem::exists(kImage)) {
        why = "models/yolox_s.onnx or data/images/dog.jpg missing (see the README)";
        return false;
    }
    return true;
#endif
}

#define REQUIRE_DETECTOR()                                                                                             \
    if (std::string why; !detectorReady(why))                                                                          \
    GTEST_SKIP() << "Object detection unavailable: " << why

ImageRgba loadImage(const std::filesystem::path& path) {
    int width = 0, height = 0, channels = 0;
    stbi_uc* pixels = stbi_load(path.string().c_str(), &width, &height, &channels, 4);
    EXPECT_NE(pixels, nullptr);
    ImageRgba image(Size{width / 2 * 2, height / 2 * 2});
    for (int y = 0; y < image.size.height; ++y) {
        for (int x = 0; x < image.size.width; ++x) {
            const stbi_uc* p = pixels + (static_cast<std::size_t>(y) * width + x) * 4;
            image.at(x, y) = packRgba(p[0], p[1], p[2]);
        }
    }
    stbi_image_free(pixels);
    return image;
}

/// The best detection of a class, or nullptr.
const Detection* find(const std::vector<Detection>& detections, std::string_view label) {
    for (const Detection& d : detections) { // Sorted by score: the first match is the best.
        if (cocoClassName(d.classId) == label) {
            return &d;
        }
    }
    return nullptr;
}

bool centreInside(const Detection& d, float left, float top, float right, float bottom) {
    const float cx = d.x + d.width / 2.0f;
    const float cy = d.y + d.height / 2.0f;
    return cx > left && cx < right && cy > top && cy < bottom;
}

} // namespace

TEST(DetectionKernels, LetterboxMatchesCpu) {
    REQUIRE_CUDA();
    const ImageNv12 frame = rgbaToNv12(testPattern({300, 180}, 4));
    constexpr int kInput = 160;
    gpu::DeviceNv12 device(frame.size);
    device.upload(frame);
    gpu::DeviceBuffer<float> tensor(3 * kInput * kInput);
    gpu::letterboxToPlanarBgr(device.view(), tensor.get(), kInput, letterboxScale(frame.size, kInput), nullptr);
    const auto expected = letterboxToPlanarBgr(frame, kInput);
    const auto actual = tensor.download();
    float worst = 0.0f;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        worst = std::max(worst, std::fabs(expected[i] - actual[i]));
    }
    EXPECT_LT(worst, 0.01f); // Same formula; only float rounding (fused multiply-add) differs.
}

TEST(DetectionKernels, DecodeMatchesCpu) {
    REQUIRE_CUDA();
    constexpr int kInput = 320;
    constexpr int kClasses = 80;
    const int anchors = yoloxAnchorCount(kInput);
    std::vector<float> output(static_cast<std::size_t>(anchors) * (5 + kClasses));
    std::mt19937 random(42);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    for (float& v : output) {
        v = uniform(random) * uniform(random) * uniform(random); // Mostly small: a realistic, sparse output.
    }
    const float scale = 0.5f;
    auto expected = decodeYolox(output, kInput, kClasses, scale, 0.3f);
    ASSERT_GT(expected.size(), 10u);

    gpu::DeviceBuffer<float> deviceOutput(output.size());
    FF_CUDA_CHECK(cudaMemcpy(deviceOutput.get(), output.data(), output.size() * sizeof(float), cudaMemcpyHostToDevice));
    gpu::DeviceBuffer<Detection> candidates(4096);
    gpu::DeviceBuffer<int> count(1);
    gpu::decodeYolox(deviceOutput.get(), kInput, kClasses, scale, 0.3f, candidates.get(), count.get(), 4096, nullptr);
    const int n = count.download()[0];
    ASSERT_EQ(n, static_cast<int>(expected.size()));
    auto actual = candidates.download();
    actual.resize(static_cast<std::size_t>(n));
    const auto byScore = [](const Detection& a, const Detection& b) { return a.score > b.score; };
    std::sort(expected.begin(), expected.end(), byScore);
    std::sort(actual.begin(), actual.end(), byScore);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(actual[i].classId, expected[i].classId);
        EXPECT_NEAR(actual[i].score, expected[i].score, 1e-6f);
        EXPECT_NEAR(actual[i].x, expected[i].x, 1e-2f);
        EXPECT_NEAR(actual[i].width, expected[i].width, 1e-2f);
    }
}

TEST(ObjectDetector, FindsTheDogTheBicycleAndTheTruck) {
    REQUIRE_DETECTOR();
    const ImageRgba image = loadImage(kImage); // 768 x 576.
    gpu::DeviceNv12 frame(image.size);
    frame.upload(rgbaToNv12(image));
    ml::ObjectDetector detector(kModel);
    EXPECT_EQ(detector.inputSize(), 640);
    EXPECT_EQ(detector.classes(), 80);

    const gpu::Stream stream;
    const auto detections = detector.detect(frame.view(), stream.get());
    const Detection* dog = find(detections, "dog");
    const Detection* bicycle = find(detections, "bicycle");
    const Detection* truck = find(detections, "truck");
    if (truck == nullptr) {
        truck = find(detections, "car"); // Either label is a fair reading of the pickup.
    }
    ASSERT_NE(dog, nullptr);
    ASSERT_NE(bicycle, nullptr);
    ASSERT_NE(truck, nullptr);
    EXPECT_GT(dog->score, 0.6f);
    EXPECT_GT(bicycle->score, 0.6f);
    // Where they are in the photo (generous regions around each object's centre).
    EXPECT_TRUE(centreInside(*dog, 140, 280, 300, 470));
    EXPECT_TRUE(centreInside(*bicycle, 250, 180, 450, 400));
    EXPECT_TRUE(centreInside(*truck, 480, 60, 700, 170));
}

TEST(ObjectDetector, RunsInsideThePipeline) {
    REQUIRE_DETECTOR();
    REQUIRE_CUDA();
    if (!codec::decoderAvailable() || !codec::encoderAvailable()) {
        GTEST_SKIP() << "NVDEC/NVENC not available";
    }
    const ImageRgba image = loadImage(kImage);
    codec::EncoderSettings settings;
    settings.size = image.size;
    settings.bitrate = 8'000'000;
    const auto clip = pipeline::generateFromImage(image, 10, settings);

    pipeline::PipelineOptions options;
    options.processing.objectModel = kModel;
    int framesWithDog = 0;
    options.onAnalysis = [&](std::int64_t, const pipeline::FrameAnalysis& analysis) {
        framesWithDog += find(analysis.objects, "dog") != nullptr ? 1 : 0;
    };
    std::vector<std::uint8_t> output;
    const auto report = pipeline::runPipeline(clip, VideoCodec::H264, options, output);
    EXPECT_EQ(report.frames, 10);
    EXPECT_EQ(framesWithDog, 10); // The same picture every frame, re-encoded: the dog is found in each.
    EXPECT_EQ(report.detectInferenceMs.count(), 10u);
}
