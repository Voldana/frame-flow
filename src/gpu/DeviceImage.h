#pragma once

#include "core/Image.h"
#include "core/PixelMath.h"
#include "gpu/Cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace ff::gpu {

/// Non-owning view of a pitched RGBA image in device memory (one uchar4 per pixel).
struct RgbaView {
    uchar4* data = nullptr;
    std::size_t pitch = 0; ///< Bytes between rows.
    Size size;
};

/// Non-owning view of a pitched NV12 image in device memory: `size.height` luma rows, then
/// `size.height / 2` rows of interleaved U, V at the same pitch. This is the layout NVDEC produces
/// and NVENC consumes, so decoded frames and encoder inputs need no conversion.
struct Nv12View {
    std::uint8_t* data = nullptr;
    std::size_t pitch = 0;
    Size size;

    [[nodiscard]] FF_HD std::uint8_t* chroma() const noexcept {
        return data + pitch * static_cast<std::size_t>(size.height);
    }
};

/// Owning pitched allocation (cudaMallocPitch aligns each row for coalesced access). Move-only.
class PitchedBuffer {
public:
    PitchedBuffer() = default;
    PitchedBuffer(std::size_t rowBytes, std::size_t rows) {
        FF_CUDA_CHECK(cudaMallocPitch(&data_, &pitch_, rowBytes, rows));
        rows_ = rows;
    }
    ~PitchedBuffer() { reset(); }
    PitchedBuffer(const PitchedBuffer&) = delete;
    PitchedBuffer& operator=(const PitchedBuffer&) = delete;
    PitchedBuffer(PitchedBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), pitch_(std::exchange(other.pitch_, 0)),
          rows_(std::exchange(other.rows_, 0)) {}
    PitchedBuffer& operator=(PitchedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            pitch_ = std::exchange(other.pitch_, 0);
            rows_ = std::exchange(other.rows_, 0);
        }
        return *this;
    }
    void reset() noexcept {
        if (data_ != nullptr) {
            cudaFree(data_);
        }
        data_ = nullptr;
        pitch_ = 0;
        rows_ = 0;
    }

    [[nodiscard]] void* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t pitch() const noexcept { return pitch_; }

private:
    void* data_ = nullptr;
    std::size_t pitch_ = 0;
    std::size_t rows_ = 0;
};

class DeviceRgba {
public:
    DeviceRgba() = default;
    explicit DeviceRgba(Size size)
        : buffer_(static_cast<std::size_t>(size.width) * sizeof(uchar4), static_cast<std::size_t>(size.height)),
          size_(size) {}

    [[nodiscard]] RgbaView view() const noexcept {
        return {static_cast<uchar4*>(buffer_.data()), buffer_.pitch(), size_};
    }
    [[nodiscard]] Size size() const noexcept { return size_; }

    void upload(const ImageRgba& image) {
        requireSize(image.size);
        FF_CUDA_CHECK(cudaMemcpy2D(buffer_.data(), buffer_.pitch(), image.pixels.data(), rowBytes(), rowBytes(),
                                   static_cast<std::size_t>(size_.height), cudaMemcpyHostToDevice));
    }
    [[nodiscard]] ImageRgba download() const {
        ImageRgba image(size_);
        FF_CUDA_CHECK(cudaMemcpy2D(image.pixels.data(), rowBytes(), buffer_.data(), buffer_.pitch(), rowBytes(),
                                   static_cast<std::size_t>(size_.height), cudaMemcpyDeviceToHost));
        return image;
    }

private:
    [[nodiscard]] std::size_t rowBytes() const noexcept { return static_cast<std::size_t>(size_.width) * 4; }
    void requireSize(Size s) const {
        if (!(s == size_)) {
            throw std::invalid_argument("DeviceRgba: size mismatch");
        }
    }

    PitchedBuffer buffer_;
    Size size_;
};

class DeviceNv12 {
public:
    DeviceNv12() = default;
    explicit DeviceNv12(Size size)
        : buffer_(static_cast<std::size_t>(size.width), static_cast<std::size_t>(size.height) * 3 / 2), size_(size) {
        if (!size.valid() || !size.even()) {
            throw std::invalid_argument("DeviceNv12: size must be positive and even");
        }
    }

    [[nodiscard]] Nv12View view() const noexcept {
        return {static_cast<std::uint8_t*>(buffer_.data()), buffer_.pitch(), size_};
    }
    [[nodiscard]] Size size() const noexcept { return size_; }

    void upload(const ImageNv12& image) {
        requireSize(image.size);
        FF_CUDA_CHECK(cudaMemcpy2D(buffer_.data(), buffer_.pitch(), image.data.data(),
                                   static_cast<std::size_t>(size_.width), static_cast<std::size_t>(size_.width), rows(),
                                   cudaMemcpyHostToDevice));
    }
    [[nodiscard]] ImageNv12 download() const {
        ImageNv12 image(size_);
        FF_CUDA_CHECK(cudaMemcpy2D(image.data.data(), static_cast<std::size_t>(size_.width), buffer_.data(),
                                   buffer_.pitch(), static_cast<std::size_t>(size_.width), rows(),
                                   cudaMemcpyDeviceToHost));
        return image;
    }

private:
    [[nodiscard]] std::size_t rows() const noexcept { return static_cast<std::size_t>(size_.height) * 3 / 2; }
    void requireSize(Size s) const {
        if (!(s == size_)) {
            throw std::invalid_argument("DeviceNv12: size mismatch");
        }
    }

    PitchedBuffer buffer_;
    Size size_;
};

/// Copies any NV12 view (for example a decoder surface) to host memory. Synchronous.
inline ImageNv12 downloadNv12(Nv12View source) {
    ImageNv12 image(source.size);
    const auto width = static_cast<std::size_t>(source.size.width);
    const auto height = static_cast<std::size_t>(source.size.height);
    FF_CUDA_CHECK(
        cudaMemcpy2D(image.luma().data(), width, source.data, source.pitch, width, height, cudaMemcpyDeviceToHost));
    FF_CUDA_CHECK(cudaMemcpy2D(image.chroma().data(), width, source.chroma(), source.pitch, width, height / 2,
                               cudaMemcpyDeviceToHost));
    return image;
}

/// Copies one NV12 image to another of the same size (device to device, asynchronous).
inline void copyNv12Async(Nv12View source, Nv12View destination, cudaStream_t stream) {
    if (!(source.size == destination.size)) {
        throw std::invalid_argument("copyNv12Async: size mismatch");
    }
    const auto width = static_cast<std::size_t>(source.size.width);
    const auto height = static_cast<std::size_t>(source.size.height);
    FF_CUDA_CHECK(cudaMemcpy2DAsync(destination.data, destination.pitch, source.data, source.pitch, width, height,
                                    cudaMemcpyDeviceToDevice, stream));
    FF_CUDA_CHECK(cudaMemcpy2DAsync(destination.chroma(), destination.pitch, source.chroma(), source.pitch, width,
                                    height / 2, cudaMemcpyDeviceToDevice, stream));
}

} // namespace ff::gpu
