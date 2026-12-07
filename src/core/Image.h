#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace ff {

struct Size {
    int width = 0;
    int height = 0;

    [[nodiscard]] constexpr bool valid() const noexcept { return width > 0 && height > 0; }
    /// NV12 (4:2:0) needs even dimensions: every 2x2 block shares one chroma sample.
    [[nodiscard]] constexpr bool even() const noexcept { return width % 2 == 0 && height % 2 == 0; }
    [[nodiscard]] constexpr std::size_t pixels() const noexcept {
        return static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    }
    friend constexpr bool operator==(const Size&, const Size&) = default;
};

enum class VideoCodec { H264, HEVC };

[[nodiscard]] const char* codecName(VideoCodec codec) noexcept;
/// From a file extension: .h264 / .264 -> H264, .hevc / .h265 / .265 -> HEVC.
[[nodiscard]] std::optional<VideoCodec> codecFromPath(const std::filesystem::path& path);
/// "1920x1080" -> {1920, 1080}.
[[nodiscard]] std::optional<Size> parseSize(std::string_view text);

/// Host RGBA image, 8 bits per channel, tightly packed. A pixel is 0xAABBGGRR, i.e. the bytes in
/// memory are R, G, B, A, which matches CUDA's uchar4 {x = R, y = G, z = B, w = A}.
struct ImageRgba {
    Size size;
    std::vector<std::uint32_t> pixels;

    ImageRgba() = default;
    explicit ImageRgba(Size s);

    [[nodiscard]] std::uint32_t& at(int x, int y) noexcept { return pixels[index(x, y)]; }
    [[nodiscard]] std::uint32_t at(int x, int y) const noexcept { return pixels[index(x, y)]; }

private:
    [[nodiscard]] std::size_t index(int x, int y) const noexcept {
        return static_cast<std::size_t>(y) * static_cast<std::size_t>(size.width) + static_cast<std::size_t>(x);
    }
};

/// Host NV12 image: a full-resolution luma (Y) plane followed by a half-height plane of interleaved
/// U, V samples (one pair per 2x2 pixel block). Tightly packed: the pitch equals the width.
struct ImageNv12 {
    Size size;
    std::vector<std::uint8_t> data;

    ImageNv12() = default;
    explicit ImageNv12(Size s);

    [[nodiscard]] std::span<std::uint8_t> luma() noexcept { return {data.data(), size.pixels()}; }
    [[nodiscard]] std::span<const std::uint8_t> luma() const noexcept { return {data.data(), size.pixels()}; }
    [[nodiscard]] std::span<std::uint8_t> chroma() noexcept { return std::span(data).subspan(size.pixels()); }
    [[nodiscard]] std::span<const std::uint8_t> chroma() const noexcept {
        return std::span(data).subspan(size.pixels());
    }
};

[[nodiscard]] constexpr std::uint32_t packRgba(std::uint8_t r, std::uint8_t g, std::uint8_t b,
                                               std::uint8_t a = 255) noexcept {
    return static_cast<std::uint32_t>(r) | (static_cast<std::uint32_t>(g) << 8) |
           (static_cast<std::uint32_t>(b) << 16) | (static_cast<std::uint32_t>(a) << 24);
}
[[nodiscard]] constexpr std::uint8_t channel(std::uint32_t pixel, int index) noexcept {
    return static_cast<std::uint8_t>((pixel >> (8 * index)) & 0xFFu);
}

} // namespace ff
