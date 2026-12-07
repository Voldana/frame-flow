#include "core/Image.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <stdexcept>
#include <string>

namespace ff {

const char* codecName(VideoCodec codec) noexcept {
    return codec == VideoCodec::H264 ? "H.264" : "HEVC";
}

std::optional<VideoCodec> codecFromPath(const std::filesystem::path& path) {
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (extension == ".h264" || extension == ".264") {
        return VideoCodec::H264;
    }
    if (extension == ".hevc" || extension == ".h265" || extension == ".265") {
        return VideoCodec::HEVC;
    }
    return std::nullopt;
}

std::optional<Size> parseSize(std::string_view text) {
    const auto x = text.find('x');
    if (x == std::string_view::npos) {
        return std::nullopt;
    }
    Size size;
    const auto parse = [](std::string_view part, int& out) {
        const auto [ptr, ec] = std::from_chars(part.data(), part.data() + part.size(), out);
        return ec == std::errc{} && ptr == part.data() + part.size() && out > 0;
    };
    if (!parse(text.substr(0, x), size.width) || !parse(text.substr(x + 1), size.height)) {
        return std::nullopt;
    }
    return size;
}

ImageRgba::ImageRgba(Size s) : size(s), pixels(s.pixels()) {
    if (!s.valid()) {
        throw std::invalid_argument("ImageRgba: size must be positive");
    }
}

ImageNv12::ImageNv12(Size s) : size(s), data(s.pixels() + s.pixels() / 2) {
    if (!s.valid() || !s.even()) {
        throw std::invalid_argument("ImageNv12: size must be positive and even");
    }
}

} // namespace ff
