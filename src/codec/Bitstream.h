#pragma once

#include "core/Image.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace ff::codec {

/// One NAL unit of an Annex-B elementary stream (start code excluded).
struct NalUnit {
    std::size_t offset = 0; ///< First byte after the start code.
    std::size_t size = 0;
    int type = 0; ///< nal_unit_type: 5 bits in H.264, 6 bits in HEVC.
};

/// Splits an Annex-B stream at its 00 00 01 / 00 00 00 01 start codes.
[[nodiscard]] std::vector<NalUnit> findNalUnits(std::span<const std::uint8_t> stream, VideoCodec codec);

/// True for NAL units that start a decodable picture without earlier frames (IDR / IRAP).
[[nodiscard]] bool isKeyFrame(const NalUnit& unit, VideoCodec codec) noexcept;
/// True for NAL units that carry picture data (slices), as opposed to parameter sets or SEI.
[[nodiscard]] bool isPictureData(const NalUnit& unit, VideoCodec codec) noexcept;

[[nodiscard]] std::vector<std::uint8_t> readFile(const std::filesystem::path& path);
void writeFile(const std::filesystem::path& path, std::span<const std::uint8_t> data);

} // namespace ff::codec
