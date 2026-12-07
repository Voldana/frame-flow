#include "codec/Bitstream.h"

#include <fstream>
#include <stdexcept>
#include <string>

namespace ff::codec {

std::vector<NalUnit> findNalUnits(std::span<const std::uint8_t> stream, VideoCodec codec) {
    std::vector<NalUnit> units;
    const std::size_t n = stream.size();
    std::size_t i = 0;
    std::size_t start = n; // Offset of the current unit's first byte; n = none yet.
    while (i + 2 < n) {
        if (stream[i] == 0 && stream[i + 1] == 0 && stream[i + 2] == 1) {
            // A 4-byte start code is a 3-byte one preceded by a zero, which belongs to the start code.
            const std::size_t codeBegin = (i > 0 && stream[i - 1] == 0) ? i - 1 : i;
            if (start < n) {
                units.push_back({start, codeBegin - start, 0});
            }
            start = i + 3;
            i += 3;
        } else {
            ++i;
        }
    }
    if (start < n) {
        units.push_back({start, n - start, 0});
    }
    for (NalUnit& unit : units) {
        if (unit.size == 0) {
            continue;
        }
        const std::uint8_t header = stream[unit.offset];
        unit.type = codec == VideoCodec::H264 ? (header & 0x1F) : ((header >> 1) & 0x3F);
    }
    return units;
}

bool isKeyFrame(const NalUnit& unit, VideoCodec codec) noexcept {
    if (codec == VideoCodec::H264) {
        return unit.type == 5; // IDR slice.
    }
    return unit.type >= 16 && unit.type <= 21; // IRAP pictures (BLA, IDR, CRA).
}

bool isPictureData(const NalUnit& unit, VideoCodec codec) noexcept {
    if (codec == VideoCodec::H264) {
        return unit.type >= 1 && unit.type <= 5;
    }
    return unit.type <= 31; // VCL NAL units.
}

std::vector<std::uint8_t> readFile(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("Cannot open '" + path.string() + "'");
    }
    const auto size = static_cast<std::size_t>(file.tellg());
    std::vector<std::uint8_t> data(size);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("Cannot read '" + path.string() + "'");
    }
    return data;
}

void writeFile(const std::filesystem::path& path, std::span<const std::uint8_t> data) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file || !file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()))) {
        throw std::runtime_error("Cannot write '" + path.string() + "'");
    }
}

} // namespace ff::codec
