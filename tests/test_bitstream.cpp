#include "codec/Bitstream.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <vector>

using namespace ff;

TEST(Bitstream, SplitsAtThreeAndFourByteStartCodes) {
    // SPS (7), PPS (8), IDR slice (5), P slice (1) of an H.264 stream.
    const std::vector<std::uint8_t> stream = {0, 0, 0, 1,    0x67, 0xAA, 0xBB, 0, 0, 1, 0x68, 0xCC, 0,
                                              0, 0, 1, 0x65, 0x01, 0x02, 0x03, 0, 0, 1, 0x41, 0x09};
    const auto units = codec::findNalUnits(stream, VideoCodec::H264);
    ASSERT_EQ(units.size(), 4u);
    EXPECT_EQ(units[0].type, 7);
    EXPECT_EQ(units[0].offset, 4u);
    EXPECT_EQ(units[0].size, 3u);
    EXPECT_EQ(units[1].type, 8);
    EXPECT_EQ(units[1].size, 2u); // The leading zero of the next 4-byte start code is not payload.
    EXPECT_EQ(units[2].type, 5);
    EXPECT_EQ(units[3].type, 1);
    EXPECT_EQ(units[3].size, 2u);

    EXPECT_TRUE(codec::isKeyFrame(units[2], VideoCodec::H264));
    EXPECT_FALSE(codec::isKeyFrame(units[3], VideoCodec::H264));
    EXPECT_TRUE(codec::isPictureData(units[3], VideoCodec::H264));
    EXPECT_FALSE(codec::isPictureData(units[0], VideoCodec::H264));
}

TEST(Bitstream, ReadsHevcNalTypes) {
    // HEVC header: forbidden bit, 6-bit type, layer and temporal ids. 0x40 = VPS (32), 0x26 = IDR_W_RADL (19).
    const std::vector<std::uint8_t> stream = {0, 0, 1, 0x40, 0x01, 0, 0, 1, 0x26, 0x01, 0xAF};
    const auto units = codec::findNalUnits(stream, VideoCodec::HEVC);
    ASSERT_EQ(units.size(), 2u);
    EXPECT_EQ(units[0].type, 32);
    EXPECT_FALSE(codec::isPictureData(units[0], VideoCodec::HEVC));
    EXPECT_EQ(units[1].type, 19);
    EXPECT_TRUE(codec::isKeyFrame(units[1], VideoCodec::HEVC));
}

TEST(Bitstream, FileRoundTrip) {
    const auto path = std::filesystem::temp_directory_path() / "frameflow_bitstream_test.h264";
    const std::vector<std::uint8_t> data = {0, 0, 1, 0x67, 1, 2, 3};
    codec::writeFile(path, data);
    EXPECT_EQ(codec::readFile(path), data);
    EXPECT_THROW((void)codec::readFile(path.string() + ".missing"), std::runtime_error);
}
