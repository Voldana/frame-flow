#include "core/Motion.h"

#include <algorithm>
#include <climits>
#include <numeric>
#include <stdexcept>

namespace ff {
namespace {

/// 3x3 erosion (min) or dilation (max); cells outside the grid count as background.
std::vector<std::uint8_t> morphology(const std::vector<std::uint8_t>& in, Size grid, bool erode) {
    std::vector<std::uint8_t> out(in.size());
    for (int y = 0; y < grid.height; ++y) {
        for (int x = 0; x < grid.width; ++x) {
            bool all = true;
            bool any = false;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = x + dx;
                    const int ny = y + dy;
                    const bool set = nx >= 0 && ny >= 0 && nx < grid.width && ny < grid.height &&
                                     in[static_cast<std::size_t>(ny * grid.width + nx)] != 0;
                    all = all && set;
                    any = any || set;
                }
            }
            out[static_cast<std::size_t>(y * grid.width + x)] = (erode ? all : any) ? 1 : 0;
        }
    }
    return out;
}

int findRoot(std::vector<int>& parent, int x) {
    while (parent[static_cast<std::size_t>(x)] != x) {
        x = parent[static_cast<std::size_t>(x)];
    }
    return x;
}

} // namespace

void sortBoxes(std::vector<MotionBox>& boxes) {
    std::sort(boxes.begin(), boxes.end(), [](const MotionBox& a, const MotionBox& b) {
        return a.y != b.y ? a.y < b.y : (a.x != b.x ? a.x < b.x : a.areaCells < b.areaCells);
    });
}

MotionDetectorCpu::MotionDetectorCpu(Size frame, const MotionParams& params)
    : params_(params), frame_(frame), grid_{frame.width / params.cell, frame.height / params.cell} {
    if (params.cell < 1 || !grid_.valid()) {
        throw std::invalid_argument("MotionDetector: the frame must be at least one cell");
    }
    mean_.resize(grid_.pixels());
    variance_.resize(grid_.pixels());
    foregroundFrames_.resize(grid_.pixels());
    mask_.resize(grid_.pixels());
}

std::vector<MotionBox> MotionDetectorCpu::detect(const ImageNv12& frame) {
    if (!(frame.size == frame_)) {
        throw std::invalid_argument("MotionDetector: frame size does not match");
    }
    const int cell = params_.cell;
    const auto luma = frame.luma();
    const bool warmup = frames_ < params_.warmupFrames;
    std::vector<std::uint8_t> raw(grid_.pixels());

    for (int gy = 0; gy < grid_.height; ++gy) {
        for (int gx = 0; gx < grid_.width; ++gx) {
            int sum = 0;
            for (int y = gy * cell; y < (gy + 1) * cell; ++y) {
                for (int x = gx * cell; x < (gx + 1) * cell; ++x) {
                    sum += luma[static_cast<std::size_t>(y) * static_cast<std::size_t>(frame_.width) +
                                static_cast<std::size_t>(x)];
                }
            }
            const float value = static_cast<float>(sum) / static_cast<float>(cell * cell);
            const auto i = static_cast<std::size_t>(gy * grid_.width + gx);
            if (frames_ == 0) {
                mean_[i] = value;
                variance_[i] = params_.initialVariance;
                foregroundFrames_[i] = 0;
            }
            raw[i] = updateBackground(value, mean_[i], variance_[i], foregroundFrames_[i], params_, warmup) ? 1 : 0;
        }
    }
    ++frames_;
    mask_ = morphology(morphology(raw, grid_, true), grid_, false);

    // 8-connected components with union-find; each component's root is its smallest cell index,
    // like the GPU version.
    std::vector<int> parent(grid_.pixels());
    std::iota(parent.begin(), parent.end(), 0);
    const auto unite = [&](int a, int b) {
        const int ra = findRoot(parent, a);
        const int rb = findRoot(parent, b);
        parent[static_cast<std::size_t>(std::max(ra, rb))] = std::min(ra, rb);
    };
    for (int y = 0; y < grid_.height; ++y) {
        for (int x = 0; x < grid_.width; ++x) {
            const int i = y * grid_.width + x;
            if (mask_[static_cast<std::size_t>(i)] == 0) {
                continue;
            }
            const int neighbours[4][2] = {{-1, 0}, {-1, -1}, {0, -1}, {1, -1}};
            for (const auto& [dx, dy] : neighbours) {
                const int nx = x + dx;
                const int ny = y + dy;
                if (nx >= 0 && ny >= 0 && nx < grid_.width && mask_[static_cast<std::size_t>(ny * grid_.width + nx)]) {
                    unite(i, ny * grid_.width + nx);
                }
            }
        }
    }

    struct Extent {
        int minX = INT_MAX, minY = INT_MAX, maxX = -1, maxY = -1, area = 0;
    };
    std::vector<Extent> extents(grid_.pixels());
    for (int y = 0; y < grid_.height; ++y) {
        for (int x = 0; x < grid_.width; ++x) {
            const int i = y * grid_.width + x;
            if (mask_[static_cast<std::size_t>(i)] == 0) {
                continue;
            }
            Extent& e = extents[static_cast<std::size_t>(findRoot(parent, i))];
            e.minX = std::min(e.minX, x);
            e.minY = std::min(e.minY, y);
            e.maxX = std::max(e.maxX, x);
            e.maxY = std::max(e.maxY, y);
            ++e.area;
        }
    }

    std::vector<MotionBox> boxes;
    for (const Extent& e : extents) {
        if (e.area >= params_.minAreaCells && static_cast<int>(boxes.size()) < params_.maxBoxes) {
            boxes.push_back(
                {e.minX * cell, e.minY * cell, (e.maxX - e.minX + 1) * cell, (e.maxY - e.minY + 1) * cell, e.area});
        }
    }
    sortBoxes(boxes);
    return boxes;
}

} // namespace ff
