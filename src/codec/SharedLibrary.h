#pragma once

#include <initializer_list>
#include <stdexcept>
#include <string>

namespace ff::codec {

/// Thrown when NVDEC or NVENC is not available (no NVIDIA driver, or an unsupported GPU).
class CodecUnavailable : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// A dynamically loaded library (LoadLibrary / dlopen). The NVIDIA codec libraries ship with the
/// driver, not the CUDA toolkit, so they are loaded at run time instead of linked. Move-only.
class SharedLibrary {
public:
    SharedLibrary() = default;
    /// Tries each name in turn. Throws CodecUnavailable if none can be loaded.
    explicit SharedLibrary(std::initializer_list<const char*> names);
    ~SharedLibrary();
    SharedLibrary(const SharedLibrary&) = delete;
    SharedLibrary& operator=(const SharedLibrary&) = delete;
    SharedLibrary(SharedLibrary&& other) noexcept;
    SharedLibrary& operator=(SharedLibrary&& other) noexcept;

    /// Address of an exported symbol; throws CodecUnavailable if it is missing.
    [[nodiscard]] void* symbol(const char* name) const;

    template <typename Function> [[nodiscard]] Function* function(const char* name) const {
        return reinterpret_cast<Function*>(symbol(name));
    }

    [[nodiscard]] const std::string& name() const noexcept { return name_; }

private:
    void* handle_ = nullptr;
    std::string name_;
};

} // namespace ff::codec
