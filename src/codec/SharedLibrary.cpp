#include "codec/SharedLibrary.h"

#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ff::codec {

SharedLibrary::SharedLibrary(std::initializer_list<const char*> names) {
    std::string tried;
    for (const char* candidate : names) {
#ifdef _WIN32
        handle_ = reinterpret_cast<void*>(LoadLibraryA(candidate));
#else
        handle_ = dlopen(candidate, RTLD_NOW | RTLD_LOCAL);
#endif
        if (handle_ != nullptr) {
            name_ = candidate;
            return;
        }
        tried += tried.empty() ? candidate : std::string(", ") + candidate;
    }
    throw CodecUnavailable("Cannot load " + tried + " (is an NVIDIA driver installed?)");
}

SharedLibrary::~SharedLibrary() {
    if (handle_ != nullptr) {
#ifdef _WIN32
        FreeLibrary(reinterpret_cast<HMODULE>(handle_));
#else
        dlclose(handle_);
#endif
    }
}

SharedLibrary::SharedLibrary(SharedLibrary&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)), name_(std::move(other.name_)) {}

SharedLibrary& SharedLibrary::operator=(SharedLibrary&& other) noexcept {
    if (this != &other) {
        std::swap(handle_, other.handle_);
        std::swap(name_, other.name_);
    }
    return *this;
}

void* SharedLibrary::symbol(const char* symbolName) const {
#ifdef _WIN32
    void* address = reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(handle_), symbolName));
#else
    void* address = dlsym(handle_, symbolName);
#endif
    if (address == nullptr) {
        throw CodecUnavailable(std::string(symbolName) + " not found in " + name_);
    }
    return address;
}

} // namespace ff::codec
