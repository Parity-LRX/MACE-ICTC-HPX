// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

extern "C" {
int cuLaunchKernel(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                   unsigned, void*, void**, void**);
int cuGetErrorString(int, const char**);
}

using Launch = std::tuple<uintptr_t, std::array<unsigned, 3>, unsigned, unsigned, std::vector<uint64_t>>;

class Sequence {
public:
    explicit Sequence(std::vector<Launch> launches) : launches_(std::move(launches)) {}

    void submit(const std::vector<uintptr_t>& buffers, uintptr_t stream) const {
        pybind11::gil_scoped_release release;
        std::array<uint64_t, 32> values;
        std::array<void*, 32> parameters;
        for (const auto& [function, grid, threads, shared, arguments] : launches_) {
            if (arguments.size() > parameters.size())
                throw std::runtime_error("Too many CUDA kernel arguments");
            for (std::size_t i = 0; i < arguments.size(); ++i) {
                const uint64_t value = arguments[i];
                if (value >> 63) {
                    const auto index = (value >> 56) & 0x7f;
                    values[i] = buffers.at(index) + (value & 0x00ffffffffffffff);
                } else {
                    values[i] = value;
                }
                parameters[i] = &values[i];
            }
            const int status = cuLaunchKernel(reinterpret_cast<void*>(function), grid[0], grid[1], grid[2],
                                              threads, 1, 1, shared, reinterpret_cast<void*>(stream),
                                              parameters.data(), nullptr);
            if (status) {
                const char* detail = nullptr;
                cuGetErrorString(status, &detail);
                throw std::runtime_error(detail ? detail : "CUDA kernel launch failed");
            }
        }
    }

private:
    std::vector<Launch> launches_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    pybind11::class_<Sequence>(module, "Sequence")
        .def(pybind11::init<std::vector<Launch>>())
        .def("submit", &Sequence::submit);
}
