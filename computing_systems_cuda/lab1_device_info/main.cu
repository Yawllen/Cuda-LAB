#include <cuda_runtime.h>

#include <cstdint>
#include <iostream>

#if defined(_MSC_VER)
#pragma execution_character_set("utf-8")
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

int main() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    int deviceCount = 0;
    const cudaError_t countResult = cudaGetDeviceCount(&deviceCount);
    if (countResult == cudaErrorNoDevice || (countResult == cudaSuccess && deviceCount == 0)) {
        std::cout << "CUDA-устройства не найдены.\n";
        return 0;
    }
    if (countResult != cudaSuccess) {
        std::cerr << "Не удалось получить количество CUDA-устройств: "
                  << cudaGetErrorString(countResult) << '\n';
        return 1;
    }

    std::cout << "Найдено CUDA-устройств: " << deviceCount << "\n\n";
    for (int deviceIndex = 0; deviceIndex < deviceCount; ++deviceIndex) {
        cudaDeviceProp properties{};
        const cudaError_t propertiesResult = cudaGetDeviceProperties(&properties, deviceIndex);
        if (propertiesResult != cudaSuccess) {
            std::cerr << "Не удалось получить свойства устройства " << deviceIndex << ": "
                      << cudaGetErrorString(propertiesResult) << '\n';
            return 1;
        }

        const std::uint64_t memoryMiB =
            static_cast<std::uint64_t>(properties.totalGlobalMem) / (1024ULL * 1024ULL);
        std::cout << "Устройство " << deviceIndex << ": " << properties.name << '\n'
                  << "  Compute Capability: " << properties.major << '.' << properties.minor << '\n'
                  << "  Видеопамять: " << memoryMiB << " МиБ\n"
                  << "  Потоковых мультипроцессоров: " << properties.multiProcessorCount << '\n'
                  << "  Максимум потоков в блоке: " << properties.maxThreadsPerBlock << "\n\n";
    }

    return 0;
}
