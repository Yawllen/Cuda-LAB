#define NOMINMAX
#include <cuda_runtime.h>
#include <windows.h>

#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <new>
#include <vector>

__global__ void dotProductKernel(const double* first, const double* second,
                                 double* partialSums, int size) {
    extern __shared__ double sharedSums[];

    const int threadIndex = threadIdx.x;
    const int index = blockIdx.x * blockDim.x + threadIndex;

    // Потоки за пределами векторов участвуют в суммировании с нулём.
    sharedSums[threadIndex] = index < size ? first[index] * second[index] : 0.0;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIndex < stride) {
            sharedSums[threadIndex] += sharedSums[threadIndex + stride];
        }
        __syncthreads();
    }

    if (threadIndex == 0) {
        partialSums[blockIdx.x] = sharedSums[0];
    }
}

int main() {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    constexpr int maximumSize = 1'000'000;
    constexpr int threadsPerBlock = 256;

    std::cout << "Введите размер векторов (от 1 до " << maximumSize << "): ";
    int size = 0;
    if (!(std::cin >> size) || size < 1 || size > maximumSize) {
        std::cerr << "Ошибка: размер должен быть целым числом от 1 до "
                  << maximumSize << ".\n";
        return 1;
    }

    const int blockCount = (size + threadsPerBlock - 1) / threadsPerBlock;
    std::vector<double> first;
    std::vector<double> second;
    std::vector<double> partialSums;
    try {
        first.resize(static_cast<std::size_t>(size));
        second.resize(static_cast<std::size_t>(size));
        partialSums.resize(static_cast<std::size_t>(blockCount));
    } catch (const std::bad_alloc&) {
        std::cerr << "Ошибка: не удалось выделить память на компьютере.\n";
        return 1;
    }

    for (int index = 0; index < size; ++index) {
        first[index] = static_cast<double>(index % 101 - 50) / 50.0;
        second[index] = static_cast<double>(index % 67 - 33) / 33.0;
    }

    double cpuResult = 0.0;
    for (int index = 0; index < size; ++index) {
        cpuResult += first[index] * second[index];
    }

    auto checkCuda = [](cudaError_t status, const char* operation) {
        if (status != cudaSuccess) {
            std::cerr << "Ошибка CUDA (" << operation << "): "
                      << cudaGetErrorString(status) << "\n";
            return false;
        }
        return true;
    };

    int deviceCount = 0;
    if (!checkCuda(cudaGetDeviceCount(&deviceCount), "проверка устройств")) {
        return 1;
    }
    if (deviceCount == 0) {
        std::cerr << "Ошибка: CUDA-совместимое устройство не найдено.\n";
        return 1;
    }
    if (!checkCuda(cudaSetDevice(0), "выбор устройства")) {
        return 1;
    }

    double* deviceFirst = nullptr;
    double* deviceSecond = nullptr;
    double* devicePartialSums = nullptr;

    auto cleanup = [&]() {
        bool success = true;
        if (devicePartialSums != nullptr) {
            success = checkCuda(cudaFree(devicePartialSums), "освобождение частичных сумм") && success;
            devicePartialSums = nullptr;
        }
        if (deviceSecond != nullptr) {
            success = checkCuda(cudaFree(deviceSecond), "освобождение второго вектора") && success;
            deviceSecond = nullptr;
        }
        if (deviceFirst != nullptr) {
            success = checkCuda(cudaFree(deviceFirst), "освобождение первого вектора") && success;
            deviceFirst = nullptr;
        }
        return success;
    };
    auto fail = [&]() {
        cleanup();
        return 1;
    };

    if (!checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceFirst),
                              static_cast<std::size_t>(size) * sizeof(double)),
                   "выделение первого вектора")) {
        return fail();
    }
    if (!checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceSecond),
                              static_cast<std::size_t>(size) * sizeof(double)),
                   "выделение второго вектора")) {
        return fail();
    }
    if (!checkCuda(cudaMalloc(reinterpret_cast<void**>(&devicePartialSums),
                              static_cast<std::size_t>(blockCount) * sizeof(double)),
                   "выделение частичных сумм")) {
        return fail();
    }

    const std::size_t vectorBytes = static_cast<std::size_t>(size) * sizeof(double);
    if (!checkCuda(cudaMemcpy(deviceFirst, first.data(), vectorBytes, cudaMemcpyHostToDevice),
                   "копирование первого вектора на устройство")) {
        return fail();
    }
    if (!checkCuda(cudaMemcpy(deviceSecond, second.data(), vectorBytes, cudaMemcpyHostToDevice),
                   "копирование второго вектора на устройство")) {
        return fail();
    }

    dotProductKernel<<<blockCount, threadsPerBlock,
                       threadsPerBlock * sizeof(double)>>>(
        deviceFirst, deviceSecond, devicePartialSums, size);
    if (!checkCuda(cudaGetLastError(), "запуск ядра")) {
        return fail();
    }
    if (!checkCuda(cudaDeviceSynchronize(), "ожидание завершения ядра")) {
        return fail();
    }
    if (!checkCuda(cudaMemcpy(partialSums.data(), devicePartialSums,
                              static_cast<std::size_t>(blockCount) * sizeof(double),
                              cudaMemcpyDeviceToHost),
                   "копирование частичных сумм на компьютер")) {
        return fail();
    }

    double gpuResult = 0.0;
    for (double partialSum : partialSums) {
        gpuResult += partialSum;
    }

    const double error = std::abs(gpuResult - cpuResult);
    constexpr double absoluteTolerance = 1e-9;
    constexpr double relativeTolerance = 1e-12;
    const double tolerance = absoluteTolerance + relativeTolerance * std::abs(cpuResult);
    const bool finiteResults = std::isfinite(cpuResult) && std::isfinite(gpuResult) &&
                               std::isfinite(error);
    const bool matches = finiteResults && error <= tolerance;

    std::cout << std::setprecision(15)
              << "Результат GPU: " << gpuResult << "\n"
              << "Результат CPU: " << cpuResult << "\n"
              << "Абсолютная погрешность: " << error << "\n"
              << "Допустимая погрешность: " << tolerance << "\n"
              << (matches ? "Результаты совпадают в пределах погрешности.\n"
                          : "Ошибка: результаты не совпадают или не являются конечными.\n");

    const bool cleanupSucceeded = cleanup();
    return matches && cleanupSucceeded ? 0 : 1;
}
