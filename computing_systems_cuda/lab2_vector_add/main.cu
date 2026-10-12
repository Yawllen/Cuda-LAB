#define NOMINMAX
#include <windows.h>

#include <cuda_runtime.h>

#include <cstddef>
#include <iostream>
#include <new>
#include <vector>

__global__ void addVectors(const int* vectorA, const int* vectorB, int* result, int size)
{
    // Номер потока определяет индекс элемента, который он складывает.
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    // Последний блок может выйти за размер массива, поэтому лишние потоки ничего не записывают.
    if (index < size) {
        result[index] = vectorA[index] + vectorB[index];
    }
}

bool checkCuda(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess) {
        std::cerr << "Ошибка CUDA при операции " << operation
                  << ", код " << static_cast<int>(status) << ": "
                  << cudaGetErrorString(status) << ".\n";
        return false;
    }
    return true;
}

int main()
{
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    constexpr int maxVectorSize = 1'000'000;
    constexpr int threadsPerBlock = 256;

    int* deviceA = nullptr;
    int* deviceB = nullptr;
    int* deviceResult = nullptr;
    // Освобождаем все буферы, которые успели выделиться, даже если следующий шаг завершился ошибкой.
    const auto freeDeviceMemory = [&]() {
        bool success = true;
        if (deviceResult != nullptr) {
            success = checkCuda(cudaFree(deviceResult), "cudaFree для результата") && success;
            deviceResult = nullptr;
        }
        if (deviceB != nullptr) {
            success = checkCuda(cudaFree(deviceB), "cudaFree для второго вектора") && success;
            deviceB = nullptr;
        }
        if (deviceA != nullptr) {
            success = checkCuda(cudaFree(deviceA), "cudaFree для первого вектора") && success;
            deviceA = nullptr;
        }
        return success;
    };

    bool resultsMatch = false;
    int programResult = 1;
    const auto run = [&]() {
        int size = 0;
        std::cout << "Введите количество элементов (от 1 до " << maxVectorSize << "): ";
        if (!(std::cin >> size) || size < 1 || size > maxVectorSize) {
            std::cerr << "Ошибка: размер должен быть целым числом от 1 до "
                      << maxVectorSize << ".\n";
            return 1;
        }

        int deviceCount = 0;
        if (!checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount")) {
            return 1;
        }
        if (deviceCount == 0) {
            std::cerr << "Ошибка: CUDA-совместимое устройство не найдено.\n";
            return 1;
        }
        if (!checkCuda(cudaSetDevice(0), "cudaSetDevice")) {
            return 1;
        }

        std::vector<int> vectorA(size);
        std::vector<int> vectorB(size);
        std::vector<int> result(size);
        for (int i = 0; i < size; ++i) {
            vectorA[i] = i % 100 - 50;
            vectorB[i] = (i * 3) % 100 - 50;
        }

        const std::size_t bytes = static_cast<std::size_t>(size) * sizeof(int);
        // Выделяем память на GPU и копируем туда оба исходных вектора.
        if (!checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceA), bytes),
                       "cudaMalloc для первого вектора") ||
            !checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceB), bytes),
                       "cudaMalloc для второго вектора") ||
            !checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceResult), bytes),
                       "cudaMalloc для результата")) {
            return 1;
        }
        if (!checkCuda(cudaMemcpy(deviceA, vectorA.data(), bytes, cudaMemcpyHostToDevice),
                       "cudaMemcpy первого вектора на GPU") ||
            !checkCuda(cudaMemcpy(deviceB, vectorB.data(), bytes, cudaMemcpyHostToDevice),
                       "cudaMemcpy второго вектора на GPU")) {
            return 1;
        }

        const int blocksPerGrid = (size + threadsPerBlock - 1) / threadsPerBlock;
        // Каждый поток ядра вычисляет один элемент результата.
        addVectors<<<blocksPerGrid, threadsPerBlock>>>(deviceA, deviceB, deviceResult, size);
        if (!checkCuda(cudaGetLastError(), "запуск ядра сложения") ||
            !checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize") ||
            !checkCuda(cudaMemcpy(result.data(), deviceResult, bytes, cudaMemcpyDeviceToHost),
                       "cudaMemcpy результата с GPU")) {
            return 1;
        }

        // Последовательно пересчитываем сумму на CPU и сравниваем её с результатом GPU.
        resultsMatch = true;
        for (int i = 0; i < size; ++i) {
            const int cpuResult = vectorA[i] + vectorB[i];
            if (result[i] != cpuResult) {
                std::cerr << "Ошибка: результаты GPU и CPU различаются в элементе " << i
                          << " (GPU: " << result[i] << ", CPU: " << cpuResult << ").\n";
                resultsMatch = false;
                break;
            }
        }

        std::cout << "Первые " << (size < 10 ? size : 10) << " элементов результата: ";
        const int displayedElements = size < 10 ? size : 10;
        for (int i = 0; i < displayedElements; ++i) {
            std::cout << result[i] << (i + 1 == displayedElements ? '\n' : ' ');
        }
        return resultsMatch ? 0 : 1;
    };

    try {
        programResult = run();
    } catch (const std::bad_alloc&) {
        std::cerr << "Ошибка: недостаточно памяти для массивов.\n";
    }

    if (!freeDeviceMemory()) {
        programResult = 1;
    }
    if (programResult == 0 && resultsMatch) {
        std::cout << "Проверка пройдена: результаты GPU и CPU совпадают.\n";
    }
    return programResult;
}
