// Лабораторная №2. Моя цель — выполнить сложение векторов параллельно на GPU.
// Готовлю данные на CPU, копирую их на GPU, запускаю ядро и сверяю каждую сумму с CPU.
// На сдаче показываю цепочку: cudaMalloc → cudaMemcpy → <<<grid, block>>> → проверка.
#define NOMINMAX
#include <windows.h>

#include <cuda_runtime.h>

#include <cstddef>
#include <iostream>
#include <new>
#include <vector>

// В addVectors я поручаю каждому CUDA-потоку сложение одной пары элементов.
// __global__ означает, что я запускаю функцию с CPU, а её экземпляры выполняются потоками GPU.
__global__ void addVectors(const int* vectorA, const int* vectorB, int* result, int size)
{
    // Получаю общий индекс из номера блока, размера блока и номера потока внутри блока.
    // threadIdx.x уникален только внутри блока; слагаемое blockIdx.x * blockDim.x различает блоки.
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    // Проверяю границу: в последнем блоке могут оказаться потоки без своего элемента.
    if (index < size) {
        // Каждый поток пишет в свой result[index], поэтому здесь мне не нужны атомики и барьер.
        result[index] = vectorA[index] + vectorB[index];
    }
}

// Через checkCuda я проверяю код API и печатаю название неудачной операции.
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

// В main я организую ввод, обмен памятью, вычисление и контроль результата.
int main()
{
    // Настраиваю русскую консоль; выбираю 256 потоков на блок и ограничиваю размер ввода.
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    constexpr int maxVectorSize = 1'000'000;
    // Выбираю 256 как размер блока, а не предел GPU и не доказанный оптимум производительности.
    constexpr int threadsPerBlock = 256;

    int* deviceA = nullptr;
    int* deviceB = nullptr;
    int* deviceResult = nullptr;
    // В freeDeviceMemory я освобождаю все созданные буферы, в том числе после ошибки.
    const auto freeDeviceMemory = [&]() {
        // Сначала вызываю cudaFree, затем учитываю прошлые ошибки: не пропускаю очистку других буферов.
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
    // В run я выполняю основные шаги; ранний выход не обходит общую очистку после try.
    const auto run = [&]() {
        // Принимаю только размер в заданном диапазоне, прежде чем выделять массивы.
        int size = 0;
        std::cout << "Введите количество элементов (от 1 до " << maxVectorSize << "): ";
        if (!(std::cin >> size) || size < 1 || size > maxVectorSize) {
            std::cerr << "Ошибка: размер должен быть целым числом от 1 до "
                      << maxVectorSize << ".\n";
            return 1;
        }

        // Проверяю наличие CUDA-устройства и выбираю первую видеокарту.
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

        // Заполняю векторы воспроизводимыми значениями, чтобы результат можно было повторить.
        // Эти std::vector находятся в памяти CPU; их адреса я не передаю ядру как адреса GPU.
        std::vector<int> vectorA(size);
        std::vector<int> vectorB(size);
        std::vector<int> result(size);
        for (int i = 0; i < size; ++i) {
            vectorA[i] = i % 100 - 50;
            vectorB[i] = (i * 3) % 100 - 50;
        }

        const std::size_t bytes = static_cast<std::size_t>(size) * sizeof(int);
        // Выделяю три GPU-буфера; размер задаю в байтах, а не в числе элементов.
        // cudaMalloc записывает адрес через void**: передаю адрес переменной-указателя с нужным приведением.
        // deviceResult не обнуляю: ядро запишет каждый допустимый элемент до чтения результата.
        if (!checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceA), bytes),
                       "cudaMalloc для первого вектора") ||
            !checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceB), bytes),
                       "cudaMalloc для второго вектора") ||
            !checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceResult), bytes),
                       "cudaMalloc для результата")) {
            return 1;
        }
        // Переношу оба входных вектора с CPU на GPU; результат ядро заполнит само.
        if (!checkCuda(cudaMemcpy(deviceA, vectorA.data(), bytes, cudaMemcpyHostToDevice),
                       "cudaMemcpy первого вектора на GPU") ||
            !checkCuda(cudaMemcpy(deviceB, vectorB.data(), bytes, cudaMemcpyHostToDevice),
                       "cudaMemcpy второго вектора на GPU")) {
            return 1;
        }

        // Округляю число блоков вверх, чтобы покрыть весь вектор, включая неполный хвост.
        // Например, для N=257 запускаю 2 блока по 256 потоков; 255 лишних отсеиваю условием index < size.
        const int blocksPerGrid = (size + threadsPerBlock - 1) / threadsPerBlock;
        // Запускаю ядро; проверяю запуск и завершение, затем забираю результат на CPU.
        // В <<<...>>> передаю число блоков и число потоков в блоке, а не размеры массивов в байтах.
        // Запуск асинхронный: cudaGetLastError проверяет ошибку запуска, cudaDeviceSynchronize ждёт GPU.
        // После ожидания копирую данные DeviceToHost, чтобы CPU мог прочитать и проверить результат.
        addVectors<<<blocksPerGrid, threadsPerBlock>>>(deviceA, deviceB, deviceResult, size);
        if (!checkCuda(cudaGetLastError(), "запуск ядра сложения") ||
            !checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize") ||
            !checkCuda(cudaMemcpy(result.data(), deviceResult, bytes, cudaMemcpyDeviceToHost),
                       "cudaMemcpy результата с GPU")) {
            return 1;
        }

        // Пересчитываю суммы на CPU. Для целых чисел требую точного совпадения каждого элемента.
        // Входные значения лежат в -50..49, сумма в -100..98: переполнения int в моих данных нет.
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

        // Показываю первые десять элементов или весь результат, если вектор короче.
        // Это только сокращённый вывод: выше я проверяю весь массив, а не первые десять сумм.
        std::cout << "Первые " << (size < 10 ? size : 10) << " элементов результата: ";
        const int displayedElements = size < 10 ? size : 10;
        for (int i = 0; i < displayedElements; ++i) {
            std::cout << result[i] << (i + 1 == displayedElements ? '\n' : ' ');
        }
        return resultsMatch ? 0 : 1;
    };

    // Перехватываю нехватку памяти CPU; освобождение GPU выполняю и при исключении.
    try {
        programResult = run();
    } catch (const std::bad_alloc&) {
        std::cerr << "Ошибка: недостаточно памяти для массивов.\n";
    }

    // Считаю работу успешной только при совпадении сумм и успешной очистке памяти.
    if (!freeDeviceMemory()) {
        programResult = 1;
    }
    if (programResult == 0 && resultsMatch) {
        std::cout << "Проверка пройдена: результаты GPU и CPU совпадают.\n";
    }
    return programResult;
}
