// Лабораторная №2. Моя цель — выполнить сложение векторов параллельно на GPU.
// Готовлю данные на CPU, копирую их на GPU, запускаю ядро и сверяю каждую сумму с CPU.
// На сдаче показываю цепочку: cudaMalloc → cudaMemcpy → <<<grid, block>>> → проверка.
#define NOMINMAX
#include <windows.h>

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <new>
#include <vector>

// В addVectors я поручаю каждому CUDA-потоку сложение одной пары элементов.
// __global__ означает, что я запускаю функцию с CPU, а её экземпляры выполняются потоками GPU. Такая функция называется ядром (kernel).
__global__ void addVectors(const int* vectorA, const int* vectorB, int* result, int size)
{
    // Выч общий индекс из номера блока, размера блока и номера потока внутри блока.
    // threadIdx.x уникален только внутри блока; слагаемое blockIdx.x * blockDim.x различает блоки.
    //В CUDA существует иерархия:
    // Grid (сетка) — совокупность всех блоков.
    // Block (блок) — группа потоков.
    //Thread (поток) — отдельный экземпляр выполнения ядра.

    // blockIdx.x - Номер текущего блока
    //blockDim.x - Количество потоков в блоке
    // threadIdx.x - Номер потока внутри блока
    // index=2*256+10=522 - Значит, этот поток будет складывать элементы с индексом 522.
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    // Проверяю границу: в последнем блоке могут оказаться потоки без своего элемента.
    if (index < size) {
        // Каждый поток пишет в свой result[index], поэтому здесь мне не нужны атомики и барьер.
        result[index] = vectorA[index] + vectorB[index];
    }
}
//Каждый поток записывает результат в собственную ячейку массива. Конфликта записи нет.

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
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    constexpr int maxVectorSize = 1'000'000; // constexpr — значение известно на этапе компиляции и не может изменяться.
    // Выбираю 256 как размер блока, а не предел GPU и не доказанный оптимум производительности.
    constexpr int threadsPerBlock = 256;

    int* deviceA = nullptr; // Указатель на первый вектор в памяти GPU; nullptr означает, что память ещё не выделена.
    int* deviceB = nullptr; // Указатель на второй вектор в памяти GPU; nullptr означает, что память ещё не выделена.
    int* deviceResult = nullptr; // Указатель на результат в памяти GPU; nullptr означает, что память ещё не выделена.
    cudaEvent_t gpuStart = nullptr;
    cudaEvent_t gpuStop = nullptr;
    // В freeCudaResources я освобождаю события и буферы, в том числе после ошибки.
    const auto freeCudaResources = [&]() { // [&] Захват внешних переменных по ссылке
        bool success = true;
        if (gpuStop != nullptr) {
            success = checkCuda(cudaEventDestroy(gpuStop), "cudaEventDestroy для конца замера") && success;
        }
        if (gpuStart != nullptr) {
            success = checkCuda(cudaEventDestroy(gpuStart), "cudaEventDestroy для начала замера") && success;
        }
        if (deviceResult != nullptr) { // Если память была выделена, освобождаю её и проверяю код состояния.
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
        //std::vector — динамический массив C++, который самостоятельно управляет выделенной ему памятью  
        std::vector<int> vectorA(size);
        std::vector<int> vectorB(size);
        std::vector<int> result(size);
        std::vector<int> cpuResult(size);
        for (int i = 0; i < size; ++i) { //Заполняем массивы воспроизводимыми значениями.
            vectorA[i] = i % 100 - 50;
            vectorB[i] = (i * 3) % 100 - 50;
        }

        const std::size_t bytes = static_cast<std::size_t>(size) * sizeof(int); //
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
        //deviceA	Куда копируем
        //vectorA.data()	Откуда копируем
        //bytes	Сколько байтов
        //cudaMemcpyHostToDevice	Направление копирования CPU → GPU
        if (!checkCuda(cudaMemcpy(deviceA, vectorA.data(), bytes, cudaMemcpyHostToDevice),
                       "cudaMemcpy первого вектора на GPU") ||
            !checkCuda(cudaMemcpy(deviceB, vectorB.data(), bytes, cudaMemcpyHostToDevice),
                       "cudaMemcpy второго вектора на GPU")) {
            return 1;
        }

        // Округляю число блоков вверх, чтобы покрыть весь вектор, включая неполный хвост.
        // Например, для N=257 запускаю 2 блока по 256 потоков; 255 лишних отсеиваю условием index < size.
        // Расчет количества блоков: (size + threadsPerBlock - 1) / threadsPerBlock
        const int blocksPerGrid = (size + threadsPerBlock - 1) / threadsPerBlock;
        // Запускаю ядро; проверяю запуск и завершение, затем забираю результат на CPU.
        // В <<<...>>> передаю число блоков и число потоков в блоке, а не размеры массивов в байтах.
        // Запуск ядра асинхронный: cudaGetLastError проверяет ошибку запуска, cudaDeviceSynchronize ждёт GPU.
        // После ожидания копирую данные DeviceToHost, чтобы CPU мог прочитать и проверить результат.
        addVectors<<<blocksPerGrid, threadsPerBlock>>>(deviceA, deviceB, deviceResult, size);

        // Первый запуск прогревает ядро и не входит в замер.
        if (!checkCuda(cudaGetLastError(), "прогрев ядра сложения") ||
            !checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize") ||
            !checkCuda(cudaEventCreate(&gpuStart), "cudaEventCreate для начала замера") ||
            !checkCuda(cudaEventCreate(&gpuStop), "cudaEventCreate для конца замера") ||
            !checkCuda(cudaEventRecord(gpuStart), "cudaEventRecord для начала замера")) {
            return 1;
        }

        addVectors<<<blocksPerGrid, threadsPerBlock>>>(deviceA, deviceB, deviceResult, size);
        float gpuTimeMs = 0.0f;
        // События окружают только ядро. Жду второе событие, затем считываю время и копирую результат.
        if (!checkCuda(cudaGetLastError(), "запуск ядра сложения") ||
            !checkCuda(cudaEventRecord(gpuStop), "cudaEventRecord для конца замера") ||
            !checkCuda(cudaEventSynchronize(gpuStop), "ожидание ядра сложения") ||
            !checkCuda(cudaEventElapsedTime(&gpuTimeMs, gpuStart, gpuStop), "замер времени ядра") ||
            !checkCuda(cudaMemcpy(result.data(), deviceResult, bytes, cudaMemcpyDeviceToHost),
                       "cudaMemcpy результата с GPU")) {
            return 1;
        }

        // На CPU тоже измеряю только сложение и запись результата в уже выделенный массив.
        const auto cpuStart = std::chrono::steady_clock::now();
        for (int i = 0; i < size; ++i) {
            cpuResult[i] = vectorA[i] + vectorB[i];
        }
        const auto cpuStop = std::chrono::steady_clock::now();
        const double cpuTimeMs = std::chrono::duration<double, std::milli>(cpuStop - cpuStart).count();

        // Для целых чисел требую точного совпадения каждого элемента.
        // Входные значения лежат в -50..49, сумма в -100..98: переполнения int в моих данных нет.
        resultsMatch = true;
        for (int i = 0; i < size; ++i) {
            if (result[i] != cpuResult[i]) {
                std::cerr << "Ошибка: результаты GPU и CPU различаются в элементе " << i
                          << " (GPU: " << result[i] << ", CPU: " << cpuResult[i] << ").\n";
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
        if (resultsMatch) {
            std::cout << std::fixed << std::setprecision(6)
                      << "Время сложения на CPU: " << cpuTimeMs << " мс\n"
                      << "Время ядра GPU без копирования: " << gpuTimeMs << " мс\n";
            if (cpuTimeMs > 0.0 && gpuTimeMs > 0.0f) {
                std::cout << std::setprecision(3)
                          << "Ускорение вычисления (CPU / GPU): " << cpuTimeMs / gpuTimeMs << "x\n";
            } else {
                std::cout << "Ускорение не рассчитано: время ниже разрешения таймера.\n";
            }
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
    if (!freeCudaResources()) {
        programResult = 1;
    }
    if (programResult == 0 && resultsMatch) {
        std::cout << "Проверка пройдена: результаты GPU и CPU совпадают.\n";
    }
    return programResult;
}
