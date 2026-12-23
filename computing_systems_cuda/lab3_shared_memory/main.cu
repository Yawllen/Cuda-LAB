// Лабораторная №3. Моя цель — освоить shared memory и синхронизацию потоков блока.
// Считаю скалярное произведение: GPU суммирует произведения внутри блоков,
// а на CPU я складываю частичные суммы и сравниваю с последовательным расчётом.
#define NOMINMAX
#include <cuda_runtime.h>
#include <windows.h>

#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <new>
#include <vector>

// В dotProductKernel я свожу произведения одного блока к одной частичной сумме.

//first	Первый вектор в памяти GPU
//second	Второй вектор в памяти GPU
//partialSums	Массив частичных сумм блоков
//size - Количество элементов вектора
__global__ void dotProductKernel(const double* first, const double* second,
                                 double* partialSums, int size) {
    // Размер общей памяти я передаю третьим параметром запуска; она своя у каждого блока.
    // Shared memory доступна потокам одного блока: через неё я не обмениваюсь данными между блоками.

    //__shared__ — объявляет память, общую для потоков одного блока.
    //extern — в данном контексте обозначает динамически выделяемую shared memory, размер которой задаётся при запуске ядра.
    //double — тип хранимых элементов.
    //sharedSums[] — массив частичных результатов.
    extern __shared__ double sharedSums[];
    //Чтобы потоки могли обмениваться промежуточными результатами и суммировать их без постоянного обращения к глобальной памяти.
    // Локальный индекс используется для обращения к shared memory, глобальный — для обращения к исходным векторам.
    const int threadIndex = threadIdx.x; // Индекс потока внутри блока.
    const int index = blockIdx.x * blockDim.x + threadIndex; // Индекс элемента в глобальном массиве, соответствующий потоку.

    // Для лишних потоков записываю ноль. Не выхожу раньше: весь блок должен дойти до барьера.
    sharedSums[threadIndex] = index < size ? first[index] * second[index] : 0.0;
    __syncthreads(); // Жду, пока все потоки блока запишут свои произведения в shared memory.

    // Редукция (reduction) — преобразование множества значений в одно итоговое значение. В нашем случае это суммирование.
    // Вместо того чтобы поручить одному потоку складывать 256 чисел последовательно, мы складываем их попарно, уменьшая количество оставшихся слагаемых вдвое на каждом этапе.
    // На каждом шаге я вдвое сокращаю число слагаемых: 128, 64, ..., 1 для блока из 256 потоков.
    // Моя схема требует степени двойки в размере блока; произвольный размер без доработки не подставляю.
    // Первый барьер гарантирует, что произведения соседних потоков уже записаны перед их чтением.
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIndex < stride) {
            sharedSums[threadIndex] += sharedSums[threadIndex + stride]; //stride — расстояние между элементами, которые складываются.
        }
        // Жду весь блок, прежде чем следующий шаг начнёт читать обновлённые суммы.
        // Барьер ставлю вне if: потоки без сложения тоже участвуют в синхронизации.
        __syncthreads();
    }

    // Поручаю потоку 0 записать сумму блока в global memory; атомарные операции не нужны.
    // Каждый блок пишет в свой partialSums[blockIdx.x], поэтому блоки не спорят за один адрес.
    if (threadIndex == 0) {
        partialSums[blockIdx.x] = sharedSums[0];
    }
}

//Общее количество операций — \(O(N)\).
//Количество последовательных параллельных этапов — \(O(\log N)\).

// В main я подготавливаю векторы, запускаю редукцию и оцениваю погрешность.
int main() {
    // Настраиваю консоль и проверяю размер до выделения памяти.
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

    // Округляю число блоков вверх; для каждого блока резервирую одну частичную сумму.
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

    // Заполняю оба вектора дробными значениями по фиксированным формулам.
    for (int index = 0; index < size; ++index) {
        first[index] = static_cast<double>(index % 101 - 50) / 50.0;
        second[index] = static_cast<double>(index % 67 - 33) / 33.0;
    }

    // Получаю независимый последовательный эталон скалярного произведения на CPU.
    double cpuResult = 0.0;
    for (int index = 0; index < size; ++index) {
        cpuResult += first[index] * second[index];
    }

    // В checkCuda я проверяю CUDA-вызовы и сообщаю, какой шаг завершился ошибкой.
    auto checkCuda = [](cudaError_t status, const char* operation) {
        if (status != cudaSuccess) {
            std::cerr << "Ошибка CUDA (" << operation << "): "
                      << cudaGetErrorString(status) << "\n";
            return false;
        }
        return true;
    };

    // Убеждаюсь, что GPU доступен, и выбираю устройство 0.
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

    // В cleanup я освобождаю только те GPU-буферы, которые успел создать.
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
    // Через fail я завершаю ошибочный путь с очисткой уже выделенной памяти.
    auto fail = [&]() {
        cleanup();
        return 1;
    };

    // Выделяю на GPU два входных вектора и массив частичных сумм по числу блоков.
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

    // Копирую исходные векторы в global memory; shared memory заполнится уже в ядре.
    const std::size_t vectorBytes = static_cast<std::size_t>(size) * sizeof(double);
    if (!checkCuda(cudaMemcpy(deviceFirst, first.data(), vectorBytes, cudaMemcpyHostToDevice),
                   "копирование первого вектора на устройство")) {
        return fail();
    }
    if (!checkCuda(cudaMemcpy(deviceSecond, second.data(), vectorBytes, cudaMemcpyHostToDevice),
                   "копирование второго вектора на устройство")) {
        return fail();
    }

    // На блок выделяю 256 элементов double в shared memory; проверяю запуск и завершение.
    // Третий параметр <<<...>>> — 256 * sizeof(double) = 2048 байт на каждый блок, не на всю сетку.
    // __syncthreads согласует потоки блока; cudaDeviceSynchronize здесь позволяет CPU дождаться GPU.
    dotProductKernel<<<blockCount, threadsPerBlock,
                       threadsPerBlock * sizeof(double)>>>(
        deviceFirst, deviceSecond, devicePartialSums, size);
    if (!checkCuda(cudaGetLastError(), "запуск ядра")) {
        return fail();
    }
    if (!checkCuda(cudaDeviceSynchronize(), "ожидание завершения ядра")) {
        return fail();
    }
    // Возвращаю с GPU только частичные суммы, а не все попарные произведения.
    if (!checkCuda(cudaMemcpy(partialSums.data(), devicePartialSums,
                              static_cast<std::size_t>(blockCount) * sizeof(double),
                              cudaMemcpyDeviceToHost),
                   "копирование частичных сумм на компьютер")) {
        return fail();
    }

    // На CPU я складываю частичные суммы GPU в окончательный результат.
    // Не пытаюсь синхронизировать все блоки через __syncthreads: он этого не умеет.
    // Поэтому gpuResult содержит итог гибридного расчёта: редукция на GPU и финальная сумма на CPU.
    double gpuResult = 0.0;
    for (double partialSum : partialSums) {
        gpuResult += partialSum;
    }

    // Учитываю разный порядок сложения double: сравниваю с абсолютным и относительным допуском.
    // Даже double не делает сложение ассоциативным: (a + b) + c может отличаться от a + (b + c).
    // Абсолютный допуск нужен вблизи нуля, относительный увеличивает допуск с модулем CPU-результата.
    // Дополнительно исключаю NaN и бесконечность, которые нельзя принять за корректный результат.
    const double error = std::abs(gpuResult - cpuResult);
    constexpr double absoluteTolerance = 1e-9;
    constexpr double relativeTolerance = 1e-12;
    const double tolerance = absoluteTolerance + relativeTolerance * std::abs(cpuResult);
    const bool finiteResults = std::isfinite(cpuResult) && std::isfinite(gpuResult) &&
                               std::isfinite(error);
    const bool matches = finiteResults && error <= tolerance;

    // Вывожу оба результата, фактическую погрешность и допуск, чтобы объяснить сверку на сдаче.
    std::cout << std::setprecision(15)
              << "Результат GPU: " << gpuResult << "\n"
              << "Результат CPU: " << cpuResult << "\n"
              << "Абсолютная погрешность: " << error << "\n"
              << "Допустимая погрешность: " << tolerance << "\n"
              << (matches ? "Результаты совпадают в пределах погрешности.\n"
                          : "Ошибка: результаты не совпадают или не являются конечными.\n");

    // Возвращаю успех только при совпадении результатов и успешном освобождении памяти.
    const bool cleanupSucceeded = cleanup();
    return matches && cleanupSucceeded ? 0 : 1;
}
