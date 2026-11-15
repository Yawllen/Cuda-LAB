// Лабораторная №5. Моя цель — использовать texture objects для расчёта распространения тепла.
// Задаю четыре постоянных источника, читаю соседей через tex2D и обновляю поле на GPU.
// На каждом шаге меняю входной и выходной буферы местами; результат сверяю с CPU и сохраняю в PPM.
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <new>
#include <string>
#include <system_error>
#include <vector>

#include <cuda_runtime.h>

// Ограничиваю объём работы и задаю коэффициент шага 0,2 для устойчивой двумерной схемы.
constexpr int MAX_SIZE = 512;
constexpr int MAX_ITERATIONS = 1000;
constexpr float STEP_COEFFICIENT = 0.2f;
// Для моей явной схемы с четырьмя соседями выбираю коэффициент не больше 1/4: 0,2 укладывается в предел.
// Физический шаг времени и размер ячейки отдельно не задаю: это учебная дискретная модель.
constexpr float COMPARISON_TOLERANCE = 1.0e-3f;
constexpr float AMBIENT_TEMPERATURE = 20.0f;

// В sourceTemperature я задаю четыре постоянных источника; -1 обозначает обычную ячейку.
// Выбираю координаты так, чтобы источники не сливались даже на сетке 2 x 2.
__host__ __device__ float sourceTemperature(int x, int y, int size) {
    const int first = size / 4;
    const int second = (3 * size) / 4;

    if (x == first && y == first) return 100.0f;
    if (x == second && y == first) return 80.0f;
    if (x == first && y == second) return 60.0f;
    if (x == second && y == second) return 90.0f;
    return -1.0f;
}

// В updateTemperature я поручаю каждому потоку одну ячейку нового поля.
// Читаю только старое поле через текстуру, а пишу в другой буфер, чтобы потоки не мешали друг другу.
// Texture object — способ чтения существующей GPU-памяти с заданными правилами, не отдельная копия поля.
// В ту же память во время этого ядра не пишу: иначе чтение через texture cache не даёт нужной согласованности.
__global__ void updateTemperature(cudaTextureObject_t inputTexture,
                                  float* output,
                                  size_t outputPitch,
                                  int size) {
    // Получаю двумерные координаты; лишние потоки последнего блока завершаю без записи.
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= size || y >= size) return;
    // Здесь ранний выход допустим: барьеров __syncthreads в этом ядре нет.

    // Удерживаю температуру источника постоянной, для остальных ячеек считаю шаг диффузии.
    const float source = sourceTemperature(x, y, size);
    float temperature;
    if (source >= 0.0f) {
        temperature = source;
    } else {
        // Читаю центр и четырёх соседей по центрам texel; clamp ограничивает чтение на краях.
        // При normalizedCoords=0 координаты задаю в texel, а +0,5 выбирает центр ячейки.
        // Читаю значения float без цветовой нормировки и без линейной интерполяции соседей.
        const float center = tex2D<float>(inputTexture, x + 0.5f, y + 0.5f);
        const float left = tex2D<float>(inputTexture, x - 0.5f, y + 0.5f);
        const float right = tex2D<float>(inputTexture, x + 1.5f, y + 0.5f);
        const float top = tex2D<float>(inputTexture, x + 0.5f, y - 0.5f);
        const float bottom = tex2D<float>(inputTexture, x + 0.5f, y + 1.5f);
        temperature = center + STEP_COEFFICIENT * (left + right + top + bottom - 4.0f * center);
        // Источники в эту формулу не попадают: выше я сохраняю их заданную температуру на каждом шаге.
    }

    // Учитываю pitch — реальный шаг строки в байтах, который может быть больше size * sizeof(float).
    // Для смещения на y строк перехожу к char*: прибавление к float* считалось бы в элементах, не байтах.
    float* outputRow = reinterpret_cast<float*>(reinterpret_cast<char*>(output) +
                                                 static_cast<size_t>(y) * outputPitch);
    outputRow[x] = temperature;
}

// В checkCuda я проверяю CUDA-вызов и указываю операцию и код ошибки.
bool checkCuda(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return true;
    std::cerr << "Ошибка CUDA (" << operation << "), код "
              << static_cast<int>(status) << ".\n";
    return false;
}

// В writeAll я повторяю запись, пока не сохранены все байты, и обнаруживаю частичную запись.
bool writeAll(HANDLE file, const void* data, size_t byteCount) {
    const unsigned char* bytes = static_cast<const unsigned char*>(data);
    size_t writtenTotal = 0;
    while (writtenTotal < byteCount) {
        const DWORD chunk = static_cast<DWORD>(std::min(
            byteCount - writtenTotal, static_cast<size_t>(MAXDWORD)));
        DWORD written = 0;
        if (!WriteFile(file, bytes + writtenTotal, chunk, &written, nullptr) || written == 0) {
            return false;
        }
        writtenTotal += written;
    }
    return true;
}

// В writePpm я преобразую температуры в RGB и сохраняю тепловую карту в формате P6.
bool writePpm(const std::filesystem::path& path,
              const std::string& printablePath,
              const std::vector<float>& temperatures,
              int size,
              float minimum,
              float maximum) {
    // Создаю только новый файл: существующую картинку я не перезаписываю.
    HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        const DWORD error = GetLastError();
        if (error == ERROR_FILE_EXISTS || error == ERROR_ALREADY_EXISTS) {
            std::cerr << "Файл уже существует, перезапись запрещена: " << printablePath << '\n';
        } else {
            std::cerr << "Не удалось создать файл: " << printablePath << '\n';
        }
        return false;
    }

    // Записываю заголовок PPM с размером сетки и максимальным значением RGB-канала 255.
    char header[64];
    const int headerLength = std::snprintf(header, sizeof(header), "P6\n%d %d\n255\n", size, size);
    bool success = headerLength > 0 && static_cast<size_t>(headerLength) < sizeof(header) &&
                   writeAll(file, header, static_cast<size_t>(headerLength));
    unsigned char row[MAX_SIZE * 3];
    const float range = maximum - minimum;

    // Нормирую цвет по минимуму и максимуму этого запуска и записываю картинку построчно.
    // На сдаче помню: одинаковый цвет разных запусков не обязательно означает одну температуру.
    for (int y = 0; success && y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const float value = temperatures[static_cast<size_t>(y) * size + x];
            const float normalized = range > 0.0f ? (value - minimum) / range : 0.5f;
            const float red = std::clamp(1.5f * normalized - 0.5f, 0.0f, 1.0f);
            const float green = std::clamp(1.5f - 1.5f * std::fabs(2.0f * normalized - 1.0f), 0.0f, 1.0f);
            const float blue = std::clamp(1.0f - 1.5f * normalized, 0.0f, 1.0f);
            row[3 * x] = static_cast<unsigned char>(255.0f * red);
            row[3 * x + 1] = static_cast<unsigned char>(255.0f * green);
            row[3 * x + 2] = static_cast<unsigned char>(255.0f * blue);
        }
        success = writeAll(file, row, static_cast<size_t>(size) * 3);
    }

    // Проверяю закрытие файла; при ошибке удаляю только свой неполный результат.
    if (!success) std::cerr << "Ошибка записи тепловой карты: " << printablePath << '\n';
    if (!CloseHandle(file)) {
        std::cerr << "Не удалось закрыть файл тепловой карты: " << printablePath << '\n';
        success = false;
    }
    if (!success && !DeleteFileW(path.c_str())) {
        std::cerr << "Не удалось удалить неполный файл: " << printablePath << '\n';
    }
    return success;
}

// В main я выполняю одинаковые шаги диффузии на CPU и GPU и сравниваю каждую ячейку.
int main() {
    // Включаю UTF-8 для русских подсказок и путей к результатам.
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    // Храню два GPU-буфера, их шаги строк и текстуры; нулевые значения означают отсутствие ресурса.
    float* deviceFirst = nullptr;
    float* deviceSecond = nullptr;
    size_t pitchFirst = 0;
    size_t pitchSecond = 0;
    cudaTextureObject_t textureFirst = 0;
    cudaTextureObject_t textureSecond = 0;

    // В cleanupCuda я сначала уничтожаю текстуры и только затем освобождаю их GPU-память.
    // Уничтожение texture object само по себе не освобождает буфер, с которым я его связал.
    auto cleanupCuda = [&]() {
        bool success = true;
        if (textureFirst != 0) {
            if (!checkCuda(cudaDestroyTextureObject(textureFirst), "освобождение первой текстуры")) success = false;
            textureFirst = 0;
        }
        if (textureSecond != 0) {
            if (!checkCuda(cudaDestroyTextureObject(textureSecond), "освобождение второй текстуры")) success = false;
            textureSecond = 0;
        }
        if (deviceFirst != nullptr) {
            if (!checkCuda(cudaFree(deviceFirst), "освобождение первого буфера")) success = false;
            deviceFirst = nullptr;
        }
        if (deviceSecond != nullptr) {
            if (!checkCuda(cudaFree(deviceSecond), "освобождение второго буфера")) success = false;
            deviceSecond = nullptr;
        }
        return success;
    };

    // Перехватываю нехватку памяти CPU; ввожу размер сетки и число шагов в допустимых пределах.
    try {
        int size = 0;
        int iterations = 0;
        std::cout << "Введите размер квадратной сетки (2..512): ";
        if (!(std::cin >> size) || size < 2 || size > MAX_SIZE) {
            std::cerr << "Ошибка: размер сетки должен быть от 2 до 512.\n";
            return 1;
        }
        std::cout << "Введите число итераций (0..1000): ";
        if (!(std::cin >> iterations) || iterations < 0 || iterations > MAX_ITERATIONS) {
            std::cerr << "Ошибка: число итераций должно быть от 0 до 1000.\n";
            return 1;
        }

        // Создаю начальное поле 20 градусов, затем размещаю в нём четыре источника.
        // Сетка 2 x 2 целиком занята четырьмя источниками: для наблюдения диффузии выбираю сетку побольше.
        const size_t cellCount = static_cast<size_t>(size) * size;
        const size_t rowBytes = static_cast<size_t>(size) * sizeof(float);
        std::vector<float> initial(cellCount, AMBIENT_TEMPERATURE);
        std::vector<float> cpuFirst(cellCount);
        std::vector<float> cpuSecond(cellCount);
        std::vector<float> gpuResult(cellCount);
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                const float source = sourceTemperature(x, y, size);
                if (source >= 0.0f) initial[static_cast<size_t>(y) * size + x] = source;
            }
        }

        // На CPU я считаю эталон двумя буферами; соседа за границей заменяю крайней ячейкой.
        // Так я воспроизвожу clamp текстуры: за краем нет нулевой температуры и нет перехода на другой край.
        std::vector<float>* cpuInput = &cpuFirst;
        std::vector<float>* cpuOutput = &cpuSecond;
        *cpuInput = initial;
        for (int iteration = 0; iteration < iterations; ++iteration) {
            for (int y = 0; y < size; ++y) {
                const int topY = y == 0 ? 0 : y - 1;
                const int bottomY = y + 1 == size ? size - 1 : y + 1;
                for (int x = 0; x < size; ++x) {
                    const size_t index = static_cast<size_t>(y) * size + x;
                    const float source = sourceTemperature(x, y, size);
                    if (source >= 0.0f) {
                        (*cpuOutput)[index] = source;
                        continue;
                    }
                    const int leftX = x == 0 ? 0 : x - 1;
                    const int rightX = x + 1 == size ? size - 1 : x + 1;
                    const float center = (*cpuInput)[index];
                    const float left = (*cpuInput)[static_cast<size_t>(y) * size + leftX];
                    const float right = (*cpuInput)[static_cast<size_t>(y) * size + rightX];
                    const float top = (*cpuInput)[static_cast<size_t>(topY) * size + x];
                    const float bottom = (*cpuInput)[static_cast<size_t>(bottomY) * size + x];
                    // Беру 0,2 текущей температуры и по 0,2 температуры каждого из четырёх соседей.
                    (*cpuOutput)[index] = center + STEP_COEFFICIENT *
                        (left + right + top + bottom - 4.0f * center);
                }
            }
            // После полного шага меняю роли буферов; при нуле шагов оставляю начальное поле.
            std::swap(cpuInput, cpuOutput);
        }

        // Определяю путь output.ppm относительно текущего рабочего каталога.
        std::error_code pathError;
        const std::filesystem::path outputPath = std::filesystem::current_path(pathError) / L"output.ppm";
        if (pathError) {
            std::cerr << "Не удалось определить текущий каталог для сохранения файла.\n";
            return 1;
        }
        const std::string printablePath = outputPath.u8string();

        // Выбираю GPU 0 и вывожу его имя, чтобы было видно, где выполняется CUDA-часть.
        int deviceCount = 0;
        if (!checkCuda(cudaGetDeviceCount(&deviceCount), "поиск CUDA-устройств")) return 1;
        if (deviceCount == 0) {
            std::cerr << "CUDA-совместимые устройства не найдены.\n";
            return 1;
        }
        if (!checkCuda(cudaSetDevice(0), "выбор CUDA-устройства")) return 1;
        cudaDeviceProp deviceProperties{};
        if (!checkCuda(cudaGetDeviceProperties(&deviceProperties, 0), "получение свойств устройства")) return 1;
        std::cout << "Видеокарта: " << deviceProperties.name << '\n';

        // Объединяю шаги настройки в do/while(false), чтобы при ошибке выйти к общей очистке.
        int resultCode = 0;
        do {
            // Выделяю две двумерные области с выравниванием строк и переношу начальное поле в первую.
            // Второй буфер не инициализирую: каждый шаг полностью запишет его допустимые ячейки.
            if (!checkCuda(cudaMallocPitch(reinterpret_cast<void**>(&deviceFirst), &pitchFirst,
                                           rowBytes, size), "выделение первого буфера")) {
                resultCode = 1;
                break;
            }
            if (!checkCuda(cudaMallocPitch(reinterpret_cast<void**>(&deviceSecond), &pitchSecond,
                                           rowBytes, size), "выделение второго буфера")) {
                resultCode = 1;
                break;
            }
            if (!checkCuda(cudaMemcpy2D(deviceFirst, pitchFirst, initial.data(), rowBytes,
                                        rowBytes, size, cudaMemcpyHostToDevice),
                           "копирование начального поля")) {
                resultCode = 1;
                break;
            }

            // Описываю первую область как двумерный ресурс с одним float на texel.
            cudaResourceDesc resourceFirst{};
            resourceFirst.resType = cudaResourceTypePitch2D;
            resourceFirst.res.pitch2D.devPtr = deviceFirst;
            resourceFirst.res.pitch2D.desc = cudaCreateChannelDesc(32, 0, 0, 0,
                                                                    cudaChannelFormatKindFloat);
            resourceFirst.res.pitch2D.width = size;
            resourceFirst.res.pitch2D.height = size;
            resourceFirst.res.pitch2D.pitchInBytes = pitchFirst;
            // Выбираю чтение без интерполяции, координаты в texel и прижатие к границе clamp.
            cudaTextureDesc textureDescription{};
            textureDescription.addressMode[0] = cudaAddressModeClamp;
            textureDescription.addressMode[1] = cudaAddressModeClamp;
            textureDescription.filterMode = cudaFilterModePoint;
            textureDescription.readMode = cudaReadModeElementType;
            textureDescription.normalizedCoords = 0;
            // Создаю текстуру для первого буфера с теми же граничными условиями, что и на CPU.
            if (!checkCuda(cudaCreateTextureObject(&textureFirst, &resourceFirst,
                                                   &textureDescription, nullptr),
                           "создание первой текстуры")) {
                resultCode = 1;
                break;
            }

            // Вторую текстуру связываю со вторым буфером и именно его шагом строки.
            cudaResourceDesc resourceSecond = resourceFirst;
            resourceSecond.res.pitch2D.devPtr = deviceSecond;
            resourceSecond.res.pitch2D.pitchInBytes = pitchSecond;
            if (!checkCuda(cudaCreateTextureObject(&textureSecond, &resourceSecond,
                                                   &textureDescription, nullptr),
                           "создание второй текстуры")) {
                resultCode = 1;
                break;
            }

            // Согласованно храню указатель, pitch и текстуру каждого буфера; блок содержит 16 x 16 потоков.
            // Само создание текстуры не ускоряет любую задачу: выигрыш надо измерять отдельно.
            float* inputDevice = deviceFirst;
            float* outputDevice = deviceSecond;
            size_t inputPitch = pitchFirst;
            size_t outputPitch = pitchSecond;
            cudaTextureObject_t inputTexture = textureFirst;
            cudaTextureObject_t outputTexture = textureSecond;
            const dim3 threadsPerBlock(16, 16);
            const dim3 blocks((size + threadsPerBlock.x - 1) / threadsPerBlock.x,
                              (size + threadsPerBlock.y - 1) / threadsPerBlock.y);

            // На каждом шаге запускаю ядро и жду завершения, в том числе для проверки ошибок GPU.
            for (int iteration = 0; iteration < iterations; ++iteration) {
                updateTemperature<<<blocks, threadsPerBlock>>>(inputTexture, outputDevice,
                                                               outputPitch, size);
                if (!checkCuda(cudaGetLastError(), "запуск ядра")) {
                    resultCode = 1;
                    break;
                }
                if (!checkCuda(cudaDeviceSynchronize(), "завершение итерации")) {
                    resultCode = 1;
                    break;
                }
                // Меняю местами все три пары: адреса, pitch и текстуры должны относиться к одному буферу.
                // std::swap меняет роли ресурсов, а не копирует массив. После нечётного и чётного числа шагов
                // результат лежит в разных исходных буферах, но inputDevice всегда указывает на актуальный.
                std::swap(inputDevice, outputDevice);
                std::swap(inputPitch, outputPitch);
                std::swap(inputTexture, outputTexture);
            }
            if (resultCode != 0) break;

            // Забираю последний результат с учётом pitch; при нуле шагов это исходный первый буфер.
            if (!checkCuda(cudaMemcpy2D(gpuResult.data(), rowBytes, inputDevice, inputPitch,
                                        rowBytes, size, cudaMemcpyDeviceToHost),
                           "копирование результата на CPU")) {
                resultCode = 1;
                break;
            }
        } while (false);

        // Освобождаю ресурсы до обработки результата; ошибка очистки тоже означает неуспех.
        if (!cleanupCuda()) resultCode = 1;
        if (resultCode != 0) return resultCode;

        // Сверяю все ячейки с CPU, исключаю NaN/Inf и собираю минимум, максимум и среднее.
        float minimum = gpuResult[0];
        float maximum = gpuResult[0];
        double sum = 0.0;
        float maximumDifference = 0.0f;
        for (size_t index = 0; index < cellCount; ++index) {
            const float gpuValue = gpuResult[index];
            const float cpuValue = (*cpuInput)[index];
            if (!std::isfinite(gpuValue) || !std::isfinite(cpuValue)) {
                std::cerr << "Ошибка: обнаружено нечисловое значение температуры.\n";
                return 1;
            }
            minimum = std::min(minimum, gpuValue);
            maximum = std::max(maximum, gpuValue);
            sum += gpuValue;
            maximumDifference = std::max(maximumDifference, std::fabs(gpuValue - cpuValue));
        }
        // Принимаю результат только в пределах абсолютного допуска 0,001 градуса.
        // Float-арифметика CPU/GPU может округляться по-разному; совпадения всех битов я не требую.
        // Нагреватели поддерживаются извне, поэтому сохранения общей суммы температур здесь не ожидаю.
        if (maximumDifference > COMPARISON_TOLERANCE) {
            std::cerr << "Ошибка: результаты GPU и CPU различаются; максимальная разница = "
                      << maximumDifference << ".\n";
            return 1;
        }

        // Показываю статистику и максимальное расхождение, затем сохраняю карту температур.
        std::cout << std::fixed << std::setprecision(3)
                  << "Размер сетки: " << size << " x " << size << '\n'
                  << "Итераций: " << iterations << '\n'
                  << "Минимальная температура: " << minimum << '\n'
                  << "Максимальная температура: " << maximum << '\n'
                  << "Средняя температура: " << sum / cellCount << '\n'
                  << "Максимальная разница с CPU: " << maximumDifference << '\n';

        if (!writePpm(outputPath, printablePath, gpuResult, size, minimum, maximum)) return 1;
        std::cout << "Тепловая карта сохранена: " << printablePath << '\n';
        return 0;
    } catch (const std::bad_alloc&) {
        // При нехватке памяти освобождаю созданные CUDA-ресурсы и возвращаю ошибку.
        cleanupCuda();
        std::cerr << "Ошибка: недостаточно памяти для расчёта.\n";
        return 1;
    }
}
