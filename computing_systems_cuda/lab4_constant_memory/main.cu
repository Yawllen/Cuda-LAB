// Лабораторная №4. Моя цель — применить constant memory для общей сцены из сфер.
// Копирую параметры сцены на GPU, назначаю каждому потоку пиксель и трассирую луч.
// Затем сверяю изображение с CPU и сохраняю RGB-пиксели в output.ppm без перезаписи.
#define NOMINMAX
#include <windows.h>

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <new>
#include <string>
#include <vector>

// Каждый поток GPU отвечает за вычисление цвета одного пикселя.
// Все потоки используют общие параметры сцены, которые находятся в константной памяти.

// Фиксирую размер изображения и число сфер, чтобы сцена была воспроизводимой.
constexpr int kWidth = 256;
constexpr int kHeight = 256;
constexpr int kSphereCount = 4;

// В Sphere я храню центр, радиус и цвет одной сферы; цвет задаю числами от 0 до 1.
struct Sphere {
    float x;
    float y;
    float z;
    float radius;
    float red;
    float green;
    float blue;
};

// В Pixel я храню три байта RGB; такой порядок напрямую подходит для файла PPM P6.
struct Pixel {
    unsigned char red;
    unsigned char green;
    unsigned char blue;
};

static_assert(sizeof(Pixel) == 3, "Для PPM пиксель должен занимать три байта"); // Проверяю, что компилятор не вставляет выравнивание между полями структуры.

// Размещаю сцену в constant memory: все потоки читают одни и те же параметры сфер.
// __constant__ задаёт память устройства, а не просто C++ const; из ядра я её не изменяю.
// Параметры загружаю с CPU до запуска. Это не shared memory: сцена доступна разным блокам.
// Одинаковые адреса чтения внутри warp подходят для рассылки из constant cache;
// при разных адресах выигрыш не гарантирован, поэтому не называю любую такую память быстрее global.
__constant__ Sphere constantSpheres[kSphereCount]; //Это специальная область памяти GPU, предназначенная для данных, которые вычислительные ядра только читают.


// В tracePixel я считаю цвет одного пикселя; одну и ту же функцию вызываю с CPU и GPU.
// __host__ __device__ создаёт CPU- и GPU-варианты функции, а не переносит вычисления между ними.
__host__ __device__ Pixel tracePixel(int x, int y, int width, int height,
                                     const Sphere* spheres, int sphereCount) {
    // Перевожу центр пикселя в координаты сцены и направляю ортографический луч вдоль +Z.
    // У моих лучей одинаковое направление (0, 0, 1), меняется начало: перспективы здесь нет.

    //Преобразуем координаты изображения в координаты трёхмерной сцены.
    const float u = (static_cast<float>(x) + 0.5f - width * 0.5f) / (height * 0.5f); 
    const float v = (height * 0.5f - static_cast<float>(y) - 0.5f) / (height * 0.5f);
    const float originX = u;
    const float originY = v;
    constexpr float originZ = -3.0f;
    constexpr float lightX = -0.436435f;
    constexpr float lightY = 0.872871f;
    constexpr float lightZ = -0.218218f;

    // Пока пересечений нет; дальше я сохраняю только ближайшее попадание перед камерой.
    float closest = 1.0e20f; // Бесконечность, чтобы любое пересечение было ближе.
    int hitIndex = -1; // Индекс сферы, в которую попал луч; -1 означает промах
    float hitX = 0.0f; // Координаты точки пересечения луча с ближайшей сферой в локальной системе координат сферы.
    float hitY = 0.0f;
    float hitZ = 0.0f;

    // Для каждой сферы решаю уравнение пересечения; отрицательный дискриминант означает промах. 
    // Уравнение сферы: (x - cx)^2 + (y - cy)^2 + (z - cz)^2 = r^2, где (cx, cy, cz) — центр сферы, r — радиус.
    // Уравнение луча: (x, y, z) = (ox, oy, oz) + t * (dx, dy, dz), где (ox, oy, oz) — начало луча, (dx, dy, dz) — направление луча (единичная длина), t >= 0.
    // Подставляю уравнение луча в уравнение сферы и получаю квадратное уравнение относительно t: t^2 + 2 * halfB * t + c = 0, где halfB = (oz - cz), c = (ox - cx)^2 + (oy - cy)^2 + (oz - cz)^2 - r^2.
    // Решаю квадратное уравнение через дискриминант: discriminant = halfB^2 - c. Если discriminant < 0, то пересечения нет.
    // Если discriminant >= 0, то есть два корня: t1 = -halfB - sqrt(discriminant), t2 = -halfB + sqrt(discriminant). 
    // Беру ближайший положительный корень, который находится перед камерой (t > 0.001f).
    for (int i = 0; i < sphereCount; ++i) {
        const Sphere sphere = spheres[i];
        const float offsetX = originX - sphere.x;
        const float offsetY = originY - sphere.y;
        const float offsetZ = originZ - sphere.z;
        const float halfB = offsetZ;
        // Подставляю луч в уравнение сферы: t*t + 2*halfB*t + c = 0, так как направление единичное.
        const float c = offsetX * offsetX + offsetY * offsetY + offsetZ * offsetZ - sphere.radius * sphere.radius;
        const float discriminant = halfB * halfB - c;
        if (discriminant < 0.0f) {
            continue;
        }

        // Проверяю сначала ближний корень, затем дальний; отбрасываю пересечения позади луча.
        // Дальний корень нужен, если ближний не проходит порог; closest обеспечивает перекрытие сфер.
        const float root = sqrtf(discriminant);
        float distance = -halfB - root;
        if (distance <= 0.001f) {
            distance = -halfB + root;
        }
        if (distance > 0.001f && distance < closest) {
            closest = distance;
            hitIndex = i;
            hitX = originX - sphere.x;
            hitY = originY - sphere.y;
            hitZ = originZ + distance - sphere.z;
        }
    }

    // При промахе рисую градиент фона; при попадании вычисляю освещение поверхности. Если луч не попал ни в одну сферу, рисуем градиентный фон.
    float red;
    float green;
    float blue;
    if (hitIndex < 0) {
        const float blend = 0.5f * (v + 1.0f);
        red = 0.08f + 0.12f * blend;
        green = 0.10f + 0.20f * blend;
        blue = 0.16f + 0.34f * blend;
    } else {
        // Нормализую нормаль и нахожу освещение через скалярное произведение с направлением света.
        // Нормаль — вектор, перпендикулярный поверхности объекта. У сферы он направлен от центра к точке пересечения.
        // Отрицательное освещение обрезаю до нуля; 0,15 оставляю как фоновую составляющую.
        // Вторичные лучи не пускаю: отражения и тени от других сфер здесь не рассчитываю.
        const Sphere sphere = spheres[hitIndex];
        const float inverseLength = 1.0f / sqrtf(hitX * hitX + hitY * hitY + hitZ * hitZ);
        const float diffuse = fmaxf((hitX * lightX + hitY * lightY + hitZ * lightZ) * inverseLength, 0.0f);
        const float illumination = 0.15f + 0.85f * diffuse;
        red = sphere.red * illumination;
        green = sphere.green * illumination;
        blue = sphere.blue * illumination;
    }
    
    // Преобразование цвета в RGB
    // fmaxf Ограничиваю цвет диапазоном 0..1, затем округляю каждый канал до байта 0..255.
    red = fminf(fmaxf(red, 0.0f), 1.0f);
    green = fminf(fmaxf(green, 0.0f), 1.0f);
    blue = fminf(fmaxf(blue, 0.0f), 1.0f);
    return {static_cast<unsigned char>(red * 255.0f + 0.5f),
            static_cast<unsigned char>(green * 255.0f + 0.5f),
            static_cast<unsigned char>(blue * 255.0f + 0.5f)};
}

// В renderKernel я распределяю двумерное изображение между потоками GPU.
__global__ void renderKernel(Pixel* pixels, int width, int height) {
    // Получаю координаты пикселя и проверяю границы перед записью в линейный массив.
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        // Перевожу координаты в линейный адрес y * width + x; каждый поток пишет отдельный пиксель.
        pixels[y * width + x] = tracePixel(x, y, width, height, constantSpheres, kSphereCount);
    }
}

// В checkCuda я связываю сообщение CUDA с операцией, которая завершилась ошибкой.
bool checkCuda(cudaError_t result, const char* operation) {
    if (result == cudaSuccess) {
        return true;
    }
    std::cerr << "Ошибка CUDA: " << operation << ": " << cudaGetErrorString(result) << '\n';
    return false;
}

// В renderOnGpu я выделяю память, передаю сцену, запускаю отрисовку и возвращаю пиксели.
bool renderOnGpu(const Sphere* spheres, Pixel* pixels, std::size_t pixelCount) {
    Pixel* devicePixels = nullptr;
    bool success = checkCuda(cudaMalloc(reinterpret_cast<void**>(&devicePixels), pixelCount * sizeof(Pixel)),
                             "выделение памяти для изображения");
    if (success) {
        // Через cudaMemcpyToSymbol копирую сцену в constantSpheres, а не в обычный GPU-буфер.
        // Для самого символа constantSpheres я не вызываю cudaMalloc/cudaFree: его создаёт CUDA.
        success = checkCuda(cudaMemcpyToSymbol(constantSpheres, spheres, sizeof(Sphere) * kSphereCount),
                            "копирование сфер в константную память");
    }
    if (success) {
        // Выбираю блок 16 x 16 и округляю сетку блоков вверх по обеим осям.
        // 16 x 16 — 256 потоков в блоке, не 16; изображение 256 x 256 покрываю сеткой 16 x 16 блоков.
        const dim3 block(16, 16);
        const dim3 grid((kWidth + block.x - 1) / block.x, (kHeight + block.y - 1) / block.y);
        renderKernel<<<grid, block>>>(devicePixels, kWidth, kHeight);
        success = checkCuda(cudaGetLastError(), "запуск ядра трассировки");
    }
    if (success) {
        // Дожидаюсь завершения ядра, чтобы обнаружить и ошибки выполнения на GPU.
        success = checkCuda(cudaDeviceSynchronize(), "ожидание завершения ядра");
    }
    if (success) {
        // Возвращаю готовое изображение с GPU в переданный CPU-буфер.
        success = checkCuda(cudaMemcpy(pixels, devicePixels, pixelCount * sizeof(Pixel), cudaMemcpyDeviceToHost),
                            "копирование изображения с GPU");
    }
    // Освобождаю GPU-буфер и на успешном, и на ошибочном пути.
    if (devicePixels != nullptr && !checkCuda(cudaFree(devicePixels), "освобождение памяти GPU")) {
        success = false;
    }
    return success;
}

// В writeAll я дописываю все байты, даже если один вызов WriteFile записал только часть.
bool writeAll(HANDLE file, const void* data, std::size_t size) {
    const char* bytes = static_cast<const char*>(data);
    while (size > 0) {
        const DWORD chunkSize = static_cast<DWORD>(size > MAXDWORD ? MAXDWORD : size);
        DWORD written = 0;
        if (!WriteFile(file, bytes, chunkSize, &written, nullptr)) {
            std::cerr << "Ошибка записи PPM (код Windows " << GetLastError() << ")\n";
            return false;
        }
        if (written == 0) {
            std::cerr << "Ошибка записи PPM: записано 0 байт.\n";
            return false;
        }
        bytes += written;
        size -= written;
    }
    return true;
}

// В writePpm я сохраняю изображение и не разрешаю затирать существующий файл.
bool writePpm(const std::filesystem::path& path, const Pixel* pixels, std::size_t pixelCount) {
    // Формирую P6: текстовый заголовок, затем непрерывные байты RGB всех пикселей.
    const std::string header = "P6\n" + std::to_string(kWidth) + " " + std::to_string(kHeight) + "\n255\n";
    // CREATE_NEW даёт мне атомарный отказ при существующем файле; W поддерживает русский путь.
    HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        const DWORD error = GetLastError();
        if (error == ERROR_FILE_EXISTS || error == ERROR_ALREADY_EXISTS) {
            std::cerr << "Файл уже существует, перезапись запрещена: " << path.u8string() << '\n';
        } else {
            std::cerr << "Не удалось создать PPM (код Windows " << error << "): " << path.u8string() << '\n';
        }
        return false;
    }

    // Записываю заголовок и пиксели, проверяю сброс данных и закрытие дескриптора.
    bool success = writeAll(file, header.data(), header.size()) &&
                   writeAll(file, pixels, pixelCount * sizeof(Pixel));
    if (success && !FlushFileBuffers(file)) {
        std::cerr << "Не удалось завершить запись PPM (код Windows " << GetLastError() << ")\n";
        success = false;
    }
    if (!CloseHandle(file)) {
        std::cerr << "Не удалось закрыть PPM (код Windows " << GetLastError() << ")\n";
        success = false;
    }
    // При ошибке удаляю только созданный мной неполный файл.
    if (!success && !DeleteFileW(path.c_str())) {
        std::cerr << "Не удалось удалить неполный файл PPM (код Windows " << GetLastError() << ")\n";
    }
    return success;
}

// В main я задаю сцену, получаю две картинки, сверяю их и сохраняю результат GPU.
int main() {
    // Проверяю настройку UTF-8, чтобы путь и сообщения читались правильно.
    if (!SetConsoleOutputCP(CP_UTF8)) {
        std::cerr << "Не удалось настроить консоль для UTF-8.\n";
        return 1;
    }

    // Задаю четыре сферы: координаты центра, радиус и три компоненты цвета.
    constexpr Sphere spheres[kSphereCount] = {
        {-0.48f, -0.18f, 0.00f, 0.52f, 0.90f, 0.22f, 0.16f},
        {0.48f, -0.16f, 0.15f, 0.48f, 0.18f, 0.48f, 0.92f},
        {0.00f, 0.48f, 0.35f, 0.38f, 0.98f, 0.72f, 0.15f},
        {0.02f, -0.52f, 0.55f, 0.30f, 0.34f, 0.82f, 0.38f}
    };
    constexpr std::size_t pixelCount = static_cast<std::size_t>(kWidth) * kHeight;

    // Выделяю CPU-буферы внутри try, чтобы обработать нехватку памяти.
    try {
        std::vector<Pixel> cpuPixels(pixelCount);
        std::vector<Pixel> gpuPixels(pixelCount);

        // На CPU я последовательно считаю контрольную картинку той же функцией tracePixel.
        // Эта сверка проверяет согласованность CPU/GPU, но общую ошибку геометрии в tracePixel не исключает.
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                cpuPixels[static_cast<std::size_t>(y) * kWidth + x] =
                    tracePixel(x, y, kWidth, kHeight, spheres, kSphereCount);
            }
        }

        // Выбираю доступный GPU и вызываю полный цикл отрисовки на нём.
        int deviceCount = 0;
        if (!checkCuda(cudaGetDeviceCount(&deviceCount), "поиск CUDA-устройства")) {
            return 1;
        }
        if (deviceCount == 0) {
            std::cerr << "CUDA-устройство не найдено.\n";
            return 1;
        }
        if (!checkCuda(cudaSetDevice(0), "выбор CUDA-устройства")) {
            return 1;
        }
        if (!renderOnGpu(spheres, gpuPixels.data(), pixelCount)) {
            return 1;
        }

        int maximumDifference = 0;
        std::size_t pixelsOutsideTolerance = 0;
        // Сверяю каждый RGB-канал; допускаю разницу округления CPU/GPU в один уровень из 255.
        for (std::size_t i = 0; i < pixelCount; ++i) {
            const int redDifference = std::abs(static_cast<int>(cpuPixels[i].red) - gpuPixels[i].red);
            const int greenDifference = std::abs(static_cast<int>(cpuPixels[i].green) - gpuPixels[i].green);
            const int blueDifference = std::abs(static_cast<int>(cpuPixels[i].blue) - gpuPixels[i].blue);
            int pixelDifference = redDifference;
            if (greenDifference > pixelDifference) pixelDifference = greenDifference;
            if (blueDifference > pixelDifference) pixelDifference = blueDifference;
            if (pixelDifference > maximumDifference) {
                maximumDifference = pixelDifference;
            }
            if (pixelDifference > 1) {
                ++pixelsOutsideTolerance;
            }
        }
        // Не сохраняю картинку как успешный результат, если хотя бы пиксель вышел за допуск.
        std::cout << "Проверка CPU и GPU: максимальная разница " << maximumDifference
                  << " из 255, пикселей за допуском ±1: " << pixelsOutsideTolerance << '\n';
        if (pixelsOutsideTolerance != 0) {
            std::cerr << "Результат GPU не совпал с контрольным изображением CPU.\n";
            return 1;
        }

        // Сохраняю output.ppm в текущем рабочем каталоге и вывожу его полный путь.
        std::error_code pathError;
        const std::filesystem::path outputPath = std::filesystem::current_path(pathError) / L"output.ppm";
        if (pathError) {
            std::cerr << "Не удалось определить текущий каталог (код " << pathError.value() << ").\n";
            return 1;
        }
        if (!writePpm(outputPath, gpuPixels.data(), pixelCount)) {
            return 1;
        }

        std::cout << "Изображение: " << kWidth << "x" << kHeight << "\n"
                  << "Количество сфер: " << kSphereCount << "\n"
                  << "Файл: " << outputPath.u8string() << '\n';
        return 0;
    } catch (const std::bad_alloc&) {
        std::cerr << "Недостаточно памяти для изображений.\n";
        return 1;
    }
}
