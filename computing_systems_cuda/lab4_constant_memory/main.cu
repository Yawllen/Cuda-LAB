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

constexpr int kWidth = 256;
constexpr int kHeight = 256;
constexpr int kSphereCount = 4;

struct Sphere {
    float x;
    float y;
    float z;
    float radius;
    float red;
    float green;
    float blue;
};

struct Pixel {
    unsigned char red;
    unsigned char green;
    unsigned char blue;
};

static_assert(sizeof(Pixel) == 3, "Для PPM пиксель должен занимать три байта");

// Сцена хранится в общей для потоков CUDA константной памяти.
__constant__ Sphere constantSpheres[kSphereCount];

__host__ __device__ Pixel tracePixel(int x, int y, int width, int height,
                                     const Sphere* spheres, int sphereCount) {
    // Ортографический луч для пикселя идёт вдоль оси Z.
    const float u = (static_cast<float>(x) + 0.5f - width * 0.5f) / (height * 0.5f);
    const float v = (height * 0.5f - static_cast<float>(y) - 0.5f) / (height * 0.5f);
    const float originX = u;
    const float originY = v;
    constexpr float originZ = -3.0f;
    constexpr float lightX = -0.436435f;
    constexpr float lightY = 0.872871f;
    constexpr float lightZ = -0.218218f;

    float closest = 1.0e20f;
    int hitIndex = -1;
    float hitX = 0.0f;
    float hitY = 0.0f;
    float hitZ = 0.0f;

    // Дискриминант уравнения луча со сферой находит ближайшее пересечение.
    for (int i = 0; i < sphereCount; ++i) {
        const Sphere sphere = spheres[i];
        const float offsetX = originX - sphere.x;
        const float offsetY = originY - sphere.y;
        const float offsetZ = originZ - sphere.z;
        const float halfB = offsetZ;
        const float c = offsetX * offsetX + offsetY * offsetY + offsetZ * offsetZ - sphere.radius * sphere.radius;
        const float discriminant = halfB * halfB - c;
        if (discriminant < 0.0f) {
            continue;
        }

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

    float red;
    float green;
    float blue;
    if (hitIndex < 0) {
        const float blend = 0.5f * (v + 1.0f);
        red = 0.08f + 0.12f * blend;
        green = 0.10f + 0.20f * blend;
        blue = 0.16f + 0.34f * blend;
    } else {
        // Цвет сферы умножается на фоновую и направленную составляющие света.
        const Sphere sphere = spheres[hitIndex];
        const float inverseLength = 1.0f / sqrtf(hitX * hitX + hitY * hitY + hitZ * hitZ);
        const float diffuse = fmaxf((hitX * lightX + hitY * lightY + hitZ * lightZ) * inverseLength, 0.0f);
        const float illumination = 0.15f + 0.85f * diffuse;
        red = sphere.red * illumination;
        green = sphere.green * illumination;
        blue = sphere.blue * illumination;
    }

    red = fminf(fmaxf(red, 0.0f), 1.0f);
    green = fminf(fmaxf(green, 0.0f), 1.0f);
    blue = fminf(fmaxf(blue, 0.0f), 1.0f);
    return {static_cast<unsigned char>(red * 255.0f + 0.5f),
            static_cast<unsigned char>(green * 255.0f + 0.5f),
            static_cast<unsigned char>(blue * 255.0f + 0.5f)};
}

__global__ void renderKernel(Pixel* pixels, int width, int height) {
    // Каждый CUDA-поток отвечает за свой пиксель изображения.
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        pixels[y * width + x] = tracePixel(x, y, width, height, constantSpheres, kSphereCount);
    }
}

bool checkCuda(cudaError_t result, const char* operation) {
    if (result == cudaSuccess) {
        return true;
    }
    std::cerr << "Ошибка CUDA: " << operation << ": " << cudaGetErrorString(result) << '\n';
    return false;
}

bool renderOnGpu(const Sphere* spheres, Pixel* pixels, std::size_t pixelCount) {
    Pixel* devicePixels = nullptr;
    bool success = checkCuda(cudaMalloc(reinterpret_cast<void**>(&devicePixels), pixelCount * sizeof(Pixel)),
                             "выделение памяти для изображения");
    if (success) {
        // Передаём сцену с CPU в символ константной памяти устройства.
        success = checkCuda(cudaMemcpyToSymbol(constantSpheres, spheres, sizeof(Sphere) * kSphereCount),
                            "копирование сфер в константную память");
    }
    if (success) {
        const dim3 block(16, 16);
        const dim3 grid((kWidth + block.x - 1) / block.x, (kHeight + block.y - 1) / block.y);
        renderKernel<<<grid, block>>>(devicePixels, kWidth, kHeight);
        success = checkCuda(cudaGetLastError(), "запуск ядра трассировки");
    }
    if (success) {
        success = checkCuda(cudaDeviceSynchronize(), "ожидание завершения ядра");
    }
    if (success) {
        success = checkCuda(cudaMemcpy(pixels, devicePixels, pixelCount * sizeof(Pixel), cudaMemcpyDeviceToHost),
                            "копирование изображения с GPU");
    }
    if (devicePixels != nullptr && !checkCuda(cudaFree(devicePixels), "освобождение памяти GPU")) {
        success = false;
    }
    return success;
}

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

bool writePpm(const std::filesystem::path& path, const Pixel* pixels, std::size_t pixelCount) {
    // P6 хранит заголовок и затем непрерывные байты RGB для всех пикселей.
    const std::string header = "P6\n" + std::to_string(kWidth) + " " + std::to_string(kHeight) + "\n255\n";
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
    if (!success && !DeleteFileW(path.c_str())) {
        std::cerr << "Не удалось удалить неполный файл PPM (код Windows " << GetLastError() << ")\n";
    }
    return success;
}

int main() {
    if (!SetConsoleOutputCP(CP_UTF8)) {
        std::cerr << "Не удалось настроить консоль для UTF-8.\n";
        return 1;
    }

    constexpr Sphere spheres[kSphereCount] = {
        {-0.48f, -0.18f, 0.00f, 0.52f, 0.90f, 0.22f, 0.16f},
        {0.48f, -0.16f, 0.15f, 0.48f, 0.18f, 0.48f, 0.92f},
        {0.00f, 0.48f, 0.35f, 0.38f, 0.98f, 0.72f, 0.15f},
        {0.02f, -0.52f, 0.55f, 0.30f, 0.34f, 0.82f, 0.38f}
    };
    constexpr std::size_t pixelCount = static_cast<std::size_t>(kWidth) * kHeight;

    try {
        std::vector<Pixel> cpuPixels(pixelCount);
        std::vector<Pixel> gpuPixels(pixelCount);

        // CPU вычисляет эталонный буфер тем же алгоритмом, что и CUDA-ядро.
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                cpuPixels[static_cast<std::size_t>(y) * kWidth + x] =
                    tracePixel(x, y, kWidth, kHeight, spheres, kSphereCount);
            }
        }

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
        // Сверяем каждый канал; допускается разница округления в один уровень.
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
        std::cout << "Проверка CPU и GPU: максимальная разница " << maximumDifference
                  << " из 255, пикселей за допуском ±1: " << pixelsOutsideTolerance << '\n';
        if (pixelsOutsideTolerance != 0) {
            std::cerr << "Результат GPU не совпал с контрольным изображением CPU.\n";
            return 1;
        }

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
