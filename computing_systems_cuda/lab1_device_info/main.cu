// Лабораторная №1. Моя цель — узнать, какие CUDA-устройства доступны и что они умеют.
// Сначала запрашиваю число устройств, затем читаю свойства каждой видеокарты.
// Вычислительное ядро здесь не нужно: я знакомлюсь с CUDA Runtime API.
// Код main выполняется на CPU; свойства GPU я получаю через вызовы CUDA.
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

// В main я проверяю наличие GPU и вывожу его характеристики для дальнейших работ.
int main() {
#ifdef _WIN32
    // Включаю UTF-8, чтобы русские сообщения правильно отображались в консоли.
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    // Отдельно различаю отсутствие видеокарты и ошибку обращения к CUDA.
    int deviceCount = 0;
    // Передаю адрес deviceCount, чтобы CUDA записала число устройств; countResult получает код состояния.
    const cudaError_t countResult = cudaGetDeviceCount(&deviceCount);
    if (countResult == cudaErrorNoDevice || (countResult == cudaSuccess && deviceCount == 0)) {
        std::cout << "CUDA-устройства не найдены.\n";
        // Для моей задачи отсутствие устройств — допустимый результат опроса, поэтому возвращаю 0.
        return 0;
    }
    if (countResult != cudaSuccess) {
        std::cerr << "Не удалось получить количество CUDA-устройств: "
                  << cudaGetErrorString(countResult) << '\n';
        return 1;
    }

    // Обхожу все найденные устройства; их индексы начинаются с нуля.
    std::cout << "Найдено CUDA-устройств: " << deviceCount << "\n\n";
    for (int deviceIndex = 0; deviceIndex < deviceCount; ++deviceIndex) {
        // Создаю структуру на CPU и обнуляю поля через {}; затем API заполняет её по переданному адресу.
        // cudaDeviceProp — стандартная структура CUDA, содержащая характеристики устройства. Фигурные скобки инициализируют её поля.
        cudaDeviceProp properties{};
        const cudaError_t propertiesResult = cudaGetDeviceProperties(&properties, deviceIndex);
        if (propertiesResult != cudaSuccess) {
            std::cerr << "Не удалось получить свойства устройства " << deviceIndex << ": "
                      << cudaGetErrorString(propertiesResult) << '\n';
            return 1;
        }

        // Перевожу байты в МиБ. Compute Capability — возможности GPU, а не версия Toolkit.
        // totalGlobalMem — общий объём глобальной памяти по данным CUDA, не свободная память сейчас.
        // Делю на 1024 * 1024 целочисленно: остаток байтов отбрасываю, а не округляю вверх.
        const std::uint64_t memoryMiB =
            static_cast<std::uint64_t>(properties.totalGlobalMem) / (1024ULL * 1024ULL);
        // major и minor составляют Compute Capability; обновление Toolkit не меняет архитектуру GPU.
        // При сборке sm_86 обозначает архитектуру 8.6; собственного GPU-ядра в этой работе у меня нет.
        // SM — потоковый мультипроцессор с вычислительными ресурсами, а не одно CUDA-ядро.
        // maxThreadsPerBlock ограничивает один блок, не весь GPU; максимум не гарантирует лучшую скорость.
        //Compute Capability - Версия аппаратных вычислительных возможностей GPU.
        std::cout << "Устройство " << deviceIndex << ": " << properties.name << '\n'
                  << "  Compute Capability: " << properties.major << '.' << properties.minor << '\n'
                  << "  Видеопамять: " << memoryMiB << " МиБ\n"
                  << "  Потоковых мультипроцессоров: " << properties.multiProcessorCount << '\n'
                  << "  Максимум потоков в блоке: " << properties.maxThreadsPerBlock << "\n\n";
    }

    // Возвращаю 0 после успешного опроса; выделять и освобождать GPU-буферы здесь не нужно.
    // Этот успех подтверждает чтение свойств, но не проверяет выполнение вычислительных ядер.
    return 0;
}
