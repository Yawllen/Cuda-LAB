# Собираю все пять работ одним запуском, подключая CUDA и среду MSVC только для этого процесса.
$ErrorActionPreference = 'Stop'
$cudaRoot = $env:CUDA_PATH
if (!$cudaRoot) { $cudaRoot = 'D:\Dev\tools\cuda\v13.4' }
$nvcc = Join-Path $cudaRoot 'bin\nvcc.exe'
if (!(Test-Path -LiteralPath $nvcc)) { throw 'CUDA Toolkit не найден. Укажите его каталог в CUDA_PATH.' }

# Нахожу установленный MSVC через штатный vswhere, чтобы не привязываться к редакции Visual Studio.
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (!(Test-Path -LiteralPath $vswhere)) { throw 'Не найден vswhere. Нужны Visual Studio Build Tools с компонентами C++.' }
$vsRoot = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vsRoot) { throw 'Не найдены компоненты MSVC C++ x64.' }
$vcvars = Join-Path $vsRoot 'VC\Auxiliary\Build\vcvars64.bat'
if (!(Test-Path -LiteralPath $vcvars)) { throw "Не найден $vcvars" }
$compilerEnvironment = & $env:ComSpec /d /s /c "`"$vcvars`" >nul && set"
if ($LASTEXITCODE -ne 0) { throw 'Не удалось подключить среду MSVC.' }
foreach ($line in $compilerEnvironment) {
    if ($line -match '^([^=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
    }
}
$env:PATH = (Join-Path $cudaRoot 'bin') + ';' + $env:PATH

# Каждую работу собираю отдельно; main.exe остаётся рядом с её исходником.
foreach ($lab in @('lab1_device_info','lab2_vector_add','lab3_shared_memory','lab4_constant_memory','lab5_texture_memory')) {
    $labPath = Join-Path $PSScriptRoot $lab
    Push-Location $labPath
    try {
        & $nvcc -std=c++17 -arch=sm_86 -Xcompiler /utf-8 main.cu -o main.exe
        if ($LASTEXITCODE -ne 0) { throw "Ошибка сборки $lab" }
        Write-Output "BUILT: $lab"
    } finally {
        Pop-Location
    }
}
