@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ============================================================
echo   Backrooms: Liminal Level-0 (OpenGL 3.3 Core / C++17)
echo   Windows CMake + Visual Studio One-Click Build Script
echo ============================================================

cd /d "%~dp0"

if not exist build (
    mkdir build
)

echo [1/2] Configuring CMake project...
cmake -S . -B build -A x64
if errorlevel 1 (
    echo [ERROR] CMake configure failed. Ensure CMake and Visual Studio C++ workload are installed.
    pause
    exit /b 1
)

echo [2/2] Building Release executable...
cmake --build build --config Release --parallel
if errorlevel 1 (
    echo [ERROR] Compilation failed.
    pause
    exit /b 1
)

echo.
echo [OK] Build succeeded: build\Release\Backrooms.exe
if exist "build\Release\Backrooms.exe" (
    echo Launching Backrooms...
    start "" "build\Release\Backrooms.exe"
)
endlocal
