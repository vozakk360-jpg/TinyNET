cmake_minimum_required(VERSION 3.20)
project(TinyNet LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ЭТО РАБОЧАЯ ВЕРСИЯ ДЛЯ MSVC
add_executable(mnist examples/mnist_train.cpp)
target_include_directories(mnist PRIVATE include)

# Самая важная строка — отключаем WinMain и включаем обычный main()
set_target_properties(mnist PROPERTIES
    WIN32_EXECUTABLE OFF
)

if(MSVC)
    target_compile_options(mnist PRIVATE /O2 /arch:AVX2)
endif()
