cmake_minimum_required(VERSION 3.16)
project(MultiCameraPro VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# MSVC 中文编码
if(MSVC)
    add_compile_options(/utf-8)
endif()

# ============================================================
# 1. Qt
# ============================================================
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

# Qt 路径 (按你电脑实际路径改)
set(QT_DIR "D:/QT/6.12.0/msvc2022_64")
set(CMAKE_PREFIX_PATH ${QT_DIR})

find_package(Qt6 REQUIRED COMPONENTS Widgets Concurrent)

# ============================================================
# 2. OpenCV
# ============================================================
set(OpenCV_DIR "C:/opencv4.10.0/opencv/build")
find_package(OpenCV REQUIRED)

# ============================================================
# 3. 海康 MVS SDK
# ============================================================
set(MVS_ROOT "D:/MVS/MVS/Development")
set(MVS_INCLUDE_DIR "${MVS_ROOT}/Includes")
set(MVS_LIB_DIR "${MVS_ROOT}/Libraries/win64")

# ============================================================
# 4. 构建
# ============================================================
add_executable(${PROJECT_NAME}
    src/main.cpp
    src/mainwindow.cpp
    src/defectdetector.cpp
    src/detectpage.cpp
    include/mainwindow.h
    include/defectdetector.h
    include/detectpage.h
)

target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${MVS_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_directories(${PROJECT_NAME} PRIVATE
    ${MVS_LIB_DIR}
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    Qt6::Widgets
    Qt6::Concurrent
    ${OpenCV_LIBS}
    MvCameraControl
)

# ============================================================
# 5. 自动部署运行时
# ============================================================
# 注意：不要单独复制 MvCameraControl.dll。它还要从自身目录加载
# MvGigEVisionSDK.dll、MvUsb3vTL.dll 等，只拷一个 DLL 会让枚举失败。
# 海康 MVS 安装后已把 Runtime/Win64_x64 加入系统 PATH，直接用即可。
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    # OpenCV DLL
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${OpenCV_DIR}/x64/vc16/bin/opencv_world4100.dll"
        "$<TARGET_FILE_DIR:${PROJECT_NAME}>"
    # Qt 运行时（含平台插件）
    COMMAND "${QT_DIR}/bin/windeployqt.exe" --no-translations
        "$<TARGET_FILE:${PROJECT_NAME}>"
)
