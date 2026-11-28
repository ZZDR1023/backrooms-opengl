cmake_minimum_required(VERSION 3.16)
project(Backrooms VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build bundled GLFW 3.4 statically without extra baggage
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
if(UNIX AND NOT APPLE)
    set(GLFW_BUILD_WAYLAND OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_X11 ON CACHE BOOL "" FORCE)
endif()

add_subdirectory(third_party/glfw-3.4)

add_library(glad STATIC third_party/glad/src/glad.c)
target_include_directories(glad PUBLIC third_party/glad/include)

set(BACKROOMS_SOURCES
    src/main.cpp
    src/WorldGenerator.cpp
    src/ProceduralTextures.cpp
    src/HudMinimap.cpp
)

set(BACKROOMS_HEADERS
    include/Camera.h
    include/Shader.h
    include/BackroomsTypes.h
    include/WorldGenerator.h
    include/ProceduralTextures.h
    include/HudMinimap.h
)

add_executable(Backrooms ${BACKROOMS_SOURCES} ${BACKROOMS_HEADERS})

target_include_directories(Backrooms PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/glad/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/glfw-3.4/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/glm
)

if(MSVC)
    target_compile_options(Backrooms PRIVATE /utf-8 /W3)
    target_compile_definitions(Backrooms PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX _USE_MATH_DEFINES)
elseif(MINGW)
    target_compile_options(Backrooms PRIVATE -Wall -Wextra -Wno-unused-parameter)
    target_compile_definitions(Backrooms PRIVATE NOMINMAX _USE_MATH_DEFINES)
    target_link_options(Backrooms PRIVATE -static -static-libgcc -static-libstdc++)
else()
    target_compile_options(Backrooms PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

find_package(OpenGL REQUIRED)

target_link_libraries(Backrooms PRIVATE
    glad
    glfw
    OpenGL::GL
)

if(UNIX AND NOT APPLE)
    target_link_libraries(Backrooms PRIVATE dl pthread)
endif()

# Organize Visual Studio Solution filters cleanly on Windows
source_group("Header Files" FILES ${BACKROOMS_HEADERS})
source_group("Source Files" FILES ${BACKROOMS_SOURCES})
file(GLOB SHADER_FILES "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*")
source_group("Shaders" FILES ${SHADER_FILES})

# Always copy independent .vert/.frag shaders next to the built executable
# (Handles both single-config Ninja/Make and multi-config Visual Studio Debug/Release)
add_custom_command(TARGET Backrooms POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        "$<TARGET_FILE_DIR:Backrooms>/shaders"
    COMMENT "Copying GLSL shader files to runtime directory..."
)
