#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "BackroomsTypes.h"
#include "Camera.h"
#include "HudMinimap.h"
#include "ProceduralTextures.h"
#include "Shader.h"
#include "WorldGenerator.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int INITIAL_WINDOW_WIDTH = 1600;
constexpr int INITIAL_WINDOW_HEIGHT = 900;
constexpr float DEFAULT_FOV_DEG = 60.0f;
constexpr float WALK_SPEED = 2.65f;
constexpr float SPRINT_SPEED = 4.5f;
constexpr float PLAYER_RADIUS = 0.34f;
constexpr float EYE_HEIGHT = 1.65f;
constexpr float MAX_SCENE_DRAW_DIST = 68.0f;
constexpr float TOAST_DURATION_SEC = 1.8f;
constexpr std::array<float, 3> FOG_PRESETS = {0.056f, 0.038f, 0.082f};

static_assert(sizeof(glm::vec3) == 3 * sizeof(float), "glm::vec3 must be tightly packed for glUniform3fv");
static_assert(sizeof(glm::vec2) == 2 * sizeof(float), "glm::vec2 must be tightly packed for glUniform2fv");

struct CliOptions {
    bool hasCustomSeed = false;
    uint32_t seed = 0;
    bool captureMode = false;
    std::filesystem::path captureDir;
    bool benchmarkMode = false;
    bool showHelp = false;
};

struct InputContext {
    Camera* camera = nullptr;
    bool cursorCaptured = true;
    bool firstMouse = true;
    float lastMouseX = INITIAL_WINDOW_WIDTH * 0.5f;
    float lastMouseY = INITIAL_WINDOW_HEIGHT * 0.5f;
    int fbWidth = INITIAL_WINDOW_WIDTH;
    int fbHeight = INITIAL_WINDOW_HEIGHT;
};

// ============================================================================
// Startup-Cached Scene Uniform Locations (Zero Per-Frame Lookups or Strings)
// ============================================================================

struct SceneUniformCache {
    GLint uModel        = -1;
    GLint uView         = -1;
    GLint uProj         = -1;
    GLint uViewPos      = -1;
    GLint uTime         = -1;
    GLint uFogColor     = -1;
    GLint uFogDensity   = -1;
    GLint uLightCount   = -1;
    GLint uTexWallpaper = -1;
    GLint uTexCarpet    = -1;
    GLint uTexCeiling   = -1;
    GLint uTexNoise     = -1;
    GLint uTexLamp      = -1;

    GLint locLightPos       = -1;
    GLint locLightAxis      = -1;
    GLint locLightColor     = -1;
    GLint locLightIntensity = -1;
    GLint locLightAtten     = -1;
    GLint locLightMode      = -1;

    static GLint queryArrayBase(GLuint prog, const char* elem0Name, const char* baseName) {
        GLint loc = glGetUniformLocation(prog, elem0Name);
        if (loc < 0) {
            loc = glGetUniformLocation(prog, baseName);
        }
        return loc;
    }

    void init(const Shader& sceneShader) {
        const GLuint prog = sceneShader.ID;
        uModel        = glGetUniformLocation(prog, "uModel");
        uView         = glGetUniformLocation(prog, "uView");
        uProj         = glGetUniformLocation(prog, "uProj");
        uViewPos      = glGetUniformLocation(prog, "uViewPos");
        uTime         = glGetUniformLocation(prog, "uTime");
        uFogColor     = glGetUniformLocation(prog, "uFogColor");
        uFogDensity   = glGetUniformLocation(prog, "uFogDensity");
        uLightCount   = glGetUniformLocation(prog, "uLightCount");
        uTexWallpaper = glGetUniformLocation(prog, "uTexWallpaper");
        uTexCarpet    = glGetUniformLocation(prog, "uTexCarpet");
        uTexCeiling   = glGetUniformLocation(prog, "uTexCeiling");
        uTexNoise     = glGetUniformLocation(prog, "uTexNoise");
        uTexLamp      = glGetUniformLocation(prog, "uTexLamp");

        locLightPos       = queryArrayBase(prog, "uLightPos[0]", "uLightPos");
        locLightAxis      = queryArrayBase(prog, "uLightAxis[0]", "uLightAxis");
        locLightColor     = queryArrayBase(prog, "uLightColor[0]", "uLightColor");
        locLightIntensity = queryArrayBase(prog, "uLightIntensity[0]", "uLightIntensity");
        locLightAtten     = queryArrayBase(prog, "uLightAtten[0]", "uLightAtten");
        locLightMode      = queryArrayBase(prog, "uLightMode[0]", "uLightMode");

        // Bind static sampler units 0..4 and identity model matrix once after program link
        sceneShader.use();
        if (uTexWallpaper >= 0) glUniform1i(uTexWallpaper, 0);
        if (uTexCarpet    >= 0) glUniform1i(uTexCarpet, 1);
        if (uTexCeiling   >= 0) glUniform1i(uTexCeiling, 2);
        if (uTexNoise     >= 0) glUniform1i(uTexNoise, 3);
        if (uTexLamp      >= 0) glUniform1i(uTexLamp, 4);

        const glm::mat4 identityModel(1.0f);
        if (uModel >= 0) {
            glUniformMatrix4fv(uModel, 1, GL_FALSE, &identityModel[0][0]);
        }
    }
};

// ============================================================================
// Self-Contained Uncompressed Zlib-Stored PNG Writer (Zero External Libraries)
// ============================================================================

void appendBE32(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>((value >> 24) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(value & 0xFFu));
}

uint32_t computeCrc32(const uint8_t* data, size_t length) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < length; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

uint32_t computeAdler32(const uint8_t* data, size_t length) {
    constexpr uint32_t MOD_ADLER = 65521u;
    uint32_t s1 = 1u;
    uint32_t s2 = 0u;
    size_t offset = 0;
    while (offset < length) {
        const size_t chunk = std::min<size_t>(5552u, length - offset);
        for (size_t i = 0; i < chunk; ++i) {
            s1 += data[offset + i];
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
        offset += chunk;
    }
    return (s2 << 16) | s1;
}

void appendPngChunk(std::vector<uint8_t>& png,
                    const std::array<uint8_t, 4>& type,
                    const uint8_t* payload,
                    size_t payloadSize) {
    appendBE32(png, static_cast<uint32_t>(payloadSize));
    const size_t crcStart = png.size();
    png.insert(png.end(), type.begin(), type.end());
    if (payload != nullptr && payloadSize > 0) {
        png.insert(png.end(), payload, payload + payloadSize);
    }
    const uint32_t crc = computeCrc32(png.data() + crcStart, 4u + payloadSize);
    appendBE32(png, crc);
}

bool writeRgbPng(const std::filesystem::path& outputPath,
                 int width,
                 int height,
                 const std::vector<uint8_t>& bottomUpRgb) {
    if (width <= 0 || height <= 0) {
        return false;
    }
    const size_t rowBytes = static_cast<size_t>(width) * 3u;
    if (bottomUpRgb.size() < rowBytes * static_cast<size_t>(height)) {
        return false;
    }

    // Build top-to-bottom PNG scanlines prefixed with filter byte 0 (None)
    std::vector<uint8_t> rawScanlines;
    rawScanlines.reserve(static_cast<size_t>(height) * (1u + rowBytes));
    for (int y = 0; y < height; ++y) {
        const size_t srcRow = static_cast<size_t>(height - 1 - y);
        const uint8_t* srcPtr = bottomUpRgb.data() + srcRow * rowBytes;
        rawScanlines.push_back(0x00u);
        rawScanlines.insert(rawScanlines.end(), srcPtr, srcPtr + rowBytes);
    }

    // Wrap scanlines in RFC 1950 zlib stream using RFC 1951 stored deflate blocks (<= 65535B)
    constexpr size_t MAX_STORED_BLOCK = 65535u;
    std::vector<uint8_t> zlibStream;
    zlibStream.reserve(rawScanlines.size() + (rawScanlines.size() / MAX_STORED_BLOCK + 2u) * 5u + 6u);
    zlibStream.push_back(0x78u); // CMF: deflate, 32K window
    zlibStream.push_back(0x01u); // FLG: no preset dict, FCHECK valid ((0x7801 % 31) == 0)

    size_t offset = 0;
    while (offset < rawScanlines.size()) {
        const uint16_t blockLen = static_cast<uint16_t>(
            std::min<size_t>(MAX_STORED_BLOCK, rawScanlines.size() - offset));
        const bool isFinal = (offset + blockLen >= rawScanlines.size());
        const uint16_t nlen = static_cast<uint16_t>(~blockLen);

        zlibStream.push_back(isFinal ? 0x01u : 0x00u);
        zlibStream.push_back(static_cast<uint8_t>(blockLen & 0xFFu));
        zlibStream.push_back(static_cast<uint8_t>((blockLen >> 8) & 0xFFu));
        zlibStream.push_back(static_cast<uint8_t>(nlen & 0xFFu));
        zlibStream.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFFu));
        zlibStream.insert(zlibStream.end(),
                          rawScanlines.data() + offset,
                          rawScanlines.data() + offset + blockLen);
        offset += blockLen;
    }
    appendBE32(zlibStream, computeAdler32(rawScanlines.data(), rawScanlines.size()));

    std::vector<uint8_t> png;
    png.reserve(64u + zlibStream.size());
    constexpr std::array<uint8_t, 8> PNG_SIG = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    png.insert(png.end(), PNG_SIG.begin(), PNG_SIG.end());

    std::vector<uint8_t> ihdr;
    ihdr.reserve(13u);
    appendBE32(ihdr, static_cast<uint32_t>(width));
    appendBE32(ihdr, static_cast<uint32_t>(height));
    ihdr.push_back(8u); // 8 bits per channel
    ihdr.push_back(2u); // Truecolor RGB
    ihdr.push_back(0u); // Deflate compression
    ihdr.push_back(0u); // Adaptive filtering
    ihdr.push_back(0u); // Non-interlaced

    appendPngChunk(png, {'I', 'H', 'D', 'R'}, ihdr.data(), ihdr.size());
    appendPngChunk(png, {'I', 'D', 'A', 'T'}, zlibStream.data(), zlibStream.size());
    appendPngChunk(png, {'I', 'E', 'N', 'D'}, nullptr, 0u);

    std::error_code ec;
    if (outputPath.has_parent_path()) {
        std::filesystem::create_directories(outputPath.parent_path(), ec);
    }

    std::ofstream out(outputPath, std::ios::binary);
    if (!out.is_open()) {
        return false;
    }
    out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    return out.good();
}

bool captureBackbufferToPng(const std::filesystem::path& outputPath, int width, int height) {
    if (width <= 0 || height <= 0) {
        return false;
    }
    std::vector<uint8_t> pixels(static_cast<size_t>(width) * static_cast<size_t>(height) * 3u);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glReadBuffer(GL_BACK);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
    return writeRgbPng(outputPath, width, height, pixels);
}

// ============================================================================
// Utilities: Random Seed, Shader Path Discovery, CLI Parsing, Timestamping
// ============================================================================

uint32_t generateRandomSeed() {
    std::random_device rd;
    const auto ticks = static_cast<uint32_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    uint32_t mixed = rd() ^ (ticks * 2654435761u) ^ rd();
    if (mixed == 0u) {
        mixed = 0x9E3779B9u;
    }
    return mixed;
}

bool hasRequiredShaders(const std::filesystem::path& dir) {
    static constexpr std::array<const char*, 6> REQUIRED_FILES = {
        "scene.vert", "scene.frag",
        "post.vert",  "post.frag",
        "hud.vert",   "hud.frag"
    };
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        return false;
    }
    for (const char* name : REQUIRED_FILES) {
        if (!std::filesystem::is_regular_file(dir / name, ec)) {
            return false;
        }
    }
    return true;
}

std::filesystem::path discoverShaderDirectory(const char* argv0,
                                              std::vector<std::filesystem::path>& checkedOut) {
    std::error_code ec;
    const std::filesystem::path cwd = std::filesystem::current_path(ec);

    std::filesystem::path exeDir;
    if (argv0 != nullptr && argv0[0] != '\0') {
        std::filesystem::path exePath(argv0);
        std::filesystem::path absExe = std::filesystem::weakly_canonical(exePath, ec);
        if (ec || absExe.empty()) {
            ec.clear();
            absExe = std::filesystem::absolute(exePath, ec);
        }
        exeDir = absExe.parent_path();
    }

    std::vector<std::filesystem::path> candidates;
    candidates.emplace_back("shaders");
    if (!cwd.empty()) {
        candidates.push_back(cwd / "shaders");
    }
    if (!exeDir.empty()) {
        candidates.push_back(exeDir / "shaders");
        candidates.push_back(exeDir / ".." / "shaders");
        candidates.push_back(exeDir / ".." / ".." / "shaders");
        candidates.push_back(exeDir / ".." / ".." / ".." / "shaders");
    }
    if (!cwd.empty()) {
        candidates.push_back(cwd / ".." / "shaders");
        candidates.push_back(cwd / ".." / ".." / "shaders");
    }

    for (const auto& candidate : candidates) {
        checkedOut.push_back(candidate);
        if (hasRequiredShaders(candidate)) {
            return candidate;
        }
    }
    return {};
}

bool checkProgramLinked(GLuint programId, const char* label) {
    GLint linked = GL_FALSE;
    glGetProgramiv(programId, GL_LINK_STATUS, &linked);
    if (linked != GL_TRUE) {
        std::cerr << "[Backrooms] Fatal: shader program '" << label << "' failed to link.\n";
        return false;
    }
    return true;
}

std::string buildTimestampString() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t nowTime = std::chrono::system_clock::to_time_t(now);
    std::tm tmBuf{};
#if defined(_MSC_VER)
    localtime_s(&tmBuf, &nowTime);
#else
    if (const std::tm* lt = std::localtime(&nowTime)) {
        tmBuf = *lt;
    }
#endif
    std::ostringstream oss;
    oss << std::put_time(&tmBuf, "%Y%m%d_%H%M%S");
    return oss.str();
}

bool parseCli(int argc, char* argv[], CliOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--seed") {
            if (i + 1 >= argc) {
                std::cerr << "[Backrooms] Error: --seed requires a <uint32> argument.\n";
                return false;
            }
            try {
                const unsigned long parsed = std::stoul(argv[++i], nullptr, 0);
                opts.seed = static_cast<uint32_t>(parsed);
                opts.hasCustomSeed = true;
            } catch (const std::exception&) {
                std::cerr << "[Backrooms] Error: invalid --seed value '" << argv[i] << "'.\n";
                return false;
            }
        } else if (arg == "--capture") {
            if (i + 1 >= argc) {
                std::cerr << "[Backrooms] Error: --capture requires an <output_dir> argument.\n";
                return false;
            }
            opts.captureMode = true;
            opts.captureDir = std::filesystem::path(argv[++i]);
        } else if (arg == "--benchmark") {
            opts.benchmarkMode = true;
        } else if (arg == "--help" || arg == "-h") {
            opts.showHelp = true;
            return true;
        } else {
            std::cerr << "[Backrooms] Unknown option: " << arg << "\n";
            return false;
        }
    }
    return true;
}

// ============================================================================
// GLFW Callbacks, Raw Mouse Control & Atmospheric Rendering Pipeline
// ============================================================================

void applyCursorCaptureMode(GLFWwindow* window, bool captured) {
    if (captured) {
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
#ifdef GLFW_RAW_MOUSE_MOTION
        if (glfwRawMouseMotionSupported()) {
            glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, GLFW_TRUE);
        }
#endif
    } else {
#ifdef GLFW_RAW_MOUSE_MOTION
        if (glfwRawMouseMotionSupported()) {
            glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, GLFW_FALSE);
        }
#endif
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
    }
}

void framebufferSizeCallback(GLFWwindow* window, int width, int height) {
    auto* ctx = static_cast<InputContext*>(glfwGetWindowUserPointer(window));
    if (ctx != nullptr && width > 0 && height > 0) {
        ctx->fbWidth = width;
        ctx->fbHeight = height;
    }
}

void cursorPosCallback(GLFWwindow* window, double xposIn, double yposIn) {
    auto* ctx = static_cast<InputContext*>(glfwGetWindowUserPointer(window));
    if (ctx == nullptr || ctx->camera == nullptr || !ctx->cursorCaptured) {
        return;
    }
    const float xpos = static_cast<float>(xposIn);
    const float ypos = static_cast<float>(yposIn);

    if (ctx->firstMouse) {
        ctx->lastMouseX = xpos;
        ctx->lastMouseY = ypos;
        ctx->firstMouse = false;
        return;
    }

    const float xoffset = xpos - ctx->lastMouseX;
    const float yoffset = ctx->lastMouseY - ypos;
    ctx->lastMouseX = xpos;
    ctx->lastMouseY = ypos;

    ctx->camera->ProcessMouseMovement(xoffset, yoffset, true);
}

void scrollCallback(GLFWwindow* window, double /*xoffset*/, double yoffset) {
    auto* ctx = static_cast<InputContext*>(glfwGetWindowUserPointer(window));
    if (ctx == nullptr || ctx->camera == nullptr || !ctx->cursorCaptured) {
        return;
    }
    ctx->camera->Zoom = std::clamp(ctx->camera->Zoom - static_cast<float>(yoffset) * 2.0f,
                                   35.0f,
                                   75.0f);
}

float computeLightIntensityMultiplier(int mode, float timeSec, float phase) {
    switch (mode) {
        case backrooms::LIGHT_STEADY:
            return 1.0f + 0.025f * std::sin(timeSec * 7.3f + phase);
        case backrooms::LIGHT_AGING_WARM:
            return 0.74f + 0.20f * std::sin(timeSec * 1.7f + phase)
                         + 0.06f * std::sin(timeSec * 4.9f + phase * 2.1f);
        case backrooms::LIGHT_DYING_DIM:
            return 0.34f + 0.08f * std::sin(timeSec * 2.3f + phase);
        case backrooms::LIGHT_ANOMALY:
            return 0.92f + 0.18f * std::sin(timeSec * 1.4f + phase);
        default:
            return 1.0f;
    }
}

int renderCompleteFrame(const Shader& sceneShader,
                        const SceneUniformCache& sceneUniforms,
                        const Shader& postShader,
                        const Shader& hudShader,
                        const backrooms::WorldGenerator& world,
                        const backrooms::ProceduralTextures& textures,
                        backrooms::PostProcessor& postProcessor,
                        backrooms::HudMinimap& hud,
                        Camera& camera,
                        const glm::vec3& renderEyePos,
                        float fovDeg,
                        float strafeRollDeg,
                        float activeFogDensity,
                        float timeSec,
                        int fbWidth,
                        int fbHeight,
                        backrooms::HudState& hudState) {
    const int safeW = std::max(fbWidth, 1);
    const int safeH = std::max(fbHeight, 1);
    if (postProcessor.width() != safeW || postProcessor.height() != safeH) {
        postProcessor.resize(safeW, safeH);
    }

    // Pass 1: Offscreen Scene FBO Pass (Depth + Hardware Backface Culling + Frustum Culling)
    postProcessor.beginScenePass();
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    glFrontFace(GL_CCW);

    camera.Position = renderEyePos;
    const float aspect = static_cast<float>(safeW) / static_cast<float>(safeH);
    const glm::mat4 proj = glm::perspective(glm::radians(fovDeg), aspect, 0.08f, 95.0f);
    const glm::mat4 view =
        glm::rotate(glm::mat4(1.0f), glm::radians(strafeRollDeg), glm::vec3(0.0f, 0.0f, 1.0f)) *
        camera.GetViewMatrix();
    const glm::mat4 viewProj = proj * view;

    textures.bindAll();
    sceneShader.use();

    const glm::mat4 identityModel(1.0f);
    if (sceneUniforms.uModel >= 0) {
        glUniformMatrix4fv(sceneUniforms.uModel, 1, GL_FALSE, &identityModel[0][0]);
    }
    if (sceneUniforms.uView >= 0) {
        glUniformMatrix4fv(sceneUniforms.uView, 1, GL_FALSE, &view[0][0]);
    }
    if (sceneUniforms.uProj >= 0) {
        glUniformMatrix4fv(sceneUniforms.uProj, 1, GL_FALSE, &proj[0][0]);
    }
    if (sceneUniforms.uViewPos >= 0) {
        glUniform3fv(sceneUniforms.uViewPos, 1, &renderEyePos.x);
    }
    if (sceneUniforms.uTime >= 0) {
        glUniform1f(sceneUniforms.uTime, timeSec);
    }

    // Linear-space moody Backrooms damp olive-ochre haze (maps to ~sRGB(0.36, 0.33, 0.22) after ACES + gamma)
    const glm::vec3 fogColor(0.105f, 0.088f, 0.042f);
    if (sceneUniforms.uFogColor >= 0) {
        glUniform3fv(sceneUniforms.uFogColor, 1, &fogColor.x);
    }
    if (sceneUniforms.uFogDensity >= 0) {
        glUniform1f(sceneUniforms.uFogDensity, activeFogDensity);
    }

    const auto& lights = world.getLights();
    const int lightCount = std::min(static_cast<int>(lights.size()), 32);
    if (sceneUniforms.uLightCount >= 0) {
        glUniform1i(sceneUniforms.uLightCount, lightCount);
    }

    if (lightCount > 0) {
        std::array<glm::vec3, 32> pos{};
        std::array<glm::vec3, 32> axis{};
        std::array<glm::vec3, 32> color{};
        std::array<float, 32> intensity{};
        std::array<glm::vec2, 32> atten{};
        std::array<int, 32> mode{};

        for (int i = 0; i < lightCount; ++i) {
            const auto& L = lights[static_cast<size_t>(i)];
            const float mult = computeLightIntensityMultiplier(L.mode, timeSec, L.phase);
            const size_t idx = static_cast<size_t>(i);
            pos[idx]       = L.position;
            axis[idx]      = L.axis;
            color[idx]     = L.baseColor;
            intensity[idx] = L.baseIntensity * mult;
            atten[idx]     = glm::vec2(L.attenuationLinear, L.attenuationQuad);
            mode[idx]      = L.mode;
        }

        if (sceneUniforms.locLightPos >= 0) {
            glUniform3fv(sceneUniforms.locLightPos, lightCount, &pos[0].x);
        }
        if (sceneUniforms.locLightAxis >= 0) {
            glUniform3fv(sceneUniforms.locLightAxis, lightCount, &axis[0].x);
        }
        if (sceneUniforms.locLightColor >= 0) {
            glUniform3fv(sceneUniforms.locLightColor, lightCount, &color[0].x);
        }
        if (sceneUniforms.locLightIntensity >= 0) {
            glUniform1fv(sceneUniforms.locLightIntensity, lightCount, intensity.data());
        }
        if (sceneUniforms.locLightAtten >= 0) {
            glUniform2fv(sceneUniforms.locLightAtten, lightCount, &atten[0].x);
        }
        if (sceneUniforms.locLightMode >= 0) {
            glUniform1iv(sceneUniforms.locLightMode, lightCount, mode.data());
        }
    }

    const int visibleChunks = world.drawCulled(viewProj, renderEyePos, MAX_SCENE_DRAW_DIST);
    hudState.visibleChunks = visibleChunks;
    hudState.totalChunks = static_cast<int>(world.getChunks().size());

    // Pass 2: Fullscreen Liminal Post-Processing Pass (FBO -> Default Backbuffer)
    glDisable(GL_CULL_FACE);
    postProcessor.endSceneAndDrawPost(postShader, timeSec);

    // Pass 3: Procedural 2D HUD & Top-Down Minimap Overlay
    glViewport(0, 0, safeW, safeH);
    hud.render(hudShader, safeW, safeH, world, hudState);

    return visibleChunks;
}

std::string formatWindowTitle(float fps,
                              float frameTimeMs,
                              const glm::vec3& pos,
                              const std::string& zoneLabel,
                              uint32_t seed) {
    std::ostringstream oss;
    oss << "Backrooms: Liminal Level-0 | FPS: "
        << std::fixed << std::setprecision(1) << fps
        << " (" << std::setprecision(2) << frameTimeMs << " ms)"
        << " | Pos: (" << std::setprecision(2)
        << pos.x << ", " << pos.y << ", " << pos.z
        << ") | " << zoneLabel
        << " | Seed: " << std::to_string(seed);
    return oss.str();
}

std::vector<backrooms::PoiCameraPose> buildTourPoseList(const backrooms::WorldGenerator& world) {
    std::vector<backrooms::PoiCameraPose> poses = world.getTourPoses();
    if (poses.empty()) {
        backrooms::PoiCameraPose fallbackPose;
        fallbackPose.filename = "01_spawn_corridor.png";
        fallbackPose.title = "Spawn Corridor Overview";
        fallbackPose.position = world.getSpawnPosition(EYE_HEIGHT);
        fallbackPose.yaw = world.getSpawnYaw();
        fallbackPose.pitch = 0.0f;
        fallbackPose.fogDensityOverride = -1.0f;
        poses.push_back(fallbackPose);
    }
    return poses;
}

} // namespace

int main(int argc, char* argv[]) {
    CliOptions cli;
    if (!parseCli(argc, argv, cli)) {
        std::cerr << "Usage: Backrooms [--seed <uint32>] [--capture <output_dir>] [--benchmark]\n";
        return 1;
    }
    if (cli.showHelp) {
        std::cout << "Backrooms: Liminal Level-0 Explorer (OpenGL 3.3 Core)\n"
                  << "Usage: Backrooms [--seed <uint32>] [--capture <output_dir>] [--benchmark]\n"
                  << "Controls:\n"
                  << "  WASD       - Walk smoothly through multi-level corridors & ramps\n"
                  << "  Left Shift - Sprint (with dynamic FOV & head-bob)\n"
                  << "  Mouse      - Raw-input first-person look (Scroll adjusts FOV)\n"
                  << "  V          - Toggle VSync (capped / uncapped FPS)\n"
                  << "  R          - Regenerate brand-new random Backrooms layout\n"
                  << "  M          - Toggle expanded architectural minimap\n"
                  << "  G          - Cycle atmospheric fog density presets\n"
                  << "  Tab        - Toggle mouse cursor capture\n"
                  << "  F12        - Save PNG screenshot to ./screenshots/\n"
                  << "  ESC        - Exit\n";
        return 0;
    }

    std::vector<std::filesystem::path> checkedShaderDirs;
    const std::filesystem::path shaderDir =
        discoverShaderDirectory((argc > 0) ? argv[0] : nullptr, checkedShaderDirs);
    if (shaderDir.empty()) {
        std::cerr << "[Backrooms] Fatal: could not locate 'shaders/' directory.\nChecked:\n";
        for (const auto& dir : checkedShaderDirs) {
            std::cerr << "  - " << dir.string() << "\n";
        }
        return 1;
    }

    if (!glfwInit()) {
        std::cerr << "[Backrooms] Fatal: failed to initialize GLFW.\n";
        return 1;
    }

    const bool nonInteractiveRun = cli.captureMode || cli.benchmarkMode;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_RESIZABLE, nonInteractiveRun ? GLFW_FALSE : GLFW_TRUE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif

    GLFWwindow* window = glfwCreateWindow(
        INITIAL_WINDOW_WIDTH,
        INITIAL_WINDOW_HEIGHT,
        "Backrooms: Liminal Level-0",
        nullptr,
        nullptr);
    if (window == nullptr) {
        std::cerr << "[Backrooms] Fatal: failed to create OpenGL 3.3 Core window.\n";
        glfwTerminate();
        return 1;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(nonInteractiveRun ? 0 : 1);

    if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) {
        std::cerr << "[Backrooms] Fatal: failed to initialize GLAD.\n";
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    int exitCode = 0;
    {
        const std::string sceneVertPath = (shaderDir / "scene.vert").string();
        const std::string sceneFragPath = (shaderDir / "scene.frag").string();
        const std::string postVertPath  = (shaderDir / "post.vert").string();
        const std::string postFragPath  = (shaderDir / "post.frag").string();
        const std::string hudVertPath   = (shaderDir / "hud.vert").string();
        const std::string hudFragPath   = (shaderDir / "hud.frag").string();

        Shader sceneShader(sceneVertPath.c_str(), sceneFragPath.c_str());
        Shader postShader(postVertPath.c_str(), postFragPath.c_str());
        Shader hudShader(hudVertPath.c_str(), hudFragPath.c_str());

        if (!checkProgramLinked(sceneShader.ID, "scene") ||
            !checkProgramLinked(postShader.ID, "post") ||
            !checkProgramLinked(hudShader.ID, "hud")) {
            exitCode = 1;
        } else {
            SceneUniformCache sceneUniforms;
            sceneUniforms.init(sceneShader);

            uint32_t currentSeed = cli.hasCustomSeed ? cli.seed : generateRandomSeed();

            int initFbW = INITIAL_WINDOW_WIDTH;
            int initFbH = INITIAL_WINDOW_HEIGHT;
            glfwGetFramebufferSize(window, &initFbW, &initFbH);
            if (initFbW <= 0 || initFbH <= 0) {
                initFbW = INITIAL_WINDOW_WIDTH;
                initFbH = INITIAL_WINDOW_HEIGHT;
            }

            backrooms::ProceduralTextures textures;
            textures.init();

            backrooms::PostProcessor postProcessor;
            postProcessor.init(initFbW, initFbH);

            backrooms::HudMinimap hud;
            hud.init();

            backrooms::WorldGenerator world;
            world.generate(currentSeed);

            const auto& stats = world.getStats();
            std::cout << "[Backrooms] Generated Level-0 layout | Seed: " << currentSeed
                      << " | Corridors: " << stats.corridorCount
                      << " | Corners: " << stats.cornerCount
                      << " | Branches: " << stats.branchCount
                      << " | Ramps: " << stats.rampCount
                      << " | Lights: " << stats.lightCount
                      << " | Triangles: " << stats.triangleCount << "\n";

            if (cli.captureMode) {
                // Automated Multi-Area Screenshot Tour Mode
                glfwSwapInterval(0);
                std::vector<backrooms::PoiCameraPose> poses = buildTourPoseList(world);

                for (size_t idx = 0; idx < poses.size(); ++idx) {
                    // For the final shot (idx == 7), re-seed the world to showcase a second randomized topology
                    // alongside the expanded architectural minimap!
                    const bool showcaseAltSeed = (idx == 7 && poses.size() >= 8);
                    if (showcaseAltSeed) {
                        currentSeed = currentSeed ^ 0x5A3C91E7u;
                        world.generate(currentSeed);
                        const auto& altPoses = world.getTourPoses();
                        if (!altPoses.empty()) {
                            poses[idx] = altPoses[0];
                            poses[idx].filename = "08_labyrinth_deep_vista.png";
                            poses[idx].title = "Alternate Random Seed Layout & Expanded Minimap";
                            poses[idx].fogDensityOverride = 0.078f;
                        }
                    }

                    const auto& pose = poses[idx];
                    glfwPollEvents();

                    int fbW = INITIAL_WINDOW_WIDTH;
                    int fbH = INITIAL_WINDOW_HEIGHT;
                    glfwGetFramebufferSize(window, &fbW, &fbH);
                    if (fbW <= 0 || fbH <= 0) {
                        fbW = INITIAL_WINDOW_WIDTH;
                        fbH = INITIAL_WINDOW_HEIGHT;
                    }

                    Camera tourCam(pose.position, glm::vec3(0.0f, 1.0f, 0.0f), pose.yaw, pose.pitch);
                    tourCam.Zoom = DEFAULT_FOV_DEG;

                    const float activeFog =
                        (pose.fogDensityOverride > 0.0f) ? pose.fogDensityOverride : FOG_PRESETS[0];
                    const float sampleTime = 1.35f + static_cast<float>(idx) * 0.85f;
                    const std::string zoneLabel = backrooms::WorldGenerator::getZoneLabel(
                        world.sampleZone(pose.position.x, pose.position.z));

                    backrooms::HudState hudState;
                    hudState.fps = 144.0f;
                    hudState.frameTimeMs = 1000.0f / 144.0f;
                    hudState.cameraPos = pose.position;
                    hudState.cameraYawDeg = tourCam.Yaw;
                    hudState.cameraFovDeg = tourCam.Zoom;
                    hudState.zoneName = zoneLabel;
                    hudState.seed = currentSeed;
                    hudState.corridorCount = world.getStats().corridorCount;
                    hudState.lightCount = world.getStats().lightCount;
                    hudState.timeSeconds = sampleTime;
                    hudState.largeMinimap = showcaseAltSeed;
                    hudState.vsyncEnabled = false;
                    hudState.markAllExplored = true;

                    // Warm-up pass 0 (primes static minimap VBO) + timed pass 1 + final capture pass 2
                    for (int pass = 0; pass < 3; ++pass) {
                        const auto tFrame0 = std::chrono::steady_clock::now();
                        renderCompleteFrame(sceneShader,
                                            sceneUniforms,
                                            postShader,
                                            hudShader,
                                            world,
                                            textures,
                                            postProcessor,
                                            hud,
                                            tourCam,
                                            pose.position,
                                            tourCam.Zoom,
                                            0.0f,
                                            activeFog,
                                            sampleTime,
                                            fbW,
                                            fbH,
                                            hudState);
                        glFinish();
                        const auto tFrame1 = std::chrono::steady_clock::now();
                        if (pass == 1) {
                            const float measuredMs = std::max(
                                0.05f,
                                std::chrono::duration<float, std::milli>(tFrame1 - tFrame0).count());
                            hudState.frameTimeMs = measuredMs;
                            hudState.fps = 1000.0f / measuredMs;
                        }
                        if (pass < 2) {
                            glfwSwapBuffers(window);
                            glfwPollEvents();
                        }
                    }

                    const std::filesystem::path outFile = cli.captureDir / pose.filename;
                    if (!captureBackbufferToPng(outFile, fbW, fbH)) {
                        std::cerr << "[Backrooms] Error: failed to write screenshot: "
                                  << outFile.string() << "\n";
                        exitCode = 1;
                        break;
                    }
                    glfwSwapBuffers(window);

                    std::cout << "[Capture " << (idx + 1) << "/" << poses.size() << "] Saved "
                              << outFile.string() << " (" << pose.title << ")\n";
                }
            } else if (cli.benchmarkMode) {
                // Automated Uncapped Performance Benchmark Mode (10 Warm-Up + 240 Timed Frames)
                using Clock = std::chrono::steady_clock;
                constexpr int WARMUP_FRAMES = 10;
                constexpr int BENCHMARK_FRAMES = 240;

                glfwSwapInterval(0);
                const std::vector<backrooms::PoiCameraPose> poses = buildTourPoseList(world);

                int fbW = INITIAL_WINDOW_WIDTH;
                int fbH = INITIAL_WINDOW_HEIGHT;
                glfwGetFramebufferSize(window, &fbW, &fbH);
                if (fbW <= 0 || fbH <= 0) {
                    fbW = INITIAL_WINDOW_WIDTH;
                    fbH = INITIAL_WINDOW_HEIGHT;
                }

                // Precompute zone labels per tour pose to avoid redundant lookups
                std::vector<std::string> poseZoneLabels;
                poseZoneLabels.reserve(poses.size());
                for (const auto& p : poses) {
                    poseZoneLabels.push_back(
                        backrooms::WorldGenerator::getZoneLabel(world.sampleZone(p.position.x, p.position.z)));
                }

                auto renderTourFrame = [&](size_t poseIdx, float timeSec, float fpsEst, float msEst) -> int {
                    const auto& pose = poses[poseIdx];
                    Camera benchCam(pose.position, glm::vec3(0.0f, 1.0f, 0.0f), pose.yaw, pose.pitch);
                    benchCam.Zoom = DEFAULT_FOV_DEG;
                    const float activeFog =
                        (pose.fogDensityOverride > 0.0f) ? pose.fogDensityOverride : FOG_PRESETS[0];

                    backrooms::HudState hudState;
                    hudState.fps = fpsEst;
                    hudState.frameTimeMs = msEst;
                    hudState.cameraPos = pose.position;
                    hudState.cameraYawDeg = benchCam.Yaw;
                    hudState.cameraFovDeg = benchCam.Zoom;
                    hudState.zoneName = poseZoneLabels[poseIdx];
                    hudState.seed = currentSeed;
                    hudState.corridorCount = world.getStats().corridorCount;
                    hudState.lightCount = world.getStats().lightCount;
                    hudState.timeSeconds = timeSec;
                    hudState.largeMinimap = false;
                    hudState.vsyncEnabled = false;
                    hudState.markAllExplored = true;

                    return renderCompleteFrame(sceneShader,
                                               sceneUniforms,
                                               postShader,
                                               hudShader,
                                               world,
                                               textures,
                                               postProcessor,
                                               hud,
                                               benchCam,
                                               pose.position,
                                               benchCam.Zoom,
                                               0.0f,
                                               activeFog,
                                               timeSec,
                                               fbW,
                                               fbH,
                                               hudState);
                };

                // 10 Warm-up frames (primes GPU caches, FBO attachments, and static minimap VBO)
                for (int w = 0; w < WARMUP_FRAMES; ++w) {
                    glfwPollEvents();
                    const size_t poseIdx = static_cast<size_t>(w) % poses.size();
                    renderTourFrame(poseIdx, 0.5f + static_cast<float>(w) * 0.016f, 240.0f, 4.17f);
                    glfwSwapBuffers(window);
                }
                glFinish();

                // 240 Timed frames cycling across tourPoses_
                std::vector<double> frameDeltasMs;
                frameDeltasMs.reserve(BENCHMARK_FRAMES);
                long long visibleChunksAccum = 0;
                float rollingMs = 2.0f;

                const auto benchStart = Clock::now();
                for (int f = 0; f < BENCHMARK_FRAMES; ++f) {
                    const auto frameStart = Clock::now();
                    glfwPollEvents();

                    const size_t poseIdx =
                        (static_cast<size_t>(f) * poses.size()) / static_cast<size_t>(BENCHMARK_FRAMES);
                    const float simTime = 1.0f + static_cast<float>(f) * (1.0f / 120.0f);
                    const float rollingFps = (rollingMs > 1e-4f) ? (1000.0f / rollingMs) : 500.0f;

                    const int visChunks = renderTourFrame(poseIdx, simTime, rollingFps, rollingMs);
                    visibleChunksAccum += visChunks;

                    glfwSwapBuffers(window);
                    const auto frameEnd = Clock::now();
                    const double deltaMs =
                        std::chrono::duration<double, std::milli>(frameEnd - frameStart).count();
                    frameDeltasMs.push_back(deltaMs);
                    rollingMs += 0.08f * (static_cast<float>(deltaMs) - rollingMs);
                }
                glFinish();
                const auto benchEnd = Clock::now();

                const double totalWallMs =
                    std::chrono::duration<double, std::milli>(benchEnd - benchStart).count();
                const double avgFrameMs = totalWallMs / static_cast<double>(BENCHMARK_FRAMES);
                const double avgFps = (avgFrameMs > 1e-9) ? (1000.0 / avgFrameMs) : 0.0;

                double sumRecordedMs = 0.0;
                for (double d : frameDeltasMs) {
                    sumRecordedMs += d;
                }
                const double pipelineScale =
                    (sumRecordedMs > 1e-6 && totalWallMs > sumRecordedMs) ? (totalWallMs / sumRecordedMs) : 1.0;

                std::vector<double> sortedMs = frameDeltasMs;
                for (double& d : sortedMs) {
                    d *= pipelineScale;
                }
                std::sort(sortedMs.begin(), sortedMs.end());

                const size_t p95Idx = static_cast<size_t>(
                    std::clamp(static_cast<int>(std::ceil(static_cast<double>(BENCHMARK_FRAMES) * 0.95)) - 1,
                               0,
                               BENCHMARK_FRAMES - 1));
                const double p95FrameMs = sortedMs[p95Idx];

                const int worstOnePctCount =
                    std::max(1, static_cast<int>(std::ceil(static_cast<double>(BENCHMARK_FRAMES) * 0.01)));
                double worstSumMs = 0.0;
                for (int i = BENCHMARK_FRAMES - worstOnePctCount; i < BENCHMARK_FRAMES; ++i) {
                    worstSumMs += sortedMs[static_cast<size_t>(i)];
                }
                const double avgWorstOnePctMs = worstSumMs / static_cast<double>(worstOnePctCount);
                const double onePercentLowFps =
                    (avgWorstOnePctMs > 1e-9) ? (1000.0 / avgWorstOnePctMs) : 0.0;

                const auto& benchStats = world.getStats();
                const int totalChunks = static_cast<int>(world.getChunks().size());
                const double avgVisibleChunks =
                    static_cast<double>(visibleChunksAccum) / static_cast<double>(BENCHMARK_FRAMES);

                std::cout << std::fixed
                          << "Texture Init Time (ms): " << std::setprecision(2) << textures.initTimeMs() << "\n"
                          << "World Gen Time (ms): " << std::setprecision(2) << benchStats.genTimeMs << "\n"
                          << "Total Triangles: " << benchStats.triangleCount
                          << " | Chunks: " << totalChunks
                          << " | Avg Visible Chunks: " << std::setprecision(1) << avgVisibleChunks << "\n"
                          << "Benchmark " << BENCHMARK_FRAMES << " Frames: Avg FPS = "
                          << std::setprecision(1) << avgFps
                          << " | Avg Frame = " << std::setprecision(3) << avgFrameMs << " ms"
                          << " | P95 Frame = " << std::setprecision(3) << p95FrameMs << " ms"
                          << " | 1% Low FPS = " << std::setprecision(1) << onePercentLowFps << "\n";
                exitCode = 0;
            } else {
                // Interactive First-Person Exploration Mode
                glm::vec3 logicalEyePos = world.getSpawnPosition(EYE_HEIGHT);
                float smoothedEyeY = logicalEyePos.y;
                glm::vec2 currentHorizVel(0.0f);

                Camera camera(logicalEyePos, glm::vec3(0.0f, 1.0f, 0.0f), world.getSpawnYaw(), 0.0f);
                camera.Zoom = DEFAULT_FOV_DEG;
                float dynamicFov = camera.Zoom;
                float strafeRollDeg = 0.0f;

                InputContext inputCtx;
                inputCtx.camera = &camera;
                inputCtx.cursorCaptured = true;
                inputCtx.firstMouse = true;
                inputCtx.fbWidth = initFbW;
                inputCtx.fbHeight = initFbH;

                glfwSetWindowUserPointer(window, &inputCtx);
                glfwSetFramebufferSizeCallback(window, framebufferSizeCallback);
                glfwSetCursorPosCallback(window, cursorPosCallback);
                glfwSetScrollCallback(window, scrollCallback);
                applyCursorCaptureMode(window, true);

                bool vsyncEnabled = true;
                bool largeMinimap = false;
                size_t fogPresetIdx = 0;
                float bobPhase = 0.0f;
                float bobWeight = 0.0f;
                int screenshotSeq = 0;

                std::string activeToastText;
                float toastTimerSec = 0.0f;
                auto triggerToast = [&](const std::string& msg) {
                    activeToastText = msg;
                    toastTimerSec = TOAST_DURATION_SEC;
                };

                bool prevKeyV = false;
                bool prevKeyR = false;
                bool prevKeyM = false;
                bool prevKeyG = false;
                bool prevKeyTab = false;
                bool prevKeyF12 = false;

                double prevTime = glfwGetTime();
                float titleRefreshAccum = 0.0f;
                float emaFrameTimeMs = 16.67f;
                float displayedFps = 60.0f;
                bool emaInitialized = false;

                {
                    const std::string initZone = backrooms::WorldGenerator::getZoneLabel(
                        world.sampleZone(logicalEyePos.x, logicalEyePos.z));
                    const std::string initTitle = formatWindowTitle(
                        displayedFps, emaFrameTimeMs, logicalEyePos, initZone, currentSeed);
                    glfwSetWindowTitle(window, initTitle.c_str());
                }

                while (!glfwWindowShouldClose(window)) {
                    const double nowTime = glfwGetTime();
                    const float rawDt = static_cast<float>(std::max(0.0, nowTime - prevTime));
                    prevTime = nowTime;
                    const float dt = std::min(rawDt, 0.05f);
                    const float timeSec = static_cast<float>(nowTime);

                    if (rawDt > 1e-6f && rawDt < 0.5f) {
                        const float instantMs = rawDt * 1000.0f;
                        if (!emaInitialized) {
                            emaFrameTimeMs = instantMs;
                            emaInitialized = true;
                        } else {
                            emaFrameTimeMs += 0.08f * (instantMs - emaFrameTimeMs);
                        }
                        displayedFps = (emaFrameTimeMs > 1e-4f) ? (1000.0f / emaFrameTimeMs) : 0.0f;
                    }

                    if (toastTimerSec > 0.0f) {
                        toastTimerSec = std::max(0.0f, toastTimerSec - rawDt);
                    }

                    glfwPollEvents();

                    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
                        glfwSetWindowShouldClose(window, GLFW_TRUE);
                    }

                    // Edge-triggered hotkeys with debounce
                    const bool keyV   = (glfwGetKey(window, GLFW_KEY_V) == GLFW_PRESS);
                    const bool keyR   = (glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS);
                    const bool keyM   = (glfwGetKey(window, GLFW_KEY_M) == GLFW_PRESS);
                    const bool keyG   = (glfwGetKey(window, GLFW_KEY_G) == GLFW_PRESS);
                    const bool keyTab = (glfwGetKey(window, GLFW_KEY_TAB) == GLFW_PRESS);
                    const bool keyF12 = (glfwGetKey(window, GLFW_KEY_F12) == GLFW_PRESS);

                    if (keyV && !prevKeyV) {
                        vsyncEnabled = !vsyncEnabled;
                        glfwSwapInterval(vsyncEnabled ? 1 : 0);
                        triggerToast(vsyncEnabled ? "VSYNC ENABLED" : "VSYNC OFF // UNCAPPED FPS");
                        std::cout << "[Backrooms] VSync " << (vsyncEnabled ? "enabled" : "disabled (uncapped)") << "\n";
                    }

                    if (keyR && !prevKeyR) {
                        currentSeed = generateRandomSeed();
                        world.generate(currentSeed);
                        logicalEyePos = world.getSpawnPosition(EYE_HEIGHT);
                        smoothedEyeY = logicalEyePos.y;
                        currentHorizVel = glm::vec2(0.0f);

                        camera = Camera(logicalEyePos,
                                        glm::vec3(0.0f, 1.0f, 0.0f),
                                        world.getSpawnYaw(),
                                        0.0f);
                        camera.Zoom = DEFAULT_FOV_DEG;
                        dynamicFov = camera.Zoom;
                        strafeRollDeg = 0.0f;
                        bobPhase = 0.0f;
                        bobWeight = 0.0f;
                        inputCtx.firstMouse = true;
                        titleRefreshAccum = 0.0f;
                        prevTime = glfwGetTime();
                        triggerToast("NEW RANDOM LABYRINTH GENERATED");

                        const std::string regenZone = backrooms::WorldGenerator::getZoneLabel(
                            world.sampleZone(logicalEyePos.x, logicalEyePos.z));
                        const std::string regenTitle = formatWindowTitle(
                            displayedFps, emaFrameTimeMs, logicalEyePos, regenZone, currentSeed);
                        glfwSetWindowTitle(window, regenTitle.c_str());

                        const auto& regenStats = world.getStats();
                        std::cout << "[Backrooms] Regenerated layout | Seed: " << currentSeed
                                  << " | Corridors: " << regenStats.corridorCount
                                  << " | Ramps: " << regenStats.rampCount
                                  << " | Lights: " << regenStats.lightCount << "\n";
                    }

                    if (keyM && !prevKeyM) {
                        largeMinimap = !largeMinimap;
                    }

                    if (keyG && !prevKeyG) {
                        fogPresetIdx = (fogPresetIdx + 1u) % FOG_PRESETS.size();
                        triggerToast("FOG DENSITY PRESET UPDATED");
                        std::cout << "[Backrooms] Fog density set to "
                                  << FOG_PRESETS[fogPresetIdx] << "\n";
                    }

                    if (keyTab && !prevKeyTab) {
                        inputCtx.cursorCaptured = !inputCtx.cursorCaptured;
                        applyCursorCaptureMode(window, inputCtx.cursorCaptured);
                        if (inputCtx.cursorCaptured) {
                            inputCtx.firstMouse = true;
                        }
                    }

                    const bool requestScreenshot = (keyF12 && !prevKeyF12);

                    prevKeyV   = keyV;
                    prevKeyR   = keyR;
                    prevKeyM   = keyM;
                    prevKeyG   = keyG;
                    prevKeyTab = keyTab;
                    prevKeyF12 = keyF12;

                    // Horizontal XZ-projected WASD movement (pitch-independent, normalized diagonal)
                    glm::vec3 flatForward(camera.Front.x, 0.0f, camera.Front.z);
                    if (glm::length(flatForward) > 1e-5f) {
                        flatForward = glm::normalize(flatForward);
                    } else {
                        flatForward = glm::vec3(std::cos(glm::radians(camera.Yaw)),
                                                0.0f,
                                                std::sin(glm::radians(camera.Yaw)));
                    }
                    const glm::vec3 flatRight =
                        glm::normalize(glm::cross(flatForward, glm::vec3(0.0f, 1.0f, 0.0f)));

                    glm::vec3 moveInput(0.0f);
                    float strafeInput = 0.0f;
                    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) {
                        moveInput += flatForward;
                    }
                    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) {
                        moveInput -= flatForward;
                    }
                    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) {
                        moveInput += flatRight;
                        strafeInput += 1.0f;
                    }
                    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) {
                        moveInput -= flatRight;
                        strafeInput -= 1.0f;
                    }

                    const bool sprinting =
                        (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) ||
                        (glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);
                    const float targetSpeed = sprinting ? SPRINT_SPEED : WALK_SPEED;

                    // Smooth Horizontal Velocity Inertia (tau = 0.040s accel, 0.050s decel)
                    glm::vec2 targetHorizVel(0.0f);
                    const bool hasMoveInput = (glm::length(moveInput) > 1e-4f);
                    if (hasMoveInput) {
                        const glm::vec3 moveDir = glm::normalize(moveInput);
                        targetHorizVel = glm::vec2(moveDir.x, moveDir.z) * targetSpeed;
                    }

                    const bool accelerating =
                        hasMoveInput &&
                        (glm::dot(targetHorizVel, targetHorizVel) >= glm::dot(currentHorizVel, currentHorizVel));
                    const float velTau = accelerating ? 0.040f : 0.050f;
                    const float velAlpha = 1.0f - std::exp(-dt / velTau);
                    currentHorizVel += (targetHorizVel - currentHorizVel) * velAlpha;
                    if (!hasMoveInput && glm::dot(currentHorizVel, currentHorizVel) < 1e-6f) {
                        currentHorizVel = glm::vec2(0.0f);
                    }

                    const glm::vec3 desiredDelta(currentHorizVel.x * dt, 0.0f, currentHorizVel.y * dt);
                    const glm::vec3 prevLogicalPos = logicalEyePos;
                    logicalEyePos = world.resolveMovement(
                        logicalEyePos, desiredDelta, PLAYER_RADIUS, EYE_HEIGHT);

                    // Smooth Slope Eye-Y Tracking (velvet ramp transitions, strictly clamped below ceiling)
                    smoothedEyeY += (logicalEyePos.y - smoothedEyeY) * (1.0f - std::exp(-dt * 28.0f));
                    const float minAllowedEyeY = logicalEyePos.y - 0.12f;
                    const float maxAllowedEyeY =
                        world.sampleCeilingHeight(logicalEyePos.x, logicalEyePos.z) - 0.22f;
                    smoothedEyeY = std::max(smoothedEyeY, minAllowedEyeY);
                    smoothedEyeY = std::min(smoothedEyeY, maxAllowedEyeY);

                    // Actual horizontal velocity after wall-sliding collision resolution
                    const glm::vec2 horizStep(logicalEyePos.x - prevLogicalPos.x,
                                              logicalEyePos.z - prevLogicalPos.z);
                    const float actualSpeed = (dt > 1e-5f) ? (glm::length(horizStep) / dt) : 0.0f;

                    // Dynamic Sprint FOV & Subtle Strafe Camera Roll (+/- 0.75 deg)
                    const bool sprintingAndMoving = sprinting && hasMoveInput && (actualSpeed > 0.25f);
                    const float sprintTargetFov = std::max(camera.Zoom, std::min(camera.Zoom + 4.2f, 68.0f));
                    const float targetFov = sprintingAndMoving ? sprintTargetFov : camera.Zoom;
                    dynamicFov += (targetFov - dynamicFov) * (1.0f - std::exp(-dt * 10.0f));

                    const float targetStrafeRollDeg = strafeInput * 0.75f;
                    strafeRollDeg += (targetStrafeRollDeg - strafeRollDeg) * (1.0f - std::exp(-dt * 12.0f));

                    // Subtle natural walking head-bobbing (damped to 0 when stationary)
                    if (actualSpeed > 0.15f) {
                        const float gaitFreq = sprinting ? 6.2f : 4.5f;
                        bobPhase += dt * gaitFreq;
                        bobWeight += (1.0f - bobWeight) * (1.0f - std::exp(-10.0f * dt));
                    } else {
                        bobWeight *= std::exp(-12.0f * dt);
                        if (bobWeight < 1e-4f) {
                            bobWeight = 0.0f;
                        }
                    }

                    const float ampScale = sprinting ? 1.35f : 1.0f;
                    const glm::vec3 bobOffset =
                        glm::vec3(0.0f, std::sin(bobPhase * 2.0f) * 0.022f * ampScale * bobWeight, 0.0f) +
                        flatRight * (std::cos(bobPhase) * 0.014f * ampScale * bobWeight);
                    glm::vec3 renderEyePos(logicalEyePos.x + bobOffset.x,
                                           std::min(smoothedEyeY + bobOffset.y, maxAllowedEyeY),
                                           logicalEyePos.z + bobOffset.z);

                    int fbW = inputCtx.fbWidth;
                    int fbH = inputCtx.fbHeight;
                    glfwGetFramebufferSize(window, &fbW, &fbH);
                    if (fbW <= 0 || fbH <= 0) {
                        fbW = 1;
                        fbH = 1;
                    }

                    const std::string zoneLabel = backrooms::WorldGenerator::getZoneLabel(
                        world.sampleZone(logicalEyePos.x, logicalEyePos.z));

                    // Periodic window title refresh every 0.20s
                    titleRefreshAccum += rawDt;
                    if (titleRefreshAccum >= 0.20f) {
                        const std::string title = formatWindowTitle(
                            displayedFps, emaFrameTimeMs, logicalEyePos, zoneLabel, currentSeed);
                        glfwSetWindowTitle(window, title.c_str());
                        titleRefreshAccum = 0.0f;
                    }

                    float toastAlpha = 0.0f;
                    if (toastTimerSec > 0.0f) {
                        const float age = TOAST_DURATION_SEC - toastTimerSec;
                        const float fadeIn = std::clamp(age / 0.12f, 0.0f, 1.0f);
                        const float fadeOut = std::clamp(toastTimerSec / 0.40f, 0.0f, 1.0f);
                        toastAlpha = fadeIn * fadeOut;
                    }

                    backrooms::HudState hudState;
                    hudState.fps = displayedFps;
                    hudState.frameTimeMs = emaFrameTimeMs;
                    hudState.cameraPos = logicalEyePos;
                    hudState.cameraYawDeg = camera.Yaw;
                    hudState.cameraFovDeg = dynamicFov;
                    hudState.zoneName = zoneLabel;
                    hudState.seed = currentSeed;
                    hudState.corridorCount = world.getStats().corridorCount;
                    hudState.lightCount = world.getStats().lightCount;
                    hudState.timeSeconds = timeSec;
                    hudState.largeMinimap = largeMinimap;
                    hudState.vsyncEnabled = vsyncEnabled;
                    hudState.markAllExplored = false;
                    if (toastAlpha > 0.001f) {
                        hudState.statusToast = activeToastText;
                        hudState.statusToastAlpha = toastAlpha;
                    }

                    renderCompleteFrame(sceneShader,
                                        sceneUniforms,
                                        postShader,
                                        hudShader,
                                        world,
                                        textures,
                                        postProcessor,
                                        hud,
                                        camera,
                                        renderEyePos,
                                        dynamicFov,
                                        strafeRollDeg,
                                        FOG_PRESETS[fogPresetIdx],
                                        timeSec,
                                        fbW,
                                        fbH,
                                        hudState);

                    if (requestScreenshot) {
                        glFinish();
                        ++screenshotSeq;
                        std::ostringstream nameStream;
                        nameStream << "backrooms_" << buildTimestampString()
                                   << "_seed" << currentSeed
                                   << "_" << std::setw(2) << std::setfill('0') << screenshotSeq
                                   << ".png";
                        const std::filesystem::path shotPath =
                            std::filesystem::path("screenshots") / nameStream.str();
                        if (captureBackbufferToPng(shotPath, fbW, fbH)) {
                            triggerToast("SAVED PNG SCREENSHOT");
                            std::cout << "[Backrooms] Saved screenshot: " << shotPath.string() << "\n";
                        } else {
                            std::cerr << "[Backrooms] Error: failed to save screenshot: "
                                      << shotPath.string() << "\n";
                        }
                    }

                    glfwSwapBuffers(window);
                }

                glfwSetWindowUserPointer(window, nullptr);
            }

            hud.release();
            postProcessor.release();
            textures.release();
            world.releaseGpu();
        }

        if (sceneShader.ID != 0) {
            glDeleteProgram(sceneShader.ID);
        }
        if (postShader.ID != 0) {
            glDeleteProgram(postShader.ID);
        }
        if (hudShader.ID != 0) {
            glDeleteProgram(hudShader.ID);
        }
    }

    glfwDestroyWindow(window);
    glfwTerminate();
    return exitCode;
}
