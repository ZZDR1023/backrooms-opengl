#include "ProceduralTextures.h"
#include "Shader.h"

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#if defined(_WIN32) && !defined(_MSC_VER) && !defined(_GLIBCXX_HAS_GTHREADS)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <thread>
#endif
#include <vector>

namespace backrooms {
namespace {

constexpr int kTexSize = 512;
constexpr int kLampTexSize = 256;
constexpr float kPi = 3.14159265358979323846f;

// OpenGL anisotropic filtering extension tokens (GL_EXT_texture_filter_anisotropic / GL 4.6)
constexpr GLenum kTextureMaxAnisotropyExt    = 0x84FE;
constexpr GLenum kMaxTextureMaxAnisotropyExt = 0x84FF;

inline float saturate(float v) noexcept {
    return std::clamp(v, 0.0f, 1.0f);
}

inline float sq(float v) noexcept {
    return v * v;
}

inline float smoothstep01(float edge0, float edge1, float x) noexcept {
    const float denom = edge1 - edge0;
    if (std::abs(denom) < 1e-6f) {
        return (x >= edge1) ? 1.0f : 0.0f;
    }
    const float t = saturate((x - edge0) / denom);
    return t * t * (3.0f - 2.0f * t);
}

inline float quintic(float t) noexcept {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

inline float lerpF(float a, float b, float t) noexcept {
    return a + (b - a) * t;
}

inline glm::vec3 lerp3(const glm::vec3& a, const glm::vec3& b, float t) noexcept {
    return a + (b - a) * t;
}

inline uint8_t toByte(float v) noexcept {
    const int iv = static_cast<int>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
    return static_cast<uint8_t>(std::clamp(iv, 0, 255));
}

inline int wrapPeriod(int v, int period) noexcept {
    const int m = v % period;
    return (m < 0) ? (m + period) : m;
}

inline uint32_t hashU32(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline uint32_t hashGridPeriodic(int ix, int iy, int periodX, int periodY, uint32_t seed) noexcept {
    const uint32_t wx = static_cast<uint32_t>(wrapPeriod(ix, periodX));
    const uint32_t wy = static_cast<uint32_t>(wrapPeriod(iy, periodY));
    const uint32_t h = seed ^ (wx * 0x9e3779b1u) ^ (wy * 0x85ebca77u);
    return hashU32(h);
}

inline float hashFloatPeriodic(int ix, int iy, int periodX, int periodY, uint32_t seed) noexcept {
    const uint32_t h = hashGridPeriodic(ix, iy, periodX, periodY, seed);
    return static_cast<float>(h & 0x00ffffffu) * (1.0f / 16777215.0f);
}

// 32 isotropic 2D unit gradient vectors for fast, trig-free periodic Perlin noise
const std::array<glm::vec2, 32>& gradientTable() {
    static const std::array<glm::vec2, 32> kGrads = []() {
        std::array<glm::vec2, 32> g{};
        for (int i = 0; i < 32; ++i) {
            const float angle = (static_cast<float>(i) / 32.0f) * (2.0f * kPi);
            g[static_cast<size_t>(i)] = glm::vec2(std::cos(angle), std::sin(angle));
        }
        return g;
    }();
    return kGrads;
}

float perlinPeriodic(float u, float v, int periodX, int periodY, uint32_t seed) {
    const auto& grads = gradientTable();
    const float fx = u * static_cast<float>(periodX);
    const float fy = v * static_cast<float>(periodY);

    const int ix = static_cast<int>(std::floor(fx));
    const int iy = static_cast<int>(std::floor(fy));
    const float tx = fx - static_cast<float>(ix);
    const float ty = fy - static_cast<float>(iy);

    const glm::vec2& g00 = grads[hashGridPeriodic(ix,     iy,     periodX, periodY, seed) & 31u];
    const glm::vec2& g10 = grads[hashGridPeriodic(ix + 1, iy,     periodX, periodY, seed) & 31u];
    const glm::vec2& g01 = grads[hashGridPeriodic(ix,     iy + 1, periodX, periodY, seed) & 31u];
    const glm::vec2& g11 = grads[hashGridPeriodic(ix + 1, iy + 1, periodX, periodY, seed) & 31u];

    const float d00 = g00.x * tx + g00.y * ty;
    const float d10 = g10.x * (tx - 1.0f) + g10.y * ty;
    const float d01 = g01.x * tx + g01.y * (ty - 1.0f);
    const float d11 = g11.x * (tx - 1.0f) + g11.y * (ty - 1.0f);

    const float sx = quintic(tx);
    const float sy = quintic(ty);

    const float nx0 = lerpF(d00, d10, sx);
    const float nx1 = lerpF(d01, d11, sx);
    return saturate(0.5f + 0.68f * lerpF(nx0, nx1, sy));
}

float valueNoisePeriodic(float u, float v, int periodX, int periodY, uint32_t seed) {
    const float fx = u * static_cast<float>(periodX);
    const float fy = v * static_cast<float>(periodY);

    const int ix = static_cast<int>(std::floor(fx));
    const int iy = static_cast<int>(std::floor(fy));
    const float tx = fx - static_cast<float>(ix);
    const float ty = fy - static_cast<float>(iy);

    const float v00 = hashFloatPeriodic(ix,     iy,     periodX, periodY, seed);
    const float v10 = hashFloatPeriodic(ix + 1, iy,     periodX, periodY, seed);
    const float v01 = hashFloatPeriodic(ix,     iy + 1, periodX, periodY, seed);
    const float v11 = hashFloatPeriodic(ix + 1, iy + 1, periodX, periodY, seed);

    const float sx = quintic(tx);
    const float sy = quintic(ty);
    return lerpF(lerpF(v00, v10, sx), lerpF(v01, v11, sx), sy);
}

float fbmPeriodic(float u, float v, int basePeriodX, int basePeriodY, int octaves, float gain, uint32_t seed) {
    float sum = 0.0f;
    float amp = 0.5f;
    float norm = 0.0f;
    int px = basePeriodX;
    int py = basePeriodY;

    for (int o = 0; o < octaves; ++o) {
        sum += amp * perlinPeriodic(u, v, px, py, seed + static_cast<uint32_t>(o) * 1013u);
        norm += amp;
        amp *= gain;
        px *= 2;
        py *= 2;
    }
    return (norm > 0.0f) ? saturate(sum / norm) : 0.5f;
}

struct WorleySample {
    float f1 = 1.0f;
    float f2 = 1.0f;
};

WorleySample worleyPeriodic(float u, float v, int periodX, int periodY, uint32_t seed, float jitter = 0.85f) {
    const float fx = u * static_cast<float>(periodX);
    const float fy = v * static_cast<float>(periodY);

    const int ix = static_cast<int>(std::floor(fx));
    const int iy = static_cast<int>(std::floor(fy));
    const float tx = fx - static_cast<float>(ix);
    const float ty = fy - static_cast<float>(iy);

    float d1Sq = 100.0f;
    float d2Sq = 100.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int cx = ix + dx;
            const int cy = iy + dy;
            const float jx = 0.5f + jitter * (hashFloatPeriodic(cx, cy, periodX, periodY, seed) - 0.5f);
            const float jy = 0.5f + jitter * (hashFloatPeriodic(cx, cy, periodX, periodY, seed ^ 0x5bd1e995u) - 0.5f);

            const float ox = static_cast<float>(dx) + jx - tx;
            const float oy = static_cast<float>(dy) + jy - ty;
            const float distSq = ox * ox + oy * oy;

            if (distSq < d1Sq) {
                d2Sq = d1Sq;
                d1Sq = distSq;
            } else if (distSq < d2Sq) {
                d2Sq = distSq;
            }
        }
    }

    WorleySample res;
    res.f1 = saturate(std::sqrt(d1Sq));
    res.f2 = saturate(std::sqrt(d2Sq));
    return res;
}

float queryTargetAnisotropy() {
    if (!glGetStringi) {
        return 1.0f;
    }
    GLint numExtensions = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &numExtensions);
    bool anisoSupported = false;
    for (GLint i = 0; i < numExtensions; ++i) {
        const GLubyte* extBytes = glGetStringi(GL_EXTENSIONS, static_cast<GLuint>(i));
        if (!extBytes) {
            continue;
        }
        const char* extName = reinterpret_cast<const char*>(extBytes);
        if (std::strcmp(extName, "GL_EXT_texture_filter_anisotropic") == 0 ||
            std::strcmp(extName, "GL_ARB_texture_filter_anisotropic") == 0) {
            anisoSupported = true;
            break;
        }
    }
    if (!anisoSupported) {
        return 1.0f;
    }

    GLfloat maxAniso = 1.0f;
    glGetFloatv(kMaxTextureMaxAnisotropyExt, &maxAniso);
    while (glGetError() != GL_NO_ERROR) {
    }
    return std::clamp(std::min(maxAniso, 8.0f), 1.0f, 8.0f);
}

GLuint uploadSeamlessRGBA8(int width, int height, const std::vector<uint8_t>& data, float anisoLevel) {
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, data.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glGenerateMipmap(GL_TEXTURE_2D);
    if (anisoLevel > 1.0f) {
        glTexParameterf(GL_TEXTURE_2D, kTextureMaxAnisotropyExt, anisoLevel);
    }
    return tex;
}

// 1. Iconic Level-0 damp monochrome-yellow wallpaper (#C8B568 / #B39E4C)
void synthesizeWallpaperPixels(std::vector<uint8_t>& pixels) {
    pixels.assign(static_cast<size_t>(kTexSize * kTexSize * 4), 0);

    const glm::vec3 basePaperA(0.784f, 0.710f, 0.408f); // #C8B568
    const glm::vec3 basePaperB(0.702f, 0.620f, 0.298f); // #B39E4C
    const glm::vec3 crestTint(0.842f, 0.774f, 0.482f);  // Slightly pale embossed ink crest
    const glm::vec3 valleyTint(0.618f, 0.538f, 0.248f); // Recessed aged ochre shadow
    const glm::vec3 mottleDark(0.555f, 0.478f, 0.220f); // Damp nicotine/age mottling

    constexpr int kCols = 6;
    constexpr int kRows = 6;

    for (int y = 0; y < kTexSize; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kTexSize);
        for (int x = 0; x < kTexSize; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kTexSize);

            const float ageFbm = fbmPeriodic(u, v, 4, 4, 5, 0.52f, 0x11a7c301u);
            const float midFbm = fbmPeriodic(u, v, 16, 16, 3, 0.50f, 0x29b4e813u);
            const float fiberX = valueNoisePeriodic(u, v, 256, 48, 0x33f19077u);
            const float fiberY = valueNoisePeriodic(u, v, 48, 256, 0x47c81299u);
            const float grain  = hashFloatPeriodic(x, y, kTexSize, kTexSize, 0x5801abefu);
            const float paperFiber = 0.45f * fiberX + 0.35f * fiberY + 0.20f * grain;

            const float colPhase = u * static_cast<float>(kCols);
            const float colIndex = std::floor(colPhase);
            const float cu01 = colPhase - colIndex;

            const float fineStripe = 0.5f + 0.5f * std::cos(2.0f * kPi * u * 72.0f);
            const float pinBorderDist = std::min(cu01, 1.0f - cu01);
            const float doublePin = (1.0f - smoothstep01(0.018f, 0.042f, std::abs(pinBorderDist - 0.055f))) * 0.65f
                                  + (1.0f - smoothstep01(0.010f, 0.026f, pinBorderDist)) * 0.45f;

            const float stagger = (static_cast<int>(colIndex) & 1) ? 0.5f : 0.0f;
            const float rowPhase = v * static_cast<float>(kRows) + stagger;
            const float cv01 = rowPhase - std::floor(rowPhase);

            const float sx = (cu01 - 0.5f) * 2.0f;
            const float sy = (cv01 - 0.5f) * 2.0f;
            const float ax = std::abs(sx);
            const float ay = std::abs(sy);

            const float ogeeDist = ax * 0.92f + ay * 0.88f - 0.14f * std::sin(kPi * ax) * std::sin(kPi * ay);
            const float ogeeFrame = (1.0f - smoothstep01(0.045f, 0.105f, std::abs(ogeeDist - 0.78f))) * 0.85f;

            const float chev1 = (1.0f - smoothstep01(0.040f, 0.092f, std::abs((sy + 0.12f) - 0.62f * ax)))
                              * (1.0f - smoothstep01(0.46f, 0.56f, ax));
            const float chev2 = (1.0f - smoothstep01(0.036f, 0.085f, std::abs((sy - 0.24f) + 0.62f * ax)))
                              * (1.0f - smoothstep01(0.38f, 0.48f, ax));

            const float innerDiamond = (1.0f - smoothstep01(0.035f, 0.080f, std::abs((ax * 1.15f + ay * 1.05f) - 0.28f)));
            const float centerPip = 1.0f - smoothstep01(0.05f, 0.11f, std::sqrt(sx * sx + sy * sy));
            const float crownTip = 1.0f - smoothstep01(0.055f, 0.115f, std::sqrt(sx * sx + sq(ay - 0.54f)));

            const float motif = saturate(std::max({ogeeFrame, chev1 * 0.92f, chev2 * 0.85f,
                                                   innerDiamond * 0.90f, centerPip * 0.78f, crownTip * 0.72f}));

            glm::vec3 col = lerp3(basePaperB, basePaperA, 0.35f + 0.65f * fineStripe * 0.4f + 0.35f * midFbm);
            col = lerp3(col, valleyTint, doublePin * 0.42f);
            col = lerp3(col, valleyTint, (1.0f - motif) * 0.14f);
            col = lerp3(col, crestTint, motif * 0.68f);

            const float mottleMask = smoothstep01(0.46f, 0.82f, ageFbm);
            col = lerp3(col, mottleDark, mottleMask * 0.28f);
            col *= (0.94f + 0.12f * paperFiber);

            const float height = saturate(
                0.34f
                + 0.42f * motif
                + 0.10f * doublePin
                + 0.06f * fineStripe
                + 0.08f * (paperFiber - 0.5f)
            );

            const size_t idx = static_cast<size_t>((y * kTexSize + x) * 4);
            pixels[idx + 0] = toByte(col.r);
            pixels[idx + 1] = toByte(col.g);
            pixels[idx + 2] = toByte(col.b);
            pixels[idx + 3] = toByte(height);
        }
    }
}

// 2. Moist institutional brown-gold loop-pile carpet (#7D693A / #64522B)
void synthesizeCarpetPixels(std::vector<uint8_t>& pixels) {
    pixels.assign(static_cast<size_t>(kTexSize * kTexSize * 4), 0);

    const glm::vec3 dryLoopLight(0.535f, 0.452f, 0.255f);
    const glm::vec3 dryLoopBase(0.490f, 0.412f, 0.227f);
    const glm::vec3 loopValley(0.345f, 0.280f, 0.142f);
    const glm::vec3 dampCarpet(0.392f, 0.322f, 0.169f);
    const glm::vec3 soakedStain(0.265f, 0.212f, 0.105f);

    constexpr int kTuftsX = 128;
    constexpr int kTuftsY = 128;

    for (int y = 0; y < kTexSize; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kTexSize);
        for (int x = 0; x < kTexSize; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kTexSize);

            const float warpX = (perlinPeriodic(u, v, 4, 4, 0x71029384u) - 0.5f) * 0.14f;
            const float warpY = (perlinPeriodic(u, v, 4, 4, 0x82910475u) - 0.5f) * 0.14f;
            const float uw = u + warpX;
            const float vw = v + warpY;

            const float dampFbm = fbmPeriodic(uw, vw, 4, 4, 5, 0.55f, 0x9912bcdeu);
            const WorleySample stainCell = worleyPeriodic(uw, vw, 5, 5, 0xa731d009u, 0.90f);
            const float dampPatch = smoothstep01(0.44f, 0.76f, dampFbm * 0.72f + (1.0f - stainCell.f1) * 0.28f);
            const float stainTide = std::exp(-sq((dampFbm - 0.58f) * (1.0f / 0.055f))) * 0.35f;

            const float gx = u * static_cast<float>(kTuftsX);
            const float gy = v * static_cast<float>(kTuftsY);
            const int txIdx = static_cast<int>(std::floor(gx));
            const int tyIdx = static_cast<int>(std::floor(gy));

            const float rowShift = (tyIdx & 1) ? 0.18f : -0.18f;
            const float lx = (gx - static_cast<float>(txIdx)) - 0.5f;
            const float ly = (gy - static_cast<float>(tyIdx)) - 0.5f;

            const float tuftRand = hashFloatPeriodic(txIdx, tyIdx, kTuftsX, kTuftsY, 0xb142f771u);
            const float tuftTintRand = hashFloatPeriodic(txIdx, tyIdx, kTuftsX, kTuftsY, 0xc9831a55u);

            const float rx = (lx + (tuftRand - 0.5f) * 0.16f) * 1.65f;
            const float ry = (ly + rowShift * lx) * 1.95f;
            const float r2 = rx * rx + ry * ry;
            const float tuftCrown = saturate(1.0f - smoothstep01(0.18f, 0.95f, r2));

            const float yarnTwist = 0.5f + 0.5f * std::sin((lx * 2.2f + ly * 1.4f) * 2.0f * kPi);
            const float microGrain = hashFloatPeriodic(x, y, kTexSize, kTexSize, 0xd4118823u);

            glm::vec3 yarnCol = lerp3(dryLoopBase, dryLoopLight, tuftTintRand * 0.65f + yarnTwist * 0.25f);
            glm::vec3 col = lerp3(loopValley, yarnCol, 0.28f + 0.72f * tuftCrown);

            col = lerp3(col, dampCarpet, dampPatch * 0.62f);
            col = lerp3(col, soakedStain, smoothstep01(0.62f, 0.92f, dampPatch) * 0.55f + stainTide * 0.45f);
            col *= (0.92f + 0.16f * microGrain);

            const float matFactor = 1.0f - 0.22f * dampPatch;
            const float height = saturate(
                (0.18f + 0.64f * tuftCrown * (0.85f + 0.15f * tuftRand) + 0.10f * yarnTwist) * matFactor
                + 0.08f * microGrain
            );

            const size_t idx = static_cast<size_t>((y * kTexSize + x) * 4);
            pixels[idx + 0] = toByte(col.r);
            pixels[idx + 1] = toByte(col.g);
            pixels[idx + 2] = toByte(col.b);
            pixels[idx + 3] = toByte(height);
        }
    }
}

// 3. Suspended acoustic mineral-fiber ceiling grid (~#D5D2C4, 1 repeat = exact 0.60m x 0.60m tile)
void synthesizeCeilingPixels(std::vector<uint8_t>& pixels) {
    pixels.assign(static_cast<size_t>(kTexSize * kTexSize * 4), 0);

    const glm::vec3 mineralBase(0.835f, 0.824f, 0.769f);
    const glm::vec3 mineralWarm(0.805f, 0.786f, 0.718f);
    const glm::vec3 pinholeCol(0.415f, 0.402f, 0.365f);
    const glm::vec3 tBarMetal(0.715f, 0.706f, 0.658f);
    const glm::vec3 tBarSeam(0.355f, 0.345f, 0.315f);
    const glm::vec3 waterRingCol(0.675f, 0.618f, 0.468f);

    for (int y = 0; y < kTexSize; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kTexSize);
        for (int x = 0; x < kTexSize; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kTexSize);

            const float edgeU = std::min(u, 1.0f - u);
            const float edgeV = std::min(v, 1.0f - v);
            const float edgeDist = std::min(edgeU, edgeV);

            const float onTBar = 1.0f - smoothstep01(0.0185f, 0.0215f, edgeDist);
            const float centerSpine = (1.0f - smoothstep01(0.002f, 0.006f, edgeDist)) * onTBar;
            const float gapShadow = (1.0f - smoothstep01(0.0025f, 0.0075f, std::abs(edgeDist - 0.022f)));
            const float chamferSlope = smoothstep01(0.022f, 0.040f, edgeDist);

            const float mineralFbm = fbmPeriodic(u, v, 8, 8, 4, 0.52f, 0x1094ab21u);
            const float plasterGrain = hashFloatPeriodic(x, y, kTexSize, kTexSize, 0x2281cd34u);

            const WorleySample pinA = worleyPeriodic(u, v, 56, 56, 0x3372ef45u, 0.92f);
            const WorleySample pinB = worleyPeriodic(u, v, 88, 88, 0x4463ab56u, 0.92f);
            const float holeA = (1.0f - smoothstep01(0.08f, 0.17f, pinA.f1));
            const float holeB = (1.0f - smoothstep01(0.06f, 0.14f, pinB.f1));

            const float fissureNoise = perlinPeriodic(u, v, 44, 18, 0x5519cd67u);
            const float fissureMask = smoothstep01(0.75f, 0.88f, fissureNoise) * 0.55f;
            const float pinholeMask = saturate(std::max(holeA, holeB * 0.85f) + fissureMask) * chamferSlope;

            const float warpU = (perlinPeriodic(u, v, 5, 5, 0x6601ef78u) - 0.5f) * 0.16f;
            const float warpV = (perlinPeriodic(u, v, 5, 5, 0x7792ab89u) - 0.5f) * 0.16f;
            const float dx = (u - 0.64f + warpU);
            const float dy = (v - 0.37f + warpV);
            const float ringR = std::sqrt(dx * dx + dy * dy);
            const float stainInterior = 1.0f - smoothstep01(0.14f, 0.25f, ringR);
            const float stainEdgeRing = std::exp(-sq((ringR - 0.21f) * (1.0f / 0.026f)));
            const float waterStain = saturate(stainInterior * 0.38f + stainEdgeRing * 0.72f) * chamferSlope;

            glm::vec3 tileCol = lerp3(mineralWarm, mineralBase, mineralFbm);
            tileCol = lerp3(tileCol, waterRingCol, waterStain * 0.42f);
            tileCol = lerp3(tileCol, pinholeCol, pinholeMask * 0.78f);
            tileCol *= (0.95f + 0.10f * plasterGrain);

            const float bevelShade = 0.84f + 0.16f * chamferSlope;
            glm::vec3 col = tileCol * bevelShade;
            const glm::vec3 railCol = tBarMetal * (0.95f + 0.08f * centerSpine);
            col = lerp3(col, railCol, onTBar);
            col = lerp3(col, tBarSeam, gapShadow * 0.72f);

            float height = 0.78f * chamferSlope + 0.34f * onTBar + 0.06f * centerSpine;
            height -= 0.22f * gapShadow;
            height -= 0.42f * pinholeMask;
            height += 0.07f * (mineralFbm - 0.5f) * chamferSlope + 0.05f * (plasterGrain - 0.5f);
            height = saturate(height);

            const size_t idx = static_cast<size_t>((y * kTexSize + x) * 4);
            pixels[idx + 0] = toByte(col.r);
            pixels[idx + 1] = toByte(col.g);
            pixels[idx + 2] = toByte(col.b);
            pixels[idx + 3] = toByte(height);
        }
    }
}

// 4. 4-channel seamless periodic noise (R = low-freq FBM, G = mid-freq FBM, B = cellular/stain, A = high-freq grain)
void synthesizeNoisePixels(std::vector<uint8_t>& pixels) {
    pixels.assign(static_cast<size_t>(kTexSize * kTexSize * 4), 0);

    for (int y = 0; y < kTexSize; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kTexSize);
        for (int x = 0; x < kTexSize; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kTexSize);

            const float lowFbm = fbmPeriodic(u, v, 4, 4, 5, 0.54f, 0x81a2b3c4u);
            const float midFbm = fbmPeriodic(u, v, 16, 16, 4, 0.50f, 0x92b3c4d5u);

            const float wx = (perlinPeriodic(u, v, 6, 6, 0xa3c4d5e6u) - 0.5f) * 0.12f;
            const float wy = (perlinPeriodic(u, v, 6, 6, 0xb4d5e6f7u) - 0.5f) * 0.12f;
            const WorleySample cellA = worleyPeriodic(u + wx, v + wy, 6, 6, 0xc5e6f708u, 0.90f);
            const WorleySample cellB = worleyPeriodic(u - wy, v + wx, 12, 12, 0xd6f70819u, 0.85f);
            const float puddleCore = 1.0f - smoothstep01(0.05f, 0.68f, cellA.f1);
            const float cellEdge = 1.0f - smoothstep01(0.02f, 0.22f, cellB.f2 - cellB.f1);
            const float cellularStain = saturate(puddleCore * 0.62f + lowFbm * 0.26f + cellEdge * 0.12f);

            const float fineVal = valueNoisePeriodic(u, v, 128, 128, 0xe708192au);
            const float hashGrain = hashFloatPeriodic(x, y, kTexSize, kTexSize, 0xf8192a3bu);
            const float highGrain = saturate(0.35f * fineVal + 0.65f * hashGrain);

            const size_t idx = static_cast<size_t>((y * kTexSize + x) * 4);
            pixels[idx + 0] = toByte(lowFbm);
            pixels[idx + 1] = toByte(midFbm);
            pixels[idx + 2] = toByte(cellularStain);
            pixels[idx + 3] = toByte(highGrain);
        }
    }
}

// 5. Fluorescent Prismatic Diffuser & Light-Spot Texture (256x256 RGBA8, bound to GL_TEXTURE4)
//    .rgb: warm-white twin phosphor tube bright bands + K12 acrylic diamond prism refraction +
//          aged ballast cathode end-darkening + dust speckles inside diffuser tray
//    .a:   crisp K12 prismatic micro-pyramid surface relief heightmap
void synthesizeLampPixels(std::vector<uint8_t>& pixels) {
    pixels.assign(static_cast<size_t>(kLampTexSize * kLampTexSize * 4), 0);

    const glm::vec3 hotPhosphor(1.000f, 0.988f, 0.935f);  // Intense warm-white halophosphate tube core
    const glm::vec3 scatterMilk(0.955f, 0.902f, 0.745f);  // Warm milky-acrylic lateral scatter
    const glm::vec3 trayMargin(0.745f, 0.678f, 0.492f);   // Aged UV-yellowed styrene perimeter tray
    const glm::vec3 ballastDark(0.455f, 0.402f, 0.295f);  // Sputtered cathode / aged ballast end darkening
    const glm::vec3 dustTint(0.330f, 0.295f, 0.225f);     // Trapped dust & debris specks inside lens tray

    constexpr int kPrismCols = 32;
    constexpr int kPrismRows = 64;

    for (int y = 0; y < kLampTexSize; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kLampTexSize);
        const float edgeV = std::min(v, 1.0f - v);

        for (int x = 0; x < kLampTexSize; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kLampTexSize);
            const float edgeU = std::min(u, 1.0f - u);

            // Twin parallel T8 phosphor tube bright-spot bands symmetric across u in [0, 1]
            const float tubeLeft  = std::exp(-sq((u - 0.27f) * (1.0f / 0.115f)));
            const float tubeRight = std::exp(-sq((u - 0.73f) * (1.0f / 0.115f)));
            const float trayGlow  = std::exp(-sq((u - 0.50f) * (1.0f / 0.400f))) * 0.36f;
            const float spotBand  = saturate((tubeLeft + tubeRight) * 0.78f + trayGlow);

            // Micro-extruded K12 acrylic diamond / octagonal pyramid grid (strictly integer-periodic)
            const float px = u * static_cast<float>(kPrismCols);
            const float py = v * static_cast<float>(kPrismRows);
            const float fu = (px - std::floor(px)) - 0.5f; // [-0.5, 0.5)
            const float fv = (py - std::floor(py)) - 0.5f; // [-0.5, 0.5)

            const float l1Dist = (std::abs(fu) + std::abs(fv));             // [0..1] diamond pyramid
            const float linfDist = std::max(std::abs(fu), std::abs(fv)) * 2.0f; // [0..1] square pyramid
            const float diamondPyramid = saturate(1.0f - l1Dist * 1.35f);
            const float squareBevel    = saturate(1.0f - linfDist * 0.92f);
            const float prismRelief    = saturate(0.65f * diamondPyramid + 0.35f * squareBevel);
            const float prismGroove    = 1.0f - smoothstep01(0.04f, 0.22f, prismRelief);

            // Refractive internal-reflection facet sparkle across opposing pyramid slopes
            const float slopeSparkle = 0.5f + 0.5f * ((fu > 0.0f ? 0.55f : -0.45f) + (fv > 0.0f ? 0.35f : -0.35f));

            // Aged UV acrylic yellowing + subtle cathode/ballast end-darkening near v=0 and v=1
            const float ageFbm = fbmPeriodic(u, v, 4, 8, 4, 0.52f, 0x67a1bc09u);
            const float endMask = (1.0f - smoothstep01(0.018f, 0.155f, edgeV)) * (0.68f + 0.32f * ageFbm);
            const float bezelShadow = (1.0f - smoothstep01(0.008f, 0.055f, edgeU)) * 0.38f
                                    + (1.0f - smoothstep01(0.006f, 0.035f, edgeV)) * 0.32f;

            // Fine dust speckles & trapped debris settled inside the diffuser tray
            const WorleySample dustA = worleyPeriodic(u, v, 24, 48, 0x78b2cd1au, 0.92f);
            const WorleySample dustB = worleyPeriodic(u, v, 40, 80, 0x89c3de2bu, 0.90f);
            const float speckA = (1.0f - smoothstep01(0.05f, 0.13f, dustA.f1)) * smoothstep01(0.42f, 0.80f, ageFbm);
            const float speckB = (1.0f - smoothstep01(0.04f, 0.10f, dustB.f1)) * 0.65f;
            const float dustMask = saturate(std::max(speckA, speckB));
            const float fineGrain = hashFloatPeriodic(x, y, kLampTexSize, kLampTexSize, 0x9ad4ef3cu);

            // Compose warm-white twin-tube diffuser RGB
            glm::vec3 col = lerp3(trayMargin, scatterMilk, smoothstep01(0.08f, 0.58f, spotBand));
            col = lerp3(col, hotPhosphor, smoothstep01(0.48f, 0.96f, spotBand));

            // Modulate by K12 acrylic diamond facet refraction
            const float prismOptics = 0.87f + 0.18f * prismRelief + 0.06f * slopeSparkle - 0.09f * prismGroove;
            col *= prismOptics;

            // Apply aged ballast end-darkening, perimeter tray shadow, and settled dust specks
            col = lerp3(col, ballastDark, saturate(endMask * 0.58f + bezelShadow * 0.45f));
            col = lerp3(col, dustTint, dustMask * 0.48f);
            col *= (0.97f + 0.06f * fineGrain);

            // K12 prismatic micro-pyramid surface relief heightmap in .a
            const float height = saturate(
                0.14f
                + 0.74f * prismRelief
                - 0.10f * prismGroove
                + 0.06f * (fineGrain - 0.5f)
            );

            const size_t idx = static_cast<size_t>((y * kLampTexSize + x) * 4);
            pixels[idx + 0] = toByte(col.r);
            pixels[idx + 1] = toByte(col.g);
            pixels[idx + 2] = toByte(col.b);
            pixels[idx + 3] = toByte(height);
        }
    }
}

} // namespace

// ============================================================================
// ProceduralTextures
// ============================================================================

ProceduralTextures::~ProceduralTextures() {
    release();
}

void ProceduralTextures::init() {
    const auto tStart = std::chrono::steady_clock::now();

    release();

    // Prime static gradient table on main thread prior to parallel worker execution
    (void)gradientTable();

    std::vector<uint8_t> wallpaperPixels;
    std::vector<uint8_t> carpetPixels;
    std::vector<uint8_t> ceilingPixels;
    std::vector<uint8_t> noisePixels;
    std::vector<uint8_t> lampPixels;

    // Synthesize all 5 procedural RGBA8 pixel buffers concurrently across worker threads
#if defined(_WIN32) && !defined(_MSC_VER) && !defined(_GLIBCXX_HAS_GTHREADS)
    struct WinTask {
        void (*fn)(std::vector<uint8_t>&);
        std::vector<uint8_t>* buf;
    };
    std::array<WinTask, 5> tasks = {{
        {&synthesizeWallpaperPixels, &wallpaperPixels},
        {&synthesizeCarpetPixels,    &carpetPixels},
        {&synthesizeCeilingPixels,   &ceilingPixels},
        {&synthesizeNoisePixels,     &noisePixels},
        {&synthesizeLampPixels,      &lampPixels}
    }};
    auto threadEntry = [](LPVOID param) -> DWORD {
        auto* task = static_cast<WinTask*>(param);
        task->fn(*task->buf);
        return 0;
    };
    HANDLE handles[5]{};
    int handleCount = 0;
    for (int i = 0; i < 5; ++i) {
        HANDLE h = CreateThread(nullptr, 0, +threadEntry, &tasks[static_cast<size_t>(i)], 0, nullptr);
        if (h != nullptr) {
            handles[handleCount++] = h;
        } else {
            tasks[static_cast<size_t>(i)].fn(*tasks[static_cast<size_t>(i)].buf);
        }
    }
    if (handleCount > 0) {
        WaitForMultipleObjects(static_cast<DWORD>(handleCount), handles, TRUE, INFINITE);
        for (int i = 0; i < handleCount; ++i) {
            CloseHandle(handles[i]);
        }
    }
#else
    std::array<std::thread, 5> workers = {
        std::thread([&wallpaperPixels]() { synthesizeWallpaperPixels(wallpaperPixels); }),
        std::thread([&carpetPixels]()    { synthesizeCarpetPixels(carpetPixels); }),
        std::thread([&ceilingPixels]()   { synthesizeCeilingPixels(ceilingPixels); }),
        std::thread([&noisePixels]()     { synthesizeNoisePixels(noisePixels); }),
        std::thread([&lampPixels]()      { synthesizeLampPixels(lampPixels); })
    };

    for (auto& worker : workers) {
        if (worker.joinable()) {
            worker.join();
        }
    }
#endif

    // Upload all 5 textures + generate mipmaps + apply up to 8x hardware anisotropic filtering on main GL thread
    const float anisoLevel = queryTargetAnisotropy();
    texWallpaper_ = uploadSeamlessRGBA8(kTexSize,     kTexSize,     wallpaperPixels, anisoLevel);
    texCarpet_    = uploadSeamlessRGBA8(kTexSize,     kTexSize,     carpetPixels,    anisoLevel);
    texCeiling_   = uploadSeamlessRGBA8(kTexSize,     kTexSize,     ceilingPixels,   anisoLevel);
    texNoise_     = uploadSeamlessRGBA8(kTexSize,     kTexSize,     noisePixels,     anisoLevel);
    texLamp_      = uploadSeamlessRGBA8(kLampTexSize, kLampTexSize, lampPixels,      anisoLevel);

    glBindTexture(GL_TEXTURE_2D, 0);

    const auto tEnd = std::chrono::steady_clock::now();
    initTimeMs_ = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
}

void ProceduralTextures::bindAll() const {
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, texWallpaper_);

    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, texCarpet_);

    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, texCeiling_);

    glActiveTexture(GL_TEXTURE3);
    glBindTexture(GL_TEXTURE_2D, texNoise_);

    glActiveTexture(GL_TEXTURE4);
    glBindTexture(GL_TEXTURE_2D, texLamp_);

    glActiveTexture(GL_TEXTURE0);
}

void ProceduralTextures::release() {
    if (texWallpaper_ != 0) {
        glDeleteTextures(1, &texWallpaper_);
        texWallpaper_ = 0;
    }
    if (texCarpet_ != 0) {
        glDeleteTextures(1, &texCarpet_);
        texCarpet_ = 0;
    }
    if (texCeiling_ != 0) {
        glDeleteTextures(1, &texCeiling_);
        texCeiling_ = 0;
    }
    if (texNoise_ != 0) {
        glDeleteTextures(1, &texNoise_);
        texNoise_ = 0;
    }
    if (texLamp_ != 0) {
        glDeleteTextures(1, &texLamp_);
        texLamp_ = 0;
    }
}

// ============================================================================
// PostProcessor
// ============================================================================

PostProcessor::~PostProcessor() {
    release();
}

void PostProcessor::init(int width, int height) {
    release();

    const int safeW = std::max(width, 1);
    const int safeH = std::max(height, 1);

    // Oversized fullscreen triangle: eliminates diagonal quad seam helper-lane overdraw
    const float fullscreenTriVertices[] = {
        // pos.xy       // uv.xy
        -1.0f, -1.0f,   0.0f, 0.0f,
         3.0f, -1.0f,   2.0f, 0.0f,
        -1.0f,  3.0f,   0.0f, 2.0f
    };

    glGenVertexArrays(1, &quadVao_);
    glGenBuffers(1, &quadVbo_);
    glBindVertexArray(quadVao_);
    glBindBuffer(GL_ARRAY_BUFFER, quadVbo_);
    glBufferData(GL_ARRAY_BUFFER, sizeof(fullscreenTriVertices), fullscreenTriVertices, GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), reinterpret_cast<void*>(0));

    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), reinterpret_cast<void*>(2 * sizeof(float)));

    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    glGenFramebuffers(1, &fbo_);
    createAttachments(safeW, safeH);
}

void PostProcessor::createAttachments(int width, int height) {
    width_ = std::max(width, 1);
    height_ = std::max(height, 1);

    if (colorTex_ != 0) {
        glDeleteTextures(1, &colorTex_);
        colorTex_ = 0;
    }
    if (rboDepth_ != 0) {
        glDeleteRenderbuffers(1, &rboDepth_);
        rboDepth_ = 0;
    }

    glBindFramebuffer(GL_FRAMEBUFFER, fbo_);

    glGenTextures(1, &colorTex_);
    glBindTexture(GL_TEXTURE_2D, colorTex_);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, width_, height_, 0, GL_RGBA, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colorTex_, 0);

    glGenRenderbuffers(1, &rboDepth_);
    glBindRenderbuffer(GL_RENDERBUFFER, rboDepth_);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, width_, height_);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rboDepth_);

    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        std::cerr << "ERROR::POSTPROCESSOR::FRAMEBUFFER_NOT_COMPLETE ("
                  << width_ << "x" << height_ << ")" << std::endl;
    }

    glBindTexture(GL_TEXTURE_2D, 0);
    glBindRenderbuffer(GL_RENDERBUFFER, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void PostProcessor::resize(int width, int height) {
    if (width <= 0 || height <= 0) {
        return;
    }
    if (fbo_ == 0) {
        init(width, height);
        return;
    }
    if (width == width_ && height == height_) {
        return;
    }
    createAttachments(width, height);
}

void PostProcessor::beginScenePass() const {
    glBindFramebuffer(GL_FRAMEBUFFER, fbo_);
    glViewport(0, 0, width_, height_);
    glEnable(GL_DEPTH_TEST);
    // Match linear-space uFogColor so any distance-culled background pixel blends seamlessly into infinite fog
    glClearColor(0.105f, 0.088f, 0.042f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
}

void PostProcessor::endSceneAndDrawPost(const Shader& postShader, float timeSeconds) {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, width_, height_);
    glDisable(GL_DEPTH_TEST);

    postShader.use();
    if (cachedProgram_ != postShader.ID) {
        cachedProgram_ = postShader.ID;
        locSceneTex_   = glGetUniformLocation(cachedProgram_, "uSceneTex");
        locResolution_ = glGetUniformLocation(cachedProgram_, "uResolution");
        locTime_       = glGetUniformLocation(cachedProgram_, "uTime");
    }

    if (locSceneTex_ >= 0) {
        glUniform1i(locSceneTex_, 0);
    }
    if (locResolution_ >= 0) {
        glUniform2f(locResolution_, static_cast<float>(width_), static_cast<float>(height_));
    }
    if (locTime_ >= 0) {
        glUniform1f(locTime_, timeSeconds);
    }

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, colorTex_);

    glBindVertexArray(quadVao_);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glBindVertexArray(0);

    glEnable(GL_DEPTH_TEST);
}

void PostProcessor::release() {
    if (colorTex_ != 0) {
        glDeleteTextures(1, &colorTex_);
        colorTex_ = 0;
    }
    if (rboDepth_ != 0) {
        glDeleteRenderbuffers(1, &rboDepth_);
        rboDepth_ = 0;
    }
    if (fbo_ != 0) {
        glDeleteFramebuffers(1, &fbo_);
        fbo_ = 0;
    }
    if (quadVbo_ != 0) {
        glDeleteBuffers(1, &quadVbo_);
        quadVbo_ = 0;
    }
    if (quadVao_ != 0) {
        glDeleteVertexArrays(1, &quadVao_);
        quadVao_ = 0;
    }
    cachedProgram_ = 0;
    locSceneTex_   = -1;
    locResolution_ = -1;
    locTime_       = -1;
    width_ = 0;
    height_ = 0;
}

} // namespace backrooms
