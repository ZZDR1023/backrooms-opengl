#include "HudMinimap.h"
#include "Shader.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <utility>

namespace backrooms {

namespace {

constexpr float kPi       = 3.1415926535f;
constexpr float kTwoPi    = 2.0f * kPi;
constexpr float kDegToRad = kPi / 180.0f;

inline glm::vec4 rgba(int r, int g, int b, float a) {
    return glm::vec4(
        static_cast<float>(r) / 255.0f,
        static_cast<float>(g) / 255.0f,
        static_cast<float>(b) / 255.0f,
        a
    );
}

// Crisp 5x7 pixel bitmap glyph table (each row stores 5 bits: bit 4 = col 0, bit 0 = col 4)
std::array<uint8_t, 7> getGlyph5x7(char rawChar) {
    char c = rawChar;
    if (c >= 'a' && c <= 'z') {
        c = static_cast<char>(c - 'a' + 'A');
    }

    switch (c) {
        case 'A': return {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11};
        case 'B': return {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E};
        case 'C': return {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E};
        case 'D': return {0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C};
        case 'E': return {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F};
        case 'F': return {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10};
        case 'G': return {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F};
        case 'H': return {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11};
        case 'I': return {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E};
        case 'J': return {0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C};
        case 'K': return {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11};
        case 'L': return {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F};
        case 'M': return {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11};
        case 'N': return {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11};
        case 'O': return {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E};
        case 'P': return {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10};
        case 'Q': return {0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D};
        case 'R': return {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11};
        case 'S': return {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E};
        case 'T': return {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04};
        case 'U': return {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E};
        case 'V': return {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04};
        case 'W': return {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11};
        case 'X': return {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11};
        case 'Y': return {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04};
        case 'Z': return {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F};

        case '0': return {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E};
        case '1': return {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E};
        case '2': return {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F};
        case '3': return {0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E};
        case '4': return {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02};
        case '5': return {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E};
        case '6': return {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E};
        case '7': return {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08};
        case '8': return {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E};
        case '9': return {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C};

        case ' ': return {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
        case ':': return {0x00, 0x00, 0x04, 0x00, 0x00, 0x04, 0x00};
        case ';': return {0x00, 0x00, 0x04, 0x00, 0x00, 0x04, 0x08};
        case '.': return {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04};
        case ',': return {0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x08};
        case '-': return {0x00, 0x00, 0x00, 0x0E, 0x00, 0x00, 0x00};
        case '+': return {0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00};
        case '(': return {0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02};
        case ')': return {0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08};
        case '/': return {0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10};
        case '\\': return {0x10, 0x08, 0x08, 0x04, 0x02, 0x02, 0x01};
        case '[': return {0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E};
        case ']': return {0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E};
        case '|': return {0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04};
        case '%': return {0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13};
        case '#': return {0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A};
        case '?': return {0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04};
        case '_': return {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F};
        case '!': return {0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04};
        case '&': return {0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D};
        case '*': return {0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00};
        case '=': return {0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00};
        case '<': return {0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02};
        case '>': return {0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08};
        case '\'': return {0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00};
        case '"': return {0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00};
        default:  return {0x1F, 0x11, 0x00, 0x04, 0x00, 0x11, 0x1F};
    }
}

float measureTextWidth(const std::string& text, float pixelScale) {
    if (text.empty()) {
        return 0.0f;
    }
    return (static_cast<float>(text.size()) * 6.0f - 1.0f) * pixelScale;
}

// Detects the exact world-space NW corner of grid cell (0, 0) using WorldGenerator::sampleZone
glm::vec2 detectWorldGridOrigin(const WorldGenerator& world, uint32_t seed) {
    struct CachedOrigin {
        bool valid = false;
        uint32_t seed = 0;
        int corridorCount = -1;
        float spawnX = 0.0f;
        float spawnZ = 0.0f;
        glm::vec2 origin{0.0f};
    };
    static CachedOrigin cache;

    const glm::vec3 spawnPos = world.getSpawnPosition();
    const int corridors = world.getStats().corridorCount;
    if (cache.valid &&
        cache.seed == seed &&
        cache.corridorCount == corridors &&
        std::abs(cache.spawnX - spawnPos.x) < 1e-4f &&
        std::abs(cache.spawnZ - spawnPos.z) < 1e-4f) {
        return cache.origin;
    }

    const int gw = world.gridWidth();
    const int gh = world.gridHeight();
    const float cs = world.cellSize();

    const std::array<glm::vec2, 3> candidates = {
        glm::vec2(-0.5f * static_cast<float>(gw) * cs, -0.5f * static_cast<float>(gh) * cs),
        glm::vec2(0.0f, 0.0f),
        glm::vec2(-0.5f * cs, -0.5f * cs)
    };

    auto scoreOrigin = [&](const glm::vec2& cand, int& walkableMatched, int& walkableTotal) {
        int score = 0;
        walkableMatched = 0;
        walkableTotal = 0;
        for (int gz = 0; gz < gh; ++gz) {
            for (int gx = 0; gx < gw; ++gx) {
                const MapCell& cell = world.getCell(gx, gz);
                const ZoneType expected = cell.walkable ? cell.zone : ZoneType::Empty;
                if (cell.walkable) {
                    ++walkableTotal;
                }
                const float wx = cand.x + (static_cast<float>(gx) + 0.5f) * cs;
                const float wz = cand.y + (static_cast<float>(gz) + 0.5f) * cs;
                if (world.sampleZone(wx, wz) == expected) {
                    score += cell.walkable ? 4 : 1;
                    if (cell.walkable) {
                        ++walkableMatched;
                    }
                }
            }
        }
        return score;
    };

    int bestScore = -1;
    glm::vec2 bestOrigin = candidates[0];
    int bestWalkableMatched = 0;
    int walkableTotal = 0;

    for (const glm::vec2& cand : candidates) {
        int wMatched = 0;
        int wTotal = 0;
        const int sc = scoreOrigin(cand, wMatched, wTotal);
        walkableTotal = wTotal;
        if (sc > bestScore) {
            bestScore = sc;
            bestOrigin = cand;
            bestWalkableMatched = wMatched;
        }
    }

    // Fallback if WorldGenerator uses a non-standard origin offset
    if (walkableTotal > 0 && bestWalkableMatched < walkableTotal) {
        for (int gz = 0; gz < gh; ++gz) {
            for (int gx = 0; gx < gw; ++gx) {
                if (!world.getCell(gx, gz).walkable) {
                    continue;
                }
                const glm::vec2 cand(
                    spawnPos.x - (static_cast<float>(gx) + 0.5f) * cs,
                    spawnPos.z - (static_cast<float>(gz) + 0.5f) * cs
                );
                int wMatched = 0;
                int wTotal = 0;
                const int sc = scoreOrigin(cand, wMatched, wTotal);
                if (sc > bestScore) {
                    bestScore = sc;
                    bestOrigin = cand;
                    bestWalkableMatched = wMatched;
                }
                if (bestWalkableMatched == walkableTotal) {
                    break;
                }
            }
            if (bestWalkableMatched == walkableTotal) {
                break;
            }
        }
    }

    cache.valid = true;
    cache.seed = seed;
    cache.corridorCount = corridors;
    cache.spawnX = spawnPos.x;
    cache.spawnZ = spawnPos.z;
    cache.origin = bestOrigin;
    return bestOrigin;
}

glm::vec4 getZoneFloorColor(ZoneType zone) {
    switch (zone) {
        case ZoneType::FlatUpper:
            return rgba(196, 178, 108, 0.78f);
        case ZoneType::RampNorth:
        case ZoneType::RampSouth:
        case ZoneType::RampEast:
        case ZoneType::RampWest:
            return rgba(228, 138, 52, 0.88f);
        case ZoneType::FlatLower:
            return rgba(98, 122, 110, 0.82f);
        case ZoneType::PillarHall:
            return rgba(86, 118, 124, 0.85f);
        case ZoneType::AnomalyRoom:
            return rgba(72, 195, 182, 0.88f);
        case ZoneType::Empty:
        default:
            return rgba(0, 0, 0, 0.0f);
    }
}

bool isRampZone(ZoneType zone) {
    return zone == ZoneType::RampNorth ||
           zone == ZoneType::RampSouth ||
           zone == ZoneType::RampEast  ||
           zone == ZoneType::RampWest;
}

glm::vec2 getRampDirection(const MapCell& cell) {
    const float gradX = ((cell.hNE + cell.hSE) - (cell.hNW + cell.hSW)) * 0.5f;
    const float gradZ = ((cell.hSW + cell.hSE) - (cell.hNW + cell.hNE)) * 0.5f;
    const float lenSq = gradX * gradX + gradZ * gradZ;
    if (lenSq > 1e-4f) {
        const float invLen = 1.0f / std::sqrt(lenSq);
        return glm::vec2(gradX * invLen, gradZ * invLen);
    }
    switch (cell.zone) {
        case ZoneType::RampNorth: return glm::vec2(0.0f, -1.0f);
        case ZoneType::RampSouth: return glm::vec2(0.0f,  1.0f);
        case ZoneType::RampEast:  return glm::vec2(1.0f,  0.0f);
        case ZoneType::RampWest:  return glm::vec2(-1.0f, 0.0f);
        default:                  return glm::vec2(0.0f, -1.0f);
    }
}

// 52% dimmed architectural blueprint tint for not-yet-visited corridors
inline glm::vec4 applyBlueprintFog(const glm::vec4& fullColor, bool explored) {
    if (explored) {
        return fullColor;
    }
    return glm::vec4(
        fullColor.r * 0.52f,
        fullColor.g * 0.52f,
        fullColor.b * 0.52f,
        fullColor.a * 0.86f
    );
}

} // namespace

HudMinimap::~HudMinimap() {
    release();
}

void HudMinimap::init() {
    release();

    auto setupHudAttributes = []() {
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(
            0, 2, GL_FLOAT, GL_FALSE,
            sizeof(HudVertex),
            reinterpret_cast<void*>(offsetof(HudVertex, pos))
        );

        glEnableVertexAttribArray(1);
        glVertexAttribPointer(
            1, 4, GL_FLOAT, GL_FALSE,
            sizeof(HudVertex),
            reinterpret_cast<void*>(offsetof(HudVertex, color))
        );
    };

    // Layer 1: Cached Static Minimap + Legend + Reticle + Keycap Bar (GL_STATIC_DRAW)
    glGenVertexArrays(1, &staticVao_);
    glGenBuffers(1, &staticVbo_);
    glBindVertexArray(staticVao_);
    glBindBuffer(GL_ARRAY_BUFFER, staticVbo_);
    setupHudAttributes();

    // Layer 2: Dynamic Streaming Telemetry + Player FOV/Arrow + Toast (GL_STREAM_DRAW)
    glGenVertexArrays(1, &vao_);
    glGenBuffers(1, &vbo_);
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    setupHudAttributes();

    dynamicVboCapacityBytes_ = static_cast<size_t>(4096) * sizeof(HudVertex);
    glBufferData(
        GL_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(dynamicVboCapacityBytes_),
        nullptr,
        GL_STREAM_DRAW
    );

    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);

    staticBatch_.reserve(16384);
    batch_.reserve(4096);

    explored_.fill(0);
    exploredCount_ = 0;
    trackedSeed_ = 0;
    staticValid_ = false;
    staticVertCount_ = 0;
    cachedExploredCount_ = -1;
}

void HudMinimap::release() {
    if (staticVao_ != 0) {
        if (glad_glDeleteVertexArrays != nullptr) {
            glDeleteVertexArrays(1, &staticVao_);
        }
        staticVao_ = 0;
    }
    if (staticVbo_ != 0) {
        if (glad_glDeleteBuffers != nullptr) {
            glDeleteBuffers(1, &staticVbo_);
        }
        staticVbo_ = 0;
    }
    if (vao_ != 0) {
        if (glad_glDeleteVertexArrays != nullptr) {
            glDeleteVertexArrays(1, &vao_);
        }
        vao_ = 0;
    }
    if (vbo_ != 0) {
        if (glad_glDeleteBuffers != nullptr) {
            glDeleteBuffers(1, &vbo_);
        }
        vbo_ = 0;
    }

    staticVertCount_ = 0;
    dynamicVboCapacityBytes_ = 0;
    staticValid_ = false;
    cachedHudProg_ = 0;
    locScreenSize_ = -1;
}

void HudMinimap::pushTriangle(const glm::vec2& a, const glm::vec2& b, const glm::vec2& c,
                              const glm::vec4& color) {
    batch_.push_back(HudVertex{a, color});
    batch_.push_back(HudVertex{b, color});
    batch_.push_back(HudVertex{c, color});
}

void HudMinimap::pushQuadTo(std::vector<HudVertex>& dst,
                            float x, float y, float w, float h,
                            const glm::vec4& color) {
    const glm::vec2 p0(x, y);
    const glm::vec2 p1(x + w, y);
    const glm::vec2 p2(x + w, y + h);
    const glm::vec2 p3(x, y + h);

    dst.push_back(HudVertex{p0, color});
    dst.push_back(HudVertex{p1, color});
    dst.push_back(HudVertex{p2, color});

    dst.push_back(HudVertex{p0, color});
    dst.push_back(HudVertex{p2, color});
    dst.push_back(HudVertex{p3, color});
}

void HudMinimap::pushQuad(float x, float y, float w, float h, const glm::vec4& color) {
    pushQuadTo(batch_, x, y, w, h, color);
}

void HudMinimap::pushQuadGrad(float x, float y, float w, float h,
                              const glm::vec4& topColor, const glm::vec4& bottomColor) {
    const glm::vec2 p0(x, y);
    const glm::vec2 p1(x + w, y);
    const glm::vec2 p2(x + w, y + h);
    const glm::vec2 p3(x, y + h);

    batch_.push_back(HudVertex{p0, topColor});
    batch_.push_back(HudVertex{p1, topColor});
    batch_.push_back(HudVertex{p2, bottomColor});

    batch_.push_back(HudVertex{p0, topColor});
    batch_.push_back(HudVertex{p2, bottomColor});
    batch_.push_back(HudVertex{p3, bottomColor});
}

void HudMinimap::pushLineTo(std::vector<HudVertex>& dst,
                            const glm::vec2& a, const glm::vec2& b,
                            float thickness, const glm::vec4& color) {
    const glm::vec2 delta = b - a;
    const float lenSq = delta.x * delta.x + delta.y * delta.y;
    const float halfT = thickness * 0.5f;
    if (lenSq < 1e-6f) {
        pushQuadTo(dst, a.x - halfT, a.y - halfT, thickness, thickness, color);
        return;
    }

    const float invLen = 1.0f / std::sqrt(lenSq);
    const glm::vec2 normal(-delta.y * invLen * halfT, delta.x * invLen * halfT);

    const glm::vec2 p0 = a + normal;
    const glm::vec2 p1 = b + normal;
    const glm::vec2 p2 = b - normal;
    const glm::vec2 p3 = a - normal;

    dst.push_back(HudVertex{p0, color});
    dst.push_back(HudVertex{p1, color});
    dst.push_back(HudVertex{p2, color});

    dst.push_back(HudVertex{p0, color});
    dst.push_back(HudVertex{p2, color});
    dst.push_back(HudVertex{p3, color});
}

void HudMinimap::pushLine(const glm::vec2& a, const glm::vec2& b, float thickness,
                          const glm::vec4& color) {
    pushLineTo(batch_, a, b, thickness, color);
}

void HudMinimap::pushCircle(const glm::vec2& center, float radius, int segments,
                            const glm::vec4& color) {
    const int segs = std::max(segments, 6);
    const float step = kTwoPi / static_cast<float>(segs);

    glm::vec2 prev(center.x + radius, center.y);
    for (int i = 1; i <= segs; ++i) {
        const float angle = (i == segs) ? 0.0f : (static_cast<float>(i) * step);
        const glm::vec2 next(
            center.x + std::cos(angle) * radius,
            center.y + std::sin(angle) * radius
        );
        pushTriangle(center, prev, next, color);
        prev = next;
    }
}

void HudMinimap::drawTextTo(std::vector<HudVertex>& dst,
                            const std::string& text,
                            float x, float y, float pixelScale,
                            const glm::vec4& color) {
    if (text.empty() || pixelScale <= 0.0f || color.a <= 0.001f) {
        return;
    }

    const float baseX = std::floor(x);
    const float baseY = std::floor(y);
    const glm::vec4 shadowColor(0.0f, 0.0f, 0.0f, color.a * 0.75f);

    auto emitPass = [&](float ox, float oy, const glm::vec4& passColor) {
        float cursorX = ox;
        for (char ch : text) {
            if (ch != ' ') {
                const std::array<uint8_t, 7> glyph = getGlyph5x7(ch);
                for (int row = 0; row < 7; ++row) {
                    const uint8_t rowBits = glyph[static_cast<size_t>(row)];
                    if (rowBits == 0) {
                        continue;
                    }
                    int col = 0;
                    while (col < 5) {
                        const bool lit = ((rowBits >> (4 - col)) & 0x01) != 0;
                        if (!lit) {
                            ++col;
                            continue;
                        }
                        int runEnd = col + 1;
                        while (runEnd < 5 && (((rowBits >> (4 - runEnd)) & 0x01) != 0)) {
                            ++runEnd;
                        }
                        pushQuadTo(
                            dst,
                            cursorX + static_cast<float>(col) * pixelScale,
                            oy + static_cast<float>(row) * pixelScale,
                            static_cast<float>(runEnd - col) * pixelScale,
                            pixelScale,
                            passColor
                        );
                        col = runEnd;
                    }
                }
            }
            cursorX += 6.0f * pixelScale;
        }
    };

    emitPass(baseX + 1.0f, baseY + 1.0f, shadowColor);
    emitPass(baseX, baseY, color);
}

void HudMinimap::drawText(const std::string& text, float x, float y, float pixelScale,
                          const glm::vec4& color) {
    drawTextTo(batch_, text, x, y, pixelScale, color);
}

void HudMinimap::rebuildStaticMinimap(int screenWidth,
                                      int screenHeight,
                                      const WorldGenerator& world,
                                      const HudState& state) {
    cachedSeed_          = state.seed;
    cachedScreenW_       = screenWidth;
    cachedScreenH_       = screenHeight;
    cachedLargeMap_      = state.largeMinimap;
    cachedExploredCount_ = exploredCount_;
    cachedAllExplored_   = state.markAllExplored;
    staticValid_         = true;

    staticBatch_.clear();

    const float sw = static_cast<float>(screenWidth);
    const float sh = static_cast<float>(screenHeight);

    auto pushTriStatic = [&](const glm::vec2& a, const glm::vec2& b, const glm::vec2& c,
                             const glm::vec4& col) {
        staticBatch_.push_back(HudVertex{a, col});
        staticBatch_.push_back(HudVertex{b, col});
        staticBatch_.push_back(HudVertex{c, col});
    };

    auto pushCircleStatic = [&](const glm::vec2& center, float radius, int segments,
                                const glm::vec4& col) {
        const int segs = std::max(segments, 6);
        const float step = kTwoPi / static_cast<float>(segs);
        glm::vec2 prev(center.x + radius, center.y);
        for (int i = 1; i <= segs; ++i) {
            const float angle = (i == segs) ? 0.0f : (static_cast<float>(i) * step);
            const glm::vec2 next(
                center.x + std::cos(angle) * radius,
                center.y + std::sin(angle) * radius
            );
            pushTriStatic(center, prev, next, col);
            prev = next;
        }
    };

    auto drawRectOutlineStatic = [&](float x, float y, float w, float h, float t,
                                     const glm::vec4& col) {
        pushQuadTo(staticBatch_, x, y, w, t, col);
        pushQuadTo(staticBatch_, x, y + h - t, w, t, col);
        pushQuadTo(staticBatch_, x, y + t, t, std::max(0.0f, h - 2.0f * t), col);
        pushQuadTo(staticBatch_, x + w - t, y + t, t, std::max(0.0f, h - 2.0f * t), col);
    };

    auto drawCornerBracketsStatic = [&](float x, float y, float w, float h,
                                        float armLen, float thick, const glm::vec4& col) {
        pushQuadTo(staticBatch_, x, y, armLen, thick, col);
        pushQuadTo(staticBatch_, x, y + thick, thick, armLen - thick, col);

        pushQuadTo(staticBatch_, x + w - armLen, y, armLen, thick, col);
        pushQuadTo(staticBatch_, x + w - thick, y + thick, thick, armLen - thick, col);

        pushQuadTo(staticBatch_, x, y + h - thick, armLen, thick, col);
        pushQuadTo(staticBatch_, x, y + h - armLen, thick, armLen - thick, col);

        pushQuadTo(staticBatch_, x + w - armLen, y + h - thick, armLen, thick, col);
        pushQuadTo(staticBatch_, x + w - thick, y + h - armLen, thick, armLen - thick, col);
    };

    auto drawScanlinesStatic = [&](float x, float y, float w, float h, float step,
                                   const glm::vec4& col) {
        for (float sy = y + 2.0f; sy < y + h - 1.0f; sy += step) {
            pushQuadTo(staticBatch_, x + 2.0f, sy, std::max(0.0f, w - 4.0f), 1.0f, col);
        }
    };

    // =========================================================================
    // 1. STATIC OVERHEAD ARCHITECTURAL MINIMAP + LEGEND BAR
    // =========================================================================
    float targetMapSize = state.largeMinimap ? 380.0f : 248.0f;
    const float maxAllowed = std::max(150.0f, std::min(sw * 0.46f, sh - 84.0f));
    mapSize_ = std::floor(std::min(targetMapSize, maxAllowed));
    mapX_    = std::floor(sw - mapSize_ - 20.0f);
    mapY_    = 20.0f;

    const float headerH = state.largeMinimap ? 26.0f : 22.0f;

    // Panel drop shadow + dark warm-charcoal translucent backdrop
    pushQuadTo(staticBatch_, mapX_ + 3.0f, mapY_ + 3.0f, mapSize_, mapSize_, rgba(0, 0, 0, 0.40f));
    pushQuadTo(staticBatch_, mapX_, mapY_, mapSize_, mapSize_, rgba(14, 15, 12, 0.84f));

    // Top header bar backdrop + separator rule
    pushQuadTo(staticBatch_, mapX_ + 1.0f, mapY_ + 1.0f, mapSize_ - 2.0f, headerH - 1.0f, rgba(28, 28, 21, 0.92f));
    pushQuadTo(staticBatch_, mapX_ + 3.0f, mapY_ + headerH, mapSize_ - 6.0f, 1.0f, rgba(225, 202, 128, 0.45f));

    // Header title ("MINIMAP // TOP-DOWN") on left + North arrow ("N") on right
    const float hdrTextScale = state.largeMinimap ? 1.75f : 1.35f;
    const float hdrTextY = mapY_ + (headerH - 7.0f * hdrTextScale) * 0.5f;
    drawTextTo(
        staticBatch_,
        "MINIMAP // TOP-DOWN",
        mapX_ + 9.0f,
        hdrTextY,
        hdrTextScale,
        rgba(235, 220, 162, 0.95f)
    );

    const float northArrowCx = mapX_ + mapSize_ - 13.0f;
    const float northArrowCy = mapY_ + headerH * 0.5f;
    const glm::vec2 nTip(northArrowCx, northArrowCy - 6.0f);
    const glm::vec2 nBaseMid(northArrowCx, northArrowCy + 3.2f);
    const glm::vec2 nWingL(northArrowCx - 4.2f, northArrowCy + 5.5f);
    const glm::vec2 nWingR(northArrowCx + 4.2f, northArrowCy + 5.5f);
    pushTriStatic(nTip, nWingL, nBaseMid, rgba(248, 228, 156, 0.96f));
    pushTriStatic(nTip, nBaseMid, nWingR, rgba(176, 152, 88, 0.92f));
    drawTextTo(
        staticBatch_,
        "N",
        northArrowCx - 6.0f - measureTextWidth("N", hdrTextScale),
        hdrTextY,
        hdrTextScale,
        rgba(248, 230, 168, 0.96f)
    );

    // Inner map viewport bounds (cached for dynamic overlay)
    viewX_ = mapX_ + 6.0f;
    viewY_ = mapY_ + headerH + 4.0f;
    viewW_ = std::max(16.0f, mapSize_ - 12.0f);
    viewH_ = std::max(16.0f, mapSize_ - headerH - 10.0f);

    const int gw = world.gridWidth();
    const int gh = world.gridHeight();
    const float cs = world.cellSize();

    int minGx = gw;
    int maxGx = 0;
    int minGz = gh;
    int maxGz = 0;
    for (int gz = 0; gz < gh; ++gz) {
        for (int gx = 0; gx < gw; ++gx) {
            if (world.getCell(gx, gz).walkable) {
                minGx = std::min(minGx, gx);
                maxGx = std::max(maxGx, gx + 1);
                minGz = std::min(minGz, gz);
                maxGz = std::max(maxGz, gz + 1);
            }
        }
    }
    if (minGx >= maxGx || minGz >= maxGz) {
        minGx = 0;
        maxGx = gw;
        minGz = 0;
        maxGz = gh;
    }

    const float marginCells = 1.2f;
    boxMinGx_ = static_cast<float>(minGx) - marginCells;
    const float boxMaxGx = static_cast<float>(maxGx) + marginCells;
    boxMinGz_ = static_cast<float>(minGz) - marginCells;
    const float boxMaxGz = static_cast<float>(maxGz) + marginCells;

    const float spanGx = std::max(1.0f, boxMaxGx - boxMinGx_);
    const float spanGz = std::max(1.0f, boxMaxGz - boxMinGz_);

    cellPx_ = std::min(viewW_ / spanGx, viewH_ / spanGz);
    const float usedW = spanGx * cellPx_;
    const float usedH = spanGz * cellPx_;
    originPxX_ = viewX_ + (viewW_ - usedW) * 0.5f;
    originPxY_ = viewY_ + (viewH_ - usedH) * 0.5f;

    worldOrigin_ = detectWorldGridOrigin(world, state.seed);

    auto gridToScreen = [&](float fgx, float fgz) -> glm::vec2 {
        return glm::vec2(
            originPxX_ + (fgx - boxMinGx_) * cellPx_,
            originPxY_ + (fgz - boxMinGz_) * cellPx_
        );
    };

    auto worldToScreen = [&](float wx, float wz) -> glm::vec2 {
        return gridToScreen((wx - worldOrigin_.x) / cs, (wz - worldOrigin_.y) / cs);
    };

    auto isCellWalkable = [&](int x, int z) -> bool {
        return x >= 0 && x < gw && z >= 0 && z < gh && world.getCell(x, z).walkable;
    };

    auto isCellExplored = [&](int x, int z) -> bool {
        if (!isCellWalkable(x, z)) {
            return false;
        }
        if (state.markAllExplored) {
            return true;
        }
        const size_t idx = static_cast<size_t>(z * WorldGenerator::GRID_W + x);
        return idx < explored_.size() && explored_[idx] != 0;
    };

    // Subtle blueprint grid lines & CRT scanlines inside map viewport
    for (int gx = minGx - 1; gx <= maxGx + 1; ++gx) {
        const float px = originPxX_ + (static_cast<float>(gx) - boxMinGx_) * cellPx_;
        if (px >= viewX_ && px <= viewX_ + viewW_) {
            const bool major = ((gx & 1) == 0);
            pushQuadTo(staticBatch_, px, viewY_, 1.0f, viewH_, rgba(218, 202, 138, major ? 0.055f : 0.025f));
        }
    }
    for (int gz = minGz - 1; gz <= maxGz + 1; ++gz) {
        const float py = originPxY_ + (static_cast<float>(gz) - boxMinGz_) * cellPx_;
        if (py >= viewY_ && py <= viewY_ + viewH_) {
            const bool major = ((gz & 1) == 0);
            pushQuadTo(staticBatch_, viewX_, py, viewW_, 1.0f, rgba(218, 202, 138, major ? 0.055f : 0.025f));
        }
    }
    drawScanlinesStatic(viewX_, viewY_, viewW_, viewH_, 4.0f, rgba(245, 236, 190, 0.018f));

    // Walkable architectural floor tiles + ramp directional chevrons (with exploration fog-of-war)
    for (int gz = 0; gz < gh; ++gz) {
        for (int gx = 0; gx < gw; ++gx) {
            const MapCell& cell = world.getCell(gx, gz);
            if (!cell.walkable) {
                continue;
            }

            const bool explored = isCellExplored(gx, gz);
            const glm::vec2 tl = gridToScreen(static_cast<float>(gx), static_cast<float>(gz));
            const glm::vec2 br = gridToScreen(static_cast<float>(gx + 1), static_cast<float>(gz + 1));
            const float cw = br.x - tl.x;
            const float ch = br.y - tl.y;

            const glm::vec4 tileCol = applyBlueprintFog(getZoneFloorColor(cell.zone), explored);
            pushQuadTo(staticBatch_, tl.x - 0.15f, tl.y - 0.15f, cw + 0.30f, ch + 0.30f, tileCol);

            if (cellPx_ >= 9.0f) {
                drawRectOutlineStatic(tl.x, tl.y, cw, ch, 0.7f, rgba(18, 20, 16, 0.16f));
            }

            if (isRampZone(cell.zone)) {
                const glm::vec2 center = (tl + br) * 0.5f;
                const glm::vec2 fwd = getRampDirection(cell);
                const glm::vec2 perp(-fwd.y, fwd.x);
                const float chevronThick = std::clamp(cellPx_ * 0.12f, 1.15f, 1.85f);
                const glm::vec4 chevronShadow = rgba(45, 22, 6, explored ? 0.70f : 0.45f);
                const glm::vec4 chevronBright = applyBlueprintFog(rgba(255, 246, 212, 0.94f), explored);

                const float offsets[2] = {-0.18f * cellPx_, 0.18f * cellPx_};
                for (float off : offsets) {
                    const glm::vec2 tip   = center + fwd * (off + 0.12f * cellPx_);
                    const glm::vec2 wingL = center + fwd * (off - 0.08f * cellPx_) - perp * (0.26f * cellPx_);
                    const glm::vec2 wingR = center + fwd * (off - 0.08f * cellPx_) + perp * (0.26f * cellPx_);

                    pushLineTo(staticBatch_, wingL + glm::vec2(0.6f, 0.6f), tip + glm::vec2(0.6f, 0.6f), chevronThick, chevronShadow);
                    pushLineTo(staticBatch_, wingR + glm::vec2(0.6f, 0.6f), tip + glm::vec2(0.6f, 0.6f), chevronThick, chevronShadow);
                    pushLineTo(staticBatch_, wingL, tip, chevronThick, chevronBright);
                    pushLineTo(staticBatch_, wingR, tip, chevronThick, chevronBright);
                }
            }
        }
    }

    // Crisp 1.8px cream-gold corridor boundary & cliff-partition walls
    const float wallThick = 1.8f;
    const float halfWall  = wallThick * 0.5f;
    const glm::vec4 baseWallColor = rgba(242, 232, 184, 0.90f);

    for (int gz = 0; gz < gh; ++gz) {
        for (int gx = 0; gx < gw; ++gx) {
            const MapCell& cell = world.getCell(gx, gz);
            if (!cell.walkable) {
                continue;
            }

            const bool selfExplored = isCellExplored(gx, gz);
            const glm::vec2 tl = gridToScreen(static_cast<float>(gx), static_cast<float>(gz));
            const glm::vec2 br = gridToScreen(static_cast<float>(gx + 1), static_cast<float>(gz + 1));

            // North edge (-Z)
            bool wallNorth = !isCellWalkable(gx, gz - 1);
            if (!wallNorth) {
                const MapCell& nb = world.getCell(gx, gz - 1);
                wallNorth = (std::abs(cell.hNW - nb.hSW) > 0.35f) ||
                            (std::abs(cell.hNE - nb.hSE) > 0.35f);
            }
            if (wallNorth) {
                const bool edgeExplored = selfExplored || isCellExplored(gx, gz - 1);
                pushLineTo(
                    staticBatch_,
                    glm::vec2(tl.x - halfWall, tl.y),
                    glm::vec2(br.x + halfWall, tl.y),
                    wallThick,
                    applyBlueprintFog(baseWallColor, edgeExplored)
                );
            }

            // South edge (+Z)
            if (!isCellWalkable(gx, gz + 1)) {
                pushLineTo(
                    staticBatch_,
                    glm::vec2(tl.x - halfWall, br.y),
                    glm::vec2(br.x + halfWall, br.y),
                    wallThick,
                    applyBlueprintFog(baseWallColor, selfExplored)
                );
            }

            // West edge (-X)
            bool wallWest = !isCellWalkable(gx - 1, gz);
            if (!wallWest) {
                const MapCell& nb = world.getCell(gx - 1, gz);
                wallWest = (std::abs(cell.hNW - nb.hNE) > 0.35f) ||
                           (std::abs(cell.hSW - nb.hSE) > 0.35f);
            }
            if (wallWest) {
                const bool edgeExplored = selfExplored || isCellExplored(gx - 1, gz);
                pushLineTo(
                    staticBatch_,
                    glm::vec2(tl.x, tl.y - halfWall),
                    glm::vec2(tl.x, br.y + halfWall),
                    wallThick,
                    applyBlueprintFog(baseWallColor, edgeExplored)
                );
            }

            // East edge (+X)
            if (!isCellWalkable(gx + 1, gz)) {
                pushLineTo(
                    staticBatch_,
                    glm::vec2(br.x, tl.y - halfWall),
                    glm::vec2(br.x, br.y + halfWall),
                    wallThick,
                    applyBlueprintFog(baseWallColor, selfExplored)
                );
            }
        }
    }

    // Interior pillar / obstacle boxes
    for (const BoxCollider2D& obs : world.getInteriorObstacles()) {
        const glm::vec2 p0 = worldToScreen(obs.minX, obs.minZ);
        const glm::vec2 p1 = worldToScreen(obs.maxX, obs.maxZ);
        float rx = std::min(p0.x, p1.x);
        float ry = std::min(p0.y, p1.y);
        float rw = std::abs(p1.x - p0.x);
        float rh = std::abs(p1.y - p0.y);

        if (rw < 2.8f) {
            const float cx = (p0.x + p1.x) * 0.5f;
            rx = cx - 1.4f;
            rw = 2.8f;
        }
        if (rh < 2.8f) {
            const float cy = (p0.y + p1.y) * 0.5f;
            ry = cy - 1.4f;
            rh = 2.8f;
        }

        if (rx + rw >= viewX_ && rx <= viewX_ + viewW_ &&
            ry + rh >= viewY_ && ry <= viewY_ + viewH_) {
            const float worldCx = 0.5f * (obs.minX + obs.maxX);
            const float worldCz = 0.5f * (obs.minZ + obs.maxZ);
            const int ogx = static_cast<int>(std::floor((worldCx - worldOrigin_.x) / cs));
            const int ogz = static_cast<int>(std::floor((worldCz - worldOrigin_.y) / cs));
            const bool obsExplored = isCellExplored(ogx, ogz);

            pushQuadTo(staticBatch_, rx, ry, rw, rh, rgba(22, 24, 20, 0.96f));
            drawRectOutlineStatic(
                rx, ry, rw, rh, 1.0f,
                applyBlueprintFog(rgba(238, 226, 178, 0.86f), obsExplored)
            );
        }
    }

    // Static fluorescent lamp marker dots
    for (const LightSource& light : world.getLights()) {
        const glm::vec2 lp = worldToScreen(light.position.x, light.position.z);
        if (lp.x < viewX_ || lp.x > viewX_ + viewW_ ||
            lp.y < viewY_ || lp.y > viewY_ + viewH_) {
            continue;
        }

        const int lgx = static_cast<int>(std::floor((light.position.x - worldOrigin_.x) / cs));
        const int lgz = static_cast<int>(std::floor((light.position.z - worldOrigin_.y) / cs));
        const bool lampExplored = isCellExplored(lgx, lgz);

        glm::vec4 lightCol = rgba(255, 246, 176, 0.92f);
        if (light.mode == LIGHT_AGING_WARM) {
            lightCol = rgba(248, 128, 54, 0.94f);
        } else if (light.mode == LIGHT_DYING_DIM) {
            lightCol = rgba(224, 78, 50, 0.90f);
        } else if (light.mode == LIGHT_ANOMALY) {
            lightCol = rgba(86, 248, 238, 0.98f);
            pushCircleStatic(
                lp, 4.2f, 10,
                applyBlueprintFog(rgba(72, 232, 222, 0.28f), lampExplored)
            );
        }

        pushCircleStatic(lp, 2.9f, 8, rgba(12, 13, 10, 0.48f));
        pushCircleStatic(lp, 2.2f, 8, applyBlueprintFog(lightCol, lampExplored));
    }

    // Double outer border + corner L-brackets around minimap panel
    drawRectOutlineStatic(mapX_, mapY_, mapSize_, mapSize_, 1.0f, rgba(225, 202, 128, 0.65f));
    drawRectOutlineStatic(mapX_ + 3.0f, mapY_ + 3.0f, mapSize_ - 6.0f, mapSize_ - 6.0f, 1.0f, rgba(225, 202, 128, 0.28f));
    drawCornerBracketsStatic(mapX_, mapY_, mapSize_, mapSize_, 12.0f, 2.0f, rgba(244, 226, 158, 0.92f));

    // 1-Row Legend Bar right below the minimap box: UPPER | RAMP | LOWER | ANOMALY
    struct LegendEntry {
        const char* label;
        glm::vec4 swatchColor;
    };
    const std::array<LegendEntry, 4> legendItems = {{
        {"UPPER",   rgba(196, 178, 108, 0.95f)},
        {"RAMP",    rgba(228, 138,  52, 0.95f)},
        {"LOWER",   rgba( 98, 122, 110, 0.95f)},
        {"ANOMALY", rgba( 72, 195, 182, 0.95f)}
    }};

    const float legendY    = mapY_ + mapSize_ + 5.0f;
    const float legendH    = state.largeMinimap ? 24.0f : 20.0f;
    const float legScale   = state.largeMinimap ? 1.75f : 1.25f;
    const float swatchSize = state.largeMinimap ? 9.0f : 7.0f;
    const float swatchGap  = state.largeMinimap ? 5.0f : 3.5f;

    pushQuadTo(staticBatch_, mapX_ + 2.0f, legendY + 2.0f, mapSize_, legendH, rgba(0, 0, 0, 0.30f));
    pushQuadTo(staticBatch_, mapX_, legendY, mapSize_, legendH, rgba(14, 15, 12, 0.84f));
    drawRectOutlineStatic(mapX_, legendY, mapSize_, legendH, 1.0f, rgba(225, 202, 128, 0.50f));

    float totalItemsW = 0.0f;
    for (const LegendEntry& item : legendItems) {
        totalItemsW += swatchSize + swatchGap + measureTextWidth(item.label, legScale);
    }
    const float sidePad  = state.largeMinimap ? 12.0f : 7.0f;
    const float availGap = std::max(4.0f, (mapSize_ - 2.0f * sidePad - totalItemsW) / 3.0f);

    float legCursorX = mapX_ + (mapSize_ - (totalItemsW + 3.0f * availGap)) * 0.5f;
    const float swatchY  = legendY + (legendH - swatchSize) * 0.5f;
    const float legTextY = legendY + (legendH - 7.0f * legScale) * 0.5f;

    for (const LegendEntry& item : legendItems) {
        pushQuadTo(staticBatch_, legCursorX, swatchY, swatchSize, swatchSize, item.swatchColor);
        drawRectOutlineStatic(legCursorX, swatchY, swatchSize, swatchSize, 1.0f, rgba(242, 232, 184, 0.80f));
        legCursorX += swatchSize + swatchGap;

        drawTextTo(staticBatch_, item.label, legCursorX, legTextY, legScale, rgba(226, 218, 186, 0.94f));
        legCursorX += measureTextWidth(item.label, legScale) + availGap;
    }

    // =========================================================================
    // 2. STATIC CENTER RETICLE DOT & BOTTOM-LEFT KEYCAP HINT BAR
    // =========================================================================
    const float cx = std::floor(sw * 0.5f);
    const float cy = std::floor(sh * 0.5f);
    pushQuadTo(staticBatch_, cx - 2.0f, cy - 2.0f, 4.0f, 4.0f, rgba(0, 0, 0, 0.28f));
    pushQuadTo(staticBatch_, cx - 1.0f, cy - 1.0f, 2.0f, 2.0f, rgba(245, 240, 214, 0.56f));

    const std::string fullHint =
        "WASD:MOVE  SHIFT:RUN  M:MAP  R:RESEED  V:VSYNC  G:FOG  F12:SHOT  TAB:CURSOR";
    float hintScale = 1.5f;
    const float maxHintW = std::max(180.0f, sw - 60.0f);
    const float rawHintW = measureTextWidth(fullHint, hintScale);
    if (rawHintW > maxHintW) {
        hintScale *= (maxHintW / rawHintW);
    }

    const float textW = measureTextWidth(fullHint, hintScale);
    const float textH = 7.0f * hintScale;
    const float barX  = 20.0f;
    const float barH  = std::floor(textH + 12.0f);
    const float barY  = std::floor(sh - 30.0f - (barH - 16.0f) * 0.5f);
    const float barW  = std::floor(textW + 22.0f);

    pushQuadTo(staticBatch_, barX + 2.0f, barY + 2.0f, barW, barH, rgba(0, 0, 0, 0.28f));
    pushQuadTo(staticBatch_, barX, barY, barW, barH, rgba(14, 15, 12, 0.74f));
    drawRectOutlineStatic(barX, barY, barW, barH, 1.0f, rgba(225, 202, 128, 0.30f));
    pushQuadTo(staticBatch_, barX, barY, 2.5f, barH, rgba(235, 212, 138, 0.85f));

    const std::array<std::pair<const char*, const char*>, 8> hintPairs = {{
        {"WASD",  ":MOVE  "},
        {"SHIFT", ":RUN  "},
        {"M",     ":MAP  "},
        {"R",     ":RESEED  "},
        {"V",     ":VSYNC  "},
        {"G",     ":FOG  "},
        {"F12",   ":SHOT  "},
        {"TAB",   ":CURSOR"}
    }};

    float hx = barX + 11.0f;
    const float hy = barY + (barH - textH) * 0.5f;
    const float charStep = 6.0f * hintScale;
    for (const auto& kv : hintPairs) {
        const std::string keyStr(kv.first);
        const std::string actStr(kv.second);
        drawTextTo(staticBatch_, keyStr, hx, hy, hintScale, rgba(242, 218, 140, 0.95f));
        hx += static_cast<float>(keyStr.size()) * charStep;
        drawTextTo(staticBatch_, actStr, hx, hy, hintScale, rgba(208, 204, 186, 0.88f));
        hx += static_cast<float>(actStr.size()) * charStep;
    }

    // Upload static HUD geometry once via GL_STATIC_DRAW
    staticVertCount_ = static_cast<GLsizei>(staticBatch_.size());
    glBindBuffer(GL_ARRAY_BUFFER, staticVbo_);
    glBufferData(
        GL_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(staticBatch_.size() * sizeof(HudVertex)),
        staticBatch_.empty() ? nullptr : staticBatch_.data(),
        GL_STATIC_DRAW
    );
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

void HudMinimap::render(const Shader& hudShader,
                        int screenWidth,
                        int screenHeight,
                        const WorldGenerator& world,
                        const HudState& state) {
    if (screenWidth <= 0 || screenHeight <= 0) {
        return;
    }
    if (vao_ == 0 || vbo_ == 0 || staticVao_ == 0 || staticVbo_ == 0) {
        init();
    }

    // =========================================================================
    // 1. EXPLORATION FOG-OF-WAR UPDATE & CONDITIONAL STATIC LAYER REBUILD
    // =========================================================================
    if (trackedSeed_ != state.seed) {
        explored_.fill(0);
        exploredCount_ = 0;
        trackedSeed_ = state.seed;
        staticValid_ = false;
        cachedExploredCount_ = -1;
    }

    worldOrigin_ = detectWorldGridOrigin(world, state.seed);

    const int gw = world.gridWidth();
    const int gh = world.gridHeight();
    const float cs = world.cellSize();

    if (cs > 1e-4f) {
        const int pgx = static_cast<int>(std::floor((state.cameraPos.x - worldOrigin_.x) / cs));
        const int pgz = static_cast<int>(std::floor((state.cameraPos.z - worldOrigin_.y) / cs));

        const int minEx = std::max(0, pgx - 3);
        const int maxEx = std::min(gw - 1, pgx + 3);
        const int minEz = std::max(0, pgz - 3);
        const int maxEz = std::min(gh - 1, pgz + 3);
        constexpr float kExploreRadiusSq = 2.6f * 2.6f;

        for (int gz = minEz; gz <= maxEz; ++gz) {
            for (int gx = minEx; gx <= maxEx; ++gx) {
                const float dx = static_cast<float>(gx - pgx);
                const float dz = static_cast<float>(gz - pgz);
                if (dx * dx + dz * dz <= kExploreRadiusSq) {
                    const size_t idx = static_cast<size_t>(gz * WorldGenerator::GRID_W + gx);
                    if (idx < explored_.size() && explored_[idx] == 0 && world.getCell(gx, gz).walkable) {
                        explored_[idx] = 1;
                        ++exploredCount_;
                    }
                }
            }
        }
    }

    if (!staticValid_ ||
        cachedSeed_ != state.seed ||
        cachedScreenW_ != screenWidth ||
        cachedScreenH_ != screenHeight ||
        cachedLargeMap_ != state.largeMinimap ||
        cachedExploredCount_ != exploredCount_ ||
        cachedAllExplored_ != state.markAllExplored) {
        rebuildStaticMinimap(screenWidth, screenHeight, world, state);
    }

    // =========================================================================
    // 2. LIGHTWEIGHT DYNAMIC STREAMING LAYER
    // =========================================================================
    batch_.clear();

    const float sw = static_cast<float>(screenWidth);

    auto drawRectOutline = [&](float x, float y, float w, float h, float t, const glm::vec4& col) {
        pushQuad(x, y, w, t, col);
        pushQuad(x, y + h - t, w, t, col);
        pushQuad(x, y + t, t, std::max(0.0f, h - 2.0f * t), col);
        pushQuad(x + w - t, y + t, t, std::max(0.0f, h - 2.0f * t), col);
    };

    auto drawCornerBrackets = [&](float x, float y, float w, float h,
                                  float armLen, float thick, const glm::vec4& col) {
        pushQuad(x, y, armLen, thick, col);
        pushQuad(x, y + thick, thick, armLen - thick, col);
        pushQuad(x + w - armLen, y, armLen, thick, col);
        pushQuad(x + w - thick, y + thick, thick, armLen - thick, col);
        pushQuad(x, y + h - thick, armLen, thick, col);
        pushQuad(x, y + h - armLen, thick, armLen - thick, col);
        pushQuad(x + w - armLen, y + h - thick, armLen, thick, col);
        pushQuad(x + w - thick, y + h - armLen, thick, armLen - thick, col);
    };

    auto drawHollowRing = [&](const glm::vec2& center, float radius, int segments,
                              float thickness, const glm::vec4& col) {
        const int segs = std::max(segments, 6);
        const float step = kTwoPi / static_cast<float>(segs);
        glm::vec2 prev(center.x + radius, center.y);
        for (int i = 1; i <= segs; ++i) {
            const float angle = (i == segs) ? 0.0f : (static_cast<float>(i) * step);
            const glm::vec2 next(
                center.x + std::cos(angle) * radius,
                center.y + std::sin(angle) * radius
            );
            pushLine(prev, next, thickness, col);
            prev = next;
        }
    };

    // 2A. Dynamic Minimap Overlay: Anomaly pulse ring + 8-segment FOV cone + Player arrowhead
    {
        auto gridToScreen = [&](float fgx, float fgz) -> glm::vec2 {
            return glm::vec2(
                originPxX_ + (fgx - boxMinGx_) * cellPx_,
                originPxY_ + (fgz - boxMinGz_) * cellPx_
            );
        };

        auto worldToScreen = [&](float wx, float wz) -> glm::vec2 {
            return gridToScreen((wx - worldOrigin_.x) / cs, (wz - worldOrigin_.y) / cs);
        };

        auto clampToView = [&](const glm::vec2& p, float pad = 0.0f) -> glm::vec2 {
            const float minX = viewX_ + pad;
            const float maxX = std::max(minX, viewX_ + viewW_ - pad);
            const float minY = viewY_ + pad;
            const float maxY = std::max(minY, viewY_ + viewH_ - pad);
            return glm::vec2(
                std::clamp(p.x, minX, maxX),
                std::clamp(p.y, minY, maxY)
            );
        };

        // Subtle pulsing highlight ring on AnomalyRoom
        const float anomalyGlow = 0.5f + 0.5f * std::sin(state.timeSeconds * 2.6f);
        for (int gz = 0; gz < gh; ++gz) {
            for (int gx = 0; gx < gw; ++gx) {
                const MapCell& cell = world.getCell(gx, gz);
                if (!cell.walkable || cell.zone != ZoneType::AnomalyRoom) {
                    continue;
                }
                const size_t idx = static_cast<size_t>(gz * WorldGenerator::GRID_W + gx);
                const bool explored = state.markAllExplored ||
                                      (idx < explored_.size() && explored_[idx] != 0);
                const float vis = explored ? 1.0f : 0.52f;

                const glm::vec2 tl = gridToScreen(static_cast<float>(gx), static_cast<float>(gz));
                const glm::vec2 br = gridToScreen(static_cast<float>(gx + 1), static_cast<float>(gz + 1));
                const float cw = br.x - tl.x;
                const float ch = br.y - tl.y;

                if (cw > 5.0f) {
                    drawRectOutline(
                        tl.x + 1.2f, tl.y + 1.2f, cw - 2.4f, ch - 2.4f,
                        1.0f,
                        rgba(190, 255, 248, (0.36f + 0.42f * anomalyGlow) * vis)
                    );
                }

                const glm::vec2 center = (tl + br) * 0.5f;
                const float ringRadius = std::max(3.4f, cellPx_ * (0.28f + 0.16f * anomalyGlow));
                const float ringAlpha  = (0.56f - 0.30f * anomalyGlow) * vis;
                drawHollowRing(center, ringRadius, 12, 1.15f, rgba(102, 250, 238, ringAlpha));
            }
        }

        // Dynamic 8-segment alpha-fading FOV cone + directional white-gold player arrowhead
        const glm::vec2 playerPx = clampToView(worldToScreen(state.cameraPos.x, state.cameraPos.z), 4.5f);
        const float fovDeg = std::clamp(state.cameraFovDeg, 25.0f, 115.0f);
        const float centerRad = state.cameraYawDeg * kDegToRad;
        const float halfFovRad = (fovDeg * 0.5f) * kDegToRad;
        const float coneLen = state.largeMinimap ? 34.0f : 26.0f;

        const int coneSegments = 8;
        const glm::vec4 coneApexCol  = rgba(255, 244, 184, 0.44f);
        const glm::vec4 coneOuterCol = rgba(255, 232, 148, 0.02f);

        for (int i = 0; i < coneSegments; ++i) {
            const float t0 = static_cast<float>(i) / static_cast<float>(coneSegments);
            const float t1 = static_cast<float>(i + 1) / static_cast<float>(coneSegments);
            const float a0 = centerRad - halfFovRad + (2.0f * halfFovRad) * t0;
            const float a1 = centerRad - halfFovRad + (2.0f * halfFovRad) * t1;

            const glm::vec2 p0 = clampToView(
                playerPx + glm::vec2(std::cos(a0), std::sin(a0)) * coneLen
            );
            const glm::vec2 p1 = clampToView(
                playerPx + glm::vec2(std::cos(a1), std::sin(a1)) * coneLen
            );

            batch_.push_back(HudVertex{playerPx, coneApexCol});
            batch_.push_back(HudVertex{p0, coneOuterCol});
            batch_.push_back(HudVertex{p1, coneOuterCol});
        }

        const glm::vec2 leftRay = clampToView(
            playerPx + glm::vec2(std::cos(centerRad - halfFovRad), std::sin(centerRad - halfFovRad)) * (coneLen * 0.72f)
        );
        const glm::vec2 rightRay = clampToView(
            playerPx + glm::vec2(std::cos(centerRad + halfFovRad), std::sin(centerRad + halfFovRad)) * (coneLen * 0.72f)
        );
        pushLine(playerPx, leftRay, 1.1f, rgba(255, 242, 182, 0.46f));
        pushLine(playerPx, rightRay, 1.1f, rgba(255, 242, 182, 0.46f));

        const glm::vec2 fwd(std::cos(centerRad), std::sin(centerRad));
        const glm::vec2 right(-fwd.y, fwd.x);
        const float arrowScale = state.largeMinimap ? 1.18f : 1.0f;

        const glm::vec2 tip       = playerPx + fwd * (6.8f * arrowScale);
        const glm::vec2 wingL     = playerPx - fwd * (4.2f * arrowScale) - right * (4.5f * arrowScale);
        const glm::vec2 tailNotch = playerPx - fwd * (1.8f * arrowScale);
        const glm::vec2 wingR     = playerPx - fwd * (4.2f * arrowScale) + right * (4.5f * arrowScale);

        const glm::vec2 sOff(0.9f, 0.9f);
        pushCircle(playerPx + sOff, 5.2f * arrowScale, 10, rgba(8, 9, 7, 0.72f));
        pushTriangle(tip + sOff, wingL + sOff, tailNotch + sOff, rgba(8, 9, 7, 0.78f));
        pushTriangle(tip + sOff, tailNotch + sOff, wingR + sOff, rgba(8, 9, 7, 0.78f));

        pushTriangle(tip, wingL, tailNotch, rgba(255, 252, 226, 0.99f));
        pushTriangle(tip, tailNotch, wingR, rgba(242, 224, 158, 0.99f));
        pushCircle(playerPx, 2.1f * arrowScale, 8, rgba(255, 255, 242, 1.0f));
    }

    // 2B. Upgraded Top-Left VHS Camcorder Telemetry Card (~356 x 124 px)
    float cardRightEdge = 376.0f;
    {
        const float frameMs = (state.frameTimeMs > 0.001f)
            ? state.frameTimeMs
            : ((state.fps > 0.01f) ? (1000.0f / state.fps) : 0.0f);

        char fpsPartBuf[32];
        std::snprintf(fpsPartBuf, sizeof(fpsPartBuf), "FPS: %.1f", state.fps);

        char msPartBuf[32];
        std::snprintf(msPartBuf, sizeof(msPartBuf), "  (%.2f MS)", frameMs);

        char posValBuf[64];
        std::snprintf(
            posValBuf, sizeof(posValBuf), "(%.2f, %.2f, %.2f)",
            state.cameraPos.x, state.cameraPos.y, state.cameraPos.z
        );

        char seedBuf[32];
        std::snprintf(seedBuf, sizeof(seedBuf), "SEED #%u", static_cast<unsigned int>(state.seed));

        char statsBuf[96];
        if (state.totalChunks > 0) {
            std::snprintf(
                statsBuf, sizeof(statsBuf),
                "CORRIDORS: %d  LIGHTS: %d  CHUNKS: %d/%d",
                state.corridorCount, state.lightCount,
                state.visibleChunks, state.totalChunks
            );
        } else {
            std::snprintf(
                statsBuf, sizeof(statsBuf),
                "CORRIDORS: %d  LIGHTS: %d",
                state.corridorCount, state.lightCount
            );
        }

        const std::string fpsLine   = std::string(fpsPartBuf) + msPartBuf;
        const std::string posLine   = std::string("POS: ") + posValBuf;
        const std::string statsLine = statsBuf;
        const char* vsyncLabel      = state.vsyncEnabled ? "VSYNC:ON" : "UNCAPPED";

        const float textScale  = (sw < 820.0f) ? 1.5f : 2.0f;
        const float hdrScale   = (textScale < 1.8f) ? 1.35f : 1.75f;
        const float badgeScale = (textScale < 1.8f) ? 1.10f : 1.35f;
        const float seedScale  = (textScale < 1.8f) ? 1.15f : 1.45f;
        const float statsScale = (state.totalChunks > 0)
            ? ((textScale < 1.8f) ? 1.10f : 1.40f)
            : textScale;
        const float zoneValScale = (state.zoneName.size() > 15)
            ? (textScale * 0.85f)
            : textScale;

        const float badgeTextW = measureTextWidth(vsyncLabel, badgeScale);
        const float badgeW     = std::ceil(badgeTextW + 10.0f);
        const float badgeH     = std::ceil(7.0f * badgeScale + 6.0f);

        const float headerReqW =
            13.0f + measureTextWidth("REC", hdrScale) +
            8.0f  + measureTextWidth("CAM-01 // BACKROOMS", hdrScale) +
            10.0f + badgeW;

        const float zonePrefixW = 6.0f * 6.0f * textScale;
        const float seedW       = measureTextWidth(seedBuf, seedScale);
        const float zoneReqW    = zonePrefixW + measureTextWidth(state.zoneName, zoneValScale) + 10.0f + seedW;

        float maxContentW = (textScale < 1.8f) ? 256.0f : 332.0f;
        maxContentW = std::max(maxContentW, headerReqW);
        maxContentW = std::max(maxContentW, measureTextWidth(fpsLine, textScale));
        maxContentW = std::max(maxContentW, measureTextWidth(posLine, textScale));
        maxContentW = std::max(maxContentW, zoneReqW);
        maxContentW = std::max(maxContentW, measureTextWidth(statsLine, statsScale));

        const float cardX = 20.0f;
        const float cardY = 20.0f;
        const float cardW = std::floor(maxContentW + 24.0f); // ~356 px on 1080p/720p
        const float cardH = (textScale < 1.8f) ? 102.0f : 124.0f;
        cardRightEdge = cardX + cardW;

        // Soft drop shadow + warm-charcoal gradient card + lightweight VHS scanlines
        pushQuad(cardX + 3.0f, cardY + 3.0f, cardW, cardH, rgba(0, 0, 0, 0.36f));
        pushQuadGrad(cardX, cardY, cardW, cardH, rgba(16, 17, 13, 0.86f), rgba(11, 12, 9, 0.82f));
        for (float sy = cardY + 6.0f; sy < cardY + cardH - 4.0f; sy += 16.0f) {
            pushQuad(cardX + 2.0f, sy, cardW - 4.0f, 1.0f, rgba(240, 232, 185, 0.026f));
        }

        drawRectOutline(cardX, cardY, cardW, cardH, 1.0f, rgba(225, 202, 128, 0.34f));
        drawCornerBrackets(cardX, cardY, cardW, cardH, 11.0f, 2.0f, rgba(238, 218, 146, 0.90f));

        const float padX    = cardX + 12.0f;
        const float headerY = cardY + 9.0f;

        // Pulsing red REC dot + "REC" + "CAM-01 // BACKROOMS"
        const float pulse = 0.5f + 0.5f * std::sin(state.timeSeconds * 3.2f);
        const glm::vec2 recDotCenter(padX + 4.5f, headerY + 3.5f * hdrScale);
        pushCircle(recDotCenter, 5.8f, 10, rgba(235, 52, 44, 0.14f + 0.18f * pulse));
        pushCircle(recDotCenter, 3.6f, 8,  rgba(242, 64, 54, 0.68f + 0.30f * pulse));

        const float recTextX = padX + 13.0f;
        drawText("REC", recTextX, headerY, hdrScale, rgba(255, 134, 120, 0.84f + 0.16f * pulse));

        const float camTitleX = recTextX + measureTextWidth("REC", hdrScale) + 8.0f;
        drawText("CAM-01 // BACKROOMS", camTitleX, headerY, hdrScale, rgba(238, 224, 168, 0.96f));

        // Right-aligned "VSYNC:ON" or "UNCAPPED" pill badge
        const float badgeX = cardX + cardW - 12.0f - badgeW;
        const float badgeY = std::floor(headerY + (7.0f * hdrScale - badgeH) * 0.5f);
        const glm::vec4 badgeBg  = state.vsyncEnabled ? rgba(32, 48, 30, 0.82f)  : rgba(58, 40, 16, 0.86f);
        const glm::vec4 badgeBdr = state.vsyncEnabled ? rgba(146, 214, 124, 0.55f) : rgba(244, 186, 86, 0.65f);
        const glm::vec4 badgeTxt = state.vsyncEnabled ? rgba(188, 242, 158, 0.96f) : rgba(255, 216, 124, 0.98f);

        pushQuad(badgeX, badgeY, badgeW, badgeH, badgeBg);
        drawRectOutline(badgeX, badgeY, badgeW, badgeH, 1.0f, badgeBdr);
        drawText(
            vsyncLabel,
            badgeX + (badgeW - badgeTextW) * 0.5f,
            badgeY + (badgeH - 7.0f * badgeScale) * 0.5f,
            badgeScale,
            badgeTxt
        );

        // Header separator rule
        const float sepY = headerY + 7.0f * hdrScale + 6.0f;
        pushQuad(padX, sepY, cardW - 24.0f, 1.0f, rgba(225, 202, 128, 0.28f));

        const float rowStep = (textScale < 1.8f) ? 17.0f : 21.0f;
        const float line1Y  = sepY + 6.0f;
        const float line2Y  = line1Y + rowStep;
        const float line3Y  = line2Y + rowStep;
        const float line4Y  = line3Y + rowStep;

        // Line 1: "FPS: 144.0  (6.94 MS)"
        const std::string fpsPartStr(fpsPartBuf);
        drawText(fpsPartStr, padX, line1Y, textScale, rgba(202, 244, 146, 0.98f));
        drawText(
            msPartBuf,
            padX + static_cast<float>(fpsPartStr.size()) * 6.0f * textScale,
            line1Y,
            textScale,
            rgba(176, 212, 148, 0.88f)
        );

        // Line 2: "POS: (X.XX, Y.XX, Z.XX)"
        drawText("POS: ", padX, line2Y, textScale, rgba(186, 178, 144, 0.92f));
        drawText(
            posValBuf,
            padX + 5.0f * 6.0f * textScale,
            line2Y,
            textScale,
            rgba(238, 235, 218, 0.96f)
        );

        // Line 3: "ZONE: <zoneName>" + right-aligned "SEED #<seed>"
        const bool inAnomaly = (state.zoneName.find("ANOMALY") != std::string::npos) ||
                               (state.zoneName.find("anomaly") != std::string::npos);
        drawText("ZONE: ", padX, line3Y, textScale, rgba(186, 178, 144, 0.92f));
        drawText(
            state.zoneName,
            padX + zonePrefixW,
            line3Y + (7.0f * textScale - 7.0f * zoneValScale) * 0.5f,
            zoneValScale,
            inAnomaly ? rgba(106, 238, 226, 0.98f) : rgba(238, 214, 140, 0.96f)
        );
        drawText(
            seedBuf,
            cardX + cardW - 12.0f - seedW,
            line3Y + (7.0f * textScale - 7.0f * seedScale) * 0.5f,
            seedScale,
            rgba(186, 174, 130, 0.82f)
        );

        // Line 4: "CORRIDORS: XX  LIGHTS: XX  CHUNKS: V/T"
        drawText(
            statsLine,
            padX,
            line4Y + (7.0f * textScale - 7.0f * statsScale) * 0.5f,
            statsScale,
            rgba(214, 208, 184, 0.94f)
        );
    }

    // 2C. Optional Centered Amber Toast Notification Pill (y = 24px)
    if (!state.statusToast.empty() && state.statusToastAlpha > 0.01f) {
        const float alpha      = std::clamp(state.statusToastAlpha, 0.0f, 1.0f);
        const float toastScale = (sw < 900.0f) ? 1.5f : 1.85f;
        const float textW      = measureTextWidth(state.statusToast, toastScale);
        const float textH      = 7.0f * toastScale;
        const float pillW      = std::floor(textW + 32.0f);
        const float pillH      = std::floor(textH + 15.0f);

        float pillX = std::floor((sw - pillW) * 0.5f);
        const float pillY = 24.0f;

        const float minFreeX = cardRightEdge + 8.0f;
        const float maxFreeX = mapX_ - pillW - 8.0f;
        if (minFreeX <= maxFreeX) {
            pillX = std::clamp(pillX, minFreeX, maxFreeX);
        }

        pushQuad(pillX + 3.0f, pillY + 3.0f, pillW, pillH, rgba(0, 0, 0, 0.38f * alpha));
        pushQuadGrad(
            pillX, pillY, pillW, pillH,
            rgba(34, 27, 14, 0.92f * alpha),
            rgba(21, 17, 10, 0.88f * alpha)
        );
        pushQuad(pillX, pillY, 3.0f, pillH, rgba(248, 194, 80, 0.96f * alpha));
        pushQuad(pillX + pillW - 3.0f, pillY, 3.0f, pillH, rgba(248, 194, 80, 0.96f * alpha));
        drawRectOutline(pillX, pillY, pillW, pillH, 1.0f, rgba(244, 198, 96, 0.72f * alpha));

        drawText(
            state.statusToast,
            pillX + (pillW - textW) * 0.5f,
            pillY + (pillH - textH) * 0.5f,
            toastScale,
            rgba(255, 228, 148, 0.98f * alpha)
        );
    }

    if (staticVertCount_ <= 0 && batch_.empty()) {
        return;
    }

    // =========================================================================
    // 3. ZERO-STALL 2-DRAW-CALL SUBMISSION & CANONICAL 3D STATE RESTORATION
    // =========================================================================
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    const float sh = static_cast<float>(screenHeight);
    hudShader.use();
    if (cachedHudProg_ != hudShader.ID) {
        cachedHudProg_ = hudShader.ID;
        locScreenSize_ = glGetUniformLocation(hudShader.ID, "uScreenSize");
    }
    if (locScreenSize_ >= 0) {
        glUniform2f(locScreenSize_, sw, sh);
    }

    // Draw Call 1: Static cached minimap, legend, reticle & keycap strip
    if (staticVertCount_ > 0) {
        glBindVertexArray(staticVao_);
        glDrawArrays(GL_TRIANGLES, 0, staticVertCount_);
    }

    // Draw Call 2: Dynamic streaming layer via VBO orphan + glBufferSubData
    if (!batch_.empty()) {
        const size_t dynBytes = batch_.size() * sizeof(HudVertex);
        glBindVertexArray(vao_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        if (dynBytes > dynamicVboCapacityBytes_) {
            dynamicVboCapacityBytes_ = std::max(
                dynBytes + (dynBytes >> 1),
                static_cast<size_t>(4096) * sizeof(HudVertex)
            );
        }
        glBufferData(
            GL_ARRAY_BUFFER,
            static_cast<GLsizeiptr>(dynamicVboCapacityBytes_),
            nullptr,
            GL_STREAM_DRAW
        );
        glBufferSubData(
            GL_ARRAY_BUFFER,
            0,
            static_cast<GLsizeiptr>(dynBytes),
            batch_.data()
        );
        glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(batch_.size()));
        glBindBuffer(GL_ARRAY_BUFFER, 0);
    }

    glBindVertexArray(0);

    // Restore engine's canonical 3D rendering state without any glGet* queries
    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
    glEnable(GL_DEPTH_TEST);
}

} // namespace backrooms
