#ifndef HUD_MINIMAP_H
#define HUD_MINIMAP_H

#include "BackroomsTypes.h"
#include "WorldGenerator.h"
#include <glad/glad.h>
#include <glm/glm.hpp>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

class Shader;

namespace backrooms {

struct HudState {
    float fps = 60.0f;
    float frameTimeMs = 16.67f;
    glm::vec3 cameraPos{0.0f};
    float cameraYawDeg = -90.0f;
    float cameraFovDeg = 60.0f;
    std::string zoneName = "UPPER CORRIDOR";
    uint32_t seed = 0;
    int corridorCount = 0;
    int lightCount = 0;
    int visibleChunks = 0;
    int totalChunks = 0;
    float timeSeconds = 0.0f;
    bool largeMinimap = false;
    bool vsyncEnabled = true;
    bool markAllExplored = false; // True in --capture / --benchmark modes
    std::string statusToast;      // Optional brief notification (e.g. "SCREENSHOT SAVED")
    float statusToastAlpha = 0.0f;
};

class HudMinimap {
public:
    HudMinimap() = default;
    ~HudMinimap();

    HudMinimap(const HudMinimap&) = delete;
    HudMinimap& operator=(const HudMinimap&) = delete;

    void init();
    void render(const Shader& hudShader,
                int screenWidth,
                int screenHeight,
                const WorldGenerator& world,
                const HudState& state);
    void release();

private:
    struct HudVertex {
        glm::vec2 pos;   // Screen pixel coords (origin top-left)
        glm::vec4 color; // RGBA
    };

    // Cached static minimap layer (rebuilt ONLY on seed/resize/mapSize/explored change!)
    GLuint staticVao_ = 0;
    GLuint staticVbo_ = 0;
    GLsizei staticVertCount_ = 0;
    std::vector<HudVertex> staticBatch_;

    // Dynamic streaming HUD layer (player cone, FPS/XYZ text, REC dot, toast)
    GLuint vao_ = 0;
    GLuint vbo_ = 0;
    size_t dynamicVboCapacityBytes_ = 0;
    std::vector<HudVertex> batch_;

    // Exploration fog-of-war memory per seed
    uint32_t trackedSeed_ = 0;
    int exploredCount_ = 0;
    std::array<uint8_t, WorldGenerator::GRID_W * WorldGenerator::GRID_H> explored_{};

    // Static cache invalidation keys
    bool staticValid_ = false;
    uint32_t cachedSeed_ = 0;
    int cachedScreenW_ = 0;
    int cachedScreenH_ = 0;
    bool cachedLargeMap_ = false;
    int cachedExploredCount_ = -1;
    bool cachedAllExplored_ = false;

    // Cached shader uniform location
    GLuint cachedHudProg_ = 0;
    GLint locScreenSize_  = -1;

    // Cached minimap projection transform (reused by dynamic player/lamp overlay)
    float mapX_ = 0.0f, mapY_ = 0.0f, mapSize_ = 0.0f;
    float viewX_ = 0.0f, viewY_ = 0.0f, viewW_ = 0.0f, viewH_ = 0.0f;
    float originPxX_ = 0.0f, originPxY_ = 0.0f, cellPx_ = 1.0f;
    float boxMinGx_ = 0.0f, boxMinGz_ = 0.0f;
    glm::vec2 worldOrigin_{0.0f};

    void rebuildStaticMinimap(int screenWidth,
                              int screenHeight,
                              const WorldGenerator& world,
                              const HudState& state);

    void pushQuadTo(std::vector<HudVertex>& dst, float x, float y, float w, float h, const glm::vec4& color);
    void pushQuad(float x, float y, float w, float h, const glm::vec4& color);
    void pushQuadGrad(float x, float y, float w, float h,
                      const glm::vec4& topColor, const glm::vec4& bottomColor);
    void pushTriangle(const glm::vec2& a, const glm::vec2& b, const glm::vec2& c,
                      const glm::vec4& color);
    void pushLineTo(std::vector<HudVertex>& dst, const glm::vec2& a, const glm::vec2& b,
                    float thickness, const glm::vec4& color);
    void pushLine(const glm::vec2& a, const glm::vec2& b, float thickness,
                  const glm::vec4& color);
    void pushCircle(const glm::vec2& center, float radius, int segments,
                    const glm::vec4& color);
    void drawTextTo(std::vector<HudVertex>& dst, const std::string& text,
                    float x, float y, float pixelScale, const glm::vec4& color);
    void drawText(const std::string& text, float x, float y, float pixelScale,
                  const glm::vec4& color);
};

} // namespace backrooms

#endif // HUD_MINIMAP_H
