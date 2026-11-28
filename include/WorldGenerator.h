#ifndef WORLD_GENERATOR_H
#define WORLD_GENERATOR_H

#include "BackroomsTypes.h"
#include <glad/glad.h>
#include <cstdint>
#include <string>
#include <vector>

namespace backrooms {

struct MeshChunk {
    GLsizei indexOffset = 0; // Offset in indices (multiply by sizeof(uint32_t) for byte pointer)
    GLsizei indexCount  = 0;
    glm::vec3 aabbMin{0.0f};
    glm::vec3 aabbMax{0.0f};
};

class WorldGenerator {
public:
    static constexpr int GRID_W = 24;
    static constexpr int GRID_H = 24;
    static constexpr float CELL_SIZE = 3.2f;
    static constexpr int CHUNK_GRID = 4; // 4x4 spatial chunks (each covers 6x6 cells = 19.2m x 19.2m)

    WorldGenerator();
    ~WorldGenerator();

    WorldGenerator(const WorldGenerator&) = delete;
    WorldGenerator& operator=(const WorldGenerator&) = delete;

    // Generates a genuinely varied, connected multi-level Backrooms layout and uploads chunked VAO/VBO/EBO
    void generate(uint32_t seed);

    // Draws all chunks unconditionally
    void draw() const;

    // Frustum + fog-distance culled draw; returns number of visible chunks rendered
    int drawCulled(const glm::mat4& viewProj,
                   const glm::vec3& viewPos,
                   float maxDrawDist = 46.0f) const;

    // Frees OpenGL buffers
    void releaseGpu();

    // Spawn state (eye position & initial yaw in degrees)
    glm::vec3 getSpawnPosition(float eyeHeight = 1.65f) const;
    float getSpawnYaw() const { return spawnYaw_; }

    // O(1) grid-accelerated collision-resolved movement with smooth wall sliding & slope height tracking
    glm::vec3 resolveMovement(const glm::vec3& currentEyePos,
                              const glm::vec3& desiredHorizontalDelta,
                              float playerRadius = 0.34f,
                              float eyeHeight = 1.65f) const;

    // Exact continuous floor & ceiling height queries in world coordinates
    float sampleFloorHeight(float worldX, float worldZ) const;
    float sampleCeilingHeight(float worldX, float worldZ) const;
    ZoneType sampleZone(float worldX, float worldZ) const;
    static std::string getZoneLabel(ZoneType zone);

    // Map & entity inspection for lighting, minimap, HUD, and automated tour
    const MapCell& getCell(int gx, int gz) const;
    int gridWidth() const { return GRID_W; }
    int gridHeight() const { return GRID_H; }
    float cellSize() const { return CELL_SIZE; }

    const std::vector<LightSource>& getLights() const { return lights_; }
    const std::vector<BoxCollider2D>& getInteriorObstacles() const { return interiorObstacles_; }
    const std::vector<PoiCameraPose>& getTourPoses() const { return tourPoses_; }
    const std::vector<MeshChunk>& getChunks() const { return chunks_; }
    const WorldStats& getStats() const { return stats_; }

private:
    MapCell grid_[GRID_H][GRID_W];
    std::vector<BoxCollider2D> wallColliders_;
    std::vector<BoxCollider2D> interiorObstacles_;
    std::vector<LightSource> lights_;
    std::vector<PoiCameraPose> tourPoses_;
    std::vector<MeshChunk> chunks_;
    WorldStats stats_{};

    glm::vec2 spawnXZ_{0.0f};
    float spawnYaw_ = -90.0f;

    GLuint vao_ = 0;
    GLuint vbo_ = 0;
    GLuint ebo_ = 0;
    GLsizei indexCount_ = 0;

    void buildLayout(uint32_t seed);
    void buildColliders();
    void buildGeometryAndLights(uint32_t seed,
                                std::vector<SceneVertex>& vertices,
                                std::vector<uint32_t>& indices);
    void buildTourPoses();
    void uploadChunkedMesh(const std::vector<SceneVertex>& rawVertices,
                           const std::vector<uint32_t>& rawIndices);
};

} // namespace backrooms

#endif // WORLD_GENERATOR_H
