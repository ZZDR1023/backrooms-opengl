#ifndef BACKROOMS_TYPES_H
#define BACKROOMS_TYPES_H

#include <glm/glm.hpp>
#include <cstdint>
#include <string>
#include <vector>

namespace backrooms {

// Material IDs encoded into SceneVertex::extra.x
enum MaterialId : int {
    MAT_WALLPAPER      = 0, // Damp Level-0 yellow striped/damask wallpaper
    MAT_CARPET         = 1, // Moist brown-ochre woven carpet
    MAT_CEILING_TILE   = 2, // Acoustic mineral-fiber ceiling grid
    MAT_BASEBOARD      = 3, // Dark wood/rubber skirting & door trim
    MAT_LIGHT_EMISSIVE = 4, // Fluorescent diffuser panel (emissive + algorithmic lamp texture)
    MAT_METAL_TRIM     = 5, // Aluminum lamp frame, pillar guards, ajar door, vents, pipes
    MAT_HAZARD_STRIPE  = 6, // Worn industrial caution trim along ramps/steps
    MAT_WALL_MARKING   = 7  // Procedural survey markings (z<1.5), cyan door slit (1.5<=z<2.5), frosted inner window (z>=2.5)
};

enum class ZoneType : uint8_t {
    Empty        = 0,
    FlatUpper    = 1, // y = 0.0m
    FlatLower    = 2, // y = -1.8m
    RampNorth    = 3, // Ascends or descends along -Z/+Z
    RampSouth    = 4,
    RampEast     = 5,
    RampWest     = 6,
    PillarHall   = 7, // Sunken wide columned hall (y = -1.8m, higher ceiling)
    AnomalyRoom  = 8  // Dead-end branch with ajar inspection door & survey marks
};

// Interleaved vertex (14 floats = 56 bytes)
struct SceneVertex {
    glm::vec3 pos;     // location 0: world position
    glm::vec3 normal;  // location 1: world normal
    glm::vec2 uv;      // location 2: metric surface coordinates (meters)
    glm::vec3 tangent; // location 3: world tangent for procedural bump mapping
    glm::vec3 extra;   // location 4: x = materialId, y = baked AO [0..1], z = heightAboveFloor or param
};

enum LightMode : int {
    LIGHT_STEADY     = 0, // Normal warm-white fluorescent hum (subtle 2% ripple)
    LIGHT_AGING_WARM = 1, // Sickly amber aging tube (gentle slow breathing, never harsh flash)
    LIGHT_DYING_DIM  = 2, // Nearly burnt-out dim tube
    LIGHT_ANOMALY    = 3  // Cold cyan-teal glow leaking from behind the ajar inspection door
};

struct LightSource {
    glm::vec3 position{0.0f};          // World position right beneath fixture diffuser
    glm::vec3 axis{1.0f, 0.0f, 0.0f};  // Unit major-axis vector of the 1.10m fluorescent tube (for linear area light)
    glm::vec3 baseColor{1.0f};         // Linear/sRGB tint
    float baseIntensity = 1.0f;        // Luminous strength
    float attenuationLinear = 0.22f;
    float attenuationQuad   = 0.14f;
    int mode = LIGHT_STEADY;
    float phase = 0.0f;                // Deterministic random phase per fixture
};

struct BoxCollider2D {
    float minX = 0.0f;
    float minZ = 0.0f;
    float maxX = 0.0f;
    float maxZ = 0.0f;
};

struct MapCell {
    bool walkable = false;
    ZoneType zone = ZoneType::Empty;
    // Floor elevation at the 4 corners of this cell (meters), C^0 continuous across walkable edges:
    float hNW = 0.0f; // (-X, -Z) corner
    float hNE = 0.0f; // (+X, -Z) corner
    float hSW = 0.0f; // (-X, +Z) corner
    float hSE = 0.0f; // (+X, +Z) corner
    float ceilingOffset = 3.05f; // Ceiling height above floor
    bool hasLamp = false;
    int lampMode = LIGHT_STEADY;
};

struct PoiCameraPose {
    std::string filename;    // e.g. "01_classic_corridor_branch.png"
    std::string title;       // Short description for logs/docs
    glm::vec3 position{0.0f};
    float yaw   = -90.0f;
    float pitch = 0.0f;
    float fogDensityOverride = -1.0f; // < 0 means use default scene fog density
};

struct WorldStats {
    uint32_t seed = 0;
    int corridorCount = 0;
    int cornerCount   = 0;
    int branchCount   = 0;
    int rampCount     = 0;
    int lightCount    = 0;
    int chunkCount    = 0;
    int triangleCount = 0;
    double genTimeMs  = 0.0;
};

} // namespace backrooms

#endif // BACKROOMS_TYPES_H
