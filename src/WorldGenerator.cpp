#include "WorldGenerator.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace backrooms {

namespace {

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kUpperFloorY = 0.0f;
constexpr float kLowerFloorY = -1.80f;
constexpr float kStandardCeilingOffset = 3.05f;
constexpr float kHallCeilingOffset = 3.85f;

struct RampInfo {
    std::array<glm::ivec2, 3> cells{};
    glm::ivec2 step{0, 1};       // Grid direction from high end (0.0m) to low end (-1.8m)
    glm::ivec2 upperEntry{0, 0}; // Walkable FlatUpper cell before cells[0]
    glm::ivec2 lowerExit{0, 0};  // Walkable FlatLower cell after cells[2]
};

struct PillarHallInfo {
    bool valid = false;
    int minGx = 0;
    int maxGx = 0;
    int minGz = 0;
    int maxGz = 0;
    glm::vec2 centerXZ{0.0f};
    float floorY = kLowerFloorY;
    float ceilY = kLowerFloorY + kHallCeilingOffset;
};

struct AnomalyDoorInfo {
    bool valid = false;
    glm::ivec2 cell{0, 0};
    glm::ivec2 approachCell{0, 0};
    glm::vec3 wallCenter{0.0f}; // Midpoint on terminal wall at floor elevation
    glm::vec3 inwardN{0.0f};    // Unit normal pointing from terminal wall into AnomalyRoom
    glm::vec3 rightT{0.0f};     // Unit horizontal vector pointing right when facing terminal wall
};

struct PlaqueSite {
    glm::vec3 center{0.0f};
    glm::vec3 inwardN{0.0f};
    glm::vec3 rightT{0.0f};
    glm::ivec2 hostCell{0, 0};
    glm::ivec2 approachStep{0, 0}; // Unit grid vector pointing AWAY from wall (back along corridor)
    glm::ivec2 sideOpenStep{0, 0}; // Optional open turn direction at junction
};

struct StraightRun {
    glm::ivec2 start{0, 0};
    glm::ivec2 dir{1, 0};
    int length = 0;
    ZoneType zone = ZoneType::FlatUpper;
};

inline float smoothstep01(float edge0, float edge1, float x) {
    if (edge1 <= edge0) {
        return x >= edge1 ? 1.0f : 0.0f;
    }
    float t = glm::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline glm::vec3 safeNormalize(const glm::vec3& v, const glm::vec3& fallback) {
    float lenSq = glm::dot(v, v);
    if (lenSq > 1e-10f) {
        return v * (1.0f / std::sqrt(lenSq));
    }
    return fallback;
}

inline glm::vec3 makeOrthogonalTangent(const glm::vec3& unitNormal, const glm::vec3& preferredDir) {
    glm::vec3 t = preferredDir - unitNormal * glm::dot(preferredDir, unitNormal);
    if (glm::dot(t, t) < 1e-8f) {
        glm::vec3 ref = (std::abs(unitNormal.y) < 0.90f)
                            ? glm::vec3(0.0f, 1.0f, 0.0f)
                            : glm::vec3(1.0f, 0.0f, 0.0f);
        t = glm::cross(ref, unitNormal);
    }
    return safeNormalize(t, glm::vec3(1.0f, 0.0f, 0.0f));
}

inline bool isRampZone(ZoneType z) {
    return z == ZoneType::RampNorth || z == ZoneType::RampSouth ||
           z == ZoneType::RampEast  || z == ZoneType::RampWest;
}

inline bool inBounds(int gx, int gz) {
    return gx >= 0 && gx < WorldGenerator::GRID_W &&
           gz >= 0 && gz < WorldGenerator::GRID_H;
}

inline float evalCellFloor(const MapCell& c, float tx, float tz) {
    float top = glm::mix(c.hNW, c.hNE, tx);
    float bot = glm::mix(c.hSW, c.hSE, tx);
    return glm::mix(top, bot, tz);
}

inline float pointToBoxDist(float x, float z, const BoxCollider2D& b) {
    float cx = glm::clamp(x, b.minX, b.maxX);
    float cz = glm::clamp(z, b.minZ, b.maxZ);
    float dx = x - cx;
    float dz = z - cz;
    return std::sqrt(dx * dx + dz * dz);
}

float computeSurfaceAO(float wx,
                       float wz,
                       float minCornerAO,
                       float edgeAO,
                       const MapCell grid[WorldGenerator::GRID_H][WorldGenerator::GRID_W],
                       const std::vector<BoxCollider2D>& obstacleBoxes) {
    const float cs = WorldGenerator::CELL_SIZE;
    const int qx = static_cast<int>(std::floor(wx / cs));
    const int qz = static_cast<int>(std::floor(wz / cs));

    float d1 = 10.0f;
    float d2 = 10.0f;

    auto consider = [&](const BoxCollider2D& b) {
        if (wx < b.minX - 0.70f || wx > b.maxX + 0.70f ||
            wz < b.minZ - 0.70f || wz > b.maxZ + 0.70f) {
            return;
        }
        float d = pointToBoxDist(wx, wz, b);
        if (d < d1) {
            d2 = d1;
            d1 = d;
        } else if (d < d2) {
            d2 = d;
        }
    };

    // O(1) 3x3 grid-cell neighborhood scan (merging contiguous horizontal non-walkable cells per row)
    for (int dz = -1; dz <= 1; ++dz) {
        const int nz = qz + dz;
        const float minZ = static_cast<float>(nz) * cs;
        const float maxZ = minZ + cs;
        if (wz < minZ - 0.70f || wz > maxZ + 0.70f) {
            continue;
        }
        int dx = -1;
        while (dx <= 1) {
            const int nx = qx + dx;
            if (!inBounds(nx, nz) || !grid[nz][nx].walkable) {
                const int startNx = nx;
                ++dx;
                while (dx <= 1) {
                    const int nx2 = qx + dx;
                    if (!inBounds(nx2, nz) || !grid[nz][nx2].walkable) {
                        ++dx;
                    } else {
                        break;
                    }
                }
                const int endNx = qx + dx;
                consider(BoxCollider2D{
                    static_cast<float>(startNx) * cs,
                    minZ,
                    static_cast<float>(endNx) * cs,
                    maxZ});
            } else {
                ++dx;
            }
        }
    }

    for (const auto& b : obstacleBoxes) {
        consider(b);
    }

    float primary = glm::mix(edgeAO, 1.0f, smoothstep01(0.0f, 0.56f, d1));
    // Deepen concave corners slightly where two distinct colliders meet closely
    float cornerFactor = glm::mix(0.90f, 1.0f, smoothstep01(0.02f, 0.45f, d2));
    return glm::clamp(primary * cornerFactor, minCornerAO, 1.0f);
}

struct MeshBuilder {
    std::vector<SceneVertex>& vertices;
    std::vector<uint32_t>& indices;

    void addQuad(const glm::vec3& p0,
                 const glm::vec3& p1,
                 const glm::vec3& p2,
                 const glm::vec3& p3,
                 const glm::vec3& intendedNormal,
                 const glm::vec3& tangentHint,
                 const glm::vec2& uv0,
                 const glm::vec2& uv1,
                 const glm::vec2& uv2,
                 const glm::vec2& uv3,
                 MaterialId mat,
                 float ao0,
                 float ao1,
                 float ao2,
                 float ao3,
                 float ez0 = 0.0f,
                 float ez1 = 0.0f,
                 float ez2 = 0.0f,
                 float ez3 = 0.0f) {
        glm::vec3 n = safeNormalize(intendedNormal, glm::vec3(0.0f, 1.0f, 0.0f));
        glm::vec3 t = makeOrthogonalTangent(n, tangentHint);
        float matF = static_cast<float>(mat);

        uint32_t base = static_cast<uint32_t>(vertices.size());
        vertices.push_back(SceneVertex{p0, n, uv0, t, glm::vec3(matF, glm::clamp(ao0, 0.42f, 1.0f), ez0)});
        vertices.push_back(SceneVertex{p1, n, uv1, t, glm::vec3(matF, glm::clamp(ao1, 0.42f, 1.0f), ez1)});
        vertices.push_back(SceneVertex{p2, n, uv2, t, glm::vec3(matF, glm::clamp(ao2, 0.42f, 1.0f), ez2)});
        vertices.push_back(SceneVertex{p3, n, uv3, t, glm::vec3(matF, glm::clamp(ao3, 0.42f, 1.0f), ez3)});

        glm::vec3 crossN = glm::cross(p1 - p0, p2 - p0);
        if (glm::dot(crossN, crossN) < 1e-10f) {
            crossN = glm::cross(p2 - p0, p3 - p0);
        }
        if (glm::dot(crossN, n) >= 0.0f) {
            indices.push_back(base + 0u);
            indices.push_back(base + 1u);
            indices.push_back(base + 2u);
            indices.push_back(base + 0u);
            indices.push_back(base + 2u);
            indices.push_back(base + 3u);
        } else {
            indices.push_back(base + 0u);
            indices.push_back(base + 2u);
            indices.push_back(base + 1u);
            indices.push_back(base + 0u);
            indices.push_back(base + 3u);
            indices.push_back(base + 2u);
        }
    }

    // Emits a metric-UV quad where U runs from p0->p1 and V runs from p0->p3
    void addMetricQuad(const glm::vec3& p0,
                       const glm::vec3& p1,
                       const glm::vec3& p2,
                       const glm::vec3& p3,
                       const glm::vec3& intendedNormal,
                       MaterialId mat,
                       float aoBottom,
                       float aoTop,
                       float extraZ = 0.0f) {
        float w = glm::length(p1 - p0);
        float h = glm::length(p3 - p0);
        glm::vec3 tanHint = p1 - p0;
        addQuad(p0, p1, p2, p3,
                intendedNormal,
                tanHint,
                glm::vec2(0.0f, 0.0f),
                glm::vec2(w, 0.0f),
                glm::vec2(w, h),
                glm::vec2(0.0f, h),
                mat,
                aoBottom, aoBottom, aoTop, aoTop,
                extraZ, extraZ, extraZ, extraZ);
    }

    // Emits selected faces of an oriented box [center +- halfU*u +- halfV*v +- halfW*w]
    // faceMask bits: 1=-U, 2=+U, 4=-V, 8=+V, 16=-W, 32=+W
    void addOrientedBox(const glm::vec3& center,
                        const glm::vec3& axisU,
                        const glm::vec3& axisV,
                        const glm::vec3& axisW,
                        float halfU,
                        float halfV,
                        float halfW,
                        MaterialId mat,
                        float aoLow,
                        float aoHigh,
                        uint32_t faceMask = 63u,
                        float extraZ = 0.0f) {
        glm::vec3 u = axisU * halfU;
        glm::vec3 v = axisV * halfV;
        glm::vec3 w = axisW * halfW;

        glm::vec3 c000 = center - u - v - w;
        glm::vec3 c100 = center + u - v - w;
        glm::vec3 c110 = center + u + v - w;
        glm::vec3 c010 = center - u + v - w;
        glm::vec3 c001 = center - u - v + w;
        glm::vec3 c101 = center + u - v + w;
        glm::vec3 c111 = center + u + v + w;
        glm::vec3 c011 = center - u + v + w;

        if ((faceMask & 32u) != 0u) { // +W
            addMetricQuad(c001, c101, c111, c011, axisW, mat, aoLow, aoHigh, extraZ);
        }
        if ((faceMask & 16u) != 0u) { // -W
            addMetricQuad(c100, c000, c010, c110, -axisW, mat, aoLow, aoHigh, extraZ);
        }
        if ((faceMask & 2u) != 0u) { // +U
            addMetricQuad(c101, c100, c110, c111, axisU, mat, aoLow, aoHigh, extraZ);
        }
        if ((faceMask & 1u) != 0u) { // -U
            addMetricQuad(c000, c001, c011, c010, -axisU, mat, aoLow, aoHigh, extraZ);
        }
        if ((faceMask & 8u) != 0u) { // +V
            addMetricQuad(c011, c111, c110, c010, axisV, mat, aoHigh, aoHigh, extraZ);
        }
        if ((faceMask & 4u) != 0u) { // -V
            addMetricQuad(c000, c100, c101, c001, -axisV, mat, aoLow, aoLow, extraZ);
        }
    }
};

std::vector<RampInfo> findRamps(const MapCell grid[WorldGenerator::GRID_H][WorldGenerator::GRID_W]) {
    std::vector<RampInfo> ramps;
    for (int gz = 1; gz < WorldGenerator::GRID_H - 1; ++gz) {
        for (int gx = 1; gx < WorldGenerator::GRID_W - 1; ++gx) {
            const MapCell& c = grid[gz][gx];
            if (!c.walkable || !isRampZone(c.zone)) {
                continue;
            }
            glm::ivec2 step{0, 0};
            if (c.zone == ZoneType::RampSouth) step = {0, 1};
            else if (c.zone == ZoneType::RampNorth) step = {0, -1};
            else if (c.zone == ZoneType::RampEast) step = {1, 0};
            else if (c.zone == ZoneType::RampWest) step = {-1, 0};

            glm::ivec2 prev = glm::ivec2(gx, gz) - step;
            if (!inBounds(prev.x, prev.y) || grid[prev.y][prev.x].zone != ZoneType::FlatUpper) {
                continue; // Only start from the high-end cell R0 touching FlatUpper
            }

            glm::ivec2 r1 = glm::ivec2(gx, gz) + step;
            glm::ivec2 r2 = glm::ivec2(gx, gz) + step * 2;
            glm::ivec2 exitCell = glm::ivec2(gx, gz) + step * 3;
            if (inBounds(r2.x, r2.y) && isRampZone(grid[r1.y][r1.x].zone) && isRampZone(grid[r2.y][r2.x].zone)) {
                RampInfo info;
                info.cells = {glm::ivec2(gx, gz), r1, r2};
                info.step = step;
                info.upperEntry = prev;
                info.lowerExit = exitCell;
                ramps.push_back(info);
            }
        }
    }
    return ramps;
}

PillarHallInfo findPillarHall(const MapCell grid[WorldGenerator::GRID_H][WorldGenerator::GRID_W]) {
    PillarHallInfo info;
    int minX = WorldGenerator::GRID_W;
    int maxX = -1;
    int minZ = WorldGenerator::GRID_H;
    int maxZ = -1;

    for (int gz = 0; gz < WorldGenerator::GRID_H; ++gz) {
        for (int gx = 0; gx < WorldGenerator::GRID_W; ++gx) {
            if (grid[gz][gx].walkable && grid[gz][gx].zone == ZoneType::PillarHall) {
                minX = std::min(minX, gx);
                maxX = std::max(maxX, gx);
                minZ = std::min(minZ, gz);
                maxZ = std::max(maxZ, gz);
                info.floorY = grid[gz][gx].hNW;
                info.ceilY = info.floorY + grid[gz][gx].ceilingOffset;
                info.valid = true;
            }
        }
    }
    if (info.valid) {
        info.minGx = minX;
        info.maxGx = maxX;
        info.minGz = minZ;
        info.maxGz = maxZ;
        info.centerXZ = glm::vec2(
            0.5f * static_cast<float>(minX + maxX + 1) * WorldGenerator::CELL_SIZE,
            0.5f * static_cast<float>(minZ + maxZ + 1) * WorldGenerator::CELL_SIZE);
    }
    return info;
}

AnomalyDoorInfo findAnomalyRoom(const MapCell grid[WorldGenerator::GRID_H][WorldGenerator::GRID_W]) {
    AnomalyDoorInfo info;
    const std::array<glm::ivec2, 4> dirs{{{0, -1}, {0, 1}, {-1, 0}, {1, 0}}};

    for (int gz = 1; gz < WorldGenerator::GRID_H - 1; ++gz) {
        for (int gx = 1; gx < WorldGenerator::GRID_W - 1; ++gx) {
            if (!grid[gz][gx].walkable || grid[gz][gx].zone != ZoneType::AnomalyRoom) {
                continue;
            }
            for (const auto& d : dirs) {
                int nx = gx + d.x;
                int nz = gz + d.y;
                if (inBounds(nx, nz) && grid[nz][nx].walkable) {
                    info.valid = true;
                    info.cell = {gx, gz};
                    info.approachCell = {nx, nz};
                    // Terminal wall is opposite the walkable neighbor (direction -d)
                    info.inwardN = glm::vec3(static_cast<float>(d.x), 0.0f, static_cast<float>(d.y));
                    info.rightT = glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), info.inwardN);

                    float cx = (static_cast<float>(gx) + 0.5f) * WorldGenerator::CELL_SIZE;
                    float cz = (static_cast<float>(gz) + 0.5f) * WorldGenerator::CELL_SIZE;
                    float floorY = grid[gz][gx].hNW;
                    info.wallCenter = glm::vec3(cx, floorY, cz) -
                                      info.inwardN * (0.5f * WorldGenerator::CELL_SIZE);
                    return info;
                }
            }
        }
    }
    return info;
}

std::vector<StraightRun> findStraightRuns(
    const MapCell grid[WorldGenerator::GRID_H][WorldGenerator::GRID_W],
    ZoneType targetZone) {
    std::vector<StraightRun> runs;

    // Horizontal runs (+X)
    for (int gz = 1; gz < WorldGenerator::GRID_H - 1; ++gz) {
        int gx = 1;
        while (gx < WorldGenerator::GRID_W - 1) {
            if (grid[gz][gx].walkable && grid[gz][gx].zone == targetZone) {
                int startX = gx;
                while (gx < WorldGenerator::GRID_W - 1 &&
                       grid[gz][gx].walkable &&
                       grid[gz][gx].zone == targetZone) {
                    ++gx;
                }
                int len = gx - startX;
                if (len >= 3) {
                    runs.push_back(StraightRun{{startX, gz}, {1, 0}, len, targetZone});
                }
            } else {
                ++gx;
            }
        }
    }

    // Vertical runs (+Z)
    for (int gx = 1; gx < WorldGenerator::GRID_W - 1; ++gx) {
        int gz = 1;
        while (gz < WorldGenerator::GRID_H - 1) {
            if (grid[gz][gx].walkable && grid[gz][gx].zone == targetZone) {
                int startZ = gz;
                while (gz < WorldGenerator::GRID_H - 1 &&
                       grid[gz][gx].walkable &&
                       grid[gz][gx].zone == targetZone) {
                    ++gz;
                }
                int len = gz - startZ;
                if (len >= 3) {
                    runs.push_back(StraightRun{{gx, startZ}, {0, 1}, len, targetZone});
                }
            } else {
                ++gz;
            }
        }
    }

    std::sort(runs.begin(), runs.end(), [](const StraightRun& a, const StraightRun& b) {
        return a.length > b.length;
    });
    return runs;
}

std::vector<PlaqueSite> findSurveyPlaqueSites(
    const MapCell grid[WorldGenerator::GRID_H][WorldGenerator::GRID_W],
    const std::vector<RampInfo>& ramps,
    const PillarHallInfo& hall,
    const AnomalyDoorInfo& anom) {
    std::vector<PlaqueSite> sites;
    const std::array<glm::ivec2, 4> dirs{{{0, -1}, {0, 1}, {-1, 0}, {1, 0}}};
    const float cs = WorldGenerator::CELL_SIZE;

    // 1. Primary T-junction head-on wall in FlatUpper (frames plaque + turn + ceiling grid for Pose 07)
    for (int gz = 1; gz < WorldGenerator::GRID_H - 1 && sites.empty(); ++gz) {
        for (int gx = 1; gx < WorldGenerator::GRID_W - 1 && sites.empty(); ++gx) {
            if (!grid[gz][gx].walkable || grid[gz][gx].zone != ZoneType::FlatUpper) {
                continue;
            }
            int walkCount = 0;
            glm::ivec2 wallDir{0, 0};
            for (const auto& d : dirs) {
                if (inBounds(gx + d.x, gz + d.y) && grid[gz + d.y][gx + d.x].walkable) {
                    ++walkCount;
                } else {
                    wallDir = d;
                }
            }
            if (walkCount != 3) {
                continue;
            }
            glm::ivec2 back = -wallDir;
            glm::ivec2 b1 = glm::ivec2(gx, gz) + back;
            glm::ivec2 b2 = glm::ivec2(gx, gz) + back * 2;
            if (!inBounds(b2.x, b2.y) ||
                grid[b1.y][b1.x].zone != ZoneType::FlatUpper ||
                grid[b2.y][b2.x].zone != ZoneType::FlatUpper) {
                continue;
            }
            glm::vec3 inN(-static_cast<float>(wallDir.x), 0.0f, -static_cast<float>(wallDir.y));
            glm::vec3 rightT = glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), inN);
            glm::ivec2 openTurn(static_cast<int>(std::round(rightT.x)),
                                static_cast<int>(std::round(rightT.z)));

            float cx = (static_cast<float>(gx) + 0.5f) * cs;
            float cz = (static_cast<float>(gz) + 0.5f) * cs;
            float floorY = grid[gz][gx].hNW;
            PlaqueSite s;
            // Offset slightly from corner so the camera simultaneously catches the plaque & open branch
            s.center = glm::vec3(cx, floorY + 1.54f, cz) - inN * (0.5f * cs) - rightT * 0.34f;
            s.inwardN = inN;
            s.rightT = rightT;
            s.hostCell = {gx, gz};
            s.approachStep = back;
            s.sideOpenStep = openTurn;
            sites.push_back(s);
        }
    }

    // 2 & 3. Lateral walls at the high threshold of Ramp 1 and Ramp 2
    for (size_t i = 0; i < ramps.size() && i < 2u; ++i) {
        const auto& r = ramps[i];
        glm::ivec2 c0 = r.cells[0];
        glm::vec3 stepVec(static_cast<float>(r.step.x), 0.0f, static_cast<float>(r.step.y));
        glm::vec3 latOut = (i == 0u)
                               ? glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), stepVec)
                               : -glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), stepVec);
        glm::vec3 inN = -latOut;
        glm::vec3 rightT = glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), inN);

        float cx = (static_cast<float>(c0.x) + 0.5f) * cs;
        float cz = (static_cast<float>(c0.y) + 0.5f) * cs;
        // Position 0.65m past high threshold so local ramp floor is ~ -0.12m
        glm::vec3 basePos = glm::vec3(cx, 0.0f, cz) - stepVec * (0.5f * cs - 0.65f) + latOut * (0.5f * cs);
        PlaqueSite s;
        s.center = glm::vec3(basePos.x, -0.12f + 1.52f, basePos.z);
        s.inwardN = inN;
        s.rightT = rightT;
        s.hostCell = c0;
        s.approachStep = -r.step;
        sites.push_back(s);
    }

    // 4. Sunken Pillar Hall entrance portal lateral wall (supports all 8 dihedral rotations)
    if (hall.valid) {
        int midX = (hall.minGx + hall.maxGx) / 2;
        int midZ = (hall.minGz + hall.maxGz) / 2;
        const std::array<glm::ivec2, 4> portalCandidates{{
            {hall.minGx - 1, midZ},
            {hall.maxGx + 1, midZ},
            {midX, hall.minGz - 1},
            {midX, hall.maxGz + 1}}};
        bool placedHallPlaque = false;
        for (const auto& pc : portalCandidates) {
            if (placedHallPlaque || !inBounds(pc.x, pc.y) || !grid[pc.y][pc.x].walkable) {
                continue;
            }
            for (const auto& d : dirs) {
                if (inBounds(pc.x + d.x, pc.y + d.y) && !grid[pc.y + d.y][pc.x + d.x].walkable) {
                    glm::vec3 inN(-static_cast<float>(d.x), 0.0f, -static_cast<float>(d.y));
                    glm::vec3 rightT = glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), inN);
                    float cx = (static_cast<float>(pc.x) + 0.5f) * cs;
                    float cz = (static_cast<float>(pc.y) + 0.5f) * cs;
                    PlaqueSite s;
                    s.center = glm::vec3(cx, hall.floorY + 1.52f, cz) - inN * (0.5f * cs);
                    s.inwardN = inN;
                    s.rightT = rightT;
                    s.hostCell = pc;
                    sites.push_back(s);
                    placedHallPlaque = true;
                    break;
                }
            }
        }
    }

    // 5. Anomaly approach corridor lateral warning plaque
    if (anom.valid) {
        int ax = anom.approachCell.x;
        int az = anom.approachCell.y;
        glm::ivec2 perp(-static_cast<int>(std::round(anom.inwardN.z)),
                        static_cast<int>(std::round(anom.inwardN.x)));
        for (int sgn : {1, -1}) {
            glm::ivec2 side = perp * sgn;
            if (inBounds(ax + side.x, az + side.y) && !grid[az + side.y][ax + side.x].walkable) {
                glm::vec3 inN(-static_cast<float>(side.x), 0.0f, -static_cast<float>(side.y));
                glm::vec3 rightT = glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), inN);
                float cx = (static_cast<float>(ax) + 0.5f) * cs;
                float cz = (static_cast<float>(az) + 0.5f) * cs;
                PlaqueSite s;
                s.center = glm::vec3(cx, grid[az][ax].hNW + 1.52f, cz) - inN * (0.5f * cs);
                s.inwardN = inN;
                s.rightT = rightT;
                s.hostCell = anom.approachCell;
                sites.push_back(s);
                break;
            }
        }
    }

    // 6. Upper L-corner survey plaque
    for (int gz = 1; gz < WorldGenerator::GRID_H - 1 && sites.size() < 6u; ++gz) {
        for (int gx = 1; gx < WorldGenerator::GRID_W - 1 && sites.size() < 6u; ++gx) {
            if (!grid[gz][gx].walkable || grid[gz][gx].zone != ZoneType::FlatUpper) {
                continue;
            }
            bool n = grid[gz - 1][gx].walkable;
            bool s = grid[gz + 1][gx].walkable;
            bool w = grid[gz][gx - 1].walkable;
            bool e = grid[gz][gx + 1].walkable;
            int deg = (n ? 1 : 0) + (s ? 1 : 0) + (w ? 1 : 0) + (e ? 1 : 0);
            if (deg == 2 && !((n && s) || (w && e))) {
                glm::ivec2 wallDir = !n ? glm::ivec2(0, -1) : glm::ivec2(0, 1);
                glm::vec3 inN(-static_cast<float>(wallDir.x), 0.0f, -static_cast<float>(wallDir.y));
                glm::vec3 rightT = glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), inN);
                float cx = (static_cast<float>(gx) + 0.5f) * cs;
                float cz = (static_cast<float>(gz) + 0.5f) * cs;
                PlaqueSite site;
                site.center = glm::vec3(cx, grid[gz][gx].hNW + 1.52f, cz) - inN * (0.5f * cs);
                site.inwardN = inN;
                site.rightT = rightT;
                site.hostCell = {gx, gz};
                sites.push_back(site);
            }
        }
    }

    return sites;
}

void buildTrofferFixture(MeshBuilder& mb,
                         const glm::vec3& ceilingCenter,
                         const glm::vec3& axisLong,
                         const glm::vec3& axisWide,
                         const glm::vec3& downNormal,
                         int lightIndex) {
    // Outer metallic frame: 1.20m x 0.38m x 0.05m
    // Inner emissive diffuser opening: 1.10m x 0.28m recessed 0.022m inside the 0.05m frame
    const float halfOuterL = 0.60f;
    const float halfOuterW = 0.19f;
    const float halfInnerL = 0.55f;
    const float halfInnerW = 0.14f;
    const float frameDepth = 0.050f;
    const float diffuserOffset = 0.028f;

    const float railLWidth = halfOuterL - halfInnerL; // 0.05m
    const float railWWidth = halfOuterW - halfInnerW; // 0.05m

    // Long side rails (-W and +W): full 1.20m length x 0.05m width x 0.05m depth
    // Omit top face (-downNormal, mask bit 4 when axisV = downNormal) pressed against ceiling
    for (float signW : {-1.0f, 1.0f}) {
        glm::vec3 railCenter = ceilingCenter +
                               axisWide * (signW * (halfInnerW + 0.5f * railWWidth)) +
                               downNormal * (0.5f * frameDepth);
        mb.addOrientedBox(railCenter,
                          axisLong,
                          downNormal,
                          axisWide,
                          halfOuterL,
                          0.5f * frameDepth,
                          0.5f * railWWidth,
                          MAT_METAL_TRIM,
                          0.68f,
                          0.88f,
                          1u | 2u | 8u | 16u | 32u);
    }

    // Short end rails (-L and +L): 0.05m length x 0.28m inner width x 0.05m depth
    for (float signL : {-1.0f, 1.0f}) {
        glm::vec3 railCenter = ceilingCenter +
                               axisLong * (signL * (halfInnerL + 0.5f * railLWidth)) +
                               downNormal * (0.5f * frameDepth);
        // Omit ends touching the long rails (-W, +W = bits 16, 32) and ceiling top (-V = bit 4)
        mb.addOrientedBox(railCenter,
                          axisLong,
                          downNormal,
                          axisWide,
                          0.5f * railLWidth,
                          0.5f * frameDepth,
                          halfInnerW,
                          MAT_METAL_TRIM,
                          0.68f,
                          0.88f,
                          1u | 2u | 8u);
    }

    // Recessed emissive acrylic diffuser panel (1.10m x 0.30m overlap-sealed inside rails)
    // Pass axisWide as tangentHint so TBN[0] spans the 0.30m width and TBN[1] spans the 1.10m tube length
    glm::vec3 panelCenter = ceilingCenter + downNormal * diffuserOffset;
    glm::vec3 p0 = panelCenter - axisLong * 0.55f - axisWide * 0.15f;
    glm::vec3 p1 = panelCenter + axisLong * 0.55f - axisWide * 0.15f;
    glm::vec3 p2 = panelCenter + axisLong * 0.55f + axisWide * 0.15f;
    glm::vec3 p3 = panelCenter - axisLong * 0.55f + axisWide * 0.15f;
    float lightIdxF = static_cast<float>(lightIndex);
    mb.addQuad(p0, p1, p2, p3,
               downNormal,
               axisWide,
               glm::vec2(0.0f, 0.0f),
               glm::vec2(1.10f, 0.0f),
               glm::vec2(1.10f, 0.30f),
               glm::vec2(0.0f, 0.30f),
               MAT_LIGHT_EMISSIVE,
               1.0f, 1.0f, 1.0f, 1.0f,
               lightIdxF, lightIdxF, lightIdxF, lightIdxF);
}

} // namespace

WorldGenerator::WorldGenerator() = default;

WorldGenerator::~WorldGenerator() {
    releaseGpu();
}

void WorldGenerator::releaseGpu() {
    if (vao_ != 0 && glDeleteVertexArrays != nullptr) {
        glDeleteVertexArrays(1, &vao_);
        vao_ = 0;
    }
    if (vbo_ != 0 && glDeleteBuffers != nullptr) {
        glDeleteBuffers(1, &vbo_);
        vbo_ = 0;
    }
    if (ebo_ != 0 && glDeleteBuffers != nullptr) {
        glDeleteBuffers(1, &ebo_);
        ebo_ = 0;
    }
    indexCount_ = 0;
}

void WorldGenerator::draw() const {
    if (vao_ != 0 && indexCount_ > 0 && glBindVertexArray != nullptr) {
        glBindVertexArray(vao_);
        glDrawElements(GL_TRIANGLES, indexCount_, GL_UNSIGNED_INT, nullptr);
        glBindVertexArray(0);
    }
}

int WorldGenerator::drawCulled(const glm::mat4& viewProj,
                               const glm::vec3& viewPos,
                               float maxDrawDist) const {
    if (vao_ == 0 || indexCount_ <= 0 || chunks_.empty() || glBindVertexArray == nullptr) {
        return 0;
    }

    // Gribb-Hartmann frustum plane extraction from column-major viewProj (clip.w +- clip.{x,y,z} >= 0)
    const glm::vec4 row0(viewProj[0][0], viewProj[1][0], viewProj[2][0], viewProj[3][0]);
    const glm::vec4 row1(viewProj[0][1], viewProj[1][1], viewProj[2][1], viewProj[3][1]);
    const glm::vec4 row2(viewProj[0][2], viewProj[1][2], viewProj[2][2], viewProj[3][2]);
    const glm::vec4 row3(viewProj[0][3], viewProj[1][3], viewProj[2][3], viewProj[3][3]);

    std::array<glm::vec4, 6> planes{{
        row3 + row0, // Left
        row3 - row0, // Right
        row3 + row1, // Bottom
        row3 - row1, // Top
        row3 + row2, // Near
        row3 - row2  // Far
    }};
    for (auto& pl : planes) {
        float invLen = 1.0f / std::max(glm::length(glm::vec3(pl)), 1e-8f);
        pl *= invLen;
    }

    const bool useDistCull = (maxDrawDist > 0.0f);
    const float maxDistSq = maxDrawDist * maxDrawDist;

    glBindVertexArray(vao_);
    int visibleCount = 0;

    for (const auto& chunk : chunks_) {
        if (chunk.indexCount <= 0) {
            continue;
        }
        if (useDistCull) {
            glm::vec3 closestPt = glm::clamp(viewPos, chunk.aabbMin, chunk.aabbMax);
            glm::vec3 diff = viewPos - closestPt;
            if (glm::dot(diff, diff) > maxDistSq) {
                continue;
            }
        }

        bool outside = false;
        for (const auto& pl : planes) {
            glm::vec3 pVert(
                (pl.x >= 0.0f) ? chunk.aabbMax.x : chunk.aabbMin.x,
                (pl.y >= 0.0f) ? chunk.aabbMax.y : chunk.aabbMin.y,
                (pl.z >= 0.0f) ? chunk.aabbMax.z : chunk.aabbMin.z);
            if (pl.x * pVert.x + pl.y * pVert.y + pl.z * pVert.z + pl.w < 0.0f) {
                outside = true;
                break;
            }
        }
        if (outside) {
            continue;
        }

        const void* offsetPtr = reinterpret_cast<const void*>(
            static_cast<uintptr_t>(chunk.indexOffset) * sizeof(uint32_t));
        glDrawElements(GL_TRIANGLES, chunk.indexCount, GL_UNSIGNED_INT, offsetPtr);
        ++visibleCount;
    }

    glBindVertexArray(0);
    return visibleCount;
}

void WorldGenerator::generate(uint32_t seed) {
    const auto genStart = std::chrono::steady_clock::now();

    wallColliders_.clear();
    interiorObstacles_.clear();
    lights_.clear();
    tourPoses_.clear();
    chunks_.clear();
    stats_ = WorldStats{};
    stats_.seed = seed;

    buildLayout(seed);
    buildColliders();

    std::vector<SceneVertex> vertices;
    std::vector<uint32_t> indices;
    vertices.reserve(32000);
    indices.reserve(64000);
    buildGeometryAndLights(seed, vertices, indices);

    stats_.lightCount = static_cast<int>(lights_.size());
    buildTourPoses();
    uploadChunkedMesh(vertices, indices);

    const auto genEnd = std::chrono::steady_clock::now();
    stats_.genTimeMs = std::chrono::duration<double, std::milli>(genEnd - genStart).count();
}

glm::vec3 WorldGenerator::getSpawnPosition(float eyeHeight) const {
    float floorY = sampleFloorHeight(spawnXZ_.x, spawnXZ_.y);
    float ceilY = sampleCeilingHeight(spawnXZ_.x, spawnXZ_.y);
    float y = std::min(floorY + eyeHeight, ceilY - 0.25f);
    return glm::vec3(spawnXZ_.x, y, spawnXZ_.y);
}

const MapCell& WorldGenerator::getCell(int gx, int gz) const {
    static const MapCell kEmptyCell{};
    if (!inBounds(gx, gz)) {
        return kEmptyCell;
    }
    return grid_[gz][gx];
}

float WorldGenerator::sampleFloorHeight(float worldX, float worldZ) const {
    int gx = static_cast<int>(std::floor(worldX / CELL_SIZE));
    int gz = static_cast<int>(std::floor(worldZ / CELL_SIZE));

    if (inBounds(gx, gz) && grid_[gz][gx].walkable) {
        float tx = glm::clamp((worldX - static_cast<float>(gx) * CELL_SIZE) / CELL_SIZE, 0.0f, 1.0f);
        float tz = glm::clamp((worldZ - static_cast<float>(gz) * CELL_SIZE) / CELL_SIZE, 0.0f, 1.0f);
        return evalCellFloor(grid_[gz][gx], tx, tz);
    }

    // Clamp onto the nearest walkable cell in a 3x3 neighborhood for boundary continuity
    float bestDistSq = 1e9f;
    float bestFloor = kUpperFloorY;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = gx + dx;
            int nz = gz + dz;
            if (!inBounds(nx, nz) || !grid_[nz][nx].walkable) {
                continue;
            }
            float minX = static_cast<float>(nx) * CELL_SIZE;
            float maxX = minX + CELL_SIZE;
            float minZ = static_cast<float>(nz) * CELL_SIZE;
            float maxZ = minZ + CELL_SIZE;
            float cx = glm::clamp(worldX, minX, maxX);
            float cz = glm::clamp(worldZ, minZ, maxZ);
            float dSq = (worldX - cx) * (worldX - cx) + (worldZ - cz) * (worldZ - cz);
            if (dSq < bestDistSq) {
                bestDistSq = dSq;
                float tx = glm::clamp((cx - minX) / CELL_SIZE, 0.0f, 1.0f);
                float tz = glm::clamp((cz - minZ) / CELL_SIZE, 0.0f, 1.0f);
                bestFloor = evalCellFloor(grid_[nz][nx], tx, tz);
            }
        }
    }
    return bestFloor;
}

float WorldGenerator::sampleCeilingHeight(float worldX, float worldZ) const {
    int gx = static_cast<int>(std::floor(worldX / CELL_SIZE));
    int gz = static_cast<int>(std::floor(worldZ / CELL_SIZE));

    if (inBounds(gx, gz) && grid_[gz][gx].walkable) {
        float tx = glm::clamp((worldX - static_cast<float>(gx) * CELL_SIZE) / CELL_SIZE, 0.0f, 1.0f);
        float tz = glm::clamp((worldZ - static_cast<float>(gz) * CELL_SIZE) / CELL_SIZE, 0.0f, 1.0f);
        return evalCellFloor(grid_[gz][gx], tx, tz) + grid_[gz][gx].ceilingOffset;
    }

    float bestDistSq = 1e9f;
    float bestCeil = kUpperFloorY + kStandardCeilingOffset;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = gx + dx;
            int nz = gz + dz;
            if (!inBounds(nx, nz) || !grid_[nz][nx].walkable) {
                continue;
            }
            float minX = static_cast<float>(nx) * CELL_SIZE;
            float maxX = minX + CELL_SIZE;
            float minZ = static_cast<float>(nz) * CELL_SIZE;
            float maxZ = minZ + CELL_SIZE;
            float cx = glm::clamp(worldX, minX, maxX);
            float cz = glm::clamp(worldZ, minZ, maxZ);
            float dSq = (worldX - cx) * (worldX - cx) + (worldZ - cz) * (worldZ - cz);
            if (dSq < bestDistSq) {
                bestDistSq = dSq;
                float tx = glm::clamp((cx - minX) / CELL_SIZE, 0.0f, 1.0f);
                float tz = glm::clamp((cz - minZ) / CELL_SIZE, 0.0f, 1.0f);
                bestCeil = evalCellFloor(grid_[nz][nx], tx, tz) + grid_[nz][nx].ceilingOffset;
            }
        }
    }
    return bestCeil;
}

ZoneType WorldGenerator::sampleZone(float worldX, float worldZ) const {
    int gx = static_cast<int>(std::floor(worldX / CELL_SIZE));
    int gz = static_cast<int>(std::floor(worldZ / CELL_SIZE));
    if (!inBounds(gx, gz)) {
        return ZoneType::Empty;
    }
    return grid_[gz][gx].zone;
}

std::string WorldGenerator::getZoneLabel(ZoneType zone) {
    switch (zone) {
        case ZoneType::Empty:       return "OUT OF BOUNDS";
        case ZoneType::FlatUpper:   return "UPPER CORRIDOR";
        case ZoneType::FlatLower:   return "LOWER SECTOR";
        case ZoneType::RampNorth:   return "SERVICE RAMP N";
        case ZoneType::RampSouth:   return "SERVICE RAMP S";
        case ZoneType::RampEast:    return "SERVICE RAMP E";
        case ZoneType::RampWest:    return "SERVICE RAMP W";
        case ZoneType::PillarHall:  return "SUNKEN PILLAR HALL";
        case ZoneType::AnomalyRoom: return "ANOMALY THRESHOLD";
    }
    return "UPPER CORRIDOR";
}

glm::vec3 WorldGenerator::resolveMovement(const glm::vec3& currentEyePos,
                                          const glm::vec3& desiredHorizontalDelta,
                                          float playerRadius,
                                          float eyeHeight) const {
    glm::vec2 posXZ(currentEyePos.x, currentEyePos.z);
    glm::vec2 deltaXZ(desiredHorizontalDelta.x, desiredHorizontalDelta.z);

    float totalDist = glm::length(deltaXZ);
    int steps = std::max(1, static_cast<int>(std::ceil(totalDist / 0.075f)));
    glm::vec2 stepDelta = deltaXZ / static_cast<float>(steps);

    const float r = std::max(0.05f, playerRadius);
    const float rSq = r * r;

    auto resolveBox = [&](const BoxCollider2D& box, bool facesOnly) {
        if (posXZ.x < box.minX - r || posXZ.x > box.maxX + r ||
            posXZ.y < box.minZ - r || posXZ.y > box.maxZ + r) {
            return;
        }
        float cx = glm::clamp(posXZ.x, box.minX, box.maxX);
        float cz = glm::clamp(posXZ.y, box.minZ, box.maxZ);
        float dx = posXZ.x - cx;
        float dz = posXZ.y - cz;

        bool isFace = (std::abs(dx) < 1e-5f) || (std::abs(dz) < 1e-5f);
        if (facesOnly && !isFace) {
            return;
        }

        float distSq = dx * dx + dz * dz;
        if (distSq >= rSq) {
            return;
        }

        if (distSq > 1e-10f) {
            float dist = std::sqrt(distSq);
            float push = (r - dist);
            posXZ.x += (dx / dist) * push;
            posXZ.y += (dz / dist) * push;
        } else {
            // Center is inside AABB: push out along minimum penetration axis
            float penLeft   = (posXZ.x - box.minX) + r;
            float penRight  = (box.maxX - posXZ.x) + r;
            float penTop    = (posXZ.y - box.minZ) + r;
            float penBottom = (box.maxZ - posXZ.y) + r;
            float minPen = std::min(std::min(penLeft, penRight), std::min(penTop, penBottom));
            if (minPen == penLeft)        posXZ.x = box.minX - r;
            else if (minPen == penRight)  posXZ.x = box.maxX + r;
            else if (minPen == penTop)    posXZ.y = box.minZ - r;
            else                          posXZ.y = box.maxZ + r;
        }
    };

    auto resolveGridNeighborhood = [&](bool facesOnly) {
        const int gx = static_cast<int>(std::floor(posXZ.x / CELL_SIZE));
        const int gz = static_cast<int>(std::floor(posXZ.y / CELL_SIZE));
        for (int dz = -1; dz <= 1; ++dz) {
            const int nz = gz + dz;
            const float minZ = static_cast<float>(nz) * CELL_SIZE;
            const float maxZ = minZ + CELL_SIZE;
            for (int dx = -1; dx <= 1; ++dx) {
                const int nx = gx + dx;
                if (!inBounds(nx, nz) || !grid_[nz][nx].walkable) {
                    const float minX = static_cast<float>(nx) * CELL_SIZE;
                    resolveBox(BoxCollider2D{minX, minZ, minX + CELL_SIZE, maxZ}, facesOnly);
                }
            }
        }
    };

    const float worldMaxX = static_cast<float>(GRID_W) * CELL_SIZE;
    const float worldMaxZ = static_cast<float>(GRID_H) * CELL_SIZE;

    for (int s = 0; s < steps; ++s) {
        posXZ += stepDelta;
        posXZ.x = glm::clamp(posXZ.x, r + 0.05f, worldMaxX - r - 0.05f);
        posXZ.y = glm::clamp(posXZ.y, r + 0.05f, worldMaxZ - r - 0.05f);

        // O(1) 3x3 grid-cell + interior-obstacle solver: axial faces before rounded corners (zero seam snagging)
        for (int iter = 0; iter < 2; ++iter) {
            resolveGridNeighborhood(true);
            for (const auto& obs : interiorObstacles_) {
                resolveBox(obs, true);
            }
            resolveGridNeighborhood(false);
            for (const auto& obs : interiorObstacles_) {
                resolveBox(obs, false);
            }
        }
    }

    float floorY = sampleFloorHeight(posXZ.x, posXZ.y);
    float ceilY = sampleCeilingHeight(posXZ.x, posXZ.y);
    float resolvedY = std::min(floorY + eyeHeight, ceilY - 0.25f);
    return glm::vec3(posXZ.x, resolvedY, posXZ.y);
}

void WorldGenerator::buildLayout(uint32_t seed) {
    for (int gz = 0; gz < GRID_H; ++gz) {
        for (int gx = 0; gx < GRID_W; ++gx) {
            grid_[gz][gx] = MapCell{};
        }
    }

    std::mt19937 rng(seed);

    // Randomize global dihedral orientation (8 symmetries) + rich parametric topology
    const bool flipX = (rng() & 1u) != 0u;
    const int rot = static_cast<int>(rng() & 3u);
    const bool perpSecondRamp = (rng() & 1u) != 0u;

    const int northV      = 1 + static_cast<int>(rng() % 2u);  // {1, 2}
    const int mainV       = 5 + static_cast<int>(rng() % 2u);  // {5, 6}
    const int southUpperV = 9 + static_cast<int>(rng() % 2u);  // {9, 10}
    const int rampStartV  = southUpperV + 1;                   // {10, 11} -> 3-cell ramps [rampStartV..rampStartV+2]
    const int lowerTopV   = southUpperV + 4;                   // {13, 14}

    const int uR1  = 4 + static_cast<int>(rng() % 3u);         // {4, 5, 6}
    const int c1   = 6 + static_cast<int>(rng() % 3u);         // {6, 7, 8}
    const int c2   = 11 + static_cast<int>(rng() % 3u);        // {11, 12, 13}
    const int c3   = 17 + static_cast<int>(rng() % 3u);        // {17, 18, 19}
    const int d2   = std::max(uR1 + 3, 9 + static_cast<int>(rng() % 3u)); // {9..11}
    const int d3   = 14 + static_cast<int>(rng() % 2u);        // {14, 15}
    const int uR2  = 17 + static_cast<int>(rng() % 3u);        // {17, 18, 19} (parallel ramp mode)

    const int phU  = 9 + static_cast<int>(rng() % 3u);         // {9, 10, 11} -> 3x3 spans [phU..phU+2]
    const int phV  = 16 + static_cast<int>(rng() % 2u);        // {16, 17}    -> 3x3 spans [phV..phV+2]
    const int midHallV    = phV + 1;                           // {17, 18}
    const int southLowerV = 21 + static_cast<int>(rng() % 2u); // {21, 22}

    const int anomStyle     = static_cast<int>(rng() % 3u);    // 0=NW, 1=SW, 2=NE
    const int upperMidLoop  = static_cast<int>(rng() % 3u);    // 0=none, 1=left bay, 2=right bay
    const bool westUpperLoop = (rng() & 1u) != 0u;
    const bool eastNorthHook = (rng() & 1u) != 0u;
    const bool southMidLoop  = (rng() & 1u) != 0u;
    const bool eastUpperLoop = (rng() & 1u) != 0u;
    const int lowerWestStyle = static_cast<int>(rng() % 3u);   // 0=spur, 1=west loop, 2=gallery T
    const bool lowerNorthBypass = (rng() & 1u) != 0u;
    const bool lowerSouthEastLoop = (rng() % 3u) != 0u;

    ZoneType canon[GRID_H][GRID_W]{};
    auto setCanon = [&](int u, int v, ZoneType z) {
        if (u >= 1 && u < GRID_W - 1 && v >= 1 && v < GRID_H - 1) {
            canon[v][u] = z;
        }
    };
    auto carveSpanU = [&](int u0, int u1, int v, ZoneType z) {
        int a = std::min(u0, u1);
        int b = std::max(u0, u1);
        for (int u = a; u <= b; ++u) {
            setCanon(u, v, z);
        }
    };
    auto carveSpanV = [&](int u, int v0, int v1, ZoneType z) {
        int a = std::min(v0, v1);
        int b = std::max(v0, v1);
        for (int v = a; v <= b; ++v) {
            setCanon(u, v, z);
        }
    };

    // -------------------------------------------------------------------------
    // 1. Upper Sector (y = 0.0m, strictly confined to v <= southUpperV, plus u >= 20 if perpSecondRamp)
    // -------------------------------------------------------------------------
    // Main 64m vista corridor along v = mainV
    carveSpanU(2, 21, mainV, ZoneType::FlatUpper);

    // North corridor (amber-lit wing) along v = northV + 3 vertical connectors
    carveSpanU(c1, c3, northV, ZoneType::FlatUpper);
    carveSpanV(c1, northV, mainV, ZoneType::FlatUpper);
    carveSpanV(c2, northV, mainV, ZoneType::FlatUpper);
    carveSpanV(c3, northV, mainV, ZoneType::FlatUpper);

    // Optional intermediate upper sub-loop when mainV - northV >= 4 (keeps >=1 solid wall row between parallel runs)
    if (mainV - northV >= 4 && upperMidLoop != 0) {
        const int midUpperV = (northV + mainV) / 2;
        if (upperMidLoop == 1 && c2 - c1 >= 3) {
            carveSpanU(c1, c2, midUpperV, ZoneType::FlatUpper);
        } else if (c3 - c2 >= 3) {
            carveSpanU(c2, c3, midUpperV, ZoneType::FlatUpper);
        }
    }

    // West upper alcoves / sub-loops (respecting AnomalyRoom isolation)
    if (anomStyle != 0) {
        if (westUpperLoop) {
            carveSpanV(3, northV, mainV, ZoneType::FlatUpper);
            carveSpanU(3, c1, northV, ZoneType::FlatUpper);
        } else {
            carveSpanV(4, mainV - 2, mainV, ZoneType::FlatUpper);
            setCanon(3, mainV - 2, ZoneType::FlatUpper);
        }
    } else {
        // AnomalyRoom occupies u = 2 going North; place isolated spur or loop at u = 4 (4 <= c1 - 2)
        if (westUpperLoop) {
            carveSpanV(4, northV, mainV, ZoneType::FlatUpper);
            carveSpanU(4, c1, northV, ZoneType::FlatUpper);
        } else {
            carveSpanV(4, mainV - 2, mainV, ZoneType::FlatUpper);
        }
    }

    // East upper North hook / loop (when AnomalyRoom is not at NE)
    if (anomStyle != 2) {
        if (eastNorthHook) {
            carveSpanV(21, northV, mainV, ZoneType::FlatUpper);
            carveSpanU(c3, 21, northV, ZoneType::FlatUpper);
        } else {
            carveSpanV(21, mainV - 2, mainV, ZoneType::FlatUpper);
        }
    }

    // South-West optional spur / loop when AnomalyRoom is not at SW
    if (anomStyle != 1 && (rng() & 1u) != 0u) {
        carveSpanV(2, mainV, southUpperV, ZoneType::FlatUpper);
        carveSpanU(2, uR1, southUpperV, ZoneType::FlatUpper);
    }

    // South Upper Rim along v = southUpperV & cross-connectors
    carveSpanV(uR1, mainV, southUpperV, ZoneType::FlatUpper);
    carveSpanV(d2, mainV, southUpperV, ZoneType::FlatUpper);

    if (!perpSecondRamp) {
        if (southMidLoop) {
            carveSpanV(d3, mainV, southUpperV, ZoneType::FlatUpper);
        } else {
            carveSpanV(d3, mainV, mainV + 2, ZoneType::FlatUpper);
            if (d3 + 1 <= uR2 - 2) {
                setCanon(d3 + 1, mainV + 2, ZoneType::FlatUpper);
            }
        }

        carveSpanV(uR2, mainV, southUpperV, ZoneType::FlatUpper);
        carveSpanU(uR1, uR2, southUpperV, ZoneType::FlatUpper);

        if (eastUpperLoop && 21 - uR2 >= 2) {
            carveSpanV(21, mainV, southUpperV, ZoneType::FlatUpper);
            carveSpanU(uR2, 21, southUpperV, ZoneType::FlatUpper);
        } else {
            carveSpanV(21, mainV, mainV + 2, ZoneType::FlatUpper);
        }
    } else {
        carveSpanV(d3, mainV, southUpperV, ZoneType::FlatUpper);
        if (southMidLoop && 18 - d3 >= 3) {
            carveSpanV(18, mainV, southUpperV, ZoneType::FlatUpper);
        }
        carveSpanU(uR1, 21, southUpperV, ZoneType::FlatUpper);
        // Upper East gallery descending along u = 21 down to midHallV to feed perpendicular Ramp 2
        carveSpanV(21, southUpperV, midHallV, ZoneType::FlatUpper);
        setCanon(20, midHallV, ZoneType::FlatUpper);
    }

    // Stamp dedicated degree-1 AnomalyRoom dead-end branch with >=3 straight approach cells
    glm::ivec2 canonAnom{2, mainV - 3};
    glm::ivec2 canonAnomApproach{2, mainV - 2};
    if (anomStyle == 0) {
        canonAnom = {2, mainV - 3};
        canonAnomApproach = {2, mainV - 2};
        carveSpanV(2, canonAnomApproach.y, mainV, ZoneType::FlatUpper);
    } else if (anomStyle == 1) {
        canonAnom = {2, mainV + 3};
        canonAnomApproach = {2, mainV + 2};
        carveSpanV(2, mainV, canonAnomApproach.y, ZoneType::FlatUpper);
    } else {
        canonAnom = {21, mainV - 3};
        canonAnomApproach = {21, mainV - 2};
        carveSpanV(21, canonAnomApproach.y, mainV, ZoneType::FlatUpper);
    }
    // Enforce strict degree-1 isolation around canonAnom
    const std::array<glm::ivec2, 4> cardDirs{{
        glm::ivec2(0, -1), glm::ivec2(0, 1), glm::ivec2(-1, 0), glm::ivec2(1, 0)}};
    for (const auto& nd : cardDirs) {
        glm::ivec2 nb = canonAnom + nd;
        if (nb != canonAnomApproach && nb.x >= 0 && nb.x < GRID_W && nb.y >= 0 && nb.y < GRID_H) {
            canon[nb.y][nb.x] = ZoneType::Empty;
        }
    }
    setCanon(canonAnom.x, canonAnom.y, ZoneType::AnomalyRoom);

    // -------------------------------------------------------------------------
    // 2. Lower Sunken Sector (y = -1.80m, strictly confined to v >= lowerTopV, u <= 16 if perpSecondRamp)
    // -------------------------------------------------------------------------
    for (int dv = 0; dv < 3; ++dv) {
        for (int du = 0; du < 3; ++du) {
            setCanon(phU + du, phV + dv, ZoneType::PillarHall);
        }
    }

    // Ramp 1 sunken corridor along u = uR1 + West portal into Pillar Hall
    carveSpanV(uR1, lowerTopV, southLowerV, ZoneType::FlatLower);
    carveSpanU(uR1, phU - 1, midHallV, ZoneType::FlatLower);

    // Sunken South loop entering South center portal of Pillar Hall
    carveSpanU(uR1, phU + 1, southLowerV, ZoneType::FlatLower);
    carveSpanV(phU + 1, phV + 3, southLowerV, ZoneType::FlatLower);

    // Randomized West sunken maintenance wing / sub-loop (u = 2 <= uR1 - 2)
    if (lowerWestStyle == 1) {
        carveSpanV(2, lowerTopV + 1, southLowerV, ZoneType::FlatLower);
        carveSpanU(2, uR1, lowerTopV + 1, ZoneType::FlatLower);
        carveSpanU(2, uR1, southLowerV, ZoneType::FlatLower);
    } else if (lowerWestStyle == 2) {
        carveSpanU(2, uR1, midHallV, ZoneType::FlatLower);
        carveSpanV(2, lowerTopV + 1, southLowerV - 1, ZoneType::FlatLower);
    } else {
        carveSpanU(2, uR1, southLowerV, ZoneType::FlatLower);
        carveSpanV(2, midHallV, southLowerV, ZoneType::FlatLower);
    }

    // Optional North sunken portal bypass around Pillar Hall (phV - lowerTopV >= 2 always)
    if (lowerNorthBypass) {
        carveSpanV(phU + 1, lowerTopV, phV - 1, ZoneType::FlatLower);
        carveSpanU(uR1, phU + 1, lowerTopV, ZoneType::FlatLower);
    }

    // East portal from Pillar Hall to Ramp 2 exit + optional South-East sunken wing
    if (!perpSecondRamp) {
        carveSpanU(phU + 3, uR2, midHallV, ZoneType::FlatLower);
        carveSpanV(uR2, lowerTopV, midHallV, ZoneType::FlatLower);
        if (lowerSouthEastLoop) {
            carveSpanV(uR2, midHallV, southLowerV, ZoneType::FlatLower);
            carveSpanU(phU + 1, uR2, southLowerV, ZoneType::FlatLower);
            if (21 - uR2 >= 2 && (rng() & 1u) != 0u) {
                carveSpanU(uR2, 21, southLowerV, ZoneType::FlatLower);
                carveSpanV(21, midHallV, southLowerV, ZoneType::FlatLower);
            }
        }
    } else {
        carveSpanU(phU + 3, 16, midHallV, ZoneType::FlatLower);
        if (lowerSouthEastLoop) {
            carveSpanV(15, midHallV, southLowerV, ZoneType::FlatLower);
            carveSpanU(phU + 1, 15, southLowerV, ZoneType::FlatLower);
        }
    }

    // Canonical-to-world bijection
    auto mapUV = [flipX, rot](int u, int v) -> glm::ivec2 {
        int x = flipX ? (GRID_W - 1 - u) : u;
        int z = v;
        switch (rot & 3) {
            case 0: return {x, z};
            case 1: return {GRID_W - 1 - z, x};
            case 2: return {GRID_W - 1 - x, GRID_H - 1 - z};
            case 3: return {z, GRID_H - 1 - x};
        }
        return {x, z};
    };

    // Populate flat & special zones in world grid_
    for (int v = 0; v < GRID_H; ++v) {
        for (int u = 0; u < GRID_W; ++u) {
            ZoneType z = canon[v][u];
            if (z == ZoneType::Empty) {
                continue;
            }
            glm::ivec2 w = mapUV(u, v);
            MapCell& cell = grid_[w.y][w.x];
            cell.walkable = true;
            cell.zone = z;
            float floorY = (z == ZoneType::FlatLower || z == ZoneType::PillarHall)
                               ? kLowerFloorY
                               : kUpperFloorY;
            cell.hNW = floorY;
            cell.hNE = floorY;
            cell.hSW = floorY;
            cell.hSE = floorY;
            cell.ceilingOffset = (z == ZoneType::PillarHall)
                                     ? kHallCeilingOffset
                                     : kStandardCeilingOffset;
        }
    }

    // Helper to stamp a 3-cell straight ramp from canonical high->low cells with exact C^0 heights
    auto applyThreeCellRamp = [&](const std::array<glm::ivec2, 3>& canonCells) {
        std::array<glm::ivec2, 3> wc{
            mapUV(canonCells[0].x, canonCells[0].y),
            mapUV(canonCells[1].x, canonCells[1].y),
            mapUV(canonCells[2].x, canonCells[2].y)};
        glm::ivec2 step = wc[1] - wc[0];

        for (int k = 0; k < 3; ++k) {
            float hHigh = -0.60f * static_cast<float>(k);
            float hLow  = -0.60f * static_cast<float>(k + 1);
            MapCell& cell = grid_[wc[k].y][wc[k].x];
            cell.walkable = true;
            cell.ceilingOffset = kStandardCeilingOffset;

            if (step == glm::ivec2(0, 1)) {
                cell.zone = ZoneType::RampSouth;
                cell.hNW = hHigh; cell.hNE = hHigh;
                cell.hSW = hLow;  cell.hSE = hLow;
            } else if (step == glm::ivec2(0, -1)) {
                cell.zone = ZoneType::RampNorth;
                cell.hSW = hHigh; cell.hSE = hHigh;
                cell.hNW = hLow;  cell.hNE = hLow;
            } else if (step == glm::ivec2(1, 0)) {
                cell.zone = ZoneType::RampEast;
                cell.hNW = hHigh; cell.hSW = hHigh;
                cell.hNE = hLow;  cell.hSE = hLow;
            } else {
                cell.zone = ZoneType::RampWest;
                cell.hNE = hHigh; cell.hSE = hHigh;
                cell.hNW = hLow;  cell.hSW = hLow;
            }
        }
    };

    // Stamp Ramp 1 & Ramp 2 (lateral cells in rampStartV..rampStartV+2 / u=17..19 are strictly non-walkable)
    applyThreeCellRamp({
        glm::ivec2(uR1, rampStartV),
        glm::ivec2(uR1, rampStartV + 1),
        glm::ivec2(uR1, rampStartV + 2)});
    if (!perpSecondRamp) {
        applyThreeCellRamp({
            glm::ivec2(uR2, rampStartV),
            glm::ivec2(uR2, rampStartV + 1),
            glm::ivec2(uR2, rampStartV + 2)});
    } else {
        applyThreeCellRamp({
            glm::ivec2(19, midHallV),
            glm::ivec2(18, midHallV),
            glm::ivec2(17, midHallV)});
    }

    // Set spawn at (c2, mainV) facing along the main vista corridor where multiple junctions branch
    glm::ivec2 spawnCell = mapUV(c2, mainV);
    glm::ivec2 lookCell  = mapUV(c2 - 1, mainV);
    spawnXZ_ = glm::vec2(
        (static_cast<float>(spawnCell.x) + 0.5f) * CELL_SIZE,
        (static_cast<float>(spawnCell.y) + 0.5f) * CELL_SIZE);
    glm::vec2 spawnLookDir = glm::vec2(lookCell - spawnCell);
    spawnYaw_ = glm::degrees(std::atan2(spawnLookDir.y, spawnLookDir.x));

    // Verify 100% BFS reachability from spawnCell and compute accurate architectural stats
    bool visited[GRID_H][GRID_W]{};
    std::queue<glm::ivec2> q;
    q.push(spawnCell);
    visited[spawnCell.y][spawnCell.x] = true;
    int reachableCount = 0;

    const std::array<glm::ivec2, 4> dirs{{{0, -1}, {0, 1}, {-1, 0}, {1, 0}}};
    while (!q.empty()) {
        glm::ivec2 cur = q.front();
        q.pop();
        ++reachableCount;
        for (const auto& d : dirs) {
            int nx = cur.x + d.x;
            int nz = cur.y + d.y;
            if (inBounds(nx, nz) && grid_[nz][nx].walkable && !visited[nz][nx]) {
                visited[nz][nx] = true;
                q.push({nx, nz});
            }
        }
    }

    // Any unreached cell (never happens by construction, defensive safeguard) is cleared
    for (int gz = 0; gz < GRID_H; ++gz) {
        for (int gx = 0; gx < GRID_W; ++gx) {
            if (grid_[gz][gx].walkable && !visited[gz][gx]) {
                grid_[gz][gx] = MapCell{};
            }
        }
    }
    (void)reachableCount;

    // Compute stats_: corridorCount, cornerCount, branchCount, rampCount
    int corners = 0;
    int branches = 0;
    for (int gz = 1; gz < GRID_H - 1; ++gz) {
        for (int gx = 1; gx < GRID_W - 1; ++gx) {
            const MapCell& c = grid_[gz][gx];
            if (!c.walkable || c.zone == ZoneType::PillarHall) {
                continue;
            }
            bool n = grid_[gz - 1][gx].walkable;
            bool s = grid_[gz + 1][gx].walkable;
            bool w = grid_[gz][gx - 1].walkable;
            bool e = grid_[gz][gx + 1].walkable;
            int deg = (n ? 1 : 0) + (s ? 1 : 0) + (w ? 1 : 0) + (e ? 1 : 0);
            if (deg >= 3) {
                ++branches;
            } else if (deg == 2 && !((n && s) || (w && e))) {
                ++corners;
            }
        }
    }

    int corridors = 0;
    for (int gz = 1; gz < GRID_H - 1; ++gz) {
        int len = 0;
        for (int gx = 1; gx < GRID_W - 1; ++gx) {
            if (grid_[gz][gx].walkable && grid_[gz][gx].zone != ZoneType::PillarHall) {
                ++len;
            } else {
                if (len >= 2) ++corridors;
                len = 0;
            }
        }
        if (len >= 2) ++corridors;
    }
    for (int gx = 1; gx < GRID_W - 1; ++gx) {
        int len = 0;
        for (int gz = 1; gz < GRID_H - 1; ++gz) {
            if (grid_[gz][gx].walkable && grid_[gz][gx].zone != ZoneType::PillarHall) {
                ++len;
            } else {
                if (len >= 2) ++corridors;
                len = 0;
            }
        }
        if (len >= 2) ++corridors;
    }

    stats_.corridorCount = corridors;
    stats_.cornerCount = corners;
    stats_.branchCount = branches;
    stats_.rampCount = static_cast<int>(findRamps(grid_).size());
}

void WorldGenerator::buildColliders() {
    wallColliders_.clear();
    const float maxW = static_cast<float>(GRID_W) * CELL_SIZE;
    const float maxH = static_cast<float>(GRID_H) * CELL_SIZE;

    // Outer world boundary walls
    wallColliders_.push_back(BoxCollider2D{-4.0f, -4.0f, maxW + 4.0f, 0.0f});
    wallColliders_.push_back(BoxCollider2D{-4.0f, maxH, maxW + 4.0f, maxH + 4.0f});
    wallColliders_.push_back(BoxCollider2D{-4.0f, 0.0f, 0.0f, maxH});
    wallColliders_.push_back(BoxCollider2D{maxW, 0.0f, maxW + 4.0f, maxH});

    // Merge contiguous horizontal runs of non-walkable cells into tight AABBs
    for (int gz = 0; gz < GRID_H; ++gz) {
        int gx = 0;
        while (gx < GRID_W) {
            if (!grid_[gz][gx].walkable) {
                int startX = gx;
                while (gx < GRID_W && !grid_[gz][gx].walkable) {
                    ++gx;
                }
                wallColliders_.push_back(BoxCollider2D{
                    static_cast<float>(startX) * CELL_SIZE,
                    static_cast<float>(gz) * CELL_SIZE,
                    static_cast<float>(gx) * CELL_SIZE,
                    static_cast<float>(gz + 1) * CELL_SIZE});
            } else {
                ++gx;
            }
        }
    }
}

void WorldGenerator::buildGeometryAndLights(uint32_t seed,
                                            std::vector<SceneVertex>& vertices,
                                            std::vector<uint32_t>& indices) {
    MeshBuilder mb{vertices, indices};
    std::mt19937 rng(seed ^ 0x9E3779B9u);
    std::uniform_real_distribution<float> phaseDist(0.0f, kTwoPi);

    const std::vector<RampInfo> ramps = findRamps(grid_);
    const PillarHallInfo hall = findPillarHall(grid_);
    const AnomalyDoorInfo anom = findAnomalyRoom(grid_);

    // -------------------------------------------------------------------------
    // Step 1: Pre-register interior obstacle colliders so floor & ceiling AO
    // automatically bake soft contact shadows around all pillars and door frame
    // -------------------------------------------------------------------------
    std::vector<glm::vec2> pillarCenters;
    if (hall.valid) {
        const float offset = 1.70f;
        pillarCenters = {
            hall.centerXZ + glm::vec2(-offset, -offset),
            hall.centerXZ + glm::vec2( offset, -offset),
            hall.centerXZ + glm::vec2(-offset,  offset),
            hall.centerXZ + glm::vec2( offset,  offset)};
        for (const auto& pc : pillarCenters) {
            interiorObstacles_.push_back(BoxCollider2D{
                pc.x - 0.31f, pc.y - 0.31f, pc.x + 0.31f, pc.y + 0.31f});
        }
    }

    if (anom.valid) {
        glm::vec3 c = anom.wallCenter + anom.inwardN * 0.16f;
        glm::vec3 ext = glm::abs(anom.rightT) * 0.68f + glm::abs(anom.inwardN) * 0.18f;
        interiorObstacles_.push_back(BoxCollider2D{
            c.x - ext.x, c.z - ext.z, c.x + ext.x, c.z + ext.z});
    }

    // -------------------------------------------------------------------------
    // Step 2: Subdivided Watertight Floors, Ceilings, Walls, Bulkheads & Trims
    // -------------------------------------------------------------------------
    const std::array<float, 5> kSubdiv{0.0f, 0.14f, 0.50f, 0.86f, 1.0f};

    for (int gz = 1; gz < GRID_H - 1; ++gz) {
        for (int gx = 1; gx < GRID_W - 1; ++gx) {
            const MapCell& cell = grid_[gz][gx];
            if (!cell.walkable) {
                continue;
            }

            const float x0 = static_cast<float>(gx) * CELL_SIZE;
            const float z0 = static_cast<float>(gz) * CELL_SIZE;

            // Compute exact surface normal for floor & ceiling (handles both flat and sloped ramp cells)
            glm::vec3 edgeX(CELL_SIZE, cell.hNE - cell.hNW, 0.0f);
            glm::vec3 edgeZ(0.0f, cell.hSW - cell.hNW, CELL_SIZE);
            glm::vec3 floorNormal = safeNormalize(glm::cross(edgeZ, edgeX), glm::vec3(0.0f, 1.0f, 0.0f));
            if (floorNormal.y < 0.0f) {
                floorNormal = -floorNormal;
            }
            glm::vec3 ceilNormal = -floorNormal;

            float floorAOGrid[5][5]{};
            float ceilAOGrid[5][5]{};
            glm::vec3 floorPosGrid[5][5]{};
            glm::vec3 ceilPosGrid[5][5]{};

            for (int iz = 0; iz < 5; ++iz) {
                for (int ix = 0; ix < 5; ++ix) {
                    float tx = kSubdiv[ix];
                    float tz = kSubdiv[iz];
                    float wx = x0 + tx * CELL_SIZE;
                    float wz = z0 + tz * CELL_SIZE;
                    float fy = evalCellFloor(cell, tx, tz);
                    float cy = fy + cell.ceilingOffset;

                    floorPosGrid[iz][ix] = glm::vec3(wx, fy, wz);
                    ceilPosGrid[iz][ix]  = glm::vec3(wx, cy, wz);
                    floorAOGrid[iz][ix]  = computeSurfaceAO(wx, wz, 0.42f, 0.45f, grid_, interiorObstacles_);
                    ceilAOGrid[iz][ix]   = computeSurfaceAO(wx, wz, 0.50f, 0.55f, grid_, interiorObstacles_);
                }
            }

            for (int iz = 0; iz < 4; ++iz) {
                for (int ix = 0; ix < 4; ++ix) {
                    // Floor sub-quad (MAT_CARPET)
                    const glm::vec3& fp00 = floorPosGrid[iz][ix];
                    const glm::vec3& fp10 = floorPosGrid[iz][ix + 1];
                    const glm::vec3& fp11 = floorPosGrid[iz + 1][ix + 1];
                    const glm::vec3& fp01 = floorPosGrid[iz + 1][ix];
                    mb.addQuad(fp00, fp01, fp11, fp10,
                               floorNormal,
                               glm::vec3(1.0f, 0.0f, 0.0f),
                               glm::vec2(fp00.x, fp00.z),
                               glm::vec2(fp01.x, fp01.z),
                               glm::vec2(fp11.x, fp11.z),
                               glm::vec2(fp10.x, fp10.z),
                               MAT_CARPET,
                               floorAOGrid[iz][ix],
                               floorAOGrid[iz + 1][ix],
                               floorAOGrid[iz + 1][ix + 1],
                               floorAOGrid[iz][ix + 1]);

                    // Ceiling sub-quad (MAT_CEILING_TILE)
                    const glm::vec3& cp00 = ceilPosGrid[iz][ix];
                    const glm::vec3& cp10 = ceilPosGrid[iz][ix + 1];
                    const glm::vec3& cp11 = ceilPosGrid[iz + 1][ix + 1];
                    const glm::vec3& cp01 = ceilPosGrid[iz + 1][ix];
                    mb.addQuad(cp00, cp10, cp11, cp01,
                               ceilNormal,
                               glm::vec3(1.0f, 0.0f, 0.0f),
                               glm::vec2(cp00.x, cp00.z),
                               glm::vec2(cp10.x, cp10.z),
                               glm::vec2(cp11.x, cp11.z),
                               glm::vec2(cp01.x, cp01.z),
                               MAT_CEILING_TILE,
                               ceilAOGrid[iz][ix],
                               ceilAOGrid[iz][ix + 1],
                               ceilAOGrid[iz + 1][ix + 1],
                               ceilAOGrid[iz + 1][ix]);
                }
            }

            // Helper to emit perimeter wall, mitered 3D baseboard, and mitered 3D crown molding
            auto emitPerimeterWall = [&](const glm::vec3& baseA,
                                         const glm::vec3& baseB,
                                         float hA,
                                         float hB,
                                         const glm::vec3& inwardN,
                                         float uMetricStart,
                                         int miterStartMode, // 0=collinear, +1=concave, -1=convex
                                         int miterEndMode,
                                         bool miterCrownStart,
                                         bool miterCrownEnd) {
                glm::vec3 wallTan = safeNormalize(baseB - baseA, glm::vec3(1.0f, 0.0f, 0.0f));
                const float ceilOff = cell.ceilingOffset;

                // Subdivided wall surface (MAT_WALLPAPER) with exact height-above-local-floor in extra.z
                glm::vec3 wp[5][5]{};
                glm::vec2 wuv[5][5]{};
                float wao[5][5]{};
                float wez[5][5]{};

                for (int iv = 0; iv < 5; ++iv) {
                    float tv = kSubdiv[iv];
                    for (int iu = 0; iu < 5; ++iu) {
                        float tu = kSubdiv[iu];
                        glm::vec3 baseXZ = glm::mix(baseA, baseB, tu);
                        float localFloor = glm::mix(hA, hB, tu);
                        float hAbove = tv * ceilOff;
                        float wy = localFloor + hAbove;

                        wp[iv][iu] = glm::vec3(baseXZ.x, wy, baseXZ.z);
                        wuv[iv][iu] = glm::vec2(uMetricStart + tu * CELL_SIZE, wy);
                        wez[iv][iu] = hAbove;

                        float aoFloor = glm::mix(0.45f, 1.0f, smoothstep01(0.0f, 0.48f, hAbove));
                        float aoCeil  = glm::mix(0.55f, 1.0f, smoothstep01(0.0f, 0.44f, ceilOff - hAbove));
                        float aoVert  = 1.0f;
                        if (miterStartMode == 1) {
                            aoVert = std::min(aoVert, glm::mix(0.56f, 1.0f, smoothstep01(0.0f, 0.16f, tu)));
                        }
                        if (miterEndMode == 1) {
                            aoVert = std::min(aoVert, glm::mix(0.56f, 1.0f, smoothstep01(0.0f, 0.16f, 1.0f - tu)));
                        }
                        wao[iv][iu] = glm::clamp(aoFloor * aoCeil * aoVert, 0.42f, 1.0f);
                    }
                }

                for (int iv = 0; iv < 4; ++iv) {
                    for (int iu = 0; iu < 4; ++iu) {
                        mb.addQuad(wp[iv][iu],
                                   wp[iv][iu + 1],
                                   wp[iv + 1][iu + 1],
                                   wp[iv + 1][iu],
                                   inwardN,
                                   wallTan,
                                   wuv[iv][iu],
                                   wuv[iv][iu + 1],
                                   wuv[iv + 1][iu + 1],
                                   wuv[iv + 1][iu],
                                   MAT_WALLPAPER,
                                   wao[iv][iu],
                                   wao[iv][iu + 1],
                                   wao[iv + 1][iu + 1],
                                   wao[iv + 1][iu],
                                   wez[iv][iu],
                                   wez[iv][iu + 1],
                                   wez[iv + 1][iu + 1],
                                   wez[iv + 1][iu]);
                    }
                }

                // 3D Baseboard / Skirting (0.13m high, 0.028m thick, 45-degree mitered corners)
                const float bbH = 0.13f;
                const float bbT = 0.028f;
                glm::vec3 bbBackBotA(baseA.x, hA, baseA.z);
                glm::vec3 bbBackBotB(baseB.x, hB, baseB.z);
                glm::vec3 bbBackTopA(baseA.x, hA + bbH, baseA.z);
                glm::vec3 bbBackTopB(baseB.x, hB + bbH, baseB.z);

                glm::vec3 frontShiftA = inwardN * bbT + wallTan * (static_cast<float>(miterStartMode) * bbT);
                glm::vec3 frontShiftB = inwardN * bbT - wallTan * (static_cast<float>(miterEndMode) * bbT);
                glm::vec3 bbFrontBotA = bbBackBotA + frontShiftA;
                glm::vec3 bbFrontBotB = bbBackBotB + frontShiftB;
                glm::vec3 bbFrontTopA = bbBackTopA + frontShiftA;
                glm::vec3 bbFrontTopB = bbBackTopB + frontShiftB;

                mb.addMetricQuad(bbFrontBotA, bbFrontBotB, bbFrontTopB, bbFrontTopA,
                                 inwardN, MAT_BASEBOARD, 0.45f, 0.72f);
                mb.addMetricQuad(bbFrontTopA, bbFrontTopB, bbBackTopB, bbBackTopA,
                                 floorNormal, MAT_BASEBOARD, 0.74f, 0.62f);

                // 3D Upper Crown Molding Strip (0.065m high, 0.022m thick)
                const float cmH = 0.065f;
                const float cmT = 0.022f;
                int cmMiterA = miterCrownStart ? miterStartMode : 0;
                int cmMiterB = miterCrownEnd ? miterEndMode : 0;

                glm::vec3 cmBackTopA(baseA.x, hA + ceilOff, baseA.z);
                glm::vec3 cmBackTopB(baseB.x, hB + ceilOff, baseB.z);
                glm::vec3 cmBackBotA(baseA.x, hA + ceilOff - cmH, baseA.z);
                glm::vec3 cmBackBotB(baseB.x, hB + ceilOff - cmH, baseB.z);

                glm::vec3 cmShiftA = inwardN * cmT + wallTan * (static_cast<float>(cmMiterA) * cmT);
                glm::vec3 cmShiftB = inwardN * cmT - wallTan * (static_cast<float>(cmMiterB) * cmT);
                glm::vec3 cmFrontTopA = cmBackTopA + cmShiftA;
                glm::vec3 cmFrontTopB = cmBackTopB + cmShiftB;
                glm::vec3 cmFrontBotA = cmBackBotA + cmShiftA;
                glm::vec3 cmFrontBotB = cmBackBotB + cmShiftB;

                mb.addMetricQuad(cmFrontBotA, cmFrontBotB, cmFrontTopB, cmFrontTopA,
                                 inwardN, MAT_BASEBOARD, 0.72f, 0.56f);
                mb.addMetricQuad(cmBackBotA, cmBackBotB, cmFrontBotB, cmFrontBotA,
                                 ceilNormal, MAT_BASEBOARD, 0.62f, 0.74f);
                if (cmMiterA == 0 && miterStartMode == -1) {
                    mb.addMetricQuad(cmBackBotA, cmFrontBotA, cmFrontTopA, cmBackTopA,
                                     -wallTan, MAT_BASEBOARD, 0.65f, 0.58f);
                }
                if (cmMiterB == 0 && miterEndMode == -1) {
                    mb.addMetricQuad(cmFrontBotB, cmBackBotB, cmBackTopB, cmFrontTopB,
                                     wallTan, MAT_BASEBOARD, 0.65f, 0.58f);
                }
            };

            // Determine miter modes cleanly for any cardinal wall edge
            auto classifyCorner = [&](int adjGx, int adjGz,
                                      int sideGx, int sideGz,
                                      int diagGx, int diagGz,
                                      bool& sameCrownOut) -> int {
                sameCrownOut = true;
                // Concave corner inside current cell: perpendicular neighbor of (gx, gz) is non-walkable
                if (!grid_[sideGz][sideGx].walkable) {
                    return 1;
                }
                // Collinear wall continues across side cell: side cell is walkable, diag cell is non-walkable
                if (!grid_[diagGz][diagGx].walkable) {
                    return 0;
                }
                // Convex corner wrapping around solid block (adjGx, adjGz) into walkable diag cell
                sameCrownOut = (std::abs(grid_[diagGz][diagGx].ceilingOffset - cell.ceilingOffset) < 0.01f);
                return -1;
            };

            const float x1 = x0 + CELL_SIZE;
            const float z1 = z0 + CELL_SIZE;

            // North edge (z = z0, inwardN = +Z, baseA = NW -> baseB = NE)
            if (!grid_[gz - 1][gx].walkable) {
                bool crA = true, crB = true;
                int mA = classifyCorner(gx, gz - 1, gx - 1, gz, gx - 1, gz - 1, crA);
                int mB = classifyCorner(gx, gz - 1, gx + 1, gz, gx + 1, gz - 1, crB);
                emitPerimeterWall(glm::vec3(x0, 0.0f, z0), glm::vec3(x1, 0.0f, z0),
                                  cell.hNW, cell.hNE, glm::vec3(0.0f, 0.0f, 1.0f),
                                  x0, mA, mB, crA, crB);
            }
            // South edge (z = z1, inwardN = -Z, baseA = SE -> baseB = SW)
            if (!grid_[gz + 1][gx].walkable) {
                bool crA = true, crB = true;
                int mA = classifyCorner(gx, gz + 1, gx + 1, gz, gx + 1, gz + 1, crA);
                int mB = classifyCorner(gx, gz + 1, gx - 1, gz, gx - 1, gz + 1, crB);
                emitPerimeterWall(glm::vec3(x1, 0.0f, z1), glm::vec3(x0, 0.0f, z1),
                                  cell.hSE, cell.hSW, glm::vec3(0.0f, 0.0f, -1.0f),
                                  -x1, mA, mB, crA, crB);
            }
            // West edge (x = x0, inwardN = +X, baseA = SW -> baseB = NW)
            if (!grid_[gz][gx - 1].walkable) {
                bool crA = true, crB = true;
                int mA = classifyCorner(gx - 1, gz, gx, gz + 1, gx - 1, gz + 1, crA);
                int mB = classifyCorner(gx - 1, gz, gx, gz - 1, gx - 1, gz - 1, crB);
                emitPerimeterWall(glm::vec3(x0, 0.0f, z1), glm::vec3(x0, 0.0f, z0),
                                  cell.hSW, cell.hNW, glm::vec3(1.0f, 0.0f, 0.0f),
                                  -z1, mA, mB, crA, crB);
            }
            // East edge (x = x1, inwardN = -X, baseA = NE -> baseB = SE)
            if (!grid_[gz][gx + 1].walkable) {
                bool crA = true, crB = true;
                int mA = classifyCorner(gx + 1, gz, gx, gz - 1, gx + 1, gz - 1, crA);
                int mB = classifyCorner(gx + 1, gz, gx, gz + 1, gx + 1, gz + 1, crB);
                emitPerimeterWall(glm::vec3(x1, 0.0f, z0), glm::vec3(x1, 0.0f, z1),
                                  cell.hNE, cell.hSE, glm::vec3(-1.0f, 0.0f, 0.0f),
                                  z0, mA, mB, crA, crB);
            }

            // Ceiling Step Bulkheads (Transom Walls) where this cell has a higher ceiling than an adjacent walkable cell
            auto emitCeilingBulkhead = [&](int nGx, int nGz,
                                           const glm::vec3& baseA,
                                           const glm::vec3& baseB,
                                           float hA,
                                           float hB,
                                           const glm::vec3& inwardN,
                                           float uMetricStart) {
                const MapCell& nb = grid_[nGz][nGx];
                if (!nb.walkable || cell.ceilingOffset <= nb.ceilingOffset + 0.01f) {
                    return;
                }
                glm::vec3 wallTan = safeNormalize(baseB - baseA, glm::vec3(1.0f, 0.0f, 0.0f));
                float lowOff = nb.ceilingOffset;
                float highOff = cell.ceilingOffset;

                for (int iu = 0; iu < 4; ++iu) {
                    float tu0 = kSubdiv[iu];
                    float tu1 = kSubdiv[iu + 1];
                    glm::vec3 xz0 = glm::mix(baseA, baseB, tu0);
                    glm::vec3 xz1 = glm::mix(baseA, baseB, tu1);
                    float f0 = glm::mix(hA, hB, tu0);
                    float f1 = glm::mix(hA, hB, tu1);

                    glm::vec3 p0(xz0.x, f0 + lowOff, xz0.z);
                    glm::vec3 p1(xz1.x, f1 + lowOff, xz1.z);
                    glm::vec3 p2(xz1.x, f1 + highOff, xz1.z);
                    glm::vec3 p3(xz0.x, f0 + highOff, xz0.z);

                    mb.addQuad(p0, p1, p2, p3,
                               inwardN, wallTan,
                               glm::vec2(uMetricStart + tu0 * CELL_SIZE, p0.y),
                               glm::vec2(uMetricStart + tu1 * CELL_SIZE, p1.y),
                               glm::vec2(uMetricStart + tu1 * CELL_SIZE, p2.y),
                               glm::vec2(uMetricStart + tu0 * CELL_SIZE, p3.y),
                               MAT_WALLPAPER,
                               0.70f, 0.70f, 0.55f, 0.55f,
                               lowOff, lowOff, highOff, highOff);
                }

                // 3D Portal Lintel Beam sealing the lower ceiling edge on both sides + upper crown trim
                glm::vec3 midXZ = 0.5f * (baseA + baseB);
                float midFloor = 0.5f * (hA + hB);
                glm::vec3 lintelCenter(midXZ.x, midFloor + lowOff + 0.01f, midXZ.z);
                mb.addOrientedBox(lintelCenter,
                                  wallTan,
                                  glm::vec3(0.0f, 1.0f, 0.0f),
                                  inwardN,
                                  0.5f * CELL_SIZE,
                                  0.045f,
                                  0.032f,
                                  MAT_BASEBOARD,
                                  0.58f,
                                  0.72f,
                                  0x3Fu);

                glm::vec3 topCrownCenter = glm::vec3(midXZ.x, midFloor + highOff - 0.0325f, midXZ.z) +
                                           inwardN * 0.011f;
                mb.addOrientedBox(topCrownCenter,
                                  wallTan,
                                  glm::vec3(0.0f, 1.0f, 0.0f),
                                  inwardN,
                                  0.5f * CELL_SIZE,
                                  0.0325f,
                                  0.011f,
                                  MAT_BASEBOARD,
                                  0.60f,
                                  0.55f,
                                  1u | 2u | 4u | 32u);
            };

            emitCeilingBulkhead(gx, gz - 1, glm::vec3(x0, 0.0f, z0), glm::vec3(x1, 0.0f, z0),
                                cell.hNW, cell.hNE, glm::vec3(0.0f, 0.0f, 1.0f), x0);
            emitCeilingBulkhead(gx, gz + 1, glm::vec3(x1, 0.0f, z1), glm::vec3(x0, 0.0f, z1),
                                cell.hSE, cell.hSW, glm::vec3(0.0f, 0.0f, -1.0f), -x1);
            emitCeilingBulkhead(gx - 1, gz, glm::vec3(x0, 0.0f, z1), glm::vec3(x0, 0.0f, z0),
                                cell.hSW, cell.hNW, glm::vec3(1.0f, 0.0f, 0.0f), -z1);
            emitCeilingBulkhead(gx + 1, gz, glm::vec3(x1, 0.0f, z0), glm::vec3(x1, 0.0f, z1),
                                cell.hNE, cell.hSE, glm::vec3(-1.0f, 0.0f, 0.0f), z0);
        }
    }

    // -------------------------------------------------------------------------
    // Step 3: Sloped Ramp Hazard Curbs & Threshold Caution Strips (MAT_HAZARD_STRIPE)
    // -------------------------------------------------------------------------
    for (const auto& ramp : ramps) {
        glm::vec3 stepDir(static_cast<float>(ramp.step.x), 0.0f, static_cast<float>(ramp.step.y));
        glm::vec3 rightAcross = glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), stepDir);

        glm::ivec2 c0 = ramp.cells[0];
        glm::vec3 startCenter(
            (static_cast<float>(c0.x) + 0.5f) * CELL_SIZE,
            0.0f,
            (static_cast<float>(c0.y) + 0.5f) * CELL_SIZE);
        glm::vec3 highLineCenter = startCenter - stepDir * (0.5f * CELL_SIZE);
        const float runLen = 3.0f * CELL_SIZE; // 9.60m
        glm::vec3 lowLineCenter  = highLineCenter + stepDir * runLen;

        glm::vec3 slopeUp = safeNormalize(glm::vec3(-stepDir.x * kLowerFloorY, runLen, -stepDir.z * kLowerFloorY),
                                          glm::vec3(0.0f, 1.0f, 0.0f));
        // Exact slope vector from high (0.0m) to low (-1.80m)
        glm::vec3 highPt = glm::vec3(highLineCenter.x, kUpperFloorY, highLineCenter.z);
        glm::vec3 lowPt  = glm::vec3(lowLineCenter.x, kLowerFloorY, lowLineCenter.z);

        const float bbOffset = 0.028f;
        const float curbWidth = 0.10f;
        const float curbHeight = 0.032f;
        const float halfCorridor = 0.5f * CELL_SIZE;

        for (float sideSign : {-1.0f, 1.0f}) {
            glm::vec3 wallInward = -rightAcross * sideSign;
            glm::vec3 outerHigh = highPt + rightAcross * (sideSign * (halfCorridor - bbOffset));
            glm::vec3 outerLow  = lowPt  + rightAcross * (sideSign * (halfCorridor - bbOffset));
            glm::vec3 innerHigh = outerHigh + wallInward * curbWidth;
            glm::vec3 innerLow  = outerLow  + wallInward * curbWidth;

            glm::vec3 lift(0.0f, curbHeight, 0.0f);
            // Top sloped caution face
            mb.addMetricQuad(innerHigh + lift, innerLow + lift, outerLow + lift, outerHigh + lift,
                             slopeUp, MAT_HAZARD_STRIPE, 0.85f, 0.72f);
            // Inner step riser facing the walkway center
            mb.addMetricQuad(innerHigh, innerLow, innerLow + lift, innerHigh + lift,
                             wallInward, MAT_HAZARD_STRIPE, 0.58f, 0.82f);
            // High & low end caps
            mb.addMetricQuad(outerHigh, innerHigh, innerHigh + lift, outerHigh + lift,
                             -stepDir, MAT_HAZARD_STRIPE, 0.65f, 0.82f);
            mb.addMetricQuad(innerLow, outerLow, outerLow + lift, innerLow + lift,
                             stepDir, MAT_HAZARD_STRIPE, 0.65f, 0.82f);
        }

        // Entry & Exit horizontal caution threshold strips spanning clear width between side curbs
        const float clearHalfW = halfCorridor - bbOffset - curbWidth;
        const float stripHalfDepth = 0.065f;
        const float stripHalfH = 0.005f;

        glm::vec3 entryStripCenter = highPt - stepDir * stripHalfDepth + glm::vec3(0.0f, stripHalfH, 0.0f);
        mb.addOrientedBox(entryStripCenter,
                          rightAcross,
                          glm::vec3(0.0f, 1.0f, 0.0f),
                          stepDir,
                          clearHalfW,
                          stripHalfH,
                          stripHalfDepth,
                          MAT_HAZARD_STRIPE,
                          0.75f,
                          0.92f,
                          1u | 2u | 8u | 16u | 32u);

        glm::vec3 exitStripCenter = lowPt + stepDir * stripHalfDepth + glm::vec3(0.0f, stripHalfH, 0.0f);
        mb.addOrientedBox(exitStripCenter,
                          rightAcross,
                          glm::vec3(0.0f, 1.0f, 0.0f),
                          stepDir,
                          clearHalfW,
                          stripHalfH,
                          stripHalfDepth,
                          MAT_HAZARD_STRIPE,
                          0.75f,
                          0.92f,
                          1u | 2u | 8u | 16u | 32u);
    }

    // -------------------------------------------------------------------------
    // Step 4: 4 Symmetrical Structural Columns in Sunken Pillar Hall
    // (0.56m x 0.56m MAT_WALLPAPER + MAT_BASEBOARD plinth/collar + 4 MAT_METAL_TRIM corner guards)
    // -------------------------------------------------------------------------
    if (hall.valid) {
        const float halfCol = 0.28f;
        const float plinthT = 0.028f;
        const float plinthH = 0.15f;
        const float collarH = 0.08f;
        const float guardBottom = hall.floorY + plinthH;
        const float guardTop    = hall.floorY + 1.42f;
        const float guardWing   = 0.068f;
        const float guardProud  = 0.010f;
        const float colHeight   = hall.ceilY - hall.floorY;

        struct FaceDef {
            glm::vec3 normal;
            glm::vec3 tanU;
        };
        const std::array<FaceDef, 4> colFaces{{
            {{ 0.0f, 0.0f,  1.0f}, { 1.0f, 0.0f,  0.0f}},
            {{ 0.0f, 0.0f, -1.0f}, {-1.0f, 0.0f,  0.0f}},
            {{ 1.0f, 0.0f,  0.0f}, { 0.0f, 0.0f, -1.0f}},
            {{-1.0f, 0.0f,  0.0f}, { 0.0f, 0.0f,  1.0f}}
        }};

        for (const auto& pc : pillarCenters) {
            glm::vec3 colBase(pc.x, hall.floorY, pc.y);

            // 4 subdivided wallpaper shaft faces
            for (const auto& fd : colFaces) {
                for (int iv = 0; iv < 4; ++iv) {
                    float tv0 = kSubdiv[iv];
                    float tv1 = kSubdiv[iv + 1];
                    float h0 = tv0 * colHeight;
                    float h1 = tv1 * colHeight;
                    float y0 = hall.floorY + h0;
                    float y1 = hall.floorY + h1;

                    float ao0 = glm::clamp(
                        glm::mix(0.45f, 1.0f, smoothstep01(0.0f, 0.50f, h0)) *
                        glm::mix(0.55f, 1.0f, smoothstep01(0.0f, 0.45f, colHeight - h0)),
                        0.45f, 1.0f);
                    float ao1 = glm::clamp(
                        glm::mix(0.45f, 1.0f, smoothstep01(0.0f, 0.50f, h1)) *
                        glm::mix(0.55f, 1.0f, smoothstep01(0.0f, 0.45f, colHeight - h1)),
                        0.45f, 1.0f);

                    glm::vec3 p0 = colBase + fd.normal * halfCol - fd.tanU * halfCol + glm::vec3(0.0f, h0, 0.0f);
                    glm::vec3 p1 = colBase + fd.normal * halfCol + fd.tanU * halfCol + glm::vec3(0.0f, h0, 0.0f);
                    glm::vec3 p2 = colBase + fd.normal * halfCol + fd.tanU * halfCol + glm::vec3(0.0f, h1, 0.0f);
                    glm::vec3 p3 = colBase + fd.normal * halfCol - fd.tanU * halfCol + glm::vec3(0.0f, h1, 0.0f);

                    mb.addQuad(p0, p1, p2, p3,
                               fd.normal, fd.tanU,
                               glm::vec2(0.0f, y0),
                               glm::vec2(2.0f * halfCol, y0),
                               glm::vec2(2.0f * halfCol, y1),
                               glm::vec2(0.0f, y1),
                               MAT_WALLPAPER,
                               ao0, ao0, ao1, ao1,
                               h0, h0, h1, h1);
                }
            }

            // Baseboard plinth collar & ceiling capital collar
            mb.addOrientedBox(glm::vec3(pc.x, hall.floorY + 0.5f * plinthH, pc.y),
                              glm::vec3(1.0f, 0.0f, 0.0f),
                              glm::vec3(0.0f, 1.0f, 0.0f),
                              glm::vec3(0.0f, 0.0f, 1.0f),
                              halfCol + plinthT,
                              0.5f * plinthH,
                              halfCol + plinthT,
                              MAT_BASEBOARD,
                              0.45f, 0.76f,
                              1u | 2u | 8u | 16u | 32u);

            mb.addOrientedBox(glm::vec3(pc.x, hall.ceilY - 0.5f * collarH, pc.y),
                              glm::vec3(1.0f, 0.0f, 0.0f),
                              glm::vec3(0.0f, 1.0f, 0.0f),
                              glm::vec3(0.0f, 0.0f, 1.0f),
                              halfCol + 0.022f,
                              0.5f * collarH,
                              halfCol + 0.022f,
                              MAT_BASEBOARD,
                              0.72f, 0.55f,
                              1u | 2u | 4u | 16u | 32u);

            // 4 L-shaped brushed-metal corner protector strips up to ~1.42m height
            const float guardMidY = 0.5f * (guardBottom + guardTop);
            const float guardHalfH = 0.5f * (guardTop - guardBottom);
            for (float sx : {-1.0f, 1.0f}) {
                for (float sz : {-1.0f, 1.0f}) {
                    // X-facing wing of L-guard
                    glm::vec3 wingXCenter(
                        pc.x + sx * (halfCol + 0.5f * guardProud),
                        guardMidY,
                        pc.y + sz * (halfCol + guardProud - 0.5f * guardWing));
                    mb.addOrientedBox(wingXCenter,
                                      glm::vec3(0.0f, 0.0f, 1.0f),
                                      glm::vec3(0.0f, 1.0f, 0.0f),
                                      glm::vec3(sx, 0.0f, 0.0f),
                                      0.5f * guardWing,
                                      guardHalfH,
                                      0.5f * guardProud,
                                      MAT_METAL_TRIM,
                                      0.68f, 0.94f,
                                      1u | 2u | 8u | 32u);

                    // Z-facing wing of L-guard
                    glm::vec3 wingZCenter(
                        pc.x + sx * (halfCol - 0.5f * (guardWing - guardProud)),
                        guardMidY,
                        pc.y + sz * (halfCol + 0.5f * guardProud));
                    mb.addOrientedBox(wingZCenter,
                                      glm::vec3(1.0f, 0.0f, 0.0f),
                                      glm::vec3(0.0f, 1.0f, 0.0f),
                                      glm::vec3(0.0f, 0.0f, sz),
                                      0.5f * (guardWing - guardProud),
                                      guardHalfH,
                                      0.5f * guardProud,
                                      MAT_METAL_TRIM,
                                      0.68f, 0.94f,
                                      1u | 2u | 8u | 32u);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Step 5: Recessed Ceiling Fluorescent Fixtures (25 ceiling lamps + 1 anomaly = 26 <= 30)
    // -------------------------------------------------------------------------
    struct PlannedLamp {
        glm::vec3 ceilingPos{0.0f};
        glm::vec3 axisLong{1.0f, 0.0f, 0.0f};
        glm::vec3 axisWide{0.0f, 0.0f, 1.0f};
        glm::vec3 downNormal{0.0f, -1.0f, 0.0f};
        int mode = LIGHT_STEADY;
        int hostGx = -1;
        int hostGz = -1;
    };
    std::vector<PlannedLamp> plannedLamps;

    auto corridorAxesForCell = [&](int gx, int gz, glm::vec3& outLong, glm::vec3& outWide) {
        bool ns = (inBounds(gx, gz - 1) && grid_[gz - 1][gx].walkable) ||
                  (inBounds(gx, gz + 1) && grid_[gz + 1][gx].walkable);
        bool ew = (inBounds(gx - 1, gz) && grid_[gz][gx - 1].walkable) ||
                  (inBounds(gx + 1, gz) && grid_[gz][gx + 1].walkable);
        if (ns && !ew) {
            outLong = glm::vec3(0.0f, 0.0f, 1.0f);
            outWide = glm::vec3(1.0f, 0.0f, 0.0f);
        } else {
            outLong = glm::vec3(1.0f, 0.0f, 0.0f);
            outWide = glm::vec3(0.0f, 0.0f, 1.0f);
        }
    };

    auto isTooCloseToExisting = [&](const glm::vec3& p, float minDist) -> bool {
        float minSq = minDist * minDist;
        for (const auto& ex : plannedLamps) {
            glm::vec2 d(p.x - ex.ceilingPos.x, p.z - ex.ceilingPos.z);
            if (glm::dot(d, d) < minSq) {
                return true;
            }
        }
        return false;
    };

    auto addFlatCellLamp = [&](int gx, int gz, int mode, float minDist) -> bool {
        if (!inBounds(gx, gz) || !grid_[gz][gx].walkable) {
            return false;
        }
        float cx = (static_cast<float>(gx) + 0.5f) * CELL_SIZE;
        float cz = (static_cast<float>(gz) + 0.5f) * CELL_SIZE;
        float cy = grid_[gz][gx].hNW + grid_[gz][gx].ceilingOffset;
        glm::vec3 pos(cx, cy, cz);
        if (isTooCloseToExisting(pos, minDist)) {
            return false;
        }
        PlannedLamp pl;
        pl.ceilingPos = pos;
        corridorAxesForCell(gx, gz, pl.axisLong, pl.axisWide);
        pl.downNormal = glm::vec3(0.0f, -1.0f, 0.0f);
        pl.mode = mode;
        pl.hostGx = gx;
        pl.hostGz = gz;
        plannedLamps.push_back(pl);
        return true;
    };

    // 5a. 4 symmetrical ceiling lamps inside Sunken Pillar Hall cross-aisles
    if (hall.valid) {
        const float bayOff = 2.35f;
        const std::array<std::pair<glm::vec2, glm::vec3>, 4> hallPlacements = {{
            std::make_pair(hall.centerXZ + glm::vec2(-bayOff, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f)),
            std::make_pair(hall.centerXZ + glm::vec2( bayOff, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f)),
            std::make_pair(hall.centerXZ + glm::vec2(0.0f, -bayOff), glm::vec3(1.0f, 0.0f, 0.0f)),
            std::make_pair(hall.centerXZ + glm::vec2(0.0f,  bayOff), glm::vec3(1.0f, 0.0f, 0.0f))
        }};
        for (const auto& hp : hallPlacements) {
            PlannedLamp pl;
            pl.ceilingPos = glm::vec3(hp.first.x, hall.ceilY, hp.first.y);
            pl.axisLong = hp.second;
            pl.axisWide = glm::abs(glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), hp.second));
            if (glm::dot(pl.axisWide, pl.axisWide) < 0.5f) {
                pl.axisWide = glm::vec3(0.0f, 0.0f, 1.0f);
            }
            pl.downNormal = glm::vec3(0.0f, -1.0f, 0.0f);
            pl.mode = LIGHT_STEADY;
            pl.hostGx = static_cast<int>(std::floor(hp.first.x / CELL_SIZE));
            pl.hostGz = static_cast<int>(std::floor(hp.first.y / CELL_SIZE));
            plannedLamps.push_back(pl);
        }
    }

    // 5b. Sloped lamps angled parallel to the ceiling of each 3-cell ramp
    for (const auto& ramp : ramps) {
        glm::ivec2 mid = ramp.cells[1];
        glm::vec3 stepVec(static_cast<float>(ramp.step.x), 0.0f, static_cast<float>(ramp.step.y));
        glm::vec3 axisLong = safeNormalize(glm::vec3(stepVec.x * CELL_SIZE, -0.60f, stepVec.z * CELL_SIZE),
                                           glm::vec3(0.0f, 0.0f, 1.0f));
        glm::vec3 axisWide = safeNormalize(glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), axisLong),
                                           glm::vec3(1.0f, 0.0f, 0.0f));
        glm::vec3 downNorm = safeNormalize(glm::cross(axisLong, axisWide), glm::vec3(0.0f, -1.0f, 0.0f));
        if (downNorm.y > 0.0f) {
            downNorm = -downNorm;
        }
        float cx = (static_cast<float>(mid.x) + 0.5f) * CELL_SIZE;
        float cz = (static_cast<float>(mid.y) + 0.5f) * CELL_SIZE;
        float midFloor = -0.90f;
        PlannedLamp pl;
        pl.ceilingPos = glm::vec3(cx, midFloor + kStandardCeilingOffset, cz);
        pl.axisLong = axisLong;
        pl.axisWide = axisWide;
        pl.downNormal = downNorm;
        pl.mode = LIGHT_STEADY;
        pl.hostGx = mid.x;
        pl.hostGz = mid.y;
        plannedLamps.push_back(pl);
    }

    // 5c. Dim dying tube 2 cells back along the Anomaly approach corridor so the cyan gap dominates AnomalyRoom
    if (anom.valid) {
        glm::ivec2 stepOut = anom.approachCell - anom.cell;
        glm::ivec2 dimCell = anom.approachCell + stepOut;
        addFlatCellLamp(dimCell.x, dimCell.y, LIGHT_DYING_DIM, 3.0f);
    }

    // 5d. Dedicated sickly amber & dying corridor stretch along second-longest straight upper run
    const std::vector<StraightRun> upperRuns = findStraightRuns(grid_, ZoneType::FlatUpper);
    if (upperRuns.size() >= 2u) {
        const StraightRun& amberRun = upperRuns[1];
        const std::array<int, 4> offsets{{
            1,
            4,
            std::min(amberRun.length - 2, 7),
            std::min(amberRun.length - 1, 10)}};
        const std::array<int, 4> modes{{
            LIGHT_AGING_WARM,
            LIGHT_DYING_DIM,
            LIGHT_AGING_WARM,
            LIGHT_AGING_WARM}};
        for (size_t i = 0; i < 4u; ++i) {
            glm::ivec2 c = amberRun.start + amberRun.dir * offsets[i];
            addFlatCellLamp(c.x, c.y, modes[i], 4.8f);
        }
    }

    // 5e. Ensure spawn cell is warmly lit
    int spawnGx = static_cast<int>(std::floor(spawnXZ_.x / CELL_SIZE));
    int spawnGz = static_cast<int>(std::floor(spawnXZ_.y / CELL_SIZE));
    addFlatCellLamp(spawnGx, spawnGz, LIGHT_STEADY, 4.5f);

    // 5f. Evenly distribute remaining ceiling lamps via farthest-point sampling up to 26 ceiling fixtures
    const int targetCeilingLamps = 26;
    int extraAgingAssigned = 0;
    while (static_cast<int>(plannedLamps.size()) < targetCeilingLamps) {
        float bestMinDistSq = -1.0f;
        glm::ivec2 bestCell{-1, -1};

        for (int gz = 1; gz < GRID_H - 1; ++gz) {
            for (int gx = 1; gx < GRID_W - 1; ++gx) {
                const MapCell& c = grid_[gz][gx];
                if (!c.walkable ||
                    (c.zone != ZoneType::FlatUpper && c.zone != ZoneType::FlatLower)) {
                    continue;
                }
                // Keep AnomalyRoom itself unlit by overhead fluorescent so cyan glow stays dramatic
                if (anom.valid && std::abs(gx - anom.cell.x) + std::abs(gz - anom.cell.y) <= 1) {
                    continue;
                }
                float cx = (static_cast<float>(gx) + 0.5f) * CELL_SIZE;
                float cz = (static_cast<float>(gz) + 0.5f) * CELL_SIZE;
                float minDSq = 1e9f;
                for (const auto& ex : plannedLamps) {
                    float dx = cx - ex.ceilingPos.x;
                    float dz = cz - ex.ceilingPos.z;
                    minDSq = std::min(minDSq, dx * dx + dz * dz);
                }
                if (minDSq > bestMinDistSq) {
                    bestMinDistSq = minDSq;
                    bestCell = {gx, gz};
                }
            }
        }

        if (bestCell.x < 0 || bestMinDistSq < (5.5f * 5.5f)) {
            break;
        }
        int mode = (extraAgingAssigned < 1 && (plannedLamps.size() % 8u == 6u))
                       ? (++extraAgingAssigned, static_cast<int>(LIGHT_AGING_WARM))
                       : static_cast<int>(LIGHT_STEADY);
        if (!addFlatCellLamp(bestCell.x, bestCell.y, mode, 5.3f)) {
            break;
        }
    }

    // Emit 3D metallic troffer geometry + register matching LightSources (with unit major tube axis)
    for (const auto& pl : plannedLamps) {
        int lightIdx = static_cast<int>(lights_.size());
        buildTrofferFixture(mb, pl.ceilingPos, pl.axisLong, pl.axisWide, pl.downNormal, lightIdx);

        LightSource ls{};
        ls.position = pl.ceilingPos + pl.downNormal * 0.10f;
        ls.axis = safeNormalize(pl.axisLong, glm::vec3(1.0f, 0.0f, 0.0f));
        ls.mode = pl.mode;
        ls.phase = phaseDist(rng);

        if (pl.mode == LIGHT_AGING_WARM) {
            ls.baseColor = glm::vec3(1.0f, 0.58f, 0.22f);
            ls.baseIntensity = 0.85f;
            ls.attenuationLinear = 0.24f;
            ls.attenuationQuad = 0.16f;
        } else if (pl.mode == LIGHT_DYING_DIM) {
            ls.baseColor = glm::vec3(0.85f, 0.48f, 0.20f);
            ls.baseIntensity = 0.42f;
            ls.attenuationLinear = 0.28f;
            ls.attenuationQuad = 0.20f;
        } else {
            ls.baseColor = glm::vec3(1.0f, 0.95f, 0.80f);
            ls.baseIntensity = 1.15f;
            ls.attenuationLinear = 0.22f;
            ls.attenuationQuad = 0.14f;
        }
        lights_.push_back(ls);

        if (inBounds(pl.hostGx, pl.hostGz)) {
            grid_[pl.hostGz][pl.hostGx].hasLamp = true;
            grid_[pl.hostGz][pl.hostGx].lampMode = pl.mode;
        }
    }

    // -------------------------------------------------------------------------
    // Step 6: Low-Horror Ajar Metallic Inspection Door & Cyan-Teal Anomaly Slit
    // (All 6 box faces 0x3Fu emitted on door slab & hardware for GL_CULL_FACE safety)
    // -------------------------------------------------------------------------
    if (anom.valid) {
        const glm::vec3& wc = anom.wallCenter;
        const glm::vec3& inN = anom.inwardN;
        const glm::vec3& rT = anom.rightT;
        const glm::vec3 up(0.0f, 1.0f, 0.0f);

        const float apertureHalfW = 0.485f; // 0.97m inner doorway width
        const float apertureH     = 2.17f;  // 2.17m inner doorway height
        const float jambW         = 0.085f;
        const float jambDepth     = 0.068f;

        // Dark recessed backing plate (offset 0.010m from wallpaper so zero z-fighting)
        glm::vec3 backLL = wc - rT * apertureHalfW + inN * 0.010f;
        glm::vec3 backLR = wc + rT * apertureHalfW + inN * 0.010f;
        glm::vec3 backUR = backLR + up * apertureH;
        glm::vec3 backUL = backLL + up * apertureH;
        mb.addMetricQuad(backLL, backLR, backUR, backUL, inN, MAT_BASEBOARD, 0.42f, 0.42f);

        // Outer heavy doorframe jambs & header
        for (float side : {-1.0f, 1.0f}) {
            glm::vec3 jambCenter = wc + rT * (side * (apertureHalfW + 0.5f * jambW)) +
                                   up * (0.5f * (apertureH + jambW)) +
                                   inN * (0.5f * jambDepth);
            mb.addOrientedBox(jambCenter,
                              rT, up, inN,
                              0.5f * jambW, 0.5f * (apertureH + jambW), 0.5f * jambDepth,
                              MAT_BASEBOARD, 0.48f, 0.72f,
                              0x3Fu);
        }
        glm::vec3 headerCenter = wc + up * (apertureH + 0.5f * jambW) + inN * (0.5f * jambDepth);
        mb.addOrientedBox(headerCenter,
                          rT, up, inN,
                          apertureHalfW, 0.5f * jambW, 0.5f * jambDepth,
                          MAT_BASEBOARD, 0.56f, 0.68f,
                          0x3Fu);

        // Metallic threshold sill plate
        mb.addOrientedBox(wc + inN * 0.055f + up * 0.009f,
                          rT, up, inN,
                          apertureHalfW + jambW, 0.009f, 0.055f,
                          MAT_METAL_TRIM, 0.60f, 0.82f,
                          0x3Fu);

        // Heavy metallic door slab (0.89m x 2.15m x 0.05m) hinged at left jamb (-rT) and rotated 15.5 deg ajar
        // Emits all 6 faces (0x3Fu) so front, back, latch edge, hinge edge, top, and bottom are GL_CULL_FACE safe
        const float doorW = 0.89f;
        const float doorH = 2.15f;
        const float doorThick = 0.05f;
        const float ajarRad = glm::radians(15.5f);

        glm::vec3 doorTan  = std::cos(ajarRad) * rT + std::sin(ajarRad) * inN;
        glm::vec3 doorNorm = -std::sin(ajarRad) * rT + std::cos(ajarRad) * inN;
        glm::vec3 hingeOrigin = wc - rT * 0.475f + inN * 0.042f + up * 0.015f;
        glm::vec3 slabCenter = hingeOrigin + doorTan * (0.5f * doorW) +
                               up * (0.5f * doorH) +
                               doorNorm * (0.5f * doorThick);

        mb.addOrientedBox(slabCenter,
                          doorTan, up, doorNorm,
                          0.5f * doorW, 0.5f * doorH, 0.5f * doorThick,
                          MAT_METAL_TRIM, 0.58f, 0.92f,
                          0x3Fu);

        // 3 heavy barrel hinges along left jamb (0x3Fu all 6 faces)
        for (float hy : {0.34f, 1.08f, 1.84f}) {
            mb.addOrientedBox(hingeOrigin + up * hy + doorNorm * (doorThick + 0.014f),
                              doorTan, up, doorNorm,
                              0.018f, 0.065f, 0.018f,
                              MAT_METAL_TRIM, 0.65f, 0.88f,
                              0x3Fu);
        }

        // Industrial inspection viewport frame & shutter on upper door face
        glm::vec3 shutterCenter = hingeOrigin + doorTan * (0.52f * doorW) +
                                  up * 1.56f + doorNorm * (doorThick + 0.009f);
        mb.addOrientedBox(shutterCenter,
                          doorTan, up, doorNorm,
                          0.16f, 0.11f, 0.009f,
                          MAT_BASEBOARD, 0.64f, 0.78f,
                          0x3Fu);

        // Horizontal security push-bar, mounting standoffs & latch handle on angled door (0x3Fu all 6 faces)
        glm::vec3 barCenter = hingeOrigin + doorTan * (0.54f * doorW) +
                              up * 1.02f + doorNorm * (doorThick + 0.032f);
        mb.addOrientedBox(barCenter,
                          doorTan, up, doorNorm,
                          0.34f, 0.022f, 0.018f,
                          MAT_METAL_TRIM, 0.72f, 0.96f,
                          0x3Fu);
        for (float sOff : {-0.28f, 0.28f}) {
            mb.addOrientedBox(barCenter + doorTan * sOff - doorNorm * 0.018f,
                              doorTan, up, doorNorm,
                              0.024f, 0.020f, 0.016f,
                              MAT_METAL_TRIM, 0.66f, 0.88f,
                              0x3Fu);
        }

        glm::vec3 latchPlate = hingeOrigin + doorTan * (doorW - 0.09f) +
                               up * 1.04f + doorNorm * (doorThick + 0.010f);
        mb.addOrientedBox(latchPlate,
                          doorTan, up, doorNorm,
                          0.032f, 0.11f, 0.010f,
                          MAT_METAL_TRIM, 0.68f, 0.92f,
                          0x3Fu);
        mb.addOrientedBox(latchPlate + doorNorm * 0.038f - doorTan * 0.045f,
                          doorTan, up, doorNorm,
                          0.065f, 0.014f, 0.014f,
                          MAT_METAL_TRIM, 0.74f, 0.96f,
                          0x3Fu);

        // Glowing frosted cyan-teal anomaly slit behind the ~15cm ajar right-side gap
        // (MAT_WALL_MARKING, extra.z = 2.0f, uv in [0, 1] x [0, 1])
        glm::vec3 gapBackLeft  = wc + rT * 0.16f + inN * 0.020f + up * 0.018f;
        glm::vec3 gapBackRight = wc + rT * 0.48f + inN * 0.020f + up * 0.018f;
        mb.addQuad(gapBackLeft,
                   gapBackRight,
                   gapBackRight + up * 2.13f,
                   gapBackLeft + up * 2.13f,
                   inN, rT,
                   glm::vec2(0.0f, 0.0f),
                   glm::vec2(1.0f, 0.0f),
                   glm::vec2(1.0f, 1.0f),
                   glm::vec2(0.0f, 1.0f),
                   MAT_WALL_MARKING,
                   1.0f, 1.0f, 1.0f, 1.0f,
                   2.0f, 2.0f, 2.0f, 2.0f);

        // Double-sided angled side-curtain glow quad bridging right jamb to inner edge of ajar door
        glm::vec3 latchInnerEdge = hingeOrigin + doorTan * (doorW - 0.02f) + up * 0.003f;
        glm::vec3 curtainOutN = safeNormalize(glm::cross(gapBackRight - latchInnerEdge, up), inN);
        mb.addQuad(latchInnerEdge,
                   gapBackRight,
                   gapBackRight + up * 2.13f,
                   latchInnerEdge + up * 2.13f,
                   curtainOutN, rT,
                   glm::vec2(0.0f, 0.0f),
                   glm::vec2(1.0f, 0.0f),
                   glm::vec2(1.0f, 1.0f),
                   glm::vec2(0.0f, 1.0f),
                   MAT_WALL_MARKING,
                   1.0f, 1.0f, 1.0f, 1.0f,
                   2.0f, 2.0f, 2.0f, 2.0f);
        mb.addQuad(gapBackRight,
                   latchInnerEdge,
                   latchInnerEdge + up * 2.13f,
                   gapBackRight + up * 2.13f,
                   -curtainOutN, -rT,
                   glm::vec2(0.0f, 0.0f),
                   glm::vec2(1.0f, 0.0f),
                   glm::vec2(1.0f, 1.0f),
                   glm::vec2(0.0f, 1.0f),
                   MAT_WALL_MARKING,
                   1.0f, 1.0f, 1.0f, 1.0f,
                   2.0f, 2.0f, 2.0f, 2.0f);

        // Cold cyan-teal LIGHT_ANOMALY light leaking out of the ajar crack
        LightSource anomLight{};
        anomLight.position = wc + rT * 0.36f + inN * 0.24f + up * 1.15f;
        anomLight.axis = glm::vec3(0.0f, 1.0f, 0.0f);
        anomLight.baseColor = glm::vec3(0.25f, 0.88f, 0.82f);
        anomLight.baseIntensity = 0.95f;
        anomLight.attenuationLinear = 0.22f;
        anomLight.attenuationQuad = 0.15f;
        anomLight.mode = LIGHT_ANOMALY;
        anomLight.phase = phaseDist(rng);
        lights_.push_back(anomLight);
    }

    // -------------------------------------------------------------------------
    // Step 7: Procedural Wall Survey Plaques / Directional Markings
    // (0.75m x 0.45m, +0.0055m along wall normal, MAT_WALL_MARKING, extra.z = 1.0f, uv [0,1]^2)
    // -------------------------------------------------------------------------
    const std::vector<PlaqueSite> plaques = findSurveyPlaqueSites(grid_, ramps, hall, anom);
    const float halfPlaqueW = 0.375f; // 0.75m wide
    const float halfPlaqueH = 0.225f; // 0.45m high
    const glm::vec3 worldUp(0.0f, 1.0f, 0.0f);

    for (const auto& ps : plaques) {
        glm::vec3 pc = ps.center + ps.inwardN * 0.0055f;
        glm::vec3 p0 = pc - ps.rightT * halfPlaqueW - worldUp * halfPlaqueH;
        glm::vec3 p1 = pc + ps.rightT * halfPlaqueW - worldUp * halfPlaqueH;
        glm::vec3 p2 = pc + ps.rightT * halfPlaqueW + worldUp * halfPlaqueH;
        glm::vec3 p3 = pc - ps.rightT * halfPlaqueW + worldUp * halfPlaqueH;

        mb.addQuad(p0, p1, p2, p3,
                   ps.inwardN, ps.rightT,
                   glm::vec2(0.0f, 0.0f),
                   glm::vec2(1.0f, 0.0f),
                   glm::vec2(1.0f, 1.0f),
                   glm::vec2(0.0f, 1.0f),
                   MAT_WALL_MARKING,
                   0.94f, 0.94f, 0.94f, 0.94f,
                   1.0f, 1.0f, 1.0f, 1.0f);
    }

    // -------------------------------------------------------------------------
    // Step 8: Ceiling Return-Air Ventilation Grilles (0.55m x 0.55m MAT_METAL_TRIM Louvers)
    // -------------------------------------------------------------------------
    {
        std::vector<glm::vec2> placedGrilles;
        const int targetGrilles = 8;
        const float sinTilt = 0.454f; // ~27 deg angled return-air louver slats
        const float cosTilt = 0.891f;

        for (int pass = 0; pass < targetGrilles; ++pass) {
            float bestDistSq = -1.0f;
            glm::ivec2 bestCell{-1, -1};

            for (int gz = 1; gz < GRID_H - 1; ++gz) {
                for (int gx = 1; gx < GRID_W - 1; ++gx) {
                    const MapCell& c = grid_[gz][gx];
                    if (!c.walkable || c.hasLamp ||
                        (c.zone != ZoneType::FlatUpper && c.zone != ZoneType::FlatLower)) {
                        continue;
                    }
                    if (anom.valid && std::abs(gx - anom.cell.x) + std::abs(gz - anom.cell.y) <= 1) {
                        continue;
                    }
                    glm::vec2 xz((static_cast<float>(gx) + 0.5f) * CELL_SIZE,
                                 (static_cast<float>(gz) + 0.5f) * CELL_SIZE);
                    float minDSq = 1e9f;
                    for (const auto& prev : placedGrilles) {
                        glm::vec2 d = xz - prev;
                        minDSq = std::min(minDSq, glm::dot(d, d));
                    }
                    if (placedGrilles.empty()) {
                        // Deterministic seed-varied anchor for first grille
                        uint32_t hBits = ((static_cast<uint32_t>(gx) * 73856093u) ^
                                          (static_cast<uint32_t>(gz) * 19349663u) ^ seed) & 0xFFFFu;
                        minDSq = static_cast<float>(hBits);
                    }
                    if (minDSq > bestDistSq) {
                        bestDistSq = minDSq;
                        bestCell = {gx, gz};
                    }
                }
            }

            if (bestCell.x < 0 || (!placedGrilles.empty() && bestDistSq < (7.5f * 7.5f))) {
                break;
            }

            const MapCell& gc = grid_[bestCell.y][bestCell.x];
            glm::vec2 gxz((static_cast<float>(bestCell.x) + 0.5f) * CELL_SIZE,
                          (static_cast<float>(bestCell.y) + 0.5f) * CELL_SIZE);
            placedGrilles.push_back(gxz);

            glm::vec3 ceilC(gxz.x, gc.hNW + gc.ceilingOffset, gxz.y);
            glm::vec3 axisU(1.0f, 0.0f, 0.0f);
            glm::vec3 axisW(0.0f, 0.0f, 1.0f);
            corridorAxesForCell(bestCell.x, bestCell.y, axisU, axisW);
            const glm::vec3 downN(0.0f, -1.0f, 0.0f);

            // Dark recessed HVAC plenum backing plate (0.47m x 0.47m, 0.8cm below ceiling tile)
            glm::vec3 backC = ceilC + downN * 0.008f;
            mb.addMetricQuad(backC - axisU * 0.235f - axisW * 0.235f,
                             backC + axisU * 0.235f - axisW * 0.235f,
                             backC + axisU * 0.235f + axisW * 0.235f,
                             backC - axisU * 0.235f + axisW * 0.235f,
                             downN, MAT_BASEBOARD, 0.42f, 0.42f);

            // 0.55m x 0.55m metallic outer perimeter collar (4cm rail width, 2.6cm depth, 0x3Fu)
            for (float s : {-1.0f, 1.0f}) {
                mb.addOrientedBox(ceilC + axisW * (s * 0.255f) + downN * 0.013f,
                                  axisU, downN, axisW,
                                  0.275f, 0.013f, 0.020f,
                                  MAT_METAL_TRIM, 0.62f, 0.88f, 0x3Fu);
                mb.addOrientedBox(ceilC + axisU * (s * 0.255f) + downN * 0.013f,
                                  axisU, downN, axisW,
                                  0.020f, 0.013f, 0.235f,
                                  MAT_METAL_TRIM, 0.62f, 0.88f, 0x3Fu);
            }

            // Central stiffening mullion + 7 angled return-air louver blades
            mb.addOrientedBox(ceilC + downN * 0.015f,
                              axisU, downN, axisW,
                              0.008f, 0.010f, 0.235f,
                              MAT_METAL_TRIM, 0.60f, 0.84f, 0x3Fu);

            glm::vec3 bladeV = cosTilt * downN + sinTilt * axisW;
            glm::vec3 bladeW = -sinTilt * downN + cosTilt * axisW;
            for (int b = -3; b <= 3; ++b) {
                float wOff = static_cast<float>(b) * 0.060f;
                mb.addOrientedBox(ceilC + axisW * wOff + downN * 0.017f,
                                  axisU, bladeV, bladeW,
                                  0.234f, 0.009f, 0.0035f,
                                  MAT_METAL_TRIM, 0.58f, 0.86f, 0x3Fu);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Step 9: Overhead Industrial Conduit Pipes along Sunken FlatLower Corridors
    // (Twin galvanized pipes + saddle clamps + junction boxes & ceiling risers, 0x3Fu)
    // -------------------------------------------------------------------------
    {
        const std::vector<StraightRun> lowerRuns = findStraightRuns(grid_, ZoneType::FlatLower);
        bool cellHasConduit[GRID_H][GRID_W]{};
        int conduitsPlaced = 0;

        for (const auto& run : lowerRuns) {
            if (conduitsPlaced >= 3) {
                break;
            }
            glm::ivec2 perp(-run.dir.y, run.dir.x);
            int countPos = 0;
            int countNeg = 0;
            for (int i = 0; i < run.length; ++i) {
                glm::ivec2 c = run.start + run.dir * i;
                if (!inBounds(c.x + perp.x, c.y + perp.y) || !grid_[c.y + perp.y][c.x + perp.x].walkable) {
                    ++countPos;
                }
                if (!inBounds(c.x - perp.x, c.y - perp.y) || !grid_[c.y - perp.y][c.x - perp.x].walkable) {
                    ++countNeg;
                }
            }
            glm::ivec2 sideStep = (countPos >= countNeg) ? perp : -perp;

            int idx = 0;
            while (idx < run.length) {
                glm::ivec2 c0 = run.start + run.dir * idx;
                bool ok = !cellHasConduit[c0.y][c0.x] &&
                          (!inBounds(c0.x + sideStep.x, c0.y + sideStep.y) ||
                           !grid_[c0.y + sideStep.y][c0.x + sideStep.x].walkable);
                if (!ok) {
                    ++idx;
                    continue;
                }
                int segStart = idx;
                while (idx < run.length) {
                    glm::ivec2 ci = run.start + run.dir * idx;
                    bool ciOk = !cellHasConduit[ci.y][ci.x] &&
                                (!inBounds(ci.x + sideStep.x, ci.y + sideStep.y) ||
                                 !grid_[ci.y + sideStep.y][ci.x + sideStep.x].walkable);
                    if (!ciOk) {
                        break;
                    }
                    ++idx;
                }
                int segEnd = idx - 1;
                int segCells = segEnd - segStart + 1;
                if (segCells < 2) {
                    continue;
                }

                for (int k = segStart; k <= segEnd; ++k) {
                    glm::ivec2 ck = run.start + run.dir * k;
                    cellHasConduit[ck.y][ck.x] = true;
                }

                glm::ivec2 cellA = run.start + run.dir * segStart;
                glm::ivec2 cellB = run.start + run.dir * segEnd;
                glm::vec3 centerA((static_cast<float>(cellA.x) + 0.5f) * CELL_SIZE, 0.0f,
                                  (static_cast<float>(cellA.y) + 0.5f) * CELL_SIZE);
                glm::vec3 centerB((static_cast<float>(cellB.x) + 0.5f) * CELL_SIZE, 0.0f,
                                  (static_cast<float>(cellB.y) + 0.5f) * CELL_SIZE);

                glm::vec3 segDir(static_cast<float>(run.dir.x), 0.0f, static_cast<float>(run.dir.y));
                glm::vec3 wallOut(static_cast<float>(sideStep.x), 0.0f, static_cast<float>(sideStep.y));
                glm::vec3 inwardN = -wallOut;
                float ceilY = kLowerFloorY + kStandardCeilingOffset;

                float halfSpan = 0.5f * (static_cast<float>(segCells) * CELL_SIZE - 0.44f);
                glm::vec3 midWallXZ = 0.5f * (centerA + centerB) + wallOut * (0.5f * CELL_SIZE);

                // Twin parallel industrial steel conduit runs just below crown molding
                mb.addOrientedBox(glm::vec3(midWallXZ.x, ceilY - 0.135f, midWallXZ.z) + inwardN * 0.068f,
                                  segDir, worldUp, inwardN,
                                  halfSpan, 0.019f, 0.019f,
                                  MAT_METAL_TRIM, 0.62f, 0.90f, 0x3Fu);
                mb.addOrientedBox(glm::vec3(midWallXZ.x, ceilY - 0.205f, midWallXZ.z) + inwardN * 0.068f,
                                  segDir, worldUp, inwardN,
                                  halfSpan, 0.015f, 0.015f,
                                  MAT_METAL_TRIM, 0.60f, 0.88f, 0x3Fu);

                // Wall-mounted steel saddle brackets every ~1.6m along the conduit span
                int numClamps = segCells * 2;
                for (int cl = 0; cl < numClamps; ++cl) {
                    float t = (static_cast<float>(cl) + 0.5f) / static_cast<float>(numClamps);
                    float sPos = glm::mix(-halfSpan + 0.25f, halfSpan - 0.25f, t);
                    glm::vec3 bPos = midWallXZ + segDir * sPos + inwardN * 0.038f;
                    mb.addOrientedBox(glm::vec3(bPos.x, ceilY - 0.170f, bPos.z),
                                      segDir, worldUp, inwardN,
                                      0.018f, 0.066f, 0.038f,
                                      MAT_METAL_TRIM, 0.56f, 0.84f, 0x3Fu);
                }

                // Die-cast junction boxes + vertical ceiling risers at both ends of the conduit run
                for (float endSgn : {-1.0f, 1.0f}) {
                    glm::vec3 endXZ = midWallXZ + segDir * (endSgn * halfSpan) + inwardN * 0.068f;
                    mb.addOrientedBox(glm::vec3(endXZ.x, ceilY - 0.170f, endXZ.z),
                                      segDir, worldUp, inwardN,
                                      0.048f, 0.058f, 0.032f,
                                      MAT_METAL_TRIM, 0.58f, 0.88f, 0x3Fu);
                    mb.addOrientedBox(glm::vec3(endXZ.x, ceilY - 0.058f, endXZ.z),
                                      segDir, worldUp, inwardN,
                                      0.018f, 0.058f, 0.018f,
                                      MAT_METAL_TRIM, 0.56f, 0.82f, 0x3Fu);
                }

                ++conduitsPlaced;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Step 10: Interior Frosted Observation Windows (1.30m x 0.85m at y = 1.15m..2.00m)
    // (MAT_WALL_MARKING, extra.z = 3.0f, uv [0,1]^2 + recessed MAT_METAL_TRIM frame)
    // -------------------------------------------------------------------------
    {
        auto isClearOfPlaques = [&](const glm::vec3& wallPos) -> bool {
            for (const auto& ps : plaques) {
                glm::vec2 d(wallPos.x - ps.center.x, wallPos.z - ps.center.z);
                if (glm::dot(d, d) < (2.1f * 2.1f)) {
                    return false;
                }
            }
            return true;
        };

        auto emitObservationWindow = [&](const glm::vec3& wallBaseCenter,
                                         const glm::vec3& inwardN,
                                         float floorY) {
            glm::vec3 rightT = glm::cross(worldUp, inwardN);
            const float winCenterY = floorY + 1.575f; // Spans y = 1.15m .. 2.00m above local floor
            const float halfOuterW = 0.65f;           // 1.30m outer width
            const float halfOuterH = 0.425f;          // 0.85m outer height
            const float frameW     = 0.045f;
            const float halfInnerW = halfOuterW - frameW;
            const float halfInnerH = halfOuterH - frameW;

            glm::vec3 winCenter(wallBaseCenter.x, winCenterY, wallBaseCenter.z);

            // Recessed frosted wired glass pane (1.0cm proud of wallpaper, 3.8cm recessed inside steel frame)
            glm::vec3 glassC = winCenter + inwardN * 0.010f;
            const float halfGlassW = halfInnerW + 0.015f;
            const float halfGlassH = halfInnerH + 0.015f;
            mb.addQuad(glassC - rightT * halfGlassW - worldUp * halfGlassH,
                       glassC + rightT * halfGlassW - worldUp * halfGlassH,
                       glassC + rightT * halfGlassW + worldUp * halfGlassH,
                       glassC - rightT * halfGlassW + worldUp * halfGlassH,
                       inwardN, rightT,
                       glm::vec2(0.0f, 0.0f),
                       glm::vec2(1.0f, 0.0f),
                       glm::vec2(1.0f, 1.0f),
                       glm::vec2(0.0f, 1.0f),
                       MAT_WALL_MARKING,
                       0.96f, 0.96f, 0.96f, 0.96f,
                       3.0f, 3.0f, 3.0f, 3.0f);

            // Deep dark-steel perimeter window casing + projecting sill + off-center glazing mullion (0x3Fu)
            mb.addOrientedBox(winCenter + worldUp * (halfInnerH + 0.5f * frameW) + inwardN * 0.024f,
                              rightT, worldUp, inwardN,
                              halfOuterW, 0.5f * frameW, 0.024f,
                              MAT_METAL_TRIM, 0.58f, 0.86f, 0x3Fu);
            mb.addOrientedBox(winCenter - worldUp * (halfInnerH + 0.5f * frameW) + inwardN * 0.031f,
                              rightT, worldUp, inwardN,
                              halfOuterW + 0.025f, 0.5f * frameW, 0.031f,
                              MAT_METAL_TRIM, 0.54f, 0.88f, 0x3Fu);
            for (float s : {-1.0f, 1.0f}) {
                mb.addOrientedBox(winCenter + rightT * (s * (halfInnerW + 0.5f * frameW)) + inwardN * 0.024f,
                                  rightT, worldUp, inwardN,
                                  0.5f * frameW, halfInnerH, 0.024f,
                                  MAT_METAL_TRIM, 0.58f, 0.84f, 0x3Fu);
            }
            mb.addOrientedBox(winCenter - rightT * 0.17f + inwardN * 0.020f,
                              rightT, worldUp, inwardN,
                              0.012f, halfInnerH, 0.012f,
                              MAT_METAL_TRIM, 0.62f, 0.88f, 0x3Fu);
        };

        // Window 1: Sunken Pillar Hall far solid corner wall (visible in 04_sunken_pillar_hall.png)
        if (hall.valid) {
            struct CandidateWall {
                int gx;
                int gz;
                glm::ivec2 outStep;
            };
            const std::array<CandidateWall, 4> hallWalls{{
                CandidateWall{hall.maxGx, hall.maxGz, glm::ivec2(1, 0)},
                CandidateWall{hall.maxGx, hall.maxGz, glm::ivec2(0, 1)},
                CandidateWall{hall.maxGx, hall.minGz, glm::ivec2(1, 0)},
                CandidateWall{hall.minGx, hall.maxGz, glm::ivec2(0, 1)}}};
            for (const auto& hw : hallWalls) {
                int nx = hw.gx + hw.outStep.x;
                int nz = hw.gz + hw.outStep.y;
                if (!inBounds(nx, nz) || !grid_[nz][nx].walkable) {
                    glm::vec3 inN(-static_cast<float>(hw.outStep.x), 0.0f, -static_cast<float>(hw.outStep.y));
                    glm::vec3 cellC((static_cast<float>(hw.gx) + 0.5f) * CELL_SIZE, hall.floorY,
                                    (static_cast<float>(hw.gz) + 0.5f) * CELL_SIZE);
                    glm::vec3 wallPos = cellC - inN * (0.5f * CELL_SIZE);
                    if (isClearOfPlaques(wallPos)) {
                        emitObservationWindow(wallPos, inN, hall.floorY);
                        break;
                    }
                }
            }
        }

        // Window 2: Main FlatUpper corridor solid wall (visible along primary upper exploration route)
        if (!upperRuns.empty()) {
            const StraightRun& mainRun = upperRuns[0];
            glm::ivec2 perp(-mainRun.dir.y, mainRun.dir.x);
            bool placedUpperWin = false;
            for (int i = 2; i < mainRun.length - 2 && !placedUpperWin; ++i) {
                glm::ivec2 c = mainRun.start + mainRun.dir * i;
                for (int sgn : {1, -1}) {
                    glm::ivec2 outStep = perp * sgn;
                    int nx = c.x + outStep.x;
                    int nz = c.y + outStep.y;
                    if (!inBounds(nx, nz) || !grid_[nz][nx].walkable) {
                        glm::vec3 inN(-static_cast<float>(outStep.x), 0.0f, -static_cast<float>(outStep.y));
                        float fy = grid_[c.y][c.x].hNW;
                        glm::vec3 cellC((static_cast<float>(c.x) + 0.5f) * CELL_SIZE, fy,
                                        (static_cast<float>(c.y) + 0.5f) * CELL_SIZE);
                        glm::vec3 wallPos = cellC - inN * (0.5f * CELL_SIZE);
                        if (isClearOfPlaques(wallPos)) {
                            emitObservationWindow(wallPos, inN, fy);
                            placedUpperWin = true;
                            break;
                        }
                    }
                }
            }
        }
    }
}

void WorldGenerator::buildTourPoses() {
    tourPoses_.clear();
    tourPoses_.reserve(8);

    const float eyeH = 1.65f;
    const std::vector<RampInfo> ramps = findRamps(grid_);
    const PillarHallInfo hall = findPillarHall(grid_);
    const AnomalyDoorInfo anom = findAnomalyRoom(grid_);
    const std::vector<PlaqueSite> plaques = findSurveyPlaqueSites(grid_, ramps, hall, anom);
    const std::vector<StraightRun> upperRuns = findStraightRuns(grid_, ZoneType::FlatUpper);

    auto cellCenterXZ = [](const glm::ivec2& c) -> glm::vec2 {
        return glm::vec2(
            (static_cast<float>(c.x) + 0.5f) * CELL_SIZE,
            (static_cast<float>(c.y) + 0.5f) * CELL_SIZE);
    };

    auto makeSafePose = [&](const std::string& filename,
                            const std::string& title,
                            const glm::vec2& rawXZ,
                            const glm::vec2& lookDirXZ,
                            float pitchDeg,
                            float fogOverride = -1.0f) -> PoiCameraPose {
        float floorY = sampleFloorHeight(rawXZ.x, rawXZ.y);
        glm::vec3 resolved = resolveMovement(
            glm::vec3(rawXZ.x, floorY + eyeH, rawXZ.y),
            glm::vec3(0.0f),
            0.36f,
            eyeH);
        PoiCameraPose pose;
        pose.filename = filename;
        pose.title = title;
        pose.position = resolved;
        pose.yaw = glm::degrees(std::atan2(lookDirXZ.y, lookDirXZ.x));
        pose.pitch = pitchDeg;
        pose.fogDensityOverride = fogOverride;
        return pose;
    };

    // 1. 01_classic_corridor_branch.png — Classic Upper corridor looking down a multi-corner T-branch
    {
        glm::vec2 camXZ = spawnXZ_;
        glm::vec2 lookDir(std::cos(glm::radians(spawnYaw_)), std::sin(glm::radians(spawnYaw_)));
        if (!upperRuns.empty()) {
            const StraightRun& mainRun = upperRuns[0];
            // Pick a clean vantage ~2.5 cells before an interior T-junction along the main upper corridor
            for (int stepIdx = 3; stepIdx < mainRun.length - 3; ++stepIdx) {
                glm::ivec2 jCell = mainRun.start + mainRun.dir * stepIdx;
                glm::ivec2 perp(-mainRun.dir.y, mainRun.dir.x);
                bool openPos = inBounds(jCell.x + perp.x, jCell.y + perp.y) &&
                               grid_[jCell.y + perp.y][jCell.x + perp.x].walkable;
                bool openNeg = inBounds(jCell.x - perp.x, jCell.y - perp.y) &&
                               grid_[jCell.y - perp.y][jCell.x - perp.x].walkable;
                if (openPos || openNeg) {
                    glm::ivec2 camCell = jCell - mainRun.dir * 2;
                    glm::vec2 sideDir = openPos ? glm::vec2(perp) : glm::vec2(-perp);
                    camXZ = cellCenterXZ(camCell) - sideDir * 0.24f - glm::vec2(mainRun.dir) * 0.45f;
                    lookDir = glm::normalize(glm::vec2(mainRun.dir) + sideDir * 0.13f);
                    break;
                }
            }
        }
        tourPoses_.push_back(makeSafePose(
            "01_classic_corridor_branch.png",
            "Classic Upper Yellow Corridor & T-Branch",
            camXZ, lookDir, -1.5f));
    }

    // Pick the primary vista ramp with straight upper & lower corridor extensions
    size_t bestRampIdx = 0u;
    for (size_t i = 0u; i < ramps.size(); ++i) {
        glm::ivec2 bc = ramps[i].upperEntry - ramps[i].step;
        glm::ivec2 fc = ramps[i].lowerExit + ramps[i].step;
        if (inBounds(bc.x, bc.y) && grid_[bc.y][bc.x].walkable &&
            inBounds(fc.x, fc.y) && grid_[fc.y][fc.x].walkable) {
            bestRampIdx = i;
            break;
        }
    }

    // 2. 02_downward_ramp_fog.png — Perched above primary ramp looking straight down sloped corridor into fog
    if (!ramps.empty()) {
        const RampInfo& r1 = ramps[bestRampIdx];
        glm::vec2 dir = glm::vec2(r1.step);
        glm::ivec2 backCell = r1.upperEntry - r1.step;
        bool hasBackCell = inBounds(backCell.x, backCell.y) && grid_[backCell.y][backCell.x].walkable;
        glm::vec2 camXZ = hasBackCell
                              ? (cellCenterXZ(r1.upperEntry) - dir * 1.15f)
                              : (cellCenterXZ(r1.upperEntry) - dir * 0.25f);
        tourPoses_.push_back(makeSafePose(
            "02_downward_ramp_fog.png",
            "Downward Service Ramp into Sunken Fog",
            camXZ, dir, -8.5f));
    }

    // 3. 03_upward_ramp_perspective.png — Near the bottom of primary ramp looking back up toward upper glow
    if (!ramps.empty()) {
        const RampInfo& r1 = ramps[bestRampIdx];
        glm::vec2 upDir = -glm::vec2(r1.step);
        glm::ivec2 fwdCell = r1.lowerExit + r1.step;
        bool hasFwdCell = inBounds(fwdCell.x, fwdCell.y) && grid_[fwdCell.y][fwdCell.x].walkable;
        glm::vec2 camXZ = hasFwdCell
                              ? (cellCenterXZ(r1.lowerExit) - upDir * 0.60f)
                              : (cellCenterXZ(r1.lowerExit) + upDir * 0.20f);
        tourPoses_.push_back(makeSafePose(
            "03_upward_ramp_perspective.png",
            "Upward Ramp Perspective Toward Upper Glow",
            camXZ, upDir, 6.5f));
    }

    // 4. 04_sunken_pillar_hall.png — Asymmetric corner vantage framing all 4 columns & high ceiling
    if (hall.valid) {
        glm::vec2 cornerXZ = hall.centerXZ + glm::vec2(-3.95f, -2.55f);
        glm::vec2 targetXZ = hall.centerXZ + glm::vec2(0.55f, 0.35f);
        glm::vec2 lookDiag = glm::normalize(targetXZ - cornerXZ);
        tourPoses_.push_back(makeSafePose(
            "04_sunken_pillar_hall.png",
            "Sunken Pillar Hall & Brushed-Metal Guards",
            cornerXZ, lookDiag, 2.5f));
    }

    // 5. 05_dying_amber_lights.png — Framing a corridor lit by LIGHT_AGING_WARM / LIGHT_DYING_DIM
    {
        glm::vec2 camXZ = spawnXZ_;
        glm::vec2 lookDir(1.0f, 0.0f);
        if (upperRuns.size() >= 2u) {
            const StraightRun& amberRun = upperRuns[1];
            camXZ = cellCenterXZ(amberRun.start) + glm::vec2(amberRun.dir) * 0.65f;
            lookDir = glm::vec2(amberRun.dir);
        }
        tourPoses_.push_back(makeSafePose(
            "05_dying_amber_lights.png",
            "Aging Amber & Dying Fluorescent Wing",
            camXZ, lookDir, 1.8f));
    }

    // 6. 06_ajar_inspection_door.png — Diagonal vantage ~2.55m in front of the ajar metal inspection door
    if (anom.valid) {
        glm::vec3 cam3 = anom.wallCenter + anom.inwardN * 2.55f + anom.rightT * 0.58f;
        glm::vec3 target3 = anom.wallCenter + anom.rightT * 0.10f;
        glm::vec2 lookDir = glm::normalize(glm::vec2(target3.x - cam3.x, target3.z - cam3.z));
        tourPoses_.push_back(makeSafePose(
            "06_ajar_inspection_door.png",
            "Ajar Metallic Inspection Door & Cyan Slit",
            glm::vec2(cam3.x, cam3.z), lookDir, -2.5f));
    }

    // 7. 07_corridor_wall_markings.png — 3/4 oblique corridor perspective framing wall survey stencil plaque & depth
    if (!plaques.empty()) {
        const PlaqueSite& ps = plaques[0];
        glm::vec3 cam3 = glm::vec3(ps.center.x, 0.0f, ps.center.z) +
                         ps.inwardN * 1.48f - ps.rightT * 1.95f;
        glm::vec3 aim3 = ps.center + ps.rightT * 0.75f - ps.inwardN * 0.15f;
        glm::vec2 lookDir = glm::normalize(glm::vec2(aim3.x - cam3.x, aim3.z - cam3.z));
        tourPoses_.push_back(makeSafePose(
            "07_corridor_wall_markings.png",
            "Survey Wall Stencil Plaque & Corridor Perspective",
            glm::vec2(cam3.x, cam3.z), lookDir, -1.2f));
    }

    // 8. 08_labyrinth_deep_vista.png — Long corridor vista with dense atmospheric fog (0.088f)
    {
        glm::vec2 camXZ = spawnXZ_;
        glm::vec2 lookDir(1.0f, 0.0f);
        if (!upperRuns.empty()) {
            const StraightRun& longest = upperRuns[0];
            camXZ = cellCenterXZ(longest.start) + glm::vec2(longest.dir) * 0.60f;
            lookDir = glm::vec2(longest.dir);
        }
        tourPoses_.push_back(makeSafePose(
            "08_labyrinth_deep_vista.png",
            "Deep Labyrinth Corridor Vista in Dense Fog",
            camXZ, lookDir, -0.8f, 0.088f));
    }
}

void WorldGenerator::uploadChunkedMesh(const std::vector<SceneVertex>& rawVertices,
                                       const std::vector<uint32_t>& rawIndices) {
    chunks_.clear();
    const size_t triCount = rawIndices.size() / 3u;
    stats_.triangleCount = static_cast<int>(triCount);

    constexpr int kNumBuckets = CHUNK_GRID * CHUNK_GRID;
    const float chunkWorldSpan = static_cast<float>(GRID_W / CHUNK_GRID) * CELL_SIZE; // 6 * 3.2 = 19.2m

    std::array<std::vector<uint32_t>, kNumBuckets> bucketIndices;
    std::array<glm::vec3, kNumBuckets> bucketMin;
    std::array<glm::vec3, kNumBuckets> bucketMax;
    bucketMin.fill(glm::vec3(1e9f));
    bucketMax.fill(glm::vec3(-1e9f));

    for (auto& bi : bucketIndices) {
        bi.reserve(rawIndices.size() / 8u);
    }

    for (size_t t = 0; t < triCount; ++t) {
        uint32_t i0 = rawIndices[t * 3u + 0u];
        uint32_t i1 = rawIndices[t * 3u + 1u];
        uint32_t i2 = rawIndices[t * 3u + 2u];

        const glm::vec3& p0 = rawVertices[i0].pos;
        const glm::vec3& p1 = rawVertices[i1].pos;
        const glm::vec3& p2 = rawVertices[i2].pos;

        float cx = (p0.x + p1.x + p2.x) * (1.0f / 3.0f);
        float cz = (p0.z + p1.z + p2.z) * (1.0f / 3.0f);
        int chunkX = glm::clamp(static_cast<int>(cx / chunkWorldSpan), 0, CHUNK_GRID - 1);
        int chunkZ = glm::clamp(static_cast<int>(cz / chunkWorldSpan), 0, CHUNK_GRID - 1);
        int bIdx = chunkZ * CHUNK_GRID + chunkX;

        auto& bi = bucketIndices[bIdx];
        bi.push_back(i0);
        bi.push_back(i1);
        bi.push_back(i2);

        bucketMin[bIdx] = glm::min(bucketMin[bIdx], glm::min(p0, glm::min(p1, p2)));
        bucketMax[bIdx] = glm::max(bucketMax[bIdx], glm::max(p0, glm::max(p1, p2)));
    }

    std::vector<uint32_t> sortedIndices;
    sortedIndices.reserve(rawIndices.size());
    chunks_.reserve(kNumBuckets);

    for (int b = 0; b < kNumBuckets; ++b) {
        const auto& bi = bucketIndices[b];
        if (bi.empty()) {
            continue;
        }
        MeshChunk chunk;
        chunk.indexOffset = static_cast<GLsizei>(sortedIndices.size());
        chunk.indexCount  = static_cast<GLsizei>(bi.size());
        chunk.aabbMin     = bucketMin[b] - glm::vec3(0.05f);
        chunk.aabbMax     = bucketMax[b] + glm::vec3(0.05f);
        chunks_.push_back(chunk);
        sortedIndices.insert(sortedIndices.end(), bi.begin(), bi.end());
    }

    stats_.chunkCount = static_cast<int>(chunks_.size());
    indexCount_ = static_cast<GLsizei>(sortedIndices.size());

    if (glGenVertexArrays == nullptr || rawVertices.empty() || sortedIndices.empty()) {
        return;
    }

    if (vao_ == 0) {
        glGenVertexArrays(1, &vao_);
        glGenBuffers(1, &vbo_);
        glGenBuffers(1, &ebo_);
    }

    glBindVertexArray(vao_);

    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(rawVertices.size() * sizeof(SceneVertex)),
                 rawVertices.data(),
                 GL_STATIC_DRAW);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo_);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(sortedIndices.size() * sizeof(uint32_t)),
                 sortedIndices.data(),
                 GL_STATIC_DRAW);

    // location 0: glm::vec3 pos
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(SceneVertex),
                          reinterpret_cast<const void*>(offsetof(SceneVertex, pos)));

    // location 1: glm::vec3 normal
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(SceneVertex),
                          reinterpret_cast<const void*>(offsetof(SceneVertex, normal)));

    // location 2: glm::vec2 uv
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(SceneVertex),
                          reinterpret_cast<const void*>(offsetof(SceneVertex, uv)));

    // location 3: glm::vec3 tangent
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 3, GL_FLOAT, GL_FALSE, sizeof(SceneVertex),
                          reinterpret_cast<const void*>(offsetof(SceneVertex, tangent)));

    // location 4: glm::vec3 extra (materialId, bakedAO, heightAboveFloor/param)
    glEnableVertexAttribArray(4);
    glVertexAttribPointer(4, 3, GL_FLOAT, GL_FALSE, sizeof(SceneVertex),
                          reinterpret_cast<const void*>(offsetof(SceneVertex, extra)));

    glBindVertexArray(0);
}

} // namespace backrooms
