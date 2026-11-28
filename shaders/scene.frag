#version 330 core

in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;
in vec3 vTangent;
in vec3 vExtra;

out vec4 FragColor;

uniform vec3 uViewPos;
uniform float uTime;
uniform vec3 uFogColor;
uniform float uFogDensity;

uniform int uLightCount;
uniform vec3 uLightPos[32];
uniform vec3 uLightAxis[32];
uniform vec3 uLightColor[32];
uniform float uLightIntensity[32];
uniform vec2 uLightAtten[32];
uniform int uLightMode[32];

uniform sampler2D uTexWallpaper;
uniform sampler2D uTexCarpet;
uniform sampler2D uTexCeiling;
uniform sampler2D uTexNoise;
uniform sampler2D uTexLamp;

const int MAT_WALLPAPER      = 0;
const int MAT_CARPET         = 1;
const int MAT_CEILING_TILE   = 2;
const int MAT_BASEBOARD      = 3;
const int MAT_LIGHT_EMISSIVE = 4;
const int MAT_METAL_TRIM     = 5;
const int MAT_HAZARD_STRIPE  = 6;
const int MAT_WALL_MARKING   = 7;

// Fast exact IEC 61966-2-1 cubic minimax sRGB -> Linear conversion (eliminates pow())
vec3 srgbToLinear(vec3 c)
{
    vec3 x = max(c, vec3(0.0));
    return x * (x * (x * 0.305306011 + 0.682171111) + 0.012522878);
}

float hash21(vec2 p)
{
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

mat3 buildSafeTBN(vec3 geomN, vec3 rawTangent)
{
    vec3 N = geomN;
    vec3 T = rawTangent - dot(rawTangent, N) * N;
    float tLenSq = dot(T, T);
    if (tLenSq < 0.0001) {
        vec3 refAxis = (abs(N.y) < 0.98) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        T = normalize(cross(refAxis, N));
    } else {
        T *= inversesqrt(tLenSq);
    }
    vec3 B = cross(N, T);
    return mat3(T, B, N);
}

// 2-tap forward-difference heightmap normal perturbation (reuses baseTex.a as centerH, cuts taps 4 -> 2)
vec3 sampleHeightNormalFast(sampler2D tex, vec2 uv, float centerH, float texelStep, float strength, mat3 tbn)
{
    if (strength <= 0.001) {
        return tbn[2];
    }
    float hR = texture(tex, uv + vec2(texelStep, 0.0)).a;
    float hU = texture(tex, uv + vec2(0.0, texelStep)).a;

    vec2 dH = vec2(hR - centerH, hU - centerH) * (strength * 2.0);
    vec3 localN = normalize(vec3(-dH.x, -dH.y, 1.0));
    return normalize(tbn * localN);
}

// 2D SDF helpers for Explorer Survey Stencil Plaque (MAT_WALL_MARKING, extraParam < 1.5)
float sdBox2D(vec2 p, vec2 b)
{
    vec2 d = abs(p) - b;
    return length(max(d, vec2(0.0))) + min(max(d.x, d.y), 0.0);
}

float sdSegment2D(vec2 p, vec2 a, vec2 b)
{
    vec2 pa = p - a;
    vec2 ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 0.00001), 0.0, 1.0);
    return length(pa - ba * h);
}

float evalSurveyStencilMask(vec2 uv, vec4 noiseSample)
{
    vec2 p = clamp(uv, 0.0, 1.0);
    float aa = max(length(fwidth(p)) * 1.15, 0.004);

    // 1. Stenciled outer border frame with military stencil tab breaks
    float outerRect = abs(sdBox2D(p - vec2(0.5, 0.5), vec2(0.42, 0.39))) - 0.014;
    float tabGapX = 1.0 - smoothstep(0.035, 0.050, abs(p.x - 0.5));
    float tabGapY = 1.0 - smoothstep(0.035, 0.050, abs(p.y - 0.5));
    float frameMask = (1.0 - smoothstep(-aa, aa, outerRect)) * (1.0 - max(tabGapX, tabGapY));

    // Inner divider rule separating arrow field and vertical gauge bar
    float dividerD = sdSegment2D(p, vec2(0.68, 0.16), vec2(0.68, 0.84)) - 0.008;
    float dividerMask = 1.0 - smoothstep(-aa, aa, dividerD);

    // 2. Bold directional survey arrow + secondary chevron in left/center zone
    float shaftD = sdBox2D(p - vec2(0.32, 0.52), vec2(0.16, 0.034));
    float shaftBreak = 1.0 - smoothstep(0.014, 0.022, abs(p.x - 0.25));
    float shaftMask = (1.0 - smoothstep(-aa, aa, shaftD)) * (1.0 - shaftBreak);

    float headUpperD = sdSegment2D(p, vec2(0.41, 0.67), vec2(0.56, 0.52)) - 0.030;
    float headLowerD = sdSegment2D(p, vec2(0.41, 0.37), vec2(0.56, 0.52)) - 0.030;
    float headMask = 1.0 - smoothstep(-aa, aa, min(headUpperD, headLowerD));

    float chevUpperD = sdSegment2D(p, vec2(0.51, 0.64), vec2(0.62, 0.52)) - 0.018;
    float chevLowerD = sdSegment2D(p, vec2(0.51, 0.40), vec2(0.62, 0.52)) - 0.018;
    float chevMask = 1.0 - smoothstep(-aa, aa, min(chevUpperD, chevLowerD));

    // Lower sector tally marks ("LEVEL / SECTOR III")
    float tallyMask = 0.0;
    for (int k = 0; k < 4; ++k) {
        float tx = 0.18 + float(k) * 0.055;
        float td = sdBox2D(p - vec2(tx, 0.24), vec2(0.012, 0.055));
        tallyMask = max(tallyMask, 1.0 - smoothstep(-aa, aa, td));
    }
    float slashD = sdSegment2D(p, vec2(0.15, 0.20), vec2(0.38, 0.28)) - 0.010;
    tallyMask = max(tallyMask, (1.0 - smoothstep(-aa, aa, slashD)) * 0.85);

    // 3. Vertical tick-mark gauge bar on right side
    float spineD = sdBox2D(p - vec2(0.75, 0.50), vec2(0.010, 0.30));
    float gaugeMask = 1.0 - smoothstep(-aa, aa, spineD);
    for (int t = 0; t < 7; ++t) {
        float ty = 0.22 + float(t) * 0.093;
        float tickLen = (t == 0 || t == 3 || t == 6) ? 0.055 : 0.032;
        float tickThick = (t == 3) ? 0.011 : 0.007;
        float td = sdBox2D(p - vec2(0.75 + tickLen, ty), vec2(tickLen, tickThick));
        gaugeMask = max(gaugeMask, 1.0 - smoothstep(-aa, aa, td));
    }

    float rawInk = max(max(frameMask, dividerMask), max(max(shaftMask, headMask), max(chevMask, max(tallyMask, gaugeMask))));

    // 4. Subtle gravity spray-paint drips below horizontal strokes + aged paint erosion
    float dripWave = sin(p.x * 95.0 + noiseSample.g * 8.0) * 0.5 + 0.5;
    float dripCols = smoothstep(0.84, 0.98, dripWave) * smoothstep(0.35, 0.78, noiseSample.r);
    float underShaftDrip = dripCols * exp(-max(0.485 - p.y, 0.0) * 14.0) * step(p.y, 0.49) * step(0.17, p.x) * step(p.x, 0.55);
    float underFrameDrip = dripCols * exp(-max(0.11 - p.y, 0.0) * 20.0) * step(p.y, 0.11) * step(0.09, p.x) * step(p.x, 0.91);

    float inkMask = clamp(rawInk + (underShaftDrip + underFrameDrip) * 0.72, 0.0, 1.0);
    float fadeWear = smoothstep(0.22, 0.86, noiseSample.g * 0.65 + noiseSample.a * 0.35);
    inkMask *= mix(0.52, 0.94, fadeWear);

    return inkMask;
}

void main()
{
    // 1. Early Fog Cutout: skip 100% of texture fetches and lighting on fully fogged distant geometry
    vec3 viewVec = uViewPos - vWorldPos;
    float viewDist = length(viewVec);
    float fogArg = viewDist * uFogDensity;
    float fogFactor = clamp(exp(-(fogArg * fogArg)), 0.0, 1.0);
    if (fogFactor <= 0.003) {
        FragColor = vec4(uFogColor, 1.0);
        return;
    }

    int matId = int(floor(vExtra.x + 0.5));
    float bakedAO = clamp(vExtra.y, 0.0, 1.0);
    float extraParam = vExtra.z;

    vec3 geomN = normalize(vNormal);
    mat3 TBN = buildSafeTBN(geomN, vTangent);
    vec3 V = viewVec / max(viewDist, 0.0001);

    // Distance LOD for normal-map taps: smoothly fades bump strength to 0 past 16.0m, skips taps past 16.5m
    float bumpLod = (viewDist > 16.5) ? 0.0 : (1.0 - smoothstep(11.5, 16.2, viewDist));

    vec3 albedo = vec3(0.5);
    vec3 N = geomN;
    float specStrength = 0.08;
    float shininess = 24.0;
    float metallicTint = 0.0;
    vec3 emissiveRadiance = vec3(0.0);
    bool isPureEmissive = false;

    const float kTexel = 1.0 / 512.0;

    if (matId == MAT_WALLPAPER) {
        vec2 wpUV = vUV * 0.85;
        vec4 wpTex = texture(uTexWallpaper, wpUV);
        vec4 macroN = texture(uTexNoise, vUV * 0.13);
        vec4 midN   = texture(uTexNoise, vUV * 0.41);

        albedo = srgbToLinear(wpTex.rgb);
        if (viewDist <= 16.5) {
            N = sampleHeightNormalFast(uTexWallpaper, wpUV, wpTex.a, kTexel, 2.15 * bumpLod, TBN);
        }

        // Macro aged grime & faint vertical humidity streaks
        vec4 streakN = texture(uTexNoise, vec2(vUV.x * 0.65, vUV.y * 0.09));
        float grime = smoothstep(0.42, 0.85, macroN.r * 0.70 + streakN.g * 0.30);
        albedo *= mix(vec3(1.0), vec3(0.74, 0.69, 0.56), grime * 0.38);

        // Rising dampness & organic mildew watermarks creeping up from baseboard
        float hFloor = extraParam;
        vec4 dampN = texture(uTexNoise, vec2(vUV.x * 0.28, hFloor * 0.45 + 0.17));
        float fbmCreep = dampN.r * 0.58 + midN.g * 0.27 + dampN.b * 0.15;
        float warpedH = hFloor - (fbmCreep - 0.34) * 0.28;
        float dryFactor = smoothstep(0.0, 0.45, warpedH);
        float dampMask = 1.0 - dryFactor;

        float tideDelta = (warpedH - 0.26) * (1.0 / 0.055);
        float tideRing = exp(-(tideDelta * tideDelta)) * smoothstep(0.32, 0.75, fbmCreep);
        float mildewSpecks = smoothstep(0.64, 0.88, midN.b * 0.6 + midN.a * 0.4) * (1.0 - smoothstep(0.0, 0.24, hFloor));

        albedo *= mix(vec3(1.0), vec3(0.36, 0.33, 0.21), dampMask * 0.74);
        albedo *= (1.0 - tideRing * 0.32);
        albedo = mix(albedo, vec3(0.025, 0.028, 0.015), mildewSpecks * 0.55);

        specStrength = mix(0.06, 0.22, dampMask);
        shininess = mix(18.0, 44.0, dampMask);
    }
    else if (matId == MAT_CARPET) {
        vec2 cpUV = vUV * 1.1;
        vec4 cpTex = texture(uTexCarpet, cpUV);
        vec4 puddleMacro = texture(uTexNoise, vUV * 0.105);
        vec4 puddleMid   = texture(uTexNoise, vUV * 0.29);

        albedo = srgbToLinear(cpTex.rgb);

        // Dark soggy damp puddles where uTexNoise.b is high
        float wetSignal = puddleMacro.b * 0.72 + puddleMid.b * 0.28;
        float wetPatch = smoothstep(0.50, 0.77, wetSignal);
        float wetRingDelta = (wetSignal - 0.53) * (1.0 / 0.045);
        float wetEdgeRing = exp(-(wetRingDelta * wetRingDelta)) * 0.25;

        if (viewDist <= 16.5) {
            N = sampleHeightNormalFast(uTexCarpet, cpUV, cpTex.a, kTexel, mix(2.35, 1.05, wetPatch) * bumpLod, TBN);
        }

        albedo *= mix(vec3(1.0), vec3(0.42, 0.39, 0.33), wetPatch);
        albedo *= (1.0 - wetEdgeRing);

        specStrength = mix(0.04, 0.38, wetPatch);
        shininess = mix(10.0, 68.0, wetPatch);
    }
    else if (matId == MAT_CEILING_TILE) {
        vec2 ceilUV = vUV / 0.60;
        vec4 ceilTex = texture(uTexCeiling, ceilUV);
        vec4 ceilMacro = texture(uTexNoise, vUV * 0.085);

        albedo = srgbToLinear(ceilTex.rgb);
        if (viewDist <= 16.5) {
            N = sampleHeightNormalFast(uTexCeiling, ceilUV, ceilTex.a, kTexel, 2.25 * bumpLod, TBN);
        }

        vec2 tileId = floor(ceilUV);
        float tileVar = hash21(tileId);
        albedo *= mix(vec3(0.92, 0.90, 0.84), vec3(1.03, 1.02, 1.00), tileVar);

        float leakStain = smoothstep(0.62, 0.86, ceilMacro.b * 0.65 + ceilMacro.r * 0.35);
        albedo = mix(albedo, albedo * vec3(0.72, 0.65, 0.48), leakStain * 0.45);

        vec2 fuv = fract(ceilUV);
        float edgeDist = min(min(fuv.x, 1.0 - fuv.x), min(fuv.y, 1.0 - fuv.y));
        float isTBar = 1.0 - smoothstep(0.018, 0.024, edgeDist);

        specStrength = mix(0.04, 0.30, isTBar);
        shininess = mix(12.0, 46.0, isTBar);
    }
    else if (matId == MAT_BASEBOARD) {
        vec4 grainN = texture(uTexNoise, vec2(vUV.x * 0.55, vUV.y * 2.4));
        vec4 scuffN = texture(uTexNoise, vUV * 1.35);

        vec3 baseSrgb = vec3(0.20, 0.15, 0.09);
        float woodStreak = sin(vUV.y * 95.0 + grainN.r * 7.0) * 0.5 + 0.5;
        baseSrgb *= (0.86 + 0.24 * woodStreak * grainN.g);

        float bootScuff = smoothstep(0.66, 0.88, scuffN.b) * (1.0 - smoothstep(0.0, 0.09, extraParam));
        baseSrgb = mix(baseSrgb, vec3(0.11, 0.09, 0.06), bootScuff * 0.55);

        albedo = srgbToLinear(baseSrgb);

        if (bumpLod > 0.001) {
            float grooveGrad = cos(vUV.y * 95.0 + grainN.r * 7.0) * 0.16 * bumpLod;
            vec3 localN = normalize(vec3((scuffN.a - 0.5) * 0.18 * bumpLod, -grooveGrad, 1.0));
            N = normalize(TBN * localN);
        }

        specStrength = mix(0.28, 0.10, bootScuff);
        shininess = 40.0;
    }
    else if (matId == MAT_LIGHT_EMISSIVE) {
        int safeMaxIdx = max(uLightCount - 1, 0);
        int lIdx = clamp(int(floor(extraParam + 0.5)), 0, safeMaxIdx);

        vec3 lColor = (uLightCount > 0) ? uLightColor[lIdx] : vec3(1.0, 0.96, 0.86);
        float lIntensity = (uLightCount > 0) ? uLightIntensity[lIdx] : 1.0;
        vec3 fixtureAnchor = (uLightCount > 0) ? uLightPos[lIdx] : vWorldPos;

        vec3 relPos = vWorldPos - fixtureAnchor;
        float localU = dot(relPos, TBN[0]);
        float localV = dot(relPos, TBN[1]);

        // Sample CPU-generated 256x256 Fluorescent Prismatic Diffuser & Bright-Spot Texture (GL_TEXTURE4)
        vec2 lampUV = vec2(localU / 0.30 + 0.5, localV / 1.10 + 0.5);
        vec4 lampTex = texture(uTexLamp, lampUV);
        vec3 lampSpotLin = srgbToLinear(lampTex.rgb);

        // Dual T8 phosphor core boost + K12 micro-pyramid refractive glint from lampTex.a
        float dTubeA = (localU - 0.075) * (1.0 / 0.056);
        float dTubeB = (localU + 0.075) * (1.0 / 0.056);
        float dualTubes = clamp(exp(-(dTubeA * dTubeA)) + exp(-(dTubeB * dTubeB)), 0.0, 1.15);
        float endFade = 1.0 - 0.16 * smoothstep(0.34, 0.55, abs(localV));
        float prismFacet = 0.88 + 0.26 * lampTex.a;

        // Crisp anodized aluminum parabolic louver ribs (cross-baffles + central spine + outer rails)
        float crossCell = abs(fract(localV / 0.078 + 0.5) - 0.5) * 2.0;
        float crossRib = 1.0 - smoothstep(0.08, 0.20, crossCell);
        float centerSpine = 1.0 - smoothstep(0.005, 0.013, abs(localU));
        float outerLouvers = 1.0 - smoothstep(0.004, 0.011, abs(abs(localU) - 0.142));
        float louverMask = clamp(max(crossRib, max(centerSpine, outerLouvers * 0.85)), 0.0, 1.0);

        float invNV = 1.0 - clamp(dot(geomN, V), 0.0, 1.0);
        float bladeSheen = 0.38 + 0.48 * (invNV * invNV);

        float activeGlow = max(lIntensity, 0.06);
        vec3 diffuserHDR = lColor * lampSpotLin * (activeGlow * (1.60 + 1.45 * dualTubes) * endFade * prismFacet);
        vec3 louverHDR   = mix(vec3(0.075, 0.075, 0.070), lColor * (activeGlow * bladeSheen), 0.68);

        emissiveRadiance = mix(diffuserHDR, louverHDR, louverMask * 0.68);
        isPureEmissive = true;
    }
    else if (matId == MAT_METAL_TRIM) {
        vec4 brushN = texture(uTexNoise, vec2(vUV.x * 8.5, vUV.y * 0.65));
        vec4 grimeN = texture(uTexNoise, vUV * 0.45);

        float brushed = 0.88 + 0.22 * (brushN.a * 0.65 + brushN.g * 0.35 - 0.5);
        vec3 steelSrgb = vec3(0.54, 0.55, 0.53) * brushed;

        float seamWave = abs(fract(vUV.x * 1.25 + 0.5) - 0.5) * 2.0;
        float panelSeam = 1.0 - smoothstep(0.012, 0.032, seamWave);
        float grimeMask = smoothstep(0.50, 0.85, grimeN.r);

        steelSrgb *= (1.0 - panelSeam * 0.38);
        steelSrgb = mix(steelSrgb, vec3(0.32, 0.30, 0.26), grimeMask * 0.32);

        albedo = srgbToLinear(steelSrgb);

        if (bumpLod > 0.001) {
            vec3 localN = normalize(vec3(((brushN.a - 0.5) * 0.22 + panelSeam * 0.25) * bumpLod, (grimeN.g - 0.5) * 0.10 * bumpLod, 1.0));
            N = normalize(TBN * localN);
        }

        specStrength = 0.68;
        shininess = 76.0;
        metallicTint = 0.65;
    }
    else if (matId == MAT_HAZARD_STRIPE) {
        vec4 wearN  = texture(uTexNoise, vUV * 0.85);
        vec4 microN = texture(uTexNoise, vUV * 3.4);

        float stripeCoord = (vUV.x + vUV.y) * 3.6;
        float stripeWave = abs(fract(stripeCoord) - 0.5) * 2.0;
        float aa = max(fwidth(stripeCoord) * 1.5, 0.015);
        float yellowMask = smoothstep(0.5 - aa, 0.5 + aa, stripeWave);

        vec3 cautionYellow = vec3(0.84, 0.65, 0.14);
        vec3 cautionBlack  = vec3(0.14, 0.14, 0.13);
        vec3 primerGrey    = vec3(0.42, 0.41, 0.39);

        vec3 paintSrgb = mix(cautionBlack, cautionYellow, yellowMask);

        float chipMask = smoothstep(0.66, 0.86, wearN.b * 0.65 + microN.a * 0.35);
        float scuffDirt = smoothstep(0.45, 0.82, wearN.r);

        paintSrgb = mix(paintSrgb, primerGrey, chipMask * 0.60);
        paintSrgb *= mix(1.0, 0.62, scuffDirt * 0.55);

        albedo = srgbToLinear(paintSrgb);

        if (bumpLod > 0.001) {
            float chipStep = ((microN.a - 0.5) * 0.30 - chipMask * 0.25) * bumpLod;
            N = normalize(TBN * normalize(vec3(chipStep, chipStep * 0.6, 1.0)));
        }

        specStrength = mix(0.26, 0.08, chipMask);
        shininess = mix(34.0, 14.0, chipMask);
    }
    else {
        // MAT_WALL_MARKING (7)
        if (extraParam < 1.5) {
            // 7a. Faded Explorer Survey Stencil Plaque (vUV in [0, 1] x [0, 1])
            vec2 wpUV = vUV * 0.85;
            vec4 wpBase = texture(uTexWallpaper, wpUV);
            vec4 plaqueN = texture(uTexNoise, vUV * 1.15);

            vec2 p = clamp(vUV, 0.0, 1.0);
            float cardBorder = 1.0 - smoothstep(0.45, 0.495, max(abs(p.x - 0.5), abs(p.y - 0.5)));
            vec3 cardSrgb = mix(wpBase.rgb, vec3(0.76, 0.70, 0.46), cardBorder * 0.78);
            cardSrgb *= (0.90 + 0.14 * plaqueN.r);

            float stencilInk = evalSurveyStencilMask(p, plaqueN);
            vec3 inkSrgb = vec3(0.12, 0.11, 0.09);
            vec3 finalSrgb = mix(cardSrgb, inkSrgb, stencilInk);

            albedo = srgbToLinear(finalSrgb);
            if (viewDist <= 16.5) {
                N = sampleHeightNormalFast(uTexWallpaper, wpUV, wpBase.a, kTexel, 1.25 * bumpLod, TBN);
            }
            specStrength = mix(0.08, 0.03, stencilInk);
            shininess = 18.0;
        }
        else if (extraParam < 2.5) {
            // 7b. Eerie Frosted Gap Behind Ajar Inspection Door (blazing HDR cyan-teal vertical shaft)
            vec4 frostN = texture(uTexNoise, vec2(vUV.x * 2.2, vUV.y * 0.85));
            vec4 driftN = texture(uTexNoise, vec2(vUV.x * 0.7, vUV.y * 0.35 + uTime * 0.012));

            vec3 cyanCore = vec3(0.28, 0.92, 0.86);
            vec3 deepTeal = vec3(0.10, 0.46, 0.52);

            float blindBands = 0.76 + 0.24 * sin(vWorldPos.y * 26.0 + frostN.g * 1.8);
            float vertShaft = 0.68 + 0.38 * sin(clamp(vUV.y, 0.0, 1.0) * 3.14159);
            float slowBreath = 0.96 + 0.04 * sin(uTime * 1.15 + vWorldPos.y * 1.4);
            float frostCaustic = 0.84 + 0.28 * (frostN.r * 0.6 + driftN.b * 0.4);

            emissiveRadiance = mix(deepTeal, cyanCore, 0.78) * (2.25 * blindBands * vertShaft * slowBreath * frostCaustic);
            isPureEmissive = true;
        }
        else {
            // 7c. Interior Frosted Observation Window (vertical wired/ribbed frosted glass + uncanny dim warm-greenish room glow)
            vec2 p = clamp(vUV, 0.0, 1.0);
            vec4 frostFine = texture(uTexNoise, vec2(vUV.x * 3.2, vUV.y * 2.4));
            vec4 grimeLow  = texture(uTexNoise, vUV * 0.65 + vec2(0.31, 0.17));

            // Vertical reeded/ribbed industrial privacy glass + embedded Georgian wire-mesh grid
            float ribFract = fract(vUV.x * 18.0);
            float ribAngle = ribFract * 6.2831853;
            float ribWave  = sin(ribAngle);
            float ribRidge = 0.86 + 0.14 * cos(ribAngle);

            float wireX = 1.0 - smoothstep(0.022, 0.062, abs(ribFract - 0.5));
            float wireY = 1.0 - smoothstep(0.026, 0.070, abs(fract(vUV.y * 12.0) - 0.5));
            float wireMesh = clamp(max(wireX, wireY * 0.85), 0.0, 1.0);

            // Dark rubber glazing seal around perimeter + settled sill condensation grime
            float edgeDist = min(min(p.x, 1.0 - p.x), min(p.y, 1.0 - p.y));
            float rubberGasket = 1.0 - smoothstep(0.016, 0.032, edgeDist);
            float cornerGrime = (1.0 - smoothstep(0.04, 0.28, edgeDist)) * (0.45 + 0.55 * grimeLow.r);
            float sillDamp = (1.0 - smoothstep(0.0, 0.22, p.y)) * grimeLow.b * 0.45;

            // Optical refraction through vertical glass flutes + acid-etched frosting
            vec2 bgUV = p + vec2(ribWave * 0.018 + (frostFine.g - 0.5) * 0.024, (frostFine.r - 0.5) * 0.020);

            // Unreachable sealed room illumination: uncanny dim warm-greenish fluorescent glow from above
            vec3 sealedDeep = vec3(0.035, 0.058, 0.034);
            vec3 sealedGlow = vec3(0.24, 0.34, 0.17);
            vec3 sealedLamp = vec3(0.46, 0.55, 0.30);

            float ceilingFalloff = smoothstep(0.04, 0.94, bgUV.y);
            float lampDx = (bgUV.x - 0.46) * (1.0 / 0.28);
            float lampDy = (bgUV.y - 0.86) * (1.0 / 0.16);
            float distantLamp = exp(-(lampDx * lampDx + lampDy * lampDy));

            vec3 backRoomLight = mix(sealedDeep, sealedGlow, ceilingFalloff) + sealedLamp * (distantLamp * 0.52);

            // Faint heavily-blurred vertical shadow shape standing motionless deep inside the unreachable room
            float sway = 0.005 * sin(uTime * 0.38);
            float colDx = (bgUV.x - (0.64 + sway)) * (1.0 / 0.088);
            float torsoShadow = exp(-(colDx * colDx)) * smoothstep(0.62, 0.10, bgUV.y);
            float topDx = (bgUV.x - (0.64 + sway)) * (1.0 / 0.048);
            float topDy = (bgUV.y - 0.60) * (1.0 / 0.105);
            float upperShadow = exp(-(topDx * topDx + topDy * topDy));
            float distantMullion = (1.0 - smoothstep(0.025, 0.075, abs(bgUV.x - 0.24))) * 0.22;
            float silhouette = clamp(max(torsoShadow * 0.85, upperShadow * 0.78) * 0.38 + distantMullion, 0.0, 0.45);

            float slowHum = 0.97 + 0.03 * sin(uTime * 1.65);
            float frostScatter = 0.86 + 0.22 * (frostFine.a * 0.5 + grimeLow.g * 0.5);
            float transmission = (1.0 - rubberGasket) * (1.0 - wireMesh * 0.58) * (1.0 - cornerGrime * 0.42 - sillDamp);

            // Soft backlit glow + front-surface corridor reflections on the vertical glass flutes
            emissiveRadiance = backRoomLight * ((1.0 - silhouette) * ribRidge * frostScatter * slowHum * transmission * 1.15);

            vec3 glassFrontSrgb = mix(vec3(0.16, 0.20, 0.16), vec3(0.07, 0.07, 0.065), rubberGasket);
            glassFrontSrgb = mix(glassFrontSrgb, vec3(0.10, 0.11, 0.09), wireMesh * 0.55 + cornerGrime * 0.35);
            albedo = srgbToLinear(glassFrontSrgb);

            if (bumpLod > 0.001) {
                float fluteSlope = ribWave * 0.34 * (1.0 - rubberGasket) * bumpLod;
                float etchBump = (frostFine.a - 0.5) * 0.10 * bumpLod;
                N = normalize(TBN * normalize(vec3(fluteSlope + etchBump, etchBump, 1.0)));
            }

            specStrength = mix(0.56, 0.08, rubberGasket);
            shininess = mix(88.0, 18.0, rubberGasket);
            isPureEmissive = false;
        }
    }

    vec3 litColor = vec3(0.0);

    if (isPureEmissive) {
        litColor = emissiveRadiance;
    } else {
        vec3 ambient = vec3(0.035, 0.032, 0.022) * bakedAO * albedo;
        vec3 directAccum = vec3(0.0);

        vec3 specTint = mix(vec3(1.0), albedo * 2.2 + vec3(0.15), metallicTint);
        float lightAO = mix(bakedAO, 1.0, 0.65);
        float ceilingUp = clamp(-N.y, 0.0, 1.0);

        const float kMaxLightRadiusSq = 196.0; // 14.0m * 14.0m
        const float kInvMaxRadiusSq   = 1.0 / 196.0;

        int activeLights = clamp(uLightCount, 0, 32);
        for (int i = 0; i < activeLights; ++i) {
            int mode = uLightMode[i];

            // Analytical Linear Tube Area-Light Closest Point (1.00m tube span along uLightAxis[i])
            vec3 lightSamplePos = uLightPos[i];
            if (mode != 3) {
                float tubeProj = clamp(dot(vWorldPos - lightSamplePos, uLightAxis[i]), -0.50, 0.50);
                lightSamplePos += uLightAxis[i] * tubeProj;
            }

            vec3 toLight = lightSamplePos - vWorldPos;
            float dSq = dot(toLight, toLight);
            if (dSq >= kMaxLightRadiusSq) {
                continue;
            }

            float invD = inversesqrt(max(dSq, 0.0001));
            float d = dSq * invD;
            vec3 L = toLight * invD;

            // Smooth radius windowing + physical linear/quadratic attenuation
            float ratio2 = dSq * kInvMaxRadiusSq;
            float window = clamp(1.0 - ratio2 * ratio2, 0.0, 1.0);
            window *= window;

            float physAtten = window / (1.0 + uLightAtten[i].x * d + uLightAtten[i].y * dSq);

            float fixtureShape = 1.0;
            float rawNdotL = dot(N, L);
            float diffTerm = 0.0;

            if (mode == 3) {
                diffTerm = clamp((rawNdotL + 0.30) * (1.0 / 1.30), 0.0, 1.0);
                fixtureShape = 1.15;
            } else {
                float downCos = clamp(-L.y, 0.0, 1.0);
                float downShape = downCos * (0.85 + 0.15 * downCos);
                fixtureShape = mix(0.68, 1.34, downShape);

                float wrapped = clamp((rawNdotL + 0.36) * (1.0 / 1.36), 0.0, 1.0);
                diffTerm = max(wrapped, 0.28 * ceilingUp);
            }

            // CPU already animates uLightIntensity[i] per frame (zero per-pixel sin() inside light loop)
            vec3 radiance = uLightColor[i] * (uLightIntensity[i] * physAtten * fixtureShape * 2.18);

            // Blinn-Phong specular highlight gated smoothly against backfaces
            float specFactor = 0.0;
            float specGate = smoothstep(-0.08, 0.22, rawNdotL);
            if (specGate > 0.0 && specStrength > 0.001) {
                vec3 H = normalize(L + V);
                float NdotH = max(dot(N, H), 0.0);
                specFactor = pow(NdotH, shininess) * specStrength * specGate;
            }

            directAccum += (albedo * diffTerm + specTint * specFactor) * (radiance * lightAO);
        }

        litColor = ambient + directAccum + emissiveRadiance;
    }

    vec3 finalHdr = mix(uFogColor, litColor, fogFactor);
    FragColor = vec4(max(finalHdr, vec3(0.0)), 1.0);
}
