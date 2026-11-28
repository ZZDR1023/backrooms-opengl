#version 330 core

in vec2 vUV;
out vec4 FragColor;

uniform sampler2D uSceneTex;
uniform vec2 uResolution;
uniform float uTime;

vec3 extractBrightHighlight(vec3 hdr)
{
    float lum = dot(hdr, vec3(0.2126, 0.7152, 0.0722));
    // Strictly isolate HDR highlights above 1.05 with a tight soft knee so walls never blur
    const float threshold = 1.05;
    const float knee = 0.16;
    float soft = clamp(lum - threshold + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) * (1.0 / (4.0 * knee + 0.0001));
    float contribution = max(lum - threshold, soft) / max(lum, 0.0001);
    return hdr * max(contribution, 0.0);
}

vec3 acesToneMap(vec3 x)
{
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float hash12(vec2 p)
{
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

void main()
{
    vec2 safeRes = max(uResolution, vec2(1.0));
    vec2 texel = 1.0 / safeRes;
    vec2 centered = vUV - vec2(0.5);

    // 1. Subtle radial lens chromatic aberration near screen corners (<= 1.2px at corners)
    float r2 = dot(centered, centered);
    vec2 caShift = centered * (r2 * 2.2) * texel;
    vec2 uvR = clamp(vUV + caShift, vec2(0.0005), vec2(0.9995));
    vec2 uvB = clamp(vUV - caShift, vec2(0.0005), vec2(0.9995));

    vec3 sceneCenter = texture(uSceneTex, vUV).rgb;
    vec3 hdrColor = vec3(
        texture(uSceneTex, uvR).r,
        sceneCenter.g,
        texture(uSceneTex, uvB).b
    );

    // 2. Fast 4-tap diagonal bilinear HDR highlight bloom (±2.25 * texel straddles 4 texels each = 16-texel footprint)
    vec2 diag = texel * 2.25;
    vec3 bNE = extractBrightHighlight(texture(uSceneTex, clamp(vUV + vec2( diag.x,  diag.y), vec2(0.001), vec2(0.999))).rgb);
    vec3 bNW = extractBrightHighlight(texture(uSceneTex, clamp(vUV + vec2(-diag.x,  diag.y), vec2(0.001), vec2(0.999))).rgb);
    vec3 bSE = extractBrightHighlight(texture(uSceneTex, clamp(vUV + vec2( diag.x, -diag.y), vec2(0.001), vec2(0.999))).rgb);
    vec3 bSW = extractBrightHighlight(texture(uSceneTex, clamp(vUV + vec2(-diag.x, -diag.y), vec2(0.001), vec2(0.999))).rgb);

    vec3 bloom = (extractBrightHighlight(sceneCenter) + bNE + bNW + bSE + bSW) * 0.20;
    hdrColor += bloom * 0.44;

    // 3. Subtle warm-liminal institutional color balance (preserves cold cyan-teal & greenish anomaly tones)
    hdrColor *= vec3(1.022, 1.006, 0.962);

    // 4. ACES filmic tone mapping + gamma correction
    vec3 ldr = acesToneMap(max(hdrColor, vec3(0.0)));
    ldr = pow(max(ldr, vec3(0.0)), vec3(1.0 / 2.2));

    // 5. Gentle camcorder optical vignette
    float aspect = safeRes.x / safeRes.y;
    vec2 vigVec = centered * vec2(mix(1.0, aspect * 0.62, 0.35), 1.0);
    float vigDist = length(vigVec);
    float vignette = 1.0 - smoothstep(0.30, 0.88, vigDist) * 0.26;
    ldr *= vignette;

    // 6. Ultra-subtle 24fps camcorder film grain (0.012 amplitude, strictly NO flashes or strobing)
    float tapeFrame = mod(floor(uTime * 24.0), 1024.0);
    float noiseVal = hash12(gl_FragCoord.xy + vec2(tapeFrame * 17.13, tapeFrame * 31.71));
    float midtoneWeight = 0.45 + 0.55 * (1.0 - dot(ldr, vec3(0.299, 0.587, 0.114)));
    ldr += (noiseVal - 0.5) * 2.0 * 0.012 * midtoneWeight;

    FragColor = vec4(clamp(ldr, 0.0, 1.0), 1.0);
}
