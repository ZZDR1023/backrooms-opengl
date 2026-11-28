#version 330 core

// Zero-stall 2D screen-space HUD & cached architectural minimap vertex shader.
// Transforms top-left pixel coordinates to clip space using reciprocal screen scale.
layout (location = 0) in vec2 aPos;
layout (location = 1) in vec4 aColor;

uniform vec2 uScreenSize;

noperspective out vec4 vColor;

void main()
{
    vec2 invScreen = 2.0 / max(uScreenSize, vec2(1.0));
    gl_Position = vec4(
        aPos.x * invScreen.x - 1.0,
        1.0 - aPos.y * invScreen.y,
        0.0,
        1.0
    );
    vColor = aColor;
}
