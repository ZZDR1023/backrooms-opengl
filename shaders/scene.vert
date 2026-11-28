#version 330 core

layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aUV;
layout (location = 3) in vec3 aTangent;
layout (location = 4) in vec3 aExtra;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUV;
out vec3 vTangent;
out vec3 vExtra;

void main()
{
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vWorldPos = worldPos.xyz;

    // 3x3 normal matrix avoids full 4x4 matrix inversion per vertex
    mat3 model3 = mat3(uModel);
    mat3 normalMatrix = transpose(inverse(model3));
    vNormal = normalize(normalMatrix * aNormal);
    vTangent = model3 * aTangent;

    vUV = aUV;
    vExtra = aExtra;

    gl_Position = uProj * uView * worldPos;
}
