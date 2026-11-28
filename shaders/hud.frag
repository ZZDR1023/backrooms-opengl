#version 330 core

// Branchless alpha-blended HUD & minimap fragment shader.
noperspective in vec4 vColor;
out vec4 FragColor;

void main()
{
    FragColor = vColor;
}
