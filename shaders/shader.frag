#version 450

layout(location = 0) in vec3 fragColor;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
    vec3 uiColor;
} ubo;

void main() {
    // Умножаем процедурный цвет вершины на цвет из UI (Задание 5)
    outColor = vec4(fragColor * ubo.uiColor, 1.0);
} 