#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;

layout(location = 0) out vec3 fragColor;

// Наш Uniform Buffer (Матрицы)
layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
    vec3 uiColor; // Цвет из интерфейса
} ubo;

void main() {
    // Переводим локальные координаты в экранные
    gl_Position = ubo.proj * ubo.view * ubo.model * vec4(inPosition, 1.0);
    
    // Передаем цвет вершины во фрагментный шейдер
    fragColor = inColor; 
}