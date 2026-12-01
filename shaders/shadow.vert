#version 450

layout(location = 0) in vec3 inPosition;

layout(std140, set = 0, binding = 0) uniform ShadowUBO {
    mat4 lightViewProj;
} shadow;

layout(std140, set = 1, binding = 0) uniform ModelUBO {
    mat4 model;
} object;

void main() {
    gl_Position = shadow.lightViewProj * object.model * vec4(inPosition, 1.0);
}
