#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

layout(location = 0) out vec3 fragPosition;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragUV;
layout(location = 3) out vec4 fragShadowPosition;

layout(std140, set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 lightViewProj;
    vec4 cameraPos, ambient, dirDirection, dirColorIntensity;
    ivec4 lightCounts;
    vec4 viewDirection;
} scene;

layout(std140, set = 1, binding = 0) uniform ModelUBO {
    mat4 model;
    vec4 specularShininess;
    vec4 solidColor;
} object;

void main() {
    vec4 worldPosition = object.model * vec4(inPosition, 1.0);
    fragPosition = worldPosition.xyz;
    fragNormal = transpose(inverse(mat3(object.model))) * inNormal;
    fragUV = inUV;
    fragShadowPosition = scene.lightViewProj * worldPosition;
    gl_Position = scene.viewProj * worldPosition;
}
