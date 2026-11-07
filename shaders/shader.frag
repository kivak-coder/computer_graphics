#version 450

layout(location = 0) in vec3 fragPosition;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragUV;
layout(set = 1, binding = 1) uniform sampler2D albedoTexture;

layout(push_constant) uniform TexturePush {
    float time;
    uint enabled;
} effect;
layout(location = 0) out vec4 outColor;

layout(std140, set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    vec4 cameraPos, ambient, dirDirection, dirColorIntensity;
    ivec4 lightCounts;
    vec4 viewDirection;
} scene;

layout(std140, set = 1, binding = 0) uniform ModelUBO {
    mat4 model;
    vec4 specularShininess;
} object;

struct PointLight {
    vec4 position, colorIntensity;
};

struct SpotLight {
    vec4 position, direction, colorIntensity, angles;
};

layout(std430, set = 0, binding = 1) readonly buffer PointBuffer {
    PointLight pointLights[];
};

layout(std430, set = 0, binding = 2) readonly buffer SpotBuffer {
    SpotLight spotLights[];
};

vec3 safeNormalize(vec3 v) {
    return v * inversesqrt(max(dot(v, v), 1e-8));
}

vec3 blinnPhong(vec3 N, vec3 L, vec3 V, vec3 lightColor, vec3 albedo) {
    float diff = max(dot(N, L), 0.0);
    vec3 H = safeNormalize(L + V);
    float spec = diff > 0.0 ? pow(max(dot(N, H), 0.0), object.specularShininess.w) : 0.0;
    return (diff * albedo + spec * object.specularShininess.rgb) * lightColor;
}

void main() {
    vec3 N = safeNormalize(fragNormal);
    vec3 V = scene.viewDirection.w > 0.5 ? scene.viewDirection.xyz
                                         : safeNormalize(scene.cameraPos.xyz - fragPosition);
    vec3 albedo = texture(albedoTexture, fragUV).rgb;
    if (effect.enabled != 0u) {
        vec2 uv2 = fragUV * 2.0 + vec2(0.15 * effect.time, 0.0);
        vec3 second = texture(albedoTexture, uv2).rgb;
        float wave = 0.5 + 0.5 * sin(6.2831853 * fragUV.y - 2.0 * effect.time);
        vec3 tint = mix(vec3(1.0), vec3(0.55, 0.80, 1.0), wave);
        albedo = mix(albedo, second, 0.35) * tint;
    }
    vec3 result = scene.ambient.rgb * scene.ambient.w * albedo;
    result += blinnPhong(N, -scene.dirDirection.xyz, V,
                         scene.dirColorIntensity.rgb * scene.dirColorIntensity.w, albedo);
    for (int i = 0; i < scene.lightCounts.x; ++i) {
        vec3 delta = pointLights[i].position.xyz - fragPosition;
        vec3 L = safeNormalize(delta);
        float attenuation = 1.0 / max(dot(delta, delta), 0.0001);
        vec4 c = pointLights[i].colorIntensity;
        result += blinnPhong(N, L, V, c.rgb * c.w, albedo) * attenuation;
    }
    for (int i = 0; i < scene.lightCounts.y; ++i) {
        vec3 delta = spotLights[i].position.xyz - fragPosition;
        vec3 L = safeNormalize(delta);
        float attenuation = 1.0 / max(dot(delta, delta), 0.0001);
        float theta = dot(-L, spotLights[i].direction.xyz);
        float inner = spotLights[i].angles.x, outer = spotLights[i].angles.y;
        float cone = inner > outer ? smoothstep(outer, inner, theta) : step(outer, theta);
        vec4 c = spotLights[i].colorIntensity;
        result += blinnPhong(N, L, V, c.rgb * c.w, albedo) * attenuation * cone;
    }
    outColor = vec4(result, 1.0);
}
