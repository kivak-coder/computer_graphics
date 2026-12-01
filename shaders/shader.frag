#version 450

layout(location = 0) in vec3 fragPosition;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragUV;
layout(location = 3) in vec4 fragShadowPosition;
layout(set = 0, binding = 3) uniform sampler2DShadow shadowMap;
layout(set = 1, binding = 1) uniform sampler2D albedoTexture;

layout(push_constant) uniform TexturePush {
    float time;
    uint enabled;
} effect;
layout(location = 0) out vec4 outColor;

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

vec3 sampleAlbedo() {
    if (object.solidColor.a > 0.5) {
        return object.solidColor.rgb;
    }
    vec3 albedo = texture(albedoTexture, fragUV).rgb;
    if (effect.enabled != 0u) {
        float angle = 0.45 * effect.time;
        float c = cos(angle), s = sin(angle);
        mat2 rotation = mat2(c, s, -s, c);
        vec2 drift = 0.045 * vec2(sin(0.9 * effect.time), cos(0.7 * effect.time));
        // Keep the rotated UVs inside the image, including near the corners.
        vec2 floatingUV = rotation * ((fragUV - 0.5) * 0.62) + 0.5 + drift;
        vec3 floatingColor = texture(albedoTexture, floatingUV).rgb;
        float tintWeight = 0.5 + 0.5 * sin(0.8 * effect.time);
        vec3 tint = mix(vec3(1.0), vec3(0.82, 0.92, 1.0), tintWeight);
        albedo = mix(albedo, floatingColor * tint, 0.4);
    }
    return albedo;
}

float sunVisibility(vec4 shadowPosition) {
    vec3 lightNdc = shadowPosition.xyz / shadowPosition.w;
    vec2 uv = lightNdc.xy * 0.5 + 0.5;
    if (lightNdc.z < 0.0 || lightNdc.z >= 1.0 ||
        any(lessThan(uv, vec2(0.0))) || any(greaterThanEqual(uv, vec2(1.0)))) {
        return 1.0;
    }
    return texture(shadowMap, vec3(uv, lightNdc.z));
}

void main() {
    vec3 N = safeNormalize(fragNormal);
    vec3 V = scene.viewDirection.w > 0.5 ? scene.viewDirection.xyz
                                         : safeNormalize(scene.cameraPos.xyz - fragPosition);
    vec3 albedo = sampleAlbedo();
    vec3 result = scene.ambient.rgb * scene.ambient.w * albedo;
    if (scene.dirColorIntensity.w > 0.0) {
        vec3 sunColor = scene.dirColorIntensity.rgb * scene.dirColorIntensity.w;
        result += sunVisibility(fragShadowPosition) * blinnPhong(N, -scene.dirDirection.xyz, V, sunColor, albedo);
    }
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
