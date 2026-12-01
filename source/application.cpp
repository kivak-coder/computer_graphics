#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include "application.hpp"
#include <imgui.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <vector>
#include <cmath>
#include <fstream>
#include <iostream>
#include <cstring>
#include <memory>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace application {

struct Vertex {
    glm::vec3 pos;
    glm::vec3 normal;
    glm::vec2 uv;
};

struct alignas(16) SceneUBO {
    glm::mat4 viewProj;
    glm::mat4 lightViewProj;
    glm::vec4 cameraPos, ambient, dirDirection, dirColorIntensity;
    glm::ivec4 lightCounts;
    glm::vec4 viewDirection;
};

struct alignas(16) ShadowUBO {
    glm::mat4 lightViewProj;
};

struct alignas(16) ModelUBO {
    glm::mat4 model;
    glm::vec4 specularShininess;
    glm::vec4 solidColor;
};

struct alignas(16) PointLight {
    glm::vec4 position, colorIntensity;
};
struct alignas(16) SpotLight {
    glm::vec4 position, direction, colorIntensity, angles;
};

struct Buffer {
    VkBuffer handle = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

struct Texture {
    VkImage image{};
    VmaAllocation allocation{};
    VkImageView view{};
};

constexpr uint32_t materialCount = 2;
constexpr const char* textureFiles[materialCount] = {"textures/quokka.jpg", "textures/yarn.jpg"};
const char* const textureNames[materialCount] = {"Quokka", "Yarn"};
constexpr VkFormat textureFormat = VK_FORMAT_R8G8B8A8_SRGB;
Texture textures[materialCount]{};
VkSampler textureSampler{};
int selectedMaterial = 0;
bool animateTexture = false;

struct TexturePush {
    float time;
    uint32_t enabled;
} texturePush{};

static_assert(sizeof(TexturePush) == 8);

constexpr uint32_t modelCount = 2;
constexpr uint32_t cylinderIndex = 0;
constexpr uint32_t floorIndex = 1;
VkDeviceSize modelStride = 0;

Buffer vertexBuffer, indexBuffer, sceneBuffer, shadowBuffer, modelBuffer, pointBuffer, spotBuffer;
VkDescriptorSetLayout layouts[2]{};
constexpr uint32_t shadowSetIndex = 1 + materialCount;
constexpr uint32_t descriptorSetCount = shadowSetIndex + 1;
VkDescriptorSet sets[descriptorSetCount]{};
VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
VkPipeline shadowPipeline = VK_NULL_HANDLE;
constexpr VkExtent2D shadowExtent{4096, 4096};
constexpr VkImageLayout shadowWriteLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
constexpr VkImageLayout shadowReadLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
Texture shadowMap{};
VkFormat shadowFormat = VK_FORMAT_UNDEFINED;
VkSampler shadowSampler = VK_NULL_HANDLE;
bool shadowMapReadable = false;
float shadowHalfExtent = 10.0f;
float shadowBias = 1.0f;
std::vector<Vertex> vertices;
std::vector<uint32_t> indices;
uint32_t index_count = 0;
constexpr uint32_t floorIndexCount = 6;
std::vector<PointLight> pointLights;
std::vector<SpotLight> spotLights;
float position[3]{}, rotation[3]{}, scale[3]{1, 1, 1};
glm::vec3 specularColor(1.0f);
float shininess = 32.0f;
glm::vec3 cameraPos(0, 3, 8), ambientColor(1), dirDirection(-1, -1, -1), dirColor(1);
float cameraYaw = -90, cameraPitch = -20, cameraFov = 45, ambientIntensity = 0.2f, dirIntensity = 1.0f;
int projection_mode = 0;
int light_mode = 0;
bool is_paused = true;
float anim_speed = 1, anim_radius = 2;
double anim_time = 0, last_frame_time = -1;

auto& ctx = graphics::internal::context;

void check(VkResult result, const char* message) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(message) + ": " + std::to_string(result));
}
void destroyBuffer(Buffer& b) {
    if (b.handle)
        vmaDestroyBuffer(ctx.allocator, b.handle, b.allocation);
    b = {};
}

void createBuffer(Buffer& b, VkDeviceSize size, VkBufferUsageFlags usage, bool deviceLocal = false) {
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo alloc{};
    if (deviceLocal) {
        alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        alloc.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    } else {
        alloc.usage = VMA_MEMORY_USAGE_AUTO;
        alloc.flags =
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    }
    VmaAllocationInfo mapped{};
    check(vmaCreateBuffer(ctx.allocator, &info, &alloc, &b.handle, &b.allocation, &mapped), "Create buffer");
    b.mapped = mapped.pMappedData;
    b.size = size;
    if (!deviceLocal && !b.mapped)
        throw std::runtime_error("Buffer not mapped");
}

void upload(Buffer& b, const void* data, size_t bytes, VkDeviceSize offset = 0) {
    if (!bytes)
        return;
    if (offset > b.size || bytes > b.size - offset) {
        throw std::runtime_error("Buffer overflow");
    }
    memcpy(static_cast<char*>(b.mapped) + offset, data, bytes);
    check(vmaFlushAllocation(ctx.allocator, b.allocation, offset, bytes), "Flush buffer");
}

void writeDescriptor(VkDescriptorSet set, uint32_t binding, VkDescriptorType type, const Buffer& b) {
    const VkDeviceSize range = type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ? sizeof(ModelUBO) : b.size;
    VkDescriptorBufferInfo info{b.handle, 0, range};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = type;
    write.pBufferInfo = &info;
    vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);
}

void ensureStorage(Buffer& b, VkDeviceSize required, uint32_t binding) {
    if (required <= b.size)
        return;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.physical_device, &props);
    VkDeviceSize limit = props.limits.maxStorageBufferRange;
    if (required > limit)
        throw std::runtime_error("Too many lights");
    Buffer replacement;
    createBuffer(replacement, std::min(limit, std::max(required, b.size * 2)),
                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    writeDescriptor(sets[0], binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, replacement);
    destroyBuffer(b);
    b = replacement;
}

VkShaderModule loadShader(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::runtime_error(std::string("Cannot open ") + path);
    std::streamoff size = file.tellg();
    if (size <= 0 || static_cast<size_t>(size) % 4)
        throw std::runtime_error("Invalid SPIR-V size");
    std::vector<uint32_t> code(static_cast<size_t>(size) / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(size)))
        throw std::runtime_error("Cannot read shader");
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = code.size() * 4;
    info.pCode = code.data();
    VkShaderModule module = VK_NULL_HANDLE;
    check(vkCreateShaderModule(ctx.device, &info, nullptr, &module), "Create shader module");
    return module;
}

void generateCylinder() {
    constexpr int segments = 50;
    constexpr float radius = 1, halfH = 1, pi = 3.14159265f;
    vertices.clear();
    indices.clear();
    for (int i = 0; i <= segments; ++i) {
        const float u = float(i) / segments;
        const float angle = 2 * pi * float(i % segments) / segments;
        const float x = radius * std::cos(angle), z = radius * std::sin(angle);
        const glm::vec3 normal = glm::normalize(glm::vec3(x, 0, z));
        vertices.push_back({{x, halfH, z}, normal, {u, 0}});
        vertices.push_back({{x, -halfH, z}, normal, {u, 1}});
    }

    for (int i = 0; i < segments; ++i) {
        uint32_t t = i * 2, b = t + 1;
        indices.insert(indices.end(), {t, t + 2, b, t + 2, b + 2, b});
    }

    for (int side : {1, -1}) {
        float y = side * halfH;
        const glm::vec3 normal(0, float(side), 0);
        const auto center = static_cast<uint32_t>(vertices.size());
        vertices.push_back({{0, y, 0}, normal, {0.5f, 0.5f}});
        const uint32_t start = center + 1;

        for (int i = 0; i < segments; ++i) {
            const float angle = 2 * pi * static_cast<float>(i) / segments;
            const float x = radius * std::cos(angle), z = radius * std::sin(angle);
            vertices.push_back({{x, y, z}, normal, {0.5f + x / (2 * radius), 0.5f + z / (2 * radius)}});
        }
        for (int i = 0; i < segments; ++i) {
            const uint32_t a = start + i, b = start + (i + 1) % segments;
            if (side > 0)
                indices.insert(indices.end(), {center, b, a});
            else
                indices.insert(indices.end(), {center, a, b});
        }
    }
    index_count = static_cast<uint32_t>(indices.size());
}

void appendFloor() {
    constexpr float halfSize = 6.0f;
    const glm::vec3 normal(0, 1, 0);
    const auto first = static_cast<uint32_t>(vertices.size());
    vertices.insert(vertices.end(), {
        {{-halfSize, 0, -halfSize}, normal, {0, 0}},
        {{-halfSize, 0, halfSize}, normal, {0, 1}},
        {{halfSize, 0, halfSize}, normal, {1, 1}},
        {{halfSize, 0, -halfSize}, normal, {1, 0}},
    });
    indices.insert(indices.end(), {first, first + 1, first + 2, first, first + 2, first + 3});
}

void recordTextureUpload(VkCommandBuffer cmd, VkBuffer staging, VkDeviceSize offset, Texture& texture,
                         VkExtent3D extent) {
    VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = textureFormat;
    image.extent = extent;
    image.mipLevels = image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo memory{};
    memory.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    memory.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    check(vmaCreateImage(ctx.allocator, &image, &memory, &texture.image, &texture.allocation, nullptr),
          "Create texture image");

    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = texture.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = textureFormat;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    check(vkCreateImageView(ctx.device, &view, nullptr, &texture.view), "Create texture view");

    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = texture.image;
    barrier.subresourceRange = view.subresourceRange;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                         nullptr, 0, nullptr, 1, &barrier);

    VkBufferImageCopy copy{};
    copy.bufferOffset = offset;
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = extent;
    vkCmdCopyBufferToImage(cmd, staging, texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
                         nullptr, 0, nullptr, 1, &barrier);
}

void uploadAssets() {
    const size_t vertexBytes = vertices.size() * sizeof(Vertex);
    const size_t indexBytes = indices.size() * sizeof(uint32_t);
    size_t totalBytes = vertexBytes + indexBytes;

    struct Decoded {
        std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels{nullptr, stbi_image_free};
        VkExtent3D extent{};
        size_t bytes{}, offset{};
    } decoded[materialCount];

    for (uint32_t i = 0; i < materialCount; ++i) {
        int width = 0, height = 0;
        auto& image = decoded[i];
        image.pixels.reset(stbi_load(textureFiles[i], &width, &height, nullptr, STBI_rgb_alpha));
        if (!image.pixels) {
            throw std::runtime_error(std::string("Cannot load texture: ") + textureFiles[i]);
        }
        image.extent = {uint32_t(width), uint32_t(height), 1};
        image.bytes = size_t(width) * height * 4;
        image.offset = totalBytes;
        totalBytes += image.bytes;
    }

    struct UploadResources {
        Buffer staging;
        VkCommandPool pool{};
        VkFence fence{};
        ~UploadResources() {
            if (fence)
                vkDestroyFence(ctx.device, fence, nullptr);
            if (pool)
                vkDestroyCommandPool(ctx.device, pool, nullptr);
            destroyBuffer(staging);
        }
    } transfer;

    createBuffer(transfer.staging, totalBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    upload(transfer.staging, vertices.data(), vertexBytes);
    upload(transfer.staging, indices.data(), indexBytes, vertexBytes);
    for (const auto& image : decoded) {
        upload(transfer.staging, image.pixels.get(), image.bytes, image.offset);
    }

    createBuffer(vertexBuffer, vertexBytes,
                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    createBuffer(indexBuffer, indexBytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                 true);

    VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool.queueFamilyIndex = ctx.graphics_queue_index;
    check(vkCreateCommandPool(ctx.device, &pool, nullptr, &transfer.pool), "Upload pool");

    VkCommandBuffer cmd{};
    VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = transfer.pool;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(ctx.device, &alloc, &cmd), "Upload command buffer");

    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(cmd, &begin), "Begin uploads");

    const VkBufferCopy vertexCopy{0, 0, vertexBytes};
    const VkBufferCopy indexCopy{vertexBytes, 0, indexBytes};
    vkCmdCopyBuffer(cmd, transfer.staging.handle, vertexBuffer.handle, 1, &vertexCopy);
    vkCmdCopyBuffer(cmd, transfer.staging.handle, indexBuffer.handle, 1, &indexCopy);

    VkMemoryBarrier meshReady{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    meshReady.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    meshReady.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 1,
                         &meshReady, 0, nullptr, 0, nullptr);

    for (uint32_t i = 0; i < materialCount; ++i) {
        recordTextureUpload(cmd, transfer.staging.handle, decoded[i].offset, textures[i], decoded[i].extent);
    }

    check(vkEndCommandBuffer(cmd), "End uploads");

    VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    check(vkCreateFence(ctx.device, &fence, nullptr, &transfer.fence), "Upload fence");

    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    check(vkQueueSubmit(ctx.graphics_queue, 1, &submit, transfer.fence), "Submit uploads");
    check(vkWaitForFences(ctx.device, 1, &transfer.fence, VK_TRUE, UINT64_MAX), "Wait for uploads");

    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    check(vkCreateSampler(ctx.device, &sampler, nullptr, &textureSampler), "Create sampler");
}

void createShadowMap() {
    constexpr auto required = VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
    for (VkFormat format : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM}) {
        VkFormatProperties3 formatFeatures{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
        VkFormatProperties2 properties{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, &formatFeatures};
        vkGetPhysicalDeviceFormatProperties2(ctx.physical_device, format, &properties);
        if ((formatFeatures.optimalTilingFeatures & required) == required) {
            shadowFormat = format;
            break;
        }
    }
    if (shadowFormat == VK_FORMAT_UNDEFINED) {
        throw std::runtime_error("No depth format for the shadow map");
    }

    VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = shadowFormat;
    image.extent = {shadowExtent.width, shadowExtent.height, 1};
    image.mipLevels = image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo memory{};
    memory.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    memory.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    check(vmaCreateImage(ctx.allocator, &image, &memory, &shadowMap.image, &shadowMap.allocation, nullptr),
          "Create shadow image");

    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = shadowMap.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = shadowFormat;
    view.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    check(vkCreateImageView(ctx.device, &view, nullptr, &shadowMap.view), "Create shadow image view");

    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.minFilter = sampler.magFilter = VK_FILTER_LINEAR;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    sampler.compareEnable = VK_TRUE;
    sampler.compareOp = VK_COMPARE_OP_LESS;
    check(vkCreateSampler(ctx.device, &sampler, nullptr, &shadowSampler), "Create shadow comparison sampler");
}

void writeImageDescriptor(VkDescriptorSet set, uint32_t binding, VkSampler sampler, VkImageView view,
                          VkImageLayout layout) {
    VkDescriptorImageInfo image{sampler, view, layout};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &image;
    vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);
}

void createDescriptors() {
    constexpr auto both = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutBinding sceneBindings[] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, both, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutBinding materialBindings[] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, both, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    info.bindingCount = 4;
    info.pBindings = sceneBindings;
    check(vkCreateDescriptorSetLayout(ctx.device, &info, nullptr, &layouts[0]), "Scene layout");
    info.bindingCount = 2;
    info.pBindings = materialBindings;
    check(vkCreateDescriptorSetLayout(ctx.device, &info, nullptr, &layouts[1]), "Material layout");

    VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, materialCount},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, materialCount + 2},
    };
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = descriptorSetCount;
    pool.poolSizeCount = 4;
    pool.pPoolSizes = sizes;
    check(vkCreateDescriptorPool(ctx.device, &pool, nullptr, &descriptorPool), "Descriptor pool");

    VkDescriptorSetLayout setLayouts[descriptorSetCount] = {layouts[0]};
    for (uint32_t i = 0; i < materialCount; ++i)
        setLayouts[1 + i] = layouts[1];
    setLayouts[shadowSetIndex] = layouts[0];

    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = descriptorPool;
    alloc.descriptorSetCount = descriptorSetCount;
    alloc.pSetLayouts = setLayouts;
    check(vkAllocateDescriptorSets(ctx.device, &alloc, sets), "Allocate sets");

    writeDescriptor(sets[0], 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, sceneBuffer);
    writeDescriptor(sets[0], 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pointBuffer);
    writeDescriptor(sets[0], 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, spotBuffer);
    writeImageDescriptor(sets[0], 3, shadowSampler, shadowMap.view, shadowReadLayout);
    // The depth-only shader uses only binding 0 of the compatible scene layout.
    writeDescriptor(sets[shadowSetIndex], 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, shadowBuffer);

    for (uint32_t i = 0; i < materialCount; ++i) {
        const auto set = sets[1 + i];
        writeDescriptor(set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, modelBuffer);
        writeImageDescriptor(set, 1, textureSampler, textures[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
}

void createPipelineLayout() {
    VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    info.setLayoutCount = 2;
    info.pSetLayouts = layouts;
    const VkPushConstantRange pushRange{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(TexturePush)};
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &pushRange;
    check(vkCreatePipelineLayout(ctx.device, &info, nullptr, &pipeline_layout), "Pipeline layout");
}

void createPipeline(bool depthOnly, VkPipeline& target) {
    struct ShaderModules {
        VkShaderModule vertex{};
        VkShaderModule fragment{};
        ~ShaderModules() {
            if (fragment) vkDestroyShaderModule(ctx.device, fragment, nullptr);
            if (vertex) vkDestroyShaderModule(ctx.device, vertex, nullptr);
        }
    } modules;
    modules.vertex = loadShader(depthOnly ? "shaders/shadow.vert.spv" : "shaders/shader.vert.spv");
    if (!depthOnly) modules.fragment = loadShader("shaders/shader.frag.spv");
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = modules.vertex;
    stages[0].pName = "main";
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = modules.fragment;
    stages[1].pName = "main";

    VkVertexInputBindingDescription bindDesc{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrDesc[] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)},
    };

    VkPipelineVertexInputStateCreateInfo vertexInput{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &bindDesc;
    vertexInput.vertexAttributeDescriptionCount = depthOnly ? 1 : 3;
    vertexInput.pVertexAttributeDescriptions = attrDesc;

    VkPipelineInputAssemblyStateCreateInfo assembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_BACK_BIT;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.depthBiasEnable = depthOnly;
    raster.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo msaa{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    msaa.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = VK_TRUE;
    depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState blendAttach{};
    blendAttach.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = depthOnly ? 0 : 1;
    blend.pAttachments = depthOnly ? nullptr : &blendAttach;

    VkDynamicState dynStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                 VK_DYNAMIC_STATE_DEPTH_BIAS};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = depthOnly ? 3 : 2;
    dynamic.pDynamicStates = dynStates;

    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.depthAttachmentFormat = shadowFormat;
    VkGraphicsPipelineCreateInfo pipeInfo{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipeInfo.pNext = depthOnly ? &rendering : nullptr;
    pipeInfo.stageCount = depthOnly ? 1 : 2;
    pipeInfo.pStages = stages;
    pipeInfo.pVertexInputState = &vertexInput;
    pipeInfo.pInputAssemblyState = &assembly;
    pipeInfo.pViewportState = &viewportState;
    pipeInfo.pRasterizationState = &raster;
    pipeInfo.pMultisampleState = &msaa;
    pipeInfo.pDepthStencilState = &depth;
    pipeInfo.pColorBlendState = &blend;
    pipeInfo.pDynamicState = &dynamic;
    pipeInfo.layout = pipeline_layout;
    pipeInfo.renderPass = depthOnly ? VK_NULL_HANDLE : ctx.render_pass;

    check(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &target),
          depthOnly ? "Shadow pipeline" : "Graphics pipeline");
}

glm::vec3 safeDirection(glm::vec3 v) {
    return glm::dot(v, v) > 1e-8f ? glm::normalize(v) : glm::vec3(0, -1, 0);
}
void lightUI() {
    ImGui::Begin("Point lights");
    if (ImGui::Button("Add point light"))
        pointLights.push_back({{2, 2, 2, 0}, {1, 1, 1, 8}});
    for (size_t i = 0; i < pointLights.size();) {
        ImGui::PushID(static_cast<int>(i));
        auto& l = pointLights[i];
        ImGui::Text("Point %d", static_cast<int>(i + 1));
        ImGui::DragFloat3("Position", &l.position.x, 0.1f);
        ImGui::ColorEdit3("Color", &l.colorIntensity.x);
        ImGui::SliderFloat("Intensity", &l.colorIntensity.w, 0, 50);
        bool remove = ImGui::Button("Remove");
        ImGui::Separator();
        ImGui::PopID();
        if (remove)
            pointLights.erase(pointLights.begin() + i);
        else
            ++i;
    }
    ImGui::End();
    ImGui::Begin("Spot lights");
    if (ImGui::Button("Add spot light"))
        spotLights.push_back({{0, 3, 4, 0}, {0, -3, -4, 0}, {1, 1, 1, 20}, {15, 30, 0, 0}});
    for (size_t i = 0; i < spotLights.size();) {
        ImGui::PushID(static_cast<int>(i));
        auto& l = spotLights[i];
        ImGui::Text("Spot %d", static_cast<int>(i + 1));
        ImGui::DragFloat3("Position", &l.position.x, 0.1f);
        ImGui::DragFloat3("Direction", &l.direction.x, 0.05f);
        ImGui::ColorEdit3("Color", &l.colorIntensity.x);
        ImGui::SliderFloat("Intensity", &l.colorIntensity.w, 0, 100);
        ImGui::SliderFloat("Inner angle", &l.angles.x, 0.5f, l.angles.y);
        ImGui::SliderFloat("Outer angle", &l.angles.y, l.angles.x, 89.0f);
        bool remove = ImGui::Button("Remove");
        ImGui::Separator();
        ImGui::PopID();
        if (remove)
            spotLights.erase(spotLights.begin() + i);
        else
            ++i;
    }
    ImGui::End();
}

bool initialize() try {
    generateCylinder();
    appendFloor();
    uploadAssets();
    createShadowMap();

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.physical_device, &props);
    const auto alignment = props.limits.minUniformBufferOffsetAlignment;
    modelStride = ((sizeof(ModelUBO) + alignment - 1) / alignment) * alignment;

    createBuffer(sceneBuffer, sizeof(SceneUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    createBuffer(shadowBuffer, sizeof(ShadowUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    createBuffer(modelBuffer, modelStride * modelCount, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    createBuffer(pointBuffer, 16 * sizeof(PointLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    createBuffer(spotBuffer, 16 * sizeof(SpotLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    createDescriptors();
    createPipelineLayout();
    createPipeline(false, pipeline);
    createPipeline(true, shadowPipeline);
    return true;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    shutdown();
    return false;
}

void shutdown() {
    vkDeviceWaitIdle(ctx.device);
    if (pipeline)
        vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (shadowPipeline)
        vkDestroyPipeline(ctx.device, shadowPipeline, nullptr);
    if (pipeline_layout)
        vkDestroyPipelineLayout(ctx.device, pipeline_layout, nullptr);
    if (descriptorPool)
        vkDestroyDescriptorPool(ctx.device, descriptorPool, nullptr);
    for (auto layout : layouts)
        if (layout)
            vkDestroyDescriptorSetLayout(ctx.device, layout, nullptr);
    destroyBuffer(spotBuffer);
    destroyBuffer(pointBuffer);
    destroyBuffer(modelBuffer);
    destroyBuffer(shadowBuffer);
    destroyBuffer(sceneBuffer);
    destroyBuffer(indexBuffer);
    destroyBuffer(vertexBuffer);
    if (textureSampler)
        vkDestroySampler(ctx.device, textureSampler, nullptr);
    for (auto& texture : textures) {
        if (texture.view)
            vkDestroyImageView(ctx.device, texture.view, nullptr);
        if (texture.image)
            vmaDestroyImage(ctx.allocator, texture.image, texture.allocation);
    }
    if (shadowSampler) vkDestroySampler(ctx.device, shadowSampler, nullptr);
    if (shadowMap.view) vkDestroyImageView(ctx.device, shadowMap.view, nullptr);
    if (shadowMap.image) vmaDestroyImage(ctx.allocator, shadowMap.image, shadowMap.allocation);
}

void update(double time) {
    ImGui::Begin("Model and material");
    ImGui::SliderFloat3("Position", position, -5, 5);
    ImGui::SliderFloat3("Rotation (rad)", rotation, 0, 6.2831853f);
    ImGui::SliderFloat3("Scale", scale, 0.1f, 3);
    ImGui::Checkbox("Paused", &is_paused);
    ImGui::SliderFloat("Speed", &anim_speed, 0.1f, 5);
    ImGui::SliderFloat("Radius", &anim_radius, 0, 3);
    ImGui::ColorEdit3("Specular color", &specularColor.x);
    ImGui::Combo("Texture", &selectedMaterial, textureNames, materialCount);
    ImGui::Checkbox("Animated sampling", &animateTexture);
    texturePush = {static_cast<float>(time), animateTexture ? 1u : 0u};
    ImGui::SliderFloat("Shininess", &shininess, 1, 128);
    ImGui::End();
    ImGui::Begin("Camera");
    ImGui::DragFloat3("Position", &cameraPos.x, 0.1f);
    ImGui::SliderFloat("Yaw", &cameraYaw, -180, 180);
    ImGui::SliderFloat("Pitch", &cameraPitch, -89, 89);
    ImGui::SliderFloat("FOV", &cameraFov, 20, 100);
    ImGui::Combo("Projection", &projection_mode, "Perspective\0Orthographic\0");
    ImGui::End();
    ImGui::Begin("Scene lighting");
    ImGui::Text("Light type");

    ImGui::RadioButton("Directional", &light_mode, 0);

    if (ImGui::RadioButton("Point", &light_mode, 1) && pointLights.empty())
        pointLights.push_back({{2, 2, 2, 0}, {1, 1, 1, 8}});

    if (ImGui::RadioButton("Spot", &light_mode, 2) && spotLights.empty())
        spotLights.push_back({{0, 3, 4, 0}, {0, -3, -4, 0}, {1, 1, 1, 20}, {15, 30, 0, 0}});

    ImGui::RadioButton("All lights", &light_mode, 3);
    ImGui::ColorEdit3("Ambient color", &ambientColor.x);
    ImGui::SliderFloat("Ambient intensity", &ambientIntensity, 0, 1);
    ImGui::DragFloat3("Directional light direction", &dirDirection.x, 0.05f);
    ImGui::ColorEdit3("Directional light color", &dirColor.x);
    ImGui::SliderFloat("Directional light intensity", &dirIntensity, 0, 5);
    ImGui::SliderFloat("Shadow area half-size", &shadowHalfExtent, 2.0f, 14.0f);
    ImGui::SliderFloat("Shadow depth bias", &shadowBias, 0.0f, 5.0f);
    ImGui::End();
    lightUI();
    double dt = last_frame_time < 0 ? 0 : time - last_frame_time;
    last_frame_time = time;
    if (!is_paused)
        anim_time += dt * anim_speed;
    glm::mat4 model(1);
    model =
        glm::translate(model, glm::vec3(position[0] + anim_radius * float(std::cos(anim_time) - 1),
                                        position[1], position[2] + anim_radius * float(std::sin(anim_time))));
    model = glm::rotate(model, float(anim_time), glm::vec3(0, 1, 0));
    model = glm::rotate(model, rotation[0], glm::vec3(1, 0, 0));
    model = glm::rotate(model, rotation[1], glm::vec3(0, 1, 0));
    model = glm::rotate(model, rotation[2], glm::vec3(0, 0, 1));
    model = glm::scale(model, glm::vec3(scale[0], scale[1], scale[2]));
    float yaw = glm::radians(cameraYaw), pitch = glm::radians(cameraPitch);
    glm::vec3 front = glm::normalize(
        glm::vec3(std::cos(yaw) * std::cos(pitch), std::sin(pitch), std::sin(yaw) * std::cos(pitch)));
    glm::mat4 view = glm::lookAt(cameraPos, cameraPos + front, glm::vec3(0, 1, 0));
    float aspect = float(ctx.swapchain_extent.width) / float(std::max(1u, ctx.swapchain_extent.height));
    glm::mat4 proj = projection_mode == 0 ? glm::perspective(glm::radians(cameraFov), aspect, 0.1f, 100.0f)
                                          : glm::ortho(-5 * aspect, 5 * aspect, -5.0f, 5.0f, 0.1f, 100.0f);
    proj[1][1] *= -1;
    SceneUBO scene{};
    scene.viewProj = proj * view;
    const glm::vec3 sunDirection = safeDirection(dirDirection);
    const glm::vec3 lightUp = std::abs(sunDirection.y) > 0.99f ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
    const glm::mat4 lightView = glm::lookAt(cameraPos - sunDirection * 16.0f, cameraPos, lightUp);
    glm::mat4 lightProj = glm::ortho(-shadowHalfExtent, shadowHalfExtent, -shadowHalfExtent, shadowHalfExtent,
                                    0.1f, 40.0f);
    lightProj[1][1] *= -1;
    const ShadowUBO shadow{lightProj * lightView};
    scene.lightViewProj = shadow.lightViewProj;
    scene.cameraPos = glm::vec4(cameraPos, 1);
    scene.ambient = glm::vec4(ambientColor, ambientIntensity);
    scene.dirDirection = glm::vec4(sunDirection, 0);
    scene.dirColorIntensity = glm::vec4(dirColor, (light_mode == 0 || light_mode == 3) ? dirIntensity : 0.0f);

    scene.lightCounts =
        glm::ivec4((light_mode == 1 || light_mode == 3) ? static_cast<int>(pointLights.size()) : 0,

                   (light_mode == 2 || light_mode == 3) ? static_cast<int>(spotLights.size()) : 0,

                   0, 0);
    scene.viewDirection = glm::vec4(-front, float(projection_mode == 1));
    const ModelUBO object{model, glm::vec4(specularColor, shininess), glm::vec4(0.0f)};
    const ModelUBO floor{glm::translate(glm::mat4(1), glm::vec3(0, -1.02f, 0)),
                         glm::vec4(0, 0, 0, 1), glm::vec4(0.59f, 0.56f, 0.50f, 1.0f)};
    auto gpuSpots = spotLights;
    for (auto& l : gpuSpots) {
        l.direction = glm::vec4(safeDirection(glm::vec3(l.direction)), 0);
        l.angles.x = std::cos(glm::radians(l.angles.x));
        l.angles.y = std::cos(glm::radians(l.angles.y));
    }
    ensureStorage(pointBuffer, pointLights.size() * sizeof(PointLight), 1);
    ensureStorage(spotBuffer, gpuSpots.size() * sizeof(SpotLight), 2);
    upload(pointBuffer, pointLights.data(), pointLights.size() * sizeof(PointLight));
    upload(spotBuffer, gpuSpots.data(), gpuSpots.size() * sizeof(SpotLight));
    upload(sceneBuffer, &scene, sizeof(scene));
    upload(shadowBuffer, &shadow, sizeof(shadow));
    upload(modelBuffer, &object, sizeof(object), modelStride * cylinderIndex);
    upload(modelBuffer, &floor, sizeof(floor), modelStride * floorIndex);
}

void setViewportAndScissor(VkCommandBuffer cmd, VkExtent2D extent) {
    const VkViewport viewport{0, 0, float(extent.width), float(extent.height), 0, 1};
    const VkRect2D scissor{{0, 0}, extent};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
}

void drawScene(VkCommandBuffer cmd, VkDescriptorSet sceneSet) {
    const VkDescriptorSet drawSets[] = {sceneSet, sets[1 + selectedMaterial]};
    const auto draw = [&](uint32_t modelIndex, uint32_t firstIndex, uint32_t indexCount) {
        const auto offset = static_cast<uint32_t>(modelStride * modelIndex);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 2,
                                drawSets, 1, &offset);
        vkCmdDrawIndexed(cmd, indexCount, 1, firstIndex, 0, 0);
    };
    draw(cylinderIndex, 0, index_count);
    draw(floorIndex, index_count, floorIndexCount);
}

void renderShadowMap(VkCommandBuffer cmd) {
    constexpr VkPipelineStageFlags depthStages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;

    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcAccessMask = shadowMapReadable ? VK_ACCESS_SHADER_READ_BIT : 0;
    barrier.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.oldLayout = shadowMapReadable ? shadowReadLayout : VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = shadowWriteLayout;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = shadowMap.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    const auto previousStage = shadowMapReadable ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    vkCmdPipelineBarrier(cmd, previousStage, depthStages, 0, 0, nullptr, 0, nullptr, 1, &barrier);

    VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    depth.imageView = shadowMap.view;
    depth.imageLayout = shadowWriteLayout;
    depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depth.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea.extent = shadowExtent;
    rendering.layerCount = 1;
    rendering.pDepthAttachment = &depth;
    vkCmdBeginRendering(cmd, &rendering);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);
    setViewportAndScissor(cmd, shadowExtent);
    vkCmdSetDepthBias(cmd, 1.25f * shadowBias, 0.0f, shadowBias);
    drawScene(cmd, sets[shadowSetIndex]);
    vkCmdEndRendering(cmd);

    barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.oldLayout = shadowWriteLayout;
    barrier.newLayout = shadowReadLayout;
    vkCmdPipelineBarrier(cmd, depthStages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                         0, nullptr, 0, nullptr, 1, &barrier);
    shadowMapReadable = true;
}

void render(const graphics::internal::FrameData& fd) {
    auto& ctx = graphics::internal::context;

    check(vkResetCommandBuffer(fd.command_buffer, 0), "Reset command buffer");
    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(fd.command_buffer, &beginInfo), "Begin command buffer");

    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertexBuffer.handle, &offset);
    vkCmdBindIndexBuffer(fd.command_buffer, indexBuffer.handle, 0, VK_INDEX_TYPE_UINT32);
    renderShadowMap(fd.command_buffer);

    VkRenderPassBeginInfo rpInfo{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rpInfo.renderPass = ctx.render_pass;
    rpInfo.framebuffer = fd.framebuffer;
    rpInfo.renderArea.extent = ctx.swapchain_extent;

    VkClearValue clearValues[2];
    clearValues[0].color = {{0.1f, 0.1f, 0.1f, 1.0f}};
    clearValues[1].depthStencil = {1.0f, 0};
    rpInfo.clearValueCount = 2;
    rpInfo.pClearValues = clearValues;

    vkCmdBeginRenderPass(fd.command_buffer, &rpInfo, VK_SUBPASS_CONTENTS_INLINE);

    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

    setViewportAndScissor(fd.command_buffer, ctx.swapchain_extent);
    vkCmdPushConstants(fd.command_buffer, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                       sizeof(texturePush), &texturePush);
    drawScene(fd.command_buffer, sets[0]);

    vkCmdEndRenderPass(fd.command_buffer);
    check(vkEndCommandBuffer(fd.command_buffer), "End command buffer");
}

} // namespace application
